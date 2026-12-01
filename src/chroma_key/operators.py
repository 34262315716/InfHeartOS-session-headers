from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import bpy

from .image_input import _relayout_chroma_key_sink_nodes_off_screen, set_chroma_key_input_image
from .preset import (
    ensure_chroma_key_compositor,
    set_chroma_key_keying_muted,
)
from .session import find_window_by_key, get_session, set_session_active
from ..color_grade import scene_window
from ..color_grade._session_utils import (
    blender_is_quitting as _blender_is_quitting,
    build_output_path_in_cache,
    cleanup_work_session,
    configure_compositor_session_node_editor,
    ensure_node_editor_compositor_area,
    find_region,
    first_image_path_from_active_object as _first_image_path_from_active_object,
    refresh_and_replace_images_by_source as _refresh_and_replace_images_by_source,
    render_composited_to_path as _render_composited_to_path,
    restore_original_scene as _restore_original_scene,
    set_enum_if_possible,
    switch_to_panel_category_node_editor,
    unregister_app_timer as _unregister_app_timer,
)
from ..i18n.translations.zh_HANS import OPS_TCTX
from ..ops.canvas_to_reference import _resolve_ai_studio_app
from ..studio.clients.history import StudioHistory
from ..utils.color_calibration import color_calibration
from ..utils.render import get_comp_node_tree
from ..utils.ime_event import is_ime_event

_active_chroma_key_modal: object | None = None
_chroma_key_app_timer = None
_is_replace_image: bool = False
_edit_task_id: str | None = None
_edit_reference_index: str | None = None

_CHROMA_BACKIMAGE_ZOOM_IN = 1.2
_CHROMA_BACKIMAGE_ZOOM_OUT = 1.0 / 1.2


def _with_session_compositor_space(
        session: bpy.types.PropertyGroup,
        fn: Callable[[bpy.types.SpaceNodeEditor, bpy.types.Area], None],
) -> bool:
    """Run ``fn(space, area)`` with context overridden to the session compositor node editor."""
    win = find_window_by_key(session.session_window_key)
    scene = getattr(session, "work_scene", None)
    if win is None or scene is None:
        return False
    area = ensure_node_editor_compositor_area(win)
    if area is None:
        return False
    region = find_region(area, "WINDOW")
    if region is None:
        return False
    space = area.spaces.active
    if not isinstance(space, bpy.types.SpaceNodeEditor):
        return False
    try:
        with bpy.context.temp_override(
                window=win,
                screen=win.screen,
                scene=scene,
                area=area,
                region=region,
                space_data=space,
        ):
            fn(space, area)
        try:
            area.tag_redraw()
        except Exception:
            pass
        return True
    except Exception:
        return False


def deferred_window_ops_compositor(
        window_ptr: int,
        *,
        get_session: Callable[[bpy.types.Context], Any],
        find_window_by_key: Callable[[str], bpy.types.Window | None],
        bl_category: str,
) -> float | None:
    """Run compositor UI setup one tick later (full-area node editor, N-panel category)."""
    print("Deferred compositor window ops:", window_ptr)
    if _blender_is_quitting():
        return None
    try:
        wm = bpy.context.window_manager
        win = None
        for w in wm.windows:
            if w.as_pointer() == window_ptr:
                win = w
                break
        if win is None:
            return None

        scene = getattr(win, "scene", None)
        if scene is None:
            return None

        area = ensure_node_editor_compositor_area(win)
        if not area:
            return None
        region_window = find_region(area, "WINDOW")
        if not region_window:
            return None

        with bpy.context.temp_override(window=win, area=area, region=region_window, scene=scene):
            try:
                if switch_to_panel_category_node_editor(
                        bpy.context,
                        get_session=get_session,
                        find_window_by_key=find_window_by_key,
                        bl_category=bl_category,
                ):
                    return 0.1
            except Exception:
                pass

            try:
                bpy.ops.screen.screen_full_area(use_hide_panels=True)
                print("屏幕最大")
            except Exception:
                pass

            try:
                tree = get_comp_node_tree(scene)
                if tree:
                    _relayout_chroma_key_sink_nodes_off_screen(tree)
            except Exception:
                pass

            try:
                bpy.ops.node.backimage_fit()
                bpy.ops.node.backimage_fit()
                bpy.ops.node.backimage_fit()
                print("背景图片适应")
            except Exception as e:
                print("fit_back_image", e)
                pass

    except Exception as e:
        print("deferred_window_ops_compositor", e)
        return None
    return None


def on_blender_quit_cleanup() -> None:
    global _active_chroma_key_modal, _chroma_key_app_timer
    _unregister_app_timer(_chroma_key_app_timer, log_label="chroma-key")
    _chroma_key_app_timer = None
    _active_chroma_key_modal = None
    try:
        wm = bpy.context.window_manager
        s = wm.bas_chroma_key_session
        if s.active:
            set_session_active(bpy.context, active=False)
    except Exception:
        pass


def _cleanup_chroma_key_session(context: bpy.types.Context, *, close_window: bool = True) -> None:
    cleanup_work_session(
        context,
        get_session=get_session,
        set_session_active=set_session_active,
        find_window_by_key=find_window_by_key,
        close_window=close_window,
    )


configure_chroma_key_view3d = configure_compositor_session_node_editor


def _build_chroma_key_output_path(src_path: Path) -> Path:
    return build_output_path_in_cache(src_path, stem_suffix="_chroma_key")


def _window_by_ptr(ptr: int) -> bpy.types.Window | None:
    try:
        for w in bpy.context.window_manager.windows:
            if int(w.as_pointer()) == int(ptr):
                return w
    except Exception:
        pass
    return None


def _eyedropper_modal_running(win: bpy.types.Window | None) -> bool:
    if win is None:
        return False
    try:
        for mo in win.modal_operators:
            bid = getattr(mo, "bl_idname", "") or ""
            if bid == "UI_OT_eyedropper_color" or bid.endswith("eyedropper_color"):
                return True
    except Exception:
        pass
    return False


def _schedule_restore_keying_after_eyedropper(*, window_ptr: int, scene_name: str) -> None:
    """Unmute Keying once ui.eyedropper_color modal has finished (confirm or cancel)."""
    state: dict[str, object] = {"polls": 0, "saw": False}

    def poll() -> float | None:
        if _blender_is_quitting():
            set_chroma_key_keying_muted(bpy.data.scenes.get(scene_name), False)
            return None
        state["polls"] = int(state["polls"]) + 1  # type: ignore[arg-type]
        polls = int(state["polls"])
        win = _window_by_ptr(window_ptr)
        if win is None:
            set_chroma_key_keying_muted(bpy.data.scenes.get(scene_name), False)
            return None
        ed = _eyedropper_modal_running(win)
        if ed:
            state["saw"] = True
        if bool(state["saw"]) and not ed:
            set_chroma_key_keying_muted(bpy.data.scenes.get(scene_name), False)
            return None
        if polls > 600:
            set_chroma_key_keying_muted(bpy.data.scenes.get(scene_name), False)
            return None
        if not bool(state["saw"]) and polls > 40:
            set_chroma_key_keying_muted(bpy.data.scenes.get(scene_name), False)
            return None
        return 0.08

    try:
        bpy.app.timers.register(poll, first_interval=0.12)
    except Exception:
        set_chroma_key_keying_muted(bpy.data.scenes.get(scene_name), False)


class BAS_OT_chroma_key_pick_key_color(bpy.types.Operator):
    bl_idname = "bas.chroma_key_pick_key_color"
    bl_label = "Pick Key Color"
    bl_description = "Sample a color from the screen into key color"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        scene = context.scene
        if scene is None:
            self.report({"WARNING"}, "No active scene")
            return {"CANCELLED"}
        win = context.window
        set_chroma_key_keying_muted(scene, True)
        try:
            ret = bpy.ops.ui.eyedropper_color(
                "INVOKE_DEFAULT",
                prop_data_path="scene.bas_chroma_key_props.key_color",
            )
        except Exception:
            set_chroma_key_keying_muted(scene, False)
            self.report({"WARNING"}, "Eyedropper unavailable")
            return {"CANCELLED"}
        if ret == {"RUNNING_MODAL"}:
            try:
                _schedule_restore_keying_after_eyedropper(
                    window_ptr=int(win.as_pointer()),
                    scene_name=scene.name,
                )
            except Exception:
                set_chroma_key_keying_muted(scene, False)
        else:
            set_chroma_key_keying_muted(scene, False)
        return ret


class BAS_OT_chroma_key_modal(bpy.types.Operator):
    bl_idname = "bas.chroma_key_modal"
    bl_label = "Image Edit (Chroma Key)"
    bl_description = "Chroma key in a dedicated compositor window; render transparent PNG on apply"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(
        default="*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.exr;*.bmp;*.webp",
        options={"HIDDEN"},
    )
    task_id: bpy.props.StringProperty()
    reference_index: bpy.props.IntProperty(default=-1)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        global _is_replace_image
        if img_path := _first_image_path_from_active_object(context, temp_prefix="bas_chroma_key"):
            self.filepath = img_path
            _is_replace_image = True
            return self.execute(context)
        _is_replace_image = False
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context):
        global _edit_task_id, _edit_reference_index, _is_replace_image, _chroma_key_app_timer
        _edit_task_id = self.task_id
        _edit_reference_index = self.reference_index
        p = Path(self.filepath) if self.filepath else Path()
        if not p.exists():
            self.report({"ERROR"}, "Image path not found")
            return {"CANCELLED"}
        if not p.is_file():
            self.report({"ERROR"}, "Please select an image file")
            return {"CANCELLED"}

        # Studio owns the resident ImGui viewport editor.  Keep the legacy
        # compositor session below as a fallback for Blender contexts where no
        # Studio host is available (for example a standalone node-editor use).
        app = _resolve_ai_studio_app()
        if app is not None and not app.is_closed():
            mat_path = _first_image_path_from_active_object(context, temp_prefix="bas_chroma_key")
            try:
                app.chroma_key.open(
                    p.as_posix(),
                    task_id=self.task_id,
                    reference_index=self.reference_index,
                    replace_image=bool(self.task_id) or bool(mat_path),
                )
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as error:
                self.report({"ERROR"}, str(error))
                return {"CANCELLED"}
            if context.area is not None:
                context.area.tag_redraw()
            return {"FINISHED"}

        _mat_path = _first_image_path_from_active_object(context, temp_prefix="bas_chroma_key")
        _is_replace_image = bool(self.task_id) or bool(_mat_path)

        original_scene = bpy.context.scene
        original_window = context.window
        work_scene = scene_window.create_work_scene("ChromaKey")
        set_enum_if_possible(work_scene.render, "compositor_device", "GPU")
        color_calibration(work_scene)
        session_window = scene_window.open_main_window_for_scene(work_scene)

        set_session_active(
            context,
            active=True,
            image_path=p.as_posix(),
            original_scene=original_scene,
            work_scene=work_scene,
            original_window=original_window,
            session_window=session_window,
        )

        if not ensure_chroma_key_compositor(work_scene):
            self.report({"ERROR"}, "Failed to build chroma key compositor")
            try:
                if session_window:
                    scene_window.close_window(session_window)
            except Exception:
                pass
            try:
                bpy.data.scenes.remove(work_scene)
            except Exception:
                pass
            return {"CANCELLED"}

        try:
            set_chroma_key_input_image(work_scene, p.as_posix())
        except Exception:
            pass

        from .panels import BAS_PT_ChromaKeyPanel

        bl_category = BAS_PT_ChromaKeyPanel.bl_category
        try:
            with bpy.context.temp_override(window=session_window, screen=session_window.screen, scene=work_scene):
                configure_chroma_key_view3d(session_window)
                try:
                    session_window.scene = work_scene
                    bpy.context.window.scene = work_scene
                except Exception:
                    pass
        except Exception:
            configure_chroma_key_view3d(session_window)

        try:
            ptr = session_window.as_pointer()

            def _timer_cb():
                return deferred_window_ops_compositor(
                    ptr,
                    get_session=get_session,
                    find_window_by_key=find_window_by_key,
                    bl_category=bl_category,
                )

            bpy.app.timers.register(_timer_cb, first_interval=.5)
            _chroma_key_app_timer = _timer_cb
        except Exception:
            pass

        global _active_chroma_key_modal
        _active_chroma_key_modal = self
        wm = bpy.context.window_manager
        try:
            if session_window is not None:
                with bpy.context.temp_override(
                        window=session_window,
                        screen=session_window.screen,
                        scene=work_scene,
                ):
                    wm.modal_handler_add(self)
            else:
                wm.modal_handler_add(self)
        except Exception:
            wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event):
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        if _blender_is_quitting():
            self.exit(context)
            return {"FINISHED"}
        session = get_session(context)
        if not session.active:
            self.exit(context)
            return {"FINISHED"}
        if not find_window_by_key(session.session_window_key):
            self.exit(context)
            return {"CANCELLED"}

        if event.value == "PRESS":
            if event.type in ("WHEELUPMOUSE", "WHEELINMOUSE"):
                def _zoom_in(_space: bpy.types.SpaceNodeEditor, _area: bpy.types.Area) -> None:
                    bpy.ops.node.backimage_zoom("EXEC_DEFAULT", factor=_CHROMA_BACKIMAGE_ZOOM_IN)

                _with_session_compositor_space(session, _zoom_in)
                return {"RUNNING_MODAL"}
            if event.type in ("WHEELDOWNMOUSE", "WHEELOUTMOUSE"):
                def _zoom_out(_space: bpy.types.SpaceNodeEditor, _area: bpy.types.Area) -> None:
                    bpy.ops.node.backimage_zoom("EXEC_DEFAULT", factor=_CHROMA_BACKIMAGE_ZOOM_OUT)

                _with_session_compositor_space(session, _zoom_out)
                return {"RUNNING_MODAL"}

        if event.type == "MIDDLEMOUSE" and event.value == "PRESS":
            ret_box: list[set[str] | None] = [None]

            def _move(_sp: bpy.types.SpaceNodeEditor, _ar: bpy.types.Area) -> None:
                ret_box[0] = bpy.ops.node.backimage_move("INVOKE_DEFAULT")

            if _with_session_compositor_space(session, _move):
                r = ret_box[0]
                if isinstance(r, set):
                    return r
            return {"RUNNING_MODAL"}

        if event.type == "ESC" and event.value == "PRESS":
            self.exit(context)
            return {"CANCELLED"}
        return {"PASS_THROUGH"}

    def cancel(self, context: bpy.types.Context):
        self.exit(context)

    def exit(self, context: bpy.types.Context):
        global _active_chroma_key_modal, _chroma_key_app_timer
        _unregister_app_timer(_chroma_key_app_timer, log_label="chroma-key")
        _chroma_key_app_timer = None
        try:
            _cleanup_chroma_key_session(context)
        except Exception:
            pass
        _active_chroma_key_modal = None
        try:
            for win in context.window_manager.windows:
                for area in win.screen.areas:
                    area.tag_redraw()
        except Exception:
            pass


class BAS_OT_chroma_key_apply(bpy.types.Operator):
    bl_idname = "bas.chroma_key_apply"
    bl_label = "Apply Chroma Key"
    bl_translation_context = OPS_TCTX

    def execute(self, context: bpy.types.Context):
        global _is_replace_image, _edit_task_id, _edit_reference_index
        s = get_session(context)
        scene = s.work_scene
        win = find_window_by_key(s.session_window_key)
        if not s.active or not scene or not win or not s.image_path:
            return {"CANCELLED"}

        src_path = Path(s.image_path)
        if not src_path.exists():
            self.report({"ERROR"}, "Input image not found")
            return {"CANCELLED"}

        out_path = _build_chroma_key_output_path(src_path)

        try:
            with bpy.context.temp_override(window=win, screen=win.screen, scene=scene):
                _render_composited_to_path(scene, out_path.as_posix())
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        try:
            if _is_replace_image:
                _refresh_and_replace_images_by_source(src_path.as_posix(), out_path.as_posix())
        except Exception:
            pass
        if _edit_task_id:
            self.replace_image_path_by_task_id(_edit_task_id, out_path)
        if _edit_reference_index != -1:
            self.replace_reference_image_path_by_index(_edit_reference_index, out_path)
        print(self.bl_idname, _is_replace_image, "task_id:", _edit_task_id, "references_index:", _edit_reference_index)

        try:
            mod = _active_chroma_key_modal
            if mod is not None:
                mod.exit(context)
            else:
                _cleanup_chroma_key_session(context)
        except Exception:
            try:
                win2 = find_window_by_key(s.session_window_key)
                set_session_active(context, active=False)
                if win2:
                    scene_window.close_window(win2)
                if scene:
                    bpy.data.scenes.remove(scene)
            except Exception:
                pass
        _is_replace_image = False
        _edit_task_id = None
        _restore_original_scene(context, get_session=get_session)
        return {"FINISHED"}

    def replace_image_path_by_task_id(self, task_id, image_path):
        history = StudioHistory.get_instance()
        if task_id:
            h = None
            for i in history.items:
                if i.task_id == task_id:
                    h = i
                    break
            if h:
                for output in h.outputs:
                    if output[0].startswith("image/"):
                        output[1] = image_path.as_posix()
                        history.save_history()
                        return

    def replace_reference_image_path_by_index(self, index, image_path):
        app = _resolve_ai_studio_app()
        try:
            app.client_wrapper.get_image_list()[index].path = image_path
        except Exception:
            pass


class BAS_OT_chroma_key_cancel(bpy.types.Operator):
    bl_idname = "bas.chroma_key_cancel"
    bl_label = "Cancel"
    bl_translation_context = OPS_TCTX

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        return self.execute(context)

    def execute(self, context: bpy.types.Context):
        global _is_replace_image, _edit_task_id
        _is_replace_image = False
        _edit_task_id = None
        _cleanup_chroma_key_session(context)
        return {"FINISHED"}


_CLASSES = (
    BAS_OT_chroma_key_pick_key_color,
    BAS_OT_chroma_key_modal,
    BAS_OT_chroma_key_apply,
    BAS_OT_chroma_key_cancel,
)

register_classes, unregister_classes = bpy.utils.register_classes_factory(_CLASSES)


def register():
    register_classes()


def unregister():
    on_blender_quit_cleanup()
    unregister_classes()
