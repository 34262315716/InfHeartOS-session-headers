from __future__ import annotations

from pathlib import Path

import bpy

from . import scene_window
from ._session_utils import (
    blender_is_quitting as _blender_is_quitting,
    build_output_path_in_cache,
    cleanup_work_session,
    configure_compositor_session_view3d,
    deferred_window_ops,
    duplicate_active_object_to_scene as _duplicate_active_object_to_scene,
    face_image_plane_front,
    first_image_path_from_active_object as _first_image_path_from_active_object,
    refresh_and_replace_images_by_source as _refresh_and_replace_images_by_source,
    render_composited_to_path as _render_composited_to_path,
    restore_original_scene as _restore_original_scene,
    unregister_app_timer as _unregister_app_timer,
)
from .image_input import ensure_render_layers_targets_scene, set_color_grade_input_image
from .preset import ensure_colorista_compositor
from .session import find_window_by_key, get_session, set_session_active
from ..i18n.translations.zh_HANS import OPS_TCTX
from ..studio.clients.history import StudioHistory
from ..utils.color_calibration import color_calibration
from ..utils.image_plane import import_image_as_plane
from ..utils.window import process_window_handles
from ..logger import logger
from ..utils.ime_event import is_ime_event

# 当前正在跑的调色模态(用于退出 Blender 时先拆 timer，避免 Ctrl+Q shutdown 阶段崩溃)
_active_color_grade_modal: object | None = None
_color_grade_app_timer = None
_is_replace_image: bool = False
_edit_task_id: str | None = None


def on_blender_quit_cleanup() -> None:
    """Blender 即将退出：只解除模态 timer 并清空会话指针，不关窗、不删场景。"""
    global _active_color_grade_modal, _color_grade_app_timer
    _unregister_app_timer(_color_grade_app_timer, log_label="color-grade")
    _color_grade_app_timer = None
    _active_color_grade_modal = None
    try:
        wm = bpy.context.window_manager
        s = wm.bas_color_grade_session
        if s.active:
            set_session_active(bpy.context, active=False)
    except Exception:
        logger.exception("Unable to clear color-grade session during Blender shutdown")


def _cleanup_color_grade_session(context: bpy.types.Context, *, close_window: bool = True) -> None:
    cleanup_work_session(
        context,
        get_session=get_session,
        set_session_active=set_session_active,
        find_window_by_key=find_window_by_key,
        close_window=close_window,
    )


configure_color_grade_view3d = configure_compositor_session_view3d


def _build_color_grade_output_path(src_path: Path) -> Path:
    return build_output_path_in_cache(src_path, stem_suffix="_color_grade")


class BAS_OT_color_grade_modal(bpy.types.Operator):
    bl_idname = "bas.color_grade_modal"
    bl_label = "Image Edit (Post)"
    bl_description = "Color grade and composite in the image editor (from object material or file)"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(default="*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.exr;*.bmp;*.webp",
                                          options={"HIDDEN"})
    task_id: bpy.props.StringProperty()

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        global _is_replace_image
        logger.debug("Invoking %s", self.bl_idname)
        if img_path := _first_image_path_from_active_object(context, temp_prefix="bas_color_grade"):
            self.filepath = img_path
            logger.debug("Using image path from active object: %s", img_path)
            _is_replace_image = True
            return self.execute(context)
        _is_replace_image = False

        logger.debug("No active image path; opening file selector")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context):
        global _edit_task_id, _color_grade_app_timer
        _edit_task_id = self.task_id
        print(self.bl_idname, "开始执行", _edit_task_id)
        p = Path(self.filepath) if self.filepath else Path()
        if not p.exists():
            self.report({"ERROR"}, "Image path not found")
            return {"CANCELLED"}
        if not p.is_file():
            self.report({"ERROR"}, "请选择一个图片文件(不是文件夹)")
            return {"CANCELLED"}

        original_scene = bpy.context.scene
        original_window = context.window
        work_scene = scene_window.create_work_scene("Colorista")
        color_calibration(work_scene)
        os_windows_before = process_window_handles()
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

        if not ensure_colorista_compositor(work_scene):
            self.report({"ERROR"}, "加载 Colorista 节点预设失败：未找到或无法读取 default.blend")
            try:
                _cleanup_color_grade_session(context)
            except Exception:
                logger.exception("Unable to clean up failed color-grade initialization")
            return {"CANCELLED"}
        try:
            from ..utils.render import get_comp_node_tree

            tree = get_comp_node_tree(work_scene)
            if tree:
                ensure_render_layers_targets_scene(work_scene, tree)
        except Exception:
            logger.exception("Unable to prepare the color-grade compositor")
            try:
                _cleanup_color_grade_session(context)
            except Exception:
                logger.exception("Unable to clean up after compositor setup failure")
            return {"CANCELLED"}

        from .panels import BAS_PT_ColorGradePanel

        bl_category = BAS_PT_ColorGradePanel.bl_category
        try:
            with bpy.context.temp_override(window=session_window, screen=session_window.screen, scene=work_scene):
                configure_color_grade_view3d(session_window)
                try:
                    src_obj = context.object
                    if src_obj and _first_image_path_from_active_object(context, temp_prefix="bas_color_grade"):
                        new_obj = _duplicate_active_object_to_scene(context, work_scene)
                        if new_obj:
                            face_image_plane_front(new_obj)
                            for so in bpy.context.selected_objects:
                                so.select_set(False)
                            new_obj.select_set(True)
                            bpy.context.view_layer.objects.active = new_obj
                    else:
                        import_image_as_plane(bpy.context, p.as_posix())
                except Exception:
                    logger.exception("Unable to import the color-grade input image")
                    raise

                try:
                    session_window.scene = work_scene
                    bpy.context.window.scene = work_scene
                except Exception:
                    logger.exception("Unable to switch the color-grade window to its work scene")
                    raise
        except Exception:
            logger.exception("Unable to configure the color-grade work window")
            try:
                _cleanup_color_grade_session(context)
            except Exception:
                logger.exception("Unable to clean up after color-grade window setup failure")
            return {"CANCELLED"}

        try:
            ptr = session_window.as_pointer()

            def _timer_cb():
                return deferred_window_ops(
                    ptr,
                    get_session=get_session,
                    find_window_by_key=find_window_by_key,
                    bl_category=bl_category,
                    os_windows_before=os_windows_before,
                )

            bpy.app.timers.register(_timer_cb, first_interval=0.1)
            _color_grade_app_timer = _timer_cb
        except Exception:
            logger.exception("Unable to schedule color-grade window setup")
            try:
                _cleanup_color_grade_session(context)
            except Exception:
                logger.exception("Unable to clean up after timer registration failure")
            return {"CANCELLED"}

        global _active_color_grade_modal
        _active_color_grade_modal = self
        context.window_manager.modal_handler_add(self)
        print("window_manager.modal_handler_add")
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
        if event.type == "ESC" and event.value == "PRESS":
            self.exit(context)
            return {"CANCELLED"}
        return {"PASS_THROUGH"}

    def cancel(self, context: bpy.types.Context):
        print("Cancelled Color Grade")
        self.exit(context)

    def exit(self, context):
        global _active_color_grade_modal, _color_grade_app_timer
        _unregister_app_timer(_color_grade_app_timer, log_label="color-grade")
        _color_grade_app_timer = None
        try:
            _cleanup_color_grade_session(context)
        except Exception:
            logger.exception("Unable to clean up the color-grade session")
        _active_color_grade_modal = None
        try:
            for win in context.window_manager.windows:
                for area in win.screen.areas:
                    area.tag_redraw()
        except Exception:
            logger.exception("Unable to refresh replaced color-grade images")


class BAS_OT_color_grade_apply(bpy.types.Operator):
    bl_idname = "bas.color_grade_apply"
    bl_label = "Apply & Render"
    bl_translation_context = OPS_TCTX

    def execute(self, context: bpy.types.Context):
        global _is_replace_image, _edit_task_id
        print(self.bl_idname, _is_replace_image, _edit_task_id)
        s = get_session(context)
        scene = s.work_scene
        win = find_window_by_key(s.session_window_key)
        if not s.active or not scene or not win or not s.image_path:
            return {"CANCELLED"}

        src_path = Path(s.image_path)
        if not src_path.exists():
            self.report({"ERROR"}, "Input image not found")
            return {"CANCELLED"}

        out_path = _build_color_grade_output_path(src_path)

        try:
            with bpy.context.temp_override(window=win, screen=win.screen, scene=scene):
                if set_color_grade_input_image(scene, s.image_path) is None:
                    self.report({"ERROR"}, "设置调色输入图片失败")
                    return {"CANCELLED"}
                _render_composited_to_path(scene, out_path.as_posix())
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        try:
            if _is_replace_image:
                _refresh_and_replace_images_by_source(src_path.as_posix(), out_path.as_posix())
        except Exception:
            pass

        self.replace_image_path_by_task_id(_edit_task_id, out_path)

        try:
            bpy.ops.bas.color_grade_cancel("INVOKE_DEFAULT")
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
        print("replace_image_path_by_task_id", task_id, image_path)
        history = StudioHistory.get_instance()
        if task_id:
            h = None
            for i in history.items:
                if i.task_id == task_id:
                    h = i
                    continue
            if h:
                for output in h.outputs:
                    if output[0].startswith("image/"):
                        output[1] = image_path.as_posix()
                        print("replace 找到了", type(image_path), image_path)
                        history.save_history()
                        return


class BAS_OT_color_grade_cancel(bpy.types.Operator):
    bl_idname = "bas.color_grade_cancel"
    bl_label = "Cancel"
    bl_translation_context = OPS_TCTX

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        return self.execute(context)

    def execute(self, context: bpy.types.Context):
        global _is_replace_image, _edit_task_id
        _is_replace_image = False
        _edit_task_id = None
        _cleanup_color_grade_session(context)
        return {"FINISHED"}


_CLASSES = (
    BAS_OT_color_grade_modal,
    BAS_OT_color_grade_apply,
    BAS_OT_color_grade_cancel,
)

register_classes, unregister_classes = bpy.utils.register_classes_factory(_CLASSES)


def register():
    register_classes()


def unregister():
    on_blender_quit_cleanup()
    unregister_classes()
