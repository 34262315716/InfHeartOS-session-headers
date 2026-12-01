import os
from pathlib import Path

import bpy

from ..i18n import OPS_TCTX, PROP_TCTX
from ..logger import logger
from ..studio.scene_actions.video_frame_send import FRAME_TARGET_ACTIONS, send_canvas_image, send_current_video_frame
from ..utils.canvas_type import find_video_path, is_canvas_object, is_video_canvas_object
from ..utils.sequencer_tracks import add_video_to_sequencer_track, iter_sequence_strips
from ..utils.wm_windows import find_area_window, open_editor_window, resolve_host_window
from .canvas_to_reference import _resolve_ai_studio_app
from .copy_material_image_to_clipboard import has_still_material_image

_SEQUENCER_PREVIEW = "SEQUENCER_PREVIEW"


def _raise_video_editor_window() -> None:
    try:
        from threading import Thread

        from ..utils.window import foreground_video_editor_window

        def _raise():
            from time import sleep

            sleep(0.05)
            foreground_video_editor_window()

        Thread(target=_raise, daemon=True).start()
    except Exception:
        logger.exception("Failed to raise the video editor window")


def _video_already_in_tracks(scene: bpy.types.Scene, video_path: str) -> bool:
    seq_editor = scene.sequence_editor
    if seq_editor is None:
        return False
    abs_path = bpy.path.abspath(video_path)
    for strip in iter_sequence_strips(seq_editor):
        strip_filepath = getattr(strip, "filepath", "")
        if strip_filepath and bpy.path.abspath(strip_filepath) == abs_path:
            return True
    return False


def open_video_editor_window(*, dedicated: bool = False, host=None) -> bool:
    """确保有一个可见的视频编辑器区域; 没有则新开窗口切换过去。"""
    if not open_editor_window("SEQUENCE_EDITOR", dedicated=dedicated, host=host):
        return False
    _raise_video_editor_window()
    return True


def _area_space(area):
    spaces = getattr(area, "spaces", None)
    if not spaces:
        return None
    active = getattr(spaces, "active", None)
    if active is not None:
        return active
    try:
        return spaces[0]
    except (IndexError, TypeError):
        return None


def _area_region(area, region_type: str = "WINDOW"):
    regions = getattr(area, "regions", None)
    if not regions:
        return None
    for region in regions:
        if getattr(region, "type", None) == region_type:
            return region
    try:
        return regions[0]
    except (IndexError, TypeError):
        return None


def _sequencer_override(window, area) -> dict:
    override = {}
    if window is not None:
        override["window"] = window
    if area is not None:
        override["area"] = area
    space = _area_space(area)
    if space is not None:
        override["space_data"] = space
    region = _area_region(area, "WINDOW")
    if region is not None:
        override["region"] = region
    return override


def _call_operator(operator, override: dict, **kwargs):
    try:
        with bpy.context.temp_override(**override):
            return operator("EXEC_DEFAULT", False, **kwargs)
    except TypeError:
        with bpy.context.temp_override(**override):
            return operator("EXEC_DEFAULT", **kwargs)


def set_sequencer_preview_view(area) -> bool:
    """Show sequencer + preview, matching SpaceSequenceEditor.view_type."""
    space = _area_space(area)
    if space is None:
        return False
    try:
        space.view_type = _SEQUENCER_PREVIEW
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        logger.exception("Unable to set sequencer view_type to SEQUENCER_PREVIEW")
        return False
    return getattr(space, "view_type", None) == _SEQUENCER_PREVIEW


def movie_strip_add_kwargs(video_path: str) -> dict:
    path = Path(video_path)
    directory = str(path.parent)
    if directory and not directory.endswith(("/", "\\")):
        directory += os.sep
    return {
        "filepath": str(path),
        "directory": directory,
        "files": [{"name": path.name}],
        "relative_path": False,
        "show_multiview": False,
        "frame_start": 1,
        "channel": 1,
        "fit_method": "FIT",
        "adjust_playback_rate": True,
    }


def ensure_workspace_sequencer_scene(window, area):
    """Create/assign WorkSpace.sequencer_scene (Blender 5 VSE no longer uses scene.sequence_editor alone)."""
    workspace = getattr(window, "workspace", None)
    if workspace is None:
        logger.error("Sequencer window has no workspace")
        return None
    existing = getattr(workspace, "sequencer_scene", None)
    if existing is not None:
        return existing

    override = _sequencer_override(window, area)
    try:
        _call_operator(bpy.ops.scene.new_sequencer_scene, override)
    except Exception:
        logger.exception("scene.new_sequencer_scene failed")

    existing = getattr(workspace, "sequencer_scene", None)
    if existing is not None:
        return existing

    try:
        scene = bpy.data.scenes.new("Sequencer")
        workspace.sequencer_scene = scene
        create = getattr(scene, "sequence_editor_create", None)
        if callable(create):
            create()
        return scene
    except Exception:
        logger.exception("Unable to assign workspace.sequencer_scene")
        return None


def add_history_movie_strip(window, area, scene, video_path: str) -> bool:
    if scene is None:
        return False
    if _video_already_in_tracks(scene, video_path):
        return True

    override = _sequencer_override(window, area)
    override["scene"] = scene
    try:
        result = _call_operator(
            bpy.ops.sequencer.movie_strip_add,
            override,
            **movie_strip_add_kwargs(video_path),
        )
        if result and "FINISHED" in result:
            return True
        logger.error("sequencer.movie_strip_add returned %s", result)
    except Exception:
        logger.exception("sequencer.movie_strip_add failed")

    return add_video_to_sequencer_track(scene, video_path, frame_start=1) is not None


def setup_history_video_editor(window, area, video_path: str) -> bool:
    """Preview view + sequencer scene + movie strip in the dedicated VSE window."""
    if window is None or area is None:
        return False
    if not set_sequencer_preview_view(area):
        return False
    scene = ensure_workspace_sequencer_scene(window, area)
    if scene is None:
        return False
    if not add_history_movie_strip(window, area, scene, video_path):
        return False
    _raise_video_editor_window()
    return True


def open_history_video_editor(video_path: str, *, host=None) -> bool:
    if not open_video_editor_window(dedicated=True, host=host):
        return False
    window, area = find_area_window("SEQUENCE_EDITOR", dedicated=True)
    return setup_history_video_editor(window, area, video_path)


def _add_history_video_strip(scene, video_path: str) -> bool:
    if scene is None:
        return False
    if _video_already_in_tracks(scene, video_path):
        return True
    return add_video_to_sequencer_track(scene, video_path) is not None


def _start_window_timer_modal(operator, context):
    operator._timer = None
    host = resolve_host_window()
    context.window_manager.modal_handler_add(operator)
    try:
        operator._timer = context.window_manager.event_timer_add(1 / 60, window=host)
    except TypeError:
        operator._timer = context.window_manager.event_timer_add(1 / 60)
    return {"RUNNING_MODAL", "PASS_THROUGH"}


def _remove_window_timer(operator, context):
    timer = getattr(operator, "_timer", None)
    if timer is not None:
        try:
            context.window_manager.event_timer_remove(timer)
        except Exception:
            pass
        operator._timer = None


class BAS_OT_open_video_editor(bpy.types.Operator):
    bl_idname = "bas.open_video_editor"
    bl_label = "Open Video Editor"
    bl_description = "Open a video sequence editor window"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    def invoke(self, context, event):
        return self.execute(context)

    def execute(self, context):
        if not open_video_editor_window():
            self.report({"ERROR"}, bpy.app.translations.pgettext("Unable to open video editor"))
            return {"CANCELLED"}
        return {"FINISHED"}


class BAS_OT_edit_history_in_video_editor(bpy.types.Operator):
    bl_idname = "bas.edit_history_in_video_editor"
    bl_label = "Edit in Video Editor"
    bl_description = "Add the video to a sequencer track and open the video editor"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", options={"HIDDEN", "SKIP_SAVE"})
    run_count: bpy.props.IntProperty(default=0, options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        self._timer = None
        self.run_count = 0
        video_path = (self.filepath or "").strip()
        if not video_path:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Video path not found"))
            return {"CANCELLED"}

        window, _area = find_area_window("SEQUENCE_EDITOR", dedicated=True)
        if window is None and not open_video_editor_window(dedicated=True):
            logger.error("Unable to open SEQUENCE_EDITOR window")
            self.report({"ERROR"}, bpy.app.translations.pgettext("Unable to open video editor"))
            return {"CANCELLED"}

        return _start_window_timer_modal(self, context)

    def modal(self, context, event):
        if getattr(event, "type", None) not in {"TIMER", "TIMER0"}:
            return {"PASS_THROUGH"}
        result = self.execute(context)
        if "FINISHED" in result or "CANCELLED" in result:
            _remove_window_timer(self, context)
        return result

    def cancel(self, context):
        _remove_window_timer(self, context)

    def execute(self, context):
        video_path = (self.filepath or "").strip()
        if not video_path:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Video path not found"))
            return {"CANCELLED"}

        window, _area = find_area_window("SEQUENCE_EDITOR", dedicated=True)
        if window is None:
            if getattr(self, "_timer", None) is None:
                if not open_video_editor_window(dedicated=True):
                    logger.error("Unable to open SEQUENCE_EDITOR window")
                    self.report({"ERROR"}, bpy.app.translations.pgettext("Unable to open video editor"))
                    return {"CANCELLED"}
                window, _area = find_area_window("SEQUENCE_EDITOR", dedicated=True)
            if window is None:
                self.run_count += 1
                if self.run_count > 20:
                    logger.error("No dedicated SEQUENCE_EDITOR window")
                    self.report({"ERROR"}, bpy.app.translations.pgettext("Unable to open video editor"))
                    return {"CANCELLED"}
                return {"RUNNING_MODAL"}

        if not setup_history_video_editor(window, _area, video_path):
            self.run_count += 1
            if self.run_count > 20:
                logger.error("Unable to configure SEQUENCER_PREVIEW for %s", video_path)
                self.report({"ERROR"}, bpy.app.translations.pgettext("Unable to add video to track"))
                return {"CANCELLED"}
            return {"RUNNING_MODAL"}
        self.report({"INFO"}, bpy.app.translations.pgettext("Video sent to track"))
        return {"FINISHED"}


class BAS_OT_add_history_video_to_track(bpy.types.Operator):
    bl_idname = "bas.add_history_video_to_track"
    bl_label = "Send Video to Track"
    bl_description = "Add a history video file to a free sequencer track"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        self._timer = None
        return _start_window_timer_modal(self, context)

    def modal(self, context, event):
        if getattr(event, "type", None) not in {"TIMER", "TIMER0"}:
            return {"PASS_THROUGH"}
        result = self.execute(context)
        _remove_window_timer(self, context)
        return result

    def cancel(self, context):
        _remove_window_timer(self, context)

    def execute(self, context):
        video_path = (self.filepath or "").strip()
        if not video_path:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Video path not found"))
            return {"CANCELLED"}
        if not _add_history_video_strip(context.scene, video_path):
            self.report({"ERROR"}, bpy.app.translations.pgettext("Unable to add video to track"))
            return {"CANCELLED"}
        self.report({"INFO"}, bpy.app.translations.pgettext("Video sent to track"))
        return {"FINISHED"}


def _collect_video_canvas_paths(context) -> list[str]:
    paths: list[str] = []
    seen: set[str] = set()
    targets = [context.active_object, *getattr(context, "selected_objects", [])]
    for obj in targets:
        if not is_video_canvas_object(obj):
            continue
        video_path = find_video_path(obj)
        if video_path and video_path not in seen:
            seen.add(video_path)
            paths.append(video_path)
    return paths


def _frame_source_object(context: bpy.types.Context) -> bpy.types.Object | None:
    """The clicked video canvas: the active object, else the first selected one."""
    for obj in (context.active_object, *(context.selected_objects or ())):
        if obj is not None and is_video_canvas_object(obj) and find_video_path(obj):
            return obj
    return None


def _image_source_object(context: bpy.types.Context) -> bpy.types.Object | None:
    """The clicked image canvas: the active object, else the first selected one."""
    for obj in (context.active_object, *(context.selected_objects or ())):
        if obj is not None and is_canvas_object(obj) and has_still_material_image(obj):
            return obj
    return None


class BAS_OT_send_video_frame(bpy.types.Operator):
    bl_idname = "bas.send_video_frame"
    bl_label = "Send Current Frame"
    bl_description = "Send the frame the video canvas shows now, or the image canvas's image, as an image"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    target: bpy.props.EnumProperty(
        items=(
            ("AGENT", "Agent", "Attach the current frame to Agent Mode"),
            ("IMAGE", "Image Reference", "Add the current frame to the image references"),
            ("VIDEO", "Video Reference", "Use the current frame as a video generation reference"),
            ("MODEL", "3D Reference", "Use the current frame as a 3D model generation reference"),
        ),
        default="IMAGE",
        options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )

    TARGET_TIPS = {
        "AGENT": "Attach the current frame to Agent Mode",
        "IMAGE": "Add the current frame to the image references",
        "VIDEO": "Use the current frame as a video generation reference",
        "MODEL": "Use the current frame as a 3D model generation reference",
    }

    @classmethod
    def description(cls, _context: bpy.types.Context, properties: bpy.types.OperatorProperties) -> str:
        tip = cls.TARGET_TIPS.get(properties.target, cls.bl_description)
        return bpy.app.translations.pgettext_tip(tip)

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return _frame_source_object(context) is not None or _image_source_object(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = _frame_source_object(context)
        image_obj = None if obj is not None else _image_source_object(context)
        if obj is None and image_obj is None:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Video path not found"))
            return {"CANCELLED"}
        app = _resolve_ai_studio_app()
        if app is None:
            self.report({"ERROR"}, bpy.app.translations.pgettext("InfHeartOS is unavailable"))
            return {"CANCELLED"}
        if self.target not in FRAME_TARGET_ACTIONS:
            return {"CANCELLED"}
        try:
            if obj is not None:
                send_current_video_frame(app, context, (obj,), self.target)
            else:
                send_canvas_image(app, context, (image_obj,), self.target)
        except (ValueError, RuntimeError, ReferenceError) as error:
            self.report({"ERROR"}, bpy.app.translations.pgettext(str(error)))
            return {"CANCELLED"}
        return {"FINISHED"}


class BAS_OT_send_video_canvas_to_track(bpy.types.Operator):
    bl_idname = "bas.send_video_canvas_to_track"
    bl_label = "Send Video to Track"
    bl_description = "Add the selected video canvas to a free sequencer track"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    open_editor: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})
    skip_existing: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return bool(_collect_video_canvas_paths(context))

    def execute(self, context):
        paths = _collect_video_canvas_paths(context)
        if not paths:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Video path not found"))
            return {"CANCELLED"}

        added = 0
        for video_path in paths:
            if self.skip_existing and _video_already_in_tracks(context.scene, video_path):
                continue
            if add_video_to_sequencer_track(context.scene, video_path) is not None:
                added += 1

        if self.open_editor:
            open_video_editor_window(dedicated=True)

        if added == 0 and not self.skip_existing:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Unable to add video to track"))
            return {"CANCELLED"}
        if added:
            self.report({"INFO"}, bpy.app.translations.pgettext("Video sent to track"))
        return {"FINISHED"}
