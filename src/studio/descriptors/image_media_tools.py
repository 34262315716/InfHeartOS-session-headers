from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TYPE_CHECKING

import bpy

from ..core.asset_list import MediaType
from ..core.common import GenerationType
from ..core.image_asset import ImageSource
from ..core.media_asset import MediaSource
from ..core.media_formats import MEDIA_FORMATS
from ..core.pricing import PricingService
from ..clients.line_art_route import LINE_ART_RESOLUTION, LineArtPricing, extraction_channel, line_art_route
from ..gui.reference_drop_targets import freeze_reference_destination
from .base import PropertyType
from .media_tools import MediaTool, MediaToolRegistry, MediaToolTarget
from ...i18n import _T
from ...logger import logger
from ...ops.copy_material_image_to_clipboard import first_image_from_object_materials
from ...timer import Timer
from ...utils import get_pref, get_temp_folder, save_image_to_temp_folder
from ...utils.clipboard import read_clipboard, save_clipboard_image
from ...utils.render import (
    FRAME_RANGE_DEFAULT_RESOLUTION,
    FRAME_RANGE_MAX_FRAMES,
    FRAME_RANGE_MODE_TIME,
    BlenderRenderHelper,
    RenderType,
    capture_render_context,
    effective_scene_fps,
    frame_range_from_duration,
)

if TYPE_CHECKING:
    from ..studio import AIStudio, StudioWrapper


Translate = Callable[[str], str]
IMAGE_TARGET_PTYPES = (PropertyType.IMAGE_LIST, PropertyType.MEDIA_LIST)


def _default_translate(msg: str) -> str:
    return msg


_translate: Translate = _default_translate


def _asset_limit(target) -> int:
    return int(target.widget_def.get("limit") or 10)


def _persist_target_state(target) -> None:
    """Persist direct asset-list mutations made by toolbar actions."""
    persist = getattr(getattr(target, "adapter", None), "persist_state", None)
    if callable(persist):
        persist()


def _append_asset_path(target, path: str) -> None:
    assets = target.value
    if path not in assets:
        assets.append(path)
    assets.clamp(_asset_limit(target))
    _persist_target_state(target)


def line_art_tooltips(_target: MediaToolTarget, _wrapper: "StudioWrapper", app: "AIStudio") -> list[str]:
    prefs = get_pref()
    model_name = prefs.line_art_model
    channel = extraction_channel(model_name, prefs.line_art_channel_name)
    cost = LineArtPricing(model_name, channel).display(
        PricingService.get_instance(), {"resolution": LINE_ART_RESOLUTION},
    )
    return [
        _T("Image generation model: %s") % model_name,
        _T("Generation channel: %s") % (channel or _T("Default")),
        _T("Usage: 1 image at %s") % LINE_ART_RESOLUTION,
        _T("Costs %s credits") % cost,
        _T("Extract line art, color, and depth information from the current view"),
        _T("Then add results to the current image list"),
    ]


def fast_render_running(_target, wrapper: "StudioWrapper", _app: "AIStudio") -> bool:
    return bool(wrapper.get_fast_render_running(wrapper.model_name))


def three_view_running(_target, wrapper: "StudioWrapper", _app: "AIStudio") -> bool:
    return bool(wrapper.get_three_view_render_running(wrapper.model_name))


def line_art_running(_target, wrapper: "StudioWrapper", _app: "AIStudio") -> bool:
    return bool(wrapper.get_line_art_render_running(wrapper.model_name))


def execute_paste_image(target, _wrapper: "StudioWrapper", _app: "AIStudio"):
    target.adapter.on_image_action(target.widget_name, "paste_image")


def _append_clipboard_media_paths(target, app: "AIStudio", media_type: MediaType, paths: list[str]) -> None:
    accepted = tuple(MediaType(item) for item in target.accepted_media_types)
    if accepted and media_type not in accepted:
        app.push_error_message(_translate("Current media list does not accept %s") % _translate(media_type.value))
        return

    limit = target.widget_def.get("limit")
    type_limits = target.widget_def.get("type_limits")
    added = 0
    for path in paths:
        if path in target.value:
            continue
        if not target.value.can_add(media_type, limit=limit, type_limits=type_limits):
            break
        target.value.add(path, media_type=media_type)
        added += 1

    if added:
        _persist_target_state(target)

    if added <= 0:
        app.push_warning_message(_translate("No clipboard files were added"))


def _reference_audio_paths(app: "AIStudio", paths: list[str]) -> list[str]:
    """Clipboard audio usable as a generation reference; warns when MP3 / WAV filtering drops files."""
    supported = [path for path in paths if MEDIA_FORMATS.is_supported(path, "generation_reference")]
    if len(supported) < len(paths):
        app.push_warning_message(_translate("Audio references must be MP3 or WAV"))
    return supported


def execute_paste_media(target, _wrapper: "StudioWrapper", app: "AIStudio"):
    content = read_clipboard()
    if content.kind == "image":
        image_paths = content.image_file_paths
        if not image_paths and content.image_bytes:
            image_path = save_clipboard_image(content, get_temp_folder(prefix="paste_media_image"), prefix="paste_media_image")
            image_paths = [image_path] if image_path else []
        _append_clipboard_media_paths(target, app, MediaType.IMAGE, image_paths)
        return
    if content.kind == "video":
        _append_clipboard_media_paths(target, app, MediaType.VIDEO, content.video_file_paths)
        return
    if content.kind == "audio":
        audio_paths = _reference_audio_paths(app, content.audio_file_paths)
        if audio_paths:
            _append_clipboard_media_paths(target, app, MediaType.AUDIO, audio_paths)
        return
    app.push_error_message(_translate("Clipboard has no supported media file"))


def execute_camera_render_source(target, _wrapper: "StudioWrapper", _app: "AIStudio"):
    target.value.add_render_source(ImageSource.CAMERA)
    target.value.clamp(_asset_limit(target))
    _persist_target_state(target)


def execute_frame_render_source(target, _wrapper: "StudioWrapper", _app: "AIStudio"):
    target.value.add_render_source(ImageSource.FRAME)
    target.value.clamp(_asset_limit(target))
    _persist_target_state(target)


def _current_video_duration_seconds(wrapper: "StudioWrapper") -> int:
    client = getattr(wrapper, "studio_client", None)
    value = None
    if client is not None:
        get_value = getattr(client, "get_value", None)
        if callable(get_value):
            value = get_value("duration")
        if value is None:
            get_meta = getattr(client, "get_meta", None)
            meta = get_meta("duration") if callable(get_meta) else {}
            value = (meta or {}).get("default")
    try:
        return max(1, int(round(float(value))))
    except (TypeError, ValueError, OverflowError):
        return 4


def execute_video_frame_range_source(target, wrapper: "StudioWrapper", _app: "AIStudio"):
    scene = bpy.context.scene
    frame_start = min(int(scene.frame_start), int(scene.frame_end))
    render = scene.render
    fps = effective_scene_fps(render.fps, render.fps_base)
    maximum_duration = max(1, int(FRAME_RANGE_MAX_FRAMES / fps))
    duration_seconds = min(maximum_duration, _current_video_duration_seconds(wrapper))
    frame_start, frame_end = frame_range_from_duration(
        frame_start,
        duration_seconds,
        fps,
    )
    camera = scene.camera
    camera_name = camera.name if camera is not None and camera.type == "CAMERA" else ""
    target.value.add_render_source(
        MediaSource.VIDEO_FRAME_RANGE,
        media_type=MediaType.VIDEO,
        frame_start=frame_start,
        frame_end=frame_end,
        frame_range_mode=FRAME_RANGE_MODE_TIME,
        duration_seconds=float(duration_seconds),
        camera_name=camera_name,
        resolution=FRAME_RANGE_DEFAULT_RESOLUTION,
    )
    target.value.clamp(_asset_limit(target))
    _persist_target_state(target)


def execute_fast_render(target, wrapper: "StudioWrapper", app: "AIStudio"):
    destination_valid = freeze_reference_destination(app, target)
    logger.info("image_fast_render clicked")
    model_name = wrapper.model_name
    if wrapper.get_fast_render_running(model_name):
        logger.info("image_fast_render is already running, ignore click")
        app.push_warning_message(_translate("Fast render is already running"))
        return
    wrapper.set_fast_render_running(model_name, True)

    try:
        context_copy = capture_render_context()
    except Exception as e:
        logger.error("复制上下文失败: %s", e)
        wrapper.set_fast_render_running(model_name, False)
        app.push_error_message(_translate("Fast render failed"))
        return

    client = target.adapter

    def fast_render_job():
        helper = BlenderRenderHelper()
        image_path = None
        try:
            image_path = helper.render(RenderType.FAST_RENDER, context_copy, viewport=True)
        except Exception as e:
            logger.error("FastRender 失败: %s", e)
            Timer.put(
                lambda: app.push_error_message(
                    _translate("Scene Camera Not Found, Please add a camera and try again")
                )
            )
        finally:
            wrapper.set_fast_render_running(model_name, False)

        if not image_path:
            return

        def append_image():
            if not destination_valid():
                return
            try:
                _append_asset_path(target, image_path)
            except Exception as exc:
                logger.error("添加快速渲染结果到 asset list 失败: %s", exc)
                app.push_error_message(_translate("Fast render failed"))

        Timer.put(append_image)

    threading.Thread(target=fast_render_job, daemon=True).start()


def execute_three_view(target, wrapper: "StudioWrapper", app: "AIStudio"):
    destination_valid = freeze_reference_destination(app, target)
    logger.info("image_three_view_drawing clicked")
    model_name = wrapper.model_name
    if wrapper.get_three_view_render_running(model_name):
        logger.info("three_view_drawing is already running, ignore click")
        app.push_warning_message(_translate("Three-view render is already running"))
        return

    selected_object_names = [
        obj.name for obj in bpy.context.selected_objects if obj.type == "MESH"
    ]
    if not selected_object_names:
        logger.warning("No objects selected for three-view rendering")
        app.push_error_message(_translate("Please select at least one object for rendering"))
        return
    try:
        context_copy = capture_render_context()
    except Exception as e:
        logger.error("复制上下文失败: %s", e)
        app.push_error_message(_translate("Three-view render failed"))
        return

    wrapper.set_three_view_render_running(model_name, True)

    def three_view_job():
        helper = BlenderRenderHelper()
        view_paths = None
        try:
            view_paths = helper.render_three_views(context_copy, selected_object_names)
        except Exception as e:
            logger.error("ThreeViewRender 失败: %s", e)
            Timer.put(lambda: app.push_error_message(_translate("Three-view render failed")))
        finally:
            wrapper.set_three_view_render_running(model_name, False)

        if not view_paths:
            return

        def append_images():
            if not destination_valid():
                return
            try:
                for path in view_paths:
                    _append_asset_path(target, path)
            except Exception as exc:
                logger.error("添加三视图结果到 asset list 失败: %s", exc)
                app.push_error_message(_translate("Three-view render failed"))

        Timer.put(append_images)

    threading.Thread(target=three_view_job, daemon=True).start()


def execute_line_art(target: MediaToolTarget, wrapper: "StudioWrapper", app: "AIStudio") -> None:
    destination_valid = freeze_reference_destination(app, target)
    logger.info("image_line_art clicked")
    model_name = wrapper.model_name
    if wrapper.get_line_art_render_running(model_name):
        app.push_warning_message(_translate("Line art is already running"))
        logger.info("line_art is already running, ignore click")
        return

    wrapper.set_line_art_render_running(model_name, True)
    prefs = get_pref()
    prompt = prefs.line_art_prompt
    try:
        with line_art_route(app, prefs.line_art_model, prefs.line_art_channel_name):
            item, _task = app.client.add_line_art_task(
                prompt, app.state, resolution=LINE_ART_RESOLUTION,
            )
    except Exception as exc:
        wrapper.set_line_art_render_running(model_name, False)
        logger.exception("Line art task submission failed")
        app.push_error_message(str(exc))
        return

    def poll_line_art_job() -> float | None:
        if not item.is_finished():
            return 1.0
        wrapper.set_line_art_render_running(model_name, False)
        if not destination_valid():
            return
        image_path = item.get_output_file_image()
        if image_path:
            _append_asset_path(target, image_path)
        else:
            logger.error("Line art result is empty")
            app.push_error_message(_translate("No line art was generated. Check the console logs and contact the developers."))

    bpy.app.timers.register(poll_line_art_job)


def execute_canvas_import(target, wrapper: "StudioWrapper", app: "AIStudio"):
    logger.info("image_from_canvas clicked")
    images = target.value
    limit = _asset_limit(target)

    mat_images = [first_image_from_object_materials(obj) for obj in bpy.context.selected_objects]
    mat_images = [img for img in mat_images if img]
    if not mat_images:
        app.push_warning_message(_translate("Select at least one canvas"))
        return
    if len(mat_images) + len(images) > limit:
        app.push_warning_message(_translate("Number of images exceeds the limit, only %d more can be added") % (limit - len(images)))
        return

    temp_dir = get_temp_folder(prefix="bas_canvas", suffix="_img")
    try:
        for img in mat_images:
            image_path = save_image_to_temp_folder(img, temp_dir)
            if not image_path:
                continue
            _append_asset_path(target, image_path)
    except Exception as exc:
        logger.error("添加画布渲染结果到 asset list 失败: %s", exc)
        app.push_error_message(_translate("Failed to load canvas as image"))


IMAGE_MEDIA_TOOLS = (
    MediaTool(
        id="image_paste",
        icon="media/paste",
        title="Paste Image",
        produces_media_type=MediaType.IMAGE,
        execute=execute_paste_image,
        tooltips=("Paste clipboard image into the current image list",),
        target_ptypes=(PropertyType.IMAGE_LIST,),
    ),
    MediaTool(
        id="media_paste",
        icon="media/paste",
        title="Paste Media",
        produces_media_type=(MediaType.IMAGE, MediaType.VIDEO, MediaType.AUDIO),
        execute=execute_paste_media,
        tooltips=("Paste clipboard image, video, or audio into the current media list",),
        target_ptypes=(PropertyType.MEDIA_LIST,),
    ),
    MediaTool(
        id="render_source_camera",
        icon="media/camera",
        title="Camera Render",
        produces_media_type=MediaType.IMAGE,
        execute=execute_camera_render_source,
        tooltips=(
            "Add a camera render source",
            "Automatically renders the active camera when submitting",
            "Equivalent to the compositing result",
        ),
        target_ptypes=IMAGE_TARGET_PTYPES,
    ),
    MediaTool(
        id="render_source_frame",
        icon="media/frame",
        title="Frame Render",
        produces_media_type=MediaType.IMAGE,
        execute=execute_frame_render_source,
        tooltips=(
            "Add a frame render source",
            "Automatically renders the current viewport of the selected frame when submitting",
        ),
        target_ptypes=IMAGE_TARGET_PTYPES,
    ),
    MediaTool(
        id="render_source_video_frame_range",
        icon="media/video_frame_range",
        title="Frame Range",
        produces_media_type=MediaType.VIDEO,
        execute=execute_video_frame_range_source,
        tooltips=(
            "Add a video frame range render source",
            "Renders the selected Blender frame range to MP4 before submitting",
            "Click the virtual reference to adjust its frame range and render mode",
        ),
        generation_categories=(GenerationType.VIDEO,),
        target_ptypes=(PropertyType.MEDIA_LIST,),
    ),
    MediaTool(
        id="image_fast_render",
        icon="media/fast_render",
        title="Fast Render",
        produces_media_type=MediaType.IMAGE,
        execute=execute_fast_render,
        tooltips=(
            "Quickly render the current viewport to an image",
            "Then add it to the current image list",
        ),
        running_checker=fast_render_running,
        target_ptypes=IMAGE_TARGET_PTYPES,
    ),
    MediaTool(
        id="image_three_view_drawing",
        icon="media/three_view",
        title="Three-View Render",
        produces_media_type=MediaType.IMAGE,
        execute=execute_three_view,
        tooltips=(
            "Render three views for currently selected objects",
            "Each model must contain at least one face",
            "(Multiple objects are supported)",
        ),
        running_checker=three_view_running,
        generation_categories=(GenerationType.IMAGE, GenerationType.VIDEO),
        target_ptypes=IMAGE_TARGET_PTYPES,
    ),
    MediaTool(
        id="image_line_art",
        icon="media/line_art",
        title="CtrlNet Decon",
        produces_media_type=MediaType.IMAGE,
        execute=execute_line_art,
        tooltip_builder=line_art_tooltips,
        running_checker=line_art_running,
        generation_categories=(GenerationType.IMAGE, GenerationType.VIDEO),
        target_ptypes=IMAGE_TARGET_PTYPES,
    ),
    MediaTool(
        id="image_from_canvas",
        icon="media/from_canvas",
        title="Load Canvas as Image",
        produces_media_type=MediaType.IMAGE,
        execute=execute_canvas_import,
        tooltips=("Convert Canvas into Image as Image Asset",),
        target_ptypes=IMAGE_TARGET_PTYPES,
    ),
)


def register_image_media_tools(translate: Translate) -> None:
    global _translate
    _translate = translate
    for tool in IMAGE_MEDIA_TOOLS:
        MediaToolRegistry.register(tool)
