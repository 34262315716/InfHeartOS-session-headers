"""Send the frame a video canvas shows right now to Agent Mode or a generation reference.

The frame is frozen at the click, decoded off the UI thread, then sent on as a
still image through the same scene actions Master Move uses, so every target
receives that frame and never the whole video.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import bpy

from ...i18n import _T
from ...logger import logger
from ...utils.asset_transfer import materialize_video_reference_payload
from ...utils.asset_video_preview import prepare_video_payloads_async
from ..gui.asset_drag_payload import AssetDragPayload, bundle_asset_payloads, iter_asset_payloads
from .input_hints import capture_input_hints

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from .models import SelectionSnapshot

# Menu target -> the scene action that receives the frame as an image.
FRAME_TARGET_ACTIONS: dict[str, str] = {
    "AGENT": "send_genesis",
    "IMAGE": "send_reference",
    "VIDEO": "prepare_video",
    "MODEL": "prepare_model",
}


def frame_payload(context: bpy.types.Context, prepared: AssetDragPayload) -> AssetDragPayload:
    """Turn the prepared video payload into still images of the frozen frames."""
    frames = bundle_asset_payloads(materialize_video_reference_payload(context, item)
                                   if item.media_kind == "video" else item
                                   for item in iter_asset_payloads(prepared))
    if frames is None:
        raise ValueError("Video preview is unavailable")
    return frames


def send_canvas_image(app: AIStudio, context: bpy.types.Context, objects: tuple[bpy.types.Object, ...],
                      target: str) -> None:
    """Deliver the still image of ``objects`` to ``target`` through its scene action.

    Raises ``ValueError``/``RuntimeError`` when the image cannot be captured.
    """
    snapshot = app.scene_actions.service.capture(context, objects=objects)
    app.scene_actions.start_move(snapshot, FRAME_TARGET_ACTIONS[target])


def send_current_video_frame(app: AIStudio, context: bpy.types.Context, objects: tuple[bpy.types.Object, ...],
                             target: str) -> None:
    """Freeze the displayed frame of ``objects`` now and deliver it to ``target`` once decoded.

    Raises ``ValueError``/``RuntimeError`` when the frame cannot be frozen at the click;
    later failures are reported to the user through the app.
    """
    action_id = FRAME_TARGET_ACTIONS[target]
    actions = app.scene_actions
    service = actions.service
    video = service.capture(context, objects=objects, input_hints=capture_input_hints(context, objects))
    released = [False]

    def release() -> None:
        if not released[0]:
            released[0] = True
            service.release(video)

    def fail(error: Exception) -> None:
        release()
        app.push_error_message(_T(str(error)))

    def deliver(live: bpy.types.Context, prepared: AssetDragPayload) -> None:
        try:
            frames = frame_payload(live, prepared)
        except Exception as error:
            logger.exception("Cannot freeze the current video frame")
            fail(error)
            return
        release()
        try:
            snapshot: SelectionSnapshot = service.capture(live, payload=frames)
        except (ValueError, RuntimeError, ReferenceError) as error:
            app.push_error_message(_T(str(error)))
            return
        actions.start_move(snapshot, action_id)

    try:
        prepare_video_payloads_async(app, video.payload, deliver, on_error=fail, on_cancel=release)
    except Exception:
        release()
        raise
