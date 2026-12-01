"""Read-only click-time media/view hints for later main-thread capture.

Reading a hint never acquires a player, opens a decoder, changes playback or
allocates a preview file. Existing displayed pixels are retained by reference;
the player replaces frame objects rather than modifying their pixel buffers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from types import MappingProxyType
from typing import Mapping

from .models import FrozenViewport


_AUTO_PLAYER = object()


@dataclass(frozen=True)
class VideoInputHint:
    path: str
    index: int
    timestamp: float
    frame: object = field(default=None, compare=False, hash=False)


@dataclass(frozen=True)
class FrozenInputHints:
    viewport: FrozenViewport
    videos: Mapping[int, VideoInputHint]
    scene_identity: int

    def __post_init__(self):
        object.__setattr__(self, "videos", MappingProxyType(dict(self.videos)))


def _absolute_path(path):
    import bpy
    return bpy.path.abspath(str(path or "")) if path else ""


def _same_path(first, second):
    return os.path.normcase(os.path.normpath(first)) == os.path.normcase(os.path.normpath(second))


def _position(value, default=-1.0):
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        return default
    return value if math.isfinite(value) and value >= 0.0 else default


def capture_viewport(context):
    space = getattr(context, "space_data", None)
    view = getattr(context, "region_data", None) or getattr(space, "region_3d", None)
    if view is None:
        return FrozenViewport()
    return FrozenViewport(tuple(view.view_rotation), tuple(view.view_location),
        float(view.view_distance), str(view.view_perspective), float(getattr(space, "lens", 50.0)),
        float(getattr(view, "view_camera_zoom", 0.0)), tuple(getattr(view, "view_camera_offset", (0.0, 0.0))))


def _timeline_frame(context, obj):
    """Read movie node timing only; no Image.update or dependency evaluation."""
    for slot in getattr(obj, "material_slots", ()):
        material = getattr(slot, "material", None)
        tree = getattr(material, "node_tree", None)
        for node in getattr(tree, "nodes", ()):
            image = getattr(node, "image", None)
            if getattr(node, "type", "") != "TEX_IMAGE" or getattr(image, "source", "") != "MOVIE":
                continue
            user = node.image_user
            index = int(context.scene.frame_current) - int(user.frame_start) + int(user.frame_offset)
            duration = max(1, int(user.frame_duration))
            return index % duration if user.use_cyclic else max(0, min(index, duration - 1))
    return 0


def _video_hint(context, obj, path, player):
    # _states.get and _displayed_frames.get are cached reads. Public state_for
    # and displayed_frame_time may create/open state and are not used here.
    state = getattr(player, "_states", {}).get(obj.as_pointer()) if player is not None else None
    if state is not None and _same_path(str(state.path), path):
        frame = state.frame
        timestamp = _position(getattr(frame, "pts", None)) if frame is not None else _position(state.position)
        if timestamp >= 0:
            index = max(0, int(getattr(frame, "frame_index", round(timestamp * _position(state.fps, 24.0)))))
            return VideoInputHint(path, index, timestamp, frame)
    # Saved board positions are a read-only fallback for a player that has
    # never opened. A previous file's persisted position must not leak across
    # a source-path replacement.
    source = str(obj.get("bas_video_position_source", "") or "")
    source_path = source.rsplit("|", 2)[0] if source.count("|") >= 2 else ""
    same_source = not source_path or _same_path(source_path, path)
    timestamp = _position(obj.get("bas_video_position")) if same_source else -1.0
    displayed = getattr(player, "_displayed_frames", {}).get(obj.name) if player is not None else None
    if displayed and _same_path(str(displayed[0]), path):
        index = max(0, int(displayed[1]))
    elif timestamp >= 0:
        fps = _position(obj.get("bas_video_fps"), 24.0) or 24.0
        index = max(0, round(timestamp * fps))
    else:
        index = _timeline_frame(context, obj)
    return VideoInputHint(path, index, timestamp)


def capture_input_hints(context, objects, *, player=_AUTO_PLAYER):
    """Sample just selected hierarchies and the current viewport, without I/O."""
    from ...utils.canvas_type import find_video_path, get_canvas_type
    if player is _AUTO_PLAYER:
        from ..gui.scene_video_player import ScenePlaneVideoPlayer
        player = ScenePlaneVideoPlayer._instance
    videos, seen = {}, set()
    for root in tuple(objects):
        for obj in (root, *getattr(root, "children_recursive", ())):
            pointer = int(obj.as_pointer())
            if pointer in seen:
                continue
            seen.add(pointer)
            if get_canvas_type(obj) != "VIDEO":
                continue
            uid = int(getattr(obj, "session_uid", 0))
            path = _absolute_path(find_video_path(obj))
            if not uid or not path:
                raise ValueError("The video source changed; choose the asset again")
            videos[uid] = _video_hint(context, obj, path, player)
    return FrozenInputHints(capture_viewport(context), videos, int(context.scene.as_pointer()))


def validate_input_hints(context, hints):
    if not isinstance(hints, FrozenInputHints) or int(context.scene.as_pointer()) != hints.scene_identity:
        raise ValueError("The source scene changed; select the asset again")


def video_hint_for(context, obj, hints):
    """Reject changed identities or paths instead of capturing a newer source."""
    from ...utils.canvas_type import find_video_path, get_canvas_type
    validate_input_hints(context, hints)
    hint = hints.videos.get(int(getattr(obj, "session_uid", 0)))
    if (hint is None or get_canvas_type(obj) != "VIDEO"
            or not _same_path(_absolute_path(find_video_path(obj)), hint.path)):
        raise ValueError("The video source changed; choose the asset again")
    return hint
