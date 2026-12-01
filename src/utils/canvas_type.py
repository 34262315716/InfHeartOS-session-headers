from __future__ import annotations

import bpy

CANVAS_TYPE_NONE = "NONE"
CANVAS_TYPE_IMAGE = "IMAGE"
CANVAS_TYPE_VIDEO = "VIDEO"
CANVAS_TYPE_WHITEBOARD = "WHITEBOARD"

# 视频平面对象上的自定义属性, 值为视频文件绝对路径。
VIDEO_PATH_PROP = "bas_video_path"
VIDEO_DURATION_PROP = "bas_video_duration"
VIDEO_WIDTH_PROP = "bas_video_width"
VIDEO_HEIGHT_PROP = "bas_video_height"
VIDEO_FPS_PROP = "bas_video_fps"

# A generation placeholder object (studio/gui/generation_proxies.py) carries its placeholder's id; a picture's or a
# clip's one is also marked a board, so the layer tools order it and the board tools snap it as a board. They live
# in the "Generation placeholder" collection, marked with PLACEHOLDER_COLLECTION_PROP.
PLACEHOLDER_PROP = "bas_generation_placeholder"
PLACEHOLDER_BOARD_PROP = "bas_generation_board"
PLACEHOLDER_COLLECTION_PROP = "bas_generation_placeholders"


def set_canvas_type(obj: bpy.types.Object | None, canvas_type: str) -> None:
    prop = getattr(obj, "blender_ai_studio_property", None) if obj else None
    if prop and hasattr(prop, "canvas_type"):
        prop.canvas_type = canvas_type


def is_canvas_object(obj: bpy.types.Object | None) -> bool:
    return bool(
        obj
        and obj.type == "MESH"
        and get_canvas_type(obj) != CANVAS_TYPE_NONE
    )


def is_placeholder_object(obj: bpy.types.Object | None) -> bool:
    """A generation placeholder object: where a generating result will land."""
    try:
        return obj is not None and bool(obj.get(PLACEHOLDER_PROP))
    except (ReferenceError, AttributeError, TypeError):
        return False


def is_board_placeholder(obj: bpy.types.Object | None) -> bool:
    """A picture's or a clip's generation placeholder object."""
    try:
        return is_placeholder_object(obj) and obj.type == "MESH" and bool(obj.get(PLACEHOLDER_BOARD_PROP))
    except (ReferenceError, AttributeError, TypeError):
        return False


def is_layer_object(obj: bpy.types.Object | None) -> bool:
    """A board the layer tools order and the board tools snap: a canvas, or a board's generation placeholder."""
    return is_canvas_object(obj) or is_board_placeholder(obj)


def is_image_canvas_object(obj: bpy.types.Object | None) -> bool:
    return is_canvas_object(obj) and get_canvas_type(obj) == CANVAS_TYPE_IMAGE


def is_video_canvas_object(obj: bpy.types.Object | None) -> bool:
    return is_canvas_object(obj) and get_canvas_type(obj) == CANVAS_TYPE_VIDEO


def is_whiteboard_canvas_object(obj: bpy.types.Object | None) -> bool:
    return is_canvas_object(obj) and get_canvas_type(obj) == CANVAS_TYPE_WHITEBOARD


def get_canvas_type(obj: bpy.types.Object | None) -> str:
    if obj is None:
        return CANVAS_TYPE_NONE
    try:
        prop = getattr(obj, "blender_ai_studio_property", None)
        return getattr(prop, "canvas_type", CANVAS_TYPE_NONE) if prop else CANVAS_TYPE_NONE
    except ReferenceError:
        return CANVAS_TYPE_NONE


def find_video_path(obj: bpy.types.Object | None) -> str | None:
    try:
        if obj is None:
            return None
        path = obj.get(VIDEO_PATH_PROP)
        return str(path) if path else None
    except ReferenceError:
        return None
