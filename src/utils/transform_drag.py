"""Whether a viewport transform drag runs, and which of a drag's objects still exist.

A drag (BAS Transform's move, turn, scale and stretch, board mode's snapping drags, Blender's own transforms) holds
its objects from the press to the release. Code that removes objects on a timer, such as the generation
placeholders' landing (``studio/component/generation_placeholder_view.py``), waits while one runs, so a dragged
placeholder is replaced where it was dropped. The drags themselves skip an object removed under them all the same.
"""
from __future__ import annotations

from collections.abc import Iterable

import bpy

# The add-on's drags that hold objects until the release.
TRANSFORM_DRAG_OPERATORS = frozenset({
    "bas.move_object", "bas.rotate_object", "bas.scale_object", "bas.stretch_object",
    "bas.board_snap_move", "bas.board_snap_stretch", "bas.transform_pro_translate",
})


def operator_identifier(bl_idname: str) -> str:
    """``TRANSFORM_OT_translate`` as ``transform.translate``; a Python idname stays as it is."""
    return bl_idname.lower().replace("_ot_", ".", 1)


def is_transform_drag(bl_idname: str) -> bool:
    identifier = operator_identifier(bl_idname)
    return identifier in TRANSFORM_DRAG_OPERATORS or identifier.startswith("transform.")


def transform_drag_running(window_manager: bpy.types.WindowManager | None) -> bool:
    """Whether a transform drag runs in any window."""
    if window_manager is None:
        return False
    try:
        return any(is_transform_drag(operator.bl_idname)
                   for window in window_manager.windows for operator in window.modal_operators)
    except ReferenceError:
        return False


def object_alive(obj: bpy.types.Object | None) -> bool:
    """False for None or an object whose data-block was removed."""
    if obj is None:
        return False
    try:
        obj.name
    except ReferenceError:
        return False
    return True


def live_objects(objects: Iterable[bpy.types.Object | None]) -> list[bpy.types.Object]:
    return [obj for obj in objects if object_alive(obj)]


__all__ = ["TRANSFORM_DRAG_OPERATORS", "is_transform_drag", "live_objects", "object_alive", "operator_identifier",
           "transform_drag_running"]
