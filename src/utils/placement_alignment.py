"""Where a placed object rests and whether it follows the surface under the pointer.

Shared by the place tool, import-and-place and asset drops. ``AUTO`` follows
model surfaces and keeps objects upright on boards and the ground; ``ALWAYS``
follows every surface; ``OFF`` keeps everything upright. A board under the
pointer never swallows an upright object: it stands in front of the board,
on whatever lies below in perspective and at the pointer's height in board
mode. Everything but ``floor_below`` is pure: mathutils values and flags.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import bpy
from mathutils import Vector

from .canvas_type import is_layer_object

SURFACE_GROUND = "ground"
SURFACE_MODEL = "model"
SURFACE_BOARD = "board"
ALIGN_MODES = ("AUTO", "ALWAYS", "OFF")
_UP = Vector((0.0, 0.0, 1.0))
# Clearance between an upright object and the board it stands in front of.
BOARD_CLEARANCE = 0.01


def surface_kind(obj: bpy.types.Object | None) -> str:
    if obj is None:
        return SURFACE_GROUND
    return SURFACE_BOARD if is_layer_object(obj) else SURFACE_MODEL


def follows_surface(mode: str, kind: str, *, flipped: bool = False) -> bool:
    """Whether the up axis follows the hit normal; ``flipped`` is the one-drag C toggle."""
    follow = mode == "ALWAYS" or (mode == "AUTO" and kind == SURFACE_MODEL)
    return follow != flipped


def facing_normal(normal: Vector, ray_direction: Vector) -> Vector:
    """The hit face's normal turned toward the viewer (single-sided faces report either side)."""
    normal = normal.normalized() if normal.length_squared > 1e-12 else _UP.copy()
    return -normal if normal.dot(ray_direction) > 0.0 else normal


def half_depth(points: Iterable[Vector], direction: Vector) -> float:
    """Half the extent of ``points`` along ``direction`` (a unit vector)."""
    values = [point.dot(direction) for point in points]
    return (max(values) - min(values)) * .5 if values else 0.0


def face_frame(front: Vector) -> tuple[Vector, Vector, Vector]:
    """X, Y and Z axes of a picture whose face (local -Y) looks along ``front``, kept as upright as the wall allows."""
    front = front.normalized() if front.length_squared > 1e-12 else Vector((0.0, -1.0, 0.0))
    up = _UP - front * front.dot(_UP)
    up = up.normalized() if up.length_squared > 1e-8 else Vector((0.0, 1.0, 0.0))
    back = -front
    return back.cross(up).normalized(), back, up


def sticks_to_face(kind: str, picture: bool, front: Vector) -> bool:
    """A picture over an upright model face sticks to it like a poster instead of standing out of it."""
    return picture and kind == SURFACE_MODEL and abs(front.z) <= 0.7


# A view closer to level than this (the sine of its angle to the ground) slides in an upright plane instead.
LEVEL_SINE = 0.1736


def slide_normal(view_direction: Vector) -> Vector:
    """The plane a plain drag slides in: the ground, or an upright plane facing the view when that is nearly level."""
    flat = Vector((view_direction.x, view_direction.y, 0.0))
    if abs(view_direction.z) >= LEVEL_SINE or flat.length_squared < 1e-12:
        return _UP.copy()
    return -flat.normalized()


def ground_point(origin: Vector, direction: Vector) -> Vector | None:
    """Where a pointer ray over empty space meets the ground (Z = 0); None above the horizon or along it."""
    return ray_plane(origin, direction, Vector((0.0, 0.0, 0.0)), _UP)


def ray_plane(origin: Vector, direction: Vector, point: Vector, normal: Vector) -> Vector | None:
    """Where the pointer ray meets the plane through ``point``; None when it runs along it or meets it behind the view."""
    facing = direction.dot(normal)
    if abs(facing) < 1e-4:
        return None
    distance = (point - origin).dot(normal) / facing
    if distance <= 0.0 or distance > 1e5:
        return None
    return origin + direction * distance


def floor_below(context: bpy.types.Context, point: Vector) -> Vector | None:
    """The first surface straight below ``point``; hide the moving objects before calling."""
    hit, location, _normal, _index, _obj, _matrix = context.scene.ray_cast(
        context.view_layer.depsgraph, point + Vector((0.0, 0.0, 1e-3)), Vector((0.0, 0.0, -1.0)))
    return location if hit else None


@dataclass(frozen=True)
class Rest:
    """``location`` is the anchor point; ``normal`` the up axis; ``push`` moves the object out by its depth."""
    location: Vector
    normal: Vector
    follows: bool
    kind: str
    push: Vector | None = None


def resolve_rest(kind: str, follows: bool, location: Vector, normal: Vector, ray_direction: Vector, *,
                 floor: Vector | None = None, board_mode: bool = False) -> Rest:
    """Resolve where an object rests from one ray hit.

    For an upright object over a board, ``floor`` is the surface point found
    under the board's front (None when nothing is below: the world floor at
    Z = 0 is used if the board is above it). Board mode keeps the pointer's
    height, as the board wall is the layout plane there.
    """
    front = facing_normal(normal, ray_direction)
    if kind == SURFACE_BOARD and abs(front.z) > 0.7:
        # A board lying flat is a floor: objects rest on it like on the ground.
        kind = SURFACE_GROUND if not follows else SURFACE_MODEL
    if kind == SURFACE_BOARD and not follows:
        flat = Vector((front.x, front.y, 0.0))
        push = flat.normalized() if flat.length_squared > 1e-8 else front
        anchor = location.copy()
        if not board_mode:
            if floor is not None:
                anchor.z = floor.z
            elif anchor.z > 0.0:
                anchor.z = 0.0
        return Rest(anchor, _UP.copy(), False, kind, push)
    up = facing_normal(normal, ray_direction) if follows and kind != SURFACE_GROUND else _UP.copy()
    return Rest(location.copy(), up, follows and kind != SURFACE_GROUND, kind)
