"""Where a dropped asset will land, computed before anything is imported.

Pure geometry over ``mathutils.Vector`` that mirrors ``ops/asset_drop.py``: a
model rests its bounding-box bottom centre on the placement location, a
picture stands on its bottom edge, and layers and face-stuck pictures are
centred on the pointer. ``spin`` turns the asset about Z first (the wheel's
turn while dragging), ``align`` then tips the result about the location by the
shortest turn from Z to the surface normal, ``push`` moves an upright object
out in front of a board and ``ground`` lifts anything below Z = 0, as the drop
itself does. Sizes come from metadata only (picture aspect, a recorded model
size), so drawing the preview never loads geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from mathutils import Vector

from .placement_alignment import BOARD_CLEARANCE, half_depth

_UP = Vector((0.0, 0.0, 1.0))
# The contact ring's radius as a share of the footprint's longer side, as in the place tool's overlay.
RING_SHARE = 0.35
# A model whose size is not known yet shows a dashed ring of this radius.
UNKNOWN_RADIUS = 0.25
# A picture dropped on a board starts at this share of the board's height.
LAYER_SHARE = 0.6
# The front marker on the contact ring, as shares of the ring's radius: where its base and tip sit and its half width.
FRONT_BASE, FRONT_TIP, FRONT_HALF = 1.06, 1.36, .16
# Edges of ``LandingPreview.box`` as corner index pairs.
BOX_EDGES = ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7))


@dataclass(frozen=True)
class LandingPreview:
    """World-space geometry of a drop: a contact ring, a size box or a picture, and the guides that explain it.

    ``box`` holds 8 corners (bit 1: +X, bit 2: +Y, bit 4: +Z of the asset's own
    box), ``quad`` a picture's bottom-left, bottom-right, top-right and top-left
    corners. ``stem`` runs along a followed surface's normal; ``link`` joins the
    resting point to the pointer's hit on a board the asset stands in front of.
    A zero ``ring_radius`` draws no ring. ``front`` is a small triangle on the
    ring pointing where the asset faces (its -Y), shown while the wheel can turn it.
    """

    ring_center: Vector
    ring_normal: Vector
    ring_radius: float
    ring_dashed: bool = False
    box: tuple[Vector, ...] = ()
    quad: tuple[Vector, ...] = ()
    stem: tuple[Vector, Vector] | None = None
    link: tuple[Vector, Vector] | None = None
    front: tuple[Vector, Vector, Vector] | None = None


def rotate(vector: Vector, axis: Vector, angle: float) -> Vector:
    """``vector`` turned by ``angle`` about the unit ``axis`` (Rodrigues)."""
    cosine, sine = math.cos(angle), math.sin(angle)
    return vector * cosine + axis.cross(vector) * sine + axis * (axis.dot(vector) * (1.0 - cosine))


def tip(vector: Vector, normal: Vector) -> Vector:
    """``vector`` turned by the shortest rotation that takes Z to ``normal``."""
    normal = normal.normalized() if normal.length_squared > 1e-12 else _UP.copy()
    axis = _UP.cross(normal)
    if axis.length_squared < 1e-18:
        return vector.copy() if normal.z > 0.0 else rotate(vector, Vector((1.0, 0.0, 0.0)), math.pi)
    return rotate(vector, axis.normalized(), math.acos(max(-1.0, min(1.0, normal.z))))


def ring_points(center: Vector, normal: Vector, radius: float, segments: int = 48) -> list[Vector]:
    """A circle of ``radius`` around ``center`` in the plane facing ``normal``."""
    normal = normal.normalized() if normal.length_squared > 1e-12 else _UP.copy()
    tangent = normal.orthogonal().normalized()
    bitangent = normal.cross(tangent)
    step = 2.0 * math.pi / segments
    return [center + (tangent * math.cos(index * step) + bitangent * math.sin(index * step)) * radius
            for index in range(segments)]


def ring_radius(points: list[Vector], normal: Vector) -> float:
    """The contact ring's radius for an asset whose corners are ``points``, resting on a surface facing ``normal``."""
    normal = normal.normalized() if normal.length_squared > 1e-12 else _UP.copy()
    tangent = normal.orthogonal().normalized()
    bitangent = normal.cross(tangent)
    extents = [max(p.dot(axis) for p in points) - min(p.dot(axis) for p in points) for axis in (tangent, bitangent)]
    return max(max(extents) * RING_SHARE, 1e-3)


def box_corners(size: tuple[float, float, float]) -> list[Vector]:
    """A model's box with its bottom centre at the origin, in ``LandingPreview.box`` order."""
    half_x, half_y, height = abs(size[0]) * .5, abs(size[1]) * .5, abs(size[2])
    return [Vector((half_x if index & 1 else -half_x, half_y if index & 2 else -half_y, height if index & 4 else 0.0))
            for index in range(8)]


def picture_corners(width: float, height: float) -> list[Vector]:
    """An upright picture facing -Y, standing on its bottom edge's centre: bottom-left, bottom-right, top-right, top-left."""
    half = abs(width) * .5
    return [Vector((-half, 0.0, 0.0)), Vector((half, 0.0, 0.0)), Vector((half, 0.0, abs(height))),
            Vector((-half, 0.0, abs(height)))]


def _rest(points: list[Vector], location: Vector, normal: Vector, *, align: bool, push: Vector | None,
          ground: bool, spin: float = 0.0) -> tuple[list[Vector], Vector]:
    """Points of an asset standing on ``location`` after turning, tipping, pushing and lifting; and the moved location."""
    turned = [rotate(point, _UP, spin) for point in points] if spin else points
    placed = [location + (tip(point, normal) if align else point) for point in turned]
    anchor = location.copy()
    if push is not None:
        offset = push * (half_depth(placed, push) + BOARD_CLEARANCE)
        placed = [point + offset for point in placed]
        anchor = anchor + offset
    if ground:
        lowest = min(point.z for point in placed)
        if lowest < 0.0:
            lift = Vector((0.0, 0.0, -lowest))
            placed = [point + lift for point in placed]
            anchor = anchor + lift
    return placed, anchor


def front_marker(center: Vector, up: Vector, spin: float, radius: float, *, align: bool
                 ) -> tuple[Vector, Vector, Vector]:
    """A triangle just outside the contact ring pointing where the asset faces: its tip, then its base corners."""
    facing = rotate(Vector((0.0, -1.0, 0.0)), _UP, spin)
    if align:
        facing = tip(facing, up)
    side = up.cross(facing)
    side = side.normalized() if side.length_squared > 1e-12 else Vector((1.0, 0.0, 0.0))
    base = center + facing * (radius * FRONT_BASE)
    return (center + facing * (radius * FRONT_TIP), base + side * (radius * FRONT_HALF),
            base - side * (radius * FRONT_HALF))


def _guides(anchor: Vector, up: Vector, radius: float, *, align: bool, pointer: Vector | None
            ) -> tuple[tuple[Vector, Vector] | None, tuple[Vector, Vector] | None]:
    stem = None
    if align and up.z < 0.995:
        stem = (anchor.copy(), anchor + up * max(radius, UNKNOWN_RADIUS * .5) * 1.6)
    link = (anchor.copy(), pointer.copy()) if pointer is not None else None
    return stem, link


def model_landing(location: Vector, normal: Vector, size: tuple[float, float, float] | None, *, align: bool,
                  push: Vector | None = None, pointer: Vector | None = None, ground: bool = False,
                  spin: float | None = None) -> LandingPreview:
    """A model resting on ``location``; with no known ``size`` only a dashed ring.

    ``spin`` is the wheel's turn; None means the wheel cannot turn this drop, so no front marker shows.
    """
    up = normal.normalized() if align and normal.length_squared > 1e-12 else _UP.copy()
    turn = spin or 0.0
    if size is None or max(abs(value) for value in size) <= 1e-9:
        anchor = location + push * BOARD_CLEARANCE if push is not None else location.copy()
        stem, link = _guides(anchor, up, UNKNOWN_RADIUS, align=align, pointer=pointer)
        front = front_marker(anchor, up, turn, UNKNOWN_RADIUS, align=align) if spin is not None else None
        return LandingPreview(anchor, up, UNKNOWN_RADIUS, True, stem=stem, link=link, front=front)
    box, anchor = _rest(box_corners(size), location, up, align=align, push=push, ground=ground, spin=turn)
    # The ring keeps the unturned footprint's size, so it does not pulse while the wheel turns the box.
    radius = ring_radius([tip(point, up) if align else point for point in box_corners(size)], up)
    stem, link = _guides(anchor, up, radius, align=align, pointer=pointer)
    front = front_marker(anchor, up, turn, radius, align=align) if spin is not None else None
    return LandingPreview(anchor, up, radius, box=tuple(box), stem=stem, link=link, front=front)


def picture_landing(location: Vector, normal: Vector, width: float, height: float, *, align: bool,
                    push: Vector | None = None, pointer: Vector | None = None, ground: bool = False,
                    spin: float | None = None) -> LandingPreview:
    """A new board standing on ``location`` as the drop places it; ``spin`` as in ``model_landing``."""
    up = normal.normalized() if align and normal.length_squared > 1e-12 else _UP.copy()
    turn = spin or 0.0
    quad, anchor = _rest(picture_corners(width, height), location, up, align=align, push=push, ground=ground,
                         spin=turn)
    radius = ring_radius([tip(point, up) if align else point for point in picture_corners(width, height)], up)
    stem, link = _guides(anchor, up, radius, align=align, pointer=pointer)
    front = front_marker(anchor, up, turn, radius, align=align) if spin is not None else None
    return LandingPreview(anchor, up, radius, quad=tuple(quad), stem=stem, link=link, front=front)


def wall_picture_landing(center: Vector, axes: tuple[Vector, Vector, Vector], width: float,
                         height: float) -> LandingPreview:
    """A picture centred on ``center`` in the frame ``axes`` (X, Y, Z): a layer in front of a board or one stuck to a face."""
    x_axis, y_axis, z_axis = axes
    half_width, half_height = abs(width) * .5, abs(height) * .5
    quad = tuple(center + x_axis * (sx * half_width) + z_axis * (sz * half_height)
                 for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)))
    # The ring normal records the face's front (local -Y) for callers; a zero radius draws no ring.
    return LandingPreview(center.copy(), -y_axis, 0.0, quad=quad)


def picture_size(aspect: float) -> tuple[float, float]:
    """Width and height of a new board for a picture of ``aspect`` (width / height): the long edge is one metre."""
    aspect = aspect if aspect > 1e-6 and math.isfinite(aspect) else 1.0
    return (1.0, 1.0 / aspect) if aspect >= 1.0 else (aspect, 1.0)
