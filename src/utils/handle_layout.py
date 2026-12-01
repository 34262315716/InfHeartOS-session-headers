"""The transform tool's handles on screen and what a scale drag does with the pointer.

Pure geometry in region pixels (y up, as Blender's region coordinates): the
raise arrow's shape, which box handles show and keep clear of the ring and the
arrow, hit tests, and the per-axis factors of a drag (even, free or about the
centre).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

Point = tuple[float, float]

# The raise arrow in pixels at UI scale 1: it starts this far out from the top centre, leaving the top face's
# stretch dot (6.5 px, reached within 9 px) clear; it is this long, its shaft as thick as the rotate ring's band.
ARROW_GAP = 16.0
ARROW_LENGTH = 38.0
ARROW_SHAFT = 5.0
ARROW_HEAD_WIDTH = 16.0
ARROW_HEAD_LENGTH = 13.0
# Blender's slack around a gizmo's shape when hovering.
HIT_SLACK = 3.0


def _segment_distance(point: Point, start: Point, end: Point) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = dx * dx + dy * dy
    t = 0.0 if length <= 1e-12 else max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length))
    return math.hypot(point[0] - (start[0] + dx * t), point[1] - (start[1] + dy * t))


def clearance(point: Point, top: Point, ring: Sequence[Point], arrow: tuple[Point, Point] | None) -> float:
    """The distance from ``point`` to the nearest other handle: the ring's polyline, the arrow or the top centre."""
    nearest = math.hypot(point[0] - top[0], point[1] - top[1])
    for start, end in zip(ring, ring[1:]):
        nearest = min(nearest, _segment_distance(point, start, end))
    if arrow is not None:
        nearest = min(nearest, _segment_distance(point, *arrow))
    return nearest


def raise_arrow(top: Point, up: Point, scale: float = 1.0) -> tuple[Point, Point, tuple[Point, ...], tuple[Point, ...]]:
    """The raise arrow's base, tip, shaft quad and head triangle in region pixels.

    ``top`` is the selection's top centre on screen and ``up`` the screen
    direction of its up axis there (any length); ``scale`` is the UI scale.
    """
    length = math.hypot(*up)
    ux, uy = (up[0] / length, up[1] / length) if length > 1e-9 else (0.0, 1.0)
    nx, ny = -uy, ux

    def at(along: float, side: float) -> Point:
        return (top[0] + (ux * along + nx * side) * scale, top[1] + (uy * along + ny * side) * scale)

    start, end = ARROW_GAP, ARROW_GAP + ARROW_LENGTH
    neck = end - ARROW_HEAD_LENGTH
    half_shaft, half_head = ARROW_SHAFT * .5, ARROW_HEAD_WIDTH * .5
    shaft = (at(start, half_shaft), at(neck, half_shaft), at(neck, -half_shaft), at(start, -half_shaft))
    head = (at(end, 0.0), at(neck, half_head), at(neck, -half_head))
    return at(start, 0.0), at(end, 0.0), shaft, head


def arrow_hit(point: Point, top: Point, up: Point, scale: float = 1.0) -> bool:
    """Whether ``point`` is on the raise arrow or within ``HIT_SLACK`` of it."""
    base, tip, _shaft, _head = raise_arrow(top, up, scale)
    dx, dy = tip[0] - base[0], tip[1] - base[1]
    length = math.hypot(dx, dy)
    if length <= 1e-9:
        return False
    along = ((point[0] - base[0]) * dx + (point[1] - base[1]) * dy) / length
    across = abs((point[0] - base[0]) * dy - (point[1] - base[1]) * dx) / length
    slack = HIT_SLACK * scale
    if along < -slack or along > length + slack:
        return False
    neck = length - ARROW_HEAD_LENGTH * scale
    if along <= neck:
        return across <= ARROW_SHAFT * .5 * scale + slack
    # The head narrows from its full width at the neck to a point at the tip.
    share = max(0.0, min(1.0, (length - along) / (ARROW_HEAD_LENGTH * scale)))
    return across <= ARROW_HEAD_WIDTH * .5 * scale * share + slack


# ---------------------------------------------------------------------------
# Stretch handles on the selection's box (shown while Alt is held)
# ---------------------------------------------------------------------------

# Handles closer than this (pixels at UI scale 1) to one already kept are dropped.
STRETCH_DEDUPE = 16.0
# On-screen size of the box (the diagonal of its projected corners) below which only corners remain, and none.
STRETCH_CORNERS_ONLY = 90.0
STRETCH_NONE = 45.0
# Hover reach in pixels at UI scale 1: corner squares and face dots by their centre, edge bars by their segment.
STRETCH_REACH = 9.0
EDGE_REACH = 6.0
EDGE_HALF = 9.0
# An axis shorter on screen than this share of the longest one holds still while dragging (it points at the view).
EDGE_ON_SHARE = .2
# The smallest stretch factor; Ctrl snaps to whole tenths of at least one tenth.
MIN_FACTOR = .01
_KIND_ORDER = {"corner": 0, "face": 1, "edge": 2}


@dataclass(frozen=True)
class StretchHandle:
    """``sides`` is -1, 0 or +1 per box axis: the box side the handle sits on; 0 for axes it does not stretch."""
    kind: str
    sides: tuple[int, int, int]

    @property
    def axes(self) -> tuple[int, ...]:
        return tuple(axis for axis in range(3) if self.sides[axis])

    def share(self, axis: int) -> float:
        """Where the handle sits along ``axis`` as a share of the box (0, ½ or 1)."""
        return .5 if not self.sides[axis] else (1.0 if self.sides[axis] > 0 else 0.0)


def stretch_handles() -> tuple[StretchHandle, ...]:
    """All 26 handles of a box: 8 corners, 6 faces and 12 edges, in that order."""
    corners = tuple(StretchHandle("corner", (sx, sy, sz)) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))
    faces = tuple(StretchHandle("face", tuple(side if axis == face else 0 for axis in range(3)))
                  for face in range(3) for side in (-1, 1))
    edges = []
    for along in range(3):
        first, second = (axis for axis in range(3) if axis != along)
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                sides = [0, 0, 0]
                sides[first], sides[second] = s1, s2
                edges.append(StretchHandle("edge", tuple(sides)))
    return corners + faces + tuple(edges)


def handle_visible(handle: StretchHandle, faces_seen: dict[tuple[int, int], bool],
                   flat: Sequence[bool] = (False, False, False)) -> bool:
    """Whether a handle lies on a face the view sees; ``faces_seen`` maps (axis, side) to that.

    A face of a flat axis (``flat``: the box has no depth along it) has nothing to stretch.
    """
    if handle.kind == "face":
        axis = handle.axes[0]
        return not flat[axis] and faces_seen.get((axis, handle.sides[axis]), False)
    return any(faces_seen.get((axis, handle.sides[axis]), False) for axis in handle.axes)


def stretched_sides(handle: StretchHandle, flat: Sequence[bool]) -> tuple[int, int, int]:
    """The handle's sides without the flat axes, which cannot stretch."""
    return tuple(0 if flat[axis] else side for axis, side in enumerate(handle.sides))


def keep_stretch_handles(candidates: Sequence[tuple[int, str, Point]], span: float, *,
                         scale: float = 1.0) -> list[int]:
    """Indices of the handles to show, from ``(index, kind, screen point)`` of the visible ones.

    Corners come first, then faces, then edges; a handle within ``STRETCH_DEDUPE``
    of one already kept is dropped. A box smaller than ``STRETCH_CORNERS_ONLY`` on
    screen (``span``) keeps only corners, smaller than ``STRETCH_NONE`` none.
    """
    if span < STRETCH_NONE * scale:
        return []
    ordered = sorted(candidates, key=lambda item: _KIND_ORDER[item[1]])
    if span < STRETCH_CORNERS_ONLY * scale:
        ordered = [item for item in ordered if item[1] == "corner"]
    kept: list[tuple[int, Point]] = []
    for index, _kind, point in ordered:
        if all(math.hypot(point[0] - other[0], point[1] - other[1]) >= STRETCH_DEDUPE * scale for _i, other in kept):
            kept.append((index, point))
    return [index for index, _point in kept]


# A scale handle closer than this (pixels at UI scale 1) to the ring or the arrow gives way. The up face's dot keeps
# its place: it sits on the top centre, inside the ring and below the lifted arrow (``ARROW_GAP``).
STRETCH_CLEAR = 18.0
# A face dot this close (pixels) to the top centre is the up face's own.
UP_DOT = 1.5


def beside_main_handles(candidates: Sequence[tuple[int, str, Point]], top: Point, ring: Sequence[Point],
                        arrow: tuple[Point, Point] | None, *, scale: float = 1.0) -> list[tuple[int, str, Point]]:
    """The scale handles that stay beside the ring and the arrow: those clear of them, and the up face's dot on
    the top centre."""
    kept = []
    for item in candidates:
        point = item[2]
        up_dot = item[1] == "face" and math.dist(point, top) <= UP_DOT * scale
        clear = clearance(point, top, ring, arrow) >= STRETCH_CLEAR * scale
        if up_dot or clear:
            kept.append(item)
    return kept


def stretch_hit(kind: str, centre: Point, direction: Point, location: Point, scale: float = 1.0) -> bool:
    """Whether ``location`` is on a stretch handle drawn at ``centre`` (an edge bar runs along ``direction``)."""
    if kind == "edge":
        length = math.hypot(*direction) or 1.0
        ux, uy = direction[0] / length, direction[1] / length
        half = EDGE_HALF * scale
        start = (centre[0] - ux * half, centre[1] - uy * half)
        end = (centre[0] + ux * half, centre[1] + uy * half)
        return _segment_distance(location, start, end) <= EDGE_REACH * scale
    reach = STRETCH_REACH * scale
    if kind == "corner":
        return abs(location[0] - centre[0]) <= reach and abs(location[1] - centre[1]) <= reach
    return math.hypot(location[0] - centre[0], location[1] - centre[1]) <= reach


def _solve(matrix: list[list[float]], values: list[float]) -> list[float]:
    """Gauss-Jordan elimination with partial pivoting for the small systems ``stretch_factors`` builds."""
    size = len(values)
    rows = [row[:] + [value] for row, value in zip(matrix, values)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(rows[row][column]))
        rows[column], rows[pivot] = rows[pivot], rows[column]
        if abs(rows[column][column]) < 1e-12:
            return [0.0] * size
        for row in range(size):
            if row != column:
                ratio = rows[row][column] / rows[column][column]
                rows[row] = [a - ratio * b for a, b in zip(rows[row], rows[column])]
    return [rows[row][size] / rows[row][row] for row in range(size)]


def keeps_ratio(sides: Sequence[int], shift: bool, *, corners_even: bool = True,
                flat: Sequence[bool] | None = None) -> bool:
    """Whether a drag on the handle at ``sides`` scales evenly.

    A corner (every unflat axis moving) scales evenly by default and Shift
    frees it; with ``corners_even`` off (the "Free" preference) the reverse.
    An edge or a face stretches its own axes and Shift scales it evenly, as
    Figma does.
    """
    if is_corner(sides, flat):
        return corners_even != bool(shift)
    return bool(shift)


def is_corner(sides: Sequence[int], flat: Sequence[bool] | None = None) -> bool:
    """Whether ``sides`` (one per axis, 0 where the handle does not move it) moves every unflat axis, at least two."""
    axes = [axis for axis in range(len(sides)) if not (flat and flat[axis])]
    return len(axes) >= 2 and all(sides[axis] for axis in axes)


def even_factors(factors: Sequence[float], sides: Sequence[int], flat: Sequence[bool]) -> tuple[float, ...]:
    """One factor for every unflat axis: the moving axis pulled furthest from 1 sets it."""
    moving = [factors[axis] for axis in range(len(factors)) if sides[axis]]
    if not moving:
        return tuple(factors)
    factor = max(moving, key=lambda value: abs(value - 1.0))
    return tuple(1.0 if flat[axis] else factor for axis in range(len(factors)))


def stretch_factors(screen_axes: Sequence[Point | None], extents: Sequence[float], sides: Sequence[int],
                    drag: Point, *, snap: bool = False, centred: bool = False) -> tuple[float, float, float]:
    """The box's scale factor per axis for a pointer moved by ``drag`` pixels from where the handle was grabbed.

    ``screen_axes`` holds, per stretched axis, the pixels one world unit along
    that axis moves the handle on screen. The axes' moves are those whose screen
    motion best matches the pointer's (damped least squares), so a handle
    follows the pointer; an axis nearly edge-on to the view holds still. A side
    moves outward with a positive move, so the opposite side stays put; with
    ``centred`` (Alt) the opposite side moves out as well, so the size changes
    twice as fast about the centre. Ctrl (``snap``) rounds to whole tenths.
    """
    stretched = [axis for axis in range(3) if sides[axis] and extents[axis] > 1e-9 and screen_axes[axis]]
    lengths = {axis: math.hypot(*screen_axes[axis]) for axis in stretched}
    longest = max(lengths.values(), default=0.0)
    used = [axis for axis in stretched if longest > 1e-9 and lengths[axis] >= longest * EDGE_ON_SHARE]
    rate = 2.0 if centred else 1.0
    dx, dy = drag[0] * rate, drag[1] * rate
    moves = [0.0, 0.0, 0.0]
    if used:
        damping = longest * longest * 1e-3
        jac = [screen_axes[axis] for axis in used]
        normal = [[a[0] * b[0] + a[1] * b[1] + (damping if i == j else 0.0) for j, b in enumerate(jac)]
                  for i, a in enumerate(jac)]
        solved = _solve(normal, [a[0] * dx + a[1] * dy for a in jac])
        for axis, move in zip(used, solved):
            moves[axis] = move
    factors = []
    for axis in range(3):
        if axis not in stretched:
            factors.append(1.0)
            continue
        factor = (extents[axis] + sides[axis] * moves[axis]) / extents[axis]
        factor = max(.1, round(factor * 10.0) / 10.0) if snap else factor
        factors.append(max(MIN_FACTOR, factor))
    return factors[0], factors[1], factors[2]


def box_corner_index(sides: Sequence[int]) -> int:
    """The corner of a box at ``sides`` (-1 or +1 per axis): bit 1 is +X, bit 2 +Y, bit 4 +Z."""
    return (sides[0] > 0) | (sides[1] > 0) << 1 | (sides[2] > 0) << 2
