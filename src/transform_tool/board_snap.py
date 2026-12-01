"""Snap boards dragged or resized in board mode to the boards around them.

Rectangles live in the board plane: world X to the right and Z up, as board
mode looks along +Y at upright boards. A moved rectangle snaps on each axis to
the nearest edge or centre line of another board, or to a gap two neighbours
in the same row or column already keep. A resize keeps the aspect ratio and the
top-left corner and snaps to another board's height, width, right or bottom
edge. Distances are world units: the caller converts its screen threshold.
Pure functions only.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

EDGE = "edge"
GAP = "gap"
_CENTRES = frozenset({"center", "middle"})


@dataclass(frozen=True)
class Rect:
    name: str
    left: float
    bottom: float
    right: float
    top: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.top - self.bottom

    @property
    def center_x(self) -> float:
        return (self.left + self.right) * .5

    @property
    def center_z(self) -> float:
        return (self.bottom + self.top) * .5

    def moved(self, dx: float, dz: float) -> Rect:
        return Rect(self.name, self.left + dx, self.bottom + dz, self.right + dx, self.top + dz)


def union(name: str, rects: Sequence[Rect]) -> Rect:
    return Rect(name, min(r.left for r in rects), min(r.bottom for r in rects),
                max(r.right for r in rects), max(r.top for r in rects))


def _low(rect: Rect, axis: str) -> float:
    return rect.left if axis == "x" else rect.bottom


def _high(rect: Rect, axis: str) -> float:
    return rect.right if axis == "x" else rect.top


def _lines(rect: Rect, axis: str) -> tuple[tuple[str, float], ...]:
    if axis == "x":
        return ("left", rect.left), ("center", rect.center_x), ("right", rect.right)
    return ("bottom", rect.bottom), ("middle", rect.center_z), ("top", rect.top)


def in_line(a: Rect, b: Rect, axis: str) -> bool:
    """Whether ``a`` and ``b`` share a row (axis x: their heights overlap) or a column (axis z)."""
    if axis == "x":
        return min(a.top, b.top) - max(a.bottom, b.bottom) > 0.0
    return min(a.right, b.right) - max(a.left, b.left) > 0.0


@dataclass(frozen=True)
class Gap:
    """Neighbours in one row or column with nothing between them; ``first`` is the left or lower one."""
    first: Rect
    second: Rect
    size: float


def neighbour_gaps(statics: Sequence[Rect], axis: str) -> tuple[Gap, ...]:
    gaps = []
    for a in statics:
        for b in statics:
            if a is b or not in_line(a, b, axis) or _high(a, axis) > _low(b, axis):
                continue
            between = any(c is not a and c is not b and in_line(a, c, axis)
                          and _low(c, axis) >= _high(a, axis) and _high(c, axis) <= _low(b, axis) for c in statics)
            if not between:
                gaps.append(Gap(a, b, _low(b, axis) - _high(a, axis)))
    return tuple(gaps)


@dataclass(frozen=True)
class SnapField:
    """The still boards a drag snaps to and their neighbour gaps, measured once per drag."""
    statics: tuple[Rect, ...]
    gaps_x: tuple[Gap, ...]
    gaps_z: tuple[Gap, ...]

    @classmethod
    def of(cls, statics: Sequence[Rect]) -> SnapField:
        statics = tuple(statics)
        return cls(statics, neighbour_gaps(statics, "x"), neighbour_gaps(statics, "z"))


@dataclass(frozen=True)
class Snap:
    """One axis: an ``EDGE`` lines ``mover_line`` up with ``target_line`` at ``at``; a ``GAP`` repeats ``gap``."""
    axis: str
    delta: float
    kind: str
    target: Rect
    mover_line: str = ""
    target_line: str = ""
    at: float = 0.0
    gap: Gap | None = None
    side: str = ""


def snap_axis(mover: Rect, field: SnapField, axis: str, threshold: float) -> Snap | None:
    best: Snap | None = None
    for still in field.statics:
        for mover_line, value in _lines(mover, axis):
            for target_line, target in _lines(still, axis):
                if (mover_line in _CENTRES) != (target_line in _CENTRES):
                    continue
                delta = target - value
                if abs(delta) <= threshold and (best is None or abs(delta) < abs(best.delta)):
                    best = Snap(axis, delta, EDGE, still, mover_line, target_line, target)
    span = _high(mover, axis) - _low(mover, axis)
    for still in field.statics:
        if not in_line(mover, still, axis):
            continue
        for gap in field.gaps_x if axis == "x" else field.gaps_z:
            for delta, side in ((_low(still, axis) - gap.size - span - _low(mover, axis), "before"),
                                (_high(still, axis) + gap.size - _low(mover, axis), "after")):
                if abs(delta) > threshold:
                    continue
                # An equal gap wins a tie with an edge; between gaps only a clearly closer one wins.
                if best is not None and not (abs(delta) < abs(best.delta) - threshold * 1e-3
                                             or (best.kind == EDGE and abs(delta) <= abs(best.delta))):
                    continue
                low = _low(mover, axis) + delta
                high = low + span
                blocked = any(
                    other is not still and in_line(mover, other, axis) and (
                        (_low(other, axis) >= _high(still, axis) and _low(other, axis) < high) if side == "after"
                        else (_high(other, axis) <= _low(still, axis) and _high(other, axis) > low))
                    for other in field.statics)
                if not blocked:
                    best = Snap(axis, delta, GAP, still, gap=gap, side=side)
    return best


@dataclass(frozen=True)
class MoveSnap:
    rect: Rect
    x: Snap | None
    z: Snap | None

    @property
    def corner(self) -> tuple[float, float] | None:
        """Where two edges of one board meet the mover's corner, if they do."""
        x, z = self.x, self.z
        if (x is not None and z is not None and x.kind == EDGE and z.kind == EDGE and x.target is z.target
                and x.mover_line not in _CENTRES and z.mover_line not in _CENTRES):
            return x.at, z.at
        return None

    @property
    def snaps(self) -> tuple[Snap, ...]:
        return tuple(snap for snap in (self.x, self.z) if snap is not None)


def snap_move(mover: Rect, field: SnapField, threshold: float) -> MoveSnap:
    x = snap_axis(mover, field, "x", threshold)
    if x is not None:
        mover = mover.moved(x.delta, 0.0)
    z = snap_axis(mover, field, "z", threshold)
    if z is not None:
        mover = mover.moved(0.0, z.delta)
    return MoveSnap(mover, x, z)


@dataclass(frozen=True)
class SizeSnap:
    """``kind`` is height, width, right or bottom when the resize snapped to ``target``."""
    rect: Rect
    target: Rect | None = None
    kind: str = ""


@dataclass(frozen=True)
class Guide:
    """``line``: an alignment guide; ``measure``: a gap or size with end ticks; ``corner``: a diamond at ``start``."""
    kind: str
    start: tuple[float, float]
    end: tuple[float, float]


def move_guides(result: MoveSnap, margin: float) -> tuple[Guide, ...]:
    guides = []
    mover = result.rect
    for snap in result.snaps:
        still = snap.target
        if snap.kind == EDGE:
            if snap.axis == "x":
                guides.append(Guide("line", (snap.at, min(mover.bottom, still.bottom) - margin),
                                    (snap.at, max(mover.top, still.top) + margin)))
            else:
                guides.append(Guide("line", (min(mover.left, still.left) - margin, snap.at),
                                    (max(mover.right, still.right) + margin, snap.at)))
            continue
        gap = snap.gap
        if snap.axis == "x":
            z = (max(gap.first.bottom, gap.second.bottom) + min(gap.first.top, gap.second.top)) * .5
            guides.append(Guide("measure", (gap.first.right, z), (gap.second.left, z)))
            left, right = (still.right, mover.left) if snap.side == "after" else (mover.right, still.left)
            z = (max(mover.bottom, still.bottom) + min(mover.top, still.top)) * .5
            guides.append(Guide("measure", (left, z), (right, z)))
        else:
            x = (max(gap.first.left, gap.second.left) + min(gap.first.right, gap.second.right)) * .5
            guides.append(Guide("measure", (x, gap.first.top), (x, gap.second.bottom)))
            low, high = (still.top, mover.bottom) if snap.side == "after" else (mover.top, still.bottom)
            x = (max(mover.left, still.left) + min(mover.right, still.right)) * .5
            guides.append(Guide("measure", (x, low), (x, high)))
    corner = result.corner
    if corner is not None:
        guides.append(Guide("corner", corner, corner))
    return tuple(guides)


def size_guides(result: SizeSnap, margin: float) -> tuple[Guide, ...]:
    rect, still = result.rect, result.target
    if still is None:
        return ()
    if result.kind == "right":
        return (Guide("line", (rect.right, min(rect.bottom, still.bottom) - margin),
                      (rect.right, max(rect.top, still.top) + margin)),)
    if result.kind == "bottom":
        return (Guide("line", (min(rect.left, still.left) - margin, rect.bottom),
                      (max(rect.right, still.right) + margin, rect.bottom)),)
    if result.kind == "height":
        return tuple(Guide("measure", (item.right + margin, item.bottom), (item.right + margin, item.top))
                     for item in (still, rect))
    return tuple(Guide("measure", (item.left, item.bottom - margin), (item.right, item.bottom - margin))
                 for item in (still, rect))


@dataclass(frozen=True)
class StretchSnap:
    """A stretched selection: ``rect``, plus per axis the board it snapped to and how (``edge`` / ``size``)."""
    rect: Rect
    targets: tuple[tuple[str, Rect, str], ...] = ()


def stretched(start: Rect, sides: tuple[int, int], dx: float, dz: float, minimum: float, *,
              keep_ratio: bool = False, centred: bool = False) -> Rect:
    """``start`` with the sides ``sides`` (x, z: -1 left/bottom, +1 right/top, 0 still) moved by the pointer.

    The opposite side stays, or with ``centred`` (Alt) the centre, both sides
    moving; nothing gets smaller than ``minimum``. ``keep_ratio`` scales both
    axes by the larger relative pull; from an edge the other axis stays centred.
    """
    grow = 2.0 if centred else 1.0
    width, height = start.width, start.height
    if sides[0]:
        width = max(minimum, width + sides[0] * dx * grow)
    if sides[1]:
        height = max(minimum, height + sides[1] * dz * grow)
    if keep_ratio:
        across, up = width / start.width, height / start.height
        if sides[0] and sides[1]:
            factor = across if abs(across - 1.0) >= abs(up - 1.0) else up
        else:
            factor = across if sides[0] else up
        return scaled(start, sides, max(factor, minimum / start.width, minimum / start.height), centred=centred)
    if centred:
        cx, cz = start.center_x, start.center_z
        return Rect(start.name, cx - width * .5, cz - height * .5, cx + width * .5, cz + height * .5)
    left = start.left if sides[0] >= 0 else start.right - width
    bottom = start.bottom if sides[1] >= 0 else start.top - height
    return Rect(start.name, left, bottom, left + width, bottom + height)


def scaled(start: Rect, sides: tuple[int, int], factor: float, *, centred: bool = False) -> Rect:
    """``start`` scaled evenly by ``factor`` from the side opposite ``sides`` (or its centre, or an edge's middle)."""
    def place(low: float, high: float, side: int, size: float) -> tuple[float, float]:
        if centred or not side:
            middle = (low + high) * .5
            return middle - size * .5, middle + size * .5
        return (low, low + size) if side > 0 else (high - size, high)

    left, right = place(start.left, start.right, sides[0], start.width * factor)
    bottom, top = place(start.bottom, start.top, sides[1], start.height * factor)
    return Rect(start.name, left, bottom, right, top)


def snap_even(rect: Rect, start: Rect, sides: tuple[int, int], statics: Sequence[Rect], threshold: float,
              minimum: float, *, centred: bool = False) -> StretchSnap:
    """An even resize that snaps its size to another board's width or height, keeping the ratio."""
    best: tuple[float, float, Rect, str] | None = None
    for still in statics:
        for distance, factor, kind in ((still.width - rect.width, still.width / start.width, "width"),
                                       (still.height - rect.height, still.height / start.height, "height")):
            if abs(distance) <= threshold and (best is None or abs(distance) < abs(best[0])):
                best = (distance, factor, still, kind)
    if best is None:
        return StretchSnap(rect)
    _distance, factor, still, kind = best
    snapped = scaled(start, sides, max(factor, minimum / start.width, minimum / start.height), centred=centred)
    return StretchSnap(snapped, (("x" if kind == "width" else "z", still, "size"),))


def snap_stretch(rect: Rect, sides: tuple[int, int], statics: Sequence[Rect], threshold: float,
                 minimum: float) -> StretchSnap:
    """Snap each moved side to another board's edges and centre line, or to its width or height."""
    left, bottom, right, top = rect.left, rect.bottom, rect.right, rect.top
    targets = []
    for axis, side in (("x", sides[0]), ("z", sides[1])):
        if not side:
            continue
        moving = (right if side > 0 else left) if axis == "x" else (top if side > 0 else bottom)
        fixed = (left if side > 0 else right) if axis == "x" else (bottom if side > 0 else top)
        best: tuple[float, Rect, str] | None = None
        for still in statics:
            low, high = (still.left, still.right) if axis == "x" else (still.bottom, still.top)
            candidates = [(low, "edge"), (high, "edge"), ((low + high) * .5, "edge"),
                          (fixed + side * (high - low), "size")]
            for value, kind in candidates:
                distance = value - moving
                if abs(distance) <= threshold and (best is None or abs(distance) < abs(best[0])):
                    best = (distance, still, kind)
        if best is None:
            continue
        moved = moving + best[0]
        if axis == "x":
            right, left = (max(left + minimum, moved), left) if side > 0 else (right, min(right - minimum, moved))
        else:
            top, bottom = (max(bottom + minimum, moved), bottom) if side > 0 else (top, min(top - minimum, moved))
        targets.append((axis, best[1], best[2]))
    return StretchSnap(Rect(rect.name, left, bottom, right, top), tuple(targets))


def stretch_guides(result: StretchSnap, sides: tuple[int, int], margin: float) -> tuple[Guide, ...]:
    """A line along each snapped side, from the selection across the board it met."""
    rect, guides = result.rect, []
    for axis, still, _kind in result.targets:
        if axis == "x":
            at = rect.right if sides[0] > 0 else rect.left
            guides.append(Guide("line", (at, min(rect.bottom, still.bottom) - margin),
                                (at, max(rect.top, still.top) + margin)))
        else:
            at = rect.top if sides[1] > 0 else rect.bottom
            guides.append(Guide("line", (min(rect.left, still.left) - margin, at),
                                (max(rect.right, still.right) + margin, at)))
    return tuple(guides)
