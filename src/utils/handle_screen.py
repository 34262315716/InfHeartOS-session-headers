"""Where the transform tool's handles are on screen, for the Studio surfaces that must not cover them.

The handle gizmo groups publish the screen rectangles of what they drew at
their last redraw (region pixels, y up, per area). The Studio reads them in its
own coordinates: the activity island fades over them and lets the pointer
through to them, and the selection toolbar and the object rail place
themselves elsewhere. Pure bookkeeping: no drawing and no bpy data.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from time import monotonic

Point = tuple[float, float]
Box = tuple[float, float, float, float]

# A handle's reach beyond the points it was published with (pixels at UI scale 1): the hover slack
# around the ring band, the arrow and the squares.
REACH = 12.0
# A group that stopped drawing leaves its last rectangles for at most this long.
FRESH_SECONDS = 1.0


@dataclass(frozen=True)
class HandleBoxes:
    """``boxes`` are (left, bottom, right, top) in region pixels; ``stamp`` the time they were drawn."""
    boxes: tuple[Box, ...]
    stamp: float


_PUBLISHED: dict[tuple[int, str], HandleBoxes] = {}


def box_around(points: Iterable[Point], reach: float) -> Box | None:
    """The rectangle around ``points``, grown by ``reach`` on every side; None without points."""
    xs, ys = [], []
    for x, y in points:
        xs.append(x)
        ys.append(y)
    if not xs:
        return None
    return (min(xs) - reach, min(ys) - reach, max(xs) + reach, max(ys) + reach)


def publish(area: int, owner: str, boxes: Sequence[Box], now: float | None = None) -> None:
    """Replace what ``owner`` (a gizmo group) drew in ``area``; an empty ``boxes`` clears it."""
    key = (area, owner)
    if boxes:
        _PUBLISHED[key] = HandleBoxes(tuple(boxes), monotonic() if now is None else now)
    else:
        _PUBLISHED.pop(key, None)


def clear(area: int, owner: str) -> None:
    _PUBLISHED.pop((area, owner), None)


def boxes(area: int, now: float | None = None) -> tuple[Box, ...]:
    """Every handle rectangle drawn in ``area`` within the last ``FRESH_SECONDS``."""
    now = monotonic() if now is None else now
    return tuple(box for (key_area, _owner), value in _PUBLISHED.items()
                 if key_area == area and now - value.stamp <= FRESH_SECONDS for box in value.boxes)


def to_studio(box: Box, region_height: float, scale: float) -> Box:
    """A region-pixel rectangle as Studio (ImGui) coordinates: (x, y, width, height), y down."""
    left, bottom, right, top = box
    scale = max(scale, 1e-6)
    return (left / scale, (region_height - top) / scale, (right - left) / scale, (top - bottom) / scale)


def overlaps(rect: Box, others: Iterable[Box]) -> bool:
    """Whether the Studio rectangle ``rect`` (x, y, width, height) meets any of ``others`` (same form)."""
    x, y, width, height = rect
    return any(x < ox + ow and x + width > ox and y < oy + oh and y + height > oy for ox, oy, ow, oh in others)


def contains(point: Point, rects: Iterable[Box]) -> bool:
    """Whether the Studio point lies in any of the Studio rectangles ``rects`` (x, y, width, height)."""
    px, py = point
    return any(x <= px <= x + width and y <= py <= y + height for x, y, width, height in rects)


def reset() -> None:
    _PUBLISHED.clear()
