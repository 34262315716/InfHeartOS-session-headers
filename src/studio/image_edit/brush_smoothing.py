"""Photoshop-style stroke smoothing: a lazy string between cursor and brush tip."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .brush_settings import BrushSettings


# String length at 100% smoothing, in screen pixels.
STRING_SCREEN_PIXELS = 96.0
# Easing time constant at 100% smoothing, in seconds.
EASE_SECONDS = 0.35
_MOVE_EPSILON = 0.01
_SNAP_EPSILON = 0.05

Point = tuple[float, float]


class StrokeSmoother:
    """Turns raw cursor samples (document px) into the smoothed brush tip path."""

    def __init__(self, smoothing: float = 0.0, *, pulled_string: bool = False, catch_up: bool = True,
                 catch_up_on_end: bool = False, adjust_for_zoom: bool = True) -> None:
        self.smoothing = min(1.0, max(0.0, float(smoothing)))
        self.pulled_string = pulled_string
        self.catch_up = catch_up
        self.catch_up_on_end = catch_up_on_end
        self.adjust_for_zoom = adjust_for_zoom
        self._tip: Point | None = None
        self._cursor: Point | None = None

    @classmethod
    def from_brush(cls, brush: BrushSettings) -> StrokeSmoother:
        return cls(brush.smoothing, pulled_string=brush.smoothing_pulled_string,
                   catch_up=brush.smoothing_catch_up, catch_up_on_end=brush.smoothing_catch_up_on_end,
                   adjust_for_zoom=brush.smoothing_adjust_for_zoom)

    @property
    def active(self) -> bool:
        return self.smoothing > 0.0

    @property
    def tip(self) -> Point | None:
        return self._tip

    def string_length(self, zoom: float) -> float:
        """String length in document pixels; zoom is screen px per document px."""
        length = self.smoothing * STRING_SCREEN_PIXELS
        return length / max(zoom, 1e-6) if self.adjust_for_zoom else length

    def begin(self, point: Point) -> Point:
        self._tip = (float(point[0]), float(point[1]))
        self._cursor = self._tip
        return self._tip

    def update(self, cursor: Point, dt: float, zoom: float) -> Point | None:
        """Advance the tip toward the cursor; returns the new tip when it moved."""
        tip = self._tip
        if tip is None:
            return self.begin(cursor)
        cursor = (float(cursor[0]), float(cursor[1]))
        moved = self._cursor is None or cursor != self._cursor
        self._cursor = cursor
        if not self.active:
            return self._move(cursor)
        dx, dy = cursor[0] - tip[0], cursor[1] - tip[1]
        distance = math.hypot(dx, dy)
        length = self.string_length(zoom)
        target = tip
        if distance > length:
            pull = (distance - length) / distance
            target = (tip[0] + dx * pull, tip[1] + dy * pull)
        if not self.pulled_string and (moved or self.catch_up):
            ease = 1.0 - math.exp(-max(dt, 0.0) / (self.smoothing * EASE_SECONDS))
            target = (target[0] + (cursor[0] - target[0]) * ease, target[1] + (cursor[1] - target[1]) * ease)
            if math.hypot(cursor[0] - target[0], cursor[1] - target[1]) <= _SNAP_EPSILON:
                target = cursor
        return self._move(target)

    def finish(self, cursor: Point) -> Point | None:
        """Called on release: catch-up-on-end lands the stroke on the cursor."""
        if self._tip is None or not self.active or not self.catch_up_on_end:
            return None
        return self._move((float(cursor[0]), float(cursor[1])))

    def reset(self) -> None:
        self._tip = None
        self._cursor = None

    def _move(self, target: Point) -> Point | None:
        tip = self._tip
        if tip is not None and math.hypot(target[0] - tip[0], target[1] - tip[1]) <= _MOVE_EPSILON:
            return None
        self._tip = target
        return target
