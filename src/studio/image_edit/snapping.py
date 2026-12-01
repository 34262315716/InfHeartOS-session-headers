"""Ruler guides and point snapping shared by the canvas drawing tools."""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Literal

Point = tuple[float, float]
Frame = tuple[int, int]
SnapPoint = Callable[[Point], Point]
GuideAxis = Literal["vertical", "horizontal"]

SNAP_DISTANCE = 8.0
MAX_GUIDES = 64


def constrained_box(start: Point, end: Point, *, square: bool, centered: bool) -> tuple[float, float, float, float]:
    """Drag bounds: Shift makes a square or circle, Alt grows from the press point."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    if square:
        side = max(abs(dx), abs(dy))
        dx, dy = math.copysign(side, dx), math.copysign(side, dy)
    if centered:
        return start[0] - dx, start[1] - dy, start[0] + dx, start[1] + dy
    return start[0], start[1], start[0] + dx, start[1] + dy


def _nearest(value: float, candidates: Iterable[float], threshold: float) -> float:
    best, distance = value, threshold
    for candidate in candidates:
        gap = abs(candidate - value)
        if gap <= distance:
            best, distance = candidate, gap
    return best


def snap_point(point: Point, frame: Frame, *, guides_x: Iterable[float] = (), guides_y: Iterable[float] = (),
               threshold: float = SNAP_DISTANCE) -> Point:
    """Snap each axis independently to the nearest guide, document edge or center within ``threshold``."""
    if not threshold > 0.0:
        return point
    width, height = frame
    x = _nearest(point[0], (*guides_x, 0.0, width / 2.0, float(width)), threshold)
    y = _nearest(point[1], (*guides_y, 0.0, height / 2.0, float(height)), threshold)
    return x, y


@dataclass
class Guides:
    """Ruler guides in document pixels; ``vertical`` holds x positions, ``horizontal`` y positions."""

    vertical: list[float] = field(default_factory=list)
    horizontal: list[float] = field(default_factory=list)

    def positions(self, axis: GuideAxis) -> list[float]:
        return self.vertical if axis == "vertical" else self.horizontal

    def add(self, axis: GuideAxis, position: float) -> int | None:
        values = self.positions(axis)
        if len(values) >= MAX_GUIDES or not math.isfinite(position):
            return None
        values.append(round(position))
        return len(values) - 1

    def move(self, axis: GuideAxis, index: int, position: float) -> None:
        if math.isfinite(position):
            self.positions(axis)[index] = round(position)

    def remove(self, axis: GuideAxis, index: int) -> None:
        del self.positions(axis)[index]

    def clear(self) -> None:
        self.vertical.clear()
        self.horizontal.clear()

    def hit(self, point: Point, tolerance: float) -> tuple[GuideAxis, int] | None:
        """Closest guide within ``tolerance`` document pixels of ``point``."""
        best: tuple[GuideAxis, int] | None = None
        distance = tolerance
        for axis, coordinate in (("vertical", point[0]), ("horizontal", point[1])):
            for index, value in enumerate(self.positions(axis)):
                gap = abs(value - coordinate)
                if gap <= distance:
                    best, distance = (axis, index), gap
        return best

    def snap(self, point: Point, frame: Frame, threshold: float) -> Point:
        return snap_point(point, frame, guides_x=self.vertical, guides_y=self.horizontal, threshold=threshold)
