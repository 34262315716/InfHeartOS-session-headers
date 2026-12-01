"""Pure math for matching asset sizes to a reference asset (no Blender types)."""
from __future__ import annotations

from collections.abc import Sequence
from math import isfinite


MATCH_SIZE_AXES = ("LENGTH", "WIDTH", "OVERALL")
_MIN_EXTENT = 1e-6

Vector3 = tuple[float, float, float]


def bounds_of(points: Sequence[Sequence[float]]) -> tuple[Vector3, Vector3] | None:
    """World axis-aligned bounds of the points, or None when there are none."""
    if not points:
        return None
    xs = tuple(float(point[0]) for point in points)
    ys = tuple(float(point[1]) for point in points)
    zs = tuple(float(point[2]) for point in points)
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def measured_extent(minimum: Vector3, maximum: Vector3, axis: str) -> float:
    """Length is the X extent, width the Y extent, overall the longest side."""
    size = (maximum[0] - minimum[0], maximum[1] - minimum[1], maximum[2] - minimum[2])
    if axis == "LENGTH":
        return size[0]
    if axis == "WIDTH":
        return size[1]
    if axis == "OVERALL":
        return max(size)
    raise ValueError(f"unknown match-size axis: {axis}")


def match_factor(reference: float, target: float) -> float | None:
    """Uniform scale that brings ``target`` to ``reference``; None when unmeasurable."""
    if not (isfinite(reference) and isfinite(target)) or reference < _MIN_EXTENT or target < _MIN_EXTENT:
        return None
    return reference / target


def floor_pivot(minimum: Vector3, maximum: Vector3) -> Vector3:
    """Bottom center of the bounds, so a scaled asset keeps standing where it was."""
    return ((minimum[0] + maximum[0]) * 0.5, (minimum[1] + maximum[1]) * 0.5, minimum[2])
