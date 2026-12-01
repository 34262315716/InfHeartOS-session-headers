"""Shared click/box rules and frozen image-plane projection, without UI state."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


def drag_threshold(unit: float = 1.0) -> float:
    """Six native pixels in both viewport and scaled ImGui coordinates."""
    return 6.0 * max(float(unit), 1e-6)


def moved(origin: tuple, point: tuple, threshold: float) -> bool:
    return sum((a - b) ** 2 for a, b in zip(origin, point)) >= threshold ** 2


def bounded_region(first: tuple, last: tuple, size: tuple[int, int]) -> tuple[float, float, float, float]:
    """A drag stays a region, even when its narrow axis is only one pixel."""
    edges = []
    for axis in range(2):
        low, high = sorted(max(0.0, min(1.0, float(value[axis]))) for value in (first, last))
        minimum = 1.0 / max(1, size[axis])
        if high - low < minimum:
            center = (low + high) * .5
            low = max(0.0, min(1.0 - minimum, center - minimum * .5))
            high = low + minimum
        edges.append((low, high))
    return edges[0][0], edges[1][0], edges[0][1], edges[1][1]


def viewport_region(first: tuple[float, float], last: tuple[float, float],
                    size: tuple[int, int]) -> tuple[float, float, float, float]:
    """Map native bottom-left viewport pixels into a top-left image crop."""
    width, height = size
    if width < 1 or height < 1:
        raise ValueError("The viewport dimensions are invalid")
    start = first[0] / width, (height - first[1]) / height
    end = last[0] / width, (height - last[1]) / height
    return bounded_region(start, end, size)


@dataclass(frozen=True)
class BoxCandidate:
    """An object a box started in empty space may select: its name and its screen rectangle.

    ``rect`` is (left, bottom, right, top) in native bottom-left viewport pixels,
    frozen when the box starts.
    """
    name: str
    rect: tuple[float, float, float, float]
    selected: bool = False


def box_rect(first: tuple[float, float], last: tuple[float, float]) -> tuple[float, float, float, float]:
    return min(first[0], last[0]), min(first[1], last[1]), max(first[0], last[0]), max(first[1], last[1])


def clip_rect(first: tuple[float, float, float, float],
              second: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
    """The overlap of two rectangles, or None when they do not overlap."""
    left, bottom = max(first[0], second[0]), max(first[1], second[1])
    right, top = min(first[2], second[2]), min(first[3], second[3])
    return (left, bottom, right, top) if right > left and top > bottom else None


def box_target(box: tuple[float, float, float, float],
               candidates: tuple[BoxCandidate, ...]) -> BoxCandidate | None:
    """The selected object the box covers most, else the object it covers most."""
    best, best_key = None, (False, 0.0)
    for candidate in candidates:
        overlap = clip_rect(box, candidate.rect)
        if overlap is None:
            continue
        key = (candidate.selected, (overlap[2] - overlap[0]) * (overlap[3] - overlap[1]))
        if best is None or key > best_key:
            best, best_key = candidate, key
    return best


def box_samples(rect: tuple[float, float, float, float], grids: tuple[int, ...] = (1, 3, 5)) -> tuple[tuple[float, float], ...]:
    """Points to look for the object at inside ``rect``: grid cell centres, nearest the middle first."""
    middle = ((rect[0] + rect[2]) * .5, (rect[1] + rect[3]) * .5)
    width, height = rect[2] - rect[0], rect[3] - rect[1]
    points: dict[tuple[float, float], None] = {}
    for count in grids:
        for column in range(count):
            for row in range(count):
                point = (rect[0] + (column + .5) / count * width, rect[1] + (row + .5) / count * height)
                points.setdefault((round(point[0], 3), round(point[1], 3)), None)
    return tuple(sorted(points, key=lambda point: (point[0] - middle[0]) ** 2 + (point[1] - middle[1]) ** 2))


def viewport_outline(rect: tuple[float, float, float, float],
                     size: tuple[int, int]) -> tuple[tuple[float, float], ...]:
    width, height = size
    left, top, right, bottom = rect
    return ((left * width, height - top * height),
            (right * width, height - top * height),
            (right * width, height - bottom * height),
            (left * width, height - bottom * height))


def _weights(point: tuple, triangle: tuple) -> tuple[float, float, float]:
    a, b, c = triangle
    ab = b[0] - a[0], b[1] - a[1]
    ac = c[0] - a[0], c[1] - a[1]
    ap = point[0] - a[0], point[1] - a[1]
    determinant = ab[0] * ac[1] - ab[1] * ac[0]
    if abs(determinant) < 1e-12:
        raise ValueError("The selected board is edge-on; adjust the view and try again")
    v = (ap[0] * ac[1] - ap[1] * ac[0]) / determinant
    w = (ab[0] * ap[1] - ab[1] * ap[0]) / determinant
    return 1.0 - v - w, v, w


def continuous_image_plane(triangle: tuple, image: tuple, samples) -> bool:
    """Validate one affine UV plane; callers collect only this board at press."""
    first, second, third = triangle
    ab = tuple(b - a for a, b in zip(first, second))
    ac = tuple(c - a for a, c in zip(first, third))
    normal = (ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0])
    length = sum(axis * axis for axis in normal) ** .5
    if length <= 1e-12:
        return False
    normal = tuple(axis / length for axis in normal)
    omitted = max(range(3), key=lambda index: abs(normal[index]))
    axes = tuple(index for index in range(3) if index != omitted)
    projected = tuple(tuple(point[index] for index in axes) for point in triangle)
    scale = max(sum(value * value for value in ab) ** .5, sum(value * value for value in ac) ** .5, 1e-9)
    for point, uv in samples:
        if abs(sum((value - origin) * axis for value, origin, axis in zip(point, first, normal))) > scale * 1e-5:
            return False
        weights = _weights(tuple(point[index] for index in axes), projected)
        if any(abs(sum(weight * corner[axis] for weight, corner in zip(weights, image)) - uv[axis]) > 1e-5
               for axis in range(2)):
            return False
    return True


@dataclass(frozen=True)
class ImagePlaneProjection:
    """Perspective-correct mapping frozen at press; no scene raycast on move."""

    # Native bottom-left x/y and homogeneous clip w for the source triangle.
    screen: tuple[tuple[float, float, float], ...]
    image: tuple[tuple[float, float], ...]
    image_size: tuple[int, int]

    def image_point(self, point: tuple[float, float]) -> tuple[float, float]:
        weights = _weights(point, self.screen)
        corrected = tuple(weight / vertex[2] for weight, vertex in zip(weights, self.screen))
        total = sum(corrected)
        if not isfinite(total) or abs(total) < 1e-12:
            raise ValueError("The selected board is edge-on; adjust the view and try again")
        return tuple(max(0.0, min(1.0, sum(weight * uv[axis] for weight, uv in zip(corrected, self.image)) / total))
                     for axis in range(2))

    def screen_point(self, point: tuple[float, float]) -> tuple[float, float]:
        weights = _weights(point, self.image)
        total = sum(weight * vertex[2] for weight, vertex in zip(weights, self.screen))
        if not isfinite(total) or abs(total) < 1e-12:
            raise ValueError("The selected board is edge-on; adjust the view and try again")
        return tuple(sum(weight * vertex[axis] * vertex[2] for weight, vertex in zip(weights, self.screen)) / total
                     for axis in range(2))

    def outline(self, rect: tuple[float, float, float, float]) -> tuple:
        left, top, right, bottom = rect
        return tuple(self.screen_point(point) for point in ((left, top), (right, top), (right, bottom), (left, bottom)))
