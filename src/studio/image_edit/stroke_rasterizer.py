"""Shared rasterization for normalized brush and eraser strokes."""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import numpy as np


DEFAULT_STROKE_FEATHER = 0.25
DEFAULT_BRUSH_HARDNESS = 1.0 - DEFAULT_STROKE_FEATHER
_STROKE_MASK_STRIPE_HEIGHT = 256


def stroke_region_bounds(
    points: Sequence[tuple[float, float]],
    radius: float,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Return the clipped pixel bounds shared by preview and final raster paths."""
    width = max(1, int(width))
    height = max(1, int(height))
    if not points:
        return 0, 0, 0, 0
    pixel_radius = max(float(radius) * min(width, height), 1.0)
    min_x = min(point[0] * width for point in points)
    max_x = max(point[0] * width for point in points)
    min_y = min(point[1] * height for point in points)
    max_y = max(point[1] * height for point in points)
    x0 = max(int(min_x - pixel_radius) - 1, 0)
    x1 = min(int(max_x + pixel_radius) + 2, width)
    y0 = max(int(min_y - pixel_radius) - 1, 0)
    y1 = min(int(max_y + pixel_radius) + 2, height)
    return x0, y0, x1, y1


def apply_stroke_points(
    buffer: np.ndarray,
    points: Sequence[tuple[float, float]],
    radius: float,
    erase: bool,
    start: int = 0,
    *,
    feather: float = DEFAULT_STROKE_FEATHER,
    strength: float = 1.0,
) -> None:
    """Apply newly added points to a native-resolution uint8 coverage mask."""
    height, width = buffer.shape
    pixel_radius = max(float(radius) * min(width, height), 1.0)
    strength = max(0.0, min(1.0, float(strength)))
    if start >= len(points):
        return
    if start == 0:
        x, y = points[0]
        _stamp(buffer, x * width, y * height, pixel_radius, erase, feather, strength)
        start = 1
    for index in range(start, len(points)):
        ax, ay = points[index - 1]
        bx, by = points[index]
        ax, ay, bx, by = ax * width, ay * height, bx * width, by * height
        count = max(int(math.hypot(bx - ax, by - ay) / max(pixel_radius * 0.35, 1.0)), 1)
        for sample in range(1, count + 1):
            ratio = sample / count
            _stamp(
                buffer,
                ax + (bx - ax) * ratio,
                ay + (by - ay) * ratio,
                pixel_radius,
                erase,
                feather,
                strength,
            )


def rasterize_stroke_region(
    points: Sequence[tuple[float, float]],
    radius: float,
    width: int,
    height: int,
    *,
    feather: float = DEFAULT_STROKE_FEATHER,
    strength: float = 1.0,
) -> tuple[int, int, np.ndarray]:
    """Rasterize coverage only inside the stroke's clipped pixel bounds."""
    width = max(1, int(width))
    height = max(1, int(height))
    pixel_radius = max(float(radius) * min(width, height), 1.0)
    x0, y0, x1, y1 = stroke_region_bounds(points, radius, width, height)
    region_width = max(1, x1 - x0)
    region_height = max(1, y1 - y0)
    local_points = tuple(
        (
            (point[0] * width - x0) / region_width,
            (point[1] * height - y0) / region_height,
        )
        for point in points
    )
    local_radius = pixel_radius / min(region_width, region_height)
    coverage = np.zeros((region_height, region_width), dtype=np.uint8)
    apply_stroke_points(
        coverage,
        local_points,
        local_radius,
        False,
        feather=feather,
        strength=strength,
    )
    return x0, y0, coverage


def iter_stroke_region_masks(
    points: Sequence[tuple[float, float]],
    radius: float,
    width: int,
    height: int,
    *,
    feather: float = DEFAULT_STROKE_FEATHER,
    strength: float = 1.0,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield exact stroke coverage in bounded-height strips.

    A long diagonal stroke can have a bounding box close to the whole image.
    Rendering its coverage a strip at a time keeps that temporary mask bounded
    by ``256 * image width`` bytes while preserving the full-resolution edge.
    """
    width = max(1, int(width))
    height = max(1, int(height))
    pixel_radius = max(float(radius) * min(width, height), 1.0)
    x0, y0, x1, y1 = stroke_region_bounds(points, radius, width, height)
    region_width = max(1, x1 - x0)
    region_height = max(1, y1 - y0)
    local_points = tuple(
        (
            (point[0] * width - x0) / region_width,
            (point[1] * height - y0) / region_height,
        )
        for point in points
    )
    local_radius = pixel_radius / min(region_width, region_height)
    region_radius = max(local_radius * min(region_width, region_height), 1.0)
    centers = _stroke_sample_centers(
        local_points,
        region_width,
        region_height,
        region_radius,
    )

    for stripe_y in range(y0, y1, _STROKE_MASK_STRIPE_HEIGHT):
        stripe_height = min(_STROKE_MASK_STRIPE_HEIGHT, y1 - stripe_y)
        coverage = np.zeros((stripe_height, region_width), dtype=np.uint8)
        stripe_offset = stripe_y - y0
        stripe_end = stripe_offset + stripe_height
        in_stripe = centers[
            (centers[:, 1] + region_radius >= stripe_offset)
            & (centers[:, 1] - region_radius < stripe_end)
        ]
        for center_x, center_y in in_stripe:
            _stamp(
                coverage,
                float(center_x),
                float(center_y),
                region_radius,
                False,
                feather,
                strength,
                offset_y=stripe_offset,
            )
        yield x0, stripe_y, coverage


def _stroke_sample_centers(
    points: Sequence[tuple[float, float]],
    width: int,
    height: int,
    pixel_radius: float,
) -> np.ndarray:
    """Build the shared interpolated stamp centers once for tiled painting."""
    if not points:
        return np.empty((0, 2), dtype=np.float64)
    spacing = max(pixel_radius * 0.35, 1.0)
    sample_count = 1
    for index in range(1, len(points)):
        ax, ay = points[index - 1]
        bx, by = points[index]
        ax, ay, bx, by = ax * width, ay * height, bx * width, by * height
        distance = math.hypot(bx - ax, by - ay)
        sample_count += max(int(distance / spacing), 1)

    centers = np.empty((sample_count, 2), dtype=np.float64)
    first_x, first_y = points[0]
    centers[0] = first_x * width, first_y * height
    cursor = 1
    for index in range(1, len(points)):
        ax, ay = points[index - 1]
        bx, by = points[index]
        ax, ay, bx, by = ax * width, ay * height, bx * width, by * height
        count = max(int(math.hypot(bx - ax, by - ay) / spacing), 1)
        for sample in range(1, count + 1):
            ratio = sample / count
            centers[cursor] = ax + (bx - ax) * ratio, ay + (by - ay) * ratio
            cursor += 1
    return centers


def _stamp(
    buffer: np.ndarray,
    center_x: float,
    center_y: float,
    radius: float,
    erase: bool,
    feather: float,
    strength: float = 1.0,
    *,
    offset_y: int = 0,
) -> None:
    height, width = buffer.shape
    x0 = max(int(center_x - radius) - 1, 0)
    x1 = min(int(center_x + radius) + 2, width)
    global_y0 = max(int(center_y - radius) - 1, offset_y)
    global_y1 = min(int(center_y + radius) + 2, offset_y + height)
    if x0 >= x1 or global_y0 >= global_y1:
        return
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    ys = np.arange(global_y0, global_y1, dtype=np.float32)[:, None]
    distance = np.sqrt((xs - center_x) ** 2 + (ys - center_y) ** 2)
    if feather > 0.0:
        edge = max(radius * feather, 1.0)
        alpha = np.clip((radius - distance) / edge, 0.0, 1.0)
    else:
        alpha = (distance <= radius).astype(np.float32)
    alpha *= max(0.0, min(1.0, float(strength)))
    region = buffer[global_y0 - offset_y:global_y1 - offset_y, x0:x1]
    if erase:
        region[:] = np.maximum(region.astype(np.float32) - alpha * 255.0, 0.0)
    else:
        region[:] = np.maximum(region, alpha * 255.0)
