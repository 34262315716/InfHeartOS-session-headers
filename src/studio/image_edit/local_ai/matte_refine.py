"""Pure numpy refinement of a matte: contrast, shift edge, feather and a Keep/Remove brush.

The same functions run on the dialog's small preview and, at Apply, on the
full-size matte, so what the user sees is what lands. Lengths (shift, feather,
brush radius) are given in source pixels and scaled to the array being refined.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

MAX_SHIFT = 64.0
MAX_FEATHER = 64.0
# Brush coverage is solid inside half the radius and fades to zero at the rim.
_BRUSH_HARDNESS = 0.5
_STROKE_SPACING = 0.25
_BAND_BYTES = 16 << 20
# Recompute samples colours this many brush radii around the strokes; a tight
# window keeps the means local, so textured subjects do not average to gray.
_RECOMPUTE_REACH = 1.0
_SURE = 0.95
# Foreground and background closer than this (0..1 RGB distance) cannot separate a pixel.
_RECOMPUTE_MIN_SPAN = 0.12
_RECOMPUTE_MIN_WEIGHT = 1e-3


@dataclass(frozen=True)
class MatteAdjust:
    """``contrast`` in 0..100 %, ``shift`` and ``feather`` in source pixels."""

    contrast: float = 0.0
    shift: float = 0.0
    feather: float = 0.0

    @property
    def identity(self) -> bool:
        return self.contrast <= 0.0 and self.shift == 0.0 and self.feather <= 0.0


@dataclass(frozen=True)
class BrushStroke:
    """One drag of the refine brush; points and radius are in source pixels."""

    keep: bool
    radius: float
    points: tuple[tuple[float, float], ...]


def resize_alpha(alpha: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinear (half-pixel centres) float32 resize with a box pre-filter for large reductions."""
    source = np.asarray(alpha, dtype=np.float32)
    if source.shape == (height, width):
        return source.copy()
    factor_y = max(1, source.shape[0] // max(1, height) // 2)
    factor_x = max(1, source.shape[1] // max(1, width) // 2)
    if factor_x > 1 or factor_y > 1:
        source = _box_reduce(source, factor_x, factor_y)
    rows = _bilinear_axis(source, height, axis=0)
    return _bilinear_axis(rows, width, axis=1)


def sample_alpha_region(alpha: np.ndarray, source_size: tuple[int, int], left: int, top: int,
                        width: int, height: int, out_width: int, out_height: int) -> np.ndarray:
    """Bilinear sample of the source rect ``(left, top, width, height)`` of a matte
    covering ``source_size`` pixels, at ``out_width`` x ``out_height``.

    Matches the matching window of ``resize_alpha(alpha, *source_size)`` resized
    to the output, so a crop refined in isolation lines up with the whole.
    """
    values = np.asarray(alpha, dtype=np.float32)
    source_w, source_h = source_size
    rows = _bilinear_at(values, _region_coords(values.shape[0], source_h, top, height, out_height), axis=0)
    return _bilinear_at(rows, _region_coords(values.shape[1], source_w, left, width, out_width), axis=1)


def box_reduce_rgba(rgba: np.ndarray, factor: int) -> np.ndarray:
    """Integer box reduction of uint8 pixels by ``factor`` in both axes."""
    if factor <= 1:
        return rgba.copy()
    height, width = rgba.shape[:2]
    # Reduce whole factor-aligned row bands so an 8k source never needs a full float copy.
    band = factor * max(1, _BAND_BYTES // max(1, width * rgba.shape[2] * 4 * factor))
    out = np.empty((math.ceil(height / factor), math.ceil(width / factor), rgba.shape[2]), dtype=np.uint8)
    for top in range(0, height, band):
        reduced = _box_reduce(rgba[top:top + band].astype(np.float32), factor, factor)
        out[top // factor:top // factor + reduced.shape[0]] = np.rint(reduced)
    return out


def reduce_rgba(rgba: np.ndarray, max_edge: int) -> tuple[np.ndarray, int]:
    """Integer box reduction for a preview; returns the pixels and the factor used."""
    height, width = rgba.shape[:2]
    factor = max(1, math.ceil(max(width, height) / max(1, max_edge)))
    return box_reduce_rgba(rgba, factor), factor


def adjust_alpha(alpha: np.ndarray, adjust: MatteAdjust, scale: float = 1.0) -> np.ndarray:
    """Contrast around 0.5, then grow/shrink the edge, then feather it."""
    result = np.asarray(alpha, dtype=np.float32)
    if adjust.contrast > 0.0:
        slope = 1.0 + min(100.0, adjust.contrast) / 100.0 * 19.0
        result = np.clip((result - 0.5) * slope + 0.5, 0.0, 1.0)
    shift = int(round(max(-MAX_SHIFT, min(MAX_SHIFT, adjust.shift)) * scale))
    if shift != 0:
        result = _morph(result, abs(shift), grow=shift > 0)
    feather = min(MAX_FEATHER, adjust.feather) * scale
    if feather >= 0.5:
        # Three box passes approximate a Gaussian whose reach is the feather radius.
        radius = max(1, int(round(feather / 3.0)))
        for _ in range(3):
            result = _box_blur(_box_blur(result, radius, axis=0), radius, axis=1)
    return result.astype(np.float32, copy=False)


def apply_strokes(alpha: np.ndarray, strokes: tuple[BrushStroke, ...], scale: float = 1.0,
                  origin: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Paint each stroke's coverage over ``alpha``: Keep raises it, Remove lowers it.

    ``origin`` is the source pixel at ``alpha[0, 0]`` when it holds only part of the image.
    """
    result = np.array(alpha, dtype=np.float32, copy=True)
    for stroke in strokes:
        painted = _stroke_coverage(stroke, result.shape, scale, origin)
        if painted is None:
            continue
        top, left, coverage = painted
        region = result[top:top + coverage.shape[0], left:left + coverage.shape[1]]
        if stroke.keep:
            region += (1.0 - region) * coverage
        else:
            region *= 1.0 - coverage
    return result


def stroke_coverage(shape: tuple[int, int], strokes: tuple[BrushStroke, ...], scale: float = 1.0) -> np.ndarray:
    """Union of every stroke's brush coverage, 0..1, over an array of ``shape``."""
    coverage = np.zeros(shape, dtype=np.float32)
    for stroke in strokes:
        painted = _stroke_coverage(stroke, shape, scale, (0.0, 0.0))
        if painted is not None:
            top, left, dab = painted
            window = coverage[top:top + dab.shape[0], left:left + dab.shape[1]]
            np.maximum(window, dab, out=window)
    return coverage


def recompute_alpha(rgb: np.ndarray, alpha: np.ndarray, strokes: tuple[BrushStroke, ...],
                    scale: float = 1.0) -> np.ndarray:
    """Re-solve the soft rim of the strokes from image colour so brushed edges follow the subject.

    The user brushes exactly where the model misread the colours, so the solid
    core of each stroke is taken as given: it keeps the painted value and labels
    foreground (Keep) or background (Remove) samples, alongside the model's sure
    pixels outside the strokes. Each rim pixel is projected onto the line between
    the mean foreground and background colours around it. A Keep stroke never
    lowers the matte and a Remove stroke never raises it; where the colours cannot
    separate a pixel, the painted value stands. Unpainted pixels keep ``alpha``.
    """
    painted = apply_strokes(alpha, strokes, scale)
    coverage = stroke_coverage(painted.shape, strokes, scale)
    rows, cols = np.nonzero(coverage)
    if rows.size == 0:
        return painted
    # The window must reach from a rim pixel to the core and to the sure pixels beyond the rim.
    reach = max(2, int(math.ceil(max(stroke.radius for stroke in strokes) * scale * _RECOMPUTE_REACH)))
    height, width = painted.shape
    top, bottom = max(0, int(rows.min()) - reach), min(height, int(rows.max()) + reach + 1)
    left, right = max(0, int(cols.min()) - reach), min(width, int(cols.max()) + reach + 1)
    current = painted[top:bottom, left:right]
    before = np.asarray(alpha[top:bottom, left:right], dtype=np.float32)
    unknown = coverage[top:bottom, left:right]
    image = np.asarray(rgb[top:bottom, left:right, :3], dtype=np.float32) / 255.0
    labelled = (unknown <= 0.0) | (unknown >= 1.0)
    foreground = ((current >= _SURE) & labelled).astype(np.float32)
    background = ((current <= 1.0 - _SURE) & labelled).astype(np.float32)
    fg_weight = _box_mean(foreground, reach)
    bg_weight = _box_mean(background, reach)
    fg_colour = np.stack([_box_mean(image[..., channel] * foreground, reach) for channel in range(3)], axis=-1)
    bg_colour = np.stack([_box_mean(image[..., channel] * background, reach) for channel in range(3)], axis=-1)
    fg_colour /= np.maximum(fg_weight, 1e-6)[..., None]
    bg_colour /= np.maximum(bg_weight, 1e-6)[..., None]
    span_vector = fg_colour - bg_colour
    span_squared = np.sum(span_vector * span_vector, axis=-1)
    span = np.sqrt(span_squared)
    offset = image - bg_colour
    estimate = np.clip(np.sum(offset * span_vector, axis=-1) / np.maximum(span_squared, 1e-6), 0.0, 1.0)
    residual = np.linalg.norm(offset - estimate[..., None] * span_vector, axis=-1)
    confidence = np.clip(span / _RECOMPUTE_MIN_SPAN, 0.0, 1.0)
    confidence *= np.clip(1.0 - residual / np.maximum(span, 1e-6), 0.0, 1.0)
    confidence *= (fg_weight > _RECOMPUTE_MIN_WEIGHT) & (bg_weight > _RECOMPUTE_MIN_WEIGHT)
    # Only the rim is re-solved, fading to the painted value at its outer edge.
    confidence *= np.minimum(1.0, unknown / _BRUSH_HARDNESS) * (unknown < 1.0)
    # The stroke's direction bounds the result: Keep stays at or above the matte, Remove at or below.
    low = np.where(current < before, 0.0, before)
    high = np.where(current > before, 1.0, before)
    result = painted.copy()
    result[top:bottom, left:right] = np.clip(current + confidence * (estimate - current), low, high)
    return result


def refine_alpha(alpha: np.ndarray, adjust: MatteAdjust, strokes: tuple[BrushStroke, ...],
                 scale: float = 1.0) -> np.ndarray:
    """Adjustments first, brush strokes last so painted areas stay exactly as painted."""
    return apply_strokes(adjust_alpha(alpha, adjust, scale), strokes, scale)


def _stroke_coverage(stroke: BrushStroke, shape: tuple[int, ...], scale: float,
                     origin: tuple[float, float]) -> tuple[int, int, np.ndarray] | None:
    """``(top, left, coverage)`` of one stroke's dabs, clipped to an array of ``shape``."""
    height, width = shape[:2]
    radius = max(0.5, stroke.radius * scale)
    centres = _stroke_centres(stroke, scale, origin)
    if not centres:
        return None
    xs = [point[0] for point in centres]
    ys = [point[1] for point in centres]
    left = max(0, int(math.floor(min(xs) - radius)))
    top = max(0, int(math.floor(min(ys) - radius)))
    right = min(width, int(math.ceil(max(xs) + radius)) + 1)
    bottom = min(height, int(math.ceil(max(ys) + radius)) + 1)
    if left >= right or top >= bottom:
        return None
    coverage = np.zeros((bottom - top, right - left), dtype=np.float32)
    grid_x = np.arange(left, right, dtype=np.float32) + 0.5
    grid_y = np.arange(top, bottom, dtype=np.float32) + 0.5
    solid = radius * _BRUSH_HARDNESS
    for x, y in centres:
        x0 = max(left, int(math.floor(x - radius)))
        x1 = min(right, int(math.ceil(x + radius)) + 1)
        y0 = max(top, int(math.floor(y - radius)))
        y1 = min(bottom, int(math.ceil(y + radius)) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        dx = grid_x[x0 - left:x1 - left] - x
        dy = grid_y[y0 - top:y1 - top] - y
        distance = np.sqrt(dy[:, None] ** 2 + dx[None, :] ** 2)
        dab = np.clip((radius - distance) / max(1e-6, radius - solid), 0.0, 1.0)
        window = coverage[y0 - top:y1 - top, x0 - left:x1 - left]
        np.maximum(window, dab, out=window)
    return top, left, coverage


def _stroke_centres(stroke: BrushStroke, scale: float,
                    origin: tuple[float, float] = (0.0, 0.0)) -> list[tuple[float, float]]:
    points = [((x - origin[0]) * scale, (y - origin[1]) * scale) for x, y in stroke.points]
    if len(points) <= 1:
        return points
    step = max(0.5, stroke.radius * scale * _STROKE_SPACING)
    centres = [points[0]]
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        length = math.hypot(bx - ax, by - ay)
        count = max(1, int(math.ceil(length / step)))
        centres.extend((ax + (bx - ax) * index / count, ay + (by - ay) * index / count)
                       for index in range(1, count + 1))
    return centres


def _box_reduce(values: np.ndarray, factor_x: int, factor_y: int) -> np.ndarray:
    height, width = values.shape[:2]
    pad_y = (-height) % factor_y
    pad_x = (-width) % factor_x
    if pad_y or pad_x:
        pad = ((0, pad_y), (0, pad_x)) + ((0, 0),) * (values.ndim - 2)
        values = np.pad(values, pad, mode="edge")
    out_h = values.shape[0] // factor_y
    out_w = values.shape[1] // factor_x
    shaped = values.reshape(out_h, factor_y, out_w, factor_x, *values.shape[2:])
    return shaped.mean(axis=(1, 3), dtype=np.float32)


def _bilinear_axis(values: np.ndarray, size: int, axis: int) -> np.ndarray:
    count = values.shape[axis]
    if count == size:
        return values
    coords = np.clip((np.arange(size, dtype=np.float32) + 0.5) * (count / size) - 0.5, 0.0, count - 1)
    return _bilinear_at(values, coords, axis)


def _region_coords(count: int, source: int, start: int, length: int, size: int) -> np.ndarray:
    """``values`` coordinates of ``size`` evenly spaced centres across a source span."""
    centres = start + (np.arange(size, dtype=np.float64) + 0.5) * (length / max(1, size))
    return np.clip(centres * (count / max(1, source)) - 0.5, 0.0, count - 1).astype(np.float32)


def _bilinear_at(values: np.ndarray, coords: np.ndarray, axis: int) -> np.ndarray:
    count = values.shape[axis]
    low = np.floor(coords).astype(np.intp)
    high = np.minimum(low + 1, count - 1)
    weight = coords - low
    shape = [1, 1]
    shape[axis] = coords.shape[0]
    weight = weight.reshape(shape)
    return np.take(values, low, axis=axis) * (1.0 - weight) + np.take(values, high, axis=axis) * weight


def _box_mean(values: np.ndarray, radius: int) -> np.ndarray:
    return _box_blur(_box_blur(values, radius, axis=0), radius, axis=1)


def _morph(alpha: np.ndarray, radius: int, *, grow: bool) -> np.ndarray:
    """Square max (grow) or min (shrink) filter, separable, by power-of-two doubling."""
    op = np.maximum if grow else np.minimum
    rows = _window_extreme(alpha, radius, op)
    return _window_extreme(rows.T, radius, op).T


def _window_extreme(values: np.ndarray, radius: int, op: np.ufunc) -> np.ndarray:
    """Per-row ``op`` over the window ``[i - radius, i + radius]`` with edge replication."""
    window = 2 * radius + 1
    padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
    span = 1
    current = padded
    while span * 2 <= window:
        current = op(current[:-span], current[span:])
        span *= 2
    count = values.shape[0]
    return op(current[:count], current[window - span:window - span + count])


def _box_blur(values: np.ndarray, radius: int, axis: int) -> np.ndarray:
    pad = [(0, 0), (0, 0)]
    pad[axis] = (radius + 1, radius)
    padded = np.pad(values, pad, mode="edge")
    total = np.cumsum(padded, axis=axis, dtype=np.float64)
    count = values.shape[axis]
    window = 2 * radius + 1
    upper = np.take(total, np.arange(window, window + count), axis=axis)
    lower = np.take(total, np.arange(0, count), axis=axis)
    return ((upper - lower) / window).astype(np.float32)
