"""Fast, alpha-correct blur filters for the image workspace.

Photoshop's Gaussian Blur is approximated by three successive box blurs,
each computed with cumulative sums in O(pixels) regardless of the radius.
Colors are blurred premultiplied by alpha, so transparent pixels never bleed
dark fringes into opaque edges. Motion blur averages samples along a line.
"""
from __future__ import annotations

import math

import numpy as np


MAX_BLUR_RADIUS = 250.0


def _box_sizes(sigma: float, passes: int = 3) -> tuple[int, ...]:
    """Box widths whose repeated convolution matches a Gaussian ``sigma``."""
    ideal = math.sqrt(12.0 * sigma * sigma / passes + 1.0)
    lower = int(math.floor(ideal))
    if lower % 2 == 0:
        lower -= 1
    upper = lower + 2
    count = round((12.0 * sigma * sigma - passes * lower * lower - 4 * passes * lower - 3 * passes)
                  / (-4 * lower - 4))
    return tuple(lower if index < count else upper for index in range(passes))


def _box_rows(planes: np.ndarray, radius: int) -> np.ndarray:
    """Box mean along the last (contiguous) axis with clamped edges.

    A prefix sum along the innermost axis is several times faster than along
    an outer one, so callers transpose instead of blurring a strided axis.
    """
    if radius <= 0:
        return planes
    length = planes.shape[-1]
    window = 2 * radius + 1
    padded = np.concatenate((np.repeat(planes[..., :1], radius + 1, axis=-1), planes,
                             np.repeat(planes[..., -1:], radius, axis=-1)), axis=-1)
    cumulative = np.cumsum(padded, axis=-1)
    result = cumulative[..., window:window + length]
    result -= cumulative[..., :length]
    result *= 1.0 / window
    return result


def _premultiplied_planes(rgba: np.ndarray) -> np.ndarray:
    """Channel-first float32 planes ``(4, H, W)`` with premultiplied color."""
    planes = np.ascontiguousarray(rgba.transpose(2, 0, 1), dtype=np.float32)
    planes[:3] *= planes[3] * (1.0 / 255.0)
    return planes


def _straight_from_planes(planes: np.ndarray) -> np.ndarray:
    alpha = planes[3]
    rgb = np.divide(planes[:3] * 255.0, alpha, out=np.zeros_like(planes[:3]), where=alpha > 1e-3)
    output = np.empty((*alpha.shape, 4), dtype=np.uint8)
    output[..., :3] = np.rint(np.clip(rgb, 0, 255)).transpose(1, 2, 0)
    output[..., 3] = np.rint(np.clip(alpha, 0, 255))
    output[..., :3][output[..., 3] == 0] = 0
    return output


def gaussian_blur_rgba(rgba: np.ndarray, radius: float) -> np.ndarray:
    """Blur straight-alpha uint8 RGBA; ``radius`` is Photoshop's pixel radius."""
    if rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError("Blur requires uint8 RGBA pixels")
    if not math.isfinite(radius) or not 0.0 <= radius <= MAX_BLUR_RADIUS:
        raise ValueError("Blur radius must be between 0 and 250 pixels")
    if radius < 0.1:
        return rgba.copy()
    planes = _premultiplied_planes(rgba)
    sizes = _box_sizes(radius)
    # Photoshop's radius is roughly the Gaussian's standard deviation.
    for size in sizes:
        planes = _box_rows(planes, (size - 1) // 2)
    planes = np.ascontiguousarray(planes.transpose(0, 2, 1))
    for size in sizes:
        planes = _box_rows(planes, (size - 1) // 2)
    return _straight_from_planes(planes.transpose(0, 2, 1))


def motion_blur_rgba(rgba: np.ndarray, distance: float, angle_degrees: float) -> np.ndarray:
    """Average samples along a line of ``distance`` pixels at ``angle_degrees``."""
    if rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError("Blur requires uint8 RGBA pixels")
    if not math.isfinite(distance) or not 0.0 <= distance <= MAX_BLUR_RADIUS * 2:
        raise ValueError("Motion distance must be between 0 and 500 pixels")
    if not math.isfinite(angle_degrees):
        raise ValueError("Motion angle must be finite")
    if distance < 1.0:
        return rgba.copy()
    values = _premultiplied_planes(rgba)
    height, width = values.shape[1:]
    samples = max(2, int(math.ceil(distance)) + 1)
    angle = math.radians(angle_degrees)
    # Screen angles are counter-clockwise like Photoshop; image y points down.
    step_x, step_y = math.cos(angle), -math.sin(angle)
    # Clamp-pad once, then every sample is a plain slice: no gather copies.
    pad = int(math.ceil(distance / 2)) + 1
    padded = np.pad(values, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
    total = np.zeros_like(values)
    for index in range(samples):
        offset = (index / (samples - 1) - 0.5) * distance
        shift_x, shift_y = int(round(offset * step_x)), int(round(offset * step_y))
        total += padded[:, pad - shift_y:pad - shift_y + height, pad - shift_x:pad - shift_x + width]
    total *= 1.0 / samples
    return _straight_from_planes(total)


def blur_rgba(rgba: np.ndarray, kind: str, amount: float, angle_degrees: float = 0.0) -> np.ndarray:
    """Dispatch one blur filter by its workspace name."""
    if kind == "gaussian":
        return gaussian_blur_rgba(rgba, amount)
    if kind == "motion":
        return motion_blur_rgba(rgba, amount, angle_degrees)
    raise ValueError("Unknown blur filter")
