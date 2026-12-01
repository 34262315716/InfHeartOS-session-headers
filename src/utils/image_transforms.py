"""Pure pixel geometry helpers shared by local image transforms."""
from __future__ import annotations

import math

import numpy as np


def transform_rgba_array(
    pixels: np.ndarray,
    *,
    rotation: int = 0,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
) -> np.ndarray:
    """Apply clockwise quarter-turn and mirror operations to an HWC array."""
    if pixels.ndim != 3 or pixels.shape[0] <= 0 or pixels.shape[1] <= 0:
        raise ValueError("Image pixels must be a non-empty HWC array")
    if not isinstance(rotation, int):
        raise TypeError("Image rotation must be an integer number of degrees")
    if rotation % 90 != 0:
        raise ValueError("Image rotation must be a multiple of 90 degrees")

    result = pixels
    turns = (rotation // 90) % 4
    if turns:
        # numpy.rot90 is counter-clockwise; a positive editor angle is
        # intentionally clockwise to match the toolbar labels.
        result = np.rot90(result, k=(4 - turns) % 4, axes=(0, 1))
    if flip_horizontal:
        result = np.flip(result, axis=1)
    if flip_vertical:
        result = np.flip(result, axis=0)
    return np.ascontiguousarray(result)


def scaled_size(width: int, height: int, scale: float) -> tuple[int, int]:
    """Return a safe integer output size for a positive image scale."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("Image scale must be a finite positive number")
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def adjust_rgba_array(
    pixels: np.ndarray,
    *,
    brightness: float = 0.0,
    contrast: float = 0.0,
    saturation: float = 0.0,
    highlights: float = 0.0,
    shadows: float = 0.0,
) -> np.ndarray:
    """Apply bounded photographic adjustments to an RGBA image.

    Values are normalized to ``[-1, 1]`` and intentionally operate on a copy
    so the local editor can keep every adjustment undoable.  Highlights and
    shadows are luminance-weighted rather than hard thresholded, which keeps
    gradients smooth on photographic sources.
    """
    if pixels.ndim != 3 or pixels.shape[0] <= 0 or pixels.shape[1] <= 0:
        raise ValueError("Image pixels must be a non-empty HWC array")
    if pixels.shape[2] not in (3, 4):
        raise ValueError("Image pixels must have RGB or RGBA channels")
    controls = (brightness, contrast, saturation, highlights, shadows)
    if any(not math.isfinite(value) for value in controls):
        raise ValueError("Image adjustments must be finite")
    b = max(-1.0, min(1.0, float(brightness))) * 0.5
    c = 1.0 + max(-1.0, min(1.0, float(contrast)))
    s = 1.0 + max(-1.0, min(1.0, float(saturation)))
    hi = max(-1.0, min(1.0, float(highlights))) * 0.35
    sh = max(-1.0, min(1.0, float(shadows))) * 0.35

    rgb = pixels[..., :3].astype(np.float32)
    rgb *= (1.0 / 255.0)
    if b != 0.0:
        rgb += b
    offset_c = 0.5 * (1.0 - c)
    rgb *= c
    rgb += offset_c

    lum = (rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722)[..., None]

    if s != 1.0:
        rgb *= s
        rgb += lum * (1.0 - s)

    if hi != 0.0:
        hw = np.clip((lum - 0.5) * 2.0, 0.0, 1.0)
        rgb += hw * hi
    if sh != 0.0:
        sw = np.clip((0.5 - lum) * 2.0, 0.0, 1.0)
        rgb += sw * sh

    np.clip(rgb, 0.0, 1.0, out=rgb)
    rgb *= 255.0
    np.rint(rgb, out=rgb)

    if pixels.shape[2] == 4:
        out = np.empty_like(pixels)
        out[..., :3] = rgb.astype(np.uint8)
        out[..., 3] = pixels[..., 3]
        return np.ascontiguousarray(out)
    return np.ascontiguousarray(rgb.astype(np.uint8))
