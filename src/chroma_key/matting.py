"""Pure numpy helpers for interactive chroma-key previews.

The old implementation delegates the matte to Blender's compositor.  The
viewport editor needs a small, deterministic preview that can be recalculated
when a control changes, without creating a temporary Scene or NodeTree.  These
functions intentionally know nothing about Blender or ImGui so they can also
be used by background export code and unit tests.
"""
from __future__ import annotations

import colorsys
import math

import numpy as np


def _validate_pixels(pixels: np.ndarray) -> None:
    if pixels.ndim != 3 or pixels.shape[0] <= 0 or pixels.shape[1] <= 0:
        raise ValueError("Image pixels must be a non-empty HWC array")
    if pixels.shape[2] not in (3, 4):
        raise ValueError("Image pixels must have RGB or RGBA channels")


def estimate_key_color_rgba(
    pixels: np.ndarray,
    *,
    max_side: int = 256,
    hue_bins: int = 48,
) -> tuple[float, float, float]:
    """Estimate a saturated dominant background color from an RGBA image."""
    _validate_pixels(pixels)
    if max_side <= 0 or hue_bins <= 0:
        raise ValueError("Key-color estimator limits must be positive")
    rgba = np.asarray(pixels, dtype=np.float32)
    height, width = rgba.shape[:2]
    step = max(1, int(math.ceil(max(height, width) / max_side)))
    sample = rgba[::step, ::step, :]
    rgb = np.clip(sample[..., :3] / 255.0, 0.0, 1.0)
    alpha = sample[..., 3] / 255.0 if sample.shape[2] == 4 else np.ones(rgb.shape[:2], dtype=np.float32)
    bins = np.zeros((hue_bins, 4), dtype=np.float64)
    flat_rgb = rgb.reshape(-1, 3)
    flat_alpha = alpha.reshape(-1)
    for color, opacity in zip(flat_rgb, flat_alpha):
        if opacity < 0.08:
            continue
        hue, saturation, value = colorsys.rgb_to_hsv(
            float(color[0]), float(color[1]), float(color[2]),
        )
        if saturation < 0.06 or (saturation < 0.12 and value < 0.16):
            continue
        weight = saturation * saturation * (value + 0.08) * float(opacity)
        index = min(hue_bins - 1, int(hue * hue_bins))
        bins[index, :3] += color * weight
        bins[index, 3] += weight
    best = bins[int(np.argmax(bins[:, 3]))]
    if best[3] <= 1e-8:
        return 0.5, 0.5, 0.5
    color = best[:3] / best[3]
    return (
        float(np.clip(color[0], 0.0, 1.0)),
        float(np.clip(color[1], 0.0, 1.0)),
        float(np.clip(color[2], 0.0, 1.0)),
    )


def apply_chroma_key_rgba(
    pixels: np.ndarray,
    key_color: tuple[float, float, float],
    *,
    tolerance: float = 0.25,
    falloff: float = 0.08,
) -> np.ndarray:
    """Return an RGBA copy with pixels near ``key_color`` made transparent.

    ``tolerance`` is the fully-transparent radius in normalized RGB distance;
    ``falloff`` is a soft edge after that radius.  Existing alpha is preserved
    and multiplied by the matte so already-transparent input stays transparent.
    """
    _validate_pixels(pixels)
    if len(key_color) != 3 or any(not math.isfinite(float(value)) for value in key_color):
        raise ValueError("Key color must contain three finite values")
    if not math.isfinite(float(tolerance)) or not math.isfinite(float(falloff)):
        raise ValueError("Chroma-key controls must be finite")
    tolerance = float(np.clip(tolerance, 0.0, 1.0))
    falloff = float(np.clip(falloff, 0.0, 1.0))
    key = np.asarray(key_color, dtype=np.float32).reshape(1, 1, 3)
    key = np.clip(key, 0.0, 1.0)
    values = np.asarray(pixels, dtype=np.uint8)
    rgb = values[..., :3].astype(np.float32) / 255.0
    distance = np.sqrt(np.mean(np.square(rgb - key), axis=2))
    if falloff <= 1e-8:
        matte = (distance >= tolerance).astype(np.float32)
    else:
        matte = np.clip((distance - tolerance) / falloff, 0.0, 1.0)
    if values.shape[2] == 4:
        matte *= values[..., 3].astype(np.float32) / 255.0
    output = np.empty((values.shape[0], values.shape[1], 4), dtype=np.uint8)
    output[..., :3] = values[..., :3]
    output[..., 3] = np.rint(matte * 255.0).astype(np.uint8)
    return output
