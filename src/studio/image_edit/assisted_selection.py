"""Local color-based object proposals for the Marquee tool's Object shape.

These masks are editable starting points, never semantic object recognition.
"""
from __future__ import annotations

import math

import numpy as np

from ...chroma_key.matting import apply_chroma_key_rgba


_MAX_BACKGROUND_SAMPLES = 8192


def _background_samples(source: np.ndarray, left: int, top: int, right: int, bottom: int) -> np.ndarray:
    height, width = source.shape[:2]
    padding = max(4, min(64, round(min(right - left, bottom - top) * 0.1)))
    x0, y0 = max(0, left - padding), max(0, top - padding)
    x1, y1 = min(width, right + padding), min(height, bottom + padding)
    area = source[y0:y1, x0:x1]
    ring = np.ones(area.shape[:2], dtype=bool)
    ring[top - y0:bottom - y0, left - x0:right - x0] = False
    samples = area[ring & (area[..., 3] > 0)]
    if len(samples) > _MAX_BACKGROUND_SAMPLES:
        samples = samples[::math.ceil(len(samples) / _MAX_BACKGROUND_SAMPLES)]
    return samples


def box_color_mask(
    source: np.ndarray, box: tuple[int, int, int, int], *,
    tolerance: float = 0.12, falloff: float = 0.06,
) -> tuple[np.ndarray, str, tuple[str, ...]]:
    """Object inside a pixel box: everything that differs from the box's surrounding color.

    Returns a full-frame uint8 mask, the method used and any quality warnings.
    """
    height, width = source.shape[:2]
    left, top = max(0, box[0]), max(0, box[1])
    right, bottom = min(width, box[2]), min(height, box[3])
    crop = source[top:bottom, left:right]
    if crop.size == 0:
        raise ValueError("Box does not cover source pixels")
    mask = np.zeros((height, width), dtype=np.uint8)
    foreground = crop[..., 3] > 0
    warnings: tuple[str, ...] = ()
    method = "box_color"
    background = _background_samples(source, left, top, right, bottom)
    if background.size:
        median = np.median(background[..., :3], axis=0) / 255.0
        key_input = crop.copy()
        key_input[..., 3] = 255
        matte = apply_chroma_key_rgba(key_input, tuple(float(value) for value in median),
                                      tolerance=tolerance, falloff=falloff)
        selection = matte[..., 3].copy()
        selection[~foreground] = 0
        if not np.any(selection):
            selection[foreground] = 255
            warnings = ("color_indistinguishable",)
            method = "box_fallback"
        elif np.mean(np.max(np.abs(background[..., :3].astype(np.int16)
                                       - np.rint(median * 255).astype(np.int16)), axis=1)) > 40:
            warnings = ("mixed_surroundings",)
    else:
        selection = np.where(foreground, 255, 0).astype(np.uint8)
        warnings = ("no_background_sample",)
        method = "box_fallback"
    mask[top:bottom, left:right] = selection
    return mask, method, warnings
