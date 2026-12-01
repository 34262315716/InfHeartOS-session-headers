"""Shared display proxy and downsampling for canvas previews and committed frames.

Provides box (area-average) premultiplied alpha downsampling so the live
preview and committed frame match exactly without shimmering or shifting.
"""
from __future__ import annotations

import math

import numpy as np


# Canvas display resolution shared by live previews and committed frames.
# It matches TexturePool.MAX_TEXTURE_DIMENSION, the file-texture fallback.
DISPLAY_MAX_EDGE = 1024


def _block_sums(rgba: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum premultiplied RGB and alpha over ``step`` x ``step`` blocks.

    Integer accumulation keeps the result exact; zero padding only adds
    transparent pixels, which contribute nothing to either sum.
    """
    height, width = rgba.shape[:2]
    out_h, out_w = math.ceil(height / step), math.ceil(width / step)
    padded_h, padded_w = out_h * step, out_w * step
    if (padded_h, padded_w) != (height, width):
        padded = np.zeros((padded_h, padded_w, 4), dtype=np.uint8)
        padded[:height, :width] = rgba
        rgba = padded
    # Reduce one block row at a time: float32 sums of <= 64 * 255 * 255 per
    # row are exact, and the temporaries stay a single image row band tall.
    premultiplied = np.zeros((out_h, out_w, 3), dtype=np.float32)
    alpha_sum = np.zeros((out_h, out_w), dtype=np.float32)
    for offset in range(step):
        band = rgba[offset::step].reshape(out_h, out_w, step, 4)
        alpha = band[..., 3].astype(np.float32)
        alpha_sum += alpha.sum(axis=2)
        premultiplied += np.einsum("hwsc,hws->hwc", band[..., :3].astype(np.float32), alpha)
    return premultiplied, alpha_sum


def downsample_display_proxy(rgba: np.ndarray, max_edge: int = 1024) -> tuple[np.ndarray, int]:
    """Downsample uint8 RGBA array using premultiplied area-averaging.

    Returns:
        (proxy_rgba, step) where step is the integer decimation factor.
        If step <= 1, returns a copy of the input and step 1.
    """
    if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError("downsample_display_proxy requires a uint8 RGBA array")
    height, width = rgba.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive")
    if not isinstance(max_edge, int) or max_edge < 1:
        raise ValueError("max_edge must be a positive integer")
    step = max(1, math.ceil(max(height, width) / max_edge))
    if step <= 1:
        return rgba.copy(), 1
    return downsample_by_step(rgba, step), step


def downsample_by_step(rgba: np.ndarray, step: int) -> np.ndarray:
    """Area-average ``rgba`` by a fixed integer ``step``.

    Edge blocks average only their real pixels, so a sub-rectangle starting on
    a block boundary produces exactly the same proxy pixels as the full image.
    """
    height, width = rgba.shape[:2]
    premultiplied, alpha_sum = _block_sums(rgba, step)
    out_h, out_w = alpha_sum.shape
    rows = np.minimum(step, height - np.arange(out_h) * step)
    columns = np.minimum(step, width - np.arange(out_w) * step)
    counts = (rows[:, None] * columns[None, :]).astype(np.float32)
    out = np.zeros((out_h, out_w, 4), dtype=np.uint8)
    visible = alpha_sum > 0
    safe_alpha = np.maximum(alpha_sum, 1.0)
    color = np.rint(premultiplied / safe_alpha[..., None])
    out[..., :3] = np.where(visible[..., None], np.clip(color, 0, 255), 0).astype(np.uint8)
    out[..., 3] = np.rint(alpha_sum / counts).astype(np.uint8)
    return out


def update_downsampled(previous_rgba: np.ndarray, previous_proxy: np.ndarray, rgba: np.ndarray,
                       step: int, block: int = 256) -> np.ndarray | None:
    """Proxy of ``rgba`` reusing ``previous_proxy`` wherever pixels are unchanged.

    Compares the two native images in ``block``-pixel squares (rounded up to
    whole proxy steps) and re-averages only differing squares, which yields
    exactly ``downsample_by_step(rgba, step)``. Returns ``None`` when the
    shapes differ and a full rebuild is required.
    """
    if previous_rgba.shape != rgba.shape or step < 1:
        return None
    if previous_rgba is rgba:
        return previous_proxy
    height, width = rgba.shape[:2]
    edge = step * max(1, math.ceil(block / step))
    proxy = previous_proxy.copy()
    for top in range(0, height, edge):
        bottom = min(height, top + edge)
        before_band, after_band = previous_rgba[top:bottom], rgba[top:bottom]
        if np.array_equal(before_band, after_band):
            continue
        for left in range(0, width, edge):
            right = min(width, left + edge)
            after = after_band[:, left:right]
            if np.array_equal(before_band[:, left:right], after):
                continue
            proxy[top // step:math.ceil(bottom / step), left // step:math.ceil(right / step)] = (
                downsample_by_step(after, step) if step > 1 else after)
    return proxy


def orient_rgba(rgba: np.ndarray, turns: int, *, flip_horizontal: bool = False,
                flip_vertical: bool = False) -> np.ndarray:
    """Rotate clockwise by quarter ``turns`` and mirror, matching image_transforms."""
    result = np.rot90(rgba, k=(4 - turns % 4) % 4, axes=(0, 1)) if turns % 4 else rgba
    if flip_horizontal:
        result = result[:, ::-1]
    if flip_vertical:
        result = result[::-1]
    return np.ascontiguousarray(result)


def proxy_rect(bounds: tuple[float, float, float, float], step: int,
               shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Map native ``(left, top, right, bottom)`` bounds to whole proxy pixels."""
    height, width = shape
    left = max(0, min(width, math.floor(bounds[0] / step)))
    top = max(0, min(height, math.floor(bounds[1] / step)))
    right = max(0, min(width, math.ceil(bounds[2] / step)))
    bottom = max(0, min(height, math.ceil(bounds[3] / step)))
    return left, top, right, bottom


def union_rect(first: tuple[int, int, int, int] | None,
               second: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    if first is None:
        return second
    return (min(first[0], second[0]), min(first[1], second[1]),
            max(first[2], second[2]), max(first[3], second[3]))


def tile_dirty_rect_indices(
    bounds: tuple[int, int, int, int],
    tile_size: int,
    width: int,
    height: int,
) -> list[tuple[int, int]]:
    """Return list of (row, col) tile indices touched by (left, top, right, bottom) bounds.

    Bounds are in proxy pixel coordinates.
    """
    x0, y0, x1, y1 = bounds
    x0 = max(0, min(width, int(x0)))
    x1 = max(0, min(width, int(x1)))
    y0 = max(0, min(height, int(y0)))
    y1 = max(0, min(height, int(y1)))
    if x1 <= x0 or y1 <= y0:
        return []
    col_min = x0 // tile_size
    col_max = (x1 - 1) // tile_size
    row_min = y0 // tile_size
    row_max = (y1 - 1) // tile_size
    return [(row, column) for row in range(row_min, row_max + 1) for column in range(col_min, col_max + 1)]


def compute_rgb_histogram(rgba: np.ndarray, bins: int = 32) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Compute compact RGB histogram tuple from uint8 RGBA array."""
    if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] not in (3, 4) or rgba.dtype != np.uint8:
        raise ValueError("compute_rgb_histogram requires uint8 RGB or RGBA array")
    if bins <= 0:
        raise ValueError("Histogram bins must be positive")
    channels: list[tuple[int, ...]] = []
    for channel in range(3):
        counts = np.bincount(rgba[..., channel].ravel().astype(np.int32) * bins // 256, minlength=bins)
        channels.append(tuple(int(value) for value in counts.tolist()))
    return channels[0], channels[1], channels[2]
