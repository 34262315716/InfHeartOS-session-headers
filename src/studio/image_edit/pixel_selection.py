"""Photoshop-style pixel selection: document-frame coverage masks and their edits."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np


SelectionOperation = Literal["replace", "add", "subtract", "intersect"]
SELECTION_OPERATIONS: tuple[SelectionOperation, ...] = ("replace", "add", "subtract", "intersect")
Bounds = tuple[float, float, float, float]
MAX_FEATHER_RADIUS = 250.0
_ROW_CHUNK = 256


def _clip_rows(height: int, top: float, bottom: float) -> tuple[int, int]:
    return max(0, math.floor(top)), min(height, math.ceil(bottom))


def rectangle_mask(width: int, height: int, bounds: Bounds) -> np.ndarray:
    """Hard-edged rectangle snapped to whole pixels, like the rectangular marquee."""
    mask = np.zeros((height, width), dtype=np.uint8)
    x0, y0, x1, y1 = bounds
    left, right = sorted((round(x0), round(x1)))
    top, bottom = sorted((round(y0), round(y1)))
    mask[max(0, top):max(0, min(height, bottom)), max(0, left):max(0, min(width, right))] = 255
    return mask


def ellipse_mask(width: int, height: int, bounds: Bounds) -> np.ndarray:
    """Anti-aliased ellipse inscribed in ``bounds``, sampled at pixel centers."""
    mask = np.zeros((height, width), dtype=np.uint8)
    x0, x1 = sorted(bounds[0::2])
    y0, y1 = sorted(bounds[1::2])
    rx, ry = (x1 - x0) / 2, (y1 - y0) / 2
    if rx <= 0 or ry <= 0:
        return mask
    cx, cy = x0 + rx, y0 + ry
    top, bottom = _clip_rows(height, y0, y1)
    left, right = _clip_rows(width, x0, x1)
    if bottom <= top or right <= left:
        return mask
    xs = (np.arange(left, right, dtype=np.float32) + 0.5 - cx) / rx
    ys = (np.arange(top, bottom, dtype=np.float32) + 0.5 - cy) / ry
    radius = np.sqrt(ys[:, None] ** 2 + xs[None, :] ** 2)
    # Radial distance in pixels approximates the edge distance for a smooth one-pixel ramp.
    coverage = np.clip((1.0 - radius) * min(rx, ry) + 0.5, 0.0, 1.0)
    mask[top:bottom, left:right] = np.rint(coverage * 255).astype(np.uint8)
    return mask


def polygon_mask(width: int, height: int, points: Sequence[tuple[float, float]]) -> np.ndarray:
    """Even-odd fill of a closed polygon at pixel centers; a lasso is a many-point polygon."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(points) < 3:
        return mask
    vertices = np.asarray(points, dtype=np.float64)
    x0, y0 = vertices[:, 0], vertices[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    top, bottom = _clip_rows(height, float(y0.min()), float(y0.max()))
    slope = np.divide(x1 - x0, y1 - y0, out=np.zeros_like(x0), where=y1 != y0)
    for start in range(top, bottom, _ROW_CHUNK):
        end = min(bottom, start + _ROW_CHUNK)
        ys = np.arange(start, end, dtype=np.float64)[:, None] + 0.5
        crossing = (y0[None, :] <= ys) != (y1[None, :] <= ys)
        xs = x0[None, :] + (ys - y0[None, :]) * slope[None, :]
        rows, edges = np.nonzero(crossing)
        columns = np.clip(np.ceil(xs[rows, edges] - 0.5), 0, width).astype(np.intp)
        toggles = np.zeros((end - start, width + 1), dtype=np.int32)
        np.add.at(toggles, (rows, columns), 1)
        inside = (np.cumsum(toggles[:, :width], axis=1) & 1).astype(bool)
        mask[start:end][inside] = 255
    return mask


def box_blur(values: np.ndarray, half: int, axis: int) -> np.ndarray:
    if half <= 0:
        return values
    size = 2 * half + 1
    pad = [(0, 0)] * values.ndim
    pad[axis] = (half + 1, half)
    total = np.cumsum(np.pad(values, pad, mode="edge"), axis=axis, dtype=np.float32)
    count = values.shape[axis]
    upper = np.take(total, np.arange(size, size + count), axis=axis)
    lower = np.take(total, np.arange(0, count), axis=axis)
    return ((upper - lower) / size).astype(np.float32)


def feather_mask(mask: np.ndarray, radius: float) -> np.ndarray:
    """Soften edges by ``radius`` pixels with three box passes approximating a Gaussian."""
    if not math.isfinite(radius) or radius < 0 or radius > MAX_FEATHER_RADIUS:
        raise ValueError("Invalid feather radius")
    if radius < 0.5:
        return mask
    sigma = radius / 2
    half = max(1, round((math.sqrt(4 * sigma * sigma + 1) - 1) / 2))
    rows = np.flatnonzero(mask.any(axis=1))
    if not rows.size:
        return mask
    columns = np.flatnonzero(mask.any(axis=0))
    # Three passes spread at most 3 * half pixels; blur only that window.
    reach = 3 * half + 1
    top, bottom = max(0, int(rows[0]) - reach), min(mask.shape[0], int(rows[-1]) + 1 + reach)
    left, right = max(0, int(columns[0]) - reach), min(mask.shape[1], int(columns[-1]) + 1 + reach)
    values = mask[top:bottom, left:right].astype(np.float32)
    for _ in range(3):
        values = box_blur(box_blur(values, half, 0), half, 1)
    result = mask.copy()
    result[top:bottom, left:right] = np.rint(np.clip(values, 0, 255)).astype(np.uint8)
    return result


def combine_masks(current: np.ndarray | None, shape: np.ndarray, operation: SelectionOperation) -> np.ndarray:
    if operation == "replace" or (current is None and operation == "add"):
        return shape.copy()
    if current is None:
        return np.zeros_like(shape)
    if operation == "add":
        return np.maximum(current, shape)
    if operation == "subtract":
        return np.minimum(current, 255 - shape)
    if operation == "intersect":
        return np.minimum(current, shape)
    raise ValueError("Unknown selection operation")


def element_affine(origin: tuple[float, float], unit_x: tuple[float, float],
                   unit_y: tuple[float, float]) -> np.ndarray:
    """2x3 native-to-document matrix from the images of (0,0), (1,0) and (0,1)."""
    return np.array([[unit_x[0] - origin[0], unit_y[0] - origin[0], origin[0]],
                     [unit_x[1] - origin[1], unit_y[1] - origin[1], origin[1]]], dtype=np.float64)


def sample_native(mask: np.ndarray, affine: np.ndarray, native_size: tuple[int, int]) -> np.ndarray:
    """Nearest-sample a document-frame mask at each native pixel center of a layer."""
    width, height = native_size
    doc_height, doc_width = mask.shape
    out = np.zeros((height, width), dtype=np.uint8)
    us = np.arange(width, dtype=np.float64) + 0.5
    if affine[0, 1] == 0 and affine[1, 0] == 0:
        # Unrotated layers: columns map from u alone and rows from v alone, so
        # one 1-D lookup per axis replaces the per-pixel coordinate grid.
        xs = np.floor(affine[0, 0] * us + affine[0, 2]).astype(np.intp)
        ys = np.floor(affine[1, 1] * (np.arange(height, dtype=np.float64) + 0.5) + affine[1, 2]).astype(np.intp)
        columns = np.flatnonzero((xs >= 0) & (xs < doc_width))
        rows = np.flatnonzero((ys >= 0) & (ys < doc_height))
        if columns.size and rows.size:
            out[np.ix_(rows, columns)] = mask[np.ix_(ys[rows], xs[columns])]
        return out
    for start in range(0, height, _ROW_CHUNK):
        end = min(height, start + _ROW_CHUNK)
        vs = np.arange(start, end, dtype=np.float64)[:, None] + 0.5
        xs = np.floor(affine[0, 0] * us[None, :] + affine[0, 1] * vs + affine[0, 2]).astype(np.intp)
        ys = np.floor(affine[1, 0] * us[None, :] + affine[1, 1] * vs + affine[1, 2]).astype(np.intp)
        valid = (xs >= 0) & (xs < doc_width) & (ys >= 0) & (ys < doc_height)
        out[start:end][valid] = mask[ys[valid], xs[valid]]
    return out


def boundary_runs(mask: np.ndarray, max_cells: int = 512, max_runs: int = 4000,
                  step: int | None = None) -> np.ndarray:
    """Selection outline as merged axis-aligned runs (N, 4) of document coordinates.

    ``step`` samples the mask every ``step`` pixels; by default it fits ``max_cells``.
    """
    height, width = mask.shape
    if step is None:
        step = max(1, math.ceil(max(width, height) / max_cells))
    while True:
        cells = mask[step // 2::step, step // 2::step] >= 128
        padded = np.pad(cells, 1)
        runs = [*_axis_runs(padded[1:, 1:-1] != padded[:-1, 1:-1], horizontal=True),
                *_axis_runs((padded[1:-1, 1:] != padded[1:-1, :-1]).T, horizontal=False)]
        if len(runs) <= max_runs or step >= max(width, height):
            break
        step *= 2
    if not runs:
        return np.zeros((0, 4), dtype=np.float32)
    result = np.asarray(runs, dtype=np.float32) * step
    result[:, 0::2] = np.minimum(result[:, 0::2], width)
    result[:, 1::2] = np.minimum(result[:, 1::2], height)
    return result


def _axis_runs(edges: np.ndarray, *, horizontal: bool) -> list[tuple[int, int, int, int]]:
    """Merge consecutive edge cells of each line; ``edges[line, position]``."""
    padded = np.pad(edges.astype(np.int8), ((0, 0), (1, 1)))
    change = np.diff(padded, axis=1)
    starts_line, starts = np.nonzero(change == 1)
    _ends_line, ends = np.nonzero(change == -1)
    if horizontal:
        return [(int(a), int(line), int(b), int(line)) for line, a, b in zip(starts_line, starts, ends)]
    return [(int(line), int(a), int(line), int(b)) for line, a, b in zip(starts_line, starts, ends)]


class PixelSelection:
    """The active document selection; ``None`` mask means everything is editable."""

    def __init__(self) -> None:
        self.mask: np.ndarray | None = None
        self._last: np.ndarray | None = None
        self.revision = 0

    @property
    def active(self) -> bool:
        return self.mask is not None

    def mask_for(self, width: int, height: int) -> np.ndarray | None:
        """The mask if it still matches the document frame; a crop or resize drops it."""
        if self.mask is None:
            return None
        if self.mask.shape != (height, width):
            self.deselect()
            return None
        return self.mask

    def _set(self, mask: np.ndarray | None) -> None:
        self.mask = mask
        self.revision += 1

    def apply(self, shape: np.ndarray, operation: SelectionOperation, *, feather: float = 0.0) -> None:
        if operation not in SELECTION_OPERATIONS:
            raise ValueError("Unknown selection operation")
        current = self.mask if self.mask is not None and self.mask.shape == shape.shape else None
        combined = combine_masks(current, feather_mask(shape, feather), operation)
        self._set(combined if combined.any() else None)

    def select_all(self, width: int, height: int) -> None:
        self._set(np.full((height, width), 255, dtype=np.uint8))

    def deselect(self) -> None:
        if self.mask is not None:
            self._last = self.mask
            self._set(None)

    def reselect(self, width: int, height: int) -> bool:
        if self._last is None or self._last.shape != (height, width):
            return False
        self._set(self._last)
        return True

    def invert(self, width: int, height: int) -> None:
        current = self.mask_for(width, height)
        if current is not None:
            inverted = 255 - current
            self._set(inverted if inverted.any() else None)

    def feather(self, radius: float) -> None:
        if self.mask is not None:
            self._set(feather_mask(self.mask, radius))

    def bounds(self) -> tuple[int, int, int, int] | None:
        if self.mask is None:
            return None
        rows = np.flatnonzero(self.mask.any(axis=1))
        columns = np.flatnonzero(self.mask.any(axis=0))
        if not rows.size:
            return None
        return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1
