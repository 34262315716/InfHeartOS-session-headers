"""Deterministic RGBA atlas slicing in top-left image coordinates.

Every bounds tuple is ``(x0, y0, x1, y1)`` with an exclusive right/bottom
edge. Returned pixels own their storage; slicing never changes the source.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Sequence

import numpy as np


Bounds = tuple[int, int, int, int]
MAX_SLICES = 4096


@dataclass(frozen=True)
class AtlasSlice:
    """One numbered atlas tile with its position in the original image."""

    index: int
    bounds: Bounds
    rgba: np.ndarray


def _validate_rgba(rgba: np.ndarray) -> tuple[int, int]:
    if not isinstance(rgba, np.ndarray) or rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError("Expected an H x W x 4 RGBA array")
    if rgba.dtype != np.uint8:
        raise ValueError("Expected uint8 RGBA pixels")
    height, width = rgba.shape[:2]
    if height < 1 or width < 1:
        raise ValueError("Image width and height must be positive")
    return height, width


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _nonnegative_int(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Slice offsets and gaps must be nonnegative integers")
    return int(value)


def validate_bounds(bounds: Bounds, width: int, height: int) -> Bounds:
    if (len(bounds) != 4 or any(isinstance(value, bool) or not isinstance(value, Integral)
                              for value in bounds)):
        raise ValueError("Slice bounds must contain four pixel coordinates")
    x0, y0, x1, y1 = bounds
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Slice bounds must lie inside the image")
    return int(x0), int(y0), int(x1), int(y1)


def _slice_area(width: int, height: int, region: Bounds | None,
                offset_x: int, offset_y: int) -> Bounds:
    x0, y0, x1, y1 = validate_bounds(region if region is not None else (0, 0, width, height), width, height)
    x0 += _nonnegative_int(offset_x)
    y0 += _nonnegative_int(offset_y)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Slice offset leaves no image area")
    return x0, y0, x1, y1


def grid_bounds(width: int, height: int, *, rows: int, columns: int,
                region: Bounds | None = None, offset_x: int = 0, offset_y: int = 0,
                gap_x: int = 0, gap_y: int = 0) -> tuple[Bounds, ...]:
    """Calculate a grid without reading or allocating image pixels."""
    rows, columns = _positive_int(rows, "rows"), _positive_int(columns, "columns")
    if rows * columns > MAX_SLICES:
        raise ValueError("Too many atlas slices")
    x0, y0, x1, y1 = _slice_area(width, height, region, offset_x, offset_y)
    gap_x, gap_y = _nonnegative_int(gap_x), _nonnegative_int(gap_y)
    usable_width = x1 - x0 - (columns - 1) * gap_x
    usable_height = y1 - y0 - (rows - 1) * gap_y
    if usable_width < columns or usable_height < rows:
        raise ValueError("Grid and gaps leave empty slices")
    return tuple((x0 + col * usable_width // columns + col * gap_x,
                  y0 + row * usable_height // rows + row * gap_y,
                  x0 + (col + 1) * usable_width // columns + col * gap_x,
                  y0 + (row + 1) * usable_height // rows + row * gap_y)
                 for row in range(rows) for col in range(columns))


def cell_bounds(width: int, height: int, *, cell_width: int, cell_height: int,
                include_partial: bool = True, region: Bounds | None = None,
                offset_x: int = 0, offset_y: int = 0, gap_x: int = 0,
                gap_y: int = 0) -> tuple[Bounds, ...]:
    """Fixed-size cells with independent gutters; trailing gutters are omitted."""
    cell_width = _positive_int(cell_width, "cell_width")
    cell_height = _positive_int(cell_height, "cell_height")
    if type(include_partial) is not bool:
        raise ValueError("include_partial must be a bool")
    x0, y0, x1, y1 = _slice_area(width, height, region, offset_x, offset_y)
    gap_x, gap_y = _nonnegative_int(gap_x), _nonnegative_int(gap_y)
    columns = (x1 - x0 + gap_x + (cell_width - 1 if include_partial else 0)) // (cell_width + gap_x)
    rows = (y1 - y0 + gap_y + (cell_height - 1 if include_partial else 0)) // (cell_height + gap_y)
    if rows * columns > MAX_SLICES:
        raise ValueError("Too many atlas slices")
    if rows < 1 or columns < 1:
        raise ValueError("Image contains no full-size cells")
    return tuple((x, y, min(x + cell_width, x1), min(y + cell_height, y1))
                 for row in range(rows) for col in range(columns)
                 for x, y in ((x0 + col * (cell_width + gap_x), y0 + row * (cell_height + gap_y)),))


def slice_by_bounds(rgba: np.ndarray, bounds: Sequence[Bounds]) -> list[AtlasSlice]:
    height, width = _validate_rgba(rgba)
    if len(bounds) > MAX_SLICES:
        raise ValueError("Too many atlas slices")
    checked = tuple(validate_bounds(rect, width, height) for rect in bounds)
    return [AtlasSlice(index, rect, rgba[rect[1]:rect[3], rect[0]:rect[2]].copy())
            for index, rect in enumerate(checked, 1)]


def slice_by_grid(rgba: np.ndarray, *, rows: int, columns: int,
                  region: Bounds | None = None, offset_x: int = 0, offset_y: int = 0,
                  gap_x: int = 0, gap_y: int = 0) -> list[AtlasSlice]:
    """Divide every pixel into near-equal rows and columns, in row-major order.

    Remainder pixels go to the later rows/columns. Counts larger than the
    corresponding image dimension are invalid because they create empty tiles.
    """
    height, width = _validate_rgba(rgba)
    return slice_by_bounds(rgba, grid_bounds(width, height, rows=rows, columns=columns,
        region=region, offset_x=offset_x, offset_y=offset_y, gap_x=gap_x, gap_y=gap_y))


def slice_by_cell_size(
    rgba: np.ndarray,
    *,
    cell_width: int,
    cell_height: int,
    include_partial: bool = True,
    region: Bounds | None = None,
    offset_x: int = 0,
    offset_y: int = 0,
    gap_x: int = 0,
    gap_y: int = 0,
) -> list[AtlasSlice]:
    """Cut fixed-size cells; optionally retain smaller right/bottom edge cells."""
    height, width = _validate_rgba(rgba)
    return slice_by_bounds(rgba, cell_bounds(width, height, cell_width=cell_width,
        cell_height=cell_height, include_partial=include_partial, region=region,
        offset_x=offset_x, offset_y=offset_y, gap_x=gap_x, gap_y=gap_y))


def _guide_edges(guides: Sequence[int], size: int, name: str) -> list[int]:
    if not isinstance(guides, Sequence) or isinstance(guides, (str, bytes)):
        raise ValueError(f"{name} must contain pixel-boundary integers")
    positions: list[int] = []
    for guide in guides:
        if isinstance(guide, bool) or not isinstance(guide, Integral) or not 0 < guide < size:
            raise ValueError(f"{name} guides must lie strictly inside the image")
        positions.append(int(guide))
    if len(set(positions)) != len(positions):
        raise ValueError(f"{name} guides must be unique")
    return [0, *sorted(positions), size]


def slice_by_guides(
    rgba: np.ndarray,
    *,
    vertical: Sequence[int] = (),
    horizontal: Sequence[int] = (),
) -> list[AtlasSlice]:
    """Cut along explicit x/y pixel boundaries, independent of guide order."""
    height, width = _validate_rgba(rgba)
    return slice_by_bounds(rgba, guide_bounds(width, height, vertical=vertical, horizontal=horizontal))


def guide_bounds(width: int, height: int, *, vertical: Sequence[int] = (),
                  horizontal: Sequence[int] = ()) -> tuple[Bounds, ...]:
    if (not isinstance(vertical, Sequence) or isinstance(vertical, (str, bytes))
            or not isinstance(horizontal, Sequence) or isinstance(horizontal, (str, bytes))):
        raise ValueError("Guides must contain pixel-boundary integers")
    if (len(vertical) + 1) * (len(horizontal) + 1) > MAX_SLICES:
        raise ValueError("Too many atlas slices")
    xs = _guide_edges(vertical, width, "vertical")
    ys = _guide_edges(horizontal, height, "horizontal")
    return tuple((x0, y0, x1, y1) for y0, y1 in zip(ys, ys[1:])
                 for x0, x1 in zip(xs, xs[1:]))


def slice_by_alpha(
    rgba: np.ndarray,
    *,
    alpha_threshold: int = 1,
    min_area: int = 1,
    connectivity: int = 8,
) -> list[AtlasSlice]:
    """Crop opaque connected regions and clear unrelated pixels in each crop.

    Pixels with alpha below the threshold do not belong to a component. A
    component's tile keeps its own RGBA samples, including non-opaque alpha.
    """
    height, width = _validate_rgba(rgba)
    alpha_threshold = _positive_int(alpha_threshold, "alpha_threshold")
    if alpha_threshold > 255:
        raise ValueError("alpha_threshold must not exceed 255")
    min_area = _positive_int(min_area, "min_area")
    if isinstance(connectivity, bool) or not isinstance(connectivity, Integral) or connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    mask = rgba[..., 3] >= alpha_threshold
    runs: list[tuple[int, int, int]] = []
    parents: list[int] = []
    previous: list[int] = []
    diagonal = 1 if connectivity == 8 else 0
    padded = np.empty(width + 2, dtype=bool)
    padded[0] = padded[-1] = False
    for y in range(height):
        padded[1:-1] = mask[y]
        transitions = np.diff(padded.view(np.int8))
        starts = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1)
        current: list[int] = []
        previous_start = 0
        for x0, x1 in zip(starts, ends):
            run_id = len(runs)
            runs.append((y, int(x0), int(x1)))
            parents.append(run_id)
            current.append(run_id)
            while previous_start < len(previous) and runs[previous[previous_start]][2] + diagonal <= x0:
                previous_start += 1
            candidate = previous_start
            while candidate < len(previous) and runs[previous[candidate]][1] < x1 + diagonal:
                prior_id = previous[candidate]
                left = _root(parents, run_id)
                right = _root(parents, prior_id)
                if left != right:
                    parents[max(left, right)] = min(left, right)
                candidate += 1
        previous = current

    grouped: dict[int, list[int]] = {}
    for run_id in range(len(runs)):
        grouped.setdefault(_root(parents, run_id), []).append(run_id)
    regions: list[tuple[Bounds, list[int]]] = []
    for component in grouped.values():
        area = sum(runs[run_id][2] - runs[run_id][1] for run_id in component)
        if area < min_area:
            continue
        x0 = min(runs[run_id][1] for run_id in component)
        x1 = max(runs[run_id][2] for run_id in component)
        y0 = runs[component[0]][0]
        y1 = runs[component[-1]][0] + 1
        regions.append(((x0, y0, x1, y1), component))

    regions.sort(key=lambda region: (region[0][1], region[0][0], region[0][3], region[0][2]))
    tiles: list[AtlasSlice] = []
    for bounds, component in regions:
        x0, y0, x1, y1 = bounds
        crop = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
        for run_id in component:
            y, start, end = runs[run_id]
            crop[y - y0, start - x0:end - x0] = rgba[y, start:end]
        tiles.append(AtlasSlice(index=len(tiles) + 1, bounds=bounds, rgba=crop))
    return tiles


def _root(parents: list[int], run_id: int) -> int:
    while parents[run_id] != run_id:
        parents[run_id] = parents[parents[run_id]]
        run_id = parents[run_id]
    return run_id
