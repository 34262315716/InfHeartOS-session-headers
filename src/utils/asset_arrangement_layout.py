"""Pure, deterministic placement of bounds in an XY layout coordinate system."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, isqrt
from numbers import Real


_MIN_OCCUPANCY = 1e-4


@dataclass(frozen=True)
class LayoutBounds:
    """Axis-aligned bounds already projected into the caller's layout frame."""

    key: str
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]


def _finite_float(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _point(value: Sequence[float], label: str) -> tuple[float, float, float]:
    try:
        length = len(value)
    except TypeError as exc:
        raise ValueError(f"{label} must contain three coordinates") from exc
    if length != 3:
        raise ValueError(f"{label} must contain three coordinates")
    return (
        _finite_float(value[0], label),
        _finite_float(value[1], label),
        _finite_float(value[2], label),
    )


def _midpoint(low: float, high: float) -> float:
    return low * 0.5 + high * 0.5


def _cell_centers(sizes: Sequence[float], gap: float) -> list[float]:
    centers: list[float] = []
    edge = 0.0
    for index, size in enumerate(sizes):
        centers.append(_finite_float(edge + size * 0.5, "Layout extent"))
        edge = _finite_float(edge + size, "Layout extent")
        if index + 1 < len(sizes):
            edge = _finite_float(edge + gap, "Layout extent")
    return centers


def automatic_ground_gap(bounds: Sequence[LayoutBounds]) -> float:
    """Use typical asset scale, including height when its footprint is flat.

    Taking one maximum extent per asset prevents thin board depth from making
    spacing disappear. The median prevents a single large asset from dictating
    the gap for a larger batch. Entirely dimensionless selections use 0.1 units.
    """
    sizes: list[float] = []
    for item in bounds:
        low = _point(item.minimum, "minimum")
        high = _point(item.maximum, "maximum")
        if any(low[axis] > high[axis] for axis in range(3)):
            raise ValueError("minimum must not exceed maximum")
        extent = max(_finite_float(high[axis] - low[axis], "Bounds extent") for axis in range(3))
        if extent > 0:
            sizes.append(extent)
    if not sizes:
        return .1
    sizes.sort()
    middle = len(sizes) // 2
    typical_size = sizes[middle] if len(sizes) % 2 else _midpoint(sizes[middle - 1], sizes[middle])
    return max(typical_size * .1, _MIN_OCCUPANCY)


def padded_ground_bounds(bounds: Sequence[LayoutBounds]) -> tuple[LayoutBounds, ...]:
    """Reserve a visible XY slot for thin assets without changing their geometry."""
    minimum_size = automatic_ground_gap(bounds)
    padded: list[LayoutBounds] = []
    for item in bounds:
        low, high = list(item.minimum), list(item.maximum)
        for axis in range(2):
            if high[axis] - low[axis] < minimum_size:
                center = _midpoint(low[axis], high[axis])
                low[axis] = _finite_float(center - minimum_size * .5, "Padded minimum")
                high[axis] = _finite_float(center + minimum_size * .5, "Padded maximum")
        padded.append(LayoutBounds(item.key, tuple(low), tuple(high)))
    return tuple(padded)


def layout_offsets(
    bounds: Sequence[LayoutBounds],
    *,
    mode: str = "GRID",
    columns: int = 0,
    gap: float = 0.2,
    anchor: tuple[float, float, float] | None = None,
    depth_align: str = "MIN",
    cell_align: str = "CENTER",
) -> dict[str, tuple[float, float, float]]:
    """Return translations for bounds without changing their sizes or orientation.

    GRID follows input order, left to right and then top to bottom (+Y to -Y).
    A zero column count uses ceil(sqrt(count)); ROW and COLUMN ignore the
    validated column count. Cells use each column's maximum X extent and each
    row's maximum Y extent, separated by ``gap``. Z extents never affect cells.
    CENTER centers each item in its cell; TOP_LEFT aligns left and top edges.
    Zero-width or zero-height bounds reserve a 1e-4 slot on that axis, so point
    objects remain distinct even with a zero gap.

    The actual combined XY bounds are centered on ``anchor[:2]``. MIN aligns
    every lower Z boundary with ``anchor[2]``; CENTER aligns every Z midpoint.
    If anchor is omitted, use the input's overall XY midpoint and its lowest Z
    (MIN) or overall Z midpoint (CENTER). Coordinates and returned translations
    are all in the same layout frame; callers own projection and world updates.

    Invalid options, duplicate/non-string keys, inverted or non-finite bounds,
    and unrepresentable layout extents/translations raise ValueError. Options
    are validated for empty input as well; valid empty input returns {}.
    """
    if mode not in ("GRID", "ROW", "COLUMN"):
        raise ValueError("mode must be GRID, ROW or COLUMN")
    if depth_align not in ("MIN", "CENTER"):
        raise ValueError("depth_align must be MIN or CENTER")
    if cell_align not in ("CENTER", "TOP_LEFT"):
        raise ValueError("cell_align must be CENTER or TOP_LEFT")
    if isinstance(columns, bool) or not isinstance(columns, int) or columns < 0:
        raise ValueError("columns must be a nonnegative integer")
    gap = _finite_float(gap, "gap")
    if gap < 0:
        raise ValueError("gap must be nonnegative")
    target_anchor = None if anchor is None else _point(anchor, "anchor")

    checked: list[LayoutBounds] = []
    dimensions: list[tuple[float, float, float]] = []
    seen: set[str] = set()
    for item in bounds:
        if not isinstance(item, LayoutBounds):
            raise ValueError("bounds must contain LayoutBounds instances")
        if not isinstance(item.key, str):
            raise ValueError("Each bounds key must be a string")
        if item.key in seen:
            raise ValueError(f"Duplicate bounds key: {item.key}")
        seen.add(item.key)
        low = _point(item.minimum, "minimum")
        high = _point(item.maximum, "maximum")
        if any(low[axis] > high[axis] for axis in range(3)):
            raise ValueError("minimum must not exceed maximum")
        size = (
            _finite_float(high[0] - low[0], "Bounds extent"),
            _finite_float(high[1] - low[1], "Bounds extent"),
            _finite_float(high[2] - low[2], "Bounds extent"),
        )
        checked.append(LayoutBounds(item.key, low, high))
        dimensions.append(size)
    if not checked:
        return {}

    if target_anchor is None:
        low = tuple(min(item.minimum[axis] for item in checked) for axis in range(3))
        high = tuple(max(item.maximum[axis] for item in checked) for axis in range(3))
        target_anchor = (
            _midpoint(low[0], high[0]),
            _midpoint(low[1], high[1]),
            low[2] if depth_align == "MIN" else _midpoint(low[2], high[2]),
        )

    count = len(checked)
    if mode == "ROW":
        column_count = count
    elif mode == "COLUMN":
        column_count = 1
    else:
        column_count = min(columns, count) if columns else isqrt(count - 1) + 1
    row_count = (count + column_count - 1) // column_count
    widths = [0.0] * column_count
    heights = [0.0] * row_count
    for index, size in enumerate(dimensions):
        row, column = divmod(index, column_count)
        widths[column] = max(widths[column], size[0] or _MIN_OCCUPANCY)
        heights[row] = max(heights[row], size[1] or _MIN_OCCUPANCY)
    x_centers = _cell_centers(widths, gap)
    y_centers = _cell_centers(heights, gap)
    destinations: list[tuple[float, float]] = []
    for index, size in enumerate(dimensions):
        row, column = divmod(index, column_count)
        x, y = x_centers[column], -y_centers[row]
        if cell_align == "TOP_LEFT":
            x -= (widths[column] - size[0]) * .5
            y += (heights[row] - size[1]) * .5
        destinations.append((x, y))
    # Center the real union, including asymmetric arrangements of degenerate bounds.
    layout_center = tuple(
        _midpoint(
            min(destination[axis] - size[axis] * 0.5 for destination, size in zip(destinations, dimensions)),
            max(destination[axis] + size[axis] * 0.5 for destination, size in zip(destinations, dimensions)),
        )
        for axis in range(2)
    )

    offsets: dict[str, tuple[float, float, float]] = {}
    for item, destination in zip(checked, destinations):
        center_x = _midpoint(item.minimum[0], item.maximum[0])
        center_y = _midpoint(item.minimum[1], item.maximum[1])
        source_z = item.minimum[2] if depth_align == "MIN" else _midpoint(item.minimum[2], item.maximum[2])
        offsets[item.key] = (
            _finite_float(target_anchor[0] + (destination[0] - layout_center[0]) - center_x, "X translation"),
            _finite_float(target_anchor[1] + (destination[1] - layout_center[1]) - center_y, "Y translation"),
            _finite_float(target_anchor[2] - source_z, "Z translation"),
        )
    return offsets
