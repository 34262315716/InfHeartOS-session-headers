"""Content-sized media actions with stable wrapping and a trailing primary action."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


MediaDetailRect = tuple[float, float, float, float]


@dataclass(frozen=True)
class MediaDetailAction:
    key: str
    label: str
    icon: str = ""
    primary: bool = False
    enabled: bool = True
    tooltip: str = ""


@dataclass(frozen=True)
class MediaDetailLayout:
    rects: tuple[MediaDetailRect, ...]
    height: float


def media_detail_action_layout(widths: tuple[float, ...], available_width: float,
                               gap: float, height: float, *,
                               primary_index: int | None = None) -> MediaDetailLayout:
    """Return local button rectangles in input order and the required row height.

    Inputs already include the caller's font, padding and display scale. A
    fitting toolbar uses one row; overflowing toolbars use at most two actions
    per row. Secondary actions retain their order, while the primary action is
    placed last and right aligned. Only an action wider than the entire row is
    narrowed; button heights and otherwise fitting label widths are preserved.
    """
    if (not all(isfinite(value) and value >= 0.0
                for value in (*widths, available_width, gap))
            or not isfinite(height) or height <= 0.0):
        raise ValueError("Media detail dimensions must be finite and nonnegative, with positive height")
    if primary_index is not None and not 0 <= primary_index < len(widths):
        raise ValueError("The primary media action index is outside the action list")
    if not widths:
        return MediaDetailLayout((), 0.0)

    fitted = tuple(min(width, available_width) for width in widths)
    order = [index for index in range(len(widths)) if index != primary_index]
    if primary_index is not None:
        order.append(primary_index)
    fits_one_row = sum(widths) + gap * (len(widths) - 1) <= available_width
    row_limit = len(widths) if fits_one_row else 2
    rows: list[list[int]] = []
    row: list[int] = []
    occupied = 0.0
    for index in order:
        next_width = occupied + (gap if row else 0.0) + fitted[index]
        if row and (len(row) >= row_limit or next_width > available_width):
            rows.append(row)
            row = []
            occupied = 0.0
        occupied += (gap if row else 0.0) + fitted[index]
        row.append(index)
    rows.append(row)

    rects: list[MediaDetailRect] = [(0.0, 0.0, 0.0, height)] * len(widths)
    for row_index, indices in enumerate(rows):
        x = 0.0
        y = row_index * (height + gap)
        for index in indices:
            width = fitted[index]
            if index == primary_index:
                x = available_width - width
            rects[index] = (x, y, width, height)
            x += width + gap
    return MediaDetailLayout(tuple(rects), len(rows) * height + (len(rows) - 1) * gap)
