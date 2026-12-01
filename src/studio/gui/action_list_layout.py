"""A readable action list using the same card IDs and gesture/approval routes."""
from __future__ import annotations

from dataclasses import replace

from .action_card_layout import ActionCardLayout


def action_list_layout(layout: ActionCardLayout, *, count: int, offset: int, unit: float = 1.0) -> ActionCardLayout:
    if layout.hand is None or layout.capacity == 0:
        return layout
    x, y, width, height = layout.hand
    capacity = min(count, 4, max(1, int((height - 10 * unit) / (48 * unit))))
    list_width = min(width, 420 * unit)
    list_height = min(height, (capacity * 48 + 10) * unit)
    x += (width - list_width) / 2
    y += height - list_height
    offset = min(max(0, offset), max(0, count - capacity))
    rows = tuple((x + 5 * unit, y + 5 * unit + index * 48 * unit,
                  max(1.0, list_width - 42 * unit), 42 * unit) for index in range(capacity))
    gear = (x + list_width - 31 * unit, y + list_height - 31 * unit, 26 * unit, 26 * unit)
    previous = (gear[0], gear[1] - 64 * unit, 26 * unit, 26 * unit) if count > capacity else None
    following = (gear[0], gear[1] - 32 * unit, 26 * unit, 26 * unit) if count > capacity else None
    return replace(layout, cards=rows, expanded_cards=rows, hand=(x, y, list_width, list_height),
                   settings=gear, previous=previous, next=following, offset=offset, capacity=capacity)
