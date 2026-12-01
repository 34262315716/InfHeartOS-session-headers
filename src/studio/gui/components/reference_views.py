"""Stable named slots laid out with the existing reference thumbnail metrics."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from slimgui import imgui


@dataclass(frozen=True)
class ReferenceViewSlot:
    key: str
    label: str
    empty_icon: str = "media/source_add"


CellRenderer = Callable[[ReferenceViewSlot, float], None]


class ReferenceViewQueue:
    """Layout only; the caller uses its normal reference-image cell renderer."""

    def __init__(self, identifier: str) -> None:
        self.identifier = identifier

    @staticmethod
    def draw_drop_preview(pmin: tuple[float, float], pmax: tuple[float, float],
                          texture: int, texture_size: tuple[int, int], rounding: float) -> None:
        """Preview a pending assignment without creating an interactive item."""
        width = max(1.0, pmax[0] - pmin[0] - 10.0)
        height = max(1.0, pmax[1] - pmin[1] - imgui.get_font_size() - 12.0)
        scale = min(width / max(1, texture_size[0]), height / max(1, texture_size[1]))
        size = (texture_size[0] * scale, texture_size[1] * scale)
        low = (pmin[0] + 5.0 + (width - size[0]) * .5, pmin[1] + 5.0 + (height - size[1]) * .5)
        high = (low[0] + size[0], low[1] + size[1])
        imgui.get_window_draw_list().add_image_rounded(
            texture, low, high, (0, 0), (1, 1), imgui.get_color_u32((1, 1, 1, .65)),
            min(rounding, min(size) * .22),
        )

    def render(self, slots: tuple[ReferenceViewSlot, ...], *,
               layout: tuple[int, float, float], row_gap: float,
               draw_cell: CellRenderer) -> tuple[tuple[float, float], tuple[float, float]]:
        columns, size, column_gap = layout
        origin = tuple(imgui.get_cursor_screen_pos())
        imgui.push_id(self.identifier)
        imgui.push_style_var(imgui.StyleVar.CELL_PADDING, (row_gap, row_gap))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0, 0))
        try:
            for index, slot in enumerate(slots):
                x = origin[0] + (index % columns) * (size + column_gap)
                y = origin[1] + (index // columns) * (size + row_gap)
                imgui.set_cursor_screen_pos((x, y))
                imgui.push_id(slot.key)
                try:
                    draw_cell(slot, size)
                finally:
                    imgui.pop_id()
            rows = (len(slots) + columns - 1) // columns if slots else 0
            height = rows * size + max(0, rows - 1) * row_gap
            width = min(columns, len(slots)) * size + max(0, min(columns, len(slots)) - 1) * column_gap
            imgui.set_cursor_screen_pos((origin[0], origin[1] + height))
            imgui.dummy((0.0, 0.0))
        finally:
            imgui.pop_style_var(2)
            imgui.pop_id()
        return origin, (origin[0] + width, origin[1] + height)
