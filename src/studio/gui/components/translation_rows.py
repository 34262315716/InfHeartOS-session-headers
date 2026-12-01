"""Compact proofreading rows shared by the workbench and component gallery."""
from __future__ import annotations

from dataclasses import dataclass

from slimgui import imgui

from ..app.themes.asset_browser import asset_browser_colors
from ..paint import draw_ellipsized_text
from ..widgets import CustomWidgets


@dataclass(frozen=True)
class TranslationRow:
    id: str
    source: str
    translation: str
    subtitle: str
    status: str
    problem: bool = False
    reviewed: bool = False


def draw_translation_row(row: TranslationRow, width: float, *, selected: bool, unit: float) -> bool:
    colors = asset_browser_colors()
    height = 47 * unit
    start = imgui.get_cursor_screen_pos()
    clicked = CustomWidgets.invisible_button("##term:" + row.id, (width, height),
                                             flags=imgui.ButtonFlags.ENABLE_NAV)
    draw = imgui.get_window_draw_list()
    end = start[0] + width, start[1] + height
    if selected or imgui.is_item_hovered():
        draw.add_rect_filled(start, end, imgui.get_color_u32(colors["selected"] if selected else colors["hover"]))
    if selected:
        draw.add_rect_filled((start[0], start[1] + 6 * unit), (start[0] + 3 * unit, end[1] - 6 * unit),
                             imgui.get_color_u32(colors["accent"]), unit)
    status_width = min(width * .25, 95 * unit)
    column = (width - status_width - 22 * unit) / 2
    draw_ellipsized_text(draw, (start[0] + 10 * unit, start[1]),
                         (start[0] + column, start[1] + 27 * unit), row.source, colors["text"])
    draw_ellipsized_text(draw, (start[0] + 10 * unit, start[1] + 25 * unit),
                         (start[0] + column, end[1]), row.subtitle, colors["muted"])
    draw_ellipsized_text(draw, (start[0] + column + 8 * unit, start[1]),
                         (end[0] - status_width - 6 * unit, end[1]), row.translation or "—", colors["text"])
    tint = colors["danger"] if row.problem else colors["accent"] if row.reviewed else colors["muted"]
    draw_ellipsized_text(draw, (end[0] - status_width, start[1]), (end[0] - 7 * unit, end[1]), row.status, tint)
    draw.add_line((start[0], end[1]), end, imgui.get_color_u32(colors["line"]))
    imgui.set_cursor_screen_pos((start[0], end[1]))
    imgui.dummy((0, 0))
    return clicked
