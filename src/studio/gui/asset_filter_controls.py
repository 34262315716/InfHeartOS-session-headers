"""Compact condition, option and tag controls shared with the native gallery."""
from __future__ import annotations

from dataclasses import dataclass, field

from slimgui import imgui

from ...i18n import _T
from .app.style_scopes import push_text_input
from .app.themes import get_theme
from .app.themes.asset_browser import asset_browser_colors
from .paint import draw_centered_icon, draw_ellipsized_text
from .material_symbols import material_icon
from .widgets import CustomWidgets
from .tooltip import request_item_tooltip
from .settings_surfaces import draw_settings_selection
from .asset_browser_chrome import browser_popup_surface


@dataclass(frozen=True)
class FilterChip:
    key: str
    label: str
    icon: str = ""
    active: bool = False
    swatch: str = ""
    removable: bool = False


@dataclass(frozen=True)
class FilterStripResult:
    action: str = ""
    height: float = 0
    moved: tuple[str, str] = ()
    rects: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class ChoiceRow:
    label: str
    selected: bool = False
    count: str = ""
    mixed: bool = False


@dataclass(frozen=True)
class TagSuggestion:
    label: str
    selected: bool = True
    uncertain: bool = False


def draw_filter_strip(ident: str, chips: tuple[FilterChip, ...], width: float, *, unit: float, reorder: bool = False) -> FilterStripResult:
    """25-unit chips, 6-unit gaps; wrap to real rows within the available width."""
    start = imgui.get_cursor_screen_pos()
    x, y, action, rects = start[0], start[1], "", {}
    moved = ()
    colors, draw = asset_browser_colors(), imgui.get_window_draw_list()
    for chip in chips:
        size = min(width, imgui.calc_text_size(chip.label)[0] + (37 if chip.icon or chip.swatch else 18) * unit + (21 * unit if chip.removable else 0))
        if x > start[0] and x + size > start[0] + width:
            x, y = start[0], y + 31 * unit
        imgui.set_cursor_screen_pos((x, y))
        if CustomWidgets.invisible_button(ident + chip.key, (max(1, size), 25 * unit), flags=imgui.ButtonFlags.ENABLE_NAV):
            action = chip.key
        if reorder and chip.key not in {"more", "clear", "save"}:
            if imgui.begin_drag_drop_source():
                imgui.set_drag_drop_payload("IHO_FILTER_ORDER", chip.key.encode(), imgui.Cond.ALWAYS)
                imgui.text(chip.label)
                imgui.end_drag_drop_source()
            if imgui.begin_drag_drop_target():
                payload = imgui.accept_drag_drop_payload("IHO_FILTER_ORDER")
                if payload is not None:
                    moved = (payload.data().decode(), chip.key)
                imgui.end_drag_drop_target()
        hi = (x + size, y + 25 * unit)
        neon_selected = chip.active and get_theme().name == "neon"
        if neon_selected:
            fill = (colors["primary_pressed"] if imgui.is_item_active() else
                    colors["primary_hover"] if imgui.is_item_hovered() else colors["primary"])
            draw_settings_selection(draw, (x, y), hi, selected=True, radius=4 * unit,
                                    inset=unit, inner_radius=3 * unit, thickness=unit, accent=fill)
        elif chip.active or imgui.is_item_hovered():
            draw.add_rect_filled((x, y), hi, imgui.get_color_u32(colors["selected"] if chip.active else colors["hover"]), 4 * unit)
        tint = colors["on_primary"] if neon_selected else colors["accent"] if chip.active else colors["muted"]
        offset = 7 * unit
        if chip.swatch:
            rgb = tuple(int(chip.swatch[i:i + 2], 16) / 255 for i in (1, 3, 5))
            draw.add_circle_filled((x + 13 * unit, y + 12.5 * unit), 6 * unit, imgui.get_color_u32((*rgb, 1)))
            offset = 27 * unit
        elif chip.icon:
            draw_centered_icon(draw, (x + 5 * unit, y), (x + 23 * unit, hi[1]), chip.icon, (14 * unit, 14 * unit), tint)
            offset = 27 * unit
        draw_ellipsized_text(draw, (x + offset, y), (hi[0] - (23 if chip.removable else 5) * unit, hi[1]), chip.label, tint, align=(0, .5))
        if chip.removable:
            draw_centered_icon(draw, (hi[0] - 20 * unit, y), hi, material_icon("close"), (12 * unit, 12 * unit), tint)
            if action == chip.key and imgui.get_io().mouse_pos[0] >= hi[0] - 22 * unit:
                action = "remove:" + chip.key
        rects[chip.key] = (x, y, size, 25 * unit)
        x += size + 6 * unit
    height = y - start[1] + 35 * unit
    imgui.set_cursor_screen_pos((start[0], start[1] + height))
    return FilterStripResult(action, height, moved, rects)


def draw_choice_row(ident: str, row: ChoiceRow, width: float, *, unit: float) -> bool:
    colors = asset_browser_colors()
    clicked = CustomWidgets.invisible_button(ident, (width, 29 * unit), flags=imgui.ButtonFlags.ENABLE_NAV)
    lo, hi, draw = imgui.get_item_rect_min(), imgui.get_item_rect_max(), imgui.get_window_draw_list()
    if imgui.is_item_hovered():
        draw.add_rect_filled(lo, hi, imgui.get_color_u32(colors["hover"]), 4 * unit)
    box = (lo[0] + 7 * unit, lo[1] + 8 * unit)
    end = (box[0] + 13 * unit, box[1] + 13 * unit)
    draw.add_rect_filled(box, end, imgui.get_color_u32(colors["accent"] if row.selected else colors["chip"]), 3 * unit)
    if row.mixed:
        draw.add_rect_filled((box[0] + 3 * unit, box[1] + 6 * unit), (end[0] - 3 * unit, box[1] + 8 * unit), imgui.get_color_u32(colors["text"]))
    elif row.selected:
        draw.add_line((box[0] + 3 * unit, box[1] + 7 * unit), (box[0] + 6 * unit, box[1] + 10 * unit), imgui.get_color_u32(colors["bg"]), 1.6 * unit)
        draw.add_line((box[0] + 6 * unit, box[1] + 10 * unit), (box[0] + 11 * unit, box[1] + 3 * unit), imgui.get_color_u32(colors["bg"]), 1.6 * unit)
    # The trailing column (a count or a word such as "Partial") is as wide as
    # its text, up to half the row; the label takes the rest.
    trailing = 0.0
    if row.count:
        trailing = min(max(29 * unit, imgui.calc_text_size(row.count)[0]), (hi[0] - lo[0]) * .5)
    draw_ellipsized_text(draw, (lo[0] + 29 * unit, lo[1]),
                         (hi[0] - (trailing + 12 * unit if row.count else 6 * unit), hi[1]), row.label,
                         colors["text"], align=(0, .5))
    if row.count:
        draw_ellipsized_text(draw, (hi[0] - 6 * unit - trailing, lo[1]), (hi[0] - 6 * unit, hi[1]), row.count,
                             colors["muted"], align=(1, .5))
    return clicked


def draw_tag_filter(ident: str, label: str, *, unit: float, width: float) -> bool:
    """A permanent filled funnel distinguishes browsing from editing tags."""
    result = draw_filter_strip(ident, (FilterChip("tag", label, material_icon("filter")),), width, unit=unit)
    if imgui.is_item_hovered():
        request_item_tooltip(_T("Filter by this tag"))
    return result.action == "tag"


def draw_filter_field(ident: str, value: str, hint: str, width: float, *, unit: float,
                      height: float = 28, radius: float = 4) -> tuple[bool, str]:
    colors = asset_browser_colors()
    scope = push_text_input()
    imgui.push_style_color(imgui.Col.FRAME_BG, colors["input"])
    imgui.push_style_color(imgui.Col.BORDER, colors["line"])
    imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (8 * unit, max(0, (height * unit - imgui.get_font_size()) / 2)))
    imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, radius * unit)
    imgui.push_style_var(imgui.StyleVar.FRAME_BORDER_SIZE, unit)
    imgui.set_next_item_width(max(1, width))
    try:
        return imgui.input_text_with_hint(ident, _T(hint), value)
    finally:
        imgui.pop_style_var(3)
        imgui.pop_style_color(2)
        scope.pop()


def draw_tag_switch(ident: str, label: str, value: bool, width: float, *, unit: float) -> bool:
    colors = asset_browser_colors()
    if CustomWidgets.invisible_button(ident, (width, 30 * unit), flags=imgui.ButtonFlags.ENABLE_NAV):
        value = not value
    lo, hi, draw = imgui.get_item_rect_min(), imgui.get_item_rect_max(), imgui.get_window_draw_list()
    draw_ellipsized_text(draw, lo, (hi[0] - 35 * unit, hi[1]), _T(label), colors["text"], align=(0, .5))
    left = hi[0] - 27 * unit
    draw.add_rect_filled((left, lo[1] + 7 * unit), (hi[0], lo[1] + 23 * unit), imgui.get_color_u32(colors["accent"] if value else colors["track"]), 8 * unit)
    knob = colors["on_primary"] if value and get_theme().name == "neon" else colors["bg"] if value else colors["text"]
    draw.add_circle_filled((hi[0] - (8 if value else 19) * unit, lo[1] + 15 * unit), 5 * unit, imgui.get_color_u32(knob))
    return value


def draw_tag_select(ident: str, label: str, value: str, choices: tuple[tuple[str, str], ...],
                    width: float, *, unit: float, value_label: str = "") -> str:
    """Quiet 30-unit settings row, with its value aligned to the right."""
    colors = asset_browser_colors()
    clicked = CustomWidgets.invisible_button(ident, (width, 30 * unit), flags=imgui.ButtonFlags.ENABLE_NAV)
    lo, hi, draw = imgui.get_item_rect_min(), imgui.get_item_rect_max(), imgui.get_window_draw_list()
    if imgui.is_item_hovered():
        draw.add_rect_filled(lo, hi, imgui.get_color_u32(colors["hover"]), 4 * unit)
    translated_label = _T(label)
    label_width = min(width * .5, imgui.calc_text_size(translated_label)[0] + 12 * unit)
    draw_ellipsized_text(draw, lo, (lo[0] + label_width, hi[1]), translated_label, colors["muted"], align=(0, .5))
    title = value_label or _T(dict(choices).get(value, value))
    draw_ellipsized_text(draw, (lo[0] + label_width, lo[1]), (hi[0] - 20 * unit, hi[1]), title, colors["text"], align=(1, .5))
    draw_centered_icon(draw, (hi[0] - 18 * unit, lo[1]), hi, material_icon("expand"), (12 * unit, 12 * unit), colors["muted"])
    popup = ident + ":menu"
    if clicked:
        imgui.open_popup(popup)
    imgui.set_next_window_pos((lo[0], hi[1] + 4 * unit), imgui.Cond.APPEARING)
    with browser_popup_surface():
        if imgui.begin_popup(popup):
            try:
                for key, text in choices:
                    if draw_choice_row(ident + key, ChoiceRow(_T(text), key == value), width, unit=unit):
                        value = key
                        imgui.close_current_popup()
                if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                    imgui.close_current_popup()
            finally:
                imgui.end_popup()
    return value


def draw_tag_suggestion(ident: str, tag: TagSuggestion, *, unit: float, width: float) -> bool:
    colors = asset_browser_colors()
    size = min(width, imgui.calc_text_size(tag.label)[0] + 34 * unit)
    clicked = CustomWidgets.invisible_button(ident, (max(1, size), 25 * unit), flags=imgui.ButtonFlags.ENABLE_NAV)
    lo, hi, draw = imgui.get_item_rect_min(), imgui.get_item_rect_max(), imgui.get_window_draw_list()
    draw.add_rect_filled(lo, hi, imgui.get_color_u32(colors["suggestion_bg"] if tag.selected else colors["chip"]), 4 * unit)
    if tag.uncertain:
        draw.add_rect(lo, hi, imgui.get_color_u32(colors["muted"]), 4 * unit)
    tint = colors["suggestion_text"] if tag.selected else colors["muted"]
    draw_ellipsized_text(draw, (lo[0] + 7 * unit, lo[1]), (hi[0] - 23 * unit, hi[1]), tag.label,
                        colors["suggestion_text"] if tag.selected else colors["muted"], align=(0, .5))
    cx, cy, radius = hi[0] - 12 * unit, (lo[1] + hi[1]) / 2, 3 * unit
    color = imgui.get_color_u32(tint)
    if tag.selected:
        draw.add_line((cx - radius, cy - radius), (cx + radius, cy + radius), color, unit)
        draw.add_line((cx - radius, cy + radius), (cx + radius, cy - radius), color, unit)
    else:
        draw.add_line((cx - radius, cy), (cx + radius, cy), color, unit)
        draw.add_line((cx, cy - radius), (cx, cy + radius), color, unit)
    return clicked
