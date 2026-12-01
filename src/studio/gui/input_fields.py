"""Shared neutral input surfaces for review cards and workspace forms."""
from __future__ import annotations

from dataclasses import dataclass

from slimgui import imgui

from .app.style_scopes import push_text_input
from .app.keyboard_router import request_current_keyboard_focus, publish_current_text_input
from .app.themes import get_theme
from .app.themes.base import Theme
from .app.themes.const import _rgb
from .app.themes.presentation import is_palette_theme
from .app.themes.scheme import Color
from .paint import draw_smooth_rect, draw_smooth_rect_filled


@dataclass(frozen=True)
class InputSurface:
    fill: Color = _rgb(43, 51, 61)
    border: Color = _rgb(99, 115, 134)
    hovered_border: Color = _rgb(124, 142, 163)
    focused_border: Color = _rgb(42, 130, 228)
    placeholder: Color = _rgb(155, 168, 184)
    selection: Color = _rgb(42, 130, 228, .22)


NEUTRAL_INPUT = InputSurface()
_input_theme: Theme | None = None
_input_colors = NEUTRAL_INPUT


def input_surface(theme: Theme) -> InputSurface:
    """Keep neutral input ink and its surface on the same theme snapshot."""
    global _input_theme, _input_colors
    if theme is not _input_theme:
        _input_theme = theme
        p = theme.palette
        _input_colors = (InputSurface(
            fill=p.input_area_bg, border=p.border, hovered_border=p.text_muted,
            focused_border=p.accent, placeholder=p.text_muted,
            selection=theme.controls.text_input.selection,
        ) if is_palette_theme(theme) else NEUTRAL_INPUT)
    return _input_colors


def input_field(ident: str, value: str, *, hint: str = "", width: float = 0.0,
                height: float = 0.0, unit: float = 1.0, multiline: bool = False,
                focus: bool = False, rounding: float | None = None,
                colors: InputSurface | None = None) -> tuple[bool, str, bool]:
    """Use native editing while drawing one consistent, always-visible shell."""
    font_size = imgui.get_font_size()
    available = max(1.0, imgui.get_content_region_avail()[0] - 1.0)
    width = min(available, width) if width > 0.0 else available
    height = max(font_size + 8.0 * unit, height or 40.0 * unit)
    theme = get_theme()
    colors = input_surface(theme) if colors is None else colors
    radius = theme.radius.control_inner if rounding is None else rounding
    origin = tuple(imgui.get_cursor_screen_pos())
    end = origin[0] + width, origin[1] + height
    dl = imgui.get_window_draw_list()
    draw_smooth_rect_filled(dl, origin, end, imgui.get_color_u32(colors.fill),
                            radius, target="controls")
    pad_y = 8.0 * unit if multiline else max(0.0, (height - font_size) * .5)
    padding = 12.0 * unit, pad_y
    scope = push_text_input()
    imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, padding)
    imgui.push_style_var(imgui.StyleVar.FRAME_BORDER_SIZE, 0.0)
    imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, radius)
    # Multiline input is a child window. Its later draw list must not hide
    # the shared background, border or empty-field hint drawn in the parent.
    for slot in (imgui.Col.FRAME_BG, imgui.Col.FRAME_BG_HOVERED, imgui.Col.FRAME_BG_ACTIVE):
        imgui.push_style_color(slot, (0.0, 0.0, 0.0, 0.0))
    imgui.push_style_color(imgui.Col.TEXT_SELECTED_BG, colors.selection)
    imgui.push_style_color(imgui.Col.TEXT_DISABLED, colors.placeholder)
    try:
        if focus:
            request_current_keyboard_focus()
            imgui.set_keyboard_focus_here()
        if multiline:
            changed, value = imgui.input_text_multiline(
                ident, value, (width, height),
                imgui.InputTextFlags.WORD_WRAP | imgui.InputTextFlags.CTRL_ENTER_FOR_NEW_LINE)
        else:
            imgui.set_next_item_width(width)
            changed, value = imgui.input_text_with_hint(ident, hint, value)
        active, hovered = imgui.is_item_active(), imgui.is_item_hovered()
        publish_current_text_input(active)
        activated = imgui.is_item_activated()
        if imgui.is_item_visible():
            border = (colors.focused_border if active else
                      colors.hovered_border if hovered else colors.border)
            draw_smooth_rect(dl, (origin[0] + 1.0, origin[1] + 1.0),
                             (end[0] - 1.0, end[1] - 1.0), imgui.get_color_u32(border),
                             radius, max(1.0, unit), target="controls")
            if multiline and not value and not active:
                lo = origin[0] + padding[0], origin[1] + padding[1]
                hi = end[0] - padding[0], end[1] - padding[1]
                dl.push_clip_rect(lo, hi, True)
                try:
                    dl.add_text(imgui.get_font(), font_size, lo,
                                imgui.get_color_u32(colors.placeholder), hint,
                                max(1.0, hi[0] - lo[0]))
                finally:
                    dl.pop_clip_rect()
        return changed, value, activated
    finally:
        imgui.pop_style_color(5)
        imgui.pop_style_var(3)
        scope.pop()
