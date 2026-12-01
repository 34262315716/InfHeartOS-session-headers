"""Shared asset-bench capsule headers for Studio windows and dialogs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from slimgui import imgui

from ...i18n import _T
from .app.themes import Theme, get_theme
from .app.themes.presentation import is_palette_theme, workspace_colors
from .app.themes.scheme import Color
from .generation_controls import emit_generation_pattern
from .header_close import HEADER_CLOSE_ICON, draw_header_close_button
from .paint import (StrokeLayer, draw_centered_icon, draw_ellipsized_text,
                    draw_gradient_circle_surface, draw_smooth_gradient_rect_filled,
                    draw_smooth_rect, stroke_layers)
from .panel_resize import draw_window_drag_handle
from .refresh_icon_button import draw_refresh_icon_visual
from .texture import TexturePool
from .tooltip import BLENDER_TOOLTIP_DELAY_MS, hover_delay_elapsed, request_item_tooltip
from .widgets import CustomWidgets, mouse_hovering_rect

if TYPE_CHECKING:
    from .app.renderer import FontManager


@dataclass
class PanelHeaderState:
    scroll: float = 0.0
    title_sizes: dict[tuple[str, float], tuple[float, float]] = field(default_factory=dict)
    font: imgui.Font | None = None


@dataclass(frozen=True)
class PanelHeaderAction:
    key: str
    icon: str
    tooltip: str
    enabled: bool = True
    sound_key: str | None = None
    animate_refresh: bool = False


@dataclass(frozen=True)
class PanelHeaderResult:
    closed: bool
    drag_delta: tuple[float, float]
    title_rect: tuple[float, float, float, float]
    close_rect: tuple[float, float, float, float]
    action: str = ""
    action_rects: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)


_action_theme: Theme | None = None
_action_fills: tuple[Color, ...] = ()
_action_strokes: tuple[StrokeLayer, ...] = ()
_action_hint_state = PanelHeaderState()


def draw_header_action_button(ident: str, icon: str, diameter: float, *,
                              tooltip: str = "", enabled: bool = True,
                              theme: Theme | None = None,
                              state: PanelHeaderState | None = None,
                              sound_key: str | None = None,
                              animate_refresh: bool = False) -> bool:
    """A neutral circular action, with a visible resting surface and stable hitbox."""
    global _action_theme, _action_fills, _action_strokes
    theme = theme if theme is not None else get_theme()
    if _action_theme is not theme:
        fill = theme.controls.buttons.default.fill
        _action_fills = (fill.normal, fill.hovered, fill.pressed, fill.disabled)
        _action_strokes = stroke_layers(theme.controls.window.stroke)
        _action_theme = theme
    imgui.begin_disabled(not enabled)
    try:
        clicked = CustomWidgets.invisible_button(ident, (diameter, diameter), sound_key=sound_key)
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        index = 3 if not enabled else 2 if imgui.is_item_active() else 1 if imgui.is_item_hovered() else 0
        fill = _action_fills[index]
        dl = imgui.get_window_draw_list()
        draw_gradient_circle_surface(dl, lo, hi, fill, fill, _action_strokes)
        tint = theme.palette.text if enabled else theme.palette.text_disabled
        if animate_refresh:
            draw_refresh_icon_visual(ident + ":icon", icon, (lo[0] + hi[0]) * .5,
                                     (lo[1] + hi[1]) * .5, diameter * .55,
                                     hovered=enabled and (imgui.is_item_hovered() or imgui.is_item_active()),
                                     tint_col=tint)
        else:
            draw_centered_icon(dl, lo, hi, icon, (diameter * .55, diameter * .55), tint)
        hint_state = state if state is not None else _action_hint_state
        if tooltip and hover_delay_elapsed(hint_state, ident, imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED), BLENDER_TOOLTIP_DELAY_MS):
            request_item_tooltip(_T(tooltip))
        return bool(clicked and enabled)
    finally:
        imgui.end_disabled()


def draw_panel_header(fonts: FontManager, state: PanelHeaderState, ident: str,
                      title: str, icon: str, *, label: str = "", unit: float = 1.0,
                      draggable: bool = False, theme: Theme | None = None,
                      compact: bool = False,
                      actions: tuple[PanelHeaderAction, ...] = (),
                      closable: bool = True, close_id: str | None = None,
                      close_tooltip: str = "Close",
                      close_icon: str = HEADER_CLOSE_ICON,
                      title_font_size: float | None = None,
                      stroke_unit: float | None = None,
                      icon_scale: float = .5, icon_tint: Color | None = None,
                      width: float | None = None) -> PanelHeaderResult:
    """Render one production header; its owner decides what close means."""
    theme = theme if theme is not None else get_theme()
    dl = imgui.get_window_draw_list()
    available = max(1.0, imgui.get_content_region_avail()[0])
    if width is not None:
        available = max(1.0, min(available, width))
    compact = compact or available < 320.0 * unit
    title_size = title_font_size if title_font_size is not None else (19.0 if compact else 24.0) * unit
    body_height = imgui.get_font_size()
    fonts.push_h1_font(title_size)
    try:
        actual_title_height = imgui.get_font_size()
    finally:
        fonts.pop_font()
    if actual_title_height < body_height:
        # A title never reads smaller than the text it heads, whatever unit the owner passed.
        title_size *= body_height / actual_title_height
        actual_title_height = body_height
    height = max((36.0 if compact else 60.0) * unit,
                 actual_title_height + (8.0 if compact else 12.0) * unit)
    spacing = imgui.get_style().item_spacing[0]
    controls = len(actions) + int(closable)
    control_size = min(height, max(1.0, (available - controls * spacing - 1.0) / (controls + 1)))
    width = max(1.0, available - controls * (control_size + spacing))
    origin = tuple(imgui.get_cursor_screen_pos())
    lo, hi = origin, (origin[0] + width, origin[1] + height)
    rounding = min(theme.radius.pill * unit, height * .5)
    colors = workspace_colors(theme)
    header_left, header_right = colors["header_left"], colors["header_right"]
    outline_unit = unit if stroke_unit is None else stroke_unit
    draw_smooth_gradient_rect_filled(dl, lo, hi, header_left, header_right, rounding, target="surfaces")
    state.scroll = (state.scroll + imgui.get_io().delta_time / 4.6) % 1.0
    _stroke(lo, hi, rounding, outline_unit, theme)
    emit_generation_pattern(lo, hi, state.scroll, rounding=rounding, scale=(80.0 if compact else 160.0) * unit, theme=theme)
    circle_width = min(height, width)
    circle_hi = (lo[0] + circle_width, hi[1])
    draw_smooth_gradient_rect_filled(dl, lo, circle_hi, header_left, header_right, rounding, target="surfaces")
    _stroke(lo, circle_hi, rounding, outline_unit, theme)
    icon_size = min(height, circle_width) * max(.1, min(icon_scale, 1.0))
    icon_lo = (lo[0] + (circle_width - icon_size) * .5, lo[1] + (height - icon_size) * .5)
    icon_hi = (icon_lo[0] + icon_size, icon_lo[1] + icon_size)
    if icon_tint is not None or is_palette_theme(theme):
        dl.add_image(TexturePool.get_tex_id(icon), icon_lo, icon_hi,
                     col=imgui.get_color_u32(icon_tint if icon_tint is not None else theme.palette.text_muted))
    else:
        dl.add_image(TexturePool.get_tex_id(icon), icon_lo, icon_hi)
    translated = _T(title)
    text_x = circle_hi[0] + (10.0 if compact else 14.0) * unit
    fonts.push_h1_font(title_size)
    try:
        if state.font is not fonts.heavy_font:
            state.title_sizes.clear()
            state.font = fonts.heavy_font
        key = (translated, float(imgui.get_font_size()))
        if key not in state.title_sizes:
            if len(state.title_sizes) >= 16:
                state.title_sizes.clear()
            state.title_sizes[key] = tuple(imgui.calc_text_size(translated))
        title_size = state.title_sizes[key]
        truncated = draw_ellipsized_text(dl, (text_x, lo[1]), (max(text_x, hi[0] - 14.0 * unit), hi[1]),
                                        translated, theme.palette.text)
    finally:
        fonts.pop_font()
    if label and not truncated:
        fonts.push_h5_font((10.0 if compact else 14.0) * unit)
        try:
            # The tag is decoration: shown whole or not at all, never as "INFHE…".
            label_x = text_x + title_size[0] + 8.0 * unit
            tag_key = ("tag", label, float(imgui.get_font_size()))
            if tag_key not in state.title_sizes:
                state.title_sizes[tag_key] = tuple(imgui.calc_text_size(label))
            if label_x + state.title_sizes[tag_key][0] <= hi[0] - 8.0 * unit + .5:
                draw_ellipsized_text(dl, (label_x, lo[1] + (height - title_size[1]) * .5),
                                    (max(label_x, hi[0] - 8.0 * unit), hi[1]), label,
                                    theme.palette.text, align=(0.0, 0.0))
        finally:
            fonts.pop_font()
    if draggable:
        _, delta = draw_window_drag_handle(ident + ":drag", (width, height))
    else:
        imgui.dummy((width, height))
        delta = (0.0, 0.0)
    if hover_delay_elapsed(state, ident + ":title", bool(truncated and mouse_hovering_rect(lo, hi)), BLENDER_TOOLTIP_DELAY_MS):
        request_item_tooltip(translated)
    selected_action = ""
    action_rects: dict[str, tuple[float, float, float, float]] = {}
    for action in actions:
        imgui.same_line()
        imgui.set_cursor_screen_pos((imgui.get_cursor_screen_pos()[0], origin[1] + (height - control_size) * .5))
        action_origin = tuple(imgui.get_cursor_screen_pos())
        if draw_header_action_button(ident + ":action:" + action.key, action.icon, control_size,
                                     tooltip=action.tooltip, enabled=action.enabled, theme=theme, state=state,
                                     sound_key=action.sound_key, animate_refresh=action.animate_refresh):
            selected_action = action.key
        action_rects[action.key] = (*action_origin, control_size, control_size)
    close_rect = (hi[0], hi[1], 0.0, 0.0)
    clicked = False
    if closable:
        imgui.same_line()
        imgui.set_cursor_screen_pos((imgui.get_cursor_screen_pos()[0], origin[1] + (height - control_size) * .5))
        close_origin = tuple(imgui.get_cursor_screen_pos())
        clicked = draw_header_close_button(close_id or ident + ":close", control_size, theme=theme, icon=close_icon)
        if hover_delay_elapsed(state, close_id or ident + ":close", imgui.is_item_hovered(), BLENDER_TOOLTIP_DELAY_MS):
            request_item_tooltip(_T(close_tooltip))
        close_rect = (*close_origin, control_size, control_size)
    return PanelHeaderResult(clicked, delta, (*lo, width, height), close_rect, selected_action, action_rects)


def _stroke(lo: tuple[float, float], hi: tuple[float, float], rounding: float,
            unit: float, theme: Theme) -> None:
    stroke = theme.controls.window.stroke
    thickness = stroke.thickness * unit
    dl = imgui.get_window_draw_list()
    if stroke.outer:
        draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(stroke.outer), rounding, thickness, target="surfaces")
    if stroke.inner:
        draw_smooth_rect(dl, (lo[0] + thickness, lo[1] + thickness),
                         (hi[0] - thickness, hi[1] - thickness), imgui.get_color_u32(stroke.inner),
                         max(0.0, rounding - thickness), thickness, target="surfaces")
