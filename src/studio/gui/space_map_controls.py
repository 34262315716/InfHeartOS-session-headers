"""Consistent control sizing and Material symbols for creative-space views."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

from slimgui import imgui

from .app.themes import get_theme
from .app.themes.const import _rgb
from .app.themes.scheme import Color, state
from .activity_island_motion import Transition
from .controls import BoxStyle, Dropdown, DropdownStyle, text_button_style
from .input_fields import input_field
from .material_symbols import material_icon
from .paint import draw_centered_icon, draw_ellipsized_text, draw_smooth_rect, draw_smooth_rect_filled
from ..audio.sound_manager import SoundManager
from .tooltip import request_item_tooltip


@dataclass(frozen=True)
class MapControlStyle:
    fill: Color
    hovered: Color
    text: Color
    muted: Color
    border: Color
    danger: Color
    dropdown: DropdownStyle
    accent: Color = _rgb(42, 130, 228)
    accent_hover: Color = _rgb(62, 146, 237)
    accent_pressed: Color = _rgb(34, 106, 190)
    selected: Color = _rgb(29, 55, 82)


_THEME = None
_STYLE: MapControlStyle | None = None
_STYLE_UNIT = 0.0
_TRIGGER_RECTS: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {}
_HOVER_MOTION: dict[int, tuple[Transition, float]] = {}


def control_style(unit: float = 1.0) -> MapControlStyle:
    global _THEME, _STYLE, _STYLE_UNIT
    theme = get_theme()
    if theme is not _THEME or unit != _STYLE_UNIT:
        p = theme.palette
        label = state(p.text, disabled=p.text_disabled)
        fill = state(p.surface, p.surface_hovered)
        _STYLE = MapControlStyle(
            p.surface, p.surface_hovered, p.text, _rgb(170, 176, 176), p.border, p.danger,
            DropdownStyle(
                BoxStyle(12.0 * unit, fill=fill,
                         strokes=((state(_rgb(99, 115, 134), _rgb(124, 142, 163)), unit),)),
                label, p.text, p.surface, 16.0 * unit,
                text_button_style(fill, label, rounding=12.0 * unit),
                _rgb(29, 55, 82), arrow_icon=material_icon("expand"),
                arrow_icon_open=material_icon("collapse"), arrow_size=24.0 * unit,
                selected_box=BoxStyle(12.0 * unit, fill=state(_rgb(29, 55, 82)),
                                      strokes=((state(_rgb(42, 130, 228)), unit),)) ))
        _THEME, _STYLE_UNIT = theme, unit
    return _STYLE


def map_button(ident: str, label: str = "", *, action: str = "",
               size: tuple[float, float] = (0.0, 40.0), unit: float = 1.0,
               enabled: bool = True, selected: bool = False, primary: bool = False,
               danger: bool = False, tip: str = "",
               redraw: Callable[[], None] | None = None,
               reduced_motion: bool = False) -> bool:
    t = control_style(unit)
    width = size[0] if size[0] > 0 else max(1.0, imgui.get_content_region_avail()[0])
    height = max(1.0, size[1])
    imgui.begin_disabled(not enabled)
    try:
        clicked = imgui.invisible_button(ident, (width, height))
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        if imgui.is_item_visible():
            hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
            now, key = imgui.get_time(), imgui.get_item_id()
            motion, seen = _HOVER_MOTION.get(key, (None, 0.0))
            if motion is None or now - seen > 1.0 or now < seen:
                motion = Transition()
            motion.retarget(float(hovered or active), now, duration=.12,
                            reduced_motion=reduced_motion or not enabled)
            amount = motion.sample(now)
            if len(_HOVER_MOTION) > 512:
                _HOVER_MOTION.clear()
            _HOVER_MOTION[key] = (motion, now)
            if redraw is not None and motion.is_running(now):
                redraw()
            if primary:
                base, over = t.accent, t.accent_hover
            elif selected:
                base = over = t.selected
            else:
                base, over = t.fill, t.danger if danger else t.hovered
            fill = tuple(a + (b - a) * amount for a, b in zip(base, over))
            if primary and active:
                fill = t.accent_pressed
            dl = imgui.get_window_draw_list()
            radius = min(12.0 * unit, height * .5)
            draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), radius, target="controls")
            if selected:
                draw_smooth_rect(dl, (lo[0] + 1, lo[1] + 1), (hi[0] - 1, hi[1] - 1),
                                 imgui.get_color_u32(t.accent), radius, max(1.0, unit), target="controls")
            tint = (1.0, 1.0, 1.0, 1.0) if primary else t.text
            left, right = lo[0] + 12.0 * unit, hi[0] - 12.0 * unit
            if action:
                icon_extent = (20.0 if label else 24.0) * unit
                icon_lo = (left, lo[1]) if label else lo
                icon_hi = (left + icon_extent, hi[1]) if label else hi
                extent = min(icon_extent, height - 8.0 * unit, width - 8.0 * unit)
                if extent > 0:
                    draw_centered_icon(dl, icon_lo, icon_hi, material_icon(action), (extent, extent), tint)
                if label:
                    left += icon_extent + 8.0 * unit
            if label:
                draw_ellipsized_text(dl, (min(left, right), lo[1]), (right, hi[1]),
                                     label, tint, (0.0 if action else .5, .5))
        if tip and imgui.is_item_hovered():
            request_item_tooltip(tip)
        if imgui.is_item_hovered() and enabled:
            SoundManager.get_instance().play_ui_sound("button", "hover", item_id=imgui.get_item_id())
        if clicked and enabled:
            SoundManager.get_instance().play_ui_sound(
                "button", "click", sound_key="generate" if primary else "switch")
        return bool(clicked and enabled)
    finally:
        imgui.end_disabled()


def map_input(ident: str, value: str, *, hint: str = "", width: float = 0.0,
              unit: float = 1.0) -> tuple[bool, str]:
    changed, value, _activated = input_field(ident, value, hint=hint, width=width,
                                            height=max(30.0, imgui.get_frame_height()), unit=unit,
                                            rounding=12.0 * unit)
    return changed, value


def map_combo(ident: str, index: int, labels: list[str], *, width: float = 0.0,
              unit: float = 1.0) -> tuple[bool, int]:
    if not labels:
        return False, index
    index = min(max(0, index), len(labels) - 1)
    available = max(1.0, imgui.get_content_region_avail()[0])
    dropdown = Dropdown(control_style(unit).dropdown, ident).size(
        min(width, available) if width > 0 else available, max(30.0, imgui.get_frame_height()))
    changed, chosen = dropdown.render(labels[index], list(enumerate(labels)), index)
    if dropdown.trigger_rect is not None:
        if len(_TRIGGER_RECTS) > 64:
            _TRIGGER_RECTS.clear()
        lo, hi = dropdown.trigger_rect
        _TRIGGER_RECTS[imgui.get_id(ident)] = (tuple(lo), tuple(hi))
    if dropdown.trigger_hovered and dropdown.preview_truncated:
        request_item_tooltip(labels[index])
    return changed, int(chosen)


def map_combo_rect(ident: str) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Return the trigger bounds even when an open popup changed the last item."""
    return _TRIGGER_RECTS.get(imgui.get_id(ident))
