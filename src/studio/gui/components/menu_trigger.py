"""The composer's dropdown trigger: an icon, a label and the dropdown arrow on a segment fill.

The mode menu and the permission menu share it with the model control's look (fill, radius and
arrow slot), so the composer's top row reads as two dropdowns. A trigger whose choice differs
from the default takes an accent tint and ring. Sizes follow the control height, so the trigger
scales with the composer's controls; ``trigger_width`` gives the width a label needs.
"""
from __future__ import annotations

from dataclasses import dataclass

from slimgui import imgui

from ..app.themes import Theme, get_theme
from ..app.themes.scheme import Color, state
from ..controls import Button, TextButtonStyle, text_button_style
from ..paint import Vec2, draw_centered_icon, draw_dropdown_arrow
from ..settings_surfaces import draw_settings_selection_rim

Rect = tuple[Vec2, Vec2]

# Proportions of the control height: the inset before the icon, the icon, the gap after it and
# the arrow's slot at the right edge, which is the model control's.
_INSET = .2
_ICON = .56
_GAP = .16
_ARROW = .65
_ARROW_INSET = .2


def trigger_width(label_width: float, height: float) -> float:
    """Width of a trigger whose label is ``label_width`` wide; 0 gives the icon alone."""
    label = (_GAP * height + label_width) if label_width > 0 else 0.0
    return (_INSET + _ICON + _ARROW) * height + label


@dataclass(frozen=True)
class _Visuals:
    theme: Theme
    normal: TextButtonStyle
    accent: TextButtonStyle
    accent_icon: Color


def _blend(first: Color, second: Color, amount: float) -> Color:
    return (first[0] + (second[0] - first[0]) * amount, first[1] + (second[1] - first[1]) * amount,
            first[2] + (second[2] - first[2]) * amount, 1.0)


_VISUALS: _Visuals | None = None


def _styles() -> _Visuals:
    global _VISUALS
    theme = get_theme()
    if _VISUALS is not None and _VISUALS.theme is theme:
        return _VISUALS
    palette = theme.palette
    fill = theme.skins.segment.default.fill
    if theme.name == "neon":
        # Neon's dropdowns light solid blue under the pointer, as its buttons do.
        idle, selected = theme.controls.buttons.default.fill, theme.controls.buttons.selected.fill
        fill = state(idle.normal, selected.hovered, selected.pressed, idle.disabled)
    accent = palette.accent
    tinted = state(_blend(fill.normal, accent, .2), _blend(fill.hovered, accent, .28),
                   _blend(fill.normal, accent, .14), fill.disabled)
    _VISUALS = _Visuals(
        theme,
        text_button_style(fill, state(palette.text), rounding=theme.radius.control_inner),
        text_button_style(tinted, state(palette.text), rounding=theme.radius.control_inner,
                          strokes=(((accent[0], accent[1], accent[2], .45), 2.0),)),
        _blend(accent, palette.text, .45),
    )
    return _VISUALS


def draw_menu_trigger(ident: str, label: str, icon: str, *, size: Vec2, icon_color: Color | None = None,
                      accent: bool = False, opened: bool = False, enabled: bool = True) -> tuple[bool, Rect]:
    """Draw the trigger at the cursor; return whether it was clicked and its rectangle.

    The label uses the current font, the one ``trigger_width`` callers measure with; an empty
    ``label`` draws the icon alone. ``icon_color`` tints the icon (the permission's level
    color); otherwise it follows the label, or the accent while ``accent`` is set.
    """
    visuals = _styles()
    width, height = size
    if not enabled:
        imgui.begin_disabled()
    try:
        clicked = Button(visuals.accent if accent else visuals.normal, ident).size(width, height).sound(
            "switch").render("")
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        theme = visuals.theme
        dl = imgui.get_window_draw_list()
        if (theme.name == "neon" and enabled and not opened
                and (imgui.is_item_hovered() or imgui.is_item_active())):
            draw_settings_selection_rim(dl, lo, hi, radius=theme.radius.control_inner)
        alpha = 1.0 if enabled else .45
        text = theme.palette.text
        tint = icon_color or (visuals.accent_icon if accent else text)
        left = lo[0] + _INSET * height
        side = _ICON * height
        draw_centered_icon(dl, (left, lo[1]), (left + side, hi[1]), icon, (side, side), (*tint[:3], alpha))
        if label:
            line = imgui.get_text_line_height()
            dl.add_text((left + side + _GAP * height, (lo[1] + hi[1] - line) * .5),
                        imgui.get_color_u32((*text[:3], alpha)), label)
        draw_dropdown_arrow(dl, (hi[0] - _ARROW * height, lo[1]), (hi[0] - _ARROW_INSET * height, hi[1]),
                            (*theme.palette.text_muted[:3], alpha), expanded=opened or clicked)
        return bool(clicked and enabled), (lo, hi)
    finally:
        if not enabled:
            imgui.end_disabled()


__all__ = ["draw_menu_trigger", "trigger_width"]
