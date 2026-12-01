"""Guidance card shared by onboarding offers, feature tours and the gallery.

A saturated selection plate carries an optional step, a title, a body and up
to two pill actions: an inverted pill for the main action and a translucent
pill for the alternative. The owner localizes the copy, sizes and places the
card (``coachmark_height``); the card never requests keyboard focus.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from slimgui import imgui

from ..app.themes.guidance import guidance_colors
from ..paint import draw_smooth_gradient_rect_filled, draw_smooth_rect, draw_smooth_rect_filled
from ...audio.sound_manager import SoundManager

if TYPE_CHECKING:
    from ..app.themes import Theme
    from ..app.themes.scheme import Color


Rectangle = tuple[float, float, float, float]


@dataclass(frozen=True)
class CoachmarkSpec:
    title: str
    body: str
    primary: str
    secondary: str = ""
    step: str = ""


@dataclass(frozen=True)
class CoachmarkFonts:
    title: imgui.Font
    body: imgui.Font


class CoachmarkAction(Enum):
    NONE = "none"
    PRIMARY = "primary"
    SECONDARY = "secondary"


@dataclass(frozen=True)
class CoachmarkResult:
    action: CoachmarkAction
    # Screen rectangles of the drawn actions, keyed "primary" and "secondary".
    controls: dict[str, Rectangle]


# Design sizes in 1x units: padding, gaps, text sizes and the pill height.
_PADDING = (16.0, 14.0)
_GAP = 8.0
_TITLE_SIZE = 20.0
_BODY_SIZE = 15.0
_STEP_SIZE = 13.0
_BUTTON_HEIGHT = 34.0
_BUTTON_LABEL_SIZE = 15.0
_RADIUS = 16.0

_SIZES: dict[tuple[int, float, str, float], tuple[imgui.Font, tuple[float, float]]] = {}


def _measure(font: imgui.Font, size: float, text: str, wrap: float = -1.0) -> tuple[float, float]:
    """Cache wrapped text metrics per font, size and width.

    Entries keep their font: a rebuilt atlas cannot reuse a stale identity.
    """
    key = (id(font), size, text, wrap)
    cached = _SIZES.get(key)
    if cached is None or cached[0] is not font:
        imgui.push_font(font, size)
        try:
            measured = tuple(imgui.calc_text_size(text, wrap_width=wrap))
        finally:
            imgui.pop_font()
        if len(_SIZES) >= 256:
            _SIZES.clear()
        cached = _SIZES[key] = (font, measured)
    return cached[1]


def coachmark_height(spec: CoachmarkSpec, width: float, fonts: CoachmarkFonts, *, unit: float = 1.0) -> float:
    """Return the card height that fits ``spec`` at ``width``."""
    text_width = max(1.0, width - _PADDING[0] * 2 * unit)
    height = _PADDING[1] * 2 * unit
    if spec.step:
        height += _measure(fonts.body, _STEP_SIZE * unit, spec.step)[1] + _GAP * .5 * unit
    height += _measure(fonts.title, _TITLE_SIZE * unit, spec.title, text_width)[1] + _GAP * .5 * unit
    height += _measure(fonts.body, _BODY_SIZE * unit, spec.body, text_width)[1]
    height += _GAP * 1.75 * unit + max(_BUTTON_HEIGHT * unit, imgui.get_frame_height())
    return height


def _pill(ident: str, label: str, lo: tuple[float, float], size: tuple[float, float],
          fonts: CoachmarkFonts, fills: tuple[Color, Color, Color], ink: Color, unit: float) -> bool:
    imgui.set_cursor_screen_pos(lo)
    clicked = imgui.invisible_button(ident, size)
    hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
    hi = (lo[0] + size[0], lo[1] + size[1])
    dl = imgui.get_window_draw_list()
    fill = fills[2] if active else fills[1] if hovered else fills[0]
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), size[1] * .5, target="pill")
    label_size = _BUTTON_LABEL_SIZE * unit
    text_width, text_height = _measure(fonts.title, label_size, label)
    dl.add_text(fonts.title, label_size,
                (lo[0] + max(0.0, (size[0] - text_width) * .5), lo[1] + (size[1] - text_height) * .5),
                imgui.get_color_u32(ink), label, 0.0, (lo[0], lo[1], hi[0], hi[1]))
    if hovered:
        SoundManager.get_instance().play_ui_sound("button", "hover", item_id=imgui.get_item_id())
    if clicked:
        SoundManager.get_instance().play_ui_sound("button", "click", sound_key="switch")
    return bool(clicked)


def draw_coachmark(ident: str, spec: CoachmarkSpec, fonts: CoachmarkFonts, size: tuple[float, float],
                   *, unit: float = 1.0, theme: Theme | None = None) -> CoachmarkResult:
    """Draw the card at the cursor over ``size`` and return the clicked action."""
    colors = guidance_colors(theme)
    lo = tuple(imgui.get_cursor_screen_pos())
    hi = (lo[0] + size[0], lo[1] + size[1])
    dl = imgui.get_window_draw_list()
    radius = min(_RADIUS * unit, size[1] * .5)
    draw_smooth_gradient_rect_filled(dl, lo, hi, colors.coach_light, colors.coach_dark, radius, target="surfaces")
    edge = max(1.0, unit)
    draw_smooth_rect(dl, (lo[0] + edge * .5, lo[1] + edge * .5), (hi[0] - edge * .5, hi[1] - edge * .5),
                     imgui.get_color_u32(colors.coach_edge), max(0.0, radius - edge * .5), edge, target="surfaces")
    x, y = lo[0] + _PADDING[0] * unit, lo[1] + _PADDING[1] * unit
    text_width = max(1.0, size[0] - _PADDING[0] * 2 * unit)
    clip = (lo[0], lo[1], hi[0], hi[1])
    if spec.step:
        dl.add_text(fonts.body, _STEP_SIZE * unit, (x, y), imgui.get_color_u32(colors.coach_step), spec.step, 0.0, clip)
        y += _measure(fonts.body, _STEP_SIZE * unit, spec.step)[1] + _GAP * .5 * unit
    dl.add_text(fonts.title, _TITLE_SIZE * unit, (x, y), imgui.get_color_u32(colors.coach_text),
                spec.title, text_width, clip)
    y += _measure(fonts.title, _TITLE_SIZE * unit, spec.title, text_width)[1] + _GAP * .5 * unit
    dl.add_text(fonts.body, _BODY_SIZE * unit, (x, y), imgui.get_color_u32(colors.coach_body),
                spec.body, text_width, clip)

    button_height = max(_BUTTON_HEIGHT * unit, imgui.get_frame_height())
    button_y = hi[1] - _PADDING[1] * unit - button_height
    gap = _GAP * unit
    primary_width = (text_width - gap) * .56 if spec.secondary else text_width
    action = CoachmarkAction.NONE
    controls: dict[str, Rectangle] = {}
    primary = colors.coach_primary
    if _pill(ident + ":primary", spec.primary, (x, button_y), (primary_width, button_height), fonts,
             (primary.normal, primary.hovered, primary.pressed), colors.coach_primary_label, unit):
        action = CoachmarkAction.PRIMARY
    controls["primary"] = (x, button_y, primary_width, button_height)
    if spec.secondary:
        secondary = colors.coach_secondary
        left = x + primary_width + gap
        width = text_width - primary_width - gap
        if _pill(ident + ":secondary", spec.secondary, (left, button_y), (width, button_height), fonts,
                 (secondary.normal, secondary.hovered, secondary.pressed), colors.coach_secondary_label, unit):
            action = CoachmarkAction.SECONDARY
        controls["secondary"] = (left, button_y, width, button_height)
    # Reserve the card in the owner's layout without changing its cursor flow.
    imgui.set_cursor_screen_pos(lo)
    imgui.dummy(size)
    return CoachmarkResult(action, controls)
