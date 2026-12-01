"""Inline notice row shared by lists, panels and the gallery.

Info, warning and danger tones tint one rounded row above the content they
describe, with an optional leading glyph and a trailing text action. Banners
replace interrupting popups for persistent states such as a signed-out list.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from slimgui import imgui

from ..app.themes.guidance import BannerColors, guidance_colors
from ..paint import draw_centered_icon, draw_ellipsized_text, draw_smooth_rect, draw_smooth_rect_filled
from ...audio.sound_manager import SoundManager

if TYPE_CHECKING:
    from ..app.themes import Theme


class BannerTone(Enum):
    INFO = "info"
    WARNING = "warning"
    DANGER = "danger"


@dataclass(frozen=True)
class BannerSpec:
    text: str
    tone: BannerTone = BannerTone.INFO
    # TexturePool key of a single-color glyph; empty draws no glyph.
    icon: str = ""
    # Trailing link label; empty for a passive notice.
    action: str = ""


_HEIGHT = 36.0
_PADDING = 10.0
_ICON = 16.0
_RADIUS = 11.0
_ACTION_GAP = 12.0

_ACTION_WIDTHS: dict[tuple[str, float], tuple[imgui.Font, float]] = {}


def banner_height(unit: float = 1.0) -> float:
    return max(_HEIGHT * unit, imgui.get_frame_height())


def _tone_colors(tone: BannerTone, theme: Theme | None) -> BannerColors:
    colors = guidance_colors(theme)
    if tone is BannerTone.WARNING:
        return colors.warning
    if tone is BannerTone.DANGER:
        return colors.danger
    return colors.info


def _action_width(label: str) -> float:
    """Measure the action once per live font and size."""
    font, size = imgui.get_font(), imgui.get_font_size()
    key = (label, size)
    cached = _ACTION_WIDTHS.get(key)
    if cached is None or cached[0] is not font:
        if len(_ACTION_WIDTHS) >= 64:
            _ACTION_WIDTHS.clear()
        cached = _ACTION_WIDTHS[key] = (font, imgui.calc_text_size(label)[0])
    return cached[1]


def draw_banner(ident: str, spec: BannerSpec, width: float, *, unit: float = 1.0,
                theme: Theme | None = None) -> bool:
    """Draw the row at the cursor across ``width``; return whether its action was clicked."""
    colors = _tone_colors(spec.tone, theme)
    height = banner_height(unit)
    lo = tuple(imgui.get_cursor_screen_pos())
    hi = (lo[0] + width, lo[1] + height)
    dl = imgui.get_window_draw_list()
    radius = min(_RADIUS * unit, height * .5)
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(colors.fill), radius, target="controls")
    draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(colors.border), radius, max(1.0, unit), target="controls")
    left = lo[0] + _PADDING * unit
    right = hi[0] - _PADDING * unit
    if spec.icon:
        icon = _ICON * unit
        draw_centered_icon(dl, (left, lo[1]), (left + icon, hi[1]), spec.icon, (icon, icon), colors.icon)
        left += icon + 8 * unit
    clicked = False
    if spec.action:
        label = spec.action + " ›"
        action_width = _action_width(label)
        action_lo = (max(left, right - action_width), lo[1])
        imgui.set_cursor_screen_pos(action_lo)
        clicked = imgui.invisible_button(ident + ":action", (right - action_lo[0], height))
        hovered = imgui.is_item_hovered()
        draw_ellipsized_text(dl, action_lo, (right, hi[1]), label,
                             colors.action_hovered if hovered else colors.action, (1.0, .5))
        if hovered:
            imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
            SoundManager.get_instance().play_ui_sound("button", "hover", item_id=imgui.get_item_id())
        if clicked:
            SoundManager.get_instance().play_ui_sound("button", "click", sound_key="switch")
        right = action_lo[0] - _ACTION_GAP * unit
    draw_ellipsized_text(dl, (left, lo[1]), (max(left, right), hi[1]), spec.text, colors.text, (0.0, .5))
    imgui.set_cursor_screen_pos(lo)
    imgui.dummy((width, height))
    return bool(clicked)
