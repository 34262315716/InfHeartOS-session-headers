"""Semantic mail presentation shared by native controls and their gallery."""
from __future__ import annotations

from dataclasses import dataclass

from .base import Theme
from .const import _mix, _rgb
from .manager import get_theme
from .scheme import Color


@dataclass(frozen=True)
class MailColors:
    background: Color
    panel: Color
    card: Color
    hovered: Color
    pressed: Color
    border: Color
    text: Color
    muted: Color
    disabled: Color
    selection: Color
    selection_hovered: Color
    selection_pressed: Color
    selection_border: Color
    feedback: Color
    feedback_hovered: Color
    feedback_pressed: Color
    feedback_border: Color
    send: Color
    send_hovered: Color
    send_pressed: Color
    send_border: Color
    on_emphasis: Color
    badge: Color
    flat_buttons: bool = False


_THEME: Theme | None = None
_COLORS: MailColors | None = None


def mail_colors() -> MailColors:
    """Retain the theme identity; emphasis roles follow the approved palette."""
    global _THEME, _COLORS
    theme = get_theme()
    if _THEME is theme and _COLORS is not None:
        return _COLORS
    p = theme.palette
    neon = theme.name == "neon"
    _COLORS = MailColors(
        background=_rgb(25, 25, 27) if neon else p.bg_base,
        panel=_rgb(33, 33, 35) if neon else p.surface,
        card=_rgb(44, 44, 47) if neon else theme.controls.buttons.default.fill.normal,
        hovered=_rgb(54, 54, 57) if neon else p.surface_hovered,
        pressed=_rgb(36, 36, 40) if neon else _mix(p.surface_hovered, p.bg_base, .25),
        border=_rgb(60, 60, 65) if neon else p.border,
        text=_rgb(245, 245, 246) if neon else p.text,
        muted=_rgb(174, 175, 182) if neon else p.text_muted,
        disabled=p.text_disabled,
        selection=_rgb(255, 170, 0),
        selection_hovered=_rgb(255, 180, 28),
        selection_pressed=_rgb(232, 151, 0),
        selection_border=_rgb(255, 202, 88),
        feedback=p.accent if neon else _rgb(67, 207, 124),
        feedback_hovered=p.accent_hovered if neon else _rgb(80, 213, 134),
        feedback_pressed=p.accent_active if neon else _rgb(51, 185, 105),
        feedback_border=p.accent if neon else _rgb(121, 222, 162),
        send=theme.controls.buttons.primary.fill.normal if neon else _rgb(40, 127, 227),
        send_hovered=theme.controls.buttons.primary.fill.hovered if neon else _rgb(50, 142, 239),
        send_pressed=theme.controls.buttons.primary.fill.pressed if neon else _rgb(28, 111, 211),
        send_border=_rgb(112, 177, 255),
        on_emphasis=_rgb(255, 255, 255),
        badge=(0., 0., 0., .18),
        flat_buttons=neon,
    )
    _THEME = theme
    return _COLORS
