"""Semantic guidance colors shared by coachmarks, banners and focus frames."""
from __future__ import annotations

from dataclasses import dataclass

from .base import Palette, Theme
from .const import _BLACK, _WHITE, _mix, _readable
from .manager import get_theme
from .presentation import selection_colors
from .scheme import Color, StateColor, state


@dataclass(frozen=True)
class BannerColors:
    fill: Color
    border: Color
    icon: Color
    text: Color
    action: Color
    action_hovered: Color


@dataclass(frozen=True)
class GuidanceColors:
    # Coachmark: a saturated selection plate, an inverted pill for the main
    # action and a translucent dark pill for the alternative.
    coach_light: Color
    coach_dark: Color
    coach_edge: Color
    coach_text: Color
    coach_body: Color
    coach_step: Color
    coach_primary: StateColor
    coach_primary_label: Color
    coach_secondary: StateColor
    coach_secondary_label: Color
    # Focus frame: accent edge with a tinted ring and a soft outer glow. A
    # guide frame adds the wash over what it points at.
    focus_edge: Color
    focus_ring: Color
    focus_glow: Color
    focus_wash: Color
    info: BannerColors
    warning: BannerColors
    danger: BannerColors


_THEME: Theme | None = None
_COLORS: GuidanceColors | None = None


def _banner(palette: Palette, tone: Color, light: Color) -> BannerColors:
    fill = _mix(palette.surface, tone, .16)
    action = _readable(light, fill, palette.text)
    return BannerColors(
        fill=fill,
        border=_mix(palette.surface, tone, .42),
        icon=_readable(light, fill, palette.text),
        text=_readable(_mix(palette.text, tone, .18), fill, palette.text),
        action=action,
        action_hovered=_mix(action, palette.text, .35),
    )


def guidance_colors(theme: Theme | None = None) -> GuidanceColors:
    """Resolve once per theme identity; a theme switch rebuilds every role."""
    global _THEME, _COLORS
    theme = get_theme() if theme is None else theme
    if theme is _THEME and _COLORS is not None:
        return _COLORS
    p = theme.palette
    plate = selection_colors(theme)
    base, ink = plate.fill.normal, plate.label.normal
    _COLORS = GuidanceColors(
        coach_light=_mix(base, _WHITE, .1),
        coach_dark=_mix(base, _BLACK, .14),
        coach_edge=(*_WHITE[:3], .12),
        coach_text=ink,
        coach_body=(*ink[:3], .88),
        coach_step=(*ink[:3], .74),
        coach_primary=state(_WHITE, _mix(_WHITE, base, .1), _mix(_WHITE, base, .2)),
        # A deep tone of the plate hue reads as ink on the white pill.
        coach_primary_label=_mix(base, _BLACK, .78),
        # A darkening pill keeps light labels readable on every plate hue.
        coach_secondary=state((*_BLACK[:3], .14), (*_BLACK[:3], .22), (*_BLACK[:3], .3)),
        coach_secondary_label=(*ink[:3], .9),
        # Non-text focus indicators need 3:1 against the field they surround.
        focus_edge=_readable(p.accent, p.input_area_bg, p.accent_hovered, 3.0),
        focus_ring=(*p.accent[:3], .22),
        focus_glow=(*p.accent[:3], .1),
        focus_wash=(*p.accent[:3], .08),
        info=_banner(p, p.accent, p.accent_hovered),
        warning=_banner(p, p.warning, p.warning),
        danger=_banner(p, p.danger, p.danger),
    )
    _THEME = theme
    return _COLORS
