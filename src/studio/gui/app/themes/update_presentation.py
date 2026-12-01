"""Theme-derived roles for the update presentation, shared by feature and gallery."""
from __future__ import annotations

from dataclasses import dataclass

from .base import Theme
from .const import _BLACK, _WHITE, _mix
from .data_components import data_component_colors
from .manager import get_theme
from .scheme import Color


@dataclass(frozen=True)
class UpdatePresentationColors:
    text: Color
    muted: Color
    surface: Color
    raised: Color
    track: Color
    edge: Color
    accent: Color
    accent_hi: Color
    success: Color
    danger: Color
    warning: Color
    on_accent: Color
    hero_glow: Color
    danger_glow: Color
    tag_fill: Color
    tag_text: Color
    pill: Color
    status_fill: Color
    status_text: Color
    ok_fill: Color
    ok_text: Color
    divider: Color
    logo_shade: Color
    celebration: Color
    celebration_hi: Color
    confetti: tuple[Color, ...]


_THEME: Theme | None = None
_COLORS: UpdatePresentationColors | None = None


def update_presentation_colors() -> UpdatePresentationColors:
    """Keep one strong theme reference; a theme switch rebuilds every role once."""
    global _THEME, _COLORS
    theme = get_theme()
    if _THEME is theme and _COLORS is not None:
        return _COLORS
    p = theme.palette
    data = data_component_colors()
    orange = theme.controls.dropdown.popup_selected
    purple = theme.skins.segment.selected.fill.normal
    _COLORS = UpdatePresentationColors(
        text=data["text"], muted=data["muted"], surface=data["surface"], raised=data["raised"],
        track=data["track"], edge=data["inner"], accent=p.accent, accent_hi=p.accent_hovered,
        success=p.success, danger=p.danger, warning=p.warning, on_accent=data["on_accent"],
        hero_glow=(*p.accent[:3], .05), danger_glow=(*p.danger[:3], .05),
        tag_fill=_mix(p.surface, p.accent, .18), tag_text=p.accent,
        pill=_mix(p.surface, p.bg_base, .6),
        status_fill=_mix(p.surface, p.warning, .22), status_text=_mix(p.warning, _WHITE, .3),
        ok_fill=_mix(p.surface, p.success, .2), ok_text=_mix(p.success, _WHITE, .25),
        divider=p.divider, logo_shade=_mix(p.accent, _BLACK, .5),
        celebration=(1.0, .78, .2, 1.0), celebration_hi=(1.0, .9, .5, 1.0),
        confetti=(p.accent, orange, p.success, p.danger, purple, p.text),
    )
    _THEME = theme
    return _COLORS
