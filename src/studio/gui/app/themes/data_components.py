"""Semantic presentation tokens for data components, shared by every consumer."""
from __future__ import annotations

from .base import Theme
from .const import _mix, _rgb
from .manager import get_theme
from .scheme import Color

_THEME: Theme | None = None
_COLORS: dict[str, Color] = {}


def data_component_colors() -> dict[str, Color]:
    """Keep one strong theme reference; switching theme invalidates all tokens."""
    global _THEME, _COLORS
    theme = get_theme()
    if _THEME is theme:
        return _COLORS
    p = theme.palette
    purple = theme.skins.segment.selected.fill.normal
    colors = {
        "bg": p.bg_base, "surface": p.surface,
        "raised": theme.controls.buttons.default.fill.normal,
        "hover": p.surface_hovered, "outer": _mix(p.bg_base, (0, 0, 0, 1), .7),
        "inner": p.border, "text": p.text, "muted": p.text_muted,
        "disabled": p.text_disabled, "accent": p.accent, "chart": p.success,
        "purple": purple, "warning": p.warning, "danger": p.danger,
        "grid": p.divider, "selected": _mix(p.surface, purple, .22),
        "header": _mix(p.surface, p.bg_base, .3),
        "sidebar": _mix(p.surface, p.bg_base, .5),
        "track": _mix(p.surface, p.text, .12),
        "on_accent": theme.controls.buttons.selected.label.normal,
        "on_selected": theme.skins.segment.selected.label.normal,
        "detail": _mix(p.bg_base, purple, .16),
        "chart_area": _mix(p.bg_base, p.success, .09),
        "title_left": p.surface, "title_right": p.surface_raised,
    }
    for status, tone in (("running", p.accent), ("done", p.success),
                         ("paused", p.warning), ("failed", p.danger), ("queued", purple)):
        colors[f"status_{status}_bg"] = _mix(p.surface, tone, .16)
        colors[f"status_{status}_text"] = tone if status in {"running", "paused"} else _mix(tone, p.text, .32)
    # The approved reference is the Neon presentation. Its neutral levels are
    # deliberately distinct from the semantic hues, which come from the theme.
    if theme.name == "neon":
        colors.update(outer=_rgb(7, 7, 7), inner=_rgb(58, 58, 58),
                      text=_rgb(243, 243, 243), muted=_rgb(160, 160, 160),
                      hover=_rgb(68, 68, 68), grid=_rgb(52, 52, 52),
                      header=_rgb(36, 36, 36), sidebar=_rgb(32, 32, 32),
                      selected=_rgb(24, 42, 67), detail=_rgb(44, 36, 56),
                      title_left=_rgb(40, 40, 40), title_right=_rgb(60, 60, 60),
                      track=_rgb(65, 65, 65))
        colors.update(
            status_running_bg=_mix(p.surface, p.accent, .20), status_running_text=_mix(p.accent, p.text, .32),
            status_done_bg=_mix(p.surface, p.success, .20), status_done_text=_mix(p.success, p.text, .32),
            status_paused_bg=_rgb(66, 57, 21), status_paused_text=_rgb(255, 195, 0),
            status_failed_bg=_rgb(68, 30, 44), status_failed_text=_rgb(255, 133, 169),
            status_queued_bg=_rgb(48, 38, 63), status_queued_text=_rgb(199, 172, 248),
        )
    _THEME, _COLORS = theme, colors
    return _COLORS
