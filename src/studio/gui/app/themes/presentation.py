"""Cached semantic colors for the palette-driven themes (Chili variants and Tripo)."""
from __future__ import annotations

from .base import Color, ControlColors, Theme
from .const import _WHITE, _mix, _on_color, _rgb
from .scheme import StateColor, state

CHILI_VARIANTS = frozenset({"chili_quiet", "chili_mist", "chili_deepsea"})
# Neon keeps its authored artwork; these themes derive every surface from tokens.
PALETTE_THEMES = CHILI_VARIANTS | {"tripo"}
_theme: Theme | None = None
_colors: dict[str, Color] = {}
_AGENT_NAV_FILL = state(_rgb(128, 96, 208))


def workspace_navigation_fill(theme: Theme, workspace: str) -> StateColor:
    """Share each workspace's navigation identity across entry surfaces."""
    nav = theme.skins.navigation
    if workspace == "image":
        return nav.image.fill
    if workspace == "video":
        return nav.video.fill
    if workspace in ("model", "splat"):
        return nav.model.fill
    if workspace == "genesis":
        return nav.agent.fill if nav.agent is not None else _AGENT_NAV_FILL
    raise KeyError(f"Unknown creative workspace: {workspace!r}")


def is_palette_theme(theme: Theme) -> bool:
    return theme.name in PALETTE_THEMES


def selection_colors(theme: Theme) -> ControlColors:
    """The saturated selection hue with its light label.

    Surfaces that paint light text on the selection hue use this instead of the
    segment skin, whose chosen option may be an inverted light plate.
    """
    segment = theme.skins.segment.selected
    if _on_color(segment.fill.normal) == _WHITE:
        return segment
    return theme.controls.buttons.selected


def workspace_colors(theme: Theme) -> dict[str, Color]:
    """Resolve once per theme identity while preserving existing Neon artwork."""
    global _theme, _colors
    if theme is _theme:
        return _colors
    _theme = theme
    p = theme.palette
    if is_palette_theme(theme):
        _colors = {
            "empty_bg": p.surface,
            "empty_top": p.surface_raised,
            "empty_bottom": p.surface,
            "empty_grid": p.divider,
            "empty_ring": p.accent,
            "empty_dot": p.accent,
            "empty_arc": p.text_muted,
            "empty_warning": p.warning,
            "empty_scan": p.accent,
            "empty_title": p.text,
            "empty_detail": p.text_muted,
            "menu_text": p.text,
            "menu_icon": p.text,
            "menu_disabled_icon": p.text_disabled,
            "nav_divider": p.divider,
            "header_left": p.surface,
            "header_right": p.surface_raised,
        }
    else:
        _colors = {
            "empty_bg": _rgb(30, 32, 38),
            "empty_top": _rgb(18, 36, 62, .55),
            "empty_bottom": _rgb(10, 12, 18, .15),
            "empty_grid": (1, 1, 1, .035),
            "empty_ring": _rgb(42, 130, 228),
            "empty_dot": _rgb(77, 161, 255),
            "empty_arc": (1, 1, 1, 1),
            "empty_warning": _rgb(255, 170, 70),
            "empty_scan": _rgb(0, 200, 255),
            "empty_title": (1, 1, 1, .92),
            "empty_detail": (1, 1, 1, .58),
            "menu_text": (1, 1, 1, 1),
            "menu_icon": (1, 1, 1, 1),
            "menu_disabled_icon": (1, 1, 1, .35),
            "nav_divider": _rgb(48, 48, 48),
            "header_left": _rgb(40, 40, 40),
            "header_right": _rgb(60, 60, 60),
        }
    return _colors
