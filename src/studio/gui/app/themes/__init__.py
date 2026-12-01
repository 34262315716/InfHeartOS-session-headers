from .base import (
    ButtonTheme,
    ControlColors,
    ControlTheme,
    HistorySkin,
    NavigationSkin,
    AssetTypeColors,
    Palette,
    RadiusTokens,
    SegmentSkin,
    SpacingTokens,
    StateColor,
    Stroke,
    StudioSkins,
    Theme,
    state,
)
from .manager import (
    CORNER_SMOOTHING_SCOPE_CONTROLS,
    CORNER_SMOOTHING_SCOPE_SURFACES,
    CORNER_STYLES,
    ThemeManager,
    theme_manager,
    get_theme,
    set_theme,
)


def set_corner_smoothing(value: float | int | None) -> Theme:
    """Set the active theme's continuous-corner amount."""
    return theme_manager.set_corner_smoothing(value)


def get_corner_smoothing() -> float:
    return theme_manager.corner_smoothing


def set_corner_radius_scale(value: float | int | None) -> Theme:
    """Set the session-wide semantic corner-radius multiplier."""
    return theme_manager.set_corner_radius_scale(value)


def get_corner_radius_scale() -> float:
    return theme_manager.corner_radius_scale


def set_corner_smoothing_scope(value: str | None) -> Theme:
    """Set which Studio-drawn layers opt into continuous corners."""
    return theme_manager.set_corner_smoothing_scope(value)


def get_corner_smoothing_scope() -> str:
    return theme_manager.corner_smoothing_scope


def set_corner_style(value: str | None) -> Theme:
    """Set rectangular geometry; circular status dots and avatars are exempt."""
    return theme_manager.set_corner_style(value)


def get_corner_style() -> str:
    return theme_manager.corner_style

__all__ = [
    "state",
    "ButtonTheme",
    "ControlColors",
    "ControlTheme",
    "HistorySkin",
    "NavigationSkin",
    "AssetTypeColors",
    "Palette",
    "RadiusTokens",
    "SegmentSkin",
    "SpacingTokens",
    "StateColor",
    "Stroke",
    "StudioSkins",
    "Theme",
    "ThemeManager",
    "CORNER_SMOOTHING_SCOPE_CONTROLS",
    "CORNER_SMOOTHING_SCOPE_SURFACES",
    "CORNER_STYLES",
    "theme_manager",
    "get_theme",
    "set_theme",
    "set_corner_smoothing",
    "get_corner_smoothing",
    "set_corner_radius_scale",
    "get_corner_radius_scale",
    "set_corner_smoothing_scope",
    "get_corner_smoothing_scope",
    "set_corner_style",
    "get_corner_style",
]
