"""Cache the native ImGui fallback colors for the Neon-derived color variants."""
from __future__ import annotations

from slimgui import imgui
from .themes import get_theme
from .themes.base import Color, Theme
from .themes.presentation import is_palette_theme

_theme: Theme | None = None
_colors: tuple[tuple[int, Color], ...] = ()


def native_theme_colors() -> tuple[tuple[int, Color], ...]:
    global _theme, _colors
    theme = get_theme()
    if theme is _theme:
        return _colors
    _theme = theme
    if not is_palette_theme(theme):
        _colors = ()
        return _colors
    p, controls = theme.palette, theme.controls
    button, entry = controls.buttons.default, controls.text_input
    _colors = tuple((getattr(imgui.Col, key), value) for key, value in (
        ("TEXT", p.text), ("TEXT_DISABLED", p.text_disabled),
        ("WINDOW_BG", p.bg_base), ("CHILD_BG", p.surface), ("POPUP_BG", p.surface_raised),
        ("BORDER", p.border), ("BORDER_SHADOW", (0.0, 0.0, 0.0, 0.0)),
        ("FRAME_BG", entry.bg.normal), ("FRAME_BG_HOVERED", entry.bg.hovered),
        ("FRAME_BG_ACTIVE", entry.bg.pressed), ("TITLE_BG", p.surface),
        ("TITLE_BG_ACTIVE", p.surface_raised), ("TITLE_BG_COLLAPSED", p.surface),
        ("MENU_BAR_BG", p.surface), ("SCROLLBAR_BG", p.surface),
        ("SCROLLBAR_GRAB", p.border), ("SCROLLBAR_GRAB_HOVERED", p.text_muted),
        ("SCROLLBAR_GRAB_ACTIVE", p.accent), ("CHECK_MARK", p.accent),
        ("SLIDER_GRAB", p.accent), ("SLIDER_GRAB_ACTIVE", p.accent_active),
        ("BUTTON", button.fill.normal), ("BUTTON_HOVERED", button.fill.hovered),
        ("BUTTON_ACTIVE", button.fill.pressed), ("HEADER", p.surface_raised),
        ("HEADER_HOVERED", p.surface_hovered), ("HEADER_ACTIVE", p.surface_hovered),
        ("SEPARATOR", p.divider), ("SEPARATOR_HOVERED", p.accent), ("SEPARATOR_ACTIVE", p.accent),
        ("RESIZE_GRIP", p.border), ("RESIZE_GRIP_HOVERED", p.accent),
        ("RESIZE_GRIP_ACTIVE", p.accent_active), ("TEXT_SELECTED_BG", entry.selection),
        ("MODAL_WINDOW_DIM_BG", p.modal_dim), ("TABLE_HEADER_BG", p.surface_raised),
        ("TABLE_BORDER_STRONG", p.border), ("TABLE_BORDER_LIGHT", p.divider),
    ))
    return _colors
