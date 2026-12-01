"""Theme-owned conversation colors shared by cards, references and actions."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ...gui.app.themes import get_theme
from ...gui.app.themes.presentation import is_palette_theme

if TYPE_CHECKING:
    from ...gui.app.themes.base import Color, Theme


_THEME = None
_VISUALS = None


def _mix(first, second, amount):
    return tuple(first[index] * (1.0 - amount) + second[index] * amount for index in range(4))


def _luminance(color):
    linear = tuple(value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4
                   for value in color[:3])
    return sum(value * weight for value, weight in zip(linear, (.2126, .7152, .0722)))


def readable_chat_color(color, background, text):
    """Keep semantic hues while reaching ordinary text contrast on light cards."""
    backdrop = _luminance(background)
    for step in range(17):
        candidate = _mix(color, text, step / 16.0)
        light = _luminance(candidate)
        if (max(light, backdrop) + .05) / (min(light, backdrop) + .05) >= 4.5:
            return candidate
    return text


def chat_visuals(theme: Theme | None = None) -> dict[str, Color]:
    """Return cached RGBA values; retain the resolved theme and compare with is."""
    global _THEME, _VISUALS
    theme = get_theme() if theme is None else theme
    if theme is not _THEME:
        palette, controls = theme.palette, theme.controls
        buttons = controls.buttons
        accent = buttons.selected.fill.normal
        text, bubble = palette.text, palette.surface
        # Inline badges must cover the native editor's underlying projection.
        # Move an incompatible custom button fill toward the conversation
        # surface while retaining the theme's ordinary label color.
        badge_base = (*buttons.default.fill.normal[:3], 1.0)
        badge_fill = readable_chat_color(_mix(badge_base, accent, .22), text, bubble)
        badge_hover_fill = readable_chat_color(_mix(badge_base, accent, .32), text, bubble)
        badge_accent = readable_chat_color(accent, badge_fill, text)
        badge_hover_accent = readable_chat_color(accent, badge_hover_fill, text)
        _VISUALS = {
            "canvas": palette.bg_base,
            "bubble": bubble, "user_bubble": (1.0, 87 / 255, 51 / 255, 1.0),
            "text": text, "muted": palette.text_muted, "border": palette.border,
            "body": (170 / 255, 176 / 255, 176 / 255, 1.0),
            "user_body": (1.0, 1.0, 1.0, 1.0),
            "emphasis": (1.0, 1.0, 1.0, 1.0),
            "accent": accent, "user_accent": controls.text_input.resize_grip.normal,
            "hover": palette.surface_hovered, "media": palette.surface_raised,
            "button": buttons.default.fill.normal,
            "button_hover": buttons.default.fill.hovered,
            "button_active": buttons.default.fill.pressed,
            "button_text": buttons.default.label.normal,
            "primary": buttons.primary.fill.normal, "primary_text": buttons.primary.label.normal,
            "slot": controls.text_input.bg.normal, "slot_border": palette.border,
            "badge_fill": (*badge_fill[:3], 1.0),
            "badge_border": (*badge_accent[:3], .95), "badge_icon": badge_accent,
            "badge_hover_fill": (*badge_hover_fill[:3], 1.0),
            "badge_hover_border": badge_hover_accent,
            "badge_text": text, "badge_slot": controls.text_input.bg.normal,
            "user_badge_fill": (32 / 255, 40 / 255, 43 / 255, 1.0),
            "user_badge_hover_fill": (43 / 255, 52 / 255, 56 / 255, 1.0),
            "user_badge_icon": (1.0, 1.0, 1.0, 1.0),
            "user_badge_text": (1.0, 1.0, 1.0, 1.0),
            "success": palette.success, "warning": palette.warning, "danger": palette.danger,
            "link": readable_chat_color(accent, bubble, text),
            "link_hover": readable_chat_color(_mix(accent, text, .25), bubble, text),
        }
        if is_palette_theme(theme):
            # A light brand primary (dark ink) is reserved for the main action;
            # the user's own messages take the selection color instead.
            user = buttons.primary if _luminance(buttons.primary.label.normal) > .179 else buttons.selected
            user_fill, user_text = user.fill.normal, user.label.normal
            _VISUALS.update({
                "body": palette.text, "emphasis": palette.text,
                "user_bubble": user_fill, "user_body": user_text,
                "user_accent": user_text,
                "user_badge_fill": buttons.secondary.fill.normal,
                "user_badge_hover_fill": buttons.secondary.fill.hovered,
                "user_badge_text": buttons.secondary.label.normal,
                "user_badge_icon": buttons.secondary.label.normal,
            })
        _THEME = theme
    return _VISUALS
