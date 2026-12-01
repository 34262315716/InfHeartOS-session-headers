"""Opaque local colors for the customization shell; never mutate live themes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..gui.app.themes.base import Theme

Color = tuple[float, float, float, float]


def _color(value: str) -> Color:
    return tuple(int(value[index:index + 2], 16) / 255.0 for index in (0, 2, 4)) + (1.0,)


@dataclass(frozen=True)
class WizardPalette:
    bg_base: Color = _color("202222")
    surface: Color = _color("272929")
    surface_raised: Color = _color("383838")
    surface_hovered: Color = _color("484848")
    border: Color = _color("626565")
    text: Color = _color("FFFFFF")
    text_muted: Color = _color("C2C6C6")
    text_disabled: Color = _color("929797")
    accent: Color = _color("7350B4")
    blue: Color = _color("356CB3")
    teal: Color = _color("2B82E6")
    # Match Neon's model-mode switch across the four related themes.
    gold: Color = _color("EBBD28")
    success: Color = _color("2B82E6")
    warning: Color = _color("F0C58B")
    danger: Color = _color("FFA6AC")


PALETTE = WizardPalette()
_PALETTE_CACHE: list[tuple[Theme, WizardPalette]] = []


def palette_for(theme: Theme) -> WizardPalette:
    """Reuse opaque wizard colors for a resolved theme's strong identity."""
    if theme.name == "neon":
        return PALETTE
    for cached_theme, palette in _PALETTE_CACHE:
        if cached_theme is theme:
            return palette
    source = theme.palette
    background = solid_preview(source.bg_base)
    # Selected cards carry the ordinary text color; an inverted segment plate
    # (dark label) yields to the selected button's saturated fill.
    selection = theme.skins.segment.selected
    if selection.label.normal != source.text:
        selection = theme.controls.buttons.selected
    palette = WizardPalette(
        bg_base=background,
        surface=solid_preview(source.surface, background),
        surface_raised=solid_preview(theme.controls.buttons.default.fill.normal, background),
        surface_hovered=solid_preview(source.surface_hovered, background),
        border=solid_preview(source.border, background),
        text=solid_preview(source.text, background),
        text_muted=solid_preview(source.text_muted, background),
        text_disabled=solid_preview(source.text_disabled, background),
        accent=solid_preview(selection.fill.normal, background),
        teal=solid_preview(source.success, background),
        success=_color("327854"),
    )
    # Several Studio windows can draw different drafts; retain a small strong
    # identity cache instead of repeatedly rebuilding their token palettes.
    _PALETTE_CACHE.append((theme, palette))
    if len(_PALETTE_CACHE) > 8:
        del _PALETTE_CACHE[0]
    return palette


def semantic_color(key: str, palette: WizardPalette = PALETTE) -> Color:
    if key in {"sound_enabled", "feedback_task_sounds_enabled", "sound_volume", "activity_narration_mode",
               "activity_narration_sound_mode", "activity_narration_frequency", "activity_narration_sound_frequency"}:
        return palette.teal
    if key in {"ui_corner_style", "ui_scale_percent", "settings_density", "ui_effects_profile"}:
        return palette.gold
    if key in {"customization_profession", "customization_direction", "assistant_presence", "suggestion_policy", "card_presentation"}:
        return palette.blue
    return palette.accent


def solid_preview(color: Color, background: Color = PALETTE.bg_base) -> Color:
    """Precompose a theme token so the preview has no translucent surface layers."""
    return tuple(color[index] * color[3] + background[index] * (1.0 - color[3]) for index in range(3)) + (1.0,)


def pressed_color(color: Color) -> Color:
    return tuple(channel * .8 for channel in color[:3]) + (1.0,)
