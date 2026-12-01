"""Semantic colors for the compact asset browser and its gallery specimen."""
from __future__ import annotations

from .base import Theme
from .const import _TRANSPARENT, _mix, _readable, _rgb
from .manager import get_theme
from .scheme import Color

_THEME: Theme | None = None
_COLORS: dict[str, Color] = {}


def asset_browser_colors() -> dict[str, Color]:
    global _THEME, _COLORS
    theme = get_theme()
    if theme is _THEME:
        return _COLORS
    p = theme.palette
    buttons, segment = theme.controls.buttons, theme.skins.segment.selected
    # One button family: neutral controls share ``buttons.default``; the main
    # action is ``buttons.primary``; confirmations and on-states use the
    # selection fill; at most one emphasized action per panel is a tint.
    colors = dict(bg=p.bg_base, sidebar=p.surface, hover=p.surface_hovered,
                  selected=p.surface_raised, text=p.text, muted=p.text_muted,
                  border=p.border, accent=p.accent, danger=p.danger,
                  primary=buttons.primary.fill.normal,
                  primary_hover=buttons.primary.fill.hovered,
                  primary_pressed=buttons.primary.fill.pressed,
                  on_primary=(1., 1., 1., 1.) if theme.name == "neon" else buttons.primary.label.normal,
                  on_primary_pressed=(1., 1., 1., 1.) if theme.name == "neon" else buttons.primary.label.pressed,
                  import_action=buttons.primary.fill.normal,
                  reference_action=buttons.selected.fill.normal,
                  on_action=buttons.selected.label.normal, inspector=p.surface, track=p.border,
                  chip=buttons.default.fill.normal, input=p.surface, line=p.border,
                  suggestion_bg=p.surface_raised, suggestion_text=p.accent)
    colors.update(button_hover=buttons.default.fill.hovered, button_on=segment.fill.normal,
                  on_button_on=segment.label.normal, icon_on=buttons.default.fill.hovered,
                  danger_action=buttons.close.fill.hovered,
                  close_hover=buttons.close.fill.hovered, close_pressed=buttons.close.fill.pressed,
                  on_close=buttons.close.label.hovered,
                  badge=buttons.selected.fill.normal, on_badge=buttons.selected.label.normal,
                  emphasis=_mix(p.surface, p.accent, .16), emphasis_edge=_mix(p.surface, p.accent, .45),
                  on_emphasis=_mix(p.text, p.accent, .12),
                  link=_readable(p.accent_hovered, p.surface, p.text))
    # Glyphs need 3:1 on the tinted plate; lighter variants move toward text.
    colors["emphasis_icon"] = _readable(p.accent_hovered, colors["emphasis"], p.text, 3.0)
    colors.update(preview_edge=p.bg_base, preview_center=p.surface_raised,
                  preview_dock=p.surface, preview_active=p.accent,
                  preview_wire=p.text_muted, preview_value=_rgb(255, 255, 255))
    colors.update(preview_temperature_warm=_rgb(255,122,46),preview_temperature_cool=_rgb(97,163,255))
    colors.update(quality_low=_rgb(162, 166, 178), quality_medium=_rgb(86, 210, 139),
                  quality_high=_rgb(103, 169, 255), quality_ultra=_rgb(232, 189, 99),
                  fps_red=_rgb(255, 118, 125), fps_yellow=_rgb(242, 196, 102),
                  fps_neutral=p.text, fps_green=_rgb(128, 230, 160), fps_blue=_rgb(123, 182, 255))
    if theme.name == "neon":
        # Neon keeps its authored asset-library plates and accents.
        colors.update(bg=_rgb(27, 27, 29), sidebar=_rgb(34, 34, 36), inspector=_rgb(36, 36, 38),
                      selected=_rgb(53, 53, 56), hover=_rgb(47, 47, 50),
                      accent=p.accent, import_action=p.accent,
                      reference_action=_rgb(128, 80, 238), on_action=_rgb(255, 255, 255),
                      muted=_rgb(146, 146, 153), text=_rgb(229, 229, 233),
                      track=_rgb(74, 74, 81), chip=_rgb(53, 53, 58),
                      input=_rgb(37, 37, 40), line=_rgb(53, 53, 58),
                      suggestion_bg=_rgb(53, 42, 73), suggestion_text=_rgb(198, 175, 255),
                      quality_medium=p.accent, fps_green=p.accent)
        colors.update(button_hover=colors["hover"], button_on=colors["selected"], on_button_on=colors["text"],
                      icon_on=colors["selected"], danger_action=p.danger,
                      emphasis=colors["reference_action"], emphasis_edge=_TRANSPARENT,
                      on_emphasis=colors["on_action"], emphasis_icon=colors["on_action"],
                      link=colors["text"])
        colors.update(preview_edge=_rgb(21, 21, 23), preview_center=_rgb(65, 67, 68),
                      preview_dock=_rgb(39, 39, 44), preview_active=_rgb(111, 70, 255),
                      preview_wire=_rgb(185, 183, 193))
    # Inspector sections sit on a plate a step off the inspector so each block reads
    # as its own; their text fields sink back toward the page with a border.
    colors.update(section=_mix(colors["inspector"], colors["text"], .05),
                  section_header=_mix(colors["inspector"], colors["text"], .1),
                  field=_mix(colors["inspector"], colors["bg"], .75), field_border=colors["line"])
    _THEME, _COLORS = theme, colors
    return colors
