"""Color-only descendants of Neon; geometry and widget structure stay shared."""
from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from typing import TypeVar

from ..base import Color, ControlColors, Palette, RadiusTokens, SpacingTokens, StateColor, Theme, state
from ..const import _mix, _rgb
from .neon import _LEGACY_NEON_THEME

_Node = TypeVar("_Node")


def _recolor(node: _Node, colors: dict[Color, Color], palette: Palette) -> _Node:
    """Resolve immutable color tokens once; never rebuild layout definitions."""
    if isinstance(node, (RadiusTokens, SpacingTokens)):
        return node
    if isinstance(node, tuple) and len(node) == 4:
        color = colors.get(node, node)
        # Composite decoration against the variant's solid plate. The modal
        # scrim is explicitly restored below because it covers external UI.
        if color[3] != 1.0:
            color = _mix(palette.surface, (*color[:3], 1.0), color[3])
        return color
    if is_dataclass(node):
        # Dataclass reflection is restricted to this immutable token tree.
        values = {}
        for field in fields(node):
            value = getattr(node, field.name)
            if field.name in {"label", "text"} and isinstance(value, StateColor):
                values[field.name] = state(palette.text, palette.text, palette.text, palette.text_disabled)
            else:
                values[field.name] = _recolor(value, colors, palette)
        result = replace(node, **values)
        if isinstance(result, ControlColors):
            result = replace(result, fill=replace(result.fill, disabled=palette.surface))
        return result
    return node


def _variant(name: str, label: str, palette: Palette, button: Color) -> Theme:
    source = _LEGACY_NEON_THEME.palette
    colors = {getattr(source, field.name): getattr(palette, field.name)
              for field in fields(Palette)}
    colors.update({
        _rgb(56, 56, 56): button,
        _rgb(0, 140, 131): _rgb(0, 113, 107),
        _rgb(174, 218, 2): _rgb(115, 80, 180),
        _rgb(192, 255, 18): _rgb(126, 88, 194),
        _rgb(121, 72, 234): _rgb(115, 80, 180),
        _rgb(0, 165, 150): _rgb(0, 116, 109),
        _rgb(255, 141, 26): _rgb(155, 96, 31),
        _rgb(255, 195, 0): _rgb(155, 96, 31),
        _rgb(255, 140, 0): _rgb(164, 104, 38),
        _rgb(67, 207, 124): _rgb(41, 116, 72),
        _rgb(227, 60, 100): _rgb(177, 50, 84),
        _rgb(235, 189, 40): _rgb(148, 94, 23),
        _rgb(46, 191, 104): _rgb(36, 116, 66),
        _rgb(210, 215, 215): button,
        _rgb(235, 70, 120): _rgb(177, 50, 84),
    })
    result = _recolor(_LEGACY_NEON_THEME, colors, palette)
    return replace(result, name=name, display_name=label, palette=palette)


def _palette(bg: Color, surface: Color, raised: Color, hovered: Color,
             border: Color, accent: Color) -> Palette:
    return replace(
        _LEGACY_NEON_THEME.palette, bg_base=bg, surface=surface, surface_raised=raised,
        surface_hovered=hovered, text=_rgb(255, 255, 255),
        text_muted=_rgb(198, 202, 207), text_disabled=_rgb(154, 161, 170),
        accent=accent, accent_hovered=_mix(accent, _rgb(255, 255, 255), .10),
        accent_active=_mix(accent, _rgb(0, 0, 0), .20), danger=_rgb(191, 66, 94),
        warning=_rgb(185, 120, 42), success=_rgb(0, 127, 119), border=border,
        divider=border, overlay_bar_bg=raised, input_area_bg=surface,
        icon_inactive=_rgb(198, 202, 207),
    )


CHILI_QUIET_THEME = _variant(
    "chili_quiet", "静夜",
    _palette(_rgb(27, 28, 31), _rgb(39, 40, 44), _rgb(31, 32, 36),
             _rgb(54, 56, 63), _rgb(70, 73, 82), _rgb(153, 123, 211)),
    _rgb(56, 57, 62),
)
CHILI_MIST_THEME = _variant(
    "chili_mist", "雾灰",
    _palette(_rgb(52, 56, 63), _rgb(66, 71, 80), _rgb(56, 60, 68),
             _rgb(74, 80, 90), _rgb(97, 105, 117), _rgb(157, 133, 220)),
    _rgb(72, 77, 87),
)
CHILI_DEEPSEA_THEME = _variant(
    "chili_deepsea", "深海",
    _palette(_rgb(25, 34, 47), _rgb(32, 44, 59), _rgb(27, 38, 52),
             _rgb(42, 59, 77), _rgb(58, 81, 103), _rgb(82, 166, 187)),
    _rgb(43, 59, 75),
)
