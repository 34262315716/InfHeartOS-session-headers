"""Spinning arc for media and controls whose work has started but shows no result yet."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from slimgui import imgui

from ..app.themes import get_theme
from ..app.themes.scheme import Color

if TYPE_CHECKING:
    from ..app.themes import Theme


Point = tuple[float, float]

_SCRIM_ALPHA = .6  # Share of the modal dim: dark enough for the arc, light enough to keep the image.

_colors_cache: tuple[Theme, Color, Color] | None = None


def _colors(theme: Theme | None) -> tuple[Color, Color]:
    """Arc and scrim colors, resolved once per theme."""
    global _colors_cache
    resolved = theme or get_theme()
    cached = _colors_cache
    if cached is not None and cached[0] is resolved:
        return cached[1], cached[2]
    palette = resolved.palette
    dim = palette.modal_dim
    scrim = (dim[0], dim[1], dim[2], dim[3] * _SCRIM_ALPHA)
    _colors_cache = (resolved, palette.accent, scrim)
    return palette.accent, scrim


def draw_loading_spinner(
    dl: imgui.DrawList, pmin: Point, pmax: Point, *, unit: float = 1.0,
    scrim: bool = False, rounding: float = 0.0, theme: Theme | None = None,
) -> None:
    """Centre a spinning arc in the rectangle; it never creates an input item.

    ``scrim`` first dims the rectangle (corners rounded by ``rounding``) so the
    arc stays legible over a picture.
    """
    accent, scrim_color = _colors(theme)
    if scrim:
        dl.add_rect_filled(pmin, pmax, imgui.get_color_u32(scrim_color), rounding)
    center = ((pmin[0] + pmax[0]) * 0.5, (pmin[1] + pmax[1]) * 0.5)
    radius = max(5.0, min(12 * unit, min(pmax[0] - pmin[0], pmax[1] - pmin[1]) * 0.18))
    start = imgui.get_time() * 5.0
    dl.path_clear()
    dl.path_arc_to(center, radius, start, start + math.pi * 1.45, 28)
    dl.path_stroke(imgui.get_color_u32(accent), 0, max(2.0, 2.5 * unit))
