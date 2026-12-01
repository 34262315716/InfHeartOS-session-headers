"""Accent focus frame for prompt inputs and other focused or running surfaces.

The frame paints an accent edge on the surface boundary, then a tinted ring
and a soft glow outside it. Owners draw it on the parent window after the
surface content, so the ring stays visible and the content stays on top.
The outer extent is ``focus_frame_extent(unit)``.

The guide frame is the same frame around something the user is shown: the
Agent's pointing, the training ground's practice guide and replayed
footprints. It adds a light wash over the target, one highlight that sweeps
across on arrival and a slow breath of the ring; a target at the edge of its
view glows inward instead. Timing comes from ``gui/guide_motion.py``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from slimgui import imgui

from ..app.themes.guidance import guidance_colors
from ..paint import draw_smooth_rect, draw_smooth_rect_filled

if TYPE_CHECKING:
    from ..app.themes import Theme
    from ..app.themes.scheme import Color


_EDGE = 1.5
_RING = 3.0
_GLOW = 3.5
# The breath strengthens the ring and the glow by these alphas at its peak.
_BREATH_RING = .16
_BREATH_GLOW = .08
# The sweep is a band this share of the frame's width, crossing from just before it to just after it.
_SWEEP_WIDTH = .4


def focus_frame_extent(unit: float = 1.0) -> float:
    """Distance the frame paints outside the surface rectangle."""
    return (_EDGE * .5 + _RING + _GLOW) * unit


def draw_focus_frame(dl: imgui.DrawList, pmin: tuple[float, float], pmax: tuple[float, float], *,
                     radius: float, unit: float = 1.0, theme: Theme | None = None, color: Color | None = None) -> None:
    """``color`` replaces the theme's focus roles (a done guide step's success color)."""
    if color is None:
        colors = guidance_colors(theme)
        edge_color, ring_color, glow_color = colors.focus_edge, colors.focus_ring, colors.focus_glow
    else:
        edge_color, ring_color, glow_color = color, _tone(color, .22), _tone(color, .1)
    edge, ring, glow = _EDGE * unit, _RING * unit, _GLOW * unit
    # Each band is a centered stroke placed just outside the previous one.
    for offset, thickness, band in ((edge * .5 + ring + glow * .5, glow, glow_color),
                                    (edge * .5 + ring * .5, ring, ring_color)):
        dl_min = (pmin[0] - offset, pmin[1] - offset)
        dl_max = (pmax[0] + offset, pmax[1] + offset)
        draw_smooth_rect(dl, dl_min, dl_max, imgui.get_color_u32(band), radius + offset, thickness,
                         target="surfaces")
    draw_smooth_rect(dl, pmin, pmax, imgui.get_color_u32(edge_color), radius, edge, target="surfaces")


def _tone(color: Color, alpha: float) -> Color:
    return color[0], color[1], color[2], max(0.0, min(1.0, alpha))


def draw_guide_frame(dl: imgui.DrawList, pmin: tuple[float, float], pmax: tuple[float, float], *,
                     radius: float, unit: float = 1.0, theme: Theme | None = None, color: Color | None = None,
                     inner: bool = False, quiet: bool = False, breath: float = 0.0, sweep: float | None = None,
                     alpha: float = 1.0) -> None:
    """Frame a guided target.

    ``color`` replaces the theme's focus roles (an activity's action color);
    ``inner`` turns the ring and glow inward; ``quiet`` drops the breath and
    the sweep and lightens the wash. ``breath`` is 0..1 and ``sweep`` the
    highlight's progress, both from ``gui/guide_motion.py``; ``alpha`` fades
    the whole frame.
    """
    width, height = pmax[0] - pmin[0], pmax[1] - pmin[1]
    if width <= 0 or height <= 0 or alpha <= 0:
        return
    if color is None:
        colors = guidance_colors(theme)
        edge_color, ring_color, glow_color, wash_color = (colors.focus_edge, colors.focus_ring, colors.focus_glow,
                                                          colors.focus_wash)
    else:
        edge_color, ring_color, glow_color, wash_color = (_tone(color, color[3]), _tone(color, .22),
                                                          _tone(color, .1), _tone(color, .08))
    if quiet:
        breath, sweep = 0.0, None
        wash_color = _tone(wash_color, wash_color[3] * .75)
    breath = max(0.0, min(1.0, breath))
    ring_color = _tone(ring_color, (ring_color[3] + _BREATH_RING * breath) * alpha)
    glow_color = _tone(glow_color, (glow_color[3] + _BREATH_GLOW * breath) * alpha)
    edge, ring, glow = _EDGE * unit, _RING * unit, _GLOW * unit
    radius = max(0.0, min(radius, width * .5, height * .5))
    draw_smooth_rect_filled(dl, pmin, pmax, imgui.get_color_u32(_tone(wash_color, wash_color[3] * alpha)), radius,
                            target="surfaces")
    direction = -1.0 if inner else 1.0
    for offset, thickness, band in ((edge * .5 + ring + glow * .5, glow, glow_color),
                                    (edge * .5 + ring * .5, ring, ring_color)):
        offset *= direction
        band_min, band_max = (pmin[0] - offset, pmin[1] - offset), (pmax[0] + offset, pmax[1] + offset)
        if band_max[0] - band_min[0] <= thickness or band_max[1] - band_min[1] <= thickness:
            continue
        draw_smooth_rect(dl, band_min, band_max, imgui.get_color_u32(band), max(0.0, radius + offset), thickness,
                         target="surfaces")
    draw_smooth_rect(dl, pmin, pmax, imgui.get_color_u32(_tone(edge_color, edge_color[3] * alpha)), radius, edge,
                     target="surfaces")
    if sweep is None:
        return
    band = width * _SWEEP_WIDTH
    left = pmin[0] - band + (width + band * 1.1) * max(0.0, min(1.0, sweep))
    middle = left + band * .5
    light = (min(1.0, edge_color[0] * .5 + .5), min(1.0, edge_color[1] * .5 + .5), min(1.0, edge_color[2] * .5 + .5))
    clear = imgui.get_color_u32((*light, 0.0))
    bright = imgui.get_color_u32((*light, .32 * alpha))
    dl.push_clip_rect(pmin, pmax, True)
    try:
        dl.add_rect_filled_multi_color((left, pmin[1]), (middle, pmax[1]), clear, bright, bright, clear)
        dl.add_rect_filled_multi_color((middle, pmin[1]), (left + band, pmax[1]), bright, clear, clear, bright)
    finally:
        dl.pop_clip_rect()


def guide_frame_extent(unit: float = 1.0) -> float:
    """Distance a guide frame's outer glow paints outside its rectangle."""
    return focus_frame_extent(unit)
