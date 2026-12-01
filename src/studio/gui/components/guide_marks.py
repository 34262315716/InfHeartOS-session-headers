"""The chip and the pointer of a guide, drawn the same way by every guide on screen.

The chip names what a guide frame (``focus_frame.draw_guide_frame``) holds: a
step number or an action icon, then a short label, on the recognition chip's
dark plate with a one-pixel border. The pointer is computer control's cursor
shape in the guide's color with the hero's portrait or a step badge, a short
trail while it glides and two rings when it arrives. Owners place both with
``gui/guide_motion.py`` and localize the text; nothing here reads application
state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from slimgui import imgui

from ..agent_marks import cursor_shape
from ..app.themes.guidance import guidance_colors
from ..paint import draw_smooth_rect, draw_smooth_rect_filled
from ..texture import TexturePool
from ..typography import CAPTION

if TYPE_CHECKING:
    from ..app.themes import Theme
    from ..app.themes.scheme import Color


Rect = tuple[float, float, float, float]
Point = tuple[float, float]

_PLATE = (.078, .082, .094, .92)
_INK = (.075, .078, .18, 1.)
_BADGE_FILL = (.106, .11, .125, 1.)
_WHITE = (1., 1., 1., 1.)
_SHADOW = (0., 0., 0., .45)
_CHIP_HEIGHT = 28.
_CURSOR_SIZE = 30.


@dataclass(frozen=True)
class GuideChipSpec:
    """``number`` (a step) or ``icon`` (a TexturePool key tinted ``icon_color``) leads the text;
    ``done`` shows a check instead of the number (pass the success ``color``)."""

    text: str
    number: str = ""
    icon: str = ""
    icon_color: Color | None = None
    color: Color | None = None
    done: bool = False


@dataclass(frozen=True)
class GuidePointerSpec:
    """``avatar`` is the hero's portrait texture; ``badge`` a step number shown instead. A ``spin`` of zero or
    more (radians) turns an arc around the portrait: the hero waits."""

    color: Color | None = None
    avatar: int = 0
    badge: str = ""
    spin: float = -1.


def _accent(color: Color | None, theme: Theme | None) -> Color:
    return color if color is not None else guidance_colors(theme).focus_edge


def _with_alpha(color: Color, alpha: float) -> Color:
    return color[0], color[1], color[2], color[3] * max(0., min(1., alpha))


def _lead(spec: GuideChipSpec) -> float:
    return 31. if spec.number or spec.done else 33. if spec.icon else 11.


def draw_guide_check(dl: imgui.DrawList, centre: Point, radius: float, color: Color, *, unit: float,
                     alpha: float = 1.) -> None:
    """A filled disc with a check: a guide step seen done."""
    dl.add_circle_filled(centre, radius, imgui.get_color_u32(_with_alpha(color, alpha)), 24)
    size = radius * .5
    dl.add_polyline(((centre[0] - size, centre[1]), (centre[0] - size * .3, centre[1] + size * .7),
                     (centre[0] + size, centre[1] - size * .6)), imgui.get_color_u32(_with_alpha(_INK, alpha)),
                    imgui.DrawFlags.NONE, thickness=max(1.5, 2. * unit))


def guide_chip_size(spec: GuideChipSpec, font: imgui.Font, unit: float) -> tuple[float, float]:
    """The chip's width and height for ``spec`` drawn with ``font``."""
    imgui.push_font(font, CAPTION.px * unit)
    try:
        width = imgui.calc_text_size(spec.text)[0]
    finally:
        imgui.pop_font()
    return (_lead(spec) + 11.) * unit + width, _CHIP_HEIGHT * unit


def draw_guide_chip(dl: imgui.DrawList, rect: Rect, spec: GuideChipSpec, *, font: imgui.Font, unit: float,
                    alpha: float = 1., theme: Theme | None = None) -> None:
    x, y, width, height = rect
    if width <= 0 or height <= 0 or alpha <= 0:
        return
    color = _accent(spec.color, theme)
    radius = min(9. * unit, height * .5)
    draw_smooth_rect_filled(dl, (x, y), (x + width, y + height), imgui.get_color_u32(_with_alpha(_PLATE, alpha)),
                            radius, target="surfaces")
    draw_smooth_rect(dl, (x, y), (x + width, y + height), imgui.get_color_u32(_with_alpha(color, alpha)), radius,
                     max(1., unit), target="surfaces")
    middle = y + height * .5
    if spec.done:
        draw_guide_check(dl, (x + 14. * unit, middle), 10. * unit, color, unit=unit, alpha=alpha)
    elif spec.number:
        centre = (x + 14. * unit, middle)
        dl.add_circle_filled(centre, 10. * unit, imgui.get_color_u32(_with_alpha(color, alpha)), 24)
        _centred_text(dl, font, CAPTION.px * .8 * unit, centre, spec.number, _with_alpha(_INK, alpha))
    elif spec.icon:
        tint = _with_alpha(spec.icon_color if spec.icon_color is not None else color, alpha)
        size = 17. * unit
        left = x + 8. * unit
        dl.add_image(TexturePool.get_tex_id(spec.icon), (left, middle - size * .5), (left + size, middle + size * .5),
                     (0., 0.), (1., 1.), imgui.get_color_u32(tint))
    imgui.push_font(font, CAPTION.px * unit)
    try:
        size = imgui.get_font_size()
        text_height = imgui.calc_text_size(spec.text)[1]
        left = x + _lead(spec) * unit
        dl.push_clip_rect((left, y), (x + width - 6. * unit, y + height), True)
        try:
            dl.add_text(font, size, (left, middle - text_height * .5), imgui.get_color_u32(_with_alpha(_WHITE, alpha)),
                        spec.text)
        finally:
            dl.pop_clip_rect()
    finally:
        imgui.pop_font()


def _centred_text(dl: imgui.DrawList, font: imgui.Font, size: float, centre: Point, text: str, color: Color) -> None:
    imgui.push_font(font, size)
    try:
        font_size = imgui.get_font_size()
        width, height = imgui.calc_text_size(text)
        dl.add_text(font, font_size, (centre[0] - width * .5, centre[1] - height * .5), imgui.get_color_u32(color), text)
    finally:
        imgui.pop_font()


def draw_guide_pointer(dl: imgui.DrawList, tip: Point, spec: GuidePointerSpec, *, font: imgui.Font, unit: float,
                       alpha: float = 1., trail: tuple[tuple[Point, float], ...] = (),
                       theme: Theme | None = None) -> None:
    """The pointer with its tip at ``tip``; ``trail`` holds dots behind it with their alphas."""
    if alpha <= 0:
        return
    color = _accent(spec.color, theme)
    for index, (point, dot_alpha) in enumerate(trail):
        dl.add_circle_filled((point[0] + 4. * unit, point[1] + 6. * unit), (4. - index * .8) * unit,
                             imgui.get_color_u32(_with_alpha(color, dot_alpha * alpha)), 16)
    shape = cursor_shape(tip, _CURSOR_SIZE * unit)
    shadow = tuple((x + 1.5 * unit, y + 2.5 * unit) for x, y in shape)
    dl.add_concave_poly_filled(shadow, imgui.get_color_u32(_with_alpha(_SHADOW, alpha)))
    dl.add_concave_poly_filled(shape, imgui.get_color_u32(_with_alpha(color, alpha)))
    dl.add_polyline(shape, imgui.get_color_u32(_with_alpha(_WHITE, alpha)), imgui.DrawFlags.CLOSED,
                    thickness=1.6 * unit)
    centre = (tip[0] + 22. * unit, tip[1] + 28. * unit)
    if spec.avatar:
        radius = 11. * unit
        dl.add_circle_filled(centre, radius + 2. * unit, imgui.get_color_u32(_with_alpha(color, alpha)), 28)
        dl.add_image_rounded(spec.avatar, (centre[0] - radius, centre[1] - radius),
                             (centre[0] + radius, centre[1] + radius), (0., 0.), (1., 1.),
                             imgui.get_color_u32(_with_alpha(_WHITE, alpha)), radius)
        if spec.spin >= 0.:
            dl.path_clear()
            dl.path_arc_to(centre, radius + 4.5 * unit, spec.spin, spec.spin + 1.9, 16)
            dl.path_stroke(imgui.get_color_u32(_with_alpha(_WHITE, .9 * alpha)), imgui.DrawFlags.NONE, 2. * unit)
    elif spec.badge:
        radius = 10. * unit
        dl.add_circle_filled(centre, radius + 2. * unit, imgui.get_color_u32(_with_alpha(color, alpha)), 28)
        dl.add_circle_filled(centre, radius, imgui.get_color_u32(_with_alpha(_BADGE_FILL, alpha)), 28)
        _centred_text(dl, font, CAPTION.px * .75 * unit, centre, spec.badge, _with_alpha(_WHITE, alpha))


def draw_guide_ripple(dl: imgui.DrawList, centre: Point, rings: tuple[tuple[float, float], ...], *, unit: float,
                      color: Color | None = None, theme: Theme | None = None) -> None:
    """Rings from ``agent_marks.ripple``: (radius factor, alpha) pairs."""
    accent = _accent(color, theme)
    for factor, ring_alpha in rings:
        dl.add_circle(centre, 32. * unit * factor, imgui.get_color_u32(_with_alpha(accent, ring_alpha)), 40,
                      2.5 * unit)


__all__ = ["GuideChipSpec", "GuidePointerSpec", "draw_guide_check", "draw_guide_chip", "draw_guide_pointer",
           "draw_guide_ripple", "guide_chip_size"]
