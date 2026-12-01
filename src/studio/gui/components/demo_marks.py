"""What a demo shows beside the Agent's pointer: key caps, the drag line and the value it carries.

Key caps are light keyboard keys with a bottom edge, one per key ("Shift", "A"), so a person can
read what is pressed; the drag line is a dashed path in the guide color that grows with the
drag and ends in an arrow; the value chip is a small accent pill under the pointer. The menu
path uses the guide chip (``guide_marks``). The key caps and the menu path sit on a side of the
pointer that changes from step to step (``cue_side``). Owners place these with the demo's
timeline and localize the text; nothing here reads application state.
"""
from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

from slimgui import imgui

from ..app.themes.guidance import guidance_colors
from ..guide_motion import seeded
from ..paint import draw_smooth_rect_filled
from ..typography import ACTION, CAPTION

if TYPE_CHECKING:
    from ..app.themes import Theme
    from ..app.themes.scheme import Color


Point = tuple[float, float]
Rect = tuple[float, float, float, float]

_CAP = (.95, .95, .96, 1.)
_CAP_EDGE = (.6, .61, .64, 1.)
_CAP_INK = (.086, .09, .1, 1.)
_SHADOW = (0., 0., 0., .45)
_WHITE = (1., 1., 1., 1.)
_CAP_HEIGHT = 30.
_CAP_PAD = 9.
_CAP_GAP = 6.
_DASH = (7., 6.)
# Where the key caps and the menu path may sit: never below-right, where the pointer and its avatar are.
CUE_SIDES = ("above-right", "above-left", "below-left")


def _alpha(color: Color, alpha: float) -> Color:
    return color[0], color[1], color[2], color[3] * max(0., min(1., alpha))


def _text_size(font: imgui.Font, size: float, text: str) -> tuple[float, float]:
    imgui.push_font(font, size)
    try:
        return tuple(imgui.calc_text_size(text))
    finally:
        imgui.pop_font()


def key_caps_size(keys: tuple[str, ...], font: imgui.Font, unit: float) -> tuple[float, float]:
    """The width and height of ``keys`` drawn as caps."""
    if not keys:
        return 0., 0.
    widths = [max(_CAP_HEIGHT * unit, _text_size(font, ACTION.px * unit, key)[0] + _CAP_PAD * 2 * unit) for key in keys]
    return sum(widths) + _CAP_GAP * unit * (len(keys) - 1), (_CAP_HEIGHT + 3.) * unit


def draw_key_caps(dl: imgui.DrawList, lo: Point, keys: tuple[str, ...], *, font: imgui.Font, unit: float,
                  alpha: float = 1.) -> None:
    """Draw ``keys`` from ``lo`` (their top-left corner), left to right."""
    if not keys or alpha <= 0:
        return
    x, y = lo
    height = _CAP_HEIGHT * unit
    radius = 7. * unit
    for key in keys:
        text_width, text_height = _text_size(font, ACTION.px * unit, key)
        width = max(height, text_width + _CAP_PAD * 2 * unit)
        draw_smooth_rect_filled(dl, (x, y + 4. * unit), (x + width, y + height + 6. * unit),
                                imgui.get_color_u32(_alpha(_SHADOW, alpha)), radius, target="surfaces")
        draw_smooth_rect_filled(dl, (x, y + 3. * unit), (x + width, y + height + 3. * unit),
                                imgui.get_color_u32(_alpha(_CAP_EDGE, alpha)), radius, target="surfaces")
        draw_smooth_rect_filled(dl, (x, y), (x + width, y + height), imgui.get_color_u32(_alpha(_CAP, alpha)), radius,
                                target="surfaces")
        imgui.push_font(font, ACTION.px * unit)
        try:
            dl.add_text(font, imgui.get_font_size(), (x + (width - text_width) * .5, y + (height - text_height) * .5),
                        imgui.get_color_u32(_alpha(_CAP_INK, alpha)), key)
        finally:
            imgui.pop_font()
        x += width + _CAP_GAP * unit


def cue_corner(tip: Point, size: tuple[float, float], side: str, unit: float) -> Point:
    """The top-left corner of cues of ``size`` on ``side`` of the pointer's tip; on a left side
    their rows line up on the right edge, next to the pointer."""
    x, y = tip
    left = x + 26. * unit if side.endswith("right") else x - 26. * unit - size[0]
    return left, (y + 24. * unit) if side.startswith("below") else (y - 58. * unit)


def cue_side(tip: Point, size: tuple[float, float], safe: Rect, unit: float, *, seed: object,
             avoid: Point | None = None, sides: tuple[str, ...] = CUE_SIDES) -> str:
    """The side of the pointer the cues go on for a step: one that fits in ``safe`` and does not
    lie toward ``avoid`` (where the drag line will be), picked by the seed so it changes between
    steps; the first side when none fits."""
    order = list(sides)
    seeded(seed, "cue").shuffle(order)
    sx, sy, sw, sh = safe

    def fits(side: str) -> bool:
        left, top = cue_corner(tip, size, side, unit)
        return left >= sx and top >= sy and left + size[0] <= sx + sw and top + size[1] <= sy + sh

    def clear(side: str) -> bool:
        if avoid is None:
            return True
        left, top = cue_corner(tip, size, side, unit)
        return (left + size[0] * .5 - tip[0]) * avoid[0] + (top + size[1] * .5 - tip[1]) * avoid[1] <= 0.

    for side in order:
        if fits(side) and clear(side):
            return side
    return next((side for side in order if fits(side)), sides[0])


def drag_point(start: Point, end: Point, progress: float) -> Point:
    """Where a drag is at ``progress`` (0 to 1), easing in and out like a hand."""
    t = max(0., min(1., progress))
    eased = t * t * (3. - 2. * t)
    return start[0] + (end[0] - start[0]) * eased, start[1] + (end[1] - start[1]) * eased


def _arc(start: Point, head: Point, pivot: Point, count: int = 24) -> list[Point]:
    """Points along the short arc about ``pivot`` from ``start`` to ``head``, the radius easing between them."""
    first = math.atan2(start[1] - pivot[1], start[0] - pivot[0])
    turn = (math.atan2(head[1] - pivot[1], head[0] - pivot[0]) - first + math.pi) % (2. * math.pi) - math.pi
    near = math.hypot(start[0] - pivot[0], start[1] - pivot[1])
    far = math.hypot(head[0] - pivot[0], head[1] - pivot[1])
    return [(pivot[0] + math.cos(first + turn * t) * (near + (far - near) * t),
             pivot[1] + math.sin(first + turn * t) * (near + (far - near) * t))
            for t in (index / count for index in range(count + 1))]


def draw_drag_line(dl: imgui.DrawList, start: Point, end: Point, progress: float, *, unit: float, alpha: float = 1.,
                   color: Color | None = None, theme: Theme | None = None, head: Point | None = None,
                   pivot: Point | None = None) -> None:
    """The dashed path from ``start`` to where the drag is now (``head``, else eased toward ``end``), with an
    arrow at its head; with a ``pivot`` the path is an arc about it (a rotation)."""
    if alpha <= 0 or progress <= 0:
        return
    accent = color if color is not None else guidance_colors(theme).focus_edge
    head = head if head is not None else drag_point(start, end, progress)
    points = _arc(start, head, pivot) if pivot is not None else [start, head]
    lengths = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])]
    total = sum(lengths)
    if total < 2. * unit:
        return
    tint = imgui.get_color_u32(_alpha(accent, .92 * alpha))
    dash, gap = _DASH[0] * unit, _DASH[1] * unit
    limit = total - 4. * unit

    def at(distance: float) -> Point:
        for (a, b), length in zip(zip(points, points[1:]), lengths):
            if distance <= length:
                t = 0. if length <= 1e-9 else distance / length
                return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            distance -= length
        return points[-1]

    walked = 0.
    while walked < limit:
        stop = min(walked + dash, limit)
        steps = max(1, int((stop - walked) / (3. * unit))) if pivot is not None else 1
        dash_points = [at(walked + (stop - walked) * index / steps) for index in range(steps + 1)]
        for a, b in zip(dash_points, dash_points[1:]):
            dl.add_line(a, b, tint, 2.5 * unit)
        walked += dash + gap
    tail = at(max(0., total - 6. * unit))
    dx, dy = head[0] - tail[0], head[1] - tail[1]
    length = math.hypot(dx, dy) or 1.
    ux, uy = dx / length, dy / length
    size = 9. * unit
    back = (head[0] - ux * size, head[1] - uy * size)
    dl.add_triangle_filled(head, (back[0] - uy * size * .55, back[1] + ux * size * .55),
                           (back[0] + uy * size * .55, back[1] - ux * size * .55), tint)
    dl.add_circle_filled(start, 4. * unit, tint, 16)


def value_chip_size(text: str, font: imgui.Font, unit: float) -> tuple[float, float]:
    width, _height = _text_size(font, CAPTION.px * unit, text)
    return width + 16. * unit, 24. * unit


def draw_value_chip(dl: imgui.DrawList, centre_top: Point, text: str, *, font: imgui.Font, unit: float,
                    alpha: float = 1., color: Color | None = None, theme: Theme | None = None) -> None:
    """The value a drag carries, in an accent pill whose top edge is centered on ``centre_top``."""
    if not text or alpha <= 0:
        return
    accent = color if color is not None else guidance_colors(theme).focus_edge
    width, height = value_chip_size(text, font, unit)
    lo = (centre_top[0] - width * .5, centre_top[1])
    draw_smooth_rect_filled(dl, lo, (lo[0] + width, lo[1] + height), imgui.get_color_u32(_alpha(accent, alpha)),
                            height * .5, target="surfaces")
    text_width, text_height = _text_size(font, CAPTION.px * unit, text)
    imgui.push_font(font, CAPTION.px * unit)
    try:
        dl.add_text(font, imgui.get_font_size(), (lo[0] + (width - text_width) * .5, lo[1] + (height - text_height) * .5),
                    imgui.get_color_u32(_alpha(_WHITE, alpha)), text)
    finally:
        imgui.pop_font()


_NUMBER = re.compile(r"(×?)([−-]?)(\d+(?:\.\d+)?)")


def partial_value(text: str, progress: float) -> str:
    """A drag's value (such as "−0.9 m", "90°" or "×1.2") as far as the drag got: from 0, or from ×1 for a
    scale, with one more decimal than the final value while it moves."""
    found = _NUMBER.search(text)
    if found is None or progress >= 1.:
        return text
    times, sign, digits = found.groups()
    final = float(digits) * (-1. if sign else 1.)
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    places = decimals + 1 if decimals else 0
    progress = max(0., progress)
    value = 1. + (final - 1.) * progress if times else final * progress
    shown = f"{abs(value):.{places}f}"
    minus = "−" if value < 0. and float(shown) != 0. else ""
    return text[:found.start()] + times + minus + shown + text[found.end():]


def draw_mouse(dl: imgui.DrawList, at: Point, *, unit: float, button: str = "left", alpha: float = 1.,
               color: Color | None = None, theme: Theme | None = None) -> None:
    """A small mouse whose top-left corner is ``at``, the held ``button`` (left, middle or right) lit."""
    if alpha <= 0:
        return
    accent = color if color is not None else guidance_colors(theme).focus_edge
    width, height = 13. * unit, 19. * unit
    hi = (at[0] + width, at[1] + height)
    radius = width * .5
    draw_smooth_rect_filled(dl, at, hi, imgui.get_color_u32(_alpha((.1, .105, .12, .92), alpha)), radius,
                            target="surfaces")
    split = at[1] + height * .45
    middle = at[0] + width * .5
    lit = imgui.get_color_u32(_alpha(accent, alpha))
    if button == "middle":
        dl.add_rect_filled((middle - 1.6 * unit, at[1] + 3. * unit), (middle + 1.6 * unit, split - 1.5 * unit), lit,
                           1.6 * unit)
    else:
        left = button == "left"
        dl.add_rect_filled((at[0] + 1.5 * unit if left else middle + .6 * unit, at[1] + 1.5 * unit),
                           (middle - .6 * unit if left else hi[0] - 1.5 * unit, split), lit, radius - 1.5 * unit,
                           imgui.DrawFlags.ROUND_CORNERS_TOP_LEFT if left else imgui.DrawFlags.ROUND_CORNERS_TOP_RIGHT)
    edge = imgui.get_color_u32(_alpha(_WHITE, .85 * alpha))
    dl.add_line((at[0] + 1. * unit, split), (hi[0] - 1. * unit, split), edge, max(1., unit))
    dl.add_line((middle, at[1] + 1. * unit), (middle, split), edge, max(1., unit))
    dl.add_rect(at, hi, edge, radius, 0, max(1., 1.2 * unit))


__all__ = ["CUE_SIDES", "cue_corner", "cue_side", "drag_point", "draw_drag_line", "draw_key_caps", "draw_mouse",
           "draw_value_chip", "partial_value",
           "key_caps_size", "value_chip_size"]
