"""Shared focus markers: solid name bubbles, and the part cards, dots and leaders around an object."""
from __future__ import annotations

from math import cos, sin, tau
from typing import TYPE_CHECKING

from slimgui import imgui

from .components.floating_panel import PanelThumb, cover_uv
from .components.loading_spinner import draw_loading_spinner
from .paint import draw_smooth_rect, draw_smooth_rect_filled
from .scene_surfaces import draw_framed_surface, draw_scene_icon, scene_label, scene_label_width, surface_visuals

if TYPE_CHECKING:
    from ..panels.app import AIStudio


FOCUS_BLACK = (0.0, 0.0, 0.0, 1.0)
FOCUS_BLUE = (0.12, 0.40, 0.92, 1.0)
FOCUS_SELECTED = (0.08, 0.25, 0.68, 1.0)
FOCUS_WHITE = (1.0, 1.0, 1.0, 1.0)
_MOTION_FRAME = -1
_MOTION_POINTS: tuple[tuple[float, float], ...] = ()


def focus_motion_points(frame: int, timestamp: float) -> tuple[tuple[float, float], ...]:
    """A shared 20 Hz clock; queued labels never request animation geometry."""
    global _MOTION_FRAME, _MOTION_POINTS
    if frame != _MOTION_FRAME:
        phase = int(timestamp * 20) / 20 * 5
        _MOTION_POINTS = tuple((cos(phase + tau * index / 8), sin(phase + tau * index / 8)) for index in range(8))
        _MOTION_FRAME = frame
    return _MOTION_POINTS


def focus_fill(hovered: bool = False, selected: bool = False) -> tuple[float, float, float, float]:
    return FOCUS_SELECTED if selected else FOCUS_BLUE if hovered else FOCUS_BLACK


def focus_delete_rect(lo: tuple[float, float], hi: tuple[float, float],
                      unit: float = 1.0) -> tuple[float, float, float, float]:
    """Trailing button uses the same logical coordinates as its rendered bubble."""
    return (max(lo[0], hi[0] - 28 * unit), lo[1], hi[0], hi[1])


def draw_focus_label(dl: imgui.DrawList, lo: tuple[float, float], hi: tuple[float, float],
                     text: str, app: AIStudio, unit: float = 1.0, hovered: bool = False,
                     selected: bool = False, state: str = "ready", *, deletable: bool = False,
                     delete_hovered: bool = False, delete_pressed: bool = False,
                     delete_visible: bool = True) -> None:
    """One flat fill, shared bold face and an internal non-layout-changing status.

    A deletable bubble always reserves its delete width; ``delete_visible``
    only decides whether the cross is drawn, so hovering never moves the text.
    """
    if hi[0] <= lo[0] or hi[1] <= lo[1]:
        return
    # DrawList clipping still builds vertices. Reject offscreen bubbles before
    # font/layout and spinner geometry work.
    clip_lo, clip_hi = dl.get_clip_rect_min(), dl.get_clip_rect_max()
    if hi[0] <= clip_lo[0] or hi[1] <= clip_lo[1] or lo[0] >= clip_hi[0] or lo[1] >= clip_hi[1]:
        return
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(focus_fill(hovered, selected)),
                            min(10 * unit, (hi[1] - lo[1]) * .45), target="controls")
    busy = state in {"preparing", "queued", "recognizing", "running"}
    failed = state in {"failed", "unavailable", "invalid", "unlocated"}
    status_width = 22 * unit if busy or failed else 0.0
    delete_width = 28 * unit if deletable else 0.0
    font = app.font_manager.heavy_font or app.font_manager.bold_font or imgui.get_font()
    imgui.push_font(font, 15 * unit)
    try:
        scene_label(dl, (lo[0] + 10 * unit, lo[1]),
                    (hi[0] - (10 * unit + status_width + delete_width), hi[1]),
                    text, unit=unit, size=15, color=FOCUS_WHITE)
    finally:
        imgui.pop_font()
    center = (hi[0] - delete_width - 17 * unit, (lo[1] + hi[1]) * .5)
    if state in {"recognizing", "running"}:
        island = app.__dict__.get("activity_island")
        reduced = island is not None and island._reduced
        points = focus_motion_points(-2 if reduced else imgui.get_frame_count(), 0.0 if reduced else imgui.get_time())
        for index, (x, y) in enumerate(points):
            color = imgui.get_color_u32((1.0, 1.0, 1.0, .25 + .75 * index / 7))
            dl.add_circle_filled((center[0] + x * 5 * unit,
                                  center[1] + y * 5 * unit), 1.3 * unit, color)
    elif busy:
        color = imgui.get_color_u32((1.0, 1.0, 1.0, .8))
        for offset in (-4, 0, 4):
            dl.add_circle_filled((center[0] + offset * unit, center[1]), 1.2 * unit, color)
    elif failed:
        color = imgui.get_color_u32(FOCUS_WHITE)
        dl.add_line((center[0], center[1] - 5 * unit), (center[0], center[1] + unit), color, 2 * unit)
        dl.add_circle_filled((center[0], center[1] + 5 * unit), unit, color)
    if deletable and (delete_visible or delete_hovered or delete_pressed):
        rect = focus_delete_rect(lo, hi, unit)
        center = ((rect[0] + rect[2]) * .5, (rect[1] + rect[3]) * .5)
        if delete_hovered or delete_pressed:
            dl.add_circle_filled(center, 10 * unit,
                imgui.get_color_u32((1., 1., 1., .3 if delete_pressed else .16)))
        color = imgui.get_color_u32(FOCUS_WHITE)
        radius = 3.5 * unit
        dl.add_line((center[0] - radius, center[1] - radius),
                    (center[0] + radius, center[1] + radius), color, 1.8 * unit)
        dl.add_line((center[0] - radius, center[1] + radius),
                    (center[0] + radius, center[1] - radius), color, 1.8 * unit)


# Card text in design pixels: the part's name reads at 16, its number at 13.
CARD_NAME_SIZE = 16.0
CARD_NUMBER_SIZE = 13.0
_BUSY_STATES = frozenset({"preparing", "queued", "recognizing", "running"})
_FAILED_STATES = frozenset({"failed", "unavailable", "invalid", "unlocated"})
_IMAGE_BACKDROP = (0.02, 0.02, 0.03, 1.0)
_CHIP_FILL = (0.04, 0.04, 0.05, .78)
_SHADOW = (0.0, 0.0, 0.0, .28)


def focus_card_delete_rect(lo: tuple[float, float], hi: tuple[float, float],
                           unit: float = 1.0) -> tuple[float, float, float, float]:
    """A card's ×, on its top-right corner and half outside it."""
    x, y, radius = hi[0] - 6 * unit, lo[1] + 6 * unit, 12 * unit
    return (x - radius, y - radius, x + radius, y + radius)


def _draw_card_shadow(dl: imgui.DrawList, lo: tuple[float, float], hi: tuple[float, float], unit: float) -> None:
    for spread, alpha in ((7.0, .35), (3.0, .65)):
        offset = spread * unit
        draw_smooth_rect_filled(dl, (lo[0] - offset * .5, lo[1] + offset * .4), (hi[0] + offset * .5, hi[1] + offset),
                                imgui.get_color_u32((*_SHADOW[:3], _SHADOW[3] * alpha)), 16 * unit, target="surfaces")


def _draw_card_delete(dl: imgui.DrawList, lo: tuple[float, float], hi: tuple[float, float], unit: float,
                      visuals: dict, *, hovered: bool, pressed: bool) -> None:
    x0, y0, x1, y1 = focus_card_delete_rect(lo, hi, unit)
    center, radius = ((x0 + x1) * .5, (y0 + y1) * .5), (x1 - x0) * .5
    fill = visuals["danger"] if hovered or pressed else visuals["outer"]
    dl.add_circle_filled(center, radius, imgui.get_color_u32(fill))
    dl.add_circle(center, radius - .5 * unit, imgui.get_color_u32(visuals["border"]), 0, 1.5 * unit)
    color, arm = imgui.get_color_u32(visuals["text"]), 4 * unit
    dl.add_line((center[0] - arm, center[1] - arm), (center[0] + arm, center[1] + arm), color, 1.8 * unit)
    dl.add_line((center[0] - arm, center[1] + arm), (center[0] + arm, center[1] - arm), color, 1.8 * unit)


def _draw_card_badge(dl: imgui.DrawList, center: tuple[float, float], state: str, in_chat: bool,
                     unit: float, visuals: dict) -> None:
    """The image's top-right badge: working, failed, or in the chat."""
    radius = 11 * unit
    lo, hi = (center[0] - radius, center[1] - radius), (center[0] + radius, center[1] + radius)
    if state in _BUSY_STATES:
        dl.add_circle_filled(center, radius, imgui.get_color_u32(_CHIP_FILL))
        draw_loading_spinner(dl, (lo[0] + 3 * unit, lo[1] + 3 * unit), (hi[0] - 3 * unit, hi[1] - 3 * unit), unit=unit * .6)
    elif state in _FAILED_STATES:
        dl.add_circle_filled(center, radius, imgui.get_color_u32(visuals["danger"]))
        color = imgui.get_color_u32(visuals["text"])
        dl.add_line((center[0], center[1] - 5 * unit), (center[0], center[1] + unit), color, 2 * unit)
        dl.add_circle_filled((center[0], center[1] + 4.5 * unit), 1.2 * unit, color)
    elif in_chat:
        dl.add_circle_filled(center, radius, imgui.get_color_u32(visuals["accent"]))
        dl.add_circle(center, radius, imgui.get_color_u32(visuals["text"]), 0, 1.5 * unit)
        draw_scene_icon(dl, lo, hi, "material_symbols/add_circle", (14 * unit, 14 * unit), visuals["text"])


def draw_focus_card(dl: imgui.DrawList, lo: tuple[float, float], hi: tuple[float, float], *, name: str,
                    number: int, thumb: PanelThumb | None, state: str = "ready", in_chat: bool = False,
                    hovered: bool = False, selected: bool = False, deletable: bool = True,
                    delete_hovered: bool = False, delete_pressed: bool = False, unit: float = 1.0,
                    padding: float = 8.0, image_height: float = 96.0) -> None:
    """One part card: the crop over its name, its number, and a badge for its state or the chat.

    The card is the rail's and discovery panel's dark framed surface; hovering
    rings it in the accent and shows its × on the top-right corner.
    """
    if hi[0] <= lo[0] or hi[1] <= lo[1]:
        return
    visuals = surface_visuals()
    rounding = 14 * unit
    _draw_card_shadow(dl, lo, hi, unit)
    draw_framed_surface(dl, lo, hi, unit=unit, rounding=rounding, hovered=hovered, selected=selected)
    if hovered or selected:
        ring = 1.5 * unit
        draw_smooth_rect(dl, (lo[0] - ring, lo[1] - ring), (hi[0] + ring, hi[1] + ring),
                         imgui.get_color_u32(visuals["accent"]), rounding + ring, 2.5 * unit, target="surfaces")
    pad = padding * unit
    image_lo = (lo[0] + pad, lo[1] + pad)
    image_hi = (hi[0] - pad, min(hi[1] - pad, lo[1] + pad + image_height * unit))
    radius = 10 * unit
    draw_smooth_rect_filled(dl, image_lo, image_hi, imgui.get_color_u32(_IMAGE_BACKDROP), radius, target="controls")
    if thumb is None:
        draw_scene_icon(dl, image_lo, image_hi, "material_symbols/image", (24 * unit, 24 * unit), visuals["muted"])
    else:
        uv0, uv1 = cover_uv(thumb, (image_hi[0] - image_lo[0]) / max(1e-6, image_hi[1] - image_lo[1]))
        dl.add_image_rounded(thumb.texture, image_lo, image_hi, uv0, uv1, imgui.get_color_u32((1.0, 1.0, 1.0, 1.0)),
                             radius)
    if number:
        text = "#" + str(number)
        chip_lo = (image_lo[0] + 6 * unit, image_lo[1] + 6 * unit)
        chip_hi = (chip_lo[0] + scene_label_width(text, unit=unit, size=CARD_NUMBER_SIZE) + 12 * unit,
                   chip_lo[1] + 21 * unit)
        draw_smooth_rect_filled(dl, chip_lo, chip_hi, imgui.get_color_u32(_CHIP_FILL), 6 * unit, target="controls")
        scene_label(dl, chip_lo, chip_hi, text, unit=unit, size=CARD_NUMBER_SIZE, color=visuals["text"],
                    align=(.5, .5))
    _draw_card_badge(dl, (image_hi[0] - 17 * unit, image_lo[1] + 17 * unit), state, in_chat, unit, visuals)
    scene_label(dl, (lo[0] + pad + 2 * unit, image_hi[1] + 4 * unit), (hi[0] - pad, hi[1] - 4 * unit), name,
                unit=unit, size=CARD_NAME_SIZE, color=visuals["text"])
    if deletable and (hovered or delete_hovered or delete_pressed):
        _draw_card_delete(dl, lo, hi, unit, visuals, hovered=delete_hovered, pressed=delete_pressed)


def draw_overflow_card(dl: imgui.DrawList, lo: tuple[float, float], hi: tuple[float, float], label: str, *,
                       hovered: bool = False, unit: float = 1.0) -> None:
    """A column's last card when its markers do not all fit: "⋯ N more parts", opening the full list."""
    visuals = surface_visuals()
    _draw_card_shadow(dl, lo, hi, unit)
    draw_framed_surface(dl, lo, hi, unit=unit, rounding=14 * unit, hovered=hovered, selected=hovered)
    middle = (lo[1] + hi[1]) * .5
    left = lo[0] + 14 * unit
    for offset in (0, 6, 12):
        dl.add_circle_filled((left + offset * unit, middle), 1.8 * unit, imgui.get_color_u32(visuals["text"]))
    scene_label(dl, (left + 22 * unit, lo[1]), (hi[0] - 10 * unit, hi[1]), label, unit=unit, size=CARD_NAME_SIZE,
                color=visuals["text"])


def draw_focus_dot(dl: imgui.DrawList, center: tuple[float, float], *, hovered: bool = False,
                   unit: float = 1.0) -> None:
    """A marker in the card display: a small white dot, enlarged in the accent while its card is hovered."""
    visuals = surface_visuals()
    if hovered:
        dl.add_circle_filled(center, 9 * unit, imgui.get_color_u32((0.04, 0.04, 0.05, .9)))
        dl.add_circle_filled(center, 7.5 * unit, imgui.get_color_u32(FOCUS_WHITE))
        dl.add_circle_filled(center, 6 * unit, imgui.get_color_u32(visuals["accent"]))
        return
    dl.add_circle_filled(center, 6 * unit, imgui.get_color_u32((0.04, 0.04, 0.05, .85)))
    dl.add_circle_filled(center, 4.5 * unit, imgui.get_color_u32(FOCUS_WHITE))


def draw_leader(dl: imgui.DrawList, path: tuple[tuple[float, float], ...], *, hovered: bool = False,
                unit: float = 1.0) -> None:
    """The line from a card to its marker: white over a dark halo, so it reads on any background."""
    visuals = surface_visuals()
    halo = imgui.get_color_u32((0.04, 0.04, 0.05, .5))
    line = imgui.get_color_u32(visuals["accent"] if hovered else (0.96, 0.96, 0.97, .92))
    dl.add_polyline(path, halo, imgui.DrawFlags.NONE, thickness=(5.0 if hovered else 4.2) * unit)
    dl.add_polyline(path, line, imgui.DrawFlags.NONE, thickness=(2.6 if hovered else 1.7) * unit)
    dl.add_circle_filled(path[0], 4 * unit, halo)
    dl.add_circle_filled(path[0], 3 * unit, line)
