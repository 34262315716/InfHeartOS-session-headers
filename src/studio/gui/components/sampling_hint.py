"""Data-only local sampling feedback: the hint bar beside the rail and the pointer label.

The sampler owns state, timing, windows and actions; these renderers draw a
spec and report clicks. The gallery calls the same renderers with demo specs.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from slimgui import imgui

from ..paint import draw_smooth_rect, draw_smooth_rect_filled
from ..scene_surfaces import (CONTROL_LABEL_SIZE, control_icon_button, control_label_extent, draw_chip,
                              draw_framed_surface, draw_scene_icon, scene_label, scene_label_width,
                              surface_visuals)

if TYPE_CHECKING:
    from ..app.themes import Theme


Point = tuple[float, float]
Rect = tuple[Point, Point]

HINT_HEIGHT = 40.0
_BUTTON = 30.0
# Guidance reads at 16 px at the 0.5 design scale; the reference chip is one step smaller.
_TEXT_SIZE = 16.0
_CHIP_SIZE = 15.0
_POINTER_SIZE = 16.0


class SamplingHintState(Enum):
    IDLE = "idle"
    DRAGGING = "dragging"
    CONTINUOUS = "continuous"
    DONE = "done"
    # Sampled while "Add recognition results to the chat" is off: only marked on the object.
    MARKED = "marked"
    ERROR = "error"


@dataclass(frozen=True)
class SamplingHintSpec:
    """Localized text; an empty ``discover_label`` hides the button."""
    state: SamplingHintState
    text: str
    detail: str = ""
    chip: str = ""
    discover_label: str = ""
    show_close: bool = False


@dataclass(frozen=True)
class SamplingHintResult:
    rect: Rect
    discover: bool = False
    close: bool = False
    discover_rect: Rect | None = None
    close_rect: Rect | None = None


class SamplingPointerKind(Enum):
    SAMPLE = "sample"
    CONTINUOUS = "continuous"
    REUSE = "reuse"
    ERROR = "error"


@dataclass(frozen=True)
class SamplingPointerSpec:
    kind: SamplingPointerKind
    text: str


def _chip_width(spec: SamplingHintSpec, unit: float) -> float:
    return scene_label_width(spec.chip, unit=unit, size=_CHIP_SIZE) + 12 * unit if spec.chip else 0.0


def _discover_width(spec: SamplingHintSpec, unit: float) -> float:
    if not spec.discover_label:
        return 0.0
    label = scene_label_width(spec.discover_label, unit=unit, size=CONTROL_LABEL_SIZE)
    return _BUTTON * unit + control_label_extent(label, unit)


def _buttons_width(spec: SamplingHintSpec, unit: float) -> float:
    if not spec.discover_label and not spec.show_close:
        return 0.0
    width = 17 * unit  # separator with its gaps
    width += _discover_width(spec, unit)
    if spec.show_close:
        width += (4 * unit if spec.discover_label else 0.0) + _BUTTON * unit
    return width


def sampling_hint_size(spec: SamplingHintSpec, *, unit: float = 1.0) -> tuple[float, float]:
    """The bar's size for ``spec``, measured with the fonts it is drawn with."""
    text = scene_label_width(spec.text, unit=unit, size=_TEXT_SIZE)
    detail = scene_label_width(spec.detail, unit=unit, size=_TEXT_SIZE) if spec.detail else 0.0
    chip = _chip_width(spec, unit)
    content = text + (6 * unit + chip if chip else 0.0) + (4 * unit + detail if detail else 0.0)
    width = 6 * unit + 28 * unit + 8 * unit + content + _buttons_width(spec, unit) + 8 * unit
    return width, HINT_HEIGHT * unit


def sampling_hint_position(size: tuple[float, float], anchor: Rect | None, side: str, rail: Rect | None,
                           safe: tuple[float, float, float, float], *, gap: float, top: float) -> Point:
    """Beside the rail's Local recognition button on its outer side.

    When that side lacks room the bar goes below the whole rail (or above it),
    never over the rail's other buttons; without a visible rail it sits at the
    top centre of the viewport.
    """
    width, height = size
    x_min, y_min, x_max, y_max = safe

    def fits(x: float, y: float) -> bool:
        return x_min <= x and x + width <= x_max and y_min <= y and y + height <= y_max

    def clamp_x(x: float) -> float:
        return min(max(x, x_min), max(x_min, x_max - width))

    def clamp_y(y: float) -> float:
        return min(max(y, y_min), max(y_min, y_max - height))

    if anchor is not None:
        (ax0, ay0), (ax1, ay1) = anchor
        if side in {"RIGHT", "LEFT"}:
            x = ax1 + gap if side == "RIGHT" else ax0 - gap - width
            y = clamp_y((ay0 + ay1 - height) * .5)
        else:
            x = clamp_x(ax0)
            y = ay1 + gap if side == "BELOW" else ay0 - gap - height
        if fits(x, y):
            return x, y
    if rail is not None:
        (rx0, ry0), (rx1, ry1) = rail
        for y in (ry1 + gap, ry0 - gap - height):
            if fits(clamp_x(rx0), y):
                return clamp_x(rx0), y
    return x_min + max(0.0, (x_max - x_min - width) * .5), min(y_min + top, max(y_min, y_max - height))


def draw_sampling_hint(ident: str, spec: SamplingHintSpec, *, unit: float = 1.0,
                       theme: Theme | None = None) -> SamplingHintResult:
    """Draw at the current cursor inside the owner's window and report button clicks."""
    visuals = surface_visuals(theme)
    width, height = sampling_hint_size(spec, unit=unit)
    lo = tuple(imgui.get_cursor_screen_pos())
    hi = (lo[0] + width, lo[1] + height)
    dl = imgui.get_window_draw_list()
    draw_framed_surface(dl, lo, hi, unit=unit, theme=theme, rounding=12 * unit)
    tone = {SamplingHintState.ERROR: visuals["danger"], SamplingHintState.DONE: visuals["success"],
            SamplingHintState.MARKED: visuals["border"]}.get(spec.state, visuals["accent"])
    if spec.state in {SamplingHintState.ERROR, SamplingHintState.DONE}:
        draw_smooth_rect(dl, lo, hi, imgui.get_color_u32((*tone[:3], .75)), 12 * unit, 1.5 * unit,
                         target="surfaces")
    box_lo, box_hi = (lo[0] + 6 * unit, lo[1] + 6 * unit), (lo[0] + 34 * unit, lo[1] + 34 * unit)
    draw_smooth_rect_filled(dl, box_lo, box_hi, imgui.get_color_u32(tone), 8 * unit, target="controls")
    white = (1.0, 1.0, 1.0, 1.0)
    if spec.state is SamplingHintState.ERROR:
        scene_label(dl, box_lo, box_hi, "!", unit=unit, size=17, color=white, align=(.5, .5))
    else:
        icon = "material_symbols/task_alt" if spec.state is SamplingHintState.DONE else "material_symbols/dropper_eye"
        # MARKED keeps the sampling glyph: the result is a marker, not a chat reference.
        draw_scene_icon(dl, box_lo, box_hi, icon, (18 * unit, 18 * unit), white)
    x = box_hi[0] + 8 * unit
    text_width = scene_label_width(spec.text, unit=unit, size=_TEXT_SIZE)
    text_color = visuals["danger"] if spec.state is SamplingHintState.ERROR else visuals["text"]
    scene_label(dl, (x, lo[1]), (x + text_width + 1, hi[1]), spec.text, unit=unit, size=_TEXT_SIZE, color=text_color)
    x += text_width
    if spec.chip:
        chip_width = _chip_width(spec, unit)
        chip_lo, chip_hi = (x + 6 * unit, lo[1] + 9 * unit), (x + 6 * unit + chip_width, hi[1] - 9 * unit)
        if spec.state is SamplingHintState.MARKED:
            # The marker's own label, white on black as it reads on the object.
            draw_smooth_rect_filled(dl, chip_lo, chip_hi, imgui.get_color_u32((0.0, 0.0, 0.0, 1.0)), 6 * unit,
                                    target="controls")
            scene_label(dl, chip_lo, chip_hi, spec.chip, unit=unit, size=_CHIP_SIZE, color=white, align=(.5, .5))
        else:
            # The chip draws with the current font; use the size it was measured at.
            imgui.push_font(imgui.get_font(), _CHIP_SIZE * unit)
            try:
                draw_chip(dl, chip_lo, chip_hi, spec.chip, theme=theme, unit=unit, color=visuals["accent"])
            finally:
                imgui.pop_font()
        x += 6 * unit + chip_width
    if spec.detail:
        detail_width = scene_label_width(spec.detail, unit=unit, size=_TEXT_SIZE)
        scene_label(dl, (x + 4 * unit, lo[1]), (x + 4 * unit + detail_width + 1, hi[1]), spec.detail,
                    unit=unit, size=_TEXT_SIZE, color=visuals["muted"])
    discover = close = False
    discover_rect = close_rect = None
    if spec.discover_label or spec.show_close:
        right = hi[0] - 5 * unit - _buttons_width(spec, unit) + 17 * unit
        divider = right - 9 * unit
        dl.add_line((divider, lo[1] + 10 * unit), (divider, hi[1] - 10 * unit),
                    imgui.get_color_u32(visuals["border"]), max(1.0, unit))
        top = lo[1] + (height - _BUTTON * unit) * .5
        if spec.discover_label:
            imgui.set_cursor_screen_pos((right, top))
            discover = control_icon_button(ident + ":discover", "", size=_BUTTON * unit, unit=unit,
                                           icon="material_symbols/auto_awesome", label=spec.discover_label,
                                           width=_discover_width(spec, unit))
            discover_rect = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            right += _discover_width(spec, unit) + 4 * unit
        if spec.show_close:
            imgui.set_cursor_screen_pos((right, top))
            close = control_icon_button(ident + ":close", "close", size=_BUTTON * unit, unit=unit)
            close_rect = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
    imgui.set_cursor_screen_pos(lo)
    imgui.dummy((width, height))
    return SamplingHintResult((lo, hi), discover, close, discover_rect, close_rect)


def draw_sampling_pointer(dl: imgui.DrawList, pointer: Point, spec: SamplingPointerSpec,
                          display: tuple[float, float], *, unit: float = 1.0,
                          theme: Theme | None = None) -> Rect:
    """A small label beside the pointer saying what a click does; flips at the viewport edges."""
    visuals = surface_visuals(theme)
    tone = {SamplingPointerKind.CONTINUOUS: visuals["success"], SamplingPointerKind.REUSE: visuals["activity"],
            SamplingPointerKind.ERROR: visuals["danger"]}.get(spec.kind, visuals["accent"])
    width = scene_label_width(spec.text, unit=unit, size=_POINTER_SIZE) + 30 * unit
    height = 26 * unit
    x, y = pointer[0] + 16 * unit, pointer[1] + 16 * unit
    if x + width > display[0] - 4 * unit:
        x = pointer[0] - 16 * unit - width
    if y + height > display[1] - 4 * unit:
        y = pointer[1] - 16 * unit - height
    lo, hi = (x, y), (x + width, y + height)
    background = visuals["outer"]
    if spec.kind is SamplingPointerKind.ERROR:
        background = tuple(background[i] * .7 + visuals["danger"][i] * .3 for i in range(3)) + (1.0,)
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((*background[:3], .94)), 7 * unit, target="controls")
    draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(tone), 7 * unit, max(1.0, unit), target="controls")
    cx, cy = lo[0] + 12 * unit, (lo[1] + hi[1]) * .5
    color = imgui.get_color_u32(tone)
    if spec.kind is SamplingPointerKind.ERROR:
        dl.add_line((cx - 4 * unit, cy - 4 * unit), (cx + 4 * unit, cy + 4 * unit), color, 2 * unit)
        dl.add_line((cx - 4 * unit, cy + 4 * unit), (cx + 4 * unit, cy - 4 * unit), color, 2 * unit)
    else:
        dl.add_line((cx - 5 * unit, cy), (cx + 5 * unit, cy), color, 2 * unit)
        dl.add_line((cx, cy - 5 * unit), (cx, cy + 5 * unit), color, 2 * unit)
    text_color = visuals["danger"] if spec.kind is SamplingPointerKind.ERROR else visuals["text"]
    scene_label(dl, (lo[0] + 22 * unit, lo[1]), (hi[0] - 6 * unit, hi[1]), spec.text, unit=unit,
                size=_POINTER_SIZE, color=text_color)
    return lo, hi
