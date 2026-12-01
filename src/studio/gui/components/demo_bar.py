"""The demo's caption bar: who shows what, the step, and the controls a viewer needs.

A dark pill at the bottom of the scene: the hero's portrait, the caption of the step being shown
and its count ("2 / 6"), then the user's go-ahead while a change waits for it (step by step, the
main action), pause or play, replay this step, the speed, finish now and stop. The portrait is a
button when the owner offers what the user can do with the hero (take the step over, talk to
it). When the demo ends it reads "Demo done · 6 steps" and offers Watch again and Try it yourself
(the main action); a stopped or failed demo says where it stopped. The owner localizes every
label, sizes (``demo_bar_size``) and places the bar and owns the demo; the bar reports one action
per frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from slimgui import imgui

from ..app.themes.manager import get_theme
from ..paint import draw_smooth_rect, draw_smooth_rect_filled
from ..scene_surfaces import scene_button, scene_button_width
from ..tooltip import request_item_tooltip
from ..typography import ACTION, CAPTION
from ..widgets import mouse_hovering_rect

if TYPE_CHECKING:
    from ..app.themes import Theme
    from ..app.themes.scheme import Color


Rect = tuple[float, float, float, float]

_HEIGHT = 52.
_PAD = 8.
_PORTRAIT = 15.
_BUTTON = 36.
_GAP = 6.
_RADIUS = 14.
_PLATE = (.071, .075, .086, .94)
_EDGE = (.27, .275, .306, 1.)
_ICON_REPLAY = "material_symbols/restart_alt"


@dataclass(frozen=True)
class DemoBarLabels:
    pause: str
    play: str
    replay: str
    speed: str
    stop: str
    again: str
    try_it: str
    close: str
    finish: str = ""
    hero: str = ""
    # The whole-task replay, offered once the demo ended.
    task: str = ""


class DemoBarState(Enum):
    PLAYING = "playing"
    PAUSED = "paused"
    ENDED = "ended"
    STOPPED = "stopped"


@dataclass(frozen=True)
class DemoBarSpec:
    """``text`` is the caption (or how the demo ended), ``count`` the step counter ("" hides it);
    ``can_again`` and ``can_try`` offer Watch again and Try it yourself once it has ended."""

    text: str
    labels: DemoBarLabels
    state: DemoBarState = DemoBarState.PLAYING
    count: str = ""
    speed: str = "1x"
    avatar: int = 0
    can_again: bool = False
    can_try: bool = False
    note: str = ""
    # The main button's text while the step's change waits for the user (step by step).
    approve: str = ""
    # The portrait opens what the user can do with the hero.
    hero: bool = False
    # Once ended: the whole task (every hero's changes and the user's) can be replayed.
    can_task: bool = False


@dataclass(frozen=True)
class DemoBarFonts:
    title: imgui.Font
    body: imgui.Font


class DemoBarAction(Enum):
    NONE = "none"
    PAUSE = "pause"
    PLAY = "play"
    REPLAY = "replay"
    SPEED = "speed"
    STOP = "stop"
    AGAIN = "again"
    TRY = "try"
    CLOSE = "close"
    APPROVE = "approve"
    FINISH = "finish"
    HERO = "hero"
    TASK = "task"


@dataclass(frozen=True)
class DemoBarResult:
    action: DemoBarAction
    # Screen rectangles of the drawn controls, keyed by action.
    controls: dict[str, Rect]


def _text_size(font: imgui.Font, size: float, text: str) -> tuple[float, float]:
    imgui.push_font(font, size)
    try:
        return tuple(imgui.calc_text_size(text))
    finally:
        imgui.pop_font()


def _buttons(spec: DemoBarSpec, unit: float) -> list[tuple[str, str, float]]:
    """(key, label, width) of the controls right of the caption, left to right."""
    square = _BUTTON * unit
    if spec.state in {DemoBarState.PLAYING, DemoBarState.PAUSED}:
        speed = max(square, scene_button_width(spec.speed, unit=unit, label_size=ACTION.px))
        buttons = []
        if spec.approve:
            buttons.append(("approve", spec.approve, scene_button_width(spec.approve, unit=unit,
                                                                         label_size=ACTION.px)))
        buttons += [("pause" if spec.state is DemoBarState.PLAYING else "play", "", square), ("replay", "", square),
                    ("speed", spec.speed, speed)]
        if spec.labels.finish:
            buttons.append(("finish", spec.labels.finish, scene_button_width(spec.labels.finish, unit=unit,
                                                                             label_size=ACTION.px)))
        return buttons + [("stop", "", square)]
    buttons = []
    if spec.can_again:
        buttons.append(("again", spec.labels.again, scene_button_width(spec.labels.again, unit=unit,
                                                                       label_size=ACTION.px, icon=True)))
    if spec.can_try:
        buttons.append(("try", spec.labels.try_it, scene_button_width(spec.labels.try_it, unit=unit,
                                                                      label_size=ACTION.px)))
    if spec.can_task and spec.labels.task:
        buttons.append(("task", spec.labels.task, scene_button_width(spec.labels.task, unit=unit,
                                                                     label_size=ACTION.px, icon=True)))
    return buttons + [("close", "", square)]


def demo_bar_size(spec: DemoBarSpec, fonts: DemoBarFonts, *, unit: float = 1.) -> tuple[float, float]:
    """The bar's width and height for ``spec``."""
    width = (_PAD + _PORTRAIT * 2 + 10.) * unit if spec.avatar else _PAD * 2 * unit
    width += _text_size(fonts.title, ACTION.px * unit, spec.text)[0] + 12. * unit
    if spec.count:
        width += _text_size(fonts.body, CAPTION.px * unit, spec.count)[0] + 18. * unit + 8. * unit
    buttons = _buttons(spec, unit)
    width += sum(item[2] for item in buttons) + _GAP * unit * (len(buttons) - 1) + _PAD * unit
    return width, _HEIGHT * unit


def draw_demo_bar(ident: str, spec: DemoBarSpec, fonts: DemoBarFonts, size: tuple[float, float], *,
                  unit: float = 1., theme: Theme | None = None) -> DemoBarResult:
    """Draw the bar at the cursor over ``size`` and return the action clicked this frame."""
    theme = get_theme() if theme is None else theme
    palette = theme.palette
    lo = tuple(imgui.get_cursor_screen_pos())
    hi = (lo[0] + size[0], lo[1] + size[1])
    dl = imgui.get_window_draw_list()
    radius = min(_RADIUS * unit, size[1] * .5)
    draw_smooth_rect_filled(dl, (lo[0], lo[1] + 6. * unit), (hi[0], hi[1] + 10. * unit),
                            imgui.get_color_u32((0., 0., 0., .35)), radius, target="surfaces")
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(_PLATE), radius, target="surfaces")
    draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(_EDGE), radius, max(1., unit), target="surfaces")
    middle = (lo[1] + hi[1]) * .5
    left = lo[0] + _PAD * unit
    action = DemoBarAction.NONE
    controls: dict[str, Rect] = {}
    if spec.avatar:
        portrait = _PORTRAIT * unit
        centre = (left + portrait, middle)
        if spec.hero:
            imgui.set_cursor_screen_pos((centre[0] - portrait - 2. * unit, middle - portrait - 2. * unit))
            if imgui.invisible_button(f"{ident}:hero", (portrait * 2 + 4. * unit, portrait * 2 + 4. * unit)):
                action = DemoBarAction.HERO
            hero_lo, hero_hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            controls["hero"] = (hero_lo[0], hero_lo[1], hero_hi[0] - hero_lo[0], hero_hi[1] - hero_lo[1])
            if imgui.is_item_hovered():
                dl.add_circle(centre, portrait + 5. * unit, imgui.get_color_u32((1., 1., 1., .45)), 32, 2. * unit)
                if spec.labels.hero:
                    request_item_tooltip(spec.labels.hero)
        dl.add_circle_filled(centre, portrait + 2. * unit, imgui.get_color_u32(palette.accent), 28)
        dl.add_image_rounded(spec.avatar, (centre[0] - portrait, middle - portrait), (centre[0] + portrait, middle + portrait),
                             (0., 0.), (1., 1.), imgui.get_color_u32((1., 1., 1., 1.)), portrait)
        left += portrait * 2 + 10. * unit
    imgui.push_font(fonts.title, ACTION.px * unit)
    try:
        font_size = imgui.get_font_size()
        text_width, text_height = imgui.calc_text_size(spec.text)
        dl.add_text(fonts.title, font_size, (left, middle - text_height * .5), imgui.get_color_u32(palette.text),
                    spec.text)
    finally:
        imgui.pop_font()
    if spec.note and mouse_hovering_rect(lo, hi):
        request_item_tooltip(spec.note)
    left += text_width + 12. * unit
    if spec.count:
        count_width, count_height = _text_size(fonts.body, CAPTION.px * unit, spec.count)
        pill = (left, middle - 12. * unit)
        tint = palette.accent
        draw_smooth_rect_filled(dl, pill, (left + count_width + 18. * unit, middle + 12. * unit),
                                imgui.get_color_u32((tint[0] * .35 + .07, tint[1] * .35 + .07, tint[2] * .35 + .09, 1.)),
                                12. * unit, target="controls")
        imgui.push_font(fonts.body, CAPTION.px * unit)
        try:
            dl.add_text(fonts.body, imgui.get_font_size(), (left + 9. * unit, middle - count_height * .5),
                        imgui.get_color_u32((.79, .8, 1., 1.)), spec.count)
        finally:
            imgui.pop_font()
        left += count_width + 18. * unit + 8. * unit
    labels = spec.labels
    tips = {"pause": labels.pause, "play": labels.play, "replay": labels.replay, "speed": labels.speed,
            "stop": labels.stop, "close": labels.close}
    glyphs = {"pause": "pause", "play": "play", "stop": "close", "close": "close"}
    square = _BUTTON * unit
    x = hi[0] - _PAD * unit - sum(item[2] for item in _buttons(spec, unit)) - _GAP * unit * (len(_buttons(spec, unit)) - 1)
    imgui.push_font(fonts.title, ACTION.px * unit)
    try:
        for key, label, width in _buttons(spec, unit):
            imgui.set_cursor_screen_pos((x, middle - square * .5))
            clicked = scene_button(f"{ident}:{key}", label, glyph=glyphs.get(key, ""),
                                   icon=_ICON_REPLAY if key in {"replay", "again", "task"} else "",
                                   size=(width, square), unit=unit, kind="tile", primary=key in {"try", "approve"},
                                   label_size=ACTION.px)
            item_lo, item_hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            controls[key] = (item_lo[0], item_lo[1], item_hi[0] - item_lo[0], item_hi[1] - item_lo[1])
            if key in tips and imgui.is_item_hovered():
                request_item_tooltip(tips[key])
            if clicked:
                action = DemoBarAction(key)
            x += width + _GAP * unit
    finally:
        imgui.pop_font()
    imgui.set_cursor_screen_pos(lo)
    imgui.dummy(size)
    return DemoBarResult(action, controls)


__all__ = ["DemoBarAction", "DemoBarFonts", "DemoBarLabels", "DemoBarResult", "DemoBarSpec", "DemoBarState",
           "demo_bar_size", "draw_demo_bar"]
