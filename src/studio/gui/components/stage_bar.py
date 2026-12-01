"""The stage bar: one row per hero while several heroes demonstrate at once, and the whole-task replay.

A dark plate at the bottom of the scene, like the demo's caption bar. Its head names the stage
("Demo · 3 heroes") and holds what applies to everyone: the user's go-ahead while a change waits
for it (step by step, the main action), pause or play, the speed, finish now and stop. Once every
hero is done it reads how many steps were shown and offers the whole-task replay and Close. Each
row is a hero: the portrait ringed in the hero's color, the name in that color, what the hero does
or waits for, and the step counter. A row is one button: clicking it opens what the user can do
with that hero (the owner's menu).

The replay variant (``replay``) plays a finished task back:
- its head holds the previous step, play or pause, the next step, the speed and Close ("Play again"
  once it reached the end);
- under the head, a timeline holds one mark per step in its hero's color: the current one stands
  out, a filtered-out one is dim, and clicking a mark goes to that step;
- one row of pills holds the heroes and the user (portrait, name, steps shown so far): the current
  one is outlined in its color, a filtered-out one is dim, and clicking one shows only that one's steps.

The owner localizes every label, sizes (``stage_bar_size``) and places the bar and owns the demos or
the replay; the bar reports one action per frame.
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
from .demo_bar import DemoBarFonts

if TYPE_CHECKING:
    from ..app.themes import Theme
    from ..app.themes.scheme import Color


Rect = tuple[float, float, float, float]

_HEAD = 48.
_ROW = 38.
_TIMELINE = 22.
_MARK_GAP = 3.
_PILLS = 40.
_PILL_GAP = 8.
# A crew of more than this many heroes shows them as portraits in one row (hover one for what it does), so
# the bar stays short over the scene.
_FULL_ROWS = 4
_FACE = 40.
_FACE_GAP = 6.
_PAD = 8.
_PORTRAIT = 12.
_BUTTON = 36.
_GAP = 6.
_RADIUS = 14.
_NAME = 64.
_TEXT = 300.
_PLATE = (.071, .075, .086, .94)
_EDGE = (.27, .275, .306, 1.)
_WAIT = (1., .85, .6, 1.)
_DONE = (.56, .9, .72, 1.)
_HIDDEN = (.45, .46, .5, 1.)


class StageRowTone(Enum):
    PLAYING = "playing"
    WAITING = "waiting"
    PAUSED = "paused"
    USER = "user"
    DONE = "done"
    # The replay: a hero not acting now, and one whose steps are filtered out.
    IDLE = "idle"
    HIDDEN = "hidden"


@dataclass(frozen=True)
class StageRow:
    """A hero: ``text`` is what it does or waits for, ``count`` its step counter ("" hides it)."""

    key: str
    name: str
    text: str
    count: str = ""
    avatar: int = 0
    color: Color = (.486, .498, .973, 1.)
    tone: StageRowTone = StageRowTone.PLAYING


@dataclass(frozen=True)
class StageMark:
    """One step on the replay's timeline: its hero's color; whether it is the current step or filtered out."""

    color: Color
    current: bool = False
    dim: bool = False


@dataclass(frozen=True)
class StageBarLabels:
    pause: str
    play: str
    speed: str
    finish: str
    stop: str
    close: str
    row: str
    # The whole-task replay offered once the stage is done, and the replay's own controls.
    task: str = ""
    back: str = ""
    forward: str = ""
    again: str = ""


@dataclass(frozen=True)
class StageBarSpec:
    """``approve`` is the main button's text while a change waits for the user; ``ended`` once all are done."""

    title: str
    rows: tuple[StageRow, ...]
    labels: StageBarLabels
    paused: bool = False
    speed: str = "1x"
    approve: str = ""
    ended: bool = False
    replay: bool = False
    marks: tuple[StageMark, ...] = ()

    @property
    def compact(self) -> bool:
        """More heroes than fit as rows: they show as portraits in one row."""
        return not self.replay and len(self.rows) > _FULL_ROWS


class StageBarAction(Enum):
    NONE = "none"
    APPROVE = "approve"
    PAUSE = "pause"
    PLAY = "play"
    SPEED = "speed"
    FINISH = "finish"
    STOP = "stop"
    CLOSE = "close"
    ROW = "row"
    TASK = "task"
    BACK = "back"
    FORWARD = "forward"
    AGAIN = "again"
    SEEK = "seek"


@dataclass(frozen=True)
class StageBarResult:
    action: StageBarAction
    # The row clicked (its key), for ROW.
    row: str
    # Screen rectangles of the drawn controls: "approve", "pause", ..., "row:<key>" and "timeline".
    controls: dict[str, Rect]
    # The timeline mark clicked, for SEEK.
    seek: int = -1


def _text_size(font: imgui.Font, size: float, text: str) -> tuple[float, float]:
    imgui.push_font(font, size)
    try:
        return tuple(imgui.calc_text_size(text))
    finally:
        imgui.pop_font()


def _buttons(spec: StageBarSpec, unit: float) -> list[tuple[str, str, float]]:
    """(key, label, width) of the head's controls, left to right."""
    square = _BUTTON * unit
    labels = spec.labels
    if spec.replay:
        if spec.ended:
            return [("again", labels.again, scene_button_width(labels.again, unit=unit, label_size=ACTION.px)),
                    ("close", "", square)]
        speed = max(square, scene_button_width(spec.speed, unit=unit, label_size=ACTION.px))
        return [("back", "", square), ("play" if spec.paused else "pause", "", square), ("forward", "", square),
                ("speed", spec.speed, speed), ("close", "", square)]
    if spec.ended:
        task = [("task", labels.task, scene_button_width(labels.task, unit=unit, label_size=ACTION.px))] if (
            labels.task) else []
        return task + [("close", "", square)]
    buttons = []
    if spec.approve:
        buttons.append(("approve", spec.approve, scene_button_width(spec.approve, unit=unit, label_size=ACTION.px)))
    speed = max(square, scene_button_width(spec.speed, unit=unit, label_size=ACTION.px))
    buttons += [("play" if spec.paused else "pause", "", square), ("speed", spec.speed, speed),
                ("finish", spec.labels.finish, scene_button_width(spec.labels.finish, unit=unit, label_size=ACTION.px)),
                ("stop", "", square)]
    return buttons


def _fit(font: imgui.Font, size: float, text: str, width: float) -> str:
    """``text`` shortened with an ellipsis to fit ``width``."""
    if _text_size(font, size, text)[0] <= width:
        return text
    while text and _text_size(font, size, text + "…")[0] > width:
        text = text[:-1]
    return text + "…"


def stage_bar_size(spec: StageBarSpec, fonts: DemoBarFonts, *, unit: float = 1.) -> tuple[float, float]:
    """The bar's width and height for ``spec``."""
    buttons = _buttons(spec, unit)
    head = (_PAD * 2 + 4.) * unit + _text_size(fonts.title, ACTION.px * unit, spec.title)[0] + 16. * unit
    head += sum(item[2] for item in buttons) + _GAP * unit * (len(buttons) - 1)
    counts = max((_text_size(fonts.body, CAPTION.px * unit, row.count)[0] for row in spec.rows if row.count), default=0.)
    texts = max((min(_TEXT * unit, _text_size(fonts.title, ACTION.px * unit, row.text)[0]) for row in spec.rows),
                default=0.)
    row = (_PAD * 2 + _PORTRAIT * 2 + 10. + _NAME + 10.) * unit + texts + 12. * unit + counts + 18. * unit
    timeline = _TIMELINE if spec.marks else 0.
    if spec.replay:
        pills = sum(_pill_width(item, fonts, unit) for item in spec.rows) + _PILL_GAP * unit * max(0, len(spec.rows) - 1)
        return max(head, pills + _PAD * 3 * unit), (_HEAD + timeline + _PILLS + _PAD) * unit
    if spec.compact:
        faces = len(spec.rows) * _FACE * unit + _FACE_GAP * unit * (len(spec.rows) - 1)
        return max(head, faces + _PAD * 3 * unit), (_HEAD + timeline + _FACE + _PAD * 1.5) * unit
    return max(head, row), (_HEAD + timeline + _ROW * len(spec.rows) + _PAD) * unit


def _pill_width(row: StageRow, fonts: DemoBarFonts, unit: float) -> float:
    name = _text_size(fonts.title, ACTION.px * unit, row.name)[0]
    count = _text_size(fonts.body, CAPTION.px * unit, row.count)[0] if row.count else 0.
    return (6. + _PORTRAIT * 2 + 8. + 10. + 12.) * unit + name + count + (8. * unit if row.count else 0.)


def _draw_pills(ident: str, rows: tuple[StageRow, ...], fonts: DemoBarFonts, lo: tuple[float, float], unit: float,
                tip: str, theme: Theme) -> tuple[str, dict[str, Rect]]:
    """The replay's heroes and the user in one row; returns the pill clicked ("" for none) and the pills."""
    dl = imgui.get_window_draw_list()
    height = (_PILLS - 8.) * unit
    x, clicked_key, rects = lo[0], "", {}
    for row in rows:
        width = _pill_width(row, fonts, unit)
        imgui.set_cursor_screen_pos((x, lo[1]))
        clicked = imgui.invisible_button(f"{ident}:pill:{row.key}", (width, height))
        hovered = imgui.is_item_hovered()
        hi = (x + width, lo[1] + height)
        fade = .35 if row.tone is StageRowTone.HIDDEN else 1.
        current = row.tone in {StageRowTone.PLAYING, StageRowTone.USER}
        fill = (1., 1., 1., .1 if hovered else .05)
        draw_smooth_rect_filled(dl, (x, lo[1]), hi, imgui.get_color_u32(fill), height * .5, target="controls")
        if current:
            draw_smooth_rect(dl, (x, lo[1]), hi, imgui.get_color_u32(row.color), height * .5, max(1., 1.6 * unit),
                             target="controls")
        if hovered and tip:
            request_item_tooltip(tip)
        middle = lo[1] + height * .5
        portrait = _PORTRAIT * unit * .92
        centre = (x + 6. * unit + portrait, middle)
        color = (row.color[0], row.color[1], row.color[2], row.color[3] * fade)
        dl.add_circle_filled(centre, portrait + 2. * unit, imgui.get_color_u32(color), 28)
        if row.avatar:
            dl.add_image_rounded(row.avatar, (centre[0] - portrait, middle - portrait),
                                 (centre[0] + portrait, middle + portrait), (0., 0.), (1., 1.),
                                 imgui.get_color_u32((1., 1., 1., fade)), portrait)
        left = centre[0] + portrait + 8. * unit
        imgui.push_font(fonts.title, ACTION.px * unit)
        try:
            size = imgui.get_font_size()
            dl.add_text(fonts.title, size, (left, middle - size * .5), imgui.get_color_u32(color), row.name)
            left += imgui.calc_text_size(row.name)[0] + 8. * unit
        finally:
            imgui.pop_font()
        if row.count:
            imgui.push_font(fonts.body, CAPTION.px * unit)
            try:
                size = imgui.get_font_size()
                ink = theme.palette.text_muted if not current else theme.palette.text
                dl.add_text(fonts.body, size, (left, middle - size * .5),
                            imgui.get_color_u32((ink[0], ink[1], ink[2], ink[3] * fade)), row.count)
            finally:
                imgui.pop_font()
        rects["pill:" + row.key] = (x, lo[1], width, height)
        if clicked and not clicked_key:
            clicked_key = row.key
        x += width + _PILL_GAP * unit
    return clicked_key, rects


def _draw_faces(ident: str, rows: tuple[StageRow, ...], fonts: DemoBarFonts, lo: tuple[float, float], unit: float,
                tip: str, theme: Theme) -> tuple[str, dict[str, Rect]]:
    """A large crew's heroes as portraits in one row: the ring shows the hero's color and a tick or a pause mark
    its state; hovering one names the hero and what it does. Returns the portrait clicked and the portraits."""
    dl = imgui.get_window_draw_list()
    size = _FACE * unit
    x, clicked_key, rects = lo[0], "", {}
    for row in rows:
        imgui.set_cursor_screen_pos((x, lo[1]))
        clicked = imgui.invisible_button(f"{ident}:face:{row.key}", (size, size))
        hovered = imgui.is_item_hovered()
        centre = (x + size * .5, lo[1] + size * .5)
        radius = _PORTRAIT * unit * 1.25
        done = row.tone is StageRowTone.DONE
        ring = _DONE if done else row.color
        if hovered:
            dl.add_circle_filled(centre, radius + 6. * unit, imgui.get_color_u32((1., 1., 1., .1)), 32)
            request_item_tooltip(f"{row.name} · {row.text}" + (f" · {row.count}" if row.count else "")
                                 + (f"\n{tip}" if tip else ""))
        dl.add_circle_filled(centre, radius + 2.5 * unit, imgui.get_color_u32(ring), 32)
        if row.avatar:
            dl.add_image_rounded(row.avatar, (centre[0] - radius, centre[1] - radius),
                                 (centre[0] + radius, centre[1] + radius), (0., 0.), (1., 1.),
                                 imgui.get_color_u32((1., 1., 1., .55 if done else 1.)), radius)
        if row.tone in {StageRowTone.WAITING, StageRowTone.PAUSED}:
            dl.add_circle_filled((centre[0] + radius * .8, centre[1] - radius * .8), 5. * unit,
                                 imgui.get_color_u32(_WAIT), 16)
        rects["face:" + row.key] = (x, lo[1], size, size)
        if clicked and not clicked_key:
            clicked_key = row.key
        x += size + _FACE_GAP * unit
    return clicked_key, rects


def _draw_row(ident: str, row: StageRow, fonts: DemoBarFonts, lo: tuple[float, float], width: float, unit: float,
              tip: str, theme: Theme) -> tuple[bool, Rect]:
    dl = imgui.get_window_draw_list()
    height = _ROW * unit
    imgui.set_cursor_screen_pos(lo)
    clicked = imgui.invisible_button(f"{ident}:row:{row.key}", (width, height))
    hovered = imgui.is_item_hovered()
    hi = (lo[0] + width, lo[1] + height)
    if hovered:
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((1., 1., 1., .07)), 8. * unit, target="controls")
        if tip:
            request_item_tooltip(tip)
    middle = lo[1] + height * .5
    left = lo[0] + 6. * unit
    portrait = _PORTRAIT * unit
    centre = (left + portrait, middle)
    fade = .35 if row.tone is StageRowTone.HIDDEN else 1.
    color = (row.color[0], row.color[1], row.color[2], row.color[3] * fade)
    dl.add_circle_filled(centre, portrait + 2. * unit, imgui.get_color_u32(color), 28)
    if row.avatar:
        dl.add_image_rounded(row.avatar, (centre[0] - portrait, middle - portrait), (centre[0] + portrait, middle + portrait),
                             (0., 0.), (1., 1.), imgui.get_color_u32((1., 1., 1., fade)), portrait)
    left += portrait * 2 + 10. * unit
    imgui.push_font(fonts.title, ACTION.px * unit)
    try:
        size = imgui.get_font_size()
        name = _fit(fonts.title, size, row.name, _NAME * unit)
        dl.add_text(fonts.title, size, (left, middle - size * .5), imgui.get_color_u32(color), name)
        left += _NAME * unit + 10. * unit
        count_width = _text_size(fonts.body, CAPTION.px * unit, row.count)[0] + 18. * unit if row.count else 0.
        room = hi[0] - left - count_width - 12. * unit
        ink = {StageRowTone.WAITING: _WAIT, StageRowTone.PAUSED: _WAIT, StageRowTone.DONE: _DONE,
               StageRowTone.IDLE: theme.palette.text_muted, StageRowTone.HIDDEN: _HIDDEN}.get(row.tone, theme.palette.text)
        text = _fit(fonts.title, size, row.text, room)
        dl.add_text(fonts.title, size, (left, middle - size * .5), imgui.get_color_u32(ink), text)
        if row.tone is StageRowTone.USER:
            text_width = imgui.calc_text_size(text)[0]
            dl.add_line((left, middle + size * .55), (left + text_width, middle + size * .55),
                        imgui.get_color_u32((.965, .796, .184, 1.)), 2. * unit)
    finally:
        imgui.pop_font()
    if row.count:
        width_count, height_count = _text_size(fonts.body, CAPTION.px * unit, row.count)
        pill = (hi[0] - 6. * unit - width_count - 18. * unit, middle - 11. * unit)
        tint = row.color
        draw_smooth_rect_filled(dl, pill, (pill[0] + width_count + 18. * unit, middle + 11. * unit),
                                imgui.get_color_u32((tint[0] * .35 + .07, tint[1] * .35 + .07, tint[2] * .35 + .09, 1.)),
                                11. * unit, target="controls")
        imgui.push_font(fonts.body, CAPTION.px * unit)
        try:
            dl.add_text(fonts.body, imgui.get_font_size(), (pill[0] + 9. * unit, middle - height_count * .5),
                        imgui.get_color_u32((.86, .87, 1., 1.)), row.count)
        finally:
            imgui.pop_font()
    return clicked, (lo[0], lo[1], width, height)


def _draw_timeline(ident: str, marks: tuple[StageMark, ...], lo: tuple[float, float], width: float,
                   unit: float) -> tuple[int, Rect]:
    """The replay's steps in a row; returns the mark clicked (-1 for none) and the strip's rectangle."""
    dl = imgui.get_window_draw_list()
    height = _TIMELINE * unit
    imgui.set_cursor_screen_pos(lo)
    clicked = imgui.invisible_button(f"{ident}:timeline", (width, height))
    count = len(marks)
    gap = _MARK_GAP * unit
    slot = (width - gap * (count - 1)) / count if count else width
    middle = lo[1] + height * .5
    for index, mark in enumerate(marks):
        left = lo[0] + index * (slot + gap)
        half = (5. if mark.current else 3.) * unit
        alpha = .3 if mark.dim else (1. if mark.current else .75)
        color = imgui.get_color_u32((mark.color[0], mark.color[1], mark.color[2], alpha))
        draw_smooth_rect_filled(dl, (left, middle - half), (left + max(slot, 1.), middle + half), color, half,
                                target="controls")
        if mark.current:
            draw_smooth_rect(dl, (left - 1. * unit, middle - half - 1. * unit),
                             (left + max(slot, 1.) + 1. * unit, middle + half + 1. * unit),
                             imgui.get_color_u32((1., 1., 1., .9)), half + unit, max(1., 1.4 * unit), target="controls")
    seek = -1
    if clicked and count:
        x = imgui.get_mouse_pos()[0] - lo[0]
        seek = max(0, min(count - 1, int(x // (slot + gap))))
    return seek, (lo[0], lo[1], width, height)


def draw_stage_bar(ident: str, spec: StageBarSpec, fonts: DemoBarFonts, size: tuple[float, float], *,
                   unit: float = 1., theme: Theme | None = None) -> StageBarResult:
    """Draw the bar at the cursor over ``size`` and return the action clicked this frame."""
    theme = get_theme() if theme is None else theme
    palette = theme.palette
    lo = tuple(imgui.get_cursor_screen_pos())
    hi = (lo[0] + size[0], lo[1] + size[1])
    dl = imgui.get_window_draw_list()
    radius = _RADIUS * unit
    draw_smooth_rect_filled(dl, (lo[0], lo[1] + 6. * unit), (hi[0], hi[1] + 10. * unit),
                            imgui.get_color_u32((0., 0., 0., .35)), radius, target="surfaces")
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(_PLATE), radius, target="surfaces")
    draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(_EDGE), radius, max(1., unit), target="surfaces")
    middle = lo[1] + _HEAD * unit * .5
    imgui.push_font(fonts.title, ACTION.px * unit)
    try:
        text_height = imgui.calc_text_size(spec.title)[1]
        dl.add_text(fonts.title, imgui.get_font_size(), (lo[0] + (_PAD + 4.) * unit, middle - text_height * .5),
                    imgui.get_color_u32(palette.text), spec.title)
    finally:
        imgui.pop_font()
    action, row_key = StageBarAction.NONE, ""
    controls: dict[str, Rect] = {}
    labels = spec.labels
    tips = {"pause": labels.pause, "play": labels.play, "speed": labels.speed, "stop": labels.stop,
            "close": labels.close, "back": labels.back, "forward": labels.forward}
    glyphs = {"pause": "pause", "play": "play", "stop": "close", "close": "close", "back": "step_back",
              "forward": "step_forward", "again": "refresh", "task": "refresh"}
    square = _BUTTON * unit
    buttons = _buttons(spec, unit)
    x = hi[0] - _PAD * unit - sum(item[2] for item in buttons) - _GAP * unit * (len(buttons) - 1)
    imgui.push_font(fonts.title, ACTION.px * unit)
    try:
        for key, label, width in buttons:
            imgui.set_cursor_screen_pos((x, middle - square * .5))
            clicked = scene_button(f"{ident}:{key}", label, glyph=glyphs.get(key, "") if not label else "",
                                   size=(width, square), unit=unit, kind="tile",
                                   primary=key in {"approve", "again"}, label_size=ACTION.px)
            item_lo, item_hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            controls[key] = (item_lo[0], item_lo[1], item_hi[0] - item_lo[0], item_hi[1] - item_lo[1])
            if key in tips and imgui.is_item_hovered():
                request_item_tooltip(tips[key])
            if clicked:
                action = StageBarAction(key)
            x += width + _GAP * unit
    finally:
        imgui.pop_font()
    top = lo[1] + _HEAD * unit
    seek = -1
    if spec.marks:
        seek, strip = _draw_timeline(ident, spec.marks, (lo[0] + _PAD * unit * 1.5, top), size[0] - _PAD * unit * 3.,
                                     unit)
        controls["timeline"] = strip
        if seek >= 0 and action is StageBarAction.NONE:
            action = StageBarAction.SEEK
        top += _TIMELINE * unit
    if spec.replay:
        clicked_key, pills = _draw_pills(ident, spec.rows, fonts, (lo[0] + _PAD * unit * 1.5, top + 2. * unit), unit,
                                         labels.row, theme)
        controls.update(pills)
        if clicked_key and action is StageBarAction.NONE:
            action, row_key = StageBarAction.ROW, clicked_key
    if spec.compact:
        clicked_key, faces = _draw_faces(ident, spec.rows, fonts, (lo[0] + _PAD * unit * 1.5, top), unit,
                                         labels.row, theme)
        controls.update(faces)
        if clicked_key and action is StageBarAction.NONE:
            action, row_key = StageBarAction.ROW, clicked_key
    for row in spec.rows if not spec.replay and not spec.compact else ():
        clicked, rect = _draw_row(ident, row, fonts, (lo[0] + _PAD * unit * .5, top), size[0] - _PAD * unit, unit,
                                  labels.row, theme)
        controls["row:" + row.key] = rect
        if clicked and action is StageBarAction.NONE:
            action, row_key = StageBarAction.ROW, row.key
        top += _ROW * unit
    imgui.set_cursor_screen_pos(lo)
    imgui.dummy(size)
    return StageBarResult(action, row_key, controls, seek)


__all__ = ["StageBarAction", "StageBarLabels", "StageBarResult", "StageBarSpec", "StageMark", "StageRow",
           "StageRowTone", "draw_stage_bar", "stage_bar_size"]
