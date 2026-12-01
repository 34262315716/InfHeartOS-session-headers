"""The guide card: who points, where, what to do there, and the user's answers.

A dark Studio surface with the active focus frame, like a conversation input
the user is typing in. The header names the hero, the guide and the step
("2 / 3"), collapses the card and closes the guide; the body holds the step's title, its
sentence, an optional status line (waiting for the user, the Agent doing the
step, done, not done), an optional note with one link and the step bar; the
footer offers Previous, Replay, Do it for me (when offered and the step is
neither done nor being done) and Next, Done or Got it. A done step frames the
card in the success color. The owner localizes every label, sizes and places
the card (``guide_card_height``) and owns the guide; the card reports one
action per frame and never requests keyboard focus.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from slimgui import imgui

from .focus_frame import draw_focus_frame
from ..app.themes.manager import get_theme
from ..paint import draw_smooth_rect_filled
from ..scene_surfaces import scene_button, scene_button_width
from ..tooltip import request_item_tooltip
from ..typography import ACTION, BODY, CAPTION
from ..widgets import mouse_hovering_rect

if TYPE_CHECKING:
    from ..app.themes import Theme
    from ..app.themes.scheme import Color


Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class GuideCardLabels:
    kind: str
    previous: str
    replay: str
    help: str
    next: str
    done: str
    got_it: str
    collapse: str
    close: str


class GuideCardTone(Enum):
    """How the status line reads: waiting for the user, the Agent doing the step, done or not done."""

    NONE = "none"
    WAITING = "waiting"
    WORKING = "working"
    DONE = "done"
    MISSED = "missed"


@dataclass(frozen=True)
class GuideCardSpec:
    """One step of a guide; ``index`` is zero-based and ``meta_action`` a link after ``meta``."""

    actor: str
    title: str
    message: str
    index: int
    count: int
    labels: GuideCardLabels
    offer_help: bool = False
    meta: str = ""
    meta_action: str = ""
    avatar: int = 0
    status: str = ""
    tone: GuideCardTone = GuideCardTone.NONE


@dataclass(frozen=True)
class GuideCardFonts:
    title: imgui.Font
    body: imgui.Font


class GuideCardAction(Enum):
    NONE = "none"
    PREVIOUS = "previous"
    REPLAY = "replay"
    HELP = "help"
    NEXT = "next"
    COLLAPSE = "collapse"
    CLOSE = "close"
    STEP = "step"
    META = "meta"


@dataclass(frozen=True)
class GuideCardResult:
    action: GuideCardAction
    # The step a click on the step bar chose (zero-based), else -1.
    step: int
    # Screen rectangles of the drawn controls, keyed by action ("step:2" for the bar).
    controls: dict[str, Rect]


# Design sizes in 1x units.
_HEADER = 48.
_PAD_X = 16.
_PAD_TOP = 12.
_GAP = 4.
_DOT = (24., 6.)
_BUTTON = 38.
_FOOTER_PAD = 12.
_RADIUS = 14.
_ICON_BACK = "material_symbols/arrow_back"
_ICON_REPLAY = "material_symbols/restart_alt"
_ICON_HELP = "material_symbols/auto_awesome"
_STATUS_LEAD = 18.


def _text_size(font: imgui.Font, size: float, text: str, wrap: float = -1.) -> tuple[float, float]:
    imgui.push_font(font, size)
    try:
        return tuple(imgui.calc_text_size(text, wrap_width=wrap))
    finally:
        imgui.pop_font()


def _primary_label(spec: GuideCardSpec) -> str:
    labels = spec.labels
    return labels.got_it if spec.count <= 1 else labels.done if spec.index >= spec.count - 1 else labels.next


def guide_card_height(spec: GuideCardSpec, width: float, fonts: GuideCardFonts, *, unit: float = 1.) -> float:
    """The card height that fits ``spec`` at ``width``."""
    text_width = max(1., width - _PAD_X * 2 * unit)
    height = (_HEADER + 1. + _PAD_TOP) * unit
    height += _text_size(fonts.title, BODY.px * unit, spec.title, text_width)[1] + _GAP * unit
    height += _text_size(fonts.body, BODY.px * unit, spec.message, text_width)[1]
    if spec.status:
        height += 8. * unit + _status_height(spec, text_width, fonts, unit)
    if spec.meta:
        height += 8. * unit + _text_size(fonts.body, CAPTION.px * unit, spec.meta + "  " + spec.meta_action, text_width)[1]
    if spec.count > 1:
        height += (12. + _DOT[1]) * unit
    return height + (_GAP + _FOOTER_PAD * 2 + _BUTTON) * unit


def _status_height(spec: GuideCardSpec, text_width: float, fonts: GuideCardFonts, unit: float) -> float:
    wrap = max(1., text_width - _STATUS_LEAD * unit)
    return max(_text_size(fonts.title, ACTION.px * unit, spec.status, wrap)[1], 18. * unit)


def _helps(spec: GuideCardSpec) -> bool:
    return spec.offer_help and spec.tone not in {GuideCardTone.WORKING, GuideCardTone.DONE}


def _mix(first: Color, second: Color, weight: float) -> Color:
    return tuple(a + (b - a) * weight for a, b in zip(first[:3], second[:3])) + (1.,)


def _text(dl: imgui.DrawList, font: imgui.Font, size: float, position: tuple[float, float], color: Color, text: str,
          wrap: float = 0.) -> tuple[float, float]:
    imgui.push_font(font, size)
    try:
        font_size = imgui.get_font_size()
        measured = tuple(imgui.calc_text_size(text, wrap_width=wrap if wrap > 0 else -1.))
        dl.add_text(font, font_size, position, imgui.get_color_u32(color), text, wrap)
        return measured
    finally:
        imgui.pop_font()


def draw_guide_card(ident: str, spec: GuideCardSpec, fonts: GuideCardFonts, size: tuple[float, float], *,
                    unit: float = 1., theme: Theme | None = None) -> GuideCardResult:
    """Draw the card at the cursor over ``size`` and return the action clicked this frame."""
    theme = get_theme() if theme is None else theme
    palette = theme.palette
    lo = tuple(imgui.get_cursor_screen_pos())
    hi = (lo[0] + size[0], lo[1] + size[1])
    dl = imgui.get_window_draw_list()
    radius = min(_RADIUS * unit, size[1] * .5)
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(palette.surface), radius, target="surfaces")
    draw_focus_frame(dl, lo, hi, radius=radius, unit=unit, theme=theme,
                     color=palette.success if spec.tone is GuideCardTone.DONE else None)
    action, step = GuideCardAction.NONE, -1
    controls: dict[str, Rect] = {}

    def record(key: str) -> None:
        item_lo, item_hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        controls[key] = (item_lo[0], item_lo[1], item_hi[0] - item_lo[0], item_hi[1] - item_lo[1])

    # Header: portrait, who points, the step counter, collapse and close.
    x, y = lo[0], lo[1]
    middle = y + _HEADER * unit * .5
    left = x + 14. * unit
    if spec.avatar:
        portrait = 14. * unit
        dl.add_circle_filled((left + portrait, middle), portrait + 1.5 * unit, imgui.get_color_u32(palette.accent), 28)
        dl.add_image_rounded(spec.avatar, (left, middle - portrait), (left + portrait * 2, middle + portrait), (0., 0.),
                             (1., 1.), imgui.get_color_u32((1., 1., 1., 1.)), portrait)
        left += portrait * 2 + 10. * unit
    button = 32. * unit
    right = hi[0] - 8. * unit
    imgui.push_font(fonts.title, ACTION.px * unit)
    try:
        # Close ends the guide (the conversation can show it again); collapse keeps it as a pill.
        for key, glyph, label, answer in (("close", "close", spec.labels.close, GuideCardAction.CLOSE),
                                          ("collapse", "chevron_down", spec.labels.collapse, GuideCardAction.COLLAPSE)):
            right -= button
            imgui.set_cursor_screen_pos((right, middle - button * .5))
            if scene_button(ident + ":" + key, "", glyph=glyph, size=(button, button), unit=unit, kind="tile"):
                action = answer
            record(key)
            if imgui.is_item_hovered():
                request_item_tooltip(label)
            right -= 4. * unit
    finally:
        imgui.pop_font()
    right -= 4. * unit
    if spec.count > 1:
        counter = f"{min(spec.index + 1, spec.count)} / {spec.count}"
        counter_width = _text_size(fonts.title, CAPTION.px * unit, counter)[0] + 18. * unit
        pill_lo = (right - counter_width, middle - 12. * unit)
        draw_smooth_rect_filled(dl, pill_lo, (right, middle + 12. * unit),
                                imgui.get_color_u32(_mix(palette.surface, palette.accent, .25)), 12. * unit,
                                target="controls")
        height = _text_size(fonts.title, CAPTION.px * unit, counter)[1]
        _text(dl, fonts.title, CAPTION.px * unit, (pill_lo[0] + 9. * unit, middle - height * .5),
              _mix(palette.accent, (1., 1., 1., 1.), .55), counter)
        right = pill_lo[0] - 8. * unit
    dl.push_clip_rect((left, y), (max(left, right), y + _HEADER * unit), True)
    try:
        name_height = _text_size(fonts.title, ACTION.px * unit, spec.actor)[1]
        name_width = _text(dl, fonts.title, ACTION.px * unit, (left, middle - name_height * .5), palette.text,
                           spec.actor)[0]
        kind_height = _text_size(fonts.body, CAPTION.px * unit, spec.labels.kind)[1]
        _text(dl, fonts.body, CAPTION.px * unit, (left + name_width + 6. * unit, middle - kind_height * .5),
              palette.text_muted, "· " + spec.labels.kind)
    finally:
        dl.pop_clip_rect()
    divider = y + _HEADER * unit
    dl.add_line((lo[0] + unit, divider), (hi[0] - unit, divider), imgui.get_color_u32(palette.border), unit)

    # Body: title, sentence, note and the step bar.
    text_left = lo[0] + _PAD_X * unit
    text_width = max(1., size[0] - _PAD_X * 2 * unit)
    top = divider + _PAD_TOP * unit
    top += _text(dl, fonts.title, BODY.px * unit, (text_left, top), palette.text, spec.title, text_width)[1] + _GAP * unit
    top += _text(dl, fonts.body, BODY.px * unit, (text_left, top), _mix(palette.text, palette.surface, .1),
                 spec.message, text_width)[1]
    if spec.status:
        top += 8. * unit
        row = _status_height(spec, text_width, fonts, unit)
        tone = {GuideCardTone.DONE: palette.success, GuideCardTone.MISSED: palette.warning}.get(
            spec.tone, _mix(palette.accent, (1., 1., 1., 1.), .45))
        centre = (text_left + 5. * unit, top + min(row, 22. * unit) * .5)
        if spec.tone is GuideCardTone.WORKING:
            start = imgui.get_time() * 5.
            dl.path_arc_to(centre, 5. * unit, start, start + 4.2, 16)
            dl.path_stroke(imgui.get_color_u32(tone), 0, 1.8 * unit)
        else:
            dl.add_circle_filled(centre, 7. * unit, imgui.get_color_u32((*tone[:3], .22)), 20)
            dl.add_circle_filled(centre, 4. * unit, imgui.get_color_u32(tone), 16)
        # What the step waits for is an instruction: bold, at the size of the answers below.
        _text(dl, fonts.title, ACTION.px * unit, (text_left + _STATUS_LEAD * unit, top), tone, spec.status,
              max(1., text_width - _STATUS_LEAD * unit))
        top += row
    if spec.meta:
        top += 8. * unit
        note = spec.meta + ("  " if spec.meta_action else "")
        note_width, note_height = _text(dl, fonts.body, CAPTION.px * unit, (text_left, top), palette.text_muted, note)
        if spec.meta_action:
            link_lo = (text_left + note_width, top)
            imgui.set_cursor_screen_pos(link_lo)
            link_width, link_height = _text_size(fonts.body, CAPTION.px * unit, spec.meta_action)
            clicked = imgui.invisible_button(ident + ":meta", (max(1., link_width), max(1., link_height)))
            hovered = imgui.is_item_hovered()
            record("meta")
            link = palette.text if hovered else palette.accent_hovered
            _text(dl, fonts.body, CAPTION.px * unit, link_lo, link, spec.meta_action)
            dl.add_line((link_lo[0], link_lo[1] + link_height), (link_lo[0] + link_width, link_lo[1] + link_height),
                        imgui.get_color_u32((*link[:3], .6)), unit)
            if clicked:
                action = GuideCardAction.META
        top += note_height
    if spec.count > 1:
        top += 12. * unit
        bar_width, bar_height = _DOT[0] * unit, _DOT[1] * unit
        for index in range(spec.count):
            bar_lo = (text_left + index * (bar_width + 6. * unit), top)
            imgui.set_cursor_screen_pos((bar_lo[0], bar_lo[1] - 4. * unit))
            if imgui.invisible_button(f"{ident}:step:{index}", (bar_width, bar_height + 8. * unit)):
                action, step = GuideCardAction.STEP, index
            record(f"step:{index}")
            fill = (palette.accent if index == spec.index else _mix(palette.accent, palette.surface, .4)
                    if index < spec.index else palette.border)
            if mouse_hovering_rect((bar_lo[0], bar_lo[1] - 4. * unit),
                                   (bar_lo[0] + bar_width, bar_lo[1] + bar_height + 4. * unit)) and index != spec.index:
                fill = _mix(fill, palette.text, .25)
            draw_smooth_rect_filled(dl, bar_lo, (bar_lo[0] + bar_width, bar_lo[1] + bar_height),
                                    imgui.get_color_u32(fill), bar_height * .5, target="controls")

    # Footer: Previous and Replay on the left, Do it for me and the main action on the right.
    row = hi[1] - (_FOOTER_PAD + _BUTTON) * unit
    height = _BUTTON * unit
    gap = 8. * unit
    imgui.push_font(fonts.title, ACTION.px * unit)
    try:
        primary = _primary_label(spec)
        forward = spec.count > 1 and spec.index < spec.count - 1
        primary_width = scene_button_width(primary, unit=unit, label_size=ACTION.px) + (20. * unit if forward else 0.)
        helps = _helps(spec)
        help_width = (scene_button_width(spec.labels.help, unit=unit, label_size=ACTION.px, icon=True)
                      if helps else 0.)
        previous_width = (scene_button_width(spec.labels.previous, unit=unit, label_size=ACTION.px, icon=True)
                          if spec.index > 0 else 0.)
        room = size[0] - _FOOTER_PAD * 2 * unit - height - primary_width - (help_width + gap if help_width else 0.) - gap
        if previous_width and previous_width + gap > room:
            # A narrow card keeps Previous as its arrow; the answers on the right keep their words.
            previous_width = height
        cursor = lo[0] + _FOOTER_PAD * unit
        if spec.index > 0:
            imgui.set_cursor_screen_pos((cursor, row))
            label = spec.labels.previous if previous_width > height else ""
            if scene_button(ident + ":previous", label, icon=_ICON_BACK, size=(previous_width, height), unit=unit,
                            kind="tile", label_size=ACTION.px):
                action = GuideCardAction.PREVIOUS
            record("previous")
            if not label and imgui.is_item_hovered():
                request_item_tooltip(spec.labels.previous)
            cursor += previous_width + gap
        imgui.set_cursor_screen_pos((cursor, row))
        if scene_button(ident + ":replay", "", icon=_ICON_REPLAY, size=(height, height), unit=unit, kind="tile"):
            action = GuideCardAction.REPLAY
        record("replay")
        if imgui.is_item_hovered():
            request_item_tooltip(spec.labels.replay)
        right = hi[0] - _FOOTER_PAD * unit
        imgui.set_cursor_screen_pos((right - primary_width, row))
        if scene_button(ident + ":next", primary, symbol="forward" if forward else "", size=(primary_width, height),
                        unit=unit, primary=True, kind="tile", label_size=ACTION.px):
            action = GuideCardAction.NEXT
        record("next")
        right -= primary_width + gap
        if helps:
            imgui.set_cursor_screen_pos((right - help_width, row))
            if scene_button(ident + ":help", spec.labels.help, icon=_ICON_HELP, size=(help_width, height), unit=unit,
                            kind="tile", label_size=ACTION.px):
                action = GuideCardAction.HELP
            record("help")
    finally:
        imgui.pop_font()
    # Reserve the card in the owner's layout without changing its cursor flow.
    imgui.set_cursor_screen_pos(lo)
    imgui.dummy(size)
    return GuideCardResult(action, step, controls)


__all__ = ["GuideCardAction", "GuideCardFonts", "GuideCardLabels", "GuideCardResult", "GuideCardSpec",
           "GuideCardTone", "draw_guide_card", "guide_card_height"]
