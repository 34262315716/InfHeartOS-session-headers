"""Data-only part detail panel: one marker's crop, what the AI saw, other ranges and its actions.

The detail owner builds a spec from the marker and applies the reported
action; the gallery calls the same renderer with demo specs. Sizes are design
pixels (multiplied by ``unit``): the name reads at 18 px, body text and
buttons at 16 px and notes at 14-15 px at the 0.5 design scale.

The preview shows the part itself, with a minimap of where it is on the
object; "Whole" shows the whole picture zoomed around it. The title bar
moves the panel: the renderer reports the drag and the owner places the window.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import hypot
from typing import TYPE_CHECKING

from slimgui import imgui

from ....i18n import _T
from ..app.style_scopes import push_text_input
from ..control_glyphs import draw_control_glyph
from ..paint import draw_smooth_rect, draw_smooth_rect_filled
from ..scene_surfaces import (control_icon_button, draw_framed_surface, draw_scene_icon, scene_button,
                              scene_button_width, scene_label, scene_label_width, surface_visuals)
from ..tooltip import request_item_tooltip
from ..widgets import mouse_hovering_rect
from .discovery_panel import draw_pill_button, draw_tag, draw_text_button, kind_color, text_line, wrap_text
from .floating_panel import PanelMenuItem, PanelThumb, cover_uv, draw_panel_menu
from .loading_spinner import draw_loading_spinner

if TYPE_CHECKING:
    from ..app.themes import Theme


Point = tuple[float, float]
Rect = tuple[Point, Point]

PANEL_WIDTH = 440.0
# The preview's height, and the least it shrinks to when the canvas is short.
HERO_HEIGHT = 248.0
HERO_MIN_HEIGHT = 150.0
# Moving the pointer this far on the title bar starts a drag rather than a click.
_DRAG_START = 3.0
_PAD = 14.0
_GAP = 12.0
_HEADER = 54.0
_HEADER_BUTTON = 34.0
_CHIP = 26.0
_BANNER = 40.0
_HERO_TOOL = 32.0
_SEGMENT = 30.0
_MINI = (72.0, 96.0)
_ALT = 32.0
_TILE_THUMB = 62.0
_TILE = 116.0
_MATERIAL = 52.0
_FOOTER = 42.0
_NAME_SIZE = 18.0
_BODY_SIZE = 16.0
_NOTE_SIZE = 15.0
_SMALL_SIZE = 14.0
_TAG_SIZE = 13.0
_DESCRIPTION_LINES = 3
_MENU_POPUP = "##FocusDetailMenu"
_BACKDROP = (0.02, 0.02, 0.03, 1.0)
_SCRIM = (0.0, 0.0, 0.0, .62)
_ON_IMAGE = (0.0, 0.0, 0.0, .66)
_WHITE = (1.0, 1.0, 1.0, 1.0)


class FocusDetailPhase(Enum):
    READY = "ready"
    PREPARING = "preparing"
    RECOGNIZING = "recognizing"
    FAILED = "failed"


@dataclass(frozen=True)
class FocusDetailRange:
    """A part the AI found here: the marker's own (``current``) or another it can switch to or add."""
    key: str
    title: str
    kind: str = "part"
    kind_label: str = ""
    thumb: PanelThumb | None = None
    current: bool = False


@dataclass(frozen=True)
class FocusDetailSpec:
    """Localized dynamic text and pictures of one marker; constant labels are translated by the renderer.

    ``region`` is the part's rectangle in the whole picture (normalized, top
    left origin); ``view`` is "part" or "whole".
    """
    number: int
    name: str
    phase: FocusDetailPhase = FocusDetailPhase.READY
    reason: str = ""
    kind: str = "part"
    kind_label: str = ""
    description: str = ""
    alternatives: tuple[str, ...] = ()
    crop: PanelThumb | None = None
    whole: PanelThumb | None = None
    region: tuple[float, float, float, float] | None = None
    view: str = "part"
    ranges: tuple[FocusDetailRange, ...] = ()
    material: str = ""
    material_analyzable: bool = False
    in_chat: bool = False
    chat_enabled: bool = True
    reference_enabled: bool = True
    locate_enabled: bool = True
    renamable: bool = True
    ranges_enabled: bool = True
    menu: tuple[PanelMenuItem, ...] = ()


@dataclass
class FocusDetailState:
    """Per-panel interaction state the owner keeps between frames."""
    renaming: bool = False
    rename_text: str = ""
    rename_focus: bool = False
    # Where the title bar was pressed, and whether that press has become a drag.
    drag_press: Point | None = None
    dragging: bool = False


@dataclass
class FocusDetailResult:
    """``action`` names what was clicked; ``key`` the menu item, view or range, ``text`` a name.

    While the title bar is dragged, ``drag_delta`` is the pointer's travel since
    the press; ``drag_released`` marks the frame the drag ends.
    """
    action: str = ""
    key: str = ""
    text: str = ""
    dragging: bool = False
    drag_released: bool = False
    drag_delta: Point = (0.0, 0.0)
    rects: dict[str, Rect] = field(default_factory=dict)


def _body_width(width: float, unit: float) -> float:
    return max(1.0, width - 2 * _PAD * unit)


def _description(spec: FocusDetailSpec) -> str:
    if spec.description:
        return spec.description
    if spec.phase is FocusDetailPhase.RECOGNIZING:
        return _T("AI is looking at this part…")
    if spec.phase is FocusDetailPhase.PREPARING:
        return _T("Preparing the marker")
    return _T("No description from the AI yet")


def _description_lines(spec: FocusDetailSpec, body: float, unit: float) -> tuple[str, ...]:
    return wrap_text(_description(spec), body, _BODY_SIZE, unit, _DESCRIPTION_LINES) or ("",)


def _shows_alternatives(spec: FocusDetailSpec) -> bool:
    return bool(spec.alternatives and spec.renamable and spec.phase is not FocusDetailPhase.RECOGNIZING)


def _ai_height(spec: FocusDetailSpec, body: float, unit: float) -> float:
    height = text_line(_SMALL_SIZE, unit) + 4 * unit + len(_description_lines(spec, body, unit)) * text_line(
        _BODY_SIZE, unit)
    if _shows_alternatives(spec):
        height += (8 + _ALT) * unit
    return height


def _ranges_height(unit: float) -> float:
    return text_line(_SMALL_SIZE, unit) + 6 * unit + _TILE * unit


def focus_detail_panel_height(spec: FocusDetailSpec, width: float, *, unit: float = 1.0,
                              hero: float = HERO_HEIGHT) -> float:
    """The panel's whole height at ``width`` with a preview ``hero`` design pixels tall."""
    body = _body_width(width, unit)
    height = (_HEADER + hero + _GAP) * unit
    if spec.phase is FocusDetailPhase.FAILED:
        height += (_BANNER + _GAP) * unit
    height += _ai_height(spec, body, unit) + _GAP * unit
    if spec.ranges:
        height += _ranges_height(unit) + _GAP * unit
    if spec.material:
        height += (_MATERIAL + _GAP) * unit
    return height + (_FOOTER + _PAD) * unit


def _fit(aspect: float, width: float, height: float) -> tuple[float, float]:
    """The largest size of ``aspect`` (width / height) inside ``width`` × ``height``."""
    aspect = max(aspect, 1e-6)
    return (width, width / aspect) if width / aspect <= height else (height * aspect, height)


class _Painter:
    """Draws one frame of the panel at the window cursor and records the reported action."""

    def __init__(self, ident: str, spec: FocusDetailSpec, state: FocusDetailState, width: float, height: float,
                 unit: float, hero: float, theme: Theme | None) -> None:
        self.ident, self.spec, self.state = ident, spec, state
        self.width, self.height, self.unit, self.hero_height = width, height, unit, hero
        self.theme = theme
        self.visuals = surface_visuals(theme)
        self.result = FocusDetailResult()
        self.dl = imgui.get_window_draw_list()
        self.origin = tuple(imgui.get_cursor_screen_pos())
        self.x = self.origin[0] + _PAD * unit
        self.body = _body_width(width, unit)

    def act(self, action: str, key: str = "", text: str = "") -> None:
        if not self.result.action:
            self.result.action, self.result.key, self.result.text = action, key, text

    def record(self, key: str) -> None:
        self.result.rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    def label(self, lo: Point, hi: Point, text: str, *, size: float, color: tuple | None = None,
              align: tuple[float, float] = (0.0, .5)) -> None:
        scene_label(self.dl, lo, hi, text, unit=self.unit, size=size, color=color or self.visuals["text"], align=align)

    def lines(self, y: float, lines: tuple[str, ...], *, size: float, color: tuple | None = None) -> float:
        step = text_line(size, self.unit)
        for index, line in enumerate(lines):
            top = y + index * step
            self.label((self.x, top), (self.x + self.body, top + step), line, size=size, color=color)
        return y + len(lines) * step

    def draw(self) -> FocusDetailResult:
        unit, spec, origin = self.unit, self.spec, self.origin
        hi = (origin[0] + self.width, origin[1] + self.height)
        rounding = 14 * unit
        draw_framed_surface(self.dl, origin, hi, theme=self.theme, unit=unit, rounding=rounding)
        y = self.header(origin[1])
        if self.state.dragging:
            draw_smooth_rect(self.dl, origin, hi, imgui.get_color_u32((*self.visuals["accent"][:3], .67)), rounding,
                             2 * unit, target="surfaces")
        if spec.phase is FocusDetailPhase.FAILED:
            y = self.banner(y) + _GAP * unit
        y = self.hero(y) + _GAP * unit
        y = self.ai(y) + _GAP * unit
        if spec.ranges:
            y = self.ranges(y) + _GAP * unit
        if spec.material:
            y = self.material(y) + _GAP * unit
        self.footer(y)
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((self.width, self.height))
        return self.result

    # ------------------------------------------------------------------ header

    def header(self, top: float) -> float:
        """Grip, number and name (click to rename), the state, then ⋯ and close; the rest drags."""
        unit, visuals, spec = self.unit, self.visuals, self.spec
        height = _HEADER * unit
        left, middle = self.origin[0], top + height * .5
        button = _HEADER_BUTTON * unit
        button_top = top + (height - button) * .5
        right = left + self.width - 10 * unit
        imgui.set_cursor_screen_pos((right - button, button_top))
        if control_icon_button(self.ident + ":close", "close", size=button, unit=unit):
            self.act("close")
        self.record("close")
        right -= button + 4 * unit
        if spec.menu:
            imgui.set_cursor_screen_pos((right - button, button_top))
            open_menu = imgui.is_popup_open(_MENU_POPUP)
            if control_icon_button(self.ident + ":menu", "more", size=button, unit=unit, selected=open_menu):
                imgui.open_popup(_MENU_POPUP)
            self.record("menu")
            if imgui.is_item_hovered():
                request_item_tooltip(_T("More options"))
            right -= button + 4 * unit
            chosen = draw_panel_menu(_MENU_POPUP, spec.menu, self.result.rects["menu"], unit, self.result.rects,
                                     "menu")
            if chosen:
                self.act("menu", chosen)
        right = self.state_chip(right, middle) - 8 * unit
        name_x = left + 28 * unit
        if spec.number:
            name_x += draw_tag(self.dl, name_x, middle, "#" + str(spec.number), visuals["accent"], unit,
                               size=_TAG_SIZE) + 8 * unit
        lit = self.drag_item("grip", (left, top), (name_x - left, height))
        if self.state.renaming:
            self.rename_field(name_x, middle - 16 * unit, right)
            name_end = right
        else:
            name_width = min(scene_label_width(spec.name, unit=unit, size=_NAME_SIZE) + 8 * unit,
                             max(1.0, right - name_x))
            imgui.set_cursor_screen_pos((name_x - 4 * unit, middle - 16 * unit))
            clicked = imgui.invisible_button(self.ident + ":name", (name_width, 32 * unit))
            self.record("name")
            hovered = imgui.is_item_hovered()
            if spec.renamable and hovered:
                draw_smooth_rect_filled(self.dl, tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()),
                                        imgui.get_color_u32(visuals["hovered"]), 6 * unit, target="controls")
                request_item_tooltip(_T("Click to rename"))
            self.label((name_x, middle - 16 * unit), (name_x + name_width - 8 * unit + 1, middle + 16 * unit),
                       spec.name, size=_NAME_SIZE)
            if clicked and spec.renamable:
                self.state.renaming, self.state.rename_text, self.state.rename_focus = True, spec.name, True
            name_end = name_x - 4 * unit + name_width
        lit = self.drag_item("bar", (name_end, top), (right - name_end, height)) or lit
        draw_control_glyph(self.dl, "drag", (left + 8 * unit, middle - 11 * unit), (left + 22 * unit, middle + 11 * unit),
                           visuals["text"] if lit else visuals["muted"], icon_size=20 * unit)
        return top + height

    def drag_item(self, key: str, lo: Point, size: Point) -> bool:
        """Part of the title bar that moves the panel; the owner applies the reported travel.

        Returns whether it is hovered or held, which lights the grip.
        """
        if size[0] <= 0:
            return False
        state, unit = self.state, self.unit
        imgui.set_cursor_screen_pos(lo)
        imgui.invisible_button(self.ident + ":drag:" + key, size)
        self.record("drag:" + key)
        hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
        if hovered or active:
            imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_ALL)
        if hovered and not active:
            request_item_tooltip(_T("Drag to move"))
        mouse = tuple(imgui.get_mouse_pos())
        if imgui.is_item_activated():
            state.drag_press, state.dragging = mouse, False
        if state.drag_press is not None and (active or imgui.is_item_deactivated()):
            delta = (mouse[0] - state.drag_press[0], mouse[1] - state.drag_press[1])
            if not state.dragging and hypot(*delta) >= _DRAG_START * unit:
                state.dragging = True
            if state.dragging:
                self.result.dragging, self.result.drag_delta = True, delta
        if imgui.is_item_deactivated():
            self.result.drag_released = state.dragging
            state.drag_press, state.dragging = None, False
        return hovered or active

    def rename_field(self, x: float, top: float, right: float) -> None:
        """The name as a field in the body font; Enter or leaving it saves, Esc cancels."""
        unit, state = self.unit, self.state
        imgui.set_cursor_screen_pos((x - 4 * unit, top))
        scope = push_text_input()
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (6 * unit, 4 * unit))
        try:
            imgui.set_next_item_width(max(60 * unit, right - x))
            if state.rename_focus:
                imgui.set_keyboard_focus_here()
                state.rename_focus = False
            changed, value = imgui.input_text("##" + self.ident + ":rename", state.rename_text)
            if changed:
                state.rename_text = value[:24]
            active = imgui.is_item_active()
            self.record("rename")
            if active and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                state.renaming = False
                self.act("rename_cancel")
            elif imgui.is_item_deactivated_after_edit() or (active and imgui.is_key_pressed(imgui.Key.KEY_ENTER,
                                                                                           repeat=False)):
                state.renaming = False
                self.act("rename", text=state.rename_text)
            elif imgui.is_item_deactivated():
                state.renaming = False
                self.act("rename_cancel")
        finally:
            imgui.pop_style_var()
            scope.pop()

    def state_chip(self, right: float, middle: float) -> float:
        """Recognized, recognizing (with Stop), preparing or not recognized; returns the chip's left edge."""
        unit, visuals, phase = self.unit, self.visuals, self.spec.phase
        busy = phase in (FocusDetailPhase.RECOGNIZING, FocusDetailPhase.PREPARING)
        if phase is FocusDetailPhase.READY:
            text, tone, icon = _T("Recognized"), visuals["success"], "material_symbols/task_alt"
        elif phase is FocusDetailPhase.RECOGNIZING:
            text, tone, icon = _T("Recognizing"), visuals["accent"], ""
        elif phase is FocusDetailPhase.PREPARING:
            text, tone, icon = _T("Preparing…"), visuals["accent"], ""
        else:
            text, tone, icon = _T("Not recognized"), visuals["danger"], "material_symbols/warning"
        stop = _T("Stop") if phase is FocusDetailPhase.RECOGNIZING else ""
        stop_width = scene_label_width(stop, unit=unit, size=_SMALL_SIZE) + 14 * unit if stop else 0.0
        width = (8 + 18 + 5) * unit + scene_label_width(text, unit=unit, size=_SMALL_SIZE) + 10 * unit + stop_width
        lo, hi = (right - width, middle - _CHIP * unit * .5), (right, middle + _CHIP * unit * .5)
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32((*tone[:3], .14)), 8 * unit, target="controls")
        draw_smooth_rect(self.dl, lo, hi, imgui.get_color_u32((*tone[:3], .55)), 8 * unit, max(1.0, unit),
                         target="controls")
        icon_lo, icon_hi = (lo[0] + 8 * unit, middle - 9 * unit), (lo[0] + 26 * unit, middle + 9 * unit)
        if busy:
            draw_loading_spinner(self.dl, icon_lo, icon_hi, unit=unit * .7, theme=self.theme)
        else:
            draw_scene_icon(self.dl, icon_lo, icon_hi, icon, (16 * unit, 16 * unit), tone)
        text_right = hi[0] - 10 * unit - stop_width
        self.label((icon_hi[0] + 5 * unit, lo[1]), (text_right, hi[1]), text, size=_SMALL_SIZE, color=tone)
        if stop:
            imgui.set_cursor_screen_pos((text_right + 2 * unit, lo[1]))
            if draw_text_button(self.ident + ":stop", stop, unit=unit, size=_SMALL_SIZE, color=visuals["text"],
                                height=_CHIP * unit, visuals=visuals):
                self.act("stop")
            self.record("stop")
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Stop recognizing; the marker keeps its name"))
        return lo[0]

    # -------------------------------------------------------------------- body

    def banner(self, y: float) -> float:
        """Why recognition failed, with Retry."""
        unit, visuals = self.unit, self.visuals
        tone = visuals["danger"]
        lo, hi = (self.x, y), (self.x + self.body, y + _BANNER * unit)
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32((*tone[:3], .12)), 10 * unit, target="controls")
        draw_smooth_rect(self.dl, lo, hi, imgui.get_color_u32((*tone[:3], .6)), 10 * unit, max(1.0, unit),
                         target="controls")
        draw_scene_icon(self.dl, (lo[0] + 10 * unit, lo[1]), (lo[0] + 30 * unit, hi[1]), "material_symbols/warning",
                        (16 * unit, 16 * unit), tone)
        retry = _T("Retry")
        retry_width = scene_label_width(retry, unit=unit, size=_NOTE_SIZE) + 20 * unit
        self.label((lo[0] + 36 * unit, lo[1]), (hi[0] - retry_width - 8 * unit, hi[1]),
                   self.spec.reason or _T("Recognition did not finish"), size=_NOTE_SIZE, color=visuals["text"])
        imgui.set_cursor_screen_pos((hi[0] - retry_width - 4 * unit, lo[1] + 4 * unit))
        if draw_text_button(self.ident + ":retry", retry, unit=unit, size=_NOTE_SIZE, color=visuals["accent"],
                            height=(_BANNER - 8) * unit, visuals=visuals):
            self.act("retry")
        self.record("retry")
        return hi[1]

    def hero(self, y: float) -> float:
        """The part itself, or the whole picture around it; the view switch, tools and minimap sit on top."""
        unit, spec = self.unit, self.spec
        lo, hi = (self.x, y), (self.x + self.body, y + self.hero_height * unit)
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32(_BACKDROP), 12 * unit, target="controls")
        whole = spec.view == "whole" and spec.whole is not None
        self.dl.push_clip_rect(lo, hi, True)
        try:
            if whole:
                self.whole_view(lo, hi)
            else:
                self.part_view(lo, hi)
        finally:
            self.dl.pop_clip_rect()
        self.view_switch(lo, whole)
        self.tools(hi[0], lo[1])
        self.minimap(hi, whole)
        return hi[1]

    def part_view(self, lo: Point, hi: Point) -> None:
        unit, thumb = self.unit, self.spec.crop
        if thumb is None:
            draw_loading_spinner(self.dl, lo, hi, unit=unit, theme=self.theme)
            return
        margin = 12 * unit
        width, height = _fit(thumb.aspect, hi[0] - lo[0] - 2 * margin, hi[1] - lo[1] - 2 * margin)
        image_lo = (lo[0] + (hi[0] - lo[0] - width) * .5, lo[1] + (hi[1] - lo[1] - height) * .5)
        x0, y0, x1, y1 = thumb.uv
        self.dl.add_image_rounded(thumb.texture, image_lo, (image_lo[0] + width, image_lo[1] + height), (x0, y0),
                                  (x1, y1), imgui.get_color_u32(_WHITE), 6 * unit)

    def whole_view(self, lo: Point, hi: Point) -> None:
        """The whole picture zoomed around the part, the rest dimmed, the part outlined with its number."""
        unit, spec, visuals = self.unit, self.spec, self.visuals
        thumb = spec.whole
        width, height = hi[0] - lo[0], hi[1] - lo[1]
        aspect = max(thumb.aspect, 1e-6)
        x0, y0, x1, y1 = spec.region or (0.0, 0.0, 1.0, 1.0)
        fit = min(width / aspect, height)
        zoom = min(width / max((x1 - x0) * aspect * 2.4, 1e-6), height / max((y1 - y0) * 2.4, 1e-6))
        scale = min(max(fit * .92, zoom), fit * 6)
        image_w, image_h = aspect * scale, scale
        left = lo[0] + width * .5 - (x0 + x1) * .5 * image_w
        top = lo[1] + height * .5 - (y0 + y1) * .5 * image_h
        left = min(max(left, hi[0] - image_w), lo[0]) if image_w > width else lo[0] + (width - image_w) * .5
        top = min(max(top, hi[1] - image_h), lo[1]) if image_h > height else lo[1] + (height - image_h) * .5
        self.dl.add_image(thumb.texture, (left, top), (left + image_w, top + image_h))
        if spec.region is None:
            return
        spot = (left + x0 * image_w, top + y0 * image_h, left + x1 * image_w, top + y1 * image_h)
        scrim = imgui.get_color_u32(_SCRIM)
        for rect in ((lo[0], lo[1], hi[0], spot[1]), (lo[0], spot[3], hi[0], hi[1]),
                     (lo[0], spot[1], spot[0], spot[3]), (spot[2], spot[1], hi[0], spot[3])):
            if rect[2] > rect[0] and rect[3] > rect[1]:
                self.dl.add_rect_filled(rect[:2], rect[2:], scrim)
        ring = 3 * unit
        draw_smooth_rect(self.dl, (spot[0] - ring, spot[1] - ring), (spot[2] + ring, spot[3] + ring),
                         imgui.get_color_u32(visuals["accent"]), 6 * unit, 2 * unit, target="controls")
        if spec.number:
            draw_tag(self.dl, spot[0] - ring, spot[1] - ring - 14 * unit, "#" + str(spec.number), visuals["accent"],
                     unit, size=_TAG_SIZE)

    def view_switch(self, lo: Point, whole: bool) -> None:
        """Part | Whole, top left on the preview."""
        unit, visuals = self.unit, self.visuals
        labels = (("part", _T("Close-up")), ("whole", _T("Whole")))
        widths = [scene_label_width(text, unit=unit, size=_SMALL_SIZE) + 24 * unit for _key, text in labels]
        pad = 2 * unit
        box_lo = (lo[0] + 8 * unit, lo[1] + 8 * unit)
        box_hi = (box_lo[0] + sum(widths) + 2 * pad, box_lo[1] + _SEGMENT * unit + 2 * pad)
        draw_smooth_rect_filled(self.dl, box_lo, box_hi, imgui.get_color_u32(_ON_IMAGE), 9 * unit, target="controls")
        x = box_lo[0] + pad
        for (key, text), width in zip(labels, widths):
            enabled = key == "part" or self.spec.whole is not None
            selected = (key == "whole") == whole
            imgui.set_cursor_screen_pos((x, box_lo[1] + pad))
            imgui.begin_disabled(not enabled)
            try:
                clicked = imgui.invisible_button(self.ident + ":view:" + key, (width, _SEGMENT * unit))
            finally:
                imgui.end_disabled()
            self.record("view:" + key)
            item_lo, item_hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
            if selected or (enabled and imgui.is_item_hovered()):
                draw_smooth_rect_filled(self.dl, item_lo, item_hi,
                                        imgui.get_color_u32((1.0, 1.0, 1.0, .18 if selected else .08)), 7 * unit,
                                        target="controls")
            color = visuals["text"] if enabled else visuals["disabled"]
            self.label(item_lo, item_hi, text, size=_SMALL_SIZE, color=color, align=(.5, .5))
            if clicked and enabled and not selected:
                self.act("view", key)
            x += width

    def tools(self, right: float, top: float) -> None:
        """Locate on the object and zoom in, top right on the preview."""
        unit, visuals = self.unit, self.visuals
        size = _HERO_TOOL * unit
        x = right - 8 * unit - size
        for key, icon, tip, enabled in (("zoom", "material_symbols/zoom_in", _T("Zoom in"), True),
                                        ("locate", "material_symbols/my_location", _T("Locate on the object"),
                                         self.spec.locate_enabled)):
            imgui.set_cursor_screen_pos((x, top + 8 * unit))
            imgui.begin_disabled(not enabled)
            try:
                clicked = imgui.invisible_button(self.ident + ":" + key, (size, size))
            finally:
                imgui.end_disabled()
            self.record(key)
            item_lo, item_hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
            hovered = enabled and imgui.is_item_hovered()
            fill = (*visuals["hovered"][:3], .92) if hovered else _ON_IMAGE
            draw_smooth_rect_filled(self.dl, item_lo, item_hi, imgui.get_color_u32(fill), 9 * unit, target="controls")
            draw_scene_icon(self.dl, item_lo, item_hi, icon, (18 * unit, 18 * unit),
                            visuals["text"] if enabled else visuals["disabled"])
            if hovered:
                request_item_tooltip(tip)
            if clicked and enabled:
                self.act(key)
            x -= size + 6 * unit

    def minimap(self, hi: Point, whole: bool) -> None:
        """The other view in miniature, bottom right: where the part is, or the part; clicking switches."""
        unit, spec, visuals = self.unit, self.spec, self.visuals
        thumb = spec.crop if whole else spec.whole
        if thumb is None:
            return
        limit = (96.0, 72.0) if whole else _MINI
        width, height = _fit(thumb.aspect, limit[0] * unit, limit[1] * unit)
        lo = (hi[0] - 8 * unit - width, hi[1] - 8 * unit - height)
        imgui.set_cursor_screen_pos(lo)
        clicked = imgui.invisible_button(self.ident + ":minimap", (width, height))
        self.record("minimap")
        hovered = imgui.is_item_hovered()
        mini_hi = (lo[0] + width, lo[1] + height)
        x0, y0, x1, y1 = thumb.uv
        self.dl.add_image_rounded(thumb.texture, lo, mini_hi, (x0, y0), (x1, y1), imgui.get_color_u32(_WHITE), 6 * unit)
        if not whole and spec.region is not None:
            rx0, ry0, rx1, ry1 = spec.region
            box_lo = (lo[0] + rx0 * width - unit, lo[1] + ry0 * height - unit)
            box_hi = (lo[0] + rx1 * width + unit, lo[1] + ry1 * height + unit)
            draw_smooth_rect(self.dl, box_lo, box_hi, imgui.get_color_u32(visuals["accent"]), 3 * unit, 2 * unit,
                             target="controls")
        border = visuals["text"] if hovered else (1.0, 1.0, 1.0, .45)
        draw_smooth_rect(self.dl, lo, mini_hi, imgui.get_color_u32(border), 6 * unit, 1.5 * unit, target="controls")
        if hovered:
            request_item_tooltip(_T("The part · click to switch") if whole
                                 else _T("Where it is on the object · click to switch"))
        if clicked:
            self.act("view", "part" if whole else "whole")

    def ai(self, y: float) -> float:
        """What the AI said: its kind, its description and the names it also considered."""
        unit, spec, visuals = self.unit, self.spec, self.visuals
        step = text_line(_SMALL_SIZE, unit)
        draw_scene_icon(self.dl, (self.x, y), (self.x + 16 * unit, y + step), "material_symbols/auto_awesome",
                        (15 * unit, 15 * unit), visuals["muted"])
        heading = _T("AI recognition")
        heading_width = scene_label_width(heading, unit=unit, size=_SMALL_SIZE)
        self.label((self.x + 20 * unit, y), (self.x + 21 * unit + heading_width, y + step), heading, size=_SMALL_SIZE,
                   color=visuals["muted"])
        if spec.kind_label:
            draw_tag(self.dl, self.x + 28 * unit + heading_width, y + step * .5, spec.kind_label,
                     kind_color(spec.kind, visuals), unit, size=_TAG_SIZE)
        y += step + 4 * unit
        y = self.lines(y, _description_lines(spec, self.body, unit), size=_BODY_SIZE,
                       color=visuals["text"] if spec.description else visuals["muted"])
        if not _shows_alternatives(spec):
            return y
        y += 8 * unit
        lead = _T("Could also be")
        lead_width = scene_label_width(lead, unit=unit, size=_SMALL_SIZE)
        self.label((self.x, y), (self.x + lead_width + 1, y + _ALT * unit), lead, size=_SMALL_SIZE,
                   color=visuals["muted"])
        x = self.x + lead_width + 8 * unit
        for name in spec.alternatives:
            width = scene_label_width(name, unit=unit, size=_SMALL_SIZE) + 22 * unit
            if x + width > self.x + self.body:
                break
            imgui.set_cursor_screen_pos((x, y))
            if draw_pill_button(self.ident + ":alt:" + name, name, unit=unit, visuals=visuals):
                self.act("alt", text=name)
            self.record("alt:" + name)
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Use this name"))
            x += width + 6 * unit
        return y + _ALT * unit

    def ranges(self, y: float) -> float:
        """The marker's own range and others the AI found here; hovering another offers Switch and Add."""
        unit, spec, visuals = self.unit, self.spec, self.visuals
        step = text_line(_SMALL_SIZE, unit)
        heading = _T("Other ranges")
        heading_width = scene_label_width(heading, unit=unit, size=_SMALL_SIZE)
        self.label((self.x, y), (self.x + heading_width + 1, y + step), heading, size=_SMALL_SIZE,
                   color=visuals["muted"])
        self.label((self.x + heading_width + 8 * unit, y), (self.x + self.body, y + step), _T("AI also found here"),
                   size=_TAG_SIZE, color=visuals["disabled"])
        y += step + 6 * unit
        gap = 8 * unit
        width = (self.body - 2 * gap) / 3
        for index, item in enumerate(spec.ranges[:3]):
            lo = (self.x + index * (width + gap), y)
            hi = (lo[0] + width, y + _TILE * unit)
            self.result.rects["range:" + item.key] = (lo, hi)
            tone = visuals["accent"]
            fill = (*tone[:3], .16) if item.current else visuals["raised"]
            draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32(fill), 10 * unit, target="controls")
            draw_smooth_rect(self.dl, lo, hi, imgui.get_color_u32(tone if item.current else visuals["border"]),
                             10 * unit, max(1.0, unit), target="controls")
            thumb_lo = (lo[0] + 6 * unit, lo[1] + 6 * unit)
            thumb_hi = (hi[0] - 6 * unit, thumb_lo[1] + _TILE_THUMB * unit)
            draw_smooth_rect_filled(self.dl, thumb_lo, thumb_hi, imgui.get_color_u32(_BACKDROP), 7 * unit,
                                    target="controls")
            if item.thumb is None:
                draw_scene_icon(self.dl, thumb_lo, thumb_hi, "material_symbols/image", (20 * unit, 20 * unit),
                                visuals["muted"])
            else:
                uv0, uv1 = cover_uv(item.thumb, (thumb_hi[0] - thumb_lo[0]) / max(1e-6, thumb_hi[1] - thumb_lo[1]))
                self.dl.add_image_rounded(item.thumb.texture, thumb_lo, thumb_hi, uv0, uv1, imgui.get_color_u32(_WHITE),
                                          7 * unit)
            title_top = thumb_hi[1] + 5 * unit
            self.label((lo[0] + 7 * unit, title_top), (hi[0] - 6 * unit, title_top + 21 * unit), item.title,
                       size=_NOTE_SIZE)
            kind = item.kind_label + (" · " + _T("Current") if item.current else "")
            self.label((lo[0] + 7 * unit, title_top + 21 * unit), (hi[0] - 6 * unit, title_top + 39 * unit), kind,
                       size=_TAG_SIZE, color=visuals["muted"])
            if (not item.current and spec.ranges_enabled
                    and mouse_hovering_rect(lo, hi, allow_when_blocked_by_active_item=True)):
                self.range_actions(item, thumb_lo, thumb_hi)
        return y + _TILE * unit

    def range_actions(self, item: FocusDetailRange, lo: Point, hi: Point) -> None:
        """Switch this marker to the range, or add it as another marker."""
        unit, visuals = self.unit, self.visuals
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32((0.0, 0.0, 0.0, .72)), 7 * unit,
                                target="controls")
        actions = (("range_swap", _T("Switch")), ("range_add", _T("+ Add")))
        widths = [scene_label_width(text, unit=unit, size=_SMALL_SIZE) + 22 * unit for _key, text in actions]
        gap = 4 * unit
        x = (lo[0] + hi[0] - sum(widths) - gap) * .5
        for (action, text), width in zip(actions, widths):
            imgui.set_cursor_screen_pos((x, (lo[1] + hi[1]) * .5 - 16 * unit))
            if draw_pill_button(self.ident + ":" + action + ":" + item.key, text, unit=unit, visuals=visuals):
                self.act(action, item.key)
            self.record(action + ":" + item.key)
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Make this marker refer to “{name}”").format(name=item.title)
                                     if action == "range_swap"
                                     else _T("Add “{name}” as another marker").format(name=item.title))
            x += width + gap

    def material(self, y: float) -> float:
        """The scene material sampled from the hit face, to copy or analyze."""
        unit, spec, visuals = self.unit, self.spec, self.visuals
        lo, hi = (self.x, y), (self.x + self.body, y + _MATERIAL * unit)
        middle = (lo[1] + hi[1]) * .5
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32(visuals["raised"]), 10 * unit, target="controls")
        draw_smooth_rect(self.dl, lo, hi, imgui.get_color_u32(visuals["border"]), 10 * unit, max(1.0, unit),
                         target="controls")
        center = (lo[0] + 25 * unit, middle)
        self.dl.add_circle_filled(center, 15 * unit, imgui.get_color_u32((.62, .62, .64, 1.0)))
        self.dl.add_circle_filled((center[0] - 4 * unit, center[1] - 4 * unit), 7 * unit,
                                  imgui.get_color_u32((.92, .92, .93, 1.0)))
        right = hi[0] - 8 * unit
        button = 34 * unit
        if spec.material_analyzable:
            analyze = _T("Analyze material")
            width = scene_button_width(analyze, unit=unit, label_size=_SMALL_SIZE)
            imgui.set_cursor_screen_pos((right - width, middle - button * .5))
            if scene_button(self.ident + ":analyze", analyze, size=(width, button), unit=unit, label_size=_SMALL_SIZE):
                self.act("analyze")
            self.record("analyze")
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Add the sampled material facts to the conversation draft"))
            right -= width + 6 * unit
        imgui.set_cursor_screen_pos((right - button, middle - button * .5))
        if control_icon_button(self.ident + ":copy_material", icon="material_symbols/content_copy", size=button,
                               unit=unit):
            self.act("copy_material")
        self.record("copy_material")
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Copy the material name"))
        right -= button + 8 * unit
        text_x = lo[0] + 48 * unit
        self.label((text_x, middle - 22 * unit), (right, middle), _T("Scene material"), size=_SMALL_SIZE,
                   color=visuals["muted"])
        self.label((text_x, middle), (right, middle + 22 * unit), spec.material, size=_SMALL_SIZE)
        return hi[1]

    def footer(self, y: float) -> None:
        """Add to the chat (or take out again) and use as an image reference."""
        unit, spec = self.unit, self.spec
        gap = 8 * unit
        width = (self.body - gap) / 2
        height = _FOOTER * unit
        imgui.set_cursor_screen_pos((self.x, y))
        label, icon = ((_T("In the chat"), "material_symbols/task_alt") if spec.in_chat
                       else (_T("Add to chat"), "material_symbols/add_circle"))
        if scene_button(self.ident + ":chat", label, icon=icon, size=(width, height), unit=unit, selected=spec.in_chat,
                        enabled=spec.chat_enabled, label_size=_BODY_SIZE):
            self.act("chat")
        self.record("chat")
        if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(_T("Remove from the chat; the marker stays") if spec.in_chat
                                 else _T("Reference this part in the chat"))
        imgui.set_cursor_screen_pos((self.x + width + gap, y))
        if scene_button(self.ident + ":reference", _T("Use as image reference"), icon="material_symbols/image",
                        size=(width, height), unit=unit, enabled=spec.reference_enabled, label_size=_BODY_SIZE):
            self.act("image_reference")
        self.record("image_reference")
        if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(_T("Use the clean sampled image and keep its source location"))


def draw_focus_detail_panel(ident: str, spec: FocusDetailSpec, state: FocusDetailState, *, width: float,
                            height: float, unit: float = 1.0, hero: float = HERO_HEIGHT,
                            theme: Theme | None = None) -> FocusDetailResult:
    """Draw at the current cursor inside the owner's window; report one action and the title bar drag."""
    return _Painter(ident, spec, state, width, height, unit, hero, theme).draw()


__all__ = ["FocusDetailPhase", "FocusDetailRange", "FocusDetailResult", "FocusDetailSpec", "FocusDetailState",
           "HERO_HEIGHT", "HERO_MIN_HEIGHT", "PANEL_WIDTH", "draw_focus_detail_panel", "focus_detail_panel_height"]
