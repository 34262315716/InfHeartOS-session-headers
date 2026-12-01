"""Data-only automatic part discovery panel that floats over the canvas.

The discovery owner builds a spec from its state and applies the reported
action; the gallery calls the same renderer with demo specs. Sizes are design
pixels (multiplied by ``unit``): the title reads at 18 px, body text and
buttons at 16 px and notes at 14-15 px at the 0.5 design scale.

The title bar, menus and placement helpers are the shared floating panel shell
(``floating_panel.py``): the renderer reports the drag and the owner places the
window, snaps it and remembers where it was left.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from slimgui import imgui

from ....i18n import _T
from ..app.style_scopes import push_text_input
from ..control_glyphs import draw_control_glyph
from ..live_commentary_layout import wrap_lines
from ..paint import WidgetState, draw_smooth_rect, draw_smooth_rect_filled, paint_box
from ..scene_surfaces import (control_icon_button, draw_framed_surface, draw_scene_icon, scene_button,
                              scene_button_width, scene_label, scene_label_width, surface_visuals)
from ..tooltip import request_item_tooltip
from ..widgets import mouse_hovering_rect
from .floating_panel import (COLLAPSED_HEIGHT, HEADER_HEIGHT, FloatingHeader, FloatingHeaderResult,
                             FloatingPanelState, PanelMenuItem, PanelThumb, draw_floating_header, draw_panel_menu,
                             draw_thumb)
from .loading_spinner import draw_loading_spinner

if TYPE_CHECKING:
    from ..app.themes import Theme


Point = tuple[float, float]
Rect = tuple[Point, Point]

# The result list shows at most this many rows, then scrolls.
MAX_VISIBLE_ROWS = 4
_PAD = 14.0
_GAP = 12.0
_BACKGROUND_LINE = 30.0
_BODY_SIZE = 16.0
_NOTE_SIZE = 15.0
_SMALL_SIZE = 14.0
_TAG_SIZE = 13.0
_LINE = 1.45
_PRIMARY = 44.0
_SECONDARY = 40.0
_CHOICE = 58.0
_SUMMARY = 50.0
_ROW = 62.0
_ROW_GAP = 4.0
_GROUP = 28.0
_THUMB = (64.0, 44.0)
_ROW_BUTTON = 32.0
_MENU_POPUP = "##DiscoveryPanelMenu"
_ROW_MENU_POPUP = "##DiscoveryRowMenu"


class DiscoveryPhase(Enum):
    READY = "ready"
    RUNNING = "running"
    RESULTS = "results"
    ERROR = "error"
    CONFIRM_BACKGROUND = "confirm_background"
    CONTINUE = "continue"


class DiscoveryRowState(Enum):
    READY = "ready"
    PREPARING = "preparing"
    FAILED = "failed"
    UNLOCATED = "unlocated"


@dataclass(frozen=True)
class DiscoveryChoice:
    """One discovery scope: what is discovered and how many requests it takes."""
    key: str
    label: str
    detail: str


@dataclass(frozen=True)
class DiscoveryRow:
    key: str
    name: str
    number: int = 0
    kind: str = "part"
    kind_label: str = ""
    description: str = ""
    state: DiscoveryRowState = DiscoveryRowState.READY
    in_chat: bool = False
    thumb: PanelThumb | None = None
    highlighted: bool = False
    selected: bool = False
    group: str = ""
    reason: str = ""


@dataclass(frozen=True)
class DiscoveryGroup:
    key: str
    title: str
    failure: str = ""


@dataclass(frozen=True)
class DiscoveryPanelSpec:
    """Localized dynamic text for one phase; constant labels are translated by the renderer."""
    phase: DiscoveryPhase
    title: str
    subject: str = ""
    choices: tuple[DiscoveryChoice, ...] = ()
    choice: str = ""
    engine: str = ""
    engine_ready: bool = True
    start_label: str = ""
    start_enabled: bool = True
    notice: str = ""
    progress_title: str = ""
    progress_detail: str = ""
    progress: float | None = None
    error_title: str = ""
    error_text: str = ""
    summary: str = ""
    summary_detail: str = ""
    # A link after the summary detail that adds every part not yet in the chat.
    add_all_label: str = ""
    warning: str = ""
    warning_action: str = ""
    rows: tuple[DiscoveryRow, ...] = ()
    groups: tuple[DiscoveryGroup, ...] = ()
    preview: PanelThumb | None = None
    more_label: str = ""
    more_enabled: bool = True
    more_tip: str = ""
    background: str = ""
    confirm_text: str = ""
    menu: tuple[PanelMenuItem, ...] = ()
    row_menu: tuple[PanelMenuItem, ...] = ()
    # Collapsed, only the title bar is drawn; it shows this status instead of the title.
    collapsed: bool = False
    collapsed_title: str = ""
    collapsed_detail: str = ""
    collapsed_busy: bool = False


@dataclass
class DiscoveryPanelState(FloatingPanelState):
    """Per-panel interaction state the owner keeps between frames, with the title bar's drag."""
    row_menu_key: str = ""
    row_menu_anchor: Rect | None = None
    row_menu_request: bool = False
    renaming_key: str = ""
    rename_text: str = ""
    rename_focus: bool = False


@dataclass
class DiscoveryPanelResult(FloatingHeaderResult):
    """``action`` names what was clicked; ``key`` the row, choice or menu item.

    A row click reports "ctrl" or "shift" in ``text`` when that modifier was held.
    The title bar's drag is reported as in ``FloatingHeaderResult``.
    """
    text: str = ""
    hovered_row: str = ""
    hovered_rect: Rect | None = None
    rects: dict[str, Rect] = field(default_factory=dict)


def text_line(size: float, unit: float) -> float:
    return size * _LINE * unit


def wrap_text(text: str, width: float, size: float, unit: float, limit: int) -> tuple[str, ...]:
    if not text:
        return ()
    lines, _rest = wrap_lines(text, width, lambda value: scene_label_width(value, unit=unit, size=size), limit=limit)
    return lines


def _body_width(width: float, unit: float) -> float:
    return max(1.0, width - 2 * _PAD * unit)


def _engine_lines(spec: DiscoveryPanelSpec, width: float, unit: float) -> tuple[str, ...]:
    link = scene_label_width(_T("Change"), unit=unit, size=_NOTE_SIZE) + 12 * unit
    return wrap_text(spec.engine, max(1.0, width - 24 * unit - link), _NOTE_SIZE, unit, 2)


def _list_height(spec: DiscoveryPanelSpec, unit: float) -> float:
    """The visible list: every row and group heading, up to ``MAX_VISIBLE_ROWS`` rows tall."""
    rows = len(spec.rows) * (_ROW + _ROW_GAP) * unit
    groups = len(spec.groups) * (_GROUP + _ROW_GAP) * unit
    content = max(0.0, rows + groups - _ROW_GAP * unit) if spec.rows or spec.groups else 0.0
    return min(content, (MAX_VISIBLE_ROWS * (_ROW + _ROW_GAP) - _ROW_GAP) * unit)


def _fixed_blocks(spec: DiscoveryPanelSpec, width: float, unit: float) -> list[float]:
    """Heights of every body block except the scrolling result list."""
    body = _body_width(width, unit)
    blocks: list[float] = []
    phase = spec.phase
    if phase is DiscoveryPhase.READY:
        blocks.append(len(wrap_text(spec.subject, body, _BODY_SIZE, unit, 3)) * text_line(_BODY_SIZE, unit))
        if spec.notice:
            blocks.append(len(wrap_text(spec.notice, body, _NOTE_SIZE, unit, 2)) * text_line(_NOTE_SIZE, unit))
        if len(spec.choices) > 1:
            blocks.append(_CHOICE * unit)
        if spec.engine:
            blocks.append(max(1, len(_engine_lines(spec, body, unit))) * text_line(_NOTE_SIZE, unit))
        blocks.append(_PRIMARY * unit)
    elif phase is DiscoveryPhase.RUNNING:
        blocks.append(46 * unit)
        blocks.append(6 * unit)
        if spec.notice:
            blocks.append(len(wrap_text(spec.notice, body, _NOTE_SIZE, unit, 3)) * text_line(_NOTE_SIZE, unit))
        blocks.append(_SECONDARY * unit)
    elif phase is DiscoveryPhase.ERROR:
        text = len(wrap_text(spec.error_text, body - 24 * unit, _NOTE_SIZE, unit, 3))
        blocks.append(24 * unit + text_line(_BODY_SIZE, unit) + text * text_line(_NOTE_SIZE, unit))
        blocks.append(_PRIMARY * unit)
    elif phase is DiscoveryPhase.CONFIRM_BACKGROUND:
        text = len(wrap_text(spec.confirm_text, body - 24 * unit, _NOTE_SIZE, unit, 4))
        blocks.append(24 * unit + text_line(_BODY_SIZE, unit) + text * text_line(_NOTE_SIZE, unit))
        blocks.append(_PRIMARY * unit)
    elif phase is DiscoveryPhase.CONTINUE:
        blocks.append(len(wrap_text(spec.subject, body, _BODY_SIZE, unit, 3)) * text_line(_BODY_SIZE, unit))
        blocks.append(_PRIMARY * unit)
    else:
        if spec.warning:
            blocks.append(_warning_height(spec, body, unit))
        blocks.append(_SUMMARY * unit)
        blocks.append(_SECONDARY * unit)
    return blocks


def _warning_height(spec: DiscoveryPanelSpec, body: float, unit: float) -> float:
    action = scene_button_width(spec.warning_action, unit=unit, label_size=_SMALL_SIZE) if spec.warning_action else 0.0
    lines = len(wrap_text(spec.warning, max(1.0, body - 24 * unit - action), _NOTE_SIZE, unit, 2))
    return max(_ROW_BUTTON * unit, lines * text_line(_NOTE_SIZE, unit)) + 16 * unit


def discovery_panel_height(spec: DiscoveryPanelSpec, width: float, *, unit: float = 1.0) -> float:
    """The natural height for ``spec``; the owner may cap it and the result list then scrolls."""
    if spec.collapsed:
        return COLLAPSED_HEIGHT * unit
    blocks = _fixed_blocks(spec, width, unit)
    if spec.phase is DiscoveryPhase.RESULTS:
        blocks.insert(len(blocks) - 1, _list_height(spec, unit))
    header = HEADER_HEIGHT * unit + (_BACKGROUND_LINE * unit if spec.background else 0.0)
    gaps = max(0, len(blocks) - 1) * _GAP * unit
    return header + sum(blocks) + gaps + _PAD * unit


def draw_tag(dl: imgui.DrawList, x: float, center_y: float, text: str, color: tuple, unit: float,
         *, size: float = _TAG_SIZE) -> float:
    """A small tinted pill; returns its width."""
    if not text:
        return 0.0
    width = scene_label_width(text, unit=unit, size=size) + 10 * unit
    height = (size + 5) * unit
    lo, hi = (x, center_y - height * .5), (x + width, center_y + height * .5)
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((*color[:3], .2)), 5 * unit, target="controls")
    scene_label(dl, lo, hi, text, unit=unit, size=size, color=color, align=(.5, .5))
    return width


def kind_color(kind: str, visuals: dict) -> tuple:
    return {"entity": visuals["activity"], "appearance": visuals["warning"]}.get(kind, visuals["accent"])


def draw_text_button(ident: str, label: str, *, unit: float, size: float, color: tuple,
                 height: float, visuals: dict) -> bool:
    """A borderless label button with a hover fill, for links and the quiet destructive action."""
    width = scene_label_width(label, unit=unit, size=size) + 20 * unit
    clicked = imgui.invisible_button(ident, (width, height))
    lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
    dl = imgui.get_window_draw_list()
    if imgui.is_item_hovered():
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((*color[:3], .16)), 8 * unit, target="controls")
    scene_label(dl, lo, hi, label, unit=unit, size=size, color=color, align=(.5, .5))
    return bool(clicked)


def draw_pill_button(ident: str, label: str, *, unit: float, selected: bool = False, tone: tuple | None = None,
                 check: bool = False, enabled: bool = True, visuals: dict) -> bool:
    """The compact row control: ``check`` prefixes a tick, ``tone`` tints an attention state."""
    label_width = scene_label_width(label, unit=unit, size=_SMALL_SIZE)
    width = label_width + (34 if check else 22) * unit
    imgui.begin_disabled(not enabled)
    try:
        clicked = imgui.invisible_button(ident, (width, _ROW_BUTTON * unit))
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
        dl = imgui.get_window_draw_list()
        if tone is not None:
            fill = (*tone[:3], .32 if hovered else .2)
            border = (*tone[:3], .85)
            text = tone
        elif selected:
            fill = (*visuals["accent"][:3], .42 if hovered else .3)
            border = visuals["accent"]
            text = visuals["text"]
        else:
            fill = visuals["hovered"] if hovered else visuals["raised"]
            border = visuals["border"]
            text = visuals["text"] if enabled else visuals["disabled"]
        if active and enabled:
            fill = (*fill[:3], min(1.0, fill[3] + .15))
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), 8 * unit, target="controls")
        draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(border), 8 * unit, max(1.0, unit), target="controls")
        x = lo[0] + 11 * unit
        if check:
            draw_control_glyph(dl, "tick", (x - 2 * unit, lo[1]), (x + 12 * unit, hi[1]), text, icon_size=13 * unit)
            x += 13 * unit
        scene_label(dl, (x, lo[1]), (hi[0] - 9 * unit, hi[1]), label, unit=unit, size=_SMALL_SIZE, color=text)
        return bool(clicked and enabled)
    finally:
        imgui.end_disabled()


class _Painter:
    """Draws one frame of the panel at the window cursor and records the reported action."""

    def __init__(self, ident: str, spec: DiscoveryPanelSpec, state: DiscoveryPanelState,
                 width: float, height: float, unit: float, theme: Theme | None,
                 row_drag: Callable[[str], None] | None) -> None:
        self.ident, self.spec, self.state = ident, spec, state
        self.width, self.height, self.unit = width, height, unit
        self.theme = theme
        self.row_drag = row_drag
        self.visuals = surface_visuals(theme)
        self.result = DiscoveryPanelResult()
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

    def lines(self, y: float, lines: tuple[str, ...], *, size: float, color: tuple | None = None,
              x: float | None = None, width: float | None = None) -> float:
        x = self.x if x is None else x
        width = self.body if width is None else width
        step = text_line(size, self.unit)
        for index, line in enumerate(lines):
            top = y + index * step
            self.label((x, top), (x + width, top + step), line, size=size, color=color)
        return y + len(lines) * step

    def draw(self) -> DiscoveryPanelResult:
        unit, origin = self.unit, self.origin
        hi = (origin[0] + self.width, origin[1] + self.height)
        rounding = (12 if self.spec.collapsed else 14) * unit
        draw_framed_surface(self.dl, origin, hi, theme=self.theme, unit=unit, rounding=rounding)
        y = self.header(origin[1])
        if self.state.dragging:
            draw_smooth_rect(self.dl, origin, hi, imgui.get_color_u32((*self.visuals["accent"][:3], .67)), rounding,
                             2 * unit, target="surfaces")
        if self.spec.collapsed:
            imgui.set_cursor_screen_pos(origin)
            imgui.dummy((self.width, self.height))
            return self.result
        if self.spec.background:
            y = self.background_line(y)
        phase = self.spec.phase
        if phase is DiscoveryPhase.READY:
            self.ready(y)
        elif phase is DiscoveryPhase.RUNNING:
            self.running(y)
        elif phase is DiscoveryPhase.ERROR:
            self.message(y, self.spec.error_title, self.spec.error_text, self.visuals["danger"],
                         (_T("Retry"), "retry"), (_T("Close"), "close"))
        elif phase is DiscoveryPhase.CONFIRM_BACKGROUND:
            self.message(y, _T("Discover while idle"), self.spec.confirm_text, self.visuals["accent"],
                         (_T("Turn on"), "background_on"), (_T("Cancel"), "background_cancel"))
        elif phase is DiscoveryPhase.CONTINUE:
            self.continuation(y)
        else:
            self.results(y)
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((self.width, self.height))
        return self.result

    def header(self, top: float) -> float:
        """The shared title bar: grip, icon, title (or the collapsed status), then ⋯, collapse and close."""
        spec = self.spec
        header = FloatingHeader(spec.title, menu=spec.menu, collapsed=spec.collapsed,
                                collapsed_title=spec.collapsed_title, collapsed_detail=spec.collapsed_detail,
                                collapsed_busy=spec.collapsed_busy)
        reported = draw_floating_header(self.ident, header, self.state, origin=(self.origin[0], top),
                                        width=self.width, unit=self.unit, theme=self.theme, rects=self.result.rects,
                                        menu_popup=_MENU_POPUP)
        if reported.action:
            self.act(reported.action, reported.key)
        self.result.dragging, self.result.drag_released = reported.dragging, reported.drag_released
        self.result.drag_delta = reported.drag_delta
        return top + (COLLAPSED_HEIGHT if spec.collapsed else HEADER_HEIGHT) * self.unit

    def background_line(self, y: float) -> float:
        unit, visuals = self.unit, self.visuals
        center = y + 13 * unit
        self.dl.add_circle_filled((self.x + 5 * unit, center), 4 * unit, imgui.get_color_u32(visuals["success"]))
        link = _T("Stop")
        link_width = scene_label_width(link, unit=unit, size=_NOTE_SIZE) + 20 * unit
        self.label((self.x + 16 * unit, y), (self.x + self.body - link_width - 4 * unit, y + 26 * unit),
                   self.spec.background, size=_NOTE_SIZE, color=visuals["text"])
        imgui.set_cursor_screen_pos((self.x + self.body - link_width, y))
        if draw_text_button(self.ident + ":background_off", link, unit=unit, size=_NOTE_SIZE, color=visuals["accent"],
                        height=26 * unit, visuals=visuals):
            self.act("background_off")
        self.record("background_off")
        return y + _BACKGROUND_LINE * unit

    def primary(self, key: str, label: str, y: float, *, width: float | None = None, enabled: bool = True,
                x: float | None = None) -> bool:
        imgui.set_cursor_screen_pos((self.x if x is None else x, y))
        clicked = scene_button(self.ident + ":" + key, label, size=(width or self.body, _PRIMARY * self.unit),
                               unit=self.unit, primary=True, enabled=enabled, label_size=_BODY_SIZE)
        self.record(key)
        return clicked

    def secondary(self, key: str, label: str, y: float, *, x: float | None = None, height: float = _SECONDARY,
                  icon: str = "", width: float | None = None, enabled: bool = True) -> bool:
        unit = self.unit
        if width is None:
            width = max(96 * unit, scene_button_width(label, unit=unit, label_size=_BODY_SIZE, icon=bool(icon)))
        imgui.set_cursor_screen_pos((self.x if x is None else x, y))
        clicked = scene_button(self.ident + ":" + key, label, icon=icon, size=(width, height * unit), unit=unit,
                               label_size=_BODY_SIZE, enabled=enabled)
        self.record(key)
        return clicked

    def ready(self, y: float) -> None:
        unit, spec, visuals = self.unit, self.spec, self.visuals
        y = self.lines(y, wrap_text(spec.subject, self.body, _BODY_SIZE, unit, 3), size=_BODY_SIZE) + _GAP * unit
        if spec.notice:
            y = self.lines(y, wrap_text(spec.notice, self.body, _NOTE_SIZE, unit, 2), size=_NOTE_SIZE,
                           color=visuals["danger"]) + _GAP * unit
        if len(spec.choices) > 1:
            y = self.choices(y) + _GAP * unit
        if spec.engine:
            y = self.engine(y) + _GAP * unit
        if self.primary("start", spec.start_label, y, enabled=spec.start_enabled):
            self.act("start")

    def choices(self, y: float) -> float:
        unit, visuals = self.unit, self.visuals
        count = len(self.spec.choices)
        gap = 6 * unit
        width = (self.body - gap * (count - 1)) / count
        for index, choice in enumerate(self.spec.choices):
            lo = (self.x + index * (width + gap), y)
            hi = (lo[0] + width, y + _CHOICE * unit)
            imgui.set_cursor_screen_pos(lo)
            clicked = imgui.invisible_button(self.ident + ":choice:" + choice.key, (width, _CHOICE * unit))
            self.record("choice:" + choice.key)
            selected = choice.key == self.spec.choice
            state = WidgetState(hovered=imgui.is_item_hovered(), active=imgui.is_item_active())
            paint_box(self.dl, lo, hi, visuals["selected_box" if selected else "tile_box"], state)
            text = visuals["selected_label"].normal if selected and visuals["solid_tile"] else visuals["text"]
            middle = (lo[1] + hi[1]) * .5
            self.label((lo[0] + 6 * unit, middle - 22 * unit), (hi[0] - 6 * unit, middle + 2 * unit), choice.label,
                       size=_BODY_SIZE, color=text, align=(.5, .5))
            self.label((lo[0] + 6 * unit, middle + unit), (hi[0] - 6 * unit, middle + 21 * unit), choice.detail,
                       size=_TAG_SIZE, color=text if selected else visuals["muted"], align=(.5, .5))
            if clicked and not selected:
                self.act("choice", choice.key)
        return y + _CHOICE * unit

    def engine(self, y: float) -> float:
        unit, visuals = self.unit, self.visuals
        step = text_line(_NOTE_SIZE, unit)
        lines = _engine_lines(self.spec, self.body, unit) or ("",)
        color = visuals["muted"] if self.spec.engine_ready else visuals["danger"]
        draw_scene_icon(self.dl, (self.x, y), (self.x + 18 * unit, y + step), "material_symbols/tune",
                        (16 * unit, 16 * unit), color)
        self.lines(y, lines, size=_NOTE_SIZE, color=color, x=self.x + 24 * unit)
        link = _T("Change")
        link_width = scene_label_width(link, unit=unit, size=_NOTE_SIZE) + 20 * unit
        imgui.set_cursor_screen_pos((self.x + self.body - link_width + 10 * unit, y))
        if draw_text_button(self.ident + ":engine", link, unit=unit, size=_NOTE_SIZE, color=visuals["accent"],
                        height=step, visuals=visuals):
            self.act("engine")
        self.record("engine")
        return y + len(lines) * step

    def running(self, y: float) -> None:
        unit, spec, visuals = self.unit, self.spec, self.visuals
        draw_loading_spinner(self.dl, (self.x, y + 5 * unit), (self.x + 36 * unit, y + 41 * unit), unit=unit,
                             theme=self.theme)
        text_x = self.x + 46 * unit
        self.label((text_x, y + 2 * unit), (self.x + self.body, y + 26 * unit), spec.progress_title, size=_BODY_SIZE)
        self.label((text_x, y + 25 * unit), (self.x + self.body, y + 46 * unit), spec.progress_detail,
                   size=_SMALL_SIZE, color=visuals["muted"])
        y += 46 * unit + _GAP * unit
        track_lo, track_hi = (self.x, y), (self.x + self.body, y + 6 * unit)
        draw_smooth_rect_filled(self.dl, track_lo, track_hi, imgui.get_color_u32(visuals["raised"]), 3 * unit,
                                target="controls")
        if spec.progress is None:
            span = self.body * .35
            phase = (imgui.get_time() / 1.3) % 1.0
            left = self.x - span + (self.body + span) * phase
            lo = (max(self.x, left), y)
            hi = (min(self.x + self.body, left + span), y + 6 * unit)
        else:
            lo, hi = track_lo, (self.x + self.body * max(0.0, min(1.0, spec.progress)), y + 6 * unit)
        if hi[0] > lo[0]:
            draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32(visuals["accent"]), 3 * unit,
                                    target="controls")
        y += 6 * unit + _GAP * unit
        if spec.notice:
            y = self.lines(y, wrap_text(spec.notice, self.body, _NOTE_SIZE, unit, 3), size=_NOTE_SIZE,
                           color=visuals["muted"]) + _GAP * unit
        if self.secondary("cancel", _T("Cancel"), y):
            self.act("cancel")

    def message(self, y: float, title: str, text: str, tone: tuple, primary: tuple[str, str],
                secondary: tuple[str, str]) -> None:
        unit, visuals = self.unit, self.visuals
        lines = wrap_text(text, self.body - 24 * unit, _NOTE_SIZE, unit, 4)
        height = 24 * unit + text_line(_BODY_SIZE, unit) + len(lines) * text_line(_NOTE_SIZE, unit)
        lo, hi = (self.x, y), (self.x + self.body, y + height)
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32((*tone[:3], .12)), 10 * unit, target="controls")
        draw_smooth_rect(self.dl, lo, hi, imgui.get_color_u32((*tone[:3], .7)), 10 * unit, max(1.0, unit),
                         target="controls")
        inner = self.x + 12 * unit
        top = self.lines(y + 12 * unit, (title,), size=_BODY_SIZE, x=inner, width=self.body - 24 * unit)
        self.lines(top, lines, size=_NOTE_SIZE, color=visuals["text"], x=inner, width=self.body - 24 * unit)
        y = hi[1] + _GAP * unit
        second_width = max(96 * unit, scene_button_width(secondary[0], unit=unit, label_size=_BODY_SIZE))
        if self.primary(primary[1], primary[0], y, width=self.body - second_width - 8 * unit):
            self.act(primary[1])
        if self.secondary(secondary[1], secondary[0], y, x=self.x + self.body - second_width, height=_PRIMARY,
                          width=second_width):
            self.act(secondary[1])

    def continuation(self, y: float) -> None:
        unit, spec = self.unit, self.spec
        y = self.lines(y, wrap_text(spec.subject, self.body, _BODY_SIZE, unit, 3), size=_BODY_SIZE) + _GAP * unit
        if self.primary("continue", spec.start_label, y, enabled=spec.start_enabled):
            self.act("continue")

    def results(self, y: float) -> None:
        unit, spec, visuals = self.unit, self.spec, self.visuals
        if spec.warning:
            y = self.warning(y) + _GAP * unit
        y = self.summary(y) + _GAP * unit
        footer = _SECONDARY * unit
        bottom = self.origin[1] + self.height - _PAD * unit - footer - _GAP * unit
        list_height = max(1.0, min(_list_height(spec, unit), bottom - y))
        imgui.set_cursor_screen_pos((self.x - 4 * unit, y))
        flags = imgui.WindowFlags.NO_BACKGROUND
        if imgui.begin_child(self.ident + ":rows", (self.body + 8 * unit, list_height), 0, flags):
            self.rows()
        imgui.end_child()
        y += list_height + _GAP * unit
        if self.secondary("more", spec.more_label, y, icon="material_symbols/auto_awesome", enabled=spec.more_enabled):
            self.act("more")
        if spec.more_tip and imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(spec.more_tip)
        if spec.rows:
            undo = _T("Undo all")
            undo_width = scene_label_width(undo, unit=unit, size=_BODY_SIZE) + 20 * unit
            imgui.set_cursor_screen_pos((self.x + self.body - undo_width, y))
            if draw_text_button(self.ident + ":undo_all", undo, unit=unit, size=_BODY_SIZE, color=visuals["danger"],
                            height=footer, visuals=visuals):
                self.act("undo_all")
            self.record("undo_all")
        self.row_menu()

    def warning(self, y: float) -> float:
        unit, spec, visuals = self.unit, self.spec, self.visuals
        height = _warning_height(spec, self.body, unit)
        lo, hi = (self.x, y), (self.x + self.body, y + height)
        tone = visuals["warning"]
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32((*tone[:3], .14)), 10 * unit, target="controls")
        draw_smooth_rect(self.dl, lo, hi, imgui.get_color_u32((*tone[:3], .7)), 10 * unit, max(1.0, unit),
                         target="controls")
        action_width = scene_button_width(spec.warning_action, unit=unit, label_size=_SMALL_SIZE) if spec.warning_action else 0.0
        lines = wrap_text(spec.warning, max(1.0, self.body - 24 * unit - action_width), _NOTE_SIZE, unit, 2)
        text_height = len(lines) * text_line(_NOTE_SIZE, unit)
        self.lines(y + (height - text_height) * .5, lines, size=_NOTE_SIZE, color=tone, x=self.x + 12 * unit,
                   width=self.body - 24 * unit - action_width)
        if spec.warning_action:
            imgui.set_cursor_screen_pos((hi[0] - 8 * unit - action_width, y + (height - _ROW_BUTTON * unit) * .5))
            if scene_button(self.ident + ":warning", spec.warning_action, size=(action_width, _ROW_BUTTON * unit),
                            unit=unit, label_size=_SMALL_SIZE):
                self.act("warning")
            self.record("warning")
        return hi[1]

    def summary(self, y: float) -> float:
        unit, spec, visuals = self.unit, self.spec, self.visuals
        height = _SUMMARY * unit
        center = (self.x + 12 * unit, y + height * .5)
        self.dl.add_circle_filled(center, 12 * unit, imgui.get_color_u32(visuals["success"]))
        draw_control_glyph(self.dl, "tick", (center[0] - 9 * unit, center[1] - 9 * unit),
                           (center[0] + 9 * unit, center[1] + 9 * unit), (1.0, 1.0, 1.0, 1.0), icon_size=14 * unit)
        right = self.x + self.body
        if spec.preview is not None:
            thumb_lo = (right - 62 * unit, y + 4 * unit)
            thumb_hi = (right, y + height - 4 * unit)
            imgui.set_cursor_screen_pos(thumb_lo)
            clicked = imgui.invisible_button(self.ident + ":preview", (thumb_hi[0] - thumb_lo[0], thumb_hi[1] - thumb_lo[1]))
            self.record("preview")
            draw_thumb(self.dl, thumb_lo, thumb_hi, spec.preview, unit, visuals)
            hovered = imgui.is_item_hovered()
            self.dl.add_rect_filled(thumb_lo, thumb_hi, imgui.get_color_u32((0, 0, 0, .25 if hovered else .45)),
                                    7 * unit)
            draw_scene_icon(self.dl, thumb_lo, thumb_hi, "material_symbols/visibility", (20 * unit, 20 * unit),
                            (1.0, 1.0, 1.0, 1.0))
            if hovered:
                request_item_tooltip(_T("View what the AI saw"))
            if clicked:
                self.act("preview")
            right = thumb_lo[0] - 10 * unit
        text_x = self.x + 34 * unit
        self.label((text_x, y + 2 * unit), (right, y + 26 * unit), spec.summary, size=_BODY_SIZE)
        detail_right = right
        if spec.add_all_label:
            link = scene_label_width(spec.add_all_label, unit=unit, size=_NOTE_SIZE) + 20 * unit
            detail_width = min(scene_label_width(spec.summary_detail, unit=unit, size=_NOTE_SIZE),
                               max(1.0, right - text_x - link))
            detail_right = text_x + detail_width + 1
            imgui.set_cursor_screen_pos((detail_right - 4 * unit, y + 25 * unit))
            if draw_text_button(self.ident + ":add_all", spec.add_all_label, unit=unit, size=_NOTE_SIZE,
                            color=visuals["accent"], height=23 * unit, visuals=visuals):
                self.act("add_all")
            self.record("add_all")
        self.label((text_x, y + 25 * unit), (detail_right, y + 48 * unit), spec.summary_detail, size=_NOTE_SIZE,
                   color=visuals["muted"])
        return y + height

    def rows(self) -> None:
        unit = self.unit
        width = imgui.get_content_region_avail()[0]
        groups = {group.key: group for group in self.spec.groups}
        shown: set[str] = set()
        start = imgui.get_cursor_screen_pos()
        x, y = start[0] + 4 * unit, start[1]
        width -= 8 * unit
        for row in self.spec.rows:
            group = groups.get(row.group)
            if group is not None and group.key not in shown:
                shown.add(group.key)
                y = self.group_heading(group, x, y, width) + _ROW_GAP * unit
            y = self.row(row, x, y, width) + _ROW_GAP * unit
        for group in self.spec.groups:
            if group.key not in shown:
                y = self.group_heading(group, x, y, width) + _ROW_GAP * unit
        imgui.set_cursor_screen_pos(start)
        imgui.dummy((1.0, max(1.0, y - start[1] - _ROW_GAP * unit)))

    def group_heading(self, group: DiscoveryGroup, x: float, y: float, width: float) -> float:
        unit, visuals = self.unit, self.visuals
        dl = imgui.get_window_draw_list()
        title_width = scene_label_width(group.title, unit=unit, size=_SMALL_SIZE)
        scene_label(dl, (x + 2 * unit, y), (x + width, y + _GROUP * unit), group.title, unit=unit,
                    size=_SMALL_SIZE, color=visuals["muted"])
        if group.failure:
            fail_x = x + 2 * unit + title_width + 6 * unit
            retry = _T("Retry")
            retry_width = scene_label_width(retry, unit=unit, size=_SMALL_SIZE) + 20 * unit
            scene_label(dl, (fail_x, y), (x + width - retry_width - 4 * unit, y + _GROUP * unit), "· " + group.failure,
                        unit=unit, size=_SMALL_SIZE, color=visuals["danger"])
            imgui.set_cursor_screen_pos((x + width - retry_width, y))
            if draw_text_button(self.ident + ":retry_group:" + group.key, retry, unit=unit, size=_SMALL_SIZE,
                            color=visuals["accent"], height=_GROUP * unit, visuals=visuals):
                self.act("retry_group", group.key)
        return y + _GROUP * unit

    def row(self, row: DiscoveryRow, x: float, y: float, width: float) -> float:
        unit, visuals, state = self.unit, self.visuals, self.state
        dl = imgui.get_window_draw_list()
        lo, hi = (x, y), (x + width, y + _ROW * unit)
        hovered = mouse_hovering_rect(lo, hi, allow_when_blocked_by_active_item=True)
        if hovered:
            self.result.hovered_row, self.result.hovered_rect = row.key, (lo, hi)
        if hovered or row.highlighted or row.selected:
            fill = visuals["hovered"] if hovered or row.highlighted else visuals["raised"]
            draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), 11 * unit, target="controls")
        if row.selected:
            draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(visuals["accent"]), 11 * unit, max(1.0, unit),
                             target="controls")
        # Right-hand controls first, so the row body measures what is left.
        right = hi[0] - 6 * unit
        top = y + (_ROW - _ROW_BUTTON) * .5 * unit
        imgui.set_cursor_screen_pos((right - _ROW_BUTTON * unit, top))
        if control_icon_button(self.ident + ":rowmenu:" + row.key, "more", size=_ROW_BUTTON * unit, unit=unit,
                               selected=state.row_menu_key == row.key):
            # The popup belongs to the panel window, not this scrolling child:
            # open it there so begin_popup finds the same ID.
            state.row_menu_key = row.key
            state.row_menu_anchor = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            state.row_menu_request = True
        self.record("rowmenu:" + row.key)
        right -= (_ROW_BUTTON + 6) * unit
        control = self.row_control(row, right, top)
        right = control - 8 * unit
        thumb_lo = (x + 6 * unit, y + (_ROW - _THUMB[1]) * .5 * unit)
        thumb_hi = (thumb_lo[0] + _THUMB[0] * unit, thumb_lo[1] + _THUMB[1] * unit)
        imgui.set_cursor_screen_pos(lo)
        body_width = max(1.0, right - lo[0])
        if imgui.invisible_button(self.ident + ":row:" + row.key, (body_width, _ROW * unit)):
            io = imgui.get_io()
            self.act("row", row.key, "shift" if io.key_shift else "ctrl" if io.key_ctrl or io.key_super else "")
        self.record("row:" + row.key)
        if self.row_drag is not None:
            # The owner turns a press-and-move on the row into an asset drag of its part.
            self.row_drag(row.key)
        draw_thumb(dl, thumb_lo, thumb_hi, row.thumb, unit, visuals)
        text_x = thumb_hi[0] + 10 * unit
        title_top, title_bottom = y + 8 * unit, y + 33 * unit
        middle = (title_top + title_bottom) * .5
        cursor = text_x
        if row.state is not DiscoveryRowState.UNLOCATED and row.number:
            cursor += draw_tag(dl, cursor, middle, "#" + str(row.number), visuals["accent"], unit) + 6 * unit
        if state.renaming_key == row.key:
            self.rename_field(row, cursor, title_top, right)
        else:
            name_width = min(scene_label_width(row.name, unit=unit, size=_BODY_SIZE), max(1.0, right - cursor - 60 * unit))
            scene_label(dl, (cursor, title_top), (cursor + name_width + 1, title_bottom), row.name, unit=unit,
                        size=_BODY_SIZE, color=visuals["text"])
            cursor += name_width + 7 * unit
            if row.state is DiscoveryRowState.UNLOCATED:
                draw_tag(dl, cursor, middle, _T("Not located"), visuals["warning"], unit)
            elif row.kind_label:
                draw_tag(dl, cursor, middle, row.kind_label, kind_color(row.kind, visuals), unit)
        detail = row.description
        color = visuals["muted"]
        if row.state is DiscoveryRowState.PREPARING:
            detail, color = _T("Preparing the marker"), visuals["accent"]
        elif row.state is DiscoveryRowState.FAILED:
            detail, color = row.reason or _T("Could not prepare this marker"), visuals["danger"]
        scene_label(dl, (text_x, y + 34 * unit), (right, y + 55 * unit), detail, unit=unit, size=_SMALL_SIZE,
                    color=color)
        return hi[1]

    def row_control(self, row: DiscoveryRow, right: float, top: float) -> float:
        """Draw the row's state control ending at ``right``; returns its left edge."""
        unit, visuals = self.unit, self.visuals
        if row.state is DiscoveryRowState.READY:
            label, check, tone, action = ((_T("Added"), True, None, "chat") if row.in_chat
                                          else (_T("Add to chat"), False, None, "chat"))
        elif row.state is DiscoveryRowState.UNLOCATED:
            label, check, tone, action = _T("Place on object"), False, visuals["warning"], "place"
        elif row.state is DiscoveryRowState.FAILED:
            label, check, tone, action = _T("Retry"), False, None, "retry_row"
        else:
            label, check, tone, action = _T("Preparing…"), False, None, ""
        width = scene_label_width(label, unit=unit, size=_SMALL_SIZE) + (34 if check else 22) * unit
        imgui.set_cursor_screen_pos((right - width, top))
        if draw_pill_button(self.ident + ":" + (action or "busy") + ":" + row.key, label, unit=unit,
                        selected=row.in_chat and row.state is DiscoveryRowState.READY, tone=tone, check=check,
                        enabled=bool(action), visuals=visuals) and action:
            self.act(action, row.key)
        self.record("control:" + row.key)
        if action == "chat" and imgui.is_item_hovered():
            request_item_tooltip(_T("Remove from the chat; the marker stays") if row.in_chat
                                 else _T("Reference this part in the chat"))
        return right - width

    def rename_field(self, row: DiscoveryRow, x: float, top: float, right: float) -> None:
        """An inline name field in the surrounding body font; Enter or leaving it saves, Esc cancels."""
        unit, state = self.unit, self.state
        imgui.set_cursor_screen_pos((x, top - 2 * unit))
        scope = push_text_input()
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (6 * unit, 2 * unit))
        try:
            imgui.set_next_item_width(max(60 * unit, right - x - 8 * unit))
            if state.rename_focus:
                imgui.set_keyboard_focus_here()
                state.rename_focus = False
            changed, value = imgui.input_text("##" + self.ident + ":rename:" + row.key, state.rename_text)
            if changed:
                state.rename_text = value[:24]
            active = imgui.is_item_active()
            self.record("rename:" + row.key)
            if active and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                self.act("rename_cancel", row.key)
            elif imgui.is_item_deactivated_after_edit() or (active and imgui.is_key_pressed(imgui.Key.KEY_ENTER,
                                                                                           repeat=False)):
                self.act("rename", row.key, state.rename_text)
            elif imgui.is_item_deactivated():
                self.act("rename_cancel", row.key)
        finally:
            imgui.pop_style_var()
            scope.pop()

    def row_menu(self) -> None:
        state = self.state
        if not state.row_menu_key or state.row_menu_anchor is None:
            return
        if state.row_menu_request:
            state.row_menu_request = False
            imgui.open_popup(_ROW_MENU_POPUP)
        if not imgui.is_popup_open(_ROW_MENU_POPUP):
            state.row_menu_key, state.row_menu_anchor = "", None
            return
        chosen = draw_panel_menu(_ROW_MENU_POPUP, self.spec.row_menu, state.row_menu_anchor, self.unit,
                                 self.result.rects, "row_menu")
        if chosen:
            self.act("row_menu", state.row_menu_key, chosen)


def draw_discovery_panel(ident: str, spec: DiscoveryPanelSpec, state: DiscoveryPanelState, *, width: float,
                         height: float, unit: float = 1.0, theme: Theme | None = None,
                         row_drag: Callable[[str], None] | None = None) -> DiscoveryPanelResult:
    """Draw at the current cursor inside the owner's window; report one action, hovered rows and the drag.

    ``row_drag`` runs right after each row's body item, so the owner can make
    that item an asset drag source.
    """
    return _Painter(ident, spec, state, width, height, unit, theme, row_drag).draw()


__all__ = ["DiscoveryChoice", "DiscoveryGroup", "DiscoveryPanelResult", "DiscoveryPanelSpec", "DiscoveryPanelState",
           "DiscoveryPhase", "DiscoveryRow", "DiscoveryRowState", "MAX_VISIBLE_ROWS", "discovery_panel_height",
           "draw_discovery_panel", "draw_pill_button", "draw_tag", "draw_text_button", "kind_color", "text_line",
           "wrap_text"]
