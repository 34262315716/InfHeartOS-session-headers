"""Data-only Master Move panel: what can be done with the selected object, floating over the canvas.

The owner (``component/master_move.py``) builds a spec from its target, the
action catalog and the AI adviser, and applies the one action this renderer
reports; the gallery calls the same renderer with demo specs. Every row is
one line; explanations live in hover cards the owner draws beside the panel
from ``hovered``. Sizes are design pixels (multiplied by ``unit``): the title
reads at 18 px, rows at 16 px, tiles at 15 px and section labels at 14-15 px
at the 0.5 design scale.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from slimgui import imgui

from ....i18n import _T
from ..app.keyboard_router import publish_current_text_input, request_current_keyboard_focus
from ..app.style_scopes import push_text_input
from ..paint import draw_smooth_rect, draw_smooth_rect_filled
from ..scene_surfaces import draw_framed_surface, draw_scene_icon, scene_label, scene_label_width, surface_visuals
from ..widgets import mouse_hovering_rect
from .floating_panel import (FloatingHeader, FloatingHeaderResult, FloatingPanelState, PanelThumb,
                             draw_floating_header, draw_switch, draw_thumb, header_height)
from .loading_spinner import draw_loading_spinner

if TYPE_CHECKING:
    from ..app.themes import Theme


Point = tuple[float, float]
Rect = tuple[Point, Point]

_PAD = 14.0
_GAP = 10.0
_SEGMENT = 34.0
_INPUT = 40.0
_SECTION = 28.0
_ROW = 44.0
_ROW_GAP = 4.0
_TILE = 64.0
_TILE_GAP = 6.0
_TILE_COLUMNS = 4
_LIST_ROW = 40.0
_LIST_GAP = 2.0
_GROUP_TITLE = 24.0
_RESULTS = 44.0
_BODY_SIZE = 16.0
_TILE_SIZE = 15.0
_SECTION_SIZE = 15.0
_SMALL_SIZE = 14.0
_KEY_SIZE = 12.0
_ICON_BOX = 28.0
# The Enter key cap is drawn, not written: see ``key_cap``.
_ENTER = "enter"
# Requests stream in one by one; the list keeps room for this many.
MAX_SUGGESTIONS = 3


class AdviceState(Enum):
    IDLE = "idle"
    CONSENT = "consent"
    WAITING = "waiting"
    ANALYZING = "analyzing"
    READY = "ready"
    ERROR = "error"
    NO_MODEL = "no_model"
    LIMIT = "limit"


@dataclass(frozen=True)
class MoveTile:
    """A move as a quick tile or a list row; ``quote`` adds the amber dot of moves priced before they run."""
    key: str
    label: str
    icon: str
    quote: bool = False
    enabled: bool = True
    running: bool = False
    favorite: bool = False


@dataclass(frozen=True)
class MoveGroup:
    key: str
    title: str
    moves: tuple[MoveTile, ...]


@dataclass(frozen=True)
class MoveSuggestion:
    """One AI suggestion; ``route`` ("generate", "agent" or "local") tints its icon."""
    key: str
    title: str
    icon: str
    route: str = "local"
    quote: bool = False


@dataclass(frozen=True)
class MoveResult:
    key: str
    thumb: PanelThumb | None = None


@dataclass(frozen=True)
class MasterMovePanelSpec:
    """Localized dynamic text; constant labels are translated by the renderer.

    A non-empty ``query`` replaces the sections with the AI and Agent rows and
    the matching ``matches``.
    ``advice_line`` is the one line of the consent, waiting, error, missing
    model and limit states.
    """
    header: FloatingHeader
    compose: str = ""
    query: str = ""
    hint: str = ""
    advice: AdviceState = AdviceState.IDLE
    advice_line: str = ""
    suggestions: tuple[MoveSuggestion, ...] = ()
    live: bool = False
    quick: tuple[MoveTile, ...] = ()
    groups: tuple[MoveGroup, ...] = ()
    all_open: bool = False
    all_count: int = 0
    matches: tuple[MoveTile, ...] = ()
    results: tuple[MoveResult, ...] = ()
    keys_shown: bool = False


@dataclass
class MasterMovePanelState(FloatingPanelState):
    """Per-panel interaction state the owner keeps between frames."""
    focus_input: bool = False
    input_active: bool = False
    scroll_to_top: bool = False


@dataclass
class MasterMovePanelResult(FloatingHeaderResult):
    """``action`` and ``key`` name what was clicked; ``text`` is the query after an edit.

    ``hovered`` names what the pointer is over ("move:<id>", "suggestion:<key>",
    "dismiss:<key>", "result:<key>", "advice", "live", "next" or "lead"), and
    ``hovered_rect`` its rectangle, for the owner's hover card.
    """
    text: str = ""
    hovered: str = ""
    hovered_rect: Rect | None = None
    rects: dict[str, Rect] = field(default_factory=dict)


# ------------------------------------------------------------------ geometry

def _advice_rows(spec: MasterMovePanelSpec) -> int:
    if spec.advice is AdviceState.ANALYZING:
        return MAX_SUGGESTIONS
    if spec.advice is AdviceState.READY:
        return max(1, len(spec.suggestions))
    return 1


def _rows_height(count: int, row: float, gap: float, unit: float) -> float:
    return (count * row + max(0, count - 1) * gap) * unit if count else 0.0


def _tiles_height(count: int, unit: float) -> float:
    rows = (count + _TILE_COLUMNS - 1) // _TILE_COLUMNS
    return _rows_height(rows, _TILE, _TILE_GAP, unit)


def _list_height(groups: tuple[MoveGroup, ...], unit: float) -> float:
    rows = sum(len(group.moves) for group in groups)
    return (len(groups) * _GROUP_TITLE + rows * (_LIST_ROW + _LIST_GAP)) * unit


def _blocks(spec: MasterMovePanelSpec, unit: float) -> list[float]:
    """Heights of the body's blocks, top to bottom."""
    blocks = []
    if spec.compose:
        blocks.append(_SEGMENT * unit)
    blocks.append(_INPUT * unit)
    if spec.query:
        blocks.append(_rows_height(2, _ROW, _ROW_GAP, unit))
        blocks.append(_rows_height(len(spec.matches), _LIST_ROW, _LIST_GAP, unit) if spec.matches else _ROW * unit)
        return blocks
    blocks.append(_SECTION * unit + _ROW_GAP * unit + _rows_height(_advice_rows(spec), _ROW, _ROW_GAP, unit))
    if spec.quick:
        blocks.append(_SECTION * unit + _tiles_height(len(spec.quick), unit))
    if spec.groups:
        blocks.append(_SECTION * unit + (_list_height(spec.groups, unit) if spec.all_open else 0.0))
    if spec.results:
        blocks.append(_RESULTS * unit)
    return blocks


def master_move_panel_height(spec: MasterMovePanelSpec, width: float, *, unit: float = 1.0) -> float:
    """The natural height for ``spec``; the owner may cap it and the body then scrolls."""
    del width
    if spec.header.collapsed:
        return header_height(True, unit=unit)
    blocks = _blocks(spec, unit)
    return header_height(False, unit=unit) + sum(blocks) + max(0, len(blocks) - 1) * _GAP * unit + _PAD * unit


# ------------------------------------------------------------------ painter

class _Painter:
    """Draws one frame of the panel at the window cursor and records the reported action."""

    def __init__(self, ident: str, spec: MasterMovePanelSpec, state: MasterMovePanelState, width: float,
                 height: float, unit: float, theme: Theme | None, lead_drag: Callable[[], None] | None,
                 result_drag: Callable[[str], None] | None) -> None:
        self.ident, self.spec, self.state = ident, spec, state
        self.width, self.height, self.unit = width, height, unit
        self.theme = theme
        self.lead_drag, self.result_drag = lead_drag, result_drag
        self.visuals = surface_visuals(theme)
        self.result = MasterMovePanelResult()
        self.dl = imgui.get_window_draw_list()
        self.origin = tuple(imgui.get_cursor_screen_pos())

    def act(self, action: str, key: str = "", text: str = "") -> None:
        if not self.result.action:
            self.result.action, self.result.key, self.result.text = action, key, text

    def record(self, key: str) -> Rect:
        rect = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        self.result.rects[key] = rect
        return rect

    def hover(self, key: str, rect: Rect) -> None:
        if not self.result.hovered:
            self.result.hovered, self.result.hovered_rect = key, rect

    def label(self, lo: Point, hi: Point, text: str, *, size: float, color: tuple | None = None,
              align: tuple[float, float] = (0.0, .5)) -> None:
        scene_label(self.dl, lo, hi, text, unit=self.unit, size=size, color=color or self.visuals["text"], align=align)

    def draw(self) -> MasterMovePanelResult:
        unit, origin = self.unit, self.origin
        hi = (origin[0] + self.width, origin[1] + self.height)
        collapsed = self.spec.header.collapsed
        rounding = (12 if collapsed else 14) * unit
        draw_framed_surface(self.dl, origin, hi, theme=self.theme, unit=unit, rounding=rounding)
        reported = draw_floating_header(self.ident, self.spec.header, self.state, origin=origin, width=self.width,
                                        unit=unit, theme=self.theme, rects=self.result.rects,
                                        lead_drag=self.lead_drag, menu_popup=self.ident + "##menu")
        if reported.action:
            self.act(reported.action, reported.key)
        if reported.lead_hovered:
            self.hover("lead", self.result.rects["lead"])
        self.result.dragging, self.result.drag_released = reported.dragging, reported.drag_released
        self.result.drag_delta = reported.drag_delta
        if self.state.dragging:
            draw_smooth_rect(self.dl, origin, hi, imgui.get_color_u32((*self.visuals["accent"][:3], .67)), rounding,
                             2 * unit, target="surfaces")
        top = origin[1] + header_height(collapsed, unit=unit)
        if not collapsed:
            self.body(top)
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((self.width, self.height))
        return self.result

    def body(self, top: float) -> None:
        """Everything below the title bar, in a child that scrolls when the owner caps the height."""
        unit = self.unit
        height = max(1.0, self.origin[1] + self.height - top - _PAD * unit)
        imgui.set_cursor_screen_pos((self.origin[0], top))
        flags = imgui.WindowFlags.NO_BACKGROUND
        if imgui.begin_child(self.ident + ":body", (self.width, height), 0, flags):
            if self.state.scroll_to_top:
                imgui.set_scroll_y(0.0)
                self.state.scroll_to_top = False
            self.dl = imgui.get_window_draw_list()
            x, width = self.origin[0] + _PAD * unit, self.width - 2 * _PAD * unit
            y = imgui.get_cursor_screen_pos()[1]
            start = y
            for block in self.blocks():
                y = block(x, y, width) + _GAP * unit
            imgui.set_cursor_screen_pos((x, start))
            imgui.dummy((1.0, max(1.0, y - start - _GAP * unit)))
        imgui.end_child()
        self.dl = imgui.get_window_draw_list()

    def blocks(self) -> list[Callable[[float, float, float], float]]:
        spec = self.spec
        blocks: list[Callable[[float, float, float], float]] = []
        if spec.compose:
            blocks.append(self.compose)
        blocks.append(self.input)
        if spec.query:
            blocks += [self.ask_rows, self.matches]
            return blocks
        blocks.append(self.advice)
        if spec.quick:
            blocks.append(self.tiles)
        if spec.groups:
            blocks.append(self.all_actions)
        if spec.results:
            blocks.append(self.results)
        return blocks

    # ------------------------------------------------------------ controls

    def icon_box(self, lo: Point, icon: str, tone: tuple | None, *, enabled: bool = True) -> None:
        unit, visuals = self.unit, self.visuals
        side = _ICON_BOX * unit
        hi = (lo[0] + side, lo[1] + side)
        fill = (*tone[:3], .22) if tone is not None else visuals["raised"]
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32(fill), 8 * unit, target="controls")
        tint = (tone if tone is not None else visuals["text"]) if enabled else visuals["disabled"]
        draw_scene_icon(self.dl, lo, hi, icon, (17 * unit, 17 * unit), tint)

    def dot(self, center: Point) -> None:
        self.dl.add_circle_filled(center, 3.5 * self.unit, imgui.get_color_u32(self.visuals["warning"]))

    def row_box(self, lo: Point, hi: Point, *, hovered: bool, highlight: bool = False, dashed: bool = False) -> None:
        unit, visuals = self.unit, self.visuals
        radius = 10 * unit
        fill = visuals["hovered"] if hovered else visuals["raised"]
        if highlight:
            fill = tuple(fill[index] * .8 + visuals["accent"][index] * .2 for index in range(3)) + (1.0,)
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32(fill), radius, target="controls")
        border = visuals["accent"] if highlight or (dashed and hovered) else visuals["border"]
        draw_smooth_rect(self.dl, lo, hi, imgui.get_color_u32((*border[:3], .9 if highlight else .7)), radius,
                         max(1.0, unit), target="controls")

    def key_cap(self, right: float, middle: float, text: str) -> float:
        """A small key cap ending at ``right``; returns its left edge. ``_ENTER`` draws the return arrow,
        which the interface fonts do not carry as a character."""
        unit, visuals = self.unit, self.visuals
        width = 24 * unit if text == _ENTER else max(20 * unit, scene_label_width(text, unit=unit, size=_KEY_SIZE)
                                                     + 10 * unit)
        lo, hi = (right - width, middle - 10 * unit), (right, middle + 10 * unit)
        color = imgui.get_color_u32(visuals["muted"])
        draw_smooth_rect(self.dl, lo, hi, color, 5 * unit, max(1.0, unit), target="controls")
        if text != _ENTER:
            self.label(lo, hi, text, size=_KEY_SIZE, color=visuals["muted"], align=(.5, .5))
            return lo[0]
        # ⏎: down the right side, left along the bottom, an arrowhead at the end.
        x, y, thickness = lo[0] + width * .5, middle, max(1.0, 1.4 * unit)
        corner, tip = (x + 5 * unit, y + 2 * unit), (x - 5 * unit, y + 2 * unit)
        self.dl.add_line((x + 5 * unit, y - 5 * unit), corner, color, thickness)
        self.dl.add_line(corner, tip, color, thickness)
        self.dl.add_line(tip, (tip[0] + 3.5 * unit, tip[1] - 3.5 * unit), color, thickness)
        self.dl.add_line(tip, (tip[0] + 3.5 * unit, tip[1] + 3.5 * unit), color, thickness)
        return lo[0]

    def text_button(self, ident: str, label: str, lo: Point, height: float, *, primary: bool = False) -> bool:
        """A compact one-line button for the advice lines: the main action is accent-filled."""
        unit, visuals = self.unit, self.visuals
        width = scene_label_width(label, unit=unit, size=_SMALL_SIZE) + 24 * unit
        imgui.set_cursor_screen_pos(lo)
        clicked = imgui.invisible_button(ident, (width, height))
        rect = self.record(ident.rsplit(":", 1)[-1])
        hovered = imgui.is_item_hovered()
        fill = visuals["accent"] if primary else (visuals["hovered"] if hovered else visuals["raised"])
        if primary and hovered:
            fill = tuple(min(1.0, value * 1.12) for value in fill[:3]) + (1.0,)
        draw_smooth_rect_filled(self.dl, rect[0], rect[1], imgui.get_color_u32(fill), 8 * unit, target="controls")
        if not primary:
            draw_smooth_rect(self.dl, rect[0], rect[1], imgui.get_color_u32(visuals["border"]), 8 * unit,
                             max(1.0, unit), target="controls")
        self.label(rect[0], rect[1], label, size=_SMALL_SIZE, align=(.5, .5))
        return bool(clicked)

    def section(self, x: float, y: float, width: float, title: str, *, count: str = "", icon: str = "") -> float:
        """A section label; returns the label's right edge."""
        unit, visuals = self.unit, self.visuals
        left = x
        if icon:
            draw_scene_icon(self.dl, (left, y), (left + 18 * unit, y + _SECTION * unit), icon, (16 * unit, 16 * unit),
                            visuals["accent"])
            left += 22 * unit
        title_width = scene_label_width(title, unit=unit, size=_SECTION_SIZE)
        self.label((left, y), (left + title_width + 1, y + _SECTION * unit), title, size=_SECTION_SIZE)
        right = left + title_width
        if count:
            self.label((right + 6 * unit, y), (x + width, y + _SECTION * unit), count, size=_SMALL_SIZE,
                       color=visuals["muted"])
            right += 6 * unit + scene_label_width(count, unit=unit, size=_SMALL_SIZE)
        return right

    # ------------------------------------------------------------ blocks

    def compose(self, x: float, y: float, width: float) -> float:
        unit, visuals = self.unit, self.visuals
        height = _SEGMENT * unit
        lo, hi = (x, y), (x + width, y + height)
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32(visuals["outer"]), 9 * unit, target="controls")
        draw_smooth_rect(self.dl, lo, hi, imgui.get_color_u32(visuals["border"]), 9 * unit, max(1.0, unit),
                         target="controls")
        half = (width - 4 * unit) * .5
        for index, (key, label) in enumerate((("separate", _T("Separately")), ("group", _T("As one group")))):
            item_lo = (x + 2 * unit + index * half, y + 2 * unit)
            imgui.set_cursor_screen_pos(item_lo)
            clicked = imgui.invisible_button(self.ident + ":compose:" + key, (half, height - 4 * unit))
            rect = self.record("compose:" + key)
            selected = self.spec.compose == key
            if selected:
                draw_smooth_rect_filled(self.dl, rect[0], rect[1], imgui.get_color_u32(visuals["accent"]), 7 * unit,
                                        target="controls")
            elif imgui.is_item_hovered():
                draw_smooth_rect_filled(self.dl, rect[0], rect[1], imgui.get_color_u32(visuals["hovered"]), 7 * unit,
                                        target="controls")
            self.label(rect[0], rect[1], label, size=_SECTION_SIZE, align=(.5, .5),
                       color=visuals["text"] if selected else visuals["muted"])
            if clicked and not selected:
                self.act("compose", key)
        return y + height

    def input(self, x: float, y: float, width: float) -> float:
        """One field: typing filters the moves; Enter asks the AI with the text."""
        unit, visuals, state = self.unit, self.visuals, self.state
        height = _INPUT * unit
        lo, hi = (x, y), (x + width, y + height)
        active = state.input_active
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32(visuals["outer"]), 10 * unit, target="controls")
        draw_smooth_rect(self.dl, lo, hi, imgui.get_color_u32(visuals["accent"] if active else visuals["border"]),
                         10 * unit, max(1.0, unit) * (1.5 if active else 1.0), target="controls")
        draw_scene_icon(self.dl, (x + 8 * unit, y), (x + 30 * unit, y + height), "material_symbols/search",
                        (17 * unit, 17 * unit), visuals["muted"])
        field_x = x + 34 * unit
        imgui.set_cursor_screen_pos((field_x, y + (height - _BODY_SIZE * 1.45 * unit) * .5))
        scope = push_text_input()
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (2 * unit, 2 * unit))
        imgui.push_style_color(imgui.Col.FRAME_BG, (0.0, 0.0, 0.0, 0.0))
        imgui.push_style_color(imgui.Col.FRAME_BG_HOVERED, (0.0, 0.0, 0.0, 0.0))
        imgui.push_style_color(imgui.Col.FRAME_BG_ACTIVE, (0.0, 0.0, 0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.FRAME_BORDER_SIZE, 0.0)
        try:
            imgui.set_next_item_width(max(1.0, hi[0] - field_x - 10 * unit))
            if state.focus_input:
                # A focus from / or Ask AI, not a click: the keyboard must come to the field with it.
                request_current_keyboard_focus()
                imgui.set_keyboard_focus_here()
                state.focus_input = False
            flags = imgui.InputTextFlags.ENTER_RETURNS_TRUE | imgui.InputTextFlags.ESCAPE_CLEARS_ALL
            entered, value = imgui.input_text_with_hint(self.ident + ":input", self.spec.hint, self.spec.query, flags)
            self.record("input")
            state.input_active = imgui.is_item_active()
            publish_current_text_input(state.input_active)
            if imgui.is_item_hovered():
                self.hover("input", (lo, hi))
            # Enter asks the AI with the text; Escape clears it first, then leaves the field.
            if entered and value.strip():
                self.act("ask_ai", text=value)
            elif value != self.spec.query:
                self.act("query", text=value)
        finally:
            imgui.pop_style_var(2)
            imgui.pop_style_color(3)
            scope.pop()
        return y + height

    def ask_rows(self, x: float, y: float, width: float) -> float:
        unit, visuals = self.unit, self.visuals
        query = self.spec.query
        rows = (("ask_ai", "material_symbols/auto_awesome", _T("Ask AI: {text}").format(text=query), _ENTER),
                ("ask_agent", "navigation/roles", _T("Send to the Agent: {text}").format(text=query), ""))
        for index, (key, icon, label, cap) in enumerate(rows):
            top = y + index * (_ROW + _ROW_GAP) * unit
            imgui.set_cursor_screen_pos((x, top))
            clicked = imgui.invisible_button(self.ident + ":" + key, (width, _ROW * unit))
            rect = self.record(key)
            self.row_box(rect[0], rect[1], hovered=imgui.is_item_hovered())
            self.icon_box((x + 8 * unit, top + 8 * unit), icon, visuals["accent"])
            right = rect[1][0] - 10 * unit
            if cap:
                right = self.key_cap(right, top + _ROW * unit * .5, cap) - 8 * unit
            self.label((x + 46 * unit, top), (right, top + _ROW * unit), label, size=_BODY_SIZE)
            if clicked:
                self.act(key, text=query)
        return y + _rows_height(2, _ROW, _ROW_GAP, unit)

    def matches(self, x: float, y: float, width: float) -> float:
        unit, visuals = self.unit, self.visuals
        if not self.spec.matches:
            self.label((x, y), (x + width, y + _ROW * unit), _T("No matching moves"), size=_BODY_SIZE,
                       color=visuals["muted"], align=(.5, .5))
            return y + _ROW * unit
        for move in self.spec.matches:
            y = self.list_row(move, x, y, width) + _LIST_GAP * unit
        return y - _LIST_GAP * unit

    def advice(self, x: float, y: float, width: float) -> float:
        """AI suggestions: one line each, or one line saying why there are none."""
        unit, visuals, spec = self.unit, self.visuals, self.spec
        header_bottom = y + _SECTION * unit
        right = self.section(x, y, width, _T("AI suggestions"), icon="material_symbols/auto_awesome")
        self.result.rects["advice"] = ((x, y), (right, header_bottom))
        if mouse_hovering_rect((x, y), (right, header_bottom)):
            self.hover("advice", ((x, y), (right, header_bottom)))
        if spec.advice is AdviceState.ANALYZING:
            draw_loading_spinner(self.dl, (right + 8 * unit, y + 6 * unit), (right + 24 * unit, y + 22 * unit),
                                 unit=unit, theme=self.theme)
        # The live switch at the right, then "another batch" left of it.
        live_label = _T("Live")
        live_width = scene_label_width(live_label, unit=unit, size=_SMALL_SIZE) + 46 * unit
        live_lo = (x + width - live_width, y)
        imgui.set_cursor_screen_pos(live_lo)
        if imgui.invisible_button(self.ident + ":live", (live_width, _SECTION * unit)):
            self.act("live")
        rect = self.record("live")
        if imgui.is_item_hovered():
            self.hover("live", rect)
            draw_smooth_rect_filled(self.dl, rect[0], rect[1], imgui.get_color_u32(visuals["hovered"]), 8 * unit,
                                    target="controls")
        self.label((rect[0][0] + 6 * unit, y), (rect[1][0] - 38 * unit, header_bottom), live_label, size=_SMALL_SIZE,
                   color=visuals["accent"] if spec.live else visuals["muted"])
        draw_switch(self.dl, (rect[1][0] - 36 * unit, y + 5 * unit), spec.live, unit, visuals)
        if spec.advice is AdviceState.READY:
            side = _SECTION * unit
            imgui.set_cursor_screen_pos((live_lo[0] - side - 4 * unit, y))
            if imgui.invisible_button(self.ident + ":next", (side, side)):
                self.act("next")
            rect = self.record("next")
            hovered = imgui.is_item_hovered()
            if hovered:
                self.hover("next", rect)
                draw_smooth_rect_filled(self.dl, rect[0], rect[1], imgui.get_color_u32(visuals["hovered"]), 8 * unit,
                                        target="controls")
            draw_scene_icon(self.dl, rect[0], rect[1], "material_symbols/restart_alt", (17 * unit, 17 * unit),
                            visuals["text"] if hovered else visuals["muted"])
        y = header_bottom + _ROW_GAP * unit
        state = spec.advice
        if state is AdviceState.IDLE:
            return self.get_row(x, y, width)
        if state in {AdviceState.ANALYZING, AdviceState.READY}:
            if state is AdviceState.READY and not spec.suggestions:
                return self.line(x, y, width, _T("Nothing left in this batch"), (_T("Another batch"), "next"))
            for index, suggestion in enumerate(spec.suggestions[:MAX_SUGGESTIONS]):
                y = self.suggestion(suggestion, index, x, y, width) + _ROW_GAP * unit
            if state is AdviceState.ANALYZING:
                for _index in range(MAX_SUGGESTIONS - min(MAX_SUGGESTIONS, len(spec.suggestions))):
                    self.skeleton(x, y, width)
                    y += (_ROW + _ROW_GAP) * unit
            return y - _ROW_GAP * unit
        buttons = {
            AdviceState.CONSENT: ((_T("Turn on"), "consent"), (_T("Cancel"), "consent_cancel")),
            AdviceState.ERROR: ((_T("Retry"), "retry"),),
            AdviceState.NO_MODEL: ((_T("Set up"), "settings"),),
            AdviceState.LIMIT: ((_T("Ask once"), "ask_once"),),
            AdviceState.WAITING: (),
        }[state]
        tone = {AdviceState.ERROR: visuals["danger"], AdviceState.NO_MODEL: visuals["warning"],
                AdviceState.LIMIT: visuals["warning"]}.get(state)
        return self.line(x, y, width, spec.advice_line, *buttons, tone=tone,
                         busy=state is AdviceState.WAITING)

    def get_row(self, x: float, y: float, width: float) -> float:
        unit, visuals = self.unit, self.visuals
        imgui.set_cursor_screen_pos((x, y))
        clicked = imgui.invisible_button(self.ident + ":advise", (width, _ROW * unit))
        rect = self.record("advise")
        hovered = imgui.is_item_hovered()
        self.row_box(rect[0], rect[1], hovered=hovered, dashed=True)
        label = _T("Get suggestions")
        label_width = scene_label_width(label, unit=unit, size=_BODY_SIZE)
        left = x + (width - label_width - 26 * unit) * .5
        draw_scene_icon(self.dl, (left, y), (left + 20 * unit, y + _ROW * unit), "material_symbols/auto_awesome",
                        (17 * unit, 17 * unit), visuals["accent"])
        self.label((left + 26 * unit, y), (x + width, y + _ROW * unit), label, size=_BODY_SIZE)
        if clicked:
            self.act("advise")
        return y + _ROW * unit

    def line(self, x: float, y: float, width: float, text: str, *buttons: tuple[str, str], tone: tuple | None = None,
             busy: bool = False) -> float:
        """One framed line: a short sentence and up to two compact buttons at its right."""
        unit, visuals = self.unit, self.visuals
        height = _ROW * unit
        lo, hi = (x, y), (x + width, y + height)
        frame = tone or visuals["border"]
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32((*frame[:3], .1 if tone else .0)), 10 * unit,
                                target="controls")
        draw_smooth_rect(self.dl, lo, hi, imgui.get_color_u32((*frame[:3], .75)), 10 * unit, max(1.0, unit),
                         target="controls")
        right = hi[0] - 6 * unit
        button_height = 32 * unit
        for index, (label, key) in reversed(tuple(enumerate(buttons))):
            button_width = scene_label_width(label, unit=unit, size=_SMALL_SIZE) + 24 * unit
            if self.text_button(self.ident + ":" + key, label, (right - button_width, y + (height - button_height) * .5),
                                button_height, primary=index == 0):
                self.act(key)
            right -= button_width + 6 * unit
        left = x + 12 * unit
        if busy:
            draw_loading_spinner(self.dl, (left, y + 13 * unit), (left + 18 * unit, y + 31 * unit), unit=unit,
                                 theme=self.theme)
            left += 26 * unit
        self.label((left, y), (right, y + height), text, size=_SMALL_SIZE + 1)
        return y + height

    def suggestion(self, suggestion: MoveSuggestion, index: int, x: float, y: float, width: float) -> float:
        unit, visuals = self.unit, self.visuals
        height = _ROW * unit
        lo, hi = (x, y), (x + width, y + height)
        # The cross shows while the row is hovered; holding it down must keep it submitted, or the click is lost.
        hovered = mouse_hovering_rect(lo, hi, allow_when_blocked_by_active_item=True)
        right = hi[0] - 10 * unit
        middle = y + height * .5
        # Hovered, a cross replaces the Enter cap. It is submitted before the row, so it takes the
        # pointer there and never runs the suggestion.
        dismissed = False
        cross = None
        if hovered:
            side = 24 * unit
            imgui.set_cursor_screen_pos((right - side, middle - side * .5))
            dismissed = imgui.invisible_button(self.ident + ":dismiss:" + suggestion.key, (side, side))
            cross = self.record("dismiss:" + suggestion.key)
            if imgui.is_item_hovered():
                self.hover("dismiss:" + suggestion.key, cross)
        imgui.set_cursor_screen_pos(lo)
        clicked = imgui.invisible_button(self.ident + ":suggestion:" + suggestion.key, (width, height))
        rect = self.record("suggestion:" + suggestion.key)
        self.row_box(rect[0], rect[1], hovered=hovered, highlight=index == 0)
        tone = {"generate": visuals["warning"], "agent": visuals["accent"],
                "local": visuals["success"]}.get(suggestion.route, visuals["accent"])
        self.icon_box((x + 8 * unit, y + 8 * unit), suggestion.icon, tone)
        if cross is not None:
            cross_hovered = self.result.hovered == "dismiss:" + suggestion.key
            if cross_hovered:
                draw_smooth_rect_filled(self.dl, cross[0], cross[1], imgui.get_color_u32(visuals["border"]), 7 * unit,
                                        target="controls")
            draw_scene_icon(self.dl, cross[0], cross[1], "material_symbols/close", (14 * unit, 14 * unit),
                            visuals["text"] if cross_hovered else visuals["muted"])
            right = cross[0][0] - 8 * unit
        elif index == 0:
            right = self.key_cap(right, middle, _ENTER) - 8 * unit
        if suggestion.quote:
            self.dot((right - 4 * unit, middle))
            right -= 14 * unit
        self.label((x + 46 * unit, y), (right, y + height), suggestion.title, size=_BODY_SIZE)
        if hovered:
            self.hover("suggestion:" + suggestion.key, rect)
        if dismissed:
            self.act("dismiss", suggestion.key)
        elif clicked:
            self.act("suggestion", suggestion.key)
        return y + height

    def skeleton(self, x: float, y: float, width: float) -> None:
        unit, visuals = self.unit, self.visuals
        lo, hi = (x, y), (x + width, y + _ROW * unit)
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32(visuals["raised"]), 10 * unit, target="controls")
        phase = (imgui.get_time() / 1.3) % 1.0
        span = width * .4
        left = x - span + (width + span) * phase
        band_lo, band_hi = (max(x, left), y), (min(x + width, left + span), y + _ROW * unit)
        if band_hi[0] > band_lo[0]:
            draw_smooth_rect_filled(self.dl, band_lo, band_hi, imgui.get_color_u32((*visuals["hovered"][:3], .9)),
                                    10 * unit, target="controls")

    def tiles(self, x: float, y: float, width: float) -> float:
        unit, visuals = self.unit, self.visuals
        self.section(x, y, width, _T("Quick moves"))
        y += _SECTION * unit
        tile_width = (width - (_TILE_COLUMNS - 1) * _TILE_GAP * unit) / _TILE_COLUMNS
        for index, move in enumerate(self.spec.quick):
            column, row = index % _TILE_COLUMNS, index // _TILE_COLUMNS
            lo = (x + column * (tile_width + _TILE_GAP * unit), y + row * (_TILE + _TILE_GAP) * unit)
            imgui.set_cursor_screen_pos(lo)
            imgui.begin_disabled(not move.enabled)
            try:
                clicked = imgui.invisible_button(self.ident + ":tile:" + move.key, (tile_width, _TILE * unit))
            finally:
                imgui.end_disabled()
            rect = self.record("tile:" + move.key)
            hovered = imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED)
            if hovered:
                self.hover("move:" + move.key, rect)
            self.row_box(rect[0], rect[1], hovered=hovered and move.enabled, highlight=move.running)
            tint = visuals["text"] if move.enabled else visuals["disabled"]
            draw_scene_icon(self.dl, (lo[0], lo[1] + 8 * unit), (lo[0] + tile_width, lo[1] + 34 * unit), move.icon,
                            (22 * unit, 22 * unit), tint)
            self.label((lo[0] + 4 * unit, lo[1] + 34 * unit), (lo[0] + tile_width - 4 * unit, lo[1] + 58 * unit),
                       move.label, size=_TILE_SIZE, color=tint, align=(.5, .5))
            if move.running:
                draw_loading_spinner(self.dl, (rect[1][0] - 18 * unit, lo[1] + 5 * unit),
                                     (rect[1][0] - 5 * unit, lo[1] + 18 * unit), unit=unit, theme=self.theme)
            elif move.quote:
                self.dot((rect[1][0] - 9 * unit, lo[1] + 9 * unit))
            if hovered or self.spec.keys_shown:
                self.label((lo[0] + 6 * unit, lo[1] + 3 * unit), (lo[0] + 20 * unit, lo[1] + 17 * unit),
                           str(index + 1), size=_KEY_SIZE, color=visuals["muted"])
            if clicked and move.enabled:
                self.act("move", move.key)
        return y + _tiles_height(len(self.spec.quick), unit)

    def all_actions(self, x: float, y: float, width: float) -> float:
        unit, visuals, spec = self.unit, self.visuals, self.spec
        imgui.set_cursor_screen_pos((x - 4 * unit, y))
        if imgui.invisible_button(self.ident + ":all", (width + 8 * unit, _SECTION * unit)):
            self.act("all")
        rect = self.record("all")
        hovered = imgui.is_item_hovered()
        if hovered:
            draw_smooth_rect_filled(self.dl, rect[0], rect[1], imgui.get_color_u32(visuals["hovered"]), 8 * unit,
                                    target="controls")
        self.section(x, y, width, _T("All moves"), count=str(spec.all_count) if spec.all_count else "")
        draw_scene_icon(self.dl, (x + width - 24 * unit, y), (x + width, y + _SECTION * unit),
                        "material_symbols/expand_less" if spec.all_open else "material_symbols/expand_more",
                        (20 * unit, 20 * unit), visuals["text"] if hovered else visuals["muted"])
        y += _SECTION * unit
        if not spec.all_open:
            return y
        for group in spec.groups:
            self.label((x + 2 * unit, y), (x + width, y + _GROUP_TITLE * unit), group.title, size=_SMALL_SIZE,
                       color=visuals["muted"])
            y += _GROUP_TITLE * unit
            for move in group.moves:
                y = self.list_row(move, x, y, width) + _LIST_GAP * unit
        return y

    def list_row(self, move: MoveTile, x: float, y: float, width: float) -> float:
        """Icon, name, the amber dot for priced moves and ☆ to keep it among the quick moves."""
        unit, visuals = self.unit, self.visuals
        height = _LIST_ROW * unit
        lo, hi = (x, y), (x + width, y + height)
        # Like the suggestion's cross, the star stays submitted while it is held down.
        hovered = mouse_hovering_rect(lo, hi, allow_when_blocked_by_active_item=True)
        if hovered:
            # Under the star, which is drawn next.
            draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32(visuals["hovered"]), 9 * unit,
                                    target="controls")
        star_side = 28 * unit
        star_lo = (hi[0] - 6 * unit - star_side, y + (height - star_side) * .5)
        right = star_lo[0] - 6 * unit
        starred = False
        if hovered or move.favorite:
            imgui.set_cursor_screen_pos(star_lo)
            starred = imgui.invisible_button(self.ident + ":favorite:" + move.key, (star_side, star_side))
            star = self.record("favorite:" + move.key)
            star_hovered = imgui.is_item_hovered()
            if star_hovered:
                draw_smooth_rect_filled(self.dl, star[0], star[1], imgui.get_color_u32(visuals["border"]), 7 * unit,
                                        target="controls")
            self.label(star[0], star[1], "★" if move.favorite else "☆", size=_BODY_SIZE,
                       color=visuals["warning"] if move.favorite else visuals["muted"], align=(.5, .5))
        imgui.set_cursor_screen_pos(lo)
        imgui.begin_disabled(not move.enabled)
        try:
            clicked = imgui.invisible_button(self.ident + ":row:" + move.key, (max(1.0, right - x), height))
        finally:
            imgui.end_disabled()
        self.record("row:" + move.key)
        if hovered:
            self.hover("move:" + move.key, (lo, hi))
        self.icon_box((x + 6 * unit, y + (height - _ICON_BOX * unit) * .5), move.icon, None, enabled=move.enabled)
        if move.quote:
            self.dot((right - 4 * unit, y + height * .5))
            right -= 14 * unit
        self.label((x + 44 * unit, y), (right, y + height), move.label, size=_BODY_SIZE,
                   color=visuals["text"] if move.enabled else visuals["disabled"])
        if starred:
            self.act("favorite", move.key)
        elif clicked and move.enabled:
            self.act("move", move.key)
        return y + height

    def results(self, x: float, y: float, width: float) -> float:
        """What the panel just made, as thumbnails that drag like assets, and the folder."""
        unit, visuals = self.unit, self.visuals
        height = _RESULTS * unit
        lo, hi = (x, y), (x + width, y + height)
        success = visuals["success"]
        draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32((*success[:3], .1)), 10 * unit, target="controls")
        draw_smooth_rect(self.dl, lo, hi, imgui.get_color_u32((*success[:3], .55)), 10 * unit, max(1.0, unit),
                         target="controls")
        label = _T("Just done")
        label_width = scene_label_width(label, unit=unit, size=_SMALL_SIZE + 1)
        self.label((x + 12 * unit, y), (x + 12 * unit + label_width + 1, y + height), label, size=_SMALL_SIZE + 1,
                   color=success)
        left = x + 22 * unit + label_width
        thumb_size = (54 * unit, 32 * unit)
        for item in self.spec.results[:3]:
            thumb_lo = (left, y + (height - thumb_size[1]) * .5)
            imgui.set_cursor_screen_pos(thumb_lo)
            imgui.invisible_button(self.ident + ":result:" + item.key, thumb_size)
            rect = self.record("result:" + item.key)
            if imgui.is_item_hovered():
                self.hover("result:" + item.key, rect)
            if self.result_drag is not None:
                self.result_drag(item.key)
            draw_thumb(self.dl, rect[0], rect[1], item.thumb, unit, visuals, rounding=6.0)
            left += thumb_size[0] + 8 * unit
        side = 32 * unit
        imgui.set_cursor_screen_pos((hi[0] - 6 * unit - side, y + (height - side) * .5))
        if imgui.invisible_button(self.ident + ":folder", (side, side)):
            self.act("folder")
        rect = self.record("folder")
        hovered = imgui.is_item_hovered()
        if hovered:
            self.hover("folder", rect)
            draw_smooth_rect_filled(self.dl, rect[0], rect[1], imgui.get_color_u32(visuals["hovered"]), 8 * unit,
                                    target="controls")
        draw_scene_icon(self.dl, rect[0], rect[1], "material_symbols/folder", (18 * unit, 18 * unit),
                        visuals["text"] if hovered else visuals["muted"])
        return y + height


def draw_master_move_panel(ident: str, spec: MasterMovePanelSpec, state: MasterMovePanelState, *, width: float,
                           height: float, unit: float = 1.0, theme: Theme | None = None,
                           lead_drag: Callable[[], None] | None = None,
                           result_drag: Callable[[str], None] | None = None) -> MasterMovePanelResult:
    """Draw at the current cursor inside the owner's window; report one action, what is hovered and the drag.

    ``lead_drag`` runs right after the title's thumbnail item and
    ``result_drag`` after each result thumbnail, so the owner can make them
    asset drag sources.
    """
    return _Painter(ident, spec, state, width, height, unit, theme, lead_drag, result_drag).draw()


__all__ = ["AdviceState", "MAX_SUGGESTIONS", "MasterMovePanelResult", "MasterMovePanelSpec", "MasterMovePanelState",
           "MoveGroup", "MoveResult", "MoveSuggestion", "MoveTile", "draw_master_move_panel",
           "master_move_panel_height"]
