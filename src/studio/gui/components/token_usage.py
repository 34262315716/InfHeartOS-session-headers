"""Token disclosures at the approved compact metadata density.

The feature and gallery share these renderers. Owners supply immutable values,
fonts and display density; native items/popups own interaction. Geometry is
published in ``state.rects`` for native acceptance and accessibility hosts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Literal

from slimgui import imgui

from ..app.themes import Theme, get_theme
from ..app.themes.scheme import Color
from ..control_glyphs import draw_control_glyph
from ..display_scale import ui_unit
from ..line_break import first_fitting
from ..tooltip import request_item_tooltip
from ..typography import (TextRole, TOKEN_LABEL, TOKEN_NOTE, TOKEN_ROW, TOKEN_TITLE,
                          TOKEN_VALUE, TOKEN_CONTEXT, TOKEN_TOTAL, font_px)
from ....i18n import _T

if TYPE_CHECKING:
    from ..app.renderer import FontManager

Point = tuple[float, float]
Rect = tuple[Point, Point]
Tone = Literal["text", "muted", "faint", "accent", "success"]


@dataclass(frozen=True)
class TokenUsageFonts:
    medium: imgui.Font | None = None
    strong: imgui.Font | None = None
    unit: float = 1.0

    @property
    def layout_unit(self) -> float:
        style = imgui.get_style()
        return self.unit * style.font_scale_main * style.font_scale_dpi

    @classmethod
    def from_manager(cls, manager: FontManager, screen_scale: float) -> TokenUsageFonts:
        return cls(manager.medium_font, manager.bold_font, ui_unit(screen_scale))


@dataclass(frozen=True)
class TokenMetric:
    label: str
    value: str
    note: str = ""
    tone: Tone = "text"
    nested: bool = False
    marker: Tone | None = None


@dataclass(frozen=True)
class FooterLabel:
    """A footer trigger's caption and value; the caption hides first when space runs out."""
    caption: str = ""
    value: str = ""
    unit: str = ""

    def text(self, caption: bool = True, unit: bool = True) -> str:
        parts = (self.caption if caption else "", self.value, self.unit if unit else "")
        return " ".join(part for part in parts if part)


@dataclass(frozen=True)
class TokenUsageView:
    compact: str = ""
    title: str = ""
    metrics: tuple[TokenMetric, ...] = ()
    notes: tuple[str, ...] = ()
    speed: str = ""
    speed_kind: str = ""
    input_value: str = ""
    output_value: str = ""
    total_value: str = ""
    request_label: str = ""
    coverage: str = ""
    rows: tuple[TokenMetric, ...] = ()
    cache_ratio: str = "—"
    stack: tuple[float, float, float] | None = None
    timing: str = ""
    speed_note: str = ""
    live: bool = False
    footer: FooterLabel = FooterLabel()


@dataclass(frozen=True)
class TokenContextView:
    compact: str = ""
    ratio: float | None = None
    metrics: tuple[TokenMetric, ...] = ()
    notes: tuple[str, ...] = ()
    busy: bool = False
    can_compact: bool = False
    status: str = ""
    current: str = "—"
    window: str = "—"
    budget_ratio: float | None = None
    budget_label: str = ""
    title: str = ""
    command_hint: str = ""
    footer: FooterLabel = FooterLabel()


@dataclass
class TokenUsageState:
    expanded: set[str] = field(default_factory=set)
    rects: dict[str, Rect] = field(default_factory=dict)
    theme: Theme | None = None
    colors: dict[str, Color] = field(default_factory=dict)
    shown_popups: dict[str, TokenUsageView | TokenContextView] = field(default_factory=dict)
    popup_heights: dict[str, float] = field(default_factory=dict)
    opened_popup: bool = False
    fonts: TokenUsageFonts | None = None
    measurements: dict[tuple, Point] = field(default_factory=dict)

    def resolve(self) -> dict[str, Color]:
        theme = get_theme()
        if theme is not self.theme:
            self.theme = theme
            p = theme.palette
            self.colors = {"text": p.text, "muted": p.text_muted, "faint": p.text_disabled,
                "accent": p.accent, "success": p.success, "surface": p.surface_raised,
                "hover": p.surface_hovered, "button": theme.controls.buttons.secondary.fill.normal,
                "border": p.border, "line": p.divider, "warning": p.warning}
        return self.colors

    def measure(self, fonts: TokenUsageFonts, role: TextRole, text: str, wrap: float = 0) -> Point:
        if (self.fonts is None or fonts.medium is not self.fonts.medium
                or fonts.strong is not self.fonts.strong or fonts.unit != self.fonts.unit):
            self.fonts = fonts
            self.measurements.clear()
        imgui.push_font(fonts.strong if role.heavy else fonts.medium, font_px(role, fonts.unit))
        try:
            key = (role, imgui.get_font_size(), text, wrap)
            result = self.measurements.get(key)
            if result is None:
                result = tuple(imgui.calc_text_size(text, False, wrap))
                if len(self.measurements) > 512:
                    self.measurements.clear()
                self.measurements[key] = result
            return result
        finally:
            imgui.pop_font()


# Footer collapse stages, fullest first: (context caption, session caption, session unit, session shown).
_FOOTER_STAGES = ((True, True, True, True), (True, True, False, True), (True, False, False, True),
                  (False, False, False, True), (False, False, False, False))
_FOOTER_HEIGHT = 31.0
_RING = 13.0


@dataclass(frozen=True)
class FooterLayout:
    context: str
    session: str
    context_width: float
    session_width: float


def _footer_layout(fonts: TokenUsageFonts, width: float, context: FooterLabel, session: FooterLabel,
                   state: TokenUsageState) -> FooterLayout:
    """One row always: captions, the unit and then the session total give way, never wrap."""
    u = fonts.layout_unit
    # Ring, its gap, the chevron and the trigger's inner padding.
    context_chrome = (7 + _RING + 6 + 26) * u
    session_chrome = (7 + 26) * u

    def measure(stage: tuple[bool, bool, bool, bool]) -> FooterLayout:
        context_text = context.text(caption=stage[0])
        session_text = session.text(caption=stage[1], unit=stage[2]) if stage[3] else ""
        cw = state.measure(fonts, TOKEN_LABEL, context_text)[0] + context_chrome
        sw = state.measure(fonts, TOKEN_LABEL, session_text)[0] + session_chrome if session_text else 0.0
        return FooterLayout(context_text, session_text, cw, sw)

    stages = tuple(measure(stage) for stage in _FOOTER_STAGES)
    return first_fitting(stages, lambda stage: stage.context_width + stage.session_width + 4 * u <= width)


def footer_height(fonts: TokenUsageFonts | None = None) -> float:
    """The footer is a single row at every width."""
    fonts = fonts or TokenUsageFonts()
    return _FOOTER_HEIGHT * fonts.layout_unit


def _ring(center: Point, radius: float, ratio: float | None, colors: dict[str, Color], u: float) -> None:
    """Context fill as a ring: accent, warning above 70 %, danger-like warning tint above 90 %."""
    dl = imgui.get_window_draw_list()
    dl.add_circle(center, radius, imgui.get_color_u32(colors["border"]), 32, 2.2 * u)
    if ratio is None or ratio <= 0:
        return
    fill = min(1.0, ratio)
    tone = colors["accent"] if fill < .7 else colors["warning"]
    start = -math.pi / 2
    dl.path_clear()
    dl.path_arc_to(center, radius, start, start + math.tau * max(fill, .02), 32)
    dl.path_stroke(imgui.get_color_u32(tone), 0, 2.2 * u)


def _text(pos: Point, text: str, fonts: TokenUsageFonts, role: TextRole, color: Color,
          state: TokenUsageState, *, wrap: float = 0, rect_key: str = "") -> Point:
    size = state.measure(fonts, role, text, wrap)
    imgui.push_font(fonts.strong if role.heavy else fonts.medium, font_px(role, fonts.unit))
    try:
        imgui.get_window_draw_list().add_text(imgui.get_font(), imgui.get_font_size(), pos,
            imgui.get_color_u32(color), text, wrap_width=wrap)
    finally:
        imgui.pop_font()
    if rect_key:
        state.rects[rect_key] = (pos, (pos[0] + size[0], pos[1] + size[1]))
    return size


def _line(x: float, y: float, width: float, color: Color) -> None:
    imgui.get_window_draw_list().add_line((x, y), (x + width, y), imgui.get_color_u32(color))


def _fill(rect: Rect, color: Color, radius: float = 0) -> None:
    imgui.get_window_draw_list().add_rect_filled(*rect, imgui.get_color_u32(color), radius)


def _glyph(name: str, rect: Rect, color: Color) -> None:
    draw_control_glyph(imgui.get_window_draw_list(), name, *rect, color,
                       icon_size=min(rect[1][0] - rect[0][0], rect[1][1] - rect[0][1]))


def _item(key: str, rect: Rect, state: TokenUsageState) -> bool:
    imgui.set_cursor_screen_pos(rect[0])
    clicked = imgui.invisible_button(key, (max(1, rect[1][0] - rect[0][0]), max(1, rect[1][1] - rect[0][1])))
    state.rects[key] = rect
    return clicked


def _definition_rows(key: str, rows: tuple[TokenMetric, ...], x: float, y: float, width: float,
                     fonts: TokenUsageFonts, state: TokenUsageState) -> float:
    u, colors = fonts.layout_unit, state.resolve()
    for index, row in enumerate(rows):
        role = TOKEN_LABEL if row.nested else TOKEN_ROW
        value_w, value_h = state.measure(fonts, role, row.value)
        inset = 13 * u if row.nested else 11 * u if row.marker else 0
        if row.marker:
            _fill(((x, y + 5 * u), (x + 5 * u, y + 10 * u)), colors[row.marker], 2 * u)
        label_w = max(1, width - inset - value_w - 12 * u)
        if label_w < width * .3:
            # A genuinely narrow popup keeps a whole numeric value on its own line.
            label_h = _text((x + inset, y), row.label, fonts, role, colors["muted"], state,
                           wrap=max(1, width - inset), rect_key=f"{key}:row:{index}:label")[1]
            y += label_h + 3 * u
        else:
            label_h = _text((x + inset, y), row.label, fonts, role, colors["muted"], state,
                           wrap=label_w, rect_key=f"{key}:row:{index}:label")[1]
        _text((x + width - value_w, y), row.value, fonts, role, colors[row.tone], state,
              rect_key=f"{key}:row:{index}:value")
        y += max(label_h, value_h) + 7 * u
    return y


def _notes(key: str, notes: tuple[str, ...], x: float, y: float, width: float,
           fonts: TokenUsageFonts, state: TokenUsageState) -> float:
    if not notes:
        return y
    colors = state.resolve()
    y += _text((x, y), notes[0], fonts, TOKEN_LABEL, colors["muted"], state, wrap=width)[1]
    if len(notes) > 1:
        note_h = state.measure(fonts, TOKEN_LABEL, notes[0], width)[1]
        rect = ((x, y - note_h), (x + width, y))
        imgui.set_cursor_screen_pos(rect[0])
        imgui.dummy((width, note_h))
        state.rects[key + ":notes"] = rect
        if imgui.is_item_hovered():
            request_item_tooltip("\n\n".join(notes[1:]))
    return y


def _reply_card(key: str, view: TokenUsageView, x: float, y: float, width: float,
                fonts: TokenUsageFonts, state: TokenUsageState) -> float:
    u, colors = fonts.layout_unit, state.resolve()
    width = min(width, 630 * u)
    # CSS content starts after its 1 px border as well as the 14 px padding.
    pad, gap = 15 * u, 12 * u
    inner = max(1, width - pad * 2)
    columns = 3 if inner >= 440 * u else 2 if inner >= 170 * u else 1
    maximum_value = max((state.measure(fonts, TOKEN_VALUE, metric.value)[0] for metric in view.metrics), default=0)
    if (inner - gap * (columns - 1)) / columns < maximum_value:
        columns = max(1, min(columns, int((inner + gap) / max(1, maximum_value + gap))))
    col_width = (inner - gap * (columns - 1)) / columns
    header_h = max(state.measure(fonts, TOKEN_LABEL, view.title)[1],
                   state.measure(fonts, TOKEN_NOTE, view.request_label)[1])
    head_wrap = state.measure(fonts, TOKEN_LABEL, view.title)[0] + state.measure(fonts, TOKEN_NOTE, view.request_label)[0] + 12 * u > inner
    header_h += state.measure(fonts, TOKEN_NOTE, view.request_label)[1] if head_wrap and view.request_label else 0
    labels = [state.measure(fonts, TOKEN_LABEL, metric.label, col_width)[1] for metric in view.metrics]
    row_labels = [max(labels[i:i + columns]) for i in range(0, len(labels), columns)]
    value_height = max(30.6 * u, state.measure(fonts, TOKEN_VALUE, "0")[1])
    cell_heights = []
    for index, metric in enumerate(view.metrics):
        height = row_labels[index // columns] + 3 * u + value_height
        if metric.note:
            height += state.measure(fonts, TOKEN_NOTE, metric.note, col_width)[1] + 2 * u
        cell_heights.append(height)
    rows = [max(cell_heights[i:i + columns]) for i in range(0, len(cell_heights), columns)]
    metrics_height = sum(rows) + max(0, len(rows) - 1) * 15 * u
    foot = view.notes[0] if view.notes else view.coverage
    foot_h = state.measure(fonts, TOKEN_LABEL, foot, inner)[1] if foot else 0
    timing_h = state.measure(fonts, TOKEN_NOTE, view.timing, inner)[1] + 7 * u if view.timing else 0
    caption_h = state.measure(fonts, TOKEN_NOTE, view.speed_note, inner)[1] + 5 * u if view.speed_note else 0
    height = 13 * u + header_h + 21 * u + metrics_height + 24 * u + foot_h + timing_h + caption_h + 10 * u
    rect = ((x, y), (x + width, y + height))
    _fill(rect, colors["surface"], 9 * u)
    imgui.get_window_draw_list().add_rect(*rect, imgui.get_color_u32(colors["border"]), 9 * u)
    state.rects[key + ":card"] = rect
    px, py = x + pad, y + 13 * u
    _text((px, py), view.title, fonts, TOKEN_LABEL, colors["muted"], state)
    rw, rh = state.measure(fonts, TOKEN_NOTE, view.request_label)
    _text((px if head_wrap else x + width - pad - rw, py + header_h - rh), view.request_label,
          fonts, TOKEN_NOTE, colors["faint"], state)
    py += header_h + 11 * u
    _line(px, py, inner, colors["line"])
    py += 10 * u
    for index, metric in enumerate(view.metrics):
        column = index % columns
        if index and not column:
            py += rows[index // columns - 1] + 15 * u
        mx = px + column * (col_width + gap)
        mh = _text((mx, py), metric.label, fonts, TOKEN_LABEL, colors["muted"], state,
                   wrap=col_width, rect_key=f"{key}:metric:{index}:label")[1]
        value_y = py + row_labels[index // columns] + 3 * u
        vh = _text((mx, value_y), metric.value, fonts, TOKEN_VALUE, colors[metric.tone], state,
                   rect_key=f"{key}:metric:{index}:value")[1]
        if metric.note:
            _text((mx, value_y + value_height + 2 * u), metric.note, fonts, TOKEN_NOTE, colors["faint"], state, wrap=col_width)
    py = y + 13 * u + header_h + 21 * u + metrics_height + 14 * u
    _line(px, py, inner, colors["line"])
    py += 10 * u
    _text((px, py), foot, fonts, TOKEN_LABEL, colors["muted"], state, wrap=inner)
    if view.timing:
        _text((px, py + foot_h + 7 * u), view.timing, fonts, TOKEN_NOTE, colors["faint"], state, wrap=inner)
    if view.speed_note:
        _text((px, py + foot_h + timing_h + 5 * u), view.speed_note, fonts, TOKEN_NOTE, colors["faint"], state, wrap=inner)
    if len(view.notes) > 1:
        rect = ((px, py), (px + inner, py + foot_h))
        imgui.set_cursor_screen_pos(rect[0])
        imgui.dummy((inner, foot_h))
        state.rects[key + ":accounting"] = rect
        if imgui.is_item_hovered():
            request_item_tooltip("\n\n".join(view.notes[1:]))
    return height


def draw_usage_row(key: str, view: TokenUsageView, state: TokenUsageState,
                   *, fonts: TokenUsageFonts | None = None) -> bool:
    """Inline metadata wraps whole fields, including its trailing details action."""
    fonts = fonts or TokenUsageFonts()
    u, colors = fonts.layout_unit, state.resolve()
    x, y = tuple(imgui.get_cursor_screen_pos())
    width = max(1, imgui.get_content_region_avail()[0])
    parts = ((view.speed or view.compact, view.speed_kind, "pulse", "accent" if view.live else "muted"),
             (_T("Input") + " " + view.input_value, "", "", "muted"),
             (_T("Output") + " " + view.output_value, "", "", "muted"),
             (_T("Details"), "", "chevron_up" if key in state.expanded else "chevron_down", "muted"))
    if not view.input_value:
        parts = (parts[0], parts[-1])
    placements: list[tuple[float, float, float, str, str, str, str]] = []
    px, py, line_h = x, y, 25 * u
    for label, suffix, icon, tone in parts:
        tw = state.measure(fonts, TOKEN_LABEL, label)[0]
        sw = state.measure(fonts, TOKEN_NOTE, suffix)[0] + 4 * u if suffix else 0
        pw = tw + sw + (17 * u if icon else 0)
        if px > x and px + pw > x + width:
            px, py = x, py + line_h
        placements.append((px, py, pw, label, suffix, icon, tone))
        px += pw + 12 * u
    height = py - y + line_h
    changed = _item(key, ((x, y), (x + width, y + height)), state)
    for index, (px, py, pw, label, suffix, icon, tone) in enumerate(placements):
        text_h = state.measure(fonts, TOKEN_LABEL, label)[1]
        ty = py + (line_h - text_h) * .5
        ix = px if index == 0 else px + pw - 12 * u
        if icon:
            _glyph(icon, ((ix, py + 6 * u), (ix + 12 * u, py + 18 * u)), colors["faint"])
        tx = px + (17 * u if icon and index == 0 else 0)
        tw = _text((tx, ty), label, fonts, TOKEN_LABEL, colors[tone], state,
                   rect_key=f"{key}:inline:{index}")[0]
        if suffix:
            sh = state.measure(fonts, TOKEN_NOTE, suffix)[1]
            _text((tx + tw + 4 * u, ty + text_h - sh), suffix, fonts, TOKEN_NOTE, colors["faint"], state)
    if changed:
        if key in state.expanded:
            state.expanded.remove(key)
        else:
            state.expanded.add(key)
    if key in state.expanded:
        height += 10 * u
        height += _reply_card(key, view, x, y + height, width, fonts, state)
    imgui.set_cursor_screen_pos((x, y))
    imgui.dummy((width, height))
    return changed


def _popup_header(key: str, title: str, fonts: TokenUsageFonts, state: TokenUsageState) -> tuple[float, float, float]:
    colors, u = state.resolve(), fonts.layout_unit
    x, y = tuple(imgui.get_cursor_screen_pos())
    width = imgui.get_content_region_avail()[0]
    side = 24 * u
    rect = ((x + width - side, y), (x + width, y + side))
    if _item(key + ":close", rect, state):
        imgui.close_current_popup()
    _glyph("close", ((rect[0][0] + 5 * u, y + 5 * u), (rect[1][0] - 5 * u, y + 19 * u)), colors["muted"])
    title_h = _text((x, y + 2 * u), title, fonts, TOKEN_TITLE, colors["text"], state,
                    wrap=max(1, width - side - 6 * u))[1]
    return x, y + max(side, title_h + 2 * u) + 9 * u, width


def _context_popup(key: str, view: TokenContextView, fonts: TokenUsageFonts, state: TokenUsageState) -> str:
    u, colors = fonts.layout_unit, state.resolve()
    x, y, width = _popup_header(key, view.title or _T("Context window"), fonts, state)
    big = state.measure(fonts, TOKEN_CONTEXT, view.current)
    _text((x, y), view.current, fonts, TOKEN_CONTEXT, colors["text"], state, rect_key=key + ":current")
    suffix = "/ " + view.window + " tok"
    sw, sh = state.measure(fonts, TOKEN_ROW, suffix)
    percent = f"{view.ratio:.0%}" if view.ratio is not None else "—"
    pw, ph = state.measure(fonts, TOKEN_TITLE, percent)
    if big[0] + sw + pw + 15 * u > width:
        y += big[1] + 3 * u
        sx, row_h = x, max(sh, ph)
    else:
        sx, row_h = x + big[0] + 5 * u, big[1]
    _text((sx, y + max(0, row_h - sh)), suffix, fonts, TOKEN_ROW, colors["muted"], state, rect_key=key + ":window")
    _text((x + width - pw, y + max(0, row_h - ph)), percent, fonts, TOKEN_TITLE, colors["accent"], state)
    y += row_h + 10 * u
    meter = ((x, y), (x + width, y + 6 * u))
    _fill(meter, colors["border"], 3 * u)
    if view.ratio is not None:
        _fill((meter[0], (x + width * min(1, max(0, view.ratio)), meter[1][1])), colors["accent"], 3 * u)
    if view.budget_ratio is not None:
        bx = x + width * min(1, max(0, view.budget_ratio))
        imgui.get_window_draw_list().add_line((bx, y - 3 * u), (bx, y + 9 * u), imgui.get_color_u32(colors["muted"]))
    state.rects[key + ":meter"] = meter
    y += 13 * u
    _text((x, y), _T("Local estimate"), fonts, TOKEN_NOTE, colors["muted"], state)
    bw = state.measure(fonts, TOKEN_NOTE, view.budget_label)[0]
    _text((x + width - bw, y), view.budget_label, fonts, TOKEN_NOTE, colors["muted"], state)
    y += state.measure(fonts, TOKEN_NOTE, "0")[1] + 17 * u
    y = _definition_rows(key, view.metrics, x, y, width, fonts, state)
    _line(x, y + 5 * u, width, colors["line"])
    y = _notes(key, view.notes, x, y + 16 * u, width, fonts, state) + 11 * u
    if view.status:
        y += _text((x, y), view.status, fonts, TOKEN_LABEL, colors["muted"], state, wrap=width)[1] + 8 * u
    disabled = not view.busy and not view.can_compact
    imgui.begin_disabled(disabled)
    rect = ((x, y), (x + width, y + 35 * u))
    clicked = _item(key.rsplit(":", 1)[0] + ":compact", rect, state)
    fill = colors["hover"] if imgui.is_item_hovered() else colors["button"]
    _fill(rect, fill, 7 * u)
    imgui.get_window_draw_list().add_rect(*rect, imgui.get_color_u32(colors["border"]), 7 * u)
    label = _T("Stop compaction") if view.busy else _T("Compact now") + "  /compat"
    lw, lh = state.measure(fonts, TOKEN_ROW, label)
    lx = x + (width - lw - 22 * u) * .5
    _glyph("compress", ((lx, y + 10 * u), (lx + 14 * u, y + 24 * u)), colors["muted"])
    _text((lx + 22 * u, y + (35 * u - lh) * .5), label, fonts, TOKEN_ROW, colors["faint" if disabled else "text"], state)
    imgui.end_disabled()
    y += 42 * u
    if view.command_hint:
        hw, hh = state.measure(fonts, TOKEN_NOTE, view.command_hint, width)
        _text((x + max(0, (width - hw) * .5), y), view.command_hint, fonts, TOKEN_NOTE, colors["muted"], state, wrap=width)
        y += hh
    imgui.set_cursor_screen_pos((x, y))
    imgui.dummy((width, 1))
    return "stop" if clicked and view.busy else "compact" if clicked else ""


def _usage_popup(key: str, view: TokenUsageView, fonts: TokenUsageFonts, state: TokenUsageState) -> None:
    colors, u = state.resolve(), fonts.layout_unit
    x, y, width = _popup_header(key, view.title, fonts, state)
    total = view.total_value or "—"
    tw, th = _text((x, y), total, fonts, TOKEN_TOTAL, colors["text"], state, rect_key=key + ":total")
    uh = state.measure(fonts, TOKEN_ROW, "tok")[1]
    _text((x + tw + 7 * u, y + th - uh), "tok", fonts, TOKEN_ROW, colors["muted"], state)
    y += th + 2 * u
    y += _text((x, y), view.request_label or view.coverage, fonts, TOKEN_LABEL, colors["muted"], state, wrap=width)[1] + 16 * u
    _fill(((x, y), (x + width, y + 6 * u)), colors["border"], 3 * u)
    if view.stack is not None:
        left = x
        for ratio, tone in zip(view.stack, ("accent", "faint", "success")):
            size = max(0, min(1, ratio)) * max(0, width - 4 * u)
            _fill(((left, y), (left + size, y + 6 * u)), colors[tone], 2 * u)
            left += size + 2 * u
    state.rects[key + ":stack"] = ((x, y), (x + width, y + 6 * u))
    y = _definition_rows(key, view.rows or view.metrics, x, y + 21 * u, width, fonts, state)
    _line(x, y + 5 * u, width, colors["line"])
    y = _definition_rows(key + ":ratio", (TokenMetric(_T("Input cache read ratio"), view.cache_ratio),),
                         x, y + 15 * u, width, fonts, state)
    y = _notes(key, view.notes, x, y + 4 * u, width, fonts, state)
    imgui.set_cursor_screen_pos((x, y))
    imgui.dummy((width, 1))


def draw_usage_footer(key: str, context: TokenContextView, usage: TokenUsageView,
                      state: TokenUsageState, *, bounds: Rect | None = None,
                      fonts: TokenUsageFonts | None = None) -> Literal["", "compact", "stop"]:
    """Content-sized edge triggers; context anchors left and session anchors right."""
    fonts = fonts or TokenUsageFonts()
    u, colors = fonts.layout_unit, state.resolve()
    state.opened_popup = False
    for suffix in (":context-popup", ":total-popup", ":compact", ":context", ":total"):
        state.rects.pop(key + suffix, None)
        state.shown_popups.pop(key + suffix, None)
    x, y = tuple(imgui.get_cursor_screen_pos())
    width, height = max(1, imgui.get_content_region_avail()[0]), footer_height(fonts)
    state.rects[key] = ((x, y), (x + width, y + height))
    layout = _footer_layout(fonts, width, context.footer, usage.footer, state)
    rects = (((x, y), (x + min(width, layout.context_width), y + height)),
             ((x + max(0, width - layout.session_width), y), (x + width, y + height)))
    labels = (layout.context, layout.session)
    for index, (suffix, label, rect) in enumerate(zip((":context", ":total"), labels, rects)):
        if not label:
            # Too narrow for the session total; its popup is still reachable from a wider panel.
            continue
        clicked = _item(key + suffix, rect, state)
        selected = imgui.is_popup_open(key + suffix + "-popup")
        if imgui.is_item_hovered() or selected:
            _fill(rect, colors["hover"], 5 * u)
        if clicked:
            imgui.open_popup(key + (":context-popup" if index == 0 else ":total-popup"))
            state.opened_popup = True
        tx = rect[0][0] + 7 * u
        if not index:
            _ring((tx + _RING * .5 * u, rect[0][1] + height * .5), (_RING * .5 - 1.1) * u, context.ratio, colors, u)
            tx += (_RING + 6) * u
        text_h = state.measure(fonts, TOKEN_LABEL, label)[1]
        _text((tx, rect[0][1] + (height - text_h) * .5), label, fonts, TOKEN_LABEL, colors["muted"], state)
        _glyph("chevron_down", ((rect[1][0] - 19 * u, rect[0][1] + 9 * u),
                               (rect[1][0] - 7 * u, rect[0][1] + 21 * u)), colors["muted"])
    imgui.set_cursor_screen_pos((x, y))
    imgui.dummy((width, height))
    viewport = imgui.get_main_viewport()
    lo, hi = bounds if bounds is not None else (tuple(viewport.work_pos),
        (viewport.work_pos[0] + viewport.work_size[0], viewport.work_pos[1] + viewport.work_size[1]))
    popup_width = min(348 * u, max(1, hi[0] - lo[0] - 16 * u), width)
    max_height = min(520 * u, max(1, hi[1] - lo[1] - 16 * u))
    action: Literal["", "compact", "stop"] = ""
    for index, suffix in enumerate((":context-popup", ":total-popup")):
        anchor = rects[index]
        popup_x = anchor[0][0] if index == 0 else anchor[1][0] - popup_width
        popup_x = max(lo[0] + 8 * u, min(popup_x, hi[0] - popup_width - 8 * u))
        above = max(1, anchor[0][1] - lo[1] - 16 * u)
        below = max(1, hi[1] - anchor[1][1] - 16 * u)
        height_limit = min(max_height, max(above, below))
        popup_h = min(height_limit, state.popup_heights.get(key + suffix, height_limit))
        popup_y = (anchor[0][1] - popup_h - 8 * u if above >= popup_h or above >= below
                   else anchor[1][1] + 8 * u)
        popup_y = max(lo[1] + 8 * u, min(popup_y, hi[1] - popup_h - 8 * u))
        imgui.set_next_window_pos((popup_x, popup_y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((popup_width, 0), imgui.Cond.ALWAYS)
        imgui.set_next_window_size_constraints((popup_width, 0), (popup_width, height_limit))
        # ImGui padding starts at the outer window edge; include the CSS border.
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (18 * u, 16 * u))
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, 12 * u)
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 1 * u)
        imgui.push_style_color(imgui.Col.POPUP_BG, colors["surface"])
        imgui.push_style_color(imgui.Col.BORDER, colors["border"])
        if imgui.begin_popup(key + suffix):
            imgui.set_next_frame_want_capture_keyboard(True)
            if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                imgui.close_current_popup()
            pos, size = tuple(imgui.get_window_pos()), tuple(imgui.get_window_size())
            state.rects[key + suffix] = (pos, (pos[0] + size[0], pos[1] + size[1]))
            state.popup_heights[key + suffix] = size[1]
            if index == 0:
                state.shown_popups[key + suffix] = context
                result = _context_popup(key + suffix, context, fonts, state)
                if result:
                    action = "stop" if result == "stop" else "compact"
            else:
                state.shown_popups[key + suffix] = usage
                _usage_popup(key + suffix, usage, fonts, state)
            imgui.end_popup()
        imgui.pop_style_color(2)
        imgui.pop_style_var(3)
    return action
