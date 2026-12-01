"""A card of one-line setting rows for compact windows such as the Agent configuration.

Each row keeps its label on the left and its controls on the right; explanations
go into hover cards, never extra lines. ``SettingRows`` draws the rows on the
window's draw list and paints the card and its separators behind them when the
group ends, so a group can also hold short notes or free content under a row.
Geometry follows the current font, so rows grow with the Interface text size.

Use::

    rows = SettingRows("##Runtime")
    metrics = rows.begin()
    row = rows.row("uv", "uv (uvx)", meta="Not found", controls=row_button_width("Install"))
    if row_button("##install", "Install", row.controls, primary=True):
        ...
    rows.end()
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from slimgui import imgui

from ..app.themes import get_theme
from ..app.themes.scheme import Color
from ..controls import Button, text_button_style
from ..paint import draw_ellipsized_text, draw_smooth_rect, draw_smooth_rect_filled
from ..tooltip import request_item_tooltip
from ..widgets import mouse_hovering_rect

Point = tuple[float, float]
Rect = tuple[Point, Point]

# Muted details (meta text, notes) read at this share of the body size, never below 16 px at the design scale.
DETAIL_SCALE = 0.9
# A shortened detail keeps at least this many em before the label gives up any of its width.
DETAIL_MIN = 3.0
# Hover cards wrap their explanation at this many em of the row's text.
HOVER_WIDTH = 22.0


def push_detail_font() -> None:
    """Push the current font at the detail size; pop it with ``imgui.pop_font``.

    ``get_font_size`` is already scaled by the Interface text size while
    ``push_font`` takes the base size, so divide the scale back out.
    """
    style = imgui.get_style()
    scale = max(.001, style.font_scale_main * style.font_scale_dpi)
    imgui.push_font(None, imgui.get_font_size() * DETAIL_SCALE / scale)


@dataclass(frozen=True)
class RowMetrics:
    """Row geometry derived from the current font size ``em``."""
    em: float
    height: float
    pad: float
    gap: float
    control: float

    @classmethod
    def current(cls) -> "RowMetrics":
        em = float(imgui.get_font_size())
        return cls(em, round(em * 2.2), round(em * .7), round(em * .45), round(em * 1.45))


@dataclass(frozen=True)
class RowResult:
    """What ``SettingRows.row`` reports: a click on a clickable row, hover, the control slot and shortened texts."""
    clicked: bool
    hovered: bool
    controls: Rect
    label_cut: bool = False
    meta_cut: bool = False


def hover_card(title: str, *lines: str, anchor: Rect | None = None) -> None:
    """Show ``title`` with ``lines`` wrapped under it in the shared hover card, below ``anchor`` when given."""
    body = "\n".join(line for line in lines if line)
    request_item_tooltip(f"{title}\n{body}" if body else title, max_width=imgui.get_font_size() * HOVER_WIDTH,
                         anchor=anchor)


class SettingRows:
    """One card of rows; ``begin`` and ``end`` bracket its rows, notes and free content."""

    def __init__(self, ident: str) -> None:
        self.ident = ident
        self.metrics = RowMetrics(0.0, 0.0, 0.0, 0.0, 0.0)
        self._dl: imgui.DrawList | None = None
        self._origin: Point = (0.0, 0.0)
        self._width = 0.0
        self._y = 0.0
        self._rows = 0
        self._separators: list[float] = []
        self._hovered: list[Rect] = []

    def begin(self) -> RowMetrics:
        self.metrics = RowMetrics.current()
        self._dl = imgui.get_window_draw_list()
        self._dl.channels_split(2)
        self._dl.channels_set_current(1)
        self._origin = tuple(imgui.get_cursor_screen_pos())
        self._width = max(1.0, imgui.get_content_region_avail()[0])
        self._y = self._origin[1]
        self._rows = 0
        self._separators.clear()
        self._hovered.clear()
        imgui.push_id(self.ident)
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (imgui.get_style().item_spacing[0], 0.0))
        return self.metrics

    def row(self, key: str, label: str, *, controls: float = 0.0, meta: str = "", meta_color: Color | None = None,
            label_color: Color | None = None, dot: Color | None = None, chevron: bool | None = None,
            chip: str = "", tip: str = "", info: bool = False, keep_meta_end: bool = False,
            clickable: bool = False, indent: float = 0.0) -> RowResult:
        """One row: ``chevron`` (open or closed) and ``dot`` lead the label, ``meta`` and ``chip`` end it.

        ``controls`` reserves that width at the right for the caller's controls,
        reported as ``controls`` in the result. A clickable row reports clicks on
        its label area; ``tip`` shows under the label in a hover card while the
        label area is hovered, and ``info`` marks the label with an ⓘ that says
        so. The label keeps its width first: a long meta is shortened before it,
        from its start with ``keep_meta_end`` (a path), and a shortened text is
        shown whole in the hover card. ``indent`` moves the label right, for a
        row that belongs to the one above it.
        """
        m, palette, dl = self.metrics, get_theme().palette, self._dl
        x0, y = self._origin[0], self._y
        x1 = x0 + self._width
        if self._rows:
            self._separators.append(y)
        self._rows += 1
        right = x1 - m.pad
        slot_top = y + (m.height - m.control) * .5
        slot = ((right - controls, slot_top), (right, slot_top + m.control))
        text_right = right - controls - (m.gap if controls > 0 else 0.0)
        imgui.set_cursor_screen_pos((x0, y))
        clicked = False
        if clickable:
            clicked = imgui.invisible_button("##row:" + key, (max(1.0, text_right - x0), m.height))
            hovered = imgui.is_item_hovered()
            if hovered:
                self._hovered.append(((x0, y), (x1, y + m.height)))
        else:
            hovered = mouse_hovering_rect((x0, y), (text_right, y + m.height))
        cy, left = y + m.height * .5, x0 + m.pad + indent
        if chevron is not None:
            _draw_chevron(dl, (left + m.em * .25, cy), m.em * .22, chevron,
                          palette.text if hovered else palette.text_muted)
            left += m.em * .75
        if dot is not None:
            dl.add_circle_filled((left + m.em * .18, cy), m.em * .13, imgui.get_color_u32(dot))
            left += m.em * .6
        mark = round(m.em * .75) if info and tip else 0.0
        mark_space = mark + m.em * .3 if mark else 0.0
        label_need = imgui.calc_text_size(label)[0] + mark_space
        meta_cut = False
        push_detail_font()
        try:
            if chip:
                chip_width = imgui.calc_text_size(chip)[0] + m.em * .7
                lo, hi = (text_right - chip_width, cy - m.em * .55), (text_right, cy + m.em * .55)
                accent = palette.accent
                draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((*accent[:3], .2)), m.em * .55,
                                        target="controls")
                draw_ellipsized_text(dl, lo, hi, chip, accent, (.5, .5))
                text_right -= chip_width + m.gap
            if meta:
                natural = imgui.calc_text_size(meta)[0]
                limit = max(text_right - left - label_need - m.gap, min(natural, m.em * DETAIL_MIN))
                shown = fit_tail(meta, limit) if keep_meta_end else meta
                meta_width = min(imgui.calc_text_size(shown)[0], limit)
                meta_cut = draw_ellipsized_text(dl, (text_right - meta_width, y), (text_right, y + m.height), shown,
                                                meta_color or palette.text_muted, (1.0, .5)) or shown != meta
                text_right -= meta_width + m.gap
        finally:
            imgui.pop_font()
        label_right = max(left + 1.0, text_right - mark_space)
        label_cut = draw_ellipsized_text(dl, (left, y), (label_right, y + m.height), label,
                                         label_color or palette.text, (0.0, .5))
        if mark:
            label_end = min(label_right, left + imgui.calc_text_size(label)[0])
            draw_info_glyph(dl, (label_end + m.em * .3 + mark * .5, cy), mark,
                            palette.text if hovered else palette.text_muted)
        detail = "" if tip == label else tip
        if hovered and (detail or label_cut or meta_cut):
            hover_card(label, meta if meta_cut else "", detail, anchor=((x0, y), (x1, y + m.height)))
        self._y = y + m.height
        imgui.set_cursor_screen_pos((x0, y))
        imgui.dummy((self._width, m.height))
        return RowResult(bool(clicked), hovered, slot, bool(label_cut), bool(meta_cut))

    def note(self, text: str, color: Color | None = None, *, indent: float = 0.0) -> None:
        """A wrapped line under the last row, inside the card, such as an error or progress."""
        with self.inset(indent):
            push_detail_font()
            imgui.push_style_color(imgui.Col.TEXT, color or get_theme().palette.text_muted)
            try:
                imgui.text_wrapped(text)
            finally:
                imgui.pop_style_color()
                imgui.pop_font()

    @contextmanager
    def inset(self, indent: float = 0.0) -> Iterator[float]:
        """Free content under the last row, inside the card; yields the available width."""
        m = self.metrics
        x = self._origin[0] + m.pad + indent
        width = max(1.0, self._width - m.pad * 2 - indent)
        imgui.set_cursor_screen_pos((x, self._y - m.pad * .35))
        window_x = imgui.get_window_pos()[0] - imgui.get_scroll_x()
        imgui.push_text_wrap_pos(x + width - window_x)
        imgui.begin_group()
        try:
            yield width
        finally:
            imgui.end_group()
            imgui.pop_text_wrap_pos()
            self._y = max(self._y, imgui.get_item_rect_max()[1] + m.pad * .6)

    def end(self) -> Rect:
        """Paint the card and separators behind the rows; returns the card's rectangle."""
        theme = get_theme()
        palette, m, dl = theme.palette, self.metrics, self._dl
        x0, y0 = self._origin
        x1, y1 = x0 + self._width, max(self._y, y0 + 1.0)
        radius = min(float(theme.radius.card), m.em * .6)
        dl.channels_set_current(0)
        draw_smooth_rect_filled(dl, (x0, y0), (x1, y1), imgui.get_color_u32(palette.surface_raised), radius,
                                target="surfaces")
        for lo, hi in self._hovered:
            draw_smooth_rect_filled(dl, (lo[0] + 2.0, lo[1] + 2.0), (hi[0] - 2.0, hi[1] - 2.0),
                                    imgui.get_color_u32(palette.surface_hovered), max(1.0, radius - 2.0),
                                    target="controls")
        divider = imgui.get_color_u32(palette.divider)
        for y in self._separators:
            dl.add_line((x0 + m.pad, y), (x1 - m.pad, y), divider, 1.0)
        draw_smooth_rect(dl, (x0 + .5, y0 + .5), (x1 - .5, y1 - .5), imgui.get_color_u32(palette.border),
                         max(0.0, radius - .5), 1.0, target="surfaces")
        dl.channels_merge()
        imgui.pop_style_var()
        imgui.pop_id()
        imgui.set_cursor_screen_pos((x0, y0))
        imgui.dummy((self._width, y1 - y0))
        return (x0, y0), (x1, y1)


def fit_tail(text: str, width: float) -> str:
    """``text`` shortened from its start to fit ``width`` with the current font, keeping its end."""
    if not text or imgui.calc_text_size(text)[0] <= width:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if imgui.calc_text_size("…" + text[-middle:])[0] <= width:
            low = middle
        else:
            high = middle - 1
    return "…" + text[-low:] if low else "…"


def draw_info_glyph(dl: imgui.DrawList, center: Point, side: float, color: Color) -> None:
    """An outlined ⓘ of diameter ``side``."""
    radius, value = side * .5, imgui.get_color_u32(color)
    dl.add_circle(center, radius - .5, value, 0, max(1.0, side * .09))
    dl.add_line((center[0], center[1] - radius * .05), (center[0], center[1] + radius * .5), value,
                max(1.2, side * .12))
    dl.add_circle_filled((center[0], center[1] - radius * .42), max(1.0, side * .07), value)


def _draw_chevron(dl: imgui.DrawList, center: Point, size: float, open_: bool, color: Color) -> None:
    x, y = center
    points = (((x - size, y - size * .5), (x, y + size * .5), (x + size, y - size * .5)) if open_
              else ((x - size * .5, y - size), (x + size * .5, y), (x - size * .5, y + size)))
    dl.add_polyline(points, imgui.get_color_u32(color), imgui.DrawFlags.NONE, thickness=max(1.5, size * .35))


def toggle_width() -> float:
    """The width a row reserves for ``row_toggle``."""
    return round(imgui.get_font_size() * 1.8)


def row_toggle(ident: str, on: bool, slot: Rect, *, enabled: bool = True) -> bool:
    """A switch at the right end of a row's control slot; returns True when clicked."""
    palette = get_theme().palette
    em = float(imgui.get_font_size())
    width, height = toggle_width(), round(em * .95)
    (_lo_x, top), (right, bottom) = slot
    lo = (right - width, (top + bottom - height) * .5)
    hi = (right, lo[1] + height)
    imgui.set_cursor_screen_pos(lo)
    imgui.begin_disabled(not enabled)
    try:
        clicked = imgui.invisible_button(ident, (width, height))
        hovered = imgui.is_item_hovered()
        fill = palette.accent if on else palette.border
        if hovered and enabled:
            fill = palette.accent_hovered if on else palette.text_disabled
        draw_smooth_rect_filled(imgui.get_window_draw_list(), lo, hi, imgui.get_color_u32(fill), height * .5,
                                target="controls")
        knob = (hi[0] - height * .5 if on else lo[0] + height * .5, (lo[1] + hi[1]) * .5)
        imgui.get_window_draw_list().add_circle_filled(knob, height * .5 - max(2.0, em * .1),
                                                       imgui.get_color_u32(palette.text))
    finally:
        imgui.end_disabled()
    return bool(clicked and enabled)


def row_button_width(label: str) -> float:
    """The width a row reserves for ``row_button`` with this label."""
    em = float(imgui.get_font_size())
    push_detail_font()
    try:
        return round(imgui.calc_text_size(label)[0] + em * 1.3)
    finally:
        imgui.pop_font()


def row_button(ident: str, label: str, slot: Rect, *, primary: bool = False, enabled: bool = True,
               right: float | None = None) -> bool:
    """A compact text button ending at ``right`` (the slot's right edge by default)."""
    theme = get_theme()
    colors = theme.controls.buttons.primary if primary else theme.controls.buttons.default
    width = row_button_width(label)
    (_lo_x, top), (slot_right, bottom) = slot
    end = slot_right if right is None else right
    push_detail_font()
    imgui.begin_disabled(not enabled)
    try:
        clicked = (Button(text_button_style(colors.fill, colors.label, rounding=theme.radius.control_inner), ident)
                   .position(end - width, top).size(width, bottom - top).render(label))
    finally:
        imgui.end_disabled()
        imgui.pop_font()
    return bool(clicked and enabled)


def info_mark(ident: str, tip: str, *, title: str = "", size: float | None = None) -> None:
    """A small ⓘ after the previous item on the same line; its hover card shows ``tip`` under ``title``."""
    em = float(imgui.get_font_size())
    side = size if size is not None else round(em * .75)
    imgui.same_line(0.0, em * .3)
    line = imgui.get_text_line_height()
    x, y = imgui.get_cursor_screen_pos()
    imgui.set_cursor_screen_pos((x, y + max(0.0, (line - side) * .5)))
    imgui.invisible_button(ident, (side, side))
    lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
    palette = get_theme().palette
    hovered = imgui.is_item_hovered()
    draw_info_glyph(imgui.get_window_draw_list(), ((lo[0] + hi[0]) * .5, (lo[1] + hi[1]) * .5), side,
                    palette.text if hovered else palette.text_muted)
    if hovered:
        hover_card(title or tip, tip if title else "", anchor=(lo, hi))
