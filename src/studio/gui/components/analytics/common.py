"""Drawing context for data components. Rectangles use ImGui coordinates.

``unit`` scales logical sizes once; the caller owns layout and state. Native
items retain popup/focus ownership. This module performs no business actions.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from slimgui import imgui

from .....i18n import _T
from ...app.themes.data_components import data_component_colors
from ...app.themes.scheme import Color
from ...control_glyphs import draw_control_glyph
from ...paint import draw_smooth_rect_filled
from ...widgets import mouse_hovering_rect

Phase = Literal["ready", "loading", "empty", "error"]
Point = tuple[float, float]


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h

    @property
    def pmin(self) -> Point:
        return self.x, self.y

    @property
    def pmax(self) -> Point:
        return self.right, self.bottom

    def inset(self, amount: float) -> Rect:
        return Rect(self.x + amount, self.y + amount,
                    max(0, self.w - amount * 2), max(0, self.h - amount * 2))


class ComponentCanvas:
    def __init__(self, unit: float = 1.0, regions: dict[str, Rect] | None = None) -> None:
        self.unit = unit
        self.regions = regions if regions is not None else {}
        self.font: imgui.Font | None = None
        self.strong_font: imgui.Font | None = None
        self.font_scale = 1.0
        self._font_pair: tuple[imgui.Font | None, imgui.Font | None] = (None, None)
        self._measurements: dict[tuple[str, float, bool], Point] = {}

    def _text_font(self, size: float) -> imgui.Font:
        regular = self.font or imgui.get_font()
        return (self.strong_font or regular) if size >= 13 else regular

    @property
    def dl(self) -> imgui.DrawList:
        return imgui.get_window_draw_list()

    @property
    def colors(self) -> dict[str, Color]:
        return data_component_colors()

    def record(self, ident: str, rect: Rect) -> None:
        self.regions[ident] = rect

    def box(self, rect: Rect, fill: str = "surface", radius: float = 14,
            border: bool = True) -> None:
        if rect.w <= 0 or rect.h <= 0:
            return
        u, colors, dl = self.unit, self.colors, self.dl
        if border:
            for inset, tone in ((0, "outer"), (2 * u, "inner"), (3 * u, fill)):
                r = rect.inset(inset)
                draw_smooth_rect_filled(dl, r.pmin, r.pmax, imgui.get_color_u32(colors[tone]),
                                        max(0, radius * u - inset), target="surfaces")
        else:
            draw_smooth_rect_filled(dl, rect.pmin, rect.pmax, imgui.get_color_u32(colors[fill]),
                                    radius * u, target="surfaces")

    def measure(self, text: str, size: float = 12) -> Point:
        font = self._text_font(size)
        pair = (self.font or imgui.get_font(), self.strong_font)
        if self._font_pair[0] is not pair[0] or self._font_pair[1] is not pair[1]:
            self._font_pair = pair
            self._measurements.clear()
        base_size = size * self.unit * self.font_scale
        imgui.push_font(font, base_size)
        try:
            key = (text, imgui.get_font_size(), size >= 13)
            result = self._measurements.get(key)
            if result is None:
                result = tuple(imgui.calc_text_size(text))
                if len(self._measurements) > 512:
                    self._measurements.clear()
                self._measurements[key] = result
        finally:
            imgui.pop_font()
        return result

    def text(self, rect: Rect, text: str, size: float = 12, color: str = "text",
             align: Point = (0, .5)) -> None:
        if not text or rect.w <= 0 or rect.h <= 0:
            return
        shown = text
        width, height = self.measure(shown, size)
        if width > rect.w:
            lo, hi = 0, len(text)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if self.measure(text[:mid] + "…", size)[0] <= rect.w:
                    lo = mid
                else:
                    hi = mid - 1
            shown = text[:lo] + "…"
            width, height = self.measure(shown, size)
        dl = self.dl
        font = self._text_font(size)
        imgui.push_font(font, size * self.unit * self.font_scale)
        dl.push_clip_rect(rect.pmin, rect.pmax, True)
        try:
            dl.add_text(font, imgui.get_font_size(),
                        (rect.x + (rect.w - width) * align[0], rect.y + (rect.h - height) * align[1]),
                        imgui.get_color_u32(self.colors[color]), shown)
        finally:
            dl.pop_clip_rect()
            imgui.pop_font()

    def hover(self, rect: Rect) -> bool:
        return bool(mouse_hovering_rect(rect.pmin, rect.pmax))

    def hit(self, ident: str, rect: Rect) -> bool:
        self.record(ident, rect)
        if rect.w <= 0 or rect.h <= 0:
            return False
        cursor = imgui.get_cursor_screen_pos()
        imgui.set_cursor_screen_pos(rect.pmin)
        clicked = imgui.invisible_button("##data:" + ident, (rect.w, rect.h),
                                         imgui.ButtonFlags.ENABLE_NAV)
        imgui.set_cursor_screen_pos(cursor)
        return bool(clicked)

    def button(self, ident: str, rect: Rect, label: str, selected: bool = False,
               primary: bool = False, quiet: bool = False) -> bool:
        clicked = self.hit(ident, rect)
        hovered = imgui.is_item_hovered()
        if not quiet or hovered or selected:
            self.box(rect, "purple" if selected else "accent" if primary else "hover" if hovered else "raised",
                     radius=14, border=not quiet)
        self.text(rect.inset(5 * self.unit), label, size=11,
                  color="on_selected" if selected else "on_accent" if primary else "muted" if quiet else "text",
                  align=(.5, .5))
        if imgui.is_item_focused():
            self.dl.add_rect(rect.pmin, rect.pmax, imgui.get_color_u32(self.colors["accent"]),
                             14 * self.unit, thickness=self.unit)
        return clicked

    def glyph(self, name: str, rect: Rect, color: str = "text") -> None:
        draw_control_glyph(self.dl, name, rect.pmin, rect.pmax, self.colors[color],
                            icon_size=min(rect.w, rect.h))

    def state(self, ident: str, rect: Rect, phase: str) -> bool:
        self.record(ident, rect)
        self.box(rect)
        u = self.unit
        center = rect.y + rect.h * .5
        if phase == "loading":
            for y, width, height in ((-43, .7, 11), (-22, .43, 24), (12, .7, 11)):
                self.box(Rect(rect.x + rect.w * (1 - width) / 2, center + y * u,
                              rect.w * width, height * u), "track", 4, border=False)
            self.text(Rect(rect.x + 12*u, center + 38*u, rect.w - 24*u, 20*u),
                      _T('Loading data…'), 11, "muted", (.5, .5))
            return False
        error = phase == "error"
        self.glyph("warning" if error else "inbox",
                   Rect(rect.x + rect.w/2 - 13*u, center - 56*u, 26*u, 26*u),
                   "danger" if error else "muted")
        self.text(Rect(rect.x+12*u, center-22*u, rect.w-24*u, 20*u),
                  _T('Data temporarily unavailable') if error else _T('No data yet'), 13, align=(.5,.5))
        self.text(Rect(rect.x+12*u, center+4*u, rect.w-24*u, 18*u),
                  _T('Connection lost; saved records are unaffected') if error else _T('No records in the selected time range'),
                  11, "muted", (.5,.5))
        return error and self.button(ident + ":retry",
                                    Rect(rect.x+rect.w/2-37*u, center+34*u, 74*u, 34*u), _T('Retry'))
