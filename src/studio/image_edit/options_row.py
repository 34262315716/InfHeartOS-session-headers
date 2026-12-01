"""One horizontal row of compact controls for the tool-options bar."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from slimgui import imgui

from ..gui.app.themes import get_theme
from ..gui.color_picker import ColorPickerPopup
from ..gui.controls import Button, Drag, Dropdown, drag_style, text_button_style
from ..gui.paint import stroke_layers

if TYPE_CHECKING:
    from ..gui.app.themes import Theme
    from ..gui.controls import DragStyle, TextButtonStyle

Rect = tuple[float, float, float, float]
RGB = tuple[float, float, float]
RGBA = tuple[float, float, float, float]

_style_theme: Theme | None = None
_styles: tuple[TextButtonStyle, TextButtonStyle, DragStyle, int] | None = None


def _cached_styles() -> tuple[TextButtonStyle, TextButtonStyle, DragStyle, int]:
    global _style_theme, _styles
    theme = get_theme()
    if _styles is None or _style_theme is not theme:
        secondary = theme.controls.buttons.secondary
        selected = theme.controls.buttons.selected
        r, g, b, a = theme.palette.text_disabled
        _styles = (text_button_style(secondary.fill, secondary.label, strokes=stroke_layers(secondary.stroke)),
                   text_button_style(selected.fill, selected.label, strokes=stroke_layers(selected.stroke)),
                   replace(drag_style(), value_align=(0.5, 0.5)),
                   imgui.get_color_u32((r, g, b, a * 0.35)))
        _style_theme = theme
    return _styles


class OptionsRow:
    """Lays controls left to right at one shared height and records their rects."""

    def __init__(self, height: float, unit: float, rects: dict[str, Rect]) -> None:
        self.height = height
        self.unit = unit
        self._rects = rects
        self._first = True
        self._gap = 0.0

    def _advance(self) -> None:
        if not self._first:
            imgui.same_line(0.0, self._gap if self._gap > 0.0 else 6.0 * self.unit)
        self._first = False
        self._gap = 0.0

    def _width(self, width: float) -> float:
        return width if width > 0.0 else 110.0 * self.unit

    def place(self) -> None:
        """Position the cursor for a caller-drawn control of row height."""
        self._advance()

    def button_width(self, text: str) -> float:
        return imgui.calc_text_size(text)[0] + self.height

    def remember(self, key: str) -> None:
        if key:
            self._rects[key] = (*imgui.get_item_rect_min(), *imgui.get_item_rect_size())

    def group(self) -> None:
        """Wider gap with a divider before the next control."""
        if self._first:
            return
        imgui.same_line(0.0, 7.0 * self.unit)
        origin = imgui.get_cursor_screen_pos()
        color = _cached_styles()[3]
        imgui.get_window_draw_list().add_line((origin[0], origin[1] + 3.0 * self.unit),
                                              (origin[0], origin[1] + self.height - 3.0 * self.unit), color)
        imgui.dummy((1.0, self.height))
        self._gap = 7.0 * self.unit

    def fit_width(self, count: int, reserve: float = 0.0, *, low: float = 64.0, high: float = 140.0) -> float:
        """Share what is left of the row between ``count`` controls."""
        gap = 6.0 * self.unit
        available = imgui.get_content_region_avail()[0]
        if not self._first:
            # The cursor sits on a fresh line until the next control joins the row; count what is already on it.
            available += imgui.get_cursor_screen_pos()[0] - imgui.get_item_rect_max()[0]
        available -= reserve + gap * count
        return max(low * self.unit, min(high * self.unit, available / max(1, count)))

    def label(self, text: str) -> None:
        self._advance()
        imgui.align_text_to_frame_padding()
        imgui.text(text)

    def disabled_label(self, text: str) -> None:
        self._advance()
        imgui.align_text_to_frame_padding()
        imgui.text_disabled(text)

    def spacing(self) -> float:
        return 6.0 * self.unit

    def drag(self, control: Drag, value: float, low: float, high: float, *, fmt: str, label: str = "",
             speed: float | None = None, width: float = 0.0, key: str = "",
             centered: bool = True) -> tuple[bool, float]:
        self._advance()
        if centered:
            control.style(_cached_styles()[2])
        control.size(self._width(width), self.height).range(low, high).fmt(fmt)
        control.speed(speed if speed is not None else (1.0 if fmt in ("%d", "%i") else (high - low) / 200.0))
        if label:
            control.text(label)
        result = control.render(value)
        self.remember(key)
        return result

    def dropdown(self, control: Dropdown, items: list[tuple[str, str]], current: str, *,
                 width: float = 0.0, key: str = "") -> tuple[bool, str]:
        self._advance()
        labels = dict(items)
        changed, selected = control.size(self._width(width), self.height).render(
            labels.get(current, items[0][1] if items else ""), items, current)
        self.remember(key)
        return changed, str(selected)

    def button(self, ident: str, text: str, *, selected: bool = False, width: float = 0.0,
               key: str = "") -> bool:
        self._advance()
        style = _cached_styles()[1 if selected else 0]
        resolved = width if width > 0.0 else self.button_width(text)
        clicked = Button(style, ident).size(resolved, self.height).render(text)
        self.remember(key)
        return clicked

    def checkbox(self, label: str, value: bool, *, key: str = "") -> tuple[bool, bool]:
        self._advance()
        result = imgui.checkbox(label, value)
        self.remember(key)
        return result

    def color3(self, ident: str, color: RGB, *, key: str = "") -> tuple[bool, RGB]:
        self._advance()
        result = color_swatch3(ident, color, width=self.height, height=self.height)
        self.remember(key)
        return result

    def color4(self, ident: str, color: RGBA, *, key: str = "") -> tuple[bool, RGBA]:
        self._advance()
        result = color_swatch4(ident, color, width=self.height, height=self.height)
        self.remember(key)
        return result


def color_swatch3(ident: str, color: RGB, *, width: float, height: float) -> tuple[bool, RGB]:
    """The image editor's color control: a swatch opening the shared HSV picker, in display (sRGB) values."""
    changed, value = ColorPickerPopup.draw_swatch(ident, color, width=width, height=height, show_alpha=False,
                                                  linear_color=False)
    return changed, (float(value[0]), float(value[1]), float(value[2]))


def color_swatch4(ident: str, color: RGBA, *, width: float, height: float) -> tuple[bool, RGBA]:
    """``color_swatch3`` with an alpha channel."""
    changed, value = ColorPickerPopup.draw_swatch(ident, color, width=width, height=height, show_alpha=True,
                                                  linear_color=False)
    alpha = float(value[3]) if len(value) >= 4 else 1.0
    return changed, (float(value[0]), float(value[1]), float(value[2]), alpha)


def _toggle(ident: str, enabled: bool) -> bool:
    """An unlabeled checkbox ahead of a color bar on the same line."""
    _changed, enabled = imgui.checkbox(ident, enabled)
    imgui.same_line()
    return enabled


def color_bar3(ident: str, label: str, color: RGB, *, enabled: bool | None = None) -> tuple[bool | None, bool, RGB]:
    """A properties-panel color: ``label`` on its own line, then [toggle] and a full-width color bar.

    ``enabled`` None draws no toggle. Returns the toggle's state, whether the color changed, and the color.
    """
    imgui.text(label)
    if enabled is not None:
        enabled = _toggle(ident + "Enabled", enabled)
    changed, color = color_swatch3(ident, color, width=max(1.0, imgui.get_content_region_avail()[0]),
                                   height=imgui.get_frame_height())
    return enabled, changed, color


def color_bar4(ident: str, label: str, color: RGBA) -> tuple[bool, RGBA]:
    """``color_bar3`` with alpha and no toggle."""
    imgui.text(label)
    return color_swatch4(ident, color, width=max(1.0, imgui.get_content_region_avail()[0]),
                         height=imgui.get_frame_height())
