"""Shared surfaces and sizing for conversation questions and plan reviews."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

from slimgui import imgui

from ...gui.tooltip import request_item_tooltip

from ...gui.app.style_scopes import push_scrollbar
from ...gui.app.themes import get_theme
from ...gui.app.themes.presentation import selection_colors
from ...gui.app.themes.const import _rgb
from ...gui.app.themes.scheme import state
from ...gui.controls import decorated_control_metrics, text_button_style
from ...gui.input_fields import input_field
from ...gui.paint import draw_ellipsized_text
from ...gui.scene_surfaces import control_icon_button
from ...gui.widgets import mouse_hovering_rect

if TYPE_CHECKING:
    from ...panels.app import AIStudio


_THEME = None
_TOKENS = None


def tokens() -> SimpleNamespace:
    """Resolve theme-derived colors/styles only when the active theme changes."""
    global _THEME, _TOKENS
    theme = get_theme()
    if theme is not _THEME:
        _THEME = theme
        primary = selection_colors(theme)
        # Review actions have their own blue accent within the neutral shell.
        review_fill = state(
            _rgb(42, 130, 228),
            hovered=_rgb(62, 146, 237),
            pressed=_rgb(34, 106, 190),
            disabled=_rgb(42, 130, 228, .45),
        )
        secondary = theme.controls.buttons.secondary
        _TOKENS = SimpleNamespace(
            surface=theme.palette.input_area_bg,
            border=theme.palette.border,
            body_text=(170 / 255, 176 / 255, 176 / 255, 1.0),
            title=theme.palette.text,
            muted=theme.palette.text_muted,
            accent=review_fill.normal,
            selected_fill=(*review_fill.normal[:3], .22),
            recommended_fill=_rgb(130, 196, 255),
            recommended_text=_rgb(18, 40, 58),
            option_fill=theme.palette.surface_raised,
            option_hover=theme.palette.surface_hovered,
            radius=theme.radius.card,
            option_radius=theme.radius.control_inner,
            primary_style=text_button_style(review_fill, primary.label,
                                            rounding=theme.radius.control_inner),
            secondary_style=text_button_style(secondary.fill, secondary.label,
                                              rounding=theme.radius.control_inner),
        )
    return _TOKENS


@dataclass(frozen=True)
class ReviewMetrics:
    font_size: float
    gap: float
    padding: tuple[float, float]
    control_height: float
    header_height: float
    body_padding: tuple[float, float]

    @property
    def footer_gap(self) -> float:
        return self.gap * 2.0 + 1.0


def metrics() -> ReviewMetrics:
    # The font stack is live; shared controls already include theme/DPI sizing.
    font_size = imgui.get_font_size()
    unit = max(.75, font_size / 24.0)
    height, _ = decorated_control_metrics()
    height = max(height, font_size + 12.0 * unit)
    return ReviewMetrics(font_size, 8.0 * unit, (16.0 * unit, 14.0 * unit),
                         height, height, (6.0 * unit, 8.0 * unit))


@contextmanager
def regular_font(app: "AIStudio") -> Iterator[None]:
    """Change face without applying accessibility/DPI scaling a second time."""
    size = imgui.get_font_size()
    imgui.push_font(None, 100.0)
    scale = imgui.get_font_size() / 100.0
    imgui.pop_font()
    imgui.push_font(app.font_manager.medium_font, size / max(.01, scale))
    try:
        yield
    finally:
        imgui.pop_font()


def text_editor(ident: str, text: str, *, height: float, placeholder: str,
                focus: bool = False) -> tuple[bool, str, bool]:
    """Share the neutral input shell with map forms and retain native editing."""
    m, t = metrics(), tokens()
    return input_field(ident, text, height=height, hint=placeholder,
                       unit=m.gap / 8.0, multiline=True, focus=focus,
                       rounding=t.option_radius)


@contextmanager
def surface(ident: str, height: float) -> Iterator[bool]:
    m, t = metrics(), tokens()
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, m.padding)
    imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, t.radius)
    imgui.push_style_var(imgui.StyleVar.CHILD_BORDER_SIZE, 1.0)
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, 0.0))
    imgui.push_style_color(imgui.Col.CHILD_BG, t.surface)
    imgui.push_style_color(imgui.Col.BORDER, t.border)
    imgui.push_style_color(imgui.Col.TEXT, t.body_text)
    opened = imgui.begin_child(
        ident, (0.0, max(1.0, height)),
        imgui.ChildFlags.BORDERS | imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
        imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE,
    )
    try:
        yield opened
    finally:
        imgui.end_child()
        imgui.pop_style_color(3)
        imgui.pop_style_var(4)


@contextmanager
def body(ident: str, height: float) -> Iterator[bool]:
    # Native child backgrounds render after their parent's draw list. Keep the
    # inner surface transparent and inset so it cannot paint over the shell or
    # clip the antialiased strokes at the first/last option's edges.
    scope = push_scrollbar(tokens().surface)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, metrics().body_padding)
    imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, 0.0)
    imgui.push_style_var(imgui.StyleVar.CHILD_BORDER_SIZE, 0.0)
    imgui.push_style_color(imgui.Col.CHILD_BG, (0.0, 0.0, 0.0, 0.0))
    opened = imgui.begin_child(ident, (0.0, max(1.0, height)),
                               imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                               imgui.WindowFlags.NONE)
    try:
        yield opened
    finally:
        imgui.end_child()
        imgui.pop_style_color()
        imgui.pop_style_var(3)
        scope.pop()


def icon_button(ident: str, symbol: str, tooltip: str, *,
                size: float | None = None, enabled: bool = True) -> bool:
    m = metrics()
    clicked = control_icon_button(ident, symbol,
                                  size=m.control_height if size is None else size,
                                  unit=m.font_size / 24.0, enabled=enabled)
    if tooltip and imgui.is_item_hovered():
        request_item_tooltip(tooltip)
    return clicked


def header_title(app: "AIStudio", title: str, *,
                 reserved_right: float = 0.0, symbol: str = "") -> None:
    m = metrics()
    origin = tuple(imgui.get_cursor_screen_pos())
    end = (origin[0] + max(1.0, imgui.get_content_region_avail()[0] - reserved_right),
           origin[1] + m.header_height)
    with regular_font(app):
        truncated = draw_ellipsized_text(imgui.get_window_draw_list(), origin, end,
                                         title, tokens().title)
    if truncated and mouse_hovering_rect(origin, end):
        request_item_tooltip(title)


def finish_header(origin: tuple[float, float]) -> None:
    m = metrics()
    imgui.set_cursor_screen_pos((origin[0], origin[1] + m.header_height))
    imgui.dummy((0.0, m.gap))


def footer_separator() -> None:
    m = metrics()
    origin = imgui.get_cursor_screen_pos()
    y = origin[1] + m.gap
    imgui.get_window_draw_list().add_line(
        (origin[0], y), (origin[0] + imgui.get_content_region_avail()[0], y),
        imgui.get_color_u32(tokens().border), 1.0)
    imgui.dummy((0.0, m.footer_gap))
