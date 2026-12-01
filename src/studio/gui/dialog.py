"""Shared modal dialog shell for confirmations and approvals.

Owners keep their business state and decide what close, cancel and confirm
mean. The shell sizes the window in design pixels (``dialog_layout``), pushes
the dialog body font for all content, draws the compact capsule header at the
dialog title size and keeps the window centered inside the safe viewport.
Content between the header and ``actions`` scrolls once it outgrows the
viewport, so the decision buttons stay visible at any text size; ``actions``
therefore comes last. Content uses ordinary ImGui text; it must not push its
own font sizes. Controls drawn in the body size their geometry with ``unit``.

``overlay`` registers the window with the frame's overlay manager for hit
testing and hover ownership; an omitted owner inherits the current overlay
owner, as a dialog drawn from a deferred overlay window must. ``window_rect``
and ``action_rects`` report the drawn geometry for owners that publish
control rectangles.

Usage::

    opened, closed = self._dialog.begin(self.app, "Stop Agent?", "common/status/info")
    try:
        if closed:
            ...  # the owner's cancel
        elif opened:
            imgui.text_wrapped(message)
            choice = self._dialog.actions((DialogAction("cancel", _T("Cancel"), "##Cancel"),
                                           DialogAction("stop", _T("Stop"), "##Stop", tone="danger")))
    finally:
        self._dialog.end()
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from slimgui import imgui

from .app.themes import Theme, get_theme
from .app.themes.const import _TRANSPARENT, _WHITE
from .app.themes.scheme import state
from .controls import Button, TextButtonStyle, text_button_style
from .dialog_layout import CONFIRM_WIDTH, DialogMetrics, action_slots, action_widths, dialog_metrics
from .display_scale import window_chrome_unit
from .overlay_manager import OverlayLevel, current_frame_overlay_manager
from .panel_header import PanelHeaderState, draw_panel_header
from .window_bounds import get_viewport_safe_rect

if TYPE_CHECKING:
    from .app.renderer import FontManager

_FLAGS = (imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_COLLAPSE
          | imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_SAVED_SETTINGS)
DialogTone = Literal["secondary", "primary", "danger"]
_TONES: tuple[DialogTone, ...] = ("secondary", "primary", "danger")

Rect = tuple[float, float, float, float]


class DialogHost(Protocol):
    font_manager: FontManager
    screen_scale: float
    screen_width: float
    screen_height: float


@dataclass(frozen=True)
class DialogOverlay:
    """Overlay registration for a dialog window; ``owner=None`` inherits the current owner."""

    owner: str | None = None


@dataclass(frozen=True)
class DialogAction:
    """One footer button; ``label`` is already translated, ``ident`` stays stable across frames."""

    key: str
    label: str
    ident: str
    tone: DialogTone = "secondary"
    sound: str | None = None
    enabled: bool = True


class ModalDialog:
    """One modal window's chrome, typography and geometry; pair every ``begin`` with ``end``."""

    def __init__(self, popup_id: str, header_id: str, *, width: float = CONFIRM_WIDTH) -> None:
        self.popup_id = popup_id
        self.header_id = header_id
        self.width = width
        self.header_state = PanelHeaderState()
        self.metrics: DialogMetrics | None = None
        # Screen rectangles (x, y, width, height) from the last drawn frame.
        self.window_rect: Rect = (0.0, 0.0, 0.0, 0.0)
        self.action_rects: dict[str, Rect] = {}
        self._fonts: FontManager | None = None
        self._pushed = False
        self._opened = False
        self._in_body = False
        self._scrolls = False
        self._styles: tuple[Theme | None, tuple[TextButtonStyle, ...]] = (None, ())

    def begin(self, host: DialogHost, title: str, icon: str, *, overlay: DialogOverlay | None = None,
              close_tooltip: str = "Close", theme: Theme | None = None) -> tuple[bool, bool]:
        """Open this frame's window; returns ``(opened, header_closed)``."""
        # Owners call this every frame; a closed dialog costs one popup lookup.
        self._pushed = imgui.is_popup_open(self.popup_id)
        if not self._pushed:
            return False, False
        theme = theme if theme is not None else get_theme()
        safe = get_viewport_safe_rect(host.screen_width, host.screen_height, host.screen_scale)
        metrics = dialog_metrics(host.screen_scale, imgui.get_style().font_scale_main, self.width,
                                 (safe.width, safe.height))
        self.metrics = metrics
        imgui.set_next_window_size_constraints((metrics.width, 1.0), (metrics.width, metrics.max_height))
        imgui.set_next_window_size((metrics.width, -imgui.FLT_MIN), imgui.Cond.ALWAYS)
        imgui.set_next_window_pos(((safe.x_min + safe.x_max) * .5, (safe.y_min + safe.y_max) * .5),
                                  imgui.Cond.ALWAYS, (.5, .5))
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, metrics.padding)
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, metrics.spacing)
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, metrics.frame_padding)
        # Modal popups take WindowRounding; PopupRounding covers combos and menus opened inside.
        imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, theme.radius.window)
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.window)
        imgui.push_style_color(imgui.Col.POPUP_BG, theme.palette.bg_base)
        imgui.push_style_color(imgui.Col.MODAL_WINDOW_DIM_BG, theme.palette.modal_dim)
        # Scroll only content that overflowed last frame; fitting content never flashes a bar.
        flags = _FLAGS if self._scrolls else _FLAGS | imgui.WindowFlags.NO_SCROLLBAR
        self._opened = imgui.begin_popup_modal(self.popup_id, False, flags)[0]
        if not self._opened:
            return False, False
        position, size = imgui.get_window_pos(), imgui.get_window_size()
        self.window_rect = (position[0], position[1], size[0], size[1])
        manager = current_frame_overlay_manager()
        if overlay is not None and manager is not None:
            # Registered before the body child begins, so the dialog window is the current window.
            manager.register_current_window(level=OverlayLevel.MODAL, owner=overlay.owner)
        self._fonts = host.font_manager
        self._fonts.push_content_font(metrics.body_font)
        header = draw_panel_header(self._fonts, self.header_state, self.header_id, title, icon,
                                   unit=metrics.unit, compact=True, title_font_size=metrics.title_font,
                                   stroke_unit=window_chrome_unit(host.screen_scale),
                                   theme=theme, close_tooltip=close_tooltip)
        imgui.dummy((0.0, metrics.px(2.0)))
        # Reserve one footer row below the body; a taller body scrolls inside its child.
        footer = metrics.button_height + 2.0 * metrics.spacing[1]
        limit = max(metrics.button_height, metrics.max_height - imgui.get_cursor_pos_y() - footer - metrics.padding[1])
        imgui.set_next_window_size_constraints((0.0, 0.0), (imgui.FLT_MAX, limit))
        # The body is part of the dialog surface; Begin paints its background, so pop right after.
        imgui.push_style_color(imgui.Col.CHILD_BG, _TRANSPARENT)
        imgui.begin_child(self.popup_id + "##Body", (0.0, 0.0),
                          imgui.ChildFlags.AUTO_RESIZE_Y | imgui.ChildFlags.ALWAYS_AUTO_RESIZE)
        imgui.pop_style_color()
        self._in_body = True
        return True, header.closed

    def end(self) -> None:
        if self._opened:
            self._end_body()
            self._scrolls = imgui.get_scroll_max_y() > .5
            self._fonts.pop_font()
            imgui.end_popup()
            self._opened = False
        if self._pushed:
            imgui.pop_style_color(2)
            imgui.pop_style_var(5)
            self._pushed = False

    def _end_body(self) -> None:
        if self._in_body:
            imgui.end_child()
            self._in_body = False

    @property
    def unit(self) -> float:
        """ImGui units per design pixel, including the Interface text size."""
        return self.metrics.unit if self.metrics is not None else 1.0

    def px(self, value: float) -> float:
        """Design pixels in this dialog's ImGui units."""
        return value * self.unit

    def gap(self, value: float) -> None:
        """Extra vertical space in design pixels, on top of the item spacing."""
        imgui.dummy((0.0, self.px(value)))

    def actions(self, actions: Sequence[DialogAction], *, theme: Theme | None = None) -> str:
        """Draw the footer row and return the clicked action's key, or an empty string.

        Buttons fit their labels at the dialog text size and keep one row aligned
        to the right; a row wider than the window stacks at full width.
        """
        metrics = self.metrics
        if metrics is None or not actions:
            return ""
        self._end_body()
        theme = theme if theme is not None else get_theme()
        styles = self._button_styles(theme)
        widths = action_widths(metrics, [imgui.calc_text_size(action.label)[0] for action in actions])
        origin_x, origin_y = imgui.get_cursor_pos()
        slots = action_slots(metrics, widths, imgui.get_content_region_avail()[0])
        clicked = ""
        self.action_rects = {}
        for action, (x, y, width) in zip(actions, slots):
            imgui.set_cursor_pos((origin_x + x, origin_y + y))
            button = Button(styles[_TONES.index(action.tone)], action.ident).size(width, metrics.button_height)
            if action.sound:
                button.sound(action.sound)
            if not action.enabled:
                imgui.begin_disabled(True)
            if button.render(action.label) and action.enabled:
                clicked = action.key
            if not action.enabled:
                imgui.end_disabled()
            low, high = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            self.action_rects[action.key] = (low[0], low[1], high[0] - low[0], high[1] - low[1])
        return clicked

    def _button_styles(self, theme: Theme) -> tuple[TextButtonStyle, ...]:
        cached_theme, styles = self._styles
        if cached_theme is not theme:
            buttons = theme.controls.buttons
            rounding = theme.radius.pill
            styles = (text_button_style(buttons.secondary.fill, buttons.secondary.label, rounding=rounding),
                      text_button_style(buttons.primary.fill, buttons.primary.label, rounding=rounding),
                      text_button_style(state(theme.palette.danger), state(_WHITE), rounding=rounding))
            self._styles = (theme, styles)
        return styles


__all__ = ["DialogAction", "DialogHost", "DialogOverlay", "DialogTone", "ModalDialog"]
