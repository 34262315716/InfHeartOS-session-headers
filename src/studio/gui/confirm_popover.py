"""Anchored confirm popover for clear actions, with a "Don't ask again" choice.

One ``ClearConfirm`` lives on the app and draws at root level once per frame,
so any panel can ask before clearing without owning a popup of its own. A
key the user chose to stop confirming runs its action straight away.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from slimgui import imgui

from ...i18n import _T
from .app.themes import get_theme
from .controls import Button, Toggle, text_button_style
from .window_bounds import ViewportSafeRect, clamp_pos

Anchor = tuple[tuple[float, float], tuple[float, float]]

POPUP_ID = "##ClearConfirmPopover"
POPUP_WIDTH = 300.0
ANCHOR_GAP = 8.0


def parse_skip_keys(raw: str) -> set[str]:
    """Keys stored as a comma-separated list in the add-on preferences."""
    return {key.strip() for key in raw.split(",") if key.strip()}


def add_skip_key(raw: str, key: str) -> str:
    return ",".join(sorted(parse_skip_keys(raw) | {key}))


@dataclass
class ConfirmPopoverChoice:
    confirmed: bool = False
    cancelled: bool = False
    skip: bool = False


class FontStack(Protocol):
    def push_content_font(self) -> None: ...

    def pop_font(self, n: int = 1) -> None: ...


def push_confirm_popover_style() -> None:
    theme = get_theme()
    popup = theme.controls.dropdown
    imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.popup)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, theme.spacing.window_padding)
    imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, popup.popup_stroke.thickness)
    imgui.push_style_color(imgui.Col.POPUP_BG, popup.popup_bg)
    imgui.push_style_color(imgui.Col.BORDER, popup.popup_stroke.outer or theme.palette.border)


def pop_confirm_popover_style() -> None:
    imgui.pop_style_color(2)
    imgui.pop_style_var(3)


def confirm_popover_height(message: str, width: float) -> float:
    """Height of the body below for ``width``, using the current style and font."""
    style = imgui.get_style()
    pad_x, pad_y = style.window_padding
    content_w = max(1.0, width - pad_x * 2.0)
    text_h = imgui.calc_text_size(message, False, content_w)[1]
    return pad_y * 2.0 + text_h + style.item_spacing[1] * 4.0 + imgui.get_frame_height() * 2.0


def draw_confirm_popover_body(message: str, skip: bool, ident: str) -> ConfirmPopoverChoice:
    """Message, a "Don't ask again" row, then Confirm / Cancel.

    Shared by the live popover and the component gallery.
    """
    theme = get_theme()
    choice = ConfirmPopoverChoice(skip=skip)
    imgui.text_wrapped(message)
    imgui.spacing()
    label = _T("Don't ask again") + "##" + ident + "Skip"
    _changed, choice.skip = Toggle(ident + "Skip").render(skip, label)
    imgui.spacing()
    button_h = imgui.get_frame_height()
    gap = imgui.get_style().item_spacing[0]
    button_w = max(1.0, (imgui.get_content_region_avail()[0] - gap) * 0.5)
    primary = theme.controls.buttons.primary
    rounding = theme.radius.control_inner
    choice.confirmed = (
        Button(text_button_style(primary.fill, primary.label, rounding=rounding), f"{ident}Confirm")
        .size(button_w, button_h)
        .render(_T("Confirm"))
    )
    imgui.same_line()
    secondary = theme.controls.buttons.secondary
    choice.cancelled = (
        Button(text_button_style(secondary.fill, secondary.label, rounding=rounding), f"{ident}Cancel")
        .size(button_w, button_h)
        .render(_T("Cancel"))
    )
    return choice


def popover_position(
    anchor: Anchor | None,
    size: tuple[float, float],
    safe: ViewportSafeRect,
) -> tuple[float, float]:
    """Below the anchor, right-aligned to it; above when it does not fit."""
    if anchor is None:
        return clamp_pos((safe.x_min, safe.y_min), size, safe)
    anchor_min, anchor_max = anchor
    width, height = size
    y = anchor_max[1] + ANCHOR_GAP
    if y + height > safe.y_max and anchor_min[1] - ANCHOR_GAP - height >= safe.y_min:
        y = anchor_min[1] - ANCHOR_GAP - height
    return clamp_pos((anchor_max[0] - width, y), size, safe)


@dataclass
class _Request:
    key: str
    message: str
    anchor: Anchor | None
    on_confirm: Callable[[], None]
    skip: bool = False
    opened: bool = False


class ClearConfirm:
    """Asks before a clear action unless the user stopped asking for that key."""

    def __init__(
        self,
        skipped: Callable[[str], bool],
        remember: Callable[[str], None],
        safe_rect: Callable[[], ViewportSafeRect],
        fonts: FontStack,
    ) -> None:
        self._skipped = skipped
        self._remember = remember
        self._safe_rect = safe_rect
        self._fonts = fonts
        self._request: _Request | None = None

    @property
    def pending(self) -> bool:
        return self._request is not None

    def request(
        self,
        key: str,
        message: str,
        anchor: Anchor | None,
        on_confirm: Callable[[], None],
    ) -> None:
        if self._skipped(key):
            on_confirm()
            return
        self._request = _Request(key, message, anchor, on_confirm)

    def cancel(self) -> None:
        self._request = None

    def draw(self) -> None:
        req = self._request
        if req is None:
            return
        if not req.opened:
            imgui.open_popup(POPUP_ID)
            req.opened = True
        elif not imgui.is_popup_open(POPUP_ID):
            # Dismissed by a click outside, or replaced by another root popup.
            self._request = None
            return
        self._fonts.push_content_font()
        push_confirm_popover_style()
        safe = self._safe_rect()
        width = min(POPUP_WIDTH, safe.width)
        size = (width, min(safe.height, confirm_popover_height(req.message, width)))
        imgui.set_next_window_pos(popover_position(req.anchor, size, safe), imgui.Cond.ALWAYS)
        imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
        flags = (
            imgui.WindowFlags.NO_RESIZE
            | imgui.WindowFlags.NO_COLLAPSE
            | imgui.WindowFlags.NO_TITLE_BAR
            | imgui.WindowFlags.NO_SCROLLBAR
            | imgui.WindowFlags.NO_SAVED_SETTINGS
            | imgui.WindowFlags.NO_MOVE
        )
        choice: ConfirmPopoverChoice | None = None
        if imgui.begin_popup(POPUP_ID, flags):
            choice = draw_confirm_popover_body(req.message, req.skip, "##ClearConfirm")
            req.skip = choice.skip
            escaped = imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False)
            if choice.confirmed or choice.cancelled or escaped:
                imgui.close_current_popup()
                self._request = None
            imgui.end_popup()
        pop_confirm_popover_style()
        self._fonts.pop_font()
        if choice is not None and choice.confirmed:
            if choice.skip:
                self._remember(req.key)
            req.on_confirm()
