"""One credit-refresh action shared by both account surfaces."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from slimgui import imgui

from .app.themes import get_theme
from .refresh_icon_button import draw_refresh_icon_visual
from .tooltip import draw_text_tooltip
from .widgets import CustomWidgets
from ...i18n import _T

if TYPE_CHECKING:
    from ..panels.app import AIStudio


def draw_refresh_action_button(
    app: "AIStudio",
    button_id: str,
    size: tuple[float, float],
    *,
    icon_size: float,
    busy: bool,
    enabled: bool,
    subject: str,
    hover_key: str,
    action: "Callable[[], bool]",
) -> bool:
    """Spinning refresh control: disabled while ``busy``, ``action`` runs on click."""
    enabled = bool(enabled) and not busy
    imgui.begin_disabled(not enabled)
    try:
        clicked = CustomWidgets.button(button_id, size, sound_key="account_refresh")
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        hovered = imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED)
    finally:
        imgui.end_disabled()
    theme = get_theme()
    button_label = theme.controls.buttons.default.label
    if busy:
        tint = theme.palette.accent
    elif not enabled:
        tint = button_label.disabled
    elif hovered:
        tint = button_label.hovered
    else:
        tint = button_label.normal
    draw_refresh_icon_visual(
        button_id, "account/refresh", (lo[0] + hi[0]) * .5, (lo[1] + hi[1]) * .5,
        icon_size, hovered=busy or hovered,
        tint_col=tint,
    )
    draw_text_tooltip(app, f"{_T('Refresh')} · {subject}",
                      (_T("Refreshing credits"),) if busy else (), anchor=(lo, hi),
                      hover_key=hover_key, hover_delay_ms=250, hovered=hovered)
    if clicked and enabled:
        return bool(action())
    return False


def draw_credit_refresh_button(
    app: "AIStudio",
    button_id: str,
    size: tuple[float, float],
    *,
    icon_size: float = 24.0,
) -> bool:
    account = app.state
    return draw_refresh_action_button(
        app, button_id, size, icon_size=icon_size,
        # Smoke hosts substitute the account with a namespace that has no busy flag.
        busy=bool(getattr(account, "account_balances_loading", False)),
        enabled=bool(account.is_logged_in()),
        subject=_T("Credits"), hover_key="credits:" + button_id,
        action=account.refresh_account_balances,
    )
