"""Account shortcuts share the Settings Center directory and asset menu renderer."""

from __future__ import annotations

from typing import TYPE_CHECKING

from slimgui import imgui

from ..context_menu.core import ContextMenuRenderer, MenuItem
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.themes import get_theme
from ..gui.overlay_manager import OverlayLevel
from ..gui.window_bounds import get_viewport_safe_rect

if TYPE_CHECKING:
    from ..panels.app import AIStudio


_POPUP = "##AccountSettingsMenu"


def activate_account(app: "AIStudio") -> None:
    """Open the account center for the header avatar entry point.

    The account center owns the signed-out authorization flow and displays the
    verification code there.  Opening the browser directly from the avatar
    made the next step invisible to users, especially while a login was already
    in progress, so both guest and waiting states now land on the same page.
    """
    app.settings_panel.open_unified("account")


class AccountMenu:
    def __init__(self, app: "AIStudio") -> None:
        self.app = app
        self.open = False
        self.window_rect: tuple[float, float, float, float] | None = None
        self.control_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._request: bool | None = None
        self._anchor = ((0.0, 0.0), (0.0, 0.0))
        self._theme = None
        self._items_key: tuple | None = None
        self._settings_items: list[MenuItem] = []
        self._session_items: list[MenuItem] = []
        self._logout_hover = (0.0, 0.0, 0.0, 0.0)
        self._logout_active = (0.0, 0.0, 0.0, 0.0)

    def toggle(self, anchor: tuple[tuple[float, float], tuple[float, float]]) -> None:
        self._request = not self.open
        self._anchor = anchor

    def suspend(self) -> None:
        """Release hidden input now and dismiss a retained native popup on return."""
        self.open = False
        self.window_rect = None
        self.control_rects.clear()
        self._request = False
        self.app.overlay_manager.invalidate_owner("account:settings-menu")

    def _refresh_items(self) -> None:
        app = self.app
        theme = get_theme()
        groups = app.settings_panel.account_menu_groups()
        logged_in = app.state.logged_in
        waiting = app.state.waiting_for_login
        key = (groups, logged_in, waiting)
        if self._theme is theme and self._items_key == key:
            return
        self._theme = theme
        self._items_key = key
        palette = theme.palette
        self._settings_items = [
            MenuItem(name=category, display_name=title,
                     icon=app.settings_panel.account_menu_icon(category),
                     category=heading, category_color=palette.accent)
            for heading, entries in groups for category, title in entries
        ]
        title = "Sign Out" if logged_in else "Waiting for sign-in" if waiting else "Sign In"
        self._session_items = [MenuItem(
            name="session", display_name=title,
            icon="account/logout" if logged_in else "settings/categories/account",
            category_color=palette.text_muted,
            enabled=logged_in or not waiting,
        )]
        self._logout_hover = (*palette.danger[:3], 0.20)
        self._logout_active = (*palette.danger[:3], 0.35)

    def draw(self) -> None:
        self.window_rect = None
        self.control_rects.clear()
        if self._request is not True and not imgui.is_popup_open(_POPUP):
            self.open = False
            self._request = None
            return
        self._refresh_items()
        app = self.app
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale, area_origin=True)
        estimated_width, estimated_height = ContextMenuRenderer.estimate_popup_size(
            self._settings_items + self._session_items)
        # The separate session row uses the same renderer after a divider.
        estimated_height += (1 + ContextMenuRenderer.ITEM_SPACING_Y * 2) * GLOBAL_SCALE
        width = min(estimated_width, max(1.0, safe.width))
        height = min(estimated_height, max(1.0, safe.height))
        _, anchor_max = self._anchor
        position = (max(safe.x_min, min(anchor_max[0] - width, safe.x_max - width)),
                    max(safe.y_min, min(anchor_max[1] + 8 * GLOBAL_SCALE, safe.y_max - height)))
        if self._request is True:
            imgui.open_popup(_POPUP)
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, 0.0), imgui.Cond.ALWAYS)
        imgui.set_next_window_size_constraints((width, 1.0), (width, height))
        ContextMenuRenderer.begin_popup_style()
        self.open = bool(imgui.begin_popup(_POPUP, imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_SAVED_SETTINGS))
        try:
            if not self.open:
                return
            try:
                with app.overlay_manager.popup_scope("account:settings-menu", OverlayLevel.NATIVE):
                    if self._request is False or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                        self._close()
                        return
                    clicked = ContextMenuRenderer.draw_items(
                        self._settings_items, app, item_rects=self.control_rects)
                    imgui.spacing()
                    imgui.separator()
                    logged_in = app.state.logged_in
                    if logged_in:
                        imgui.push_style_color(imgui.Col.BUTTON_HOVERED, self._logout_hover)
                        imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, self._logout_active)
                    try:
                        session_clicked = ContextMenuRenderer.draw_items(
                            self._session_items, app, item_rects=self.control_rects)
                    finally:
                        if logged_in:
                            imgui.pop_style_color(2)
                    self.window_rect = (*imgui.get_window_pos(), *imgui.get_window_size())
                    if clicked is not None:
                        self._close()
                        app.settings_panel.open_unified(clicked.name)
                    elif session_clicked is not None:
                        self._close()
                        if logged_in:
                            app.state.logout()
                        elif not app.state.waiting_for_login:
                            # The settings-menu session row keeps its explicit
                            # login action.  The avatar uses activate_account()
                            # above so it can first show the authorization code
                            # in the account center.
                            app.state.login()
            finally:
                imgui.end_popup()
        finally:
            self._request = None
            ContextMenuRenderer.end_popup_style()

    def _close(self) -> None:
        imgui.close_current_popup()
        self.open = False
