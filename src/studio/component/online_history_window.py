"""A movable history browser that leaves cross-panel drag destinations usable."""
from __future__ import annotations

from typing import TYPE_CHECKING

from slimgui import imgui

from .asset_browser import AssetBrowser
from ..gui.asset_browser_chrome import BROWSER_CHROME_ACTIONS_WIDTH, draw_asset_browser_chrome
from ..gui.app.themes.asset_browser import asset_browser_colors

from ..gui.display_scale import ui_unit

from ..gui.app.style_scopes import push_shell_window
from ..gui.overlay_manager import OverlayLevel
from ..gui.panel_resize import draw_window_resize_handles
from ..gui.os_header_layout import HEADER_MIN_LANE_WIDTH, header_unit, os_header_layout
from ..gui.history_window_layout import (
    Rect, decode_history_window, default_history_window, encode_history_window,
    fit_history_window, history_window_safe_rect, remember_history_window,
    restore_history_window,
)
from ..gui.window_maximize import WindowMaximize
from ..gui.window_bounds import get_header_content_rect, get_scene_content_rect, get_viewport_safe_rect
from ...utils import get_pref, mark_preferences_changed

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from .online_generation_history import OnlineGenerationHistory


class OnlineHistoryWindow:
    def __init__(self, app: AIStudio, history: OnlineGenerationHistory, *,
                 browser: AssetBrowser | None = None, owner: str = "history:online",
                 geometry_owner: OnlineHistoryWindow | None = None) -> None:
        self.app, self.history = app, history
        self.browser = browser if browser is not None else AssetBrowser(app, history)
        self.owner = owner
        self.geometry_owner = geometry_owner
        self.visible = False
        self.rect: tuple[float, float, float, float] | None = None
        self.position: tuple[float, float] | None = None
        self.size: tuple[float, float] | None = None
        self.header_rect: Rect | None = None
        self.more_rect: Rect | None = None
        self.reset_rect: Rect | None = None
        self.refresh_rect: Rect | None = None
        self.close_rect: Rect | None = None
        self._preferred = decode_history_window(get_pref().online_history_window_layout)
        self._host: tuple[Rect, float] | None = None
        self._safe: Rect | None = None
        self._focus_on_open = False
        # Linked pickers share the owner's geometry, so only owners maximize.
        self.maximize = WindowMaximize(self._focus_changed if geometry_owner is None else None)

    def _focus_changed(self, maximize: WindowMaximize, active: bool) -> None:
        """Forward to the app's Focus Mode holder, resolved only when maximize changes."""
        self.app.window_focus.changed(maximize, active)

    def open(self, *, focus: bool = True) -> None:
        """Programmatic navigation is idempotent; entry controls call toggle."""
        self._focus_on_open = focus and not self.visible
        self.visible = True
        if self.browser.selection_mode:
            self.app._reference_library_window = self
        self.browser.refresh(force=True)

    def toggle(self) -> None:
        if self.visible:
            self.close()
        else:
            self.open()

    def stale_hover_at(self, position: tuple[float, float] | None) -> bool:
        """The event left this window before ImGui received its new position."""
        if not self.visible or self.rect is None or position is None:
            return False
        x, y, width, height = self.rect
        old_x, old_y = self.app.io.mouse_pos
        return (x <= old_x < x + width and y <= old_y < y + height
                and not (x <= position[0] < x + width and y <= position[1] < y + height))

    def close(self) -> None:
        self.visible = False
        self.maximize.set(False)
        if self.app.__dict__.get("_reference_library_window") is self:
            self.app._reference_library_window = None
        self.rect = None
        self.header_rect = self.more_rect = self.reset_rect = self.refresh_rect = self.close_rect = None
        if not self.browser.selection_mode:
            self.history.cancel_selection_gesture()
        self.browser.suspend()
        self.app.overlay_manager.invalidate_owner(self.owner)

    def finish_scene_drop(self) -> None:
        """Apply visibility once at acceptance, never from deferred import callbacks."""
        self.history.selection.end_gesture()
        if not get_pref().history_reopen_after_scene_drop:
            self.close()

    def reset_layout(self) -> None:
        if self.geometry_owner is not None:
            self.geometry_owner.reset_layout()
        self.position = self.size = None
        self._host = self._preferred = None
        get_pref().online_history_window_layout = ""
        mark_preferences_changed()

    def refresh_history(self) -> None:
        """Refresh the local task projection and the online history page."""
        self.app.refresh_task_all()
        self.history.refresh()
        self.browser.refresh(force=True)

    def _remember_layout(self) -> None:
        if self.geometry_owner is not None:
            self.geometry_owner.position, self.geometry_owner.size = self.position, self.size
            self.geometry_owner._safe = self._safe
            self.geometry_owner._remember_layout()
            return
        if self.position is None or self.size is None or self._safe is None:
            return
        self._preferred = remember_history_window(self.position, self.size, self._safe,
                                                  max(self.app.screen_scale, 1e-6))
        get_pref().online_history_window_layout = encode_history_window(self._preferred)
        mark_preferences_changed()

    def _resolve_layout(self) -> Rect:
        if self.geometry_owner is not None:
            safe = self.geometry_owner._resolve_layout()
            self.position, self.size = self.geometry_owner.position, self.geometry_owner.size
            self._safe = safe
            return safe
        scale = max(self.app.screen_scale, 1e-6)
        viewport = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, scale)
        header_safe = get_header_content_rect(self.app, minimum_width=HEADER_MIN_LANE_WIDTH * header_unit(scale))
        header = os_header_layout(header_safe, scale)["row"]
        safe = history_window_safe_rect((viewport.x_min, viewport.y_min, viewport.width, viewport.height),
                                        header, ui_unit(scale))
        host = safe, scale
        if self.position is None or self.size is None or self._host != host:
            if self._preferred is not None:
                self.position, self.size = restore_history_window(self._preferred, safe, scale)
            else:
                scene = get_scene_content_rect(self.app)
                self.position, self.size = default_history_window(
                    safe, (scene.x_min, scene.y_min, scene.width, scene.height),
                    self.app.history_panel.window_rect, ui_unit(scale),
                )
        self.position, self.size = fit_history_window(self.position, self.size, safe)
        self._safe, self._host = safe, host
        return safe

    def _resize(self, delta: tuple[float, float], edges: tuple[str, ...]) -> None:
        if self.rect is None or self._safe is None:
            return
        sx, sy, sw, sh = self._safe
        unit = ui_unit(self.app.screen_scale)
        x, y, w, h = self.rect
        right, bottom = x + w, y + h
        min_w, min_h = min(400 * unit, sw), min(300 * unit, sh)
        if "left" in edges:
            x = min(max(x + delta[0], sx), right - min_w)
        if "right" in edges:
            right = max(min(right + delta[0], sx + sw), x + min_w)
        if "top" in edges:
            y = min(max(y + delta[1], sy), bottom - min_h)
        if "bottom" in edges:
            bottom = max(min(bottom + delta[1], sy + sh), y + min_h)
        self.position, self.size = fit_history_window((x, y), (right - x, bottom - y), self._safe)
        self._remember_layout()

    def draw(self) -> None:
        self.rect = None
        self.header_rect = self.more_rect = self.reset_rect = self.refresh_rect = self.close_rect = None
        if not self.visible:
            self.app.overlay_manager.invalidate_owner(self.owner)
            return
        drag = self.app.asset_drag
        source_hidden = drag.history_source_hidden(self.owner)
        self.browser.viewer.set_drag_hidden(source_hidden)
        source_alpha = drag.source_visibility(self.owner)
        if source_hidden:
            self.app.overlay_manager.invalidate_owner(self.owner)
            if source_alpha <= 0.001:
                return
        unit = ui_unit(self.app.screen_scale)
        safe = self._resolve_layout()
        maximize = (self.geometry_owner or self).maximize
        if maximize.active:
            full = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height,
                                          max(self.app.screen_scale, 1e-6))
            pos, size = (full.x_min, full.y_min), (full.width, full.height)
        else:
            pos, size = self.position, self.size
        imgui.set_next_window_pos(pos, imgui.Cond.ALWAYS)
        imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
        if self._focus_on_open:
            imgui.set_next_window_focus()
            self._focus_on_open = False
        scope = push_shell_window()
        self.app.font_manager.push_content_font(13 * unit)
        imgui.push_style_var(imgui.StyleVar.ALPHA, imgui.get_style().alpha * source_alpha)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (8 * unit, 8 * unit))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (7 * unit, 6 * unit))
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (6 * unit, 5 * unit))
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_SAVED_SETTINGS |
                 imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_BACKGROUND |
                 imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        if self.browser.selection_mode:
            flags |= imgui.WindowFlags.NO_FOCUS_ON_APPEARING
        if source_hidden:
            flags |= imgui.WindowFlags.NO_INPUTS
        try:
            shown = imgui.begin("##OnlineHistoryBrowser:" + self.owner, False, flags)[0]
            try:
                x, y = imgui.get_window_pos()
                w, h = imgui.get_window_size()
                if not source_hidden:
                    self.rect = (x, y, w, h)
                    self.app.overlay_manager.register_current_window(level=OverlayLevel.PICKER if self.browser.selection_mode else OverlayLevel.FLOATING, owner=self.owner)
                imgui.get_window_draw_list().add_rect_filled((x, y), (x + w, y + h),
                    imgui.get_color_u32(asset_browser_colors()["bg"]), 8 * unit)
                if not shown:
                    return
                start = imgui.get_cursor_screen_pos()
                available = imgui.get_content_region_avail()[0]
                sidebar = (164 if available >= 650 * unit else 120) * unit
                header = draw_asset_browser_chrome("OnlineHistoryHeader", available, sidebar, unit=unit,
                                                   maximized=maximize.active)
                if not source_hidden:
                    self.header_rect = header.title
                    self.more_rect = header.actions["more"]
                    self.reset_rect = header.actions.get("reset")
                    self.refresh_rect = header.actions.get("refresh")
                    self.close_rect = header.actions["close"]
                delta = header.drag
                if header.action == "reset":
                    self.reset_layout()
                elif header.action == "refresh":
                    self.refresh_history()
                elif header.action == "remove_missing":
                    self.browser.remove_missing_assets()
                elif header.action == "maximize":
                    maximize.toggle()
                    self._focus_on_open = True
                if header.action == "close":
                    self.close()
                if self.visible:
                    # At the minimum window width, keep the search usable on a
                    # second row instead of overlapping the brand or actions.
                    actions = BROWSER_CHROME_ACTIONS_WIDTH * unit
                    wrapped = available - sidebar - actions < 280 * unit
                    toolbar_x = start[0] if wrapped else start[0] + sidebar + 10 * unit
                    toolbar_y = start[1] + (36 * unit if wrapped else 0)
                    toolbar_width = available if wrapped else available - sidebar - actions
                    # The sidebar plate starts below the header band, so the
                    # brand sits on the window like the title beside it.
                    body_top = toolbar_y + 49 * unit
                    imgui.get_window_draw_list().add_rect_filled((x + 8 * unit, body_top),
                        (x + 8 * unit + sidebar, y + h - 8 * unit),
                        imgui.get_color_u32(asset_browser_colors()["sidebar"]), 5 * unit)
                    imgui.set_cursor_screen_pos((toolbar_x, toolbar_y))
                    toolbar_drag = self.browser.draw_toolbar(toolbar_width)
                    if toolbar_drag != (0.0, 0.0):
                        delta = toolbar_drag
                    imgui.set_cursor_screen_pos((start[0], body_top))
                    self.browser.draw()
                    if not source_hidden:
                        self.browser.register_external_import((x, body_top), (x + w, y + h))
                if maximize.active:
                    pass  # The windowed rect stays untouched so Restore returns to it.
                elif delta != (0.0, 0.0):
                    self.position, self.size = fit_history_window((x + delta[0], y + delta[1]), self.size, safe)
                    self._remember_layout()
                if not maximize.active:
                    # Keep edge hit areas inside the padding at every display scale.
                    draw_window_resize_handles("##OnlineHistory", self._resize,
                                               handle=min(14 * unit, 8 * ui_unit(self.app.screen_scale)))
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(4)
            imgui.pop_font()
            scope.pop()
