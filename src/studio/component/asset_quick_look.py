"""Temporary workbench preview using the library's existing viewer and data."""
from __future__ import annotations

from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from .asset_browser import AssetBrowser
from ..assets.browser_model import project_assets, record_preview_key
from ..gui.asset_browser_chrome import draw_browser_icon_button, browser_button_feedback
from ..gui.app.themes.asset_browser import asset_browser_colors
from ..gui.header_close import draw_header_close_button
from ..gui.material_symbols import material_icon
from ..gui.paint import draw_centered_icon, draw_ellipsized_text
from ..gui.widgets import CustomWidgets
from ..gui.window_bounds import get_viewport_safe_rect
from ..gui.overlay_manager import OverlayLevel
from ..image_edit.fullscreen import ImageEditFullscreen
from ...i18n import _T

if TYPE_CHECKING:
    from ..panels.app import AIStudio


class AssetQuickLook:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.browser = AssetBrowser(app, app.settings_panel._online_history, persistent=False)
        self.visible = False
        self.details = True
        self._source_details = False
        self._native_space: bpy.types.SpaceView3D | None = None
        self._native_regions = (False, False)
        self._drag_hidden = False
        self._focus = False
        self._press: tuple[float, float] | None = None
        self.panel_rect: tuple[float, float, float, float] | None = None
        # Blender Focus Mode of the Studio's viewport, entered from a timer
        # because screen_full_area must not run inside the modal draw.
        self._fullscreen = ImageEditFullscreen(lambda: None, app.host_area)

    def open(self, *, asset_id: str = "", record: dict | None = None,
             output_path: str = "", show_details: bool = False) -> None:
        browser = self.browser
        browser.refresh(force=True)
        if record is not None:
            projected = project_assets(list(browser.snapshot.assets.values()), [record], browser.service.store.root,
                                       heal_path=browser.heal_history_path)
            projected = [row for row in projected if row.generations]
            managed_ids = {row.managed.id for row in projected if row.managed}
            by_key = {row.key: row for row in browser.rows}
            by_key = {key: row for key, row in by_key.items() if not row.managed or row.managed.id not in managed_ids}
            by_key.update((row.key, row) for row in projected)
            browser.rows = list(by_key.values())
            key = record_preview_key(projected, record, output_path=output_path)
        else:
            key = next((row.key for row in browser.rows if row.managed and row.managed.id == asset_id), "")
        if not key:
            return
        browser._filter_token = None
        browser.open_preview(key)
        self._source_details = show_details
        if show_details:
            self.details = True
            browser.inspector.reveal_generation()
        if not self.visible:
            # WINDOW POST_PIXEL is composed before native TOOLS/UI regions.
            # Own those regions while in quick look instead of drawing beneath
            # them or guessing offsets from a previous frame's sidebar width.
            space = self.app.context.area.spaces.active
            if isinstance(space, bpy.types.SpaceView3D):
                self._native_space = space
                self._native_regions = (space.show_region_toolbar, space.show_region_ui)
                space.show_region_toolbar = space.show_region_ui = False
        self.visible, self._focus = True, True
        self._press = None

    def close(self) -> None:
        if self.visible:
            self.browser.suspend()
            self.browser.state.preview = ""
            self.visible = False
            self.browser.history.keyboard_owned = False
            self.browser.history.pointer_owned = False
            self.app.overlay_manager.invalidate_owner("assets:quick-look")
            space = self._live_native_space()
            if space is not None and not self._drag_hidden:
                space.show_region_toolbar, space.show_region_ui = self._native_regions
            self._native_space = None
            self._drag_hidden = False
            if self._fullscreen.focus_active or self._fullscreen.wants_fullscreen:
                self._fullscreen.request_exit()

    def _live_native_space(self) -> bpy.types.SpaceView3D | None:
        """The viewport space whose panels quick look owns, or None once Blender freed it.

        Closing its screen (a temporary window, a workspace switch, a file load)
        leaves the stored reference dangling, and writing through it crashes Blender.
        """
        space = self._native_space
        if space is None:
            return None
        key = space.as_pointer()
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                for candidate in area.spaces:
                    if candidate.as_pointer() == key:
                        return candidate
        self._native_space = None
        return None

    @property
    def covers_workspace(self) -> bool:
        return self.visible and not self.app.asset_drag.history_source_hidden("assets:quick-look")

    def sync_drag_visibility(self) -> None:
        if not self.visible:
            return
        hidden = self.app.asset_drag.history_source_hidden("assets:quick-look")
        self.browser.viewer.set_drag_hidden(hidden)
        if hidden != self._drag_hidden:
            self._drag_hidden = hidden
            space = self._live_native_space()
            if space is not None:
                if hidden:
                    space.show_region_toolbar, space.show_region_ui = self._native_regions
                else:
                    self._native_regions = (space.show_region_toolbar, space.show_region_ui)
                    space.show_region_toolbar = space.show_region_ui = False
            if not hidden:
                self._focus = True
        if hidden:
            self.app.overlay_manager.invalidate_owner("assets:quick-look")
            self.browser.history.keyboard_owned = self.browser.history.pointer_owned = False
            self._press = None
            self.panel_rect = None

    def draw(self) -> None:
        if not self.visible:
            return
        browser, unit = self.browser, self.browser.unit
        self.sync_drag_visibility()
        if self._drag_hidden:
            return
        had_popup = (imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID)
                     or browser._menu.is_active() or self.app.overlay_manager.native_popup_active)
        editing = imgui.get_io().want_text_input
        if not browser.state.preview:
            self.close()
            return
        viewport = imgui.get_main_viewport()
        x, y = viewport.pos
        width, height = viewport.size
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        if self._focus:
            imgui.set_next_window_focus()
            self._focus = False
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
                 | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
                 | imgui.WindowFlags.NO_SAVED_SETTINGS)
        imgui.push_style_color(imgui.Col.WINDOW_BG, (0.015, .016, .02, 1.0))
        imgui.begin("##AssetQuickLook", flags=flags)
        try:
            self.app.overlay_manager.register_current_window(level=OverlayLevel.MODAL_DIM, owner="assets:quick-look")
            colors = asset_browser_colors()
            safe = get_viewport_safe_rect(width, height, self.app.screen_scale)
            left, top = x + safe.x_min, y + safe.y_min
            w, h = safe.width, safe.height
            self.panel_rect = (left, top, w, h)
            rows = browser.resolve([browser.state.preview])
            if not rows:
                return
            row = rows[0]
            fullscreen = self._fullscreen
            toggle_w = 36 * unit if fullscreen.automatic_fullscreen_available else 0
            title_lo = (left + 20 * unit, top)
            browser.viewer.draw_title_source(row, title_lo, (max(1, w - 204 * unit - toggle_w), 60 * unit))
            neighbors = browser.filtered()
            index = next((i for i, value in enumerate(neighbors) if value.key == row.key), 0)
            draw_ellipsized_text(imgui.get_window_draw_list(), (left + w - 180 * unit - toggle_w, top),
                (left + w - 126 * unit - toggle_w, top + 60 * unit), f"{index + 1} / {len(neighbors)}", colors["muted"],
                align=(.5, .5))
            if toggle_w:
                on = fullscreen.wants_fullscreen
                imgui.set_cursor_screen_pos((left + w - 114 * unit, top + 16 * unit))
                if draw_browser_icon_button(
                    "##QuickLookFullscreen", material_icon("window_unmaximize" if on else "window_maximize"),
                    "Exit Fullscreen" if on else "Fullscreen", unit=unit, active=on,
                ):
                    if on:
                        fullscreen.request_exit()
                    else:
                        fullscreen.request_enter(self.app.context.window)
                browser._rect("quick:fullscreen")
            imgui.set_cursor_screen_pos((left + w - 78 * unit, top + 16 * unit))
            if draw_browser_icon_button("##QuickLookDetails", material_icon("properties"), "Details", unit=unit, active=self.details):
                self.details = not self.details
            browser._rect("quick:details")
            imgui.set_cursor_screen_pos((left + w - 42 * unit, top + 16 * unit))
            if draw_header_close_button("##QuickLookClose", 28 * unit):
                self.close()
            browser._rect("quick:close")
            body_top, body_height = top + 60 * unit, max(1, h - 60 * unit)
            imgui.set_cursor_screen_pos((left, body_top))
            imgui.begin_child("##QuickLookBody", (w, body_height), window_flags=imgui.WindowFlags.NO_SCROLLBAR)
            try:
                side = min(280 * unit, w * .3) if self.details and w > 650 * unit else 0
                stacked = min(body_height * .5, 400 * unit) if self.details and self._source_details and not side else 0
                canvas_width = w - side - (10 * unit if side else 0)
                canvas_height = max(1, body_height - stacked - (10 * unit if stacked else 0))
                browser.viewer.draw(row, canvas_width, canvas_height, compact=True)
                if side:
                    imgui.set_cursor_screen_pos((left + w - side, body_top))
                    browser.inspector.draw(side, body_height, generation_first=self._source_details)
                elif stacked:
                    imgui.set_cursor_screen_pos((left, body_top + canvas_height + 10 * unit))
                    browser.inspector.draw(w, stacked, generation_first=True)
                # Native child owns input above the model canvas and prevents
                # a navigation press from also starting orbit or blank-close.
                for delta, key, icon in ((-1, "previous", "left"), (1, "next", "right")):
                    px = left + 14 * unit if delta < 0 else left + canvas_width - 60 * unit
                    py = body_top + (canvas_height - 46 * unit) / 2
                    imgui.set_cursor_screen_pos((px, py))
                    imgui.push_style_color(imgui.Col.CHILD_BG, colors["preview_dock"])
                    imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, 23 * unit)
                    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
                    imgui.begin_child("##QuickNavigation" + key, (46 * unit, 46 * unit), window_flags=imgui.WindowFlags.NO_SCROLLBAR)
                    try:
                        if CustomWidgets.invisible_button("##Quick" + key, (46 * unit, 46 * unit)):
                            browser.adjacent(delta)
                        browser._rect("quick:" + key)
                        draw = imgui.get_window_draw_list()
                        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
                        fill = browser_button_feedback("##Quick" + key, colors["preview_dock"])
                        draw.add_rect_filled(lo, hi, imgui.get_color_u32(fill), 23 * unit)
                        draw_centered_icon(imgui.get_window_draw_list(), imgui.get_item_rect_min(), imgui.get_item_rect_max(),
                            material_icon("back"), (25 * unit, 25 * unit), colors["on_action"] if imgui.is_item_hovered() else colors["text"], flip_x=delta > 0)
                    finally:
                        imgui.end_child()
                        imgui.pop_style_var(2)
                        imgui.pop_style_color()
            finally:
                imgui.end_child()
            io = imgui.get_io()
            mx, my = io.mouse_pos
            outside = not (left <= mx <= left + w and top <= my <= top + h)
            blank = (outside and imgui.is_window_hovered()) or browser.viewer.blank_hovered
            popup = imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID) or browser._menu.is_active()
            if imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
                self._press = (mx, my) if blank and not popup else None
            if imgui.is_mouse_released(imgui.MouseButton.LEFT):
                if (self._press is not None and blank and not popup
                        and (mx - self._press[0]) ** 2 + (my - self._press[1]) ** 2 < (5 * unit) ** 2
                        and self.app.asset_drag.payload is None):
                    self.close()
                self._press = None
            if (not had_popup and not popup and not editing and not self.app.asset_drag.history_cancel_owned
                    and not imgui.get_io().want_text_input
                    and imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS)):
                if row.kind in {"video", "audio"} and imgui.is_key_pressed(imgui.Key.KEY_SPACE, repeat=False):
                    browser.viewer.player.toggle()
                if imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW, repeat=False):
                    browser.adjacent(-1)
                if imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW, repeat=False):
                    browser.adjacent(1)
            browser.history.keyboard_owned = self.visible
            browser.history.pointer_owned = self.visible
            browser._menu.draw(self.app)
            browser._folder_popups()
            if (not had_popup and not popup and not editing and not self.app.asset_drag.history_cancel_owned
                    and not imgui.get_io().want_text_input
                    and imgui.get_frame_count() != browser._preview_opened_frame
                    and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False)):
                self.close()
        finally:
            imgui.end()
            imgui.pop_style_color()
