"""Transient reference selection in the full, shared asset-library window."""
from __future__ import annotations

from typing import TYPE_CHECKING

from slimgui import imgui

from .asset_browser import AssetBrowser
from .online_history_window import OnlineHistoryWindow
from ..assets.browser_model import BrowserAsset, BrowserState
from ..gui.asset_drag_payload import AssetDragPayload
from ...i18n import _T

if TYPE_CHECKING:
    from ..panels.app import AIStudio


class AssetPicker:
    OWNER = "assets:reference"

    def __init__(self, app: AIStudio, *, confirm_label: str = "Use as reference", draggable: bool = False,
                 focus: bool = False) -> None:
        """``draggable`` lets rows drag onto drop targets; the window hides while the drag runs.

        ``focus`` raises the picker above windows that took focus since it last
        showed (a reopened window keeps its old z-order); typed @-searches leave
        it off so the text input keeps the keyboard.
        """
        self.app = app
        main = app.settings_panel._history_window
        self.browser = AssetBrowser(app, app.settings_panel._online_history,
                                    persistent=False, selection_mode=True)
        self.browser.confirm_label = confirm_label
        self.browser.drag_owner = self.OWNER if draggable else ""
        self.browser.state = BrowserState.decode(main.browser.state.encode())
        self.browser.state.selected = []
        self.browser.state.preview = ""
        if self.browser.state.section in {"trash", "tasks", "tags", "themes"}:
            self.browser.state.section = "all"
        self.window = OnlineHistoryWindow(app, app.settings_panel._online_history,
            browser=self.browser, owner=self.OWNER, geometry_owner=main)
        main.close()
        self.window.open(focus=focus)
        self.cancelled = False
        self.accepted: tuple[str, ...] = ("image", "video", "audio", "model", "group")
        self._query_context: tuple[str, str] | None = None
        self._query_text: str | None = None
        self.query_start = self.query_end = 0

    def bind_query(self, text: str, start: int, end: int) -> None:
        """Keep the surrounding draft fixed while the native editor owns @search."""
        self.query_start = max(0, min(start, len(text)))
        self.query_end = max(self.query_start + 1, min(end, len(text)))
        self._query_context = (text[:self.query_start], text[self.query_end:])
        self.sync_query(text)

    def query_matches(self, text: str) -> bool:
        if self._query_context is None:
            return False
        prefix, suffix = self._query_context
        return (len(text) >= len(prefix) + len(suffix) + 1
                and text.startswith(prefix + "@") and text.endswith(suffix))

    def sync_query(self, text: str) -> bool:
        """Update only the transient search; direct library searches stay usable."""
        if not self.query_matches(text):
            return False
        if text != self._query_text:
            self.query_end = len(text) - len(self._query_context[1])
            self.browser.state.search = text[self.query_start + 1:self.query_end]
            self.browser.state.scroll = 0
            self._query_text = text
        return True

    def close(self) -> None:
        self.window.close()

    def rows(self) -> list[BrowserAsset]:
        self.browser.accepted_kinds = self.accepted
        return self.browser.filtered()

    def payload(self, keys: list[str]) -> AssetDragPayload | None:
        rows = {row.key: row for row in self.browser.rows if row.kind in self.accepted and not row.hidden}
        chosen = [rows[key] for key in keys if key in rows]
        if not chosen or len(chosen) != len(keys):
            return None
        self.browser.state.selected = keys[:]
        try:
            return self.browser.freeze_payload(keys[0])
        except ValueError as error:
            self.app.push_error_message(_T(str(error)))
            return None

    def draw(self, *, accept: bool = False) -> AssetDragPayload | None:
        self.browser.accepted_kinds = self.accepted
        preview_open = bool(self.browser.state.preview)
        self.window.draw()
        if not self.window.visible or self.browser.reference_cancelled:
            self.cancelled = True
        if (not self.app.overlay_manager.native_popup_active
                and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID)
                and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False)):
            if preview_open:
                if self.browser.state.preview:
                    self.browser.viewer.close_detail()
            else:
                self.cancelled = True
        confirmed, self.browser.selection_confirmed = self.browser.selection_confirmed, False
        if confirmed or (accept and not preview_open):
            return self.payload(self.browser.state.selected)
        return None
