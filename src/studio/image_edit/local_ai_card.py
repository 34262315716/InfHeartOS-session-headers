"""One inline progress card per owner; each keeps its own animation clock."""
from __future__ import annotations

from time import monotonic

from slimgui import imgui

from ..gui.app.themes.update_presentation import update_presentation_colors
from ..gui.components.download_progress import DownloadProgressSpec, download_progress_height, draw_download_progress


class ProgressCard:
    """Draws a full-width ``DownloadProgressSpec`` card at the cursor and advances past it."""

    def __init__(self) -> None:
        self._key: tuple[str, str] = ("", "")
        self._shown_at = 0.0

    def draw(self, unit: float, spec: DownloadProgressSpec, key: str) -> None:
        # The indeterminate segment restarts only when the card's meaning changes.
        if self._key != (key, spec.title):
            self._key = (key, spec.title)
            self._shown_at = monotonic()
        width = imgui.get_content_region_avail()[0]
        if width <= 0.0:
            return
        draw_download_progress(imgui.get_window_draw_list(), imgui.get_cursor_screen_pos(), width, spec,
                               update_presentation_colors(), unit, monotonic() - self._shown_at)
        imgui.dummy((width, download_progress_height(unit)))
