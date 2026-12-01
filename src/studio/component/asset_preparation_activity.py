"""Asset download handoffs presented by the existing Activity island."""
from __future__ import annotations

from collections.abc import Iterator

from slimgui import imgui

from ..gui.scene_surfaces import draw_framed_surface
from ..gui.window_bounds import get_scene_content_rect
from ..scene_actions.activity import Activity
from ...i18n import _T


class AssetPreparationActivity:
    def _init_asset_preparation(self) -> None:
        self._preparation_detail_id = ""
        self._preparation_detail_requested = False

    def _preparation_records(self) -> Iterator[Activity]:
        drag = getattr(self.app, "asset_drag", None)
        queue = getattr(drag, "preparations", None)
        if queue is None:
            return
        for record in tuple(queue.records.values()):
            yield Activity(
                "asset_preparation:" + record.id, "asset_preparation", record.label,
                "running" if record.status == "placing" else record.status,
                record.message, created_at=record.created_at,
                finished_at=record.finished_at, revision=f"{record.id}:attempt:{record.attempt}",
                target_id=record.id, can_cancel=record.status in {"preparing", "waiting"},
                result_ready=False, acknowledged=record.acknowledged,
                source_locations=record.payload.source_locations,
                media_kind=record.payload.media_kind, thumbnail_path=record.payload.preview_path,
            )

    def _preparation_action(self, item: Activity, action: str) -> None:
        queue = self.app.asset_drag.preparations
        suffix = item.revision.rpartition(":attempt:")[2]
        if not suffix.isdecimal():
            return
        attempt = int(suffix)
        callbacks = {"cancel": queue.cancel, "retry": queue.retry, "reposition": queue.reposition}
        callback = callbacks.get(action)
        if callback is None:
            return

        def run(_context) -> None:
            if self._closed:
                return
            callback(item.target_id, attempt=attempt)
            self._next_poll = 0.0

        self.app.schedule_action(run)

    def _draw_preparation_detail(self) -> None:
        popup = "##AssetPreparationDetails"
        if self._preparation_detail_requested:
            imgui.open_popup(popup)
            self._preparation_detail_requested = False
        if not self._preparation_detail_id:
            return
        item = next((entry for entry in self._preparation_records()
                     if entry.target_id == self._preparation_detail_id), None)
        if item is None:
            self._preparation_detail_id = ""
            return
        unit, safe = self._unit, get_scene_content_rect(self.app)
        imgui.set_next_window_size((max(1, min(440 * unit, safe.width)),
                                    max(1, min(270 * unit, safe.height))), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (16 * unit, 14 * unit))
        opened = imgui.begin_popup(popup, imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_BACKGROUND)
        try:
            if not opened:
                self._preparation_detail_id = ""
                return
            self._publish_window("scene:activity:preparation:menu")
            lo, size = imgui.get_window_pos(), imgui.get_window_size()
            self.detail_rect = (lo[0], lo[1], size[0], size[1])
            draw_framed_surface(imgui.get_window_draw_list(), lo,
                                (lo[0] + size[0], lo[1] + size[1]), theme=self._theme, unit=unit)
            available = imgui.get_content_region_avail()
            visible = imgui.begin_child("##PreparationBody", (0, max(1, available[1] - 48 * unit)))
            try:
                if visible:
                    imgui.text_wrapped(_T(item.title))
                    imgui.push_style_color(imgui.Col.TEXT, self._theme.palette.text_muted)
                    try:
                        imgui.text_wrapped(_T(item.message))
                    finally:
                        imgui.pop_style_color()
            finally:
                imgui.end_child()
            imgui.push_id(item.revision)
            try:
                if item.status == "waiting":
                    button_width = max(1, (available[0] - 8 * unit) * 0.5)
                    if self._action_button("place:" + item.key, "Choose placement", button_width):
                        self._preparation_action(item, "reposition")
                        imgui.close_current_popup()
                    imgui.same_line(spacing=8 * unit)
                    if self._action_button("stop:" + item.key, "Cancel preparation", button_width):
                        self._preparation_action(item, "cancel")
                        imgui.close_current_popup()
                elif item.can_cancel:
                    if self._action_button("stop:" + item.key, "Cancel preparation", available[0]):
                        self._preparation_action(item, "cancel")
                        imgui.close_current_popup()
                elif item.status == "error":
                    if self._action_button("retry:" + item.key, "Retry", available[0]):
                        self._preparation_action(item, "retry")
                        imgui.close_current_popup()
                elif item.terminal and self._action_button("read:" + item.key, "Mark as read", available[0]):
                    self._acknowledge(item)
                    imgui.close_current_popup()
            finally:
                imgui.pop_id()
        finally:
            if opened:
                imgui.end_popup()
            imgui.pop_style_var()
