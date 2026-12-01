"""Existing Activity presentation for modal scene imports and cancellation."""
from __future__ import annotations

from collections.abc import Iterator

from slimgui import imgui

from ..gui.scene_drop_jobs import (
    SceneDropJob, active_scene_drop, acknowledge_scene_drop,
    request_scene_drop_cancel, scene_drop_progress_visible, scene_drop_records,
)
from ..gui.scene_surfaces import draw_framed_surface, scene_button
from ..gui.window_bounds import get_scene_content_rect
from ..scene_actions.activity import Activity
from ...i18n import _T


def scene_drop_message(record: SceneDropJob) -> str:
    if record.status == "rollback_failed":
        return _T("Scene import rollback failed. Save your project and reopen it.")
    if record.status == "error":
        return _T(record.error)
    if record.status == "cancelled":
        return _T("Import canceled; assets added during this import were removed")
    if record.status == "completed":
        return _T("Assets placed in the scene")
    step = record.step
    return _T(step.stage) + f" · {step.current} / {step.total}"


class SceneDropActivity:
    def _init_scene_drop_activity(self) -> None:
        self._scene_drop_detail_id = ""

    def _scene_drop_records(self) -> Iterator[Activity]:
        for record in scene_drop_records():
            if (record.active and record.id != self._scene_drop_detail_id
                    and not scene_drop_progress_visible(record)):
                continue
            yield Activity(
                "scene_drop:" + record.id, "scene_drop", "Import assets into scene",
                "error" if record.status == "rollback_failed" else record.status,
                scene_drop_message(record), created_at=record.created_at,
                finished_at=record.finished_at, revision=record.id,
                target_id=record.id, can_cancel=record.active and record.status != "rollback_failed",
                acknowledged=record.acknowledged, result_ready=record.status == "completed",
                source_locations=record.payload.source_locations,
                media_kind=record.payload.media_kind, thumbnail_path=record.payload.preview_path,
            )

    def _cancel_scene_drop(self, item: Activity) -> None:
        request_scene_drop_cancel(item.target_id)

    def _acknowledge_scene_drop(self, item: Activity) -> bool:
        return acknowledge_scene_drop(item.target_id)

    def _draw_scene_drop_progress(self) -> None:
        record = active_scene_drop()
        if record is None and self._scene_drop_detail_id:
            record = next((value for value in scene_drop_records()
                           if value.id == self._scene_drop_detail_id), None)
        if record is None:
            self._scene_drop_detail_id = ""
            return
        if record.id != self._scene_drop_detail_id and not scene_drop_progress_visible(record):
            record.cancel_rect = None
            return
        unit, safe = self._unit, get_scene_content_rect(self.app)
        width = min(420 * unit, safe.width)
        height = min(148 * unit, safe.height)
        anchor = self.window_rect
        left = min(max(safe.x_min, anchor[0] if anchor else safe.x_min + (safe.width - width) * 0.5),
                   safe.x_max - width)
        top = min(max(safe.y_min, anchor[1] + anchor[3] + 8 * unit if anchor else safe.y_min + 70 * unit),
                  safe.y_max - height)
        imgui.set_next_window_pos((left, top), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (14 * unit, 12 * unit))
        flags = (imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_BACKGROUND
                 | imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_MOVE
                 | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_NAV)
        opened, _visible = imgui.begin("##SceneDropProgress", flags=flags)
        try:
            if not opened:
                record.cancel_rect = None
                return
            self._publish_window("scene:activity:scene_drop")
            lo, size = imgui.get_window_pos(), imgui.get_window_size()
            draw_framed_surface(imgui.get_window_draw_list(), lo,
                                (lo[0] + size[0], lo[1] + size[1]), theme=self._theme, unit=unit)
            self._label(imgui.get_window_draw_list(), (left + 14 * unit, top + 12 * unit),
                        (left + width - 14 * unit, top + 38 * unit), scene_drop_message(record), size=18.75)
            label = record.step.label or _T("Import assets into scene")
            self._label(imgui.get_window_draw_list(), (left + 14 * unit, top + 42 * unit),
                        (left + width - 14 * unit, top + 66 * unit), label,
                        size=15, color=self._theme.palette.text_muted)
            imgui.set_cursor_screen_pos((left + 14 * unit, top + height - 60 * unit))
            rollback_failed = record.status == "rollback_failed"
            imgui.begin_disabled(rollback_failed)
            try:
                clicked = scene_button("##CancelSceneDrop:" + record.id,
                                       _T("Save your project and reopen it") if rollback_failed else
                                       _T("Cancel import (Esc)") if record.active else _T("Close"),
                                       size=(max(1, width - 28 * unit), 36 * unit),
                                       unit=unit, kind="tile")
            finally:
                imgui.end_disabled()
            pmin, pmax = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            if rollback_failed:
                record.cancel_rect = None
            elif record.active:
                region = self.app.context.region
                scale = self.app.screen_scale
                # Modal input is in Blender window coordinates. Keep exactly
                # the visible button rectangle; other UI must not leak through.
                record.cancel_rect = (region.x + pmin[0] * scale, region.y + region.height - 1 - pmax[1] * scale,
                                      region.x + pmax[0] * scale, region.y + region.height - 1 - pmin[1] * scale)
                if clicked:
                    request_scene_drop_cancel(record.id)
            elif clicked:
                acknowledge_scene_drop(record.id)
                self._scene_drop_detail_id = ""
        finally:
            imgui.end()
            imgui.pop_style_var()
