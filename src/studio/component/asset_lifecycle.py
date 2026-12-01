"""Library-owned recovery and purge confirmations using existing browser chrome."""
from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from os.path import commonpath
from threading import Event
from queue import Empty, Queue
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui
from ..assets.file_locations import external_status, ExternalStatusProbe
from ..assets.lifecycle import PurgeEstimate, PurgeResult, purge_assets, purge_estimate, relink_external, convert_to_copy
from ..assets.models import ManagedAsset
from ..assets.ui import invalidate_file_probe_cache, _asset_library_filter_glob
from ..gui.asset_browser_chrome import draw_browser_button, draw_browser_icon_button
from ..gui.material_symbols import material_icon
from ..gui.paint import draw_ellipsized_text
from ..gui.app.themes.asset_browser import asset_browser_colors
from ..gui.dialog import DialogAction, DialogOverlay, ModalDialog
from ..gui.texture import TexturePool
from ..ops import FileCallbackRegistry
from ...i18n import _T
from .asset_import import format_bytes

if TYPE_CHECKING:
    from .asset_browser import AssetBrowser
    from ..panels.app import AIStudio


class AssetLifecycle:
    def __init__(self, browser: AssetBrowser) -> None:
        self.browser = browser
        self.mode = ""
        self._open = False
        self.ids: tuple[str, ...] = ()
        self.paths: dict[str, Path] = {}
        self._estimate: Future[PurgeEstimate] | None = None
        self._work: Future[PurgeResult] | None = None
        self._cancel = Event()
        self._finished = False
        self.message = ""
        self._progress: Queue[tuple[int, int]] = Queue()
        self._completed = self._total = 0
        self.probe = ExternalStatusProbe(lambda asset: TexturePool._executor.submit(external_status, asset))
        self._dialog = ModalDialog("##AssetLifecycleConfirm", "##AssetLifecycleHeader")

    def status(self, asset: ManagedAsset) -> str:
        return self.probe.status(asset)

    def inspect(self, asset: ManagedAsset, width: float) -> None:
        unit = self.browser.unit
        status = self.status(asset)
        labels = {"available":"External reference", "missing":"File missing", "offline":"Drive offline",
                  "changed":"Source file changed", "checking":"Checking file", "unverified":"External reference"}
        imgui.spacing()
        start = imgui.get_cursor_screen_pos()
        draw_ellipsized_text(imgui.get_window_draw_list(), start,
            (start[0] + width - 36 * unit, start[1] + 28 * unit), _T(labels[status]),
            asset_browser_colors()["danger" if status in {"missing", "offline"} else "text"], align=(0, .5))
        imgui.set_cursor_screen_pos((start[0] + width - 28 * unit, start[1]))
        if draw_browser_icon_button("##CheckExternal", material_icon("mail_refresh"), "Check file", unit=unit):
            self.probe.invalidate()
        self.browser._rect("external:check")
        imgui.set_cursor_screen_pos((start[0], start[1] + 34 * unit))
        if draw_browser_button("##RelinkExternal", _T("Locate file"), width, unit=unit):
            self.locate((asset.id,))
        self.browser._rect("external:locate")
        if status == "changed" and draw_browser_button("##RefreshExternal", _T("Refresh reference"), width, unit=unit):
            self.ids, self.paths, self.mode, self._open = (asset.id,), {asset.id:Path(asset.external_path)}, "relink", True
        imgui.begin_disabled(status != "available" or self.browser.busy)
        if draw_browser_button("##MakeManagedCopy", _T("Convert to library copy"), width, unit=unit, tone="reference_action"):
            self.make_copy(asset.id)
        self.browser._rect("external:copy")
        imgui.end_disabled()

    def make_copy(self, asset_id: str) -> None:
        browser, service = self.browser, self.browser.service
        cancelled = Event()
        def finished(assets: list[ManagedAsset], error: Exception | None) -> None:
            browser.busy = False
            browser.import_job.message = str(error) if error else _T("Converted to library copy")
            invalidate_file_probe_cache()
            browser.refresh(force=True)
        try:
            service._import_async(lambda:[convert_to_copy(service.store, asset_id,
                cancelled=cancelled.is_set, progress=service._set_import_progress)], finished, cancelled=cancelled)
            browser.busy = True
        except RuntimeError as exc:
            browser.app.push_error_message(_T(str(exc)))

    def locate(self, ids: tuple[str, ...]) -> None:
        self.ids = ids
        if len(ids) == 1:
            callback = FileCallbackRegistry.register_callback(self._selected_file, self.browser.app)
            if callback:
                self.browser.app.schedule_action(lambda _context:bpy.ops.bas.file_importer("INVOKE_DEFAULT", callback_id=callback, filter_glob=_asset_library_filter_glob()))
        else:
            callback = FileCallbackRegistry.register_callback(self._selected_directory)
            if callback:
                self.browser.app.schedule_action(lambda _context:bpy.ops.bas.directory_selector("INVOKE_DEFAULT", callback_id=callback))
        if not callback:
            self.browser.app.push_error_message(_T("The file picker is busy. Close it and try again."))

    def _selected_file(self, paths: list[str], app: AIStudio) -> None:
        if paths:
            self.paths, self.mode, self._open = {self.ids[0]:Path(paths[0])}, "relink", True

    def _selected_directory(self, directory: str) -> None:
        if not directory:
            return
        assets = [self.browser.snapshot.assets[key] for key in self.ids]
        # Map the selected common directory; never guess by file name.
        old = Path(commonpath([str(Path(a.external_path).parent) for a in assets]))
        self.paths = {a.id:Path(directory)/Path(a.external_path).relative_to(old) for a in assets}
        self.mode, self._open = "relink", True

    def request_purge(self, ids: tuple[str, ...]) -> None:
        links = {row.managed.id:list(row.generation_keys) for row in self.browser.rows
                 if row.managed and row.managed.id in ids and row.generation_keys}
        if links:
            self.browser.service.store.link_generation_outputs(links)
        self.ids, self.mode, self._open, self.message = ids, "purge", True, ""
        self._finished = False
        self._completed, self._total = 0, len(ids)
        self._estimate = TexturePool._executor.submit(purge_estimate, self.browser.service.store, ids)

    def _report_progress(self, completed: int, total: int) -> None:
        self._progress.put((completed, total))

    def _finish_purge(self, result: PurgeResult) -> None:
        browser = self.browser
        removed = set(result.removed)
        keys = {row.key for row in browser.rows if row.managed and row.managed.id in removed}
        if browser.state.preview in keys:
            browser.viewer.close_detail()
        browser.state.selected = [key for key in browser.state.selected if key not in keys]
        browser.inspector._selection = ()
        self.ids = tuple(key for key in self.ids if key not in removed)
        self.message = _T("Deleted {count} assets · freed {size}").format(count=len(removed), size=format_bytes(result.bytes))
        self._finished = not result.failed and not result.cancelled
        if result.failed:
            self.message += "\n" + _T("Some files could not be deleted. Retry the remaining items.")
        if result.cancelled:
            self.message += "\n" + _T("Canceled; remaining assets were kept")
        invalidate_file_probe_cache()
        browser.refresh(force=True)
        browser.persist()
        if self._finished:
            browser.app.push_success_message(self.message)
        else:
            self._estimate = TexturePool._executor.submit(purge_estimate, browser.service.store, self.ids)

    def draw(self) -> None:
        browser = self.browser
        while True:
            try:
                self._completed, self._total = self._progress.get_nowait()
            except Empty:
                break
        if self._work is not None and self._work.done():
            try:
                self._finish_purge(self._work.result())
            except Exception as error:
                self.message = str(error)
            browser.busy, self._work = False, None
        if self._open:
            imgui.open_popup("##AssetLifecycleConfirm")
            self._open = False
        purge = self.mode == "purge"
        opened, closed = self._dialog.begin(browser.app, "Delete permanently" if purge else "Relink files",
                                            "common/actions/delete" if purge else "material_symbols/link",
                                            overlay=DialogOverlay("assets:lifecycle"))
        try:
            if opened:
                browser.control_rects["lifecycle:dialog"] = self._dialog.window_rect
                self._draw_confirmation(closed)
        finally:
            self._dialog.end()

    def _draw_confirmation(self, closed: bool) -> None:
        """Purge or relink confirmation; close and Escape cancel, and stop a running purge instead."""
        browser, dialog = self.browser, self._dialog
        if self.mode == "purge" and self._finished:
            imgui.close_current_popup()
            self.mode, self.message = "", ""
            return
        if self._work is not None:
            if closed:
                self._cancel.set()
        elif closed or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
            imgui.close_current_popup()
            self.mode = ""
            return
        ready = True
        if self.mode == "purge":
            ready = self._estimate is not None and self._estimate.done()
            if ready:
                try:
                    estimate = self._estimate.result()
                    imgui.text_wrapped(_T("{copies} library copies · {references} external references").format(
                        copies=estimate.copies, references=estimate.references))
                    imgui.text_wrapped(_T("Estimated space freed: {size}").format(size=format_bytes(estimate.bytes)))
                    if estimate.shared:
                        imgui.text_wrapped(_T("Files shared by other assets will be kept."))
                except (OSError, ValueError) as error:
                    imgui.text_wrapped(str(error))
                    ready = False
            else:
                imgui.text_wrapped(_T("Calculating space…"))
            imgui.text_wrapped(_T("Library copies will be permanently deleted. External original files will be kept."))
        else:
            imgui.text_wrapped(_T("Use these files as the new originals? Tags, favorites and asset identity will be kept."))
            for asset_id, path in self.paths.items():
                imgui.text_wrapped(self.browser.snapshot.assets[asset_id].display_name + " → " + str(path))
        if self.message:
            imgui.text_wrapped(self.message)
        if self._work is not None:
            imgui.text_wrapped(_T("Deleting {done} / {total}").format(done=self._completed, total=self._total))
            dialog.gap(10.0)
            if dialog.actions((DialogAction("stop", _T("Cancel"), "##CancelPurge"),)) == "stop":
                self._cancel.set()
            browser.control_rects["lifecycle:stop"] = dialog.action_rects["stop"]
            return
        dialog.gap(10.0)
        label = ("Retry remaining" if self.mode == "purge" and self.message else
                 "Delete permanently" if self.mode == "purge" else "Use selected files")
        choice = dialog.actions((
            DialogAction("cancel", _T("Close" if self.message else "Cancel"), "##CancelLifecycle"),
            DialogAction("confirm", _T(label), "##ConfirmLifecycle", tone="danger" if self.mode == "purge" else "primary",
                         enabled=ready and not browser.busy and not browser.service._active_job_id and not self._finished),
        ))
        browser.control_rects["lifecycle:cancel"] = dialog.action_rects["cancel"]
        browser.control_rects["lifecycle:confirm"] = dialog.action_rects["confirm"]
        if choice == "cancel":
            imgui.close_current_popup()
            self.mode = ""
        elif choice == "confirm" and self.mode == "purge":
            self._cancel = Event()
            self._completed, self._total = 0, len(self.ids)
            self._work = TexturePool._executor.submit(purge_assets, browser.service.store, self.ids,
                                                      cancelled=self._cancel.is_set,
                                                      preview_cache_root=TexturePool.preview_cache_root(),
                                                      progress=self._report_progress)
            browser.busy = True
        elif choice == "confirm":
            try:
                for asset_id, path in self.paths.items():
                    relink_external(browser.service.store, asset_id, path, accept_changed=True)
                self.probe.invalidate()
                invalidate_file_probe_cache()
                browser.refresh(force=True)
                imgui.close_current_popup()
            except (OSError, ValueError, RuntimeError) as error:
                self.message = str(error)
