"""Batch import controls backed by the shared transactional importer."""
from __future__ import annotations

from typing import TYPE_CHECKING
from collections.abc import Callable
from pathlib import Path
import time
from concurrent.futures import Future

import bpy
from slimgui import imgui

from ..assets.import_service import AssetImportCancelled, ImportProgress, model_dependencies
from ..assets.models import ManagedAsset
from ..assets.browser_model import generation_key
from ..gui.asset_drag_payload import AssetDragPayload, iter_asset_payloads
from ...utils.asset_transfer import materialize_drag_payload, discard_materialized_payload
from ...utils.asset_library_snapshot import snapshot_library_model, pack_library_snapshots
from ..assets.ui import _asset_library_filter_glob, invalidate_file_probe_cache
from ..ops import FileCallbackRegistry
from ...i18n import _T
from ...utils import get_pref
from ..gui.asset_browser_chrome import draw_browser_button
from ..gui.asset_filter_controls import draw_tag_switch
from ..gui.asset_transfer_controls import TransferCard, draw_transfer_card, draw_storage_modes
from ..gui.app.themes.asset_browser import asset_browser_colors
from ..gui.dialog import DialogAction, DialogOverlay, ModalDialog
from ..gui.overlay_manager import OverlayLevel
from ..gui.texture import TexturePool


def _file_sizes(paths: list[str]) -> tuple[int, int, list[str]]:
    # Companions travel with their model; never import a texture twice.
    companions = {str(path) for value in paths if Path(value).suffix.lower() in {".obj", ".gltf"}
                  for path in model_dependencies(Path(value))}
    roots = [value for value in paths if str(Path(value).resolve()) not in companions]
    sizes = [Path(path).stat().st_size for path in {*roots, *companions}]
    return sum(sizes), max(sizes, default=0), roots


def format_bytes(value: float) -> str:
    for suffix in ("B", "KB", "MB", "GB", "TB"):
        if value < 1000 or suffix == "TB":
            return f"{value:.1f} {suffix}"
        value /= 1000
    return ""


if TYPE_CHECKING:
    from .asset_browser import AssetBrowser
    from ..panels.app import AIStudio


class AssetBrowserImport:
    def __init__(self, browser: AssetBrowser) -> None:
        self.browser = browser
        self.job_id = ""
        self.paths: list[str] = []
        self.message = ""
        self.failed = False
        self.cancelling = False
        self.storage_mode = "managed"
        self.pending: list[str] = []
        self._sizes: Future[tuple[int, int, list[str]]] | None = None
        self._open = False
        self.collapsed = True
        self._seen_job = ""
        self.destination: str | None = None
        self.preparing = False
        self._prepare_cancelled = False
        self.finished_at = 0.0
        self.result_ids: tuple[str, ...] = ()
        self._payload_retry: AssetDragPayload | None = None
        self._toolbar_frame = -1
        self._before: set[str] = set()
        self._payload_links: tuple[tuple[str, ...], ...] = ()
        self._dialog = ModalDialog("##AssetImportOptions", "##AssetImportOptionsHeader")

    @property
    def visible(self) -> bool:
        if (self.message and not self.failed and self.collapsed and self.finished_at
                and time.monotonic() - self.finished_at > 5):
            self.message = ""
        return bool(self.preparing or self.browser.service._active_job_id or self.message)

    @property
    def fraction(self) -> float | None:
        return self.browser.service.import_progress.fraction if self.browser.service._active_job_id else None

    def status_label(self) -> str:
        self._toolbar_frame = imgui.get_frame_count()
        if not self.visible:
            return ""
        if self.preparing:
            return _T("Saving scene snapshot")
        if self.browser.service._active_job_id:
            progress = self.browser.service.import_progress
            return _T("Adding {current}/{total}").format(current=min(progress.completed+1,progress.total), total=progress.total) if progress.total else _T("Importing assets")
        return self.message

    def show_results(self) -> None:
        browser = self.browser
        browser.state.use_query({})
        browser.state.search, browser.state.section, browser.state.category = "", "all", "all"
        browser.state.preview, browser.state.scroll = "", 0
        browser.refresh(force=True)
        browser.state.selected = [row.key for row in browser.rows if row.managed and row.managed.id in self.result_ids]
        browser._restore_scroll = True
        browser.persist()
        self.collapsed = True

    def _begin(self) -> bool:
        browser = self.browser
        if browser.busy or browser.snapshot.read_only or browser.service._active_job_id:
            return False
        self._before = set(browser.service.snapshot().assets)
        self.failed = self.cancelling = self._prepare_cancelled = False
        self.message, self.finished_at, self.result_ids = "", 0, ()
        self.collapsed = True
        browser.busy = True
        return True

    def _finished(self, assets: list[ManagedAsset], error: Exception | None) -> None:
        browser = self.browser
        self.job_id, self.preparing = "", False
        browser.busy = False
        self.finished_at = time.monotonic()
        invalidate_file_probe_cache()
        self.failed = error is not None and not isinstance(error, AssetImportCancelled)
        if error is not None:
            self.message = _T("Import canceled") if isinstance(error, AssetImportCancelled) else str(error)
            return
        ids = tuple(dict.fromkeys(asset.id for asset in assets))
        folder = browser.service.snapshot().collections.get(self.destination or "")
        try:
            if folder is not None and not folder.query:
                browser.service.store.assign_collection(ids, folder.id)
            if self._payload_links:
                links: dict[str, list[str]] = {}
                for asset, keys in zip(assets, self._payload_links, strict=True):
                    links.setdefault(asset.id, []).extend(keys)
                browser.service.store.link_generation_outputs(links)
        except (KeyError, ValueError, RuntimeError) as exc:
            self.failed, self.message = True, str(exc)
            browser.refresh(force=True)
            return
        self.result_ids = ids
        new = len(set(ids) - self._before)
        existing = len(assets) - new
        self.message = (_T("Added {count} assets").format(count=new) if not existing else
            _T("{count} assets already in library").format(count=existing) if not new else
            _T("Added {new} · already in library {existing}").format(new=new, existing=existing))
        browser.refresh(force=True)
        browser.persist()

    def request(self) -> None:
        callback_id = FileCallbackRegistry.register_callback(self.selected, self.browser.app)
        if not callback_id:
            self.browser.app.push_error_message("The file picker is busy. Close it and try again.")
            return
        bpy.ops.bas.file_importer("INVOKE_DEFAULT", callback_id=callback_id,
            filter_glob=_asset_library_filter_glob())

    def selected(self, paths: list[str], app: AIStudio) -> None:
        if paths:
            folder = self.browser.snapshot.collections.get(self.browser.state.category)
            self.destination = folder.id if folder is not None and not folder.query else ""
            self.pending = list(paths)
            self._sizes = TexturePool._executor.submit(_file_sizes, self.pending)
            self._open = True

    def start(self, paths: list[str], *, large_confirmed: bool = False) -> None:
        if not self._begin():
            return
        self.paths, self._payload_retry, self._payload_links = list(paths), None, ()
        if self.destination is None:
            folder = self.browser.snapshot.collections.get(self.browser.state.category)
            self.destination = folder.id if folder and not folder.query else ""
        try:
            self.job_id = self.browser.service.import_files_async(self.paths, self._finished,
                category=None, storage_mode=self.storage_mode, large_confirmed=large_confirmed)
        except RuntimeError as exc:
            self._finished([], exc)

    def start_payloads(self, payload: AssetDragPayload, *, destination: str | None = None) -> bool:
        if not self._begin():
            return False
        browser = self.browser
        folder = browser.snapshot.collections.get(destination if destination is not None else browser.state.category)
        self.destination = folder.id if folder and not folder.query else ""
        self._payload_retry = payload
        values = tuple(iter_asset_payloads(payload))
        self._payload_links = tuple(tuple(dict.fromkeys(
            [key for row in browser.rows if row.path == item.path for key in row.generation_keys] +
            ([generation_key({"task_id":item.task_id}, item.path)] if item.task_id and item.path else []))) for item in values)
        self.preparing = True
        scene = browser.app.context.scene
        binary = bpy.app.binary_path

        def capture(context: bpy.types.Context) -> None:
            prepared: list[AssetDragPayload] = []
            def cleanup() -> None:
                for original, resolved in zip(values, prepared):
                    discard_materialized_payload(original, resolved)
            try:
                if self._prepare_cancelled:
                    raise AssetImportCancelled("Import canceled")
                if context.scene != scene:
                    raise RuntimeError("The source context changed; drag the asset again")
                for item in values:
                    resolved = (snapshot_library_model(context, item) if item.media_kind == "model" and item.scene_object
                                else materialize_drag_payload(context, item))
                    # A remote resolver may retain its own cached files; the importer
                    # stores a managed copy before the original drag is released.
                    prepared.append(resolved)
                self.preparing = False
                def complete(assets: list[ManagedAsset], error: Exception | None) -> None:
                    self._finished(assets, error)
                def pack(cancelled: Callable[[], bool], progress: Callable[[ImportProgress], None]) -> None:
                    pack_library_snapshots(tuple(prepared), binary, cancelled, progress)
                self.job_id = browser.service.import_dragged_assets_async(tuple(prepared), complete, prepare=pack, release=cleanup)
            except Exception as exc:
                cleanup()
                self._finished([], exc)
        browser.app.schedule_action(capture)
        return True

    def draw_overlay(self) -> None:
        if not self.visible and not self._open and not self.pending:
            return
        self._draw_options_dialog()
        colors = asset_browser_colors()
        imgui.push_style_color(imgui.Col.WINDOW_BG, colors["inspector"])
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (18*self.browser.unit,18*self.browser.unit))
        imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING,8*self.browser.unit)
        try:
            self._draw_overlay()
        finally:
            imgui.pop_style_var(2)
            imgui.pop_style_color()

    def _draw_options_dialog(self) -> None:
        """Storage choice before an import; the shared dialog shell owns its type and geometry."""
        browser, dialog = self.browser, self._dialog
        service = browser.service
        service.warn_large_import = get_pref().asset_large_import_warning
        if self._open:
            imgui.open_popup("##AssetImportOptions")
            self._open = False
        opened, closed = dialog.begin(browser.app, "Import assets", "material_symbols/download",
                                      overlay=DialogOverlay("assets:import"))
        try:
            if not opened:
                return
            browser.control_rects["import:dialog"] = dialog.window_rect
            if closed or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                self.pending = []
                imgui.close_current_popup()
                return
            content = max(1, imgui.get_content_region_avail()[0])
            destination = browser.snapshot.collections.get(self.destination)
            imgui.text_wrapped(_T("Destination: {name}").format(name=destination.name if destination else _T("All assets")))
            ready = self._sizes is not None and self._sizes.done()
            size, maximum = (0, 0)
            if ready:
                try:
                    size, maximum, self.pending = self._sizes.result()
                except (OSError, RuntimeError, ValueError) as error:
                    imgui.text_wrapped(str(error))
                    ready = False
            imgui.text_wrapped(_T("{count} files · {size}").format(count=len(self.pending), size=format_bytes(size))
                               if ready else _T("Reading file sizes…"))
            dialog.gap(4.0)
            # Tiles and switches size with the dialog text, not with the browser density.
            self.storage_mode = draw_storage_modes("##ImportStorage", self.storage_mode, content, unit=dialog.unit,
                                                   rects=browser.control_rects)
            if ready and maximum > 300_000_000 and self.storage_mode == "managed" and get_pref().asset_large_import_warning:
                dialog.gap(4.0)
                imgui.text_wrapped(_T("Files over 300 MB may take longer to copy and verify. You can keep working or cancel the import."))
                suppressed = draw_tag_switch("##SuppressLargeImportWarning", "Do not show again", False, content,
                                             unit=dialog.unit)
                if suppressed:
                    get_pref().asset_large_import_warning = False
            dialog.gap(10.0)
            choice = dialog.actions((
                DialogAction("cancel", _T("Cancel"), "##CancelImportOptions"),
                DialogAction("start", _T("Start copying" if self.storage_mode == "managed" else "Add references"),
                             "##StartImportOptions", tone="primary",
                             enabled=ready and not service._active_job_id),
            ))
            browser.control_rects["import:options_cancel"] = dialog.action_rects["cancel"]
            browser.control_rects["import:options_start"] = dialog.action_rects["start"]
            if choice == "cancel":
                self.pending = []
                imgui.close_current_popup()
            elif choice == "start":
                paths, self.pending = self.pending, []
                imgui.close_current_popup()
                self.start(paths, large_confirmed=True)
        finally:
            dialog.end()

    def _draw_overlay(self) -> None:
        browser, unit = self.browser, self.browser.unit
        service = browser.service
        viewport = imgui.get_main_viewport()
        active = service._active_job_id
        if active and active != self._seen_job:
            self._seen_job, self.cancelling = active, False
        if not self.visible:
            return
        in_library = self._toolbar_frame == imgui.get_frame_count()
        if in_library and self.collapsed and service.import_progress.phase != "confirm":
            return
        if not in_library and not active and not self.preparing:
            return
        width = min((340 if in_library else 220)*unit, viewport.work_size[0]-24*unit)
        anchor = browser.control_rects.get("transfer",browser.control_rects.get("import"))
        if in_library and anchor:
            position = (min(viewport.work_pos[0]+viewport.work_size[0]-width-12*unit,max(viewport.work_pos[0]+12*unit,anchor[0]+anchor[2]-width)),
                        min(anchor[1]+anchor[3]+8*unit, max(viewport.work_pos[1]+12*unit,
                            viewport.work_pos[1]+viewport.work_size[1]-320*unit)))
            imgui.set_next_window_pos(position)
        else:
            imgui.set_next_window_pos((viewport.work_pos[0]+viewport.work_size[0]-12*unit,
                                      viewport.work_pos[1]+viewport.work_size[1]-12*unit), pivot=(1,1))
        imgui.set_next_window_size((width,0),imgui.Cond.ALWAYS)
        imgui.set_next_window_size_constraints((width,0),(width,max(1,viewport.work_size[1]-24*unit)))
        colors = asset_browser_colors()
        imgui.push_style_color(imgui.Col.WINDOW_BG, colors["inspector"])
        imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING,8*unit)
        imgui.begin("##AssetImportTask", flags=imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.ALWAYS_AUTO_RESIZE | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_FOCUS_ON_APPEARING)
        try:
            browser.app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="assets:transfer")
            browser.control_rects["import:task"] = (*imgui.get_window_pos(), *imgui.get_window_size())
            content = max(1,imgui.get_content_region_avail()[0])
            progress = service.import_progress
            phases = {"pack":"Packing model dependencies", "prepare":"Preparing", "copy":"Copying", "verify":"Verifying", "commit":"Adding to library", "done":"Import complete"}
            title = _T("Canceling") if self.cancelling and active else _T(phases.get(progress.phase,"Importing assets"))
            if self.collapsed and not in_library:
                if draw_browser_button("##ExpandAssetImport", title + (f" · {progress.fraction:.0%}" if progress.total_bytes else ""), content, unit=unit):
                    self.collapsed = False
            elif self.preparing:
                imgui.text(_T("Saving scene snapshot"))
                if draw_browser_button("##CancelSceneSnapshot", _T("Cancel import"), content, unit=unit):
                    self._prepare_cancelled = True
            elif active and progress.phase == "confirm":
                imgui.text(_T("Waiting for import confirmation"))
                imgui.text(_T("{count} files · {size}").format(count=progress.total,size=format_bytes(progress.total_bytes)))
                imgui.text_wrapped(_T("Files over 300 MB may take longer to copy and verify. You can keep working or cancel the import."))
                if draw_tag_switch("##SuppressDropWarning", "Do not show again", False, content, unit=unit):
                    get_pref().asset_large_import_warning = False
                if draw_browser_button("##ConfirmLargeDrop",_T("Start copying"),content,unit=unit,tone="reference_action"):
                    service.confirm_large_import()
                browser._rect("import:confirm_large")
                if draw_browser_button("##CancelLargeDrop",_T("Cancel import"),content,unit=unit):
                    service.cancel_import(active)
                    self.cancelling = True
                browser._rect("import:cancel_large")
            elif active:
                status = f"{format_bytes(progress.processed_bytes)} / {format_bytes(progress.total_bytes)}" if progress.total_bytes else _T("Please wait")
                if progress.bytes_per_second > 0 and progress.total_bytes:
                    status += f" · {format_bytes(progress.bytes_per_second)}/s"
                    seconds = (progress.total_bytes-progress.processed_bytes)/progress.bytes_per_second
                    if seconds >= 1:
                        status += " · " + _T("about {seconds}s remaining").format(seconds=round(seconds))
                if progress.phase in {"copy","verify"} and time.monotonic()-progress.updated_at > 2:
                    status = _T("Waiting for disk response")
                action = draw_transfer_card("##AssetTransfer", TransferCard(title,
                    f"{min(progress.completed+1,progress.total)}/{progress.total} · {progress.name}", progress.fraction,
                    status, not self.cancelling and progress.phase != "commit"), content, unit=unit)
                if action == "collapse":
                    self.collapsed = True
                elif action == "cancel":
                    service.cancel_import(active)
                    self.cancelling = True
            else:
                imgui.text_wrapped(self.message)
                if self.result_ids and draw_browser_button("##ViewImportedAssets", _T("View assets"), content, unit=unit,tone="reference_action"):
                    self.show_results()
                browser._rect("import:view_results")
                if self.failed and draw_browser_button("##RetryAssetImport", _T("Retry"), content, unit=unit,tone="reference_action"):
                    if self._payload_retry is not None:
                        self.start_payloads(self._payload_retry, destination=self.destination)
                    else:
                        self.start(self.paths)
                if draw_browser_button("##DismissAssetImport", _T("Dismiss"), content, unit=unit):
                    self.message, self.collapsed = "", True
            if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False) and imgui.is_window_focused():
                self.collapsed = True
        finally:
            imgui.end()
            imgui.pop_style_var()
            imgui.pop_style_color()
