"""Modal progress for an asset library move; while it is open nothing else in Studio takes input."""
from __future__ import annotations

from typing import TYPE_CHECKING

from slimgui import imgui

from ..assets.library_move import MOVE_PHASE_LABELS, LibraryMoveJob
from ..assets.service import AssetLibraryService
from ..gui.dialog import DialogAction, DialogOverlay, ModalDialog
from ..gui.widgets import CustomWidgets
from ...i18n import _T
from .asset_import import format_bytes

if TYPE_CHECKING:
    from ..panels.app import AIStudio

_POPUP_ID = "##AssetLibraryMove"


class AssetLibraryMoveDialog:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._dialog = ModalDialog(_POPUP_ID, "##AssetLibraryMoveHeader")
        self._shown: LibraryMoveJob | None = None

    def draw(self) -> None:
        job = AssetLibraryService.move_job
        if job is None:
            return
        if job is not self._shown:
            self._shown = job
            imgui.open_popup(_POPUP_ID)
        opened, closed = self._dialog.begin(self.app, "Moving asset library", "material_symbols/folder",
                                            overlay=DialogOverlay("assets:library_move"), close_tooltip="Cancel")
        try:
            if opened:
                self._draw_body(job, closed)
        finally:
            self._dialog.end()

    def _draw_body(self, job: LibraryMoveJob, closed: bool) -> None:
        dialog = self._dialog
        imgui.text_wrapped(_T("From: {path}").format(path=str(job.source)))
        imgui.text_wrapped(_T("To: {path}").format(path=str(job.target)))
        dialog.gap(6.0)
        if job.running:
            if closed or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                job.cancel()
            progress = job.progress
            imgui.text_wrapped(_T(MOVE_PHASE_LABELS[progress.phase]))
            fraction = progress.fraction
            width = imgui.get_content_region_avail()[0]
            overlay = f"{int((fraction or 0.0) * 100)}%"
            CustomWidgets.progress_bar_with_overlay(
                fraction if fraction is not None else 1.0, (width, dialog.px(22.0)), overlay)
            if progress.phase == "copy":
                imgui.text_wrapped(_T("{done} / {total} files · {size} of {total_size}").format(
                    done=progress.done_files, total=progress.total_files,
                    size=format_bytes(min(progress.done_bytes, progress.total_bytes)),
                    total_size=format_bytes(progress.total_bytes)))
            imgui.text_wrapped(_T("Keep Blender open until the move finishes. The old folder is removed only after every file is copied and checked."))
            dialog.gap(10.0)
            if dialog.actions((DialogAction("cancel", _T("Cancel"), "##CancelLibraryMove",
                                            enabled=job.cancellable),)) == "cancel":
                job.cancel()
            return
        if job.state == "done":
            imgui.text_wrapped(_T("The asset library was moved."))
            if job.leftover:
                imgui.text_wrapped(_T("{count} old files could not be removed; their copies are in the new folder.").format(
                    count=job.leftover))
        elif job.state == "cancelled":
            imgui.text_wrapped(_T("Move canceled. The asset library stays in its original folder."))
        else:
            imgui.text_wrapped(_T("The move failed. The asset library stays in its original folder."))
            imgui.text_wrapped(_T(job.error))
        dialog.gap(10.0)
        if closed or dialog.actions((DialogAction("close", _T("Close"), "##CloseLibraryMove", tone="primary"),)) == "close":
            imgui.close_current_popup()
            AssetLibraryService.move_job = None
            self._shown = None


__all__ = ["AssetLibraryMoveDialog"]
