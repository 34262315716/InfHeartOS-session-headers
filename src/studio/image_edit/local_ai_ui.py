"""Free on-device image tools in the workspace inspector: matte and AI 2x upscale.

The first use of a tool downloads the ONNX runtime and its model in the
background with a progress card pinned to the bottom of the inspector. AI
upscale then runs on the pixel worker; background removal opens a dialog to
pick the model and refine the matte. Both land as one staged, undoable
document revision.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal
from uuid import uuid4

import numpy as np
from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ..gui.app.themes import get_theme
from ..gui.components.download_progress import (
    DownloadProgressSpec, DownloadTone, download_progress_height, format_size,
    format_transfer,
)
from ..gui.controls import Button, decorated_control_metrics
from ..gui.tooltip import draw_item_tooltip
from .document_elements import DocumentElements, StagedCommit
from .geometry_transform import transform_edit_session
from .local_ai.catalog import DEFAULT_MATTE_MODEL, DEFAULT_UPSCALE_MODEL, Artifact
from .local_ai.downloads import DownloadSnapshot
from .local_ai.matte_refine import BrushStroke, MatteAdjust
from .local_ai.service import (
    LocalAIService, can_upscale, freeze_matte_input, local_upscale_state, refined_matte_state,
)
from .local_ai_card import ProgressCard
from .local_matte_dialog import LocalMatteDialog
from .matting import BACKGROUND
from .session_codec import save_session

if TYPE_CHECKING:
    from .editor_ui import ImageEditModeUI

LocalAIAction = Literal["matte", "upscale"]

_FRAME_INTERVAL = 1.0 / 30.0


class LocalAITools:
    """Owns the service, the action awaiting a download, and the running job's progress."""

    def __init__(self, editor: ImageEditModeUI) -> None:
        self._editor = editor
        self._service: LocalAIService | None = None
        self._pending: LocalAIAction | None = None
        self._downloading = DEFAULT_UPSCALE_MODEL
        self._running: LocalAIAction | None = None
        # Written by the pixel worker; a float store is atomic for the reader.
        self._progress: float | None = None
        self._card = ProgressCard()
        # The inspector draws every frame; stat the component files only after a download ends.
        self._missing: dict[LocalAIAction, tuple[Artifact, ...]] = {}
        self._matte_model = DEFAULT_MATTE_MODEL
        self._footer: Literal["", "download", "failed", "running"] = ""
        self.dialog = LocalMatteDialog(editor, self)

    @property
    def service(self) -> LocalAIService:
        if self._service is None:
            self._service = LocalAIService()
        return self._service

    @property
    def matte_model(self) -> str:
        return self._matte_model

    @matte_model.setter
    def matte_model(self, model_id: str) -> None:
        self._matte_model = model_id
        self._missing.pop("matte", None)

    def cancel_pending(self) -> None:
        """Leaving the editor forgets the queued action; a running download keeps going."""
        self._pending = None
        self.dialog.close()

    def shutdown(self) -> None:
        self._pending = None
        self.dialog.close()
        self.dialog.release_textures()
        if self._service is not None:
            self._service.close()

    # --- drawing ----------------------------------------------------------------

    def draw(self, unit: float) -> None:
        """The two actions inside the inspector's AI Edit box; status lives in its footer."""
        editor = self._editor
        if editor.training_offline or editor.document is None:
            return
        if not self.service.supported:
            imgui.text_wrapped(_T("Local AI tools are not available on this platform yet."))
            return
        busy = (bool(editor._pending_action) or editor._pixel_tools.commit_pending
                or editor._preview_session is not None or self.service.downloads.snapshot().active)
        frame = editor.document.state.frame
        self._draw_action("matte", _T("Remove Background (Local Model)"), "##LocalAIMatte", busy,
                          _T("Free, runs on this computer. Opens a preview to pick the model and refine the edge."))
        self._draw_action("upscale", _T("AI Upscale 2× (Local Model)"), "##LocalAIUpscale",
                          busy or not can_upscale(frame.width, frame.height),
                          _T("Free, runs on this computer. Doubles the canvas up to 8192 pixels."))

    def draw_dialog(self, unit: float) -> None:
        self.dialog.draw(unit)

    def footer_height(self, unit: float) -> float:
        """Height the inspector reserves at its bottom; zero while nothing is in progress."""
        self._footer = ""
        editor = self._editor
        if editor.training_offline or editor.document is None or not self.service.supported:
            return 0.0
        snapshot = self.service.downloads.snapshot()
        self._advance(snapshot)
        running = self._running if editor._pixel_tools.commit_pending else None
        self._running = running
        if snapshot.active:
            self._footer = "download"
        elif snapshot.phase == "failed":
            self._footer = "failed"
        elif running is not None:
            self._footer = "running"
        else:
            return 0.0
        spacing = imgui.get_style().item_spacing[1]
        height = spacing + download_progress_height(unit)
        if self._footer != "running":
            height += spacing + decorated_control_metrics()[0]
        return height

    def draw_footer(self, unit: float) -> None:
        """Divider, progress card and its actions, pinned under the scrolling inspector body."""
        if not self._footer:
            return
        editor = self._editor
        service = self.service
        theme = get_theme()
        origin = imgui.get_cursor_screen_pos()
        width = imgui.get_content_region_avail()[0]
        imgui.get_window_draw_list().add_line(origin, (origin[0] + width, origin[1]),
                                              imgui.get_color_u32(theme.palette.border),
                                              max(1.0, theme.spacing.divider_thickness))
        imgui.set_cursor_screen_pos((origin[0], origin[1] + imgui.get_style().item_spacing[1]))
        snapshot = service.downloads.snapshot()
        if self._footer == "download":
            self._card.draw(unit, self.download_spec(snapshot), "download")
            if self._button(_T("Cancel Download"), "##LocalAICancel"):
                service.downloads.cancel()
            editor._redraw_after(_FRAME_INTERVAL)
        elif self._footer == "failed":
            self._card.draw(unit, DownloadProgressSpec(
                _T("Download failed"), snapshot.error, snapshot.fraction, DownloadTone.DANGER), "failed")
            half = max(1.0, (width - imgui.get_style().item_spacing[0]) * 0.5)
            if self._button(_T("Retry Download"), "##LocalAIRetry", half):
                self.start_download(self._downloading)
            imgui.same_line()
            if self._button(_T("Dismiss"), "##LocalAIDismiss", half):
                self._pending = None
                service.downloads.reset()
        elif self._running is not None:
            title = (_T("Upscaling 2× on this computer…") if self._running == "upscale"
                     else _T("Removing the background on this computer…"))
            fraction = self._progress if self._running == "upscale" else None
            detail = f"{fraction * 100:.0f}%" if fraction is not None else ""
            self._card.draw(unit, DownloadProgressSpec(title, detail, fraction), self._running)
            editor._redraw_after(_FRAME_INTERVAL)

    def _draw_action(self, action: LocalAIAction, label: str, identifier: str, disabled: bool, hint: str) -> None:
        missing = self._missing.get(action)
        if missing is None:
            missing = self._missing[action] = self.service.missing(self._model_for(action))
        imgui.begin_disabled(disabled)
        try:
            if self._button(label, identifier):
                self._request(action)
        finally:
            imgui.end_disabled()
        tips = (_T("First use downloads {size}.").format(size=format_size(sum(item.size for item in missing))),) \
            if missing else ()
        draw_item_tooltip(self._editor.app, hint, tips, hover_key=f"image-edit:local-ai-{action}")

    def _button(self, label: str, identifier: str, width: float = -1.0) -> bool:
        return Button(self._editor._secondary_button_style(), identifier).size(
            width, decorated_control_metrics()[0]).render(label)

    @staticmethod
    def download_spec(snapshot: DownloadSnapshot) -> DownloadProgressSpec:
        if snapshot.phase == "installing":
            return DownloadProgressSpec(_T("Installing the local AI runtime…"), snapshot.item, None)
        title = _T("Downloading {item} ({index}/{count})").format(
            item=snapshot.item or "…", index=snapshot.item_index + 1, count=max(1, snapshot.item_count))
        if snapshot.probing:
            return DownloadProgressSpec(title, _T("Finding the fastest download source…"), snapshot.fraction)
        detail = format_transfer(snapshot.done, snapshot.total, snapshot.speed)
        if snapshot.source:
            detail += f" · {snapshot.source}"
        return DownloadProgressSpec(title, detail, snapshot.fraction)

    # --- actions ----------------------------------------------------------------

    def _advance(self, snapshot: DownloadSnapshot) -> None:
        """Run the queued action once its download completed; drop it when cancelled."""
        if snapshot.phase not in ("ready", "cancelled"):
            return
        self._missing.clear()
        action = self._pending if snapshot.phase == "ready" else None
        if action is not None and self._editor._pending_action:
            return  # Retry next frame once the editor's current action ends.
        self._pending = None
        self.service.downloads.reset()
        if action is not None:
            self._schedule(action)

    def _model_for(self, action: LocalAIAction) -> str:
        return self._matte_model if action == "matte" else DEFAULT_UPSCALE_MODEL

    def request_upscale(self) -> None:
        self._request("upscale")

    def _request(self, action: LocalAIAction) -> None:
        if action == "matte":
            # The dialog owns the model choice and its download.
            self._editor._schedule_action("local-ai-matte-dialog", self._open_matte_dialog)
            return
        self._missing.clear()
        if self.service.missing(DEFAULT_UPSCALE_MODEL):
            self._pending = action
            self.start_download(DEFAULT_UPSCALE_MODEL)
            return
        self._schedule(action)

    def start_download(self, model_id: str) -> None:
        self._downloading = model_id
        self._missing.clear()
        self.service.download(model_id)

    def _schedule(self, action: LocalAIAction) -> None:
        run = self._open_matte_dialog if action == "matte" else self._run_upscale
        self._editor._schedule_action(f"local-ai-{action}", run)

    def _open_matte_dialog(self) -> None:
        editor = self._editor
        elements = editor._elements_panel.document_elements()
        if editor.document is None or elements is None or editor._pixel_tools.commit_pending:
            return
        if not editor._require_applied_pixel_preview() or not editor._checkpoint_session(force=True):
            return
        target = editor._elements_panel.selected_element_id or BACKGROUND
        try:
            original = freeze_matte_input(elements, target)
        except (KeyError, ValueError) as error:
            editor._error = _T(str(error))
            return
        self.dialog.open(elements, target, original)

    def commit_matte(self, elements: DocumentElements, target: str, original: np.ndarray, raw_alpha: np.ndarray,
                     adjust: MatteAdjust, strokes: tuple[BrushStroke, ...]) -> None:
        """Stage the refined matte as one undoable revision once the editor is free."""
        def run() -> None:
            if self._editor.document is None or self._editor._pixel_tools.commit_pending:
                return

            def work() -> StagedCommit:
                return elements.stage_commit(refined_matte_state(elements, target, original, raw_alpha,
                                                                 adjust, strokes))

            self._stage(work, "matte", "Remove Background", None)

        self._editor._schedule_action("local-ai-matte", run)

    def _run_upscale(self) -> None:
        editor = self._editor
        document = editor.document
        elements = editor._elements_panel.document_elements()
        if document is None or elements is None or editor._pixel_tools.commit_pending:
            return
        if not editor._require_applied_pixel_preview() or not editor._checkpoint_session(force=True):
            return
        frame = document.state.frame
        if not can_upscale(frame.width, frame.height):
            return
        try:
            # AI regions follow the canvas exactly as Image Size scales them.
            transformed = transform_edit_session(editor.session, document.current_path.as_posix(), scale=2.0,
                                                 output_size=(frame.width * 2, frame.height * 2))
            checkpoint = document.workspace / f"session-{uuid4().hex}.ihomask"
            save_session(transformed, checkpoint)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Cannot transform AI region session: %s", error)
            editor._error = _T(str(error))
            return
        service = self.service
        snapshot = elements.current_state()

        def progress(fraction: float) -> None:
            self._progress = fraction
            editor.app._tag_host_redraw()

        def work() -> StagedCommit:
            state, width, height = local_upscale_state(service, snapshot, progress=progress)
            return elements.stage_commit(state, width=width, height=height,
                                         extra_resources={"mask_layers": checkpoint})

        def adopt_view() -> None:
            checkpoint.unlink(missing_ok=True)
            editor.canvas.invalidate_fit()

        if not self._stage(work, "upscale", "AI Upscale 2×", adopt_view):
            checkpoint.unlink(missing_ok=True)

    def _stage(self, work: Callable[[], StagedCommit], action: LocalAIAction, label: str,
               on_success: Callable[[], None] | None) -> bool:
        try:
            self._editor._pixel_tools.stage_work(work, label, on_success=on_success)
        except RuntimeError as error:
            self._editor._error = _T(str(error))
            return False
        self._running = action
        self._progress = 0.0 if action == "upscale" else None
        return True
