"""Editable current-file drafts beside foreign history, materialized on send."""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from typing import TYPE_CHECKING
from uuid import uuid4

from ..attachment_inputs import CapturePlaceholder, PendingAttachment
from ..sessions import Session
from ..sessions.attachment_storage import StoredGroupAttachments, prepare_group_attachments
from ....i18n import _T

if TYPE_CHECKING:
    import bpy
    from .agent_panel import AgentPanel


@dataclass
class PendingContinuation:
    source_id: str
    destination: tuple[int, str, str]
    selection: int
    text: str
    references: tuple[PendingAttachment | CapturePlaceholder, ...]
    settings: Session
    on_ready: Callable[[Session], None] | None = None
    target_id: str = ""
    error: str = ""
    done: bool = False
    started: bool = False
    imported: StoredGroupAttachments | None = None


class ContinuationComposer:
    """The source session remains immutable while its new input is edited."""

    def __init__(self, panel: AgentPanel) -> None:
        self.panel = panel
        self.drafts: dict[tuple[int, str], Session] = {}
        self.pending: PendingContinuation | None = None
        self.selection = 0
        self.texts: dict[tuple[str, str], str] = {}
        self._reference_storage: TemporaryDirectory[str] | None = None

    @staticmethod
    def eligible(session: Session) -> bool:
        return session.kind == "chat" and not session.training_scope_required and not session.tool_scope

    def settings(self, source: Session) -> Session:
        key = self.panel.service.project_snapshot()[0], source.id
        draft = self.drafts.get(key)
        if draft is None:
            draft = Session(session_id=source.id, title=source.title, model_key=source.model_key,
                            role_id=source.role_id, interaction_mode=source.interaction_mode,
                            permission_mode="ask")
            draft.reasoning_by_model = dict(source.reasoning_by_model)
            draft.reply_language = source.reply_language
            draft.demo_mode = source.demo_mode
            draft.demo_speed = source.demo_speed
            draft.demo_step = source.demo_step
            draft.demo_heroes = source.demo_heroes
            draft.demo_crew = source.demo_crew
            draft.generation_placeholder = source.generation_placeholder
            self.drafts[key] = draft
        return draft

    @staticmethod
    def _copy_settings(settings: Session) -> Session:
        """Freeze editable values without copying transcript locks or runtime state."""
        snapshot = Session(session_id=settings.id, model_key=settings.model_key,
                           interaction_mode=settings.interaction_mode,
                           permission_mode=settings.permission_mode)
        snapshot.reasoning_by_model = dict(settings.reasoning_by_model)
        snapshot.reply_language = settings.reply_language
        snapshot.demo_mode = settings.demo_mode
        snapshot.demo_speed = settings.demo_speed
        snapshot.demo_step = settings.demo_step
        snapshot.demo_heroes = settings.demo_heroes
        snapshot.demo_crew = settings.demo_crew
        snapshot.generation_placeholder = settings.generation_placeholder
        return snapshot

    def changed_selection(self) -> None:
        self.selection += 1

    def reference_directory(self, session_id: str) -> Path:
        """Keep foreign draft resources independent of the source chat's files."""
        if self._reference_storage is None:
            self._reference_storage = TemporaryDirectory(prefix="infheartos-continuation-")
        project_id = self.panel.service.project_snapshot()[1]
        identity = sha256((project_id + "\0" + session_id).encode()).hexdigest()
        directory = Path(self._reference_storage.name) / identity
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    @staticmethod
    def _discard_imported(request: PendingContinuation) -> None:
        if request.imported is not None:
            request.imported.discard()
            request.imported = None

    def before_file_change(self) -> None:
        panel = self.panel
        identity = panel._composer_workflow.project_identity or panel.service.project_snapshot()[1]
        for session_id in panel._composer_workflow.read_only:
            self.texts[identity, session_id] = panel._composer_workflow.text(session_id)
        self.changed_selection()
        if self.pending is not None:
            self._discard_imported(self.pending)
        self.pending = None
        self.drafts.clear()

    def restore_text(self, session_id: str) -> str:
        return self.texts.get((self.panel.service.project_snapshot()[1], session_id), "")

    def busy(self, session_id: str) -> bool:
        return self.pending is not None and self.pending.source_id == session_id

    def continue_in_current_file(self, on_ready: Callable[[Session], None]) -> None:
        """Materialize history without sending or overwriting either draft."""
        source = self.panel.service.get_session(self.panel._session_id)
        if source is not None:
            self.begin(self.settings(source), "", (), on_ready=on_ready)

    def begin(self, settings: Session, text: str,
              references: tuple[PendingAttachment | CapturePlaceholder, ...], *,
              on_ready: Callable[[Session], None] | None = None) -> None:
        panel = self.panel
        if self.pending is not None:
            return
        source = panel.service.get_session(settings.id)
        if source is None or not self.eligible(source):
            panel.app.push_error_message(_T("Continue this conversation from its original workspace"))
            return
        if panel.service.is_running(source.id):
            panel.app.push_warning_message(_T("Wait for this conversation to finish before continuing in another file"))
            return
        request = PendingContinuation(source.id, panel.service.project_snapshot(), self.selection,
                                      text, deepcopy(references), self._copy_settings(settings), on_ready=on_ready)
        self.pending = request
        if not any(isinstance(item, CapturePlaceholder) for item in references):
            self._prepare(request)

    def _prepare(self, request: PendingContinuation) -> None:
        request.started = True
        panel = self.panel

        def prepare() -> None:
            try:
                target = panel.service.continue_session_in_current_project(
                    request.source_id, expected_project=request.destination, reuse_existing=True)
                storage = self._reference_storage
                if storage is not None:
                    root = Path(storage.name).resolve()
                    temporary = tuple(item for item in request.references if isinstance(item, PendingAttachment)
                                      and Path(item.path).resolve().is_relative_to(root))
                    if temporary:
                        imported = prepare_group_attachments(
                            panel.service.store.directory / f"{target.id}.assets" / "continuation-input" / uuid4().hex,
                            temporary, force_copy=True)
                        adopted = {item.id: item for item in imported.items}
                        request.references = tuple(adopted.get(item.id, item) for item in request.references)
                        request.imported = imported
                if self.pending is not request or panel.service.project_snapshot() != request.destination:
                    self._discard_imported(request)
                    return
                request.target_id = target.id
            except Exception as error:
                self._discard_imported(request)
                request.error = str(error)
            finally:
                request.done = True

        Thread(target=prepare, name="GenesisFirstContinuationSend", daemon=True).start()

    def poll(self) -> None:
        request = self.pending
        if request is None:
            return
        panel = self.panel
        if (panel.app.is_closed() or panel.service.project_snapshot() != request.destination
                or self.selection != request.selection or panel._session_id != request.source_id):
            self._discard_imported(request)
            self.pending = None
            return
        if not request.started:
            current = {item.id: item for item in panel._composer_reference_items(request.source_id)}
            resolved = tuple(current.get(item.id) for item in request.references)
            if any(item is None or isinstance(item, CapturePlaceholder) and item.state == "failed" for item in resolved):
                self.pending = None
                panel.app.push_warning_message(_T("A local reference could not be prepared. Retry or remove it."))
                return
            if any(isinstance(item, CapturePlaceholder) for item in resolved):
                return
            request.references = deepcopy(resolved)
            self._prepare(request)
        if not request.done:
            return
        # Keep the composer disabled until its scheduled completion runs.
        request.done = False
        panel = self.panel

        def finish(_context: bpy.types.Context) -> None:
            if self.pending is not request:
                return
            self.pending = None
            if (panel.app.is_closed() or panel.service.project_snapshot() != request.destination
                    or self.selection != request.selection or panel._session_id != request.source_id):
                self._discard_imported(request)
                return
            if request.error:
                self._discard_imported(request)
                panel.app.push_error_message(_T(request.error))
                return
            target = panel.service.get_session(request.target_id)
            if target is None or not panel.service.session_matches_current_project(target.id):
                self._discard_imported(request)
                panel.app.push_error_message(_T("This conversation is no longer available"))
                return
            if request.on_ready is not None:
                request.on_ready(target)
                return
            saved_drafts = (target.composer_draft, target.local_capture_draft)
            occupied = (panel._input_drafts.get(target.id, "").strip()
                        or panel._composer_reference_items(target.id) or target.local_reference_draft
                        or any(draft.get("text") or draft.get("attachments") or draft.get("items")
                               for draft in saved_drafts))
            if occupied:
                self._discard_imported(request)
                panel.app.push_warning_message(_T("This continuation already has a draft. Review it before sending."))
                return
            panel._switch_session(target.id)
            # A concurrent view may already have saved a draft in the reused
            # continuation. Never silently overwrite that user's work.
            if panel._input_text.strip() or panel._composer_reference_items(target.id) or target.local_reference_draft:
                self._discard_imported(request)
                panel._switch_session(request.source_id)
                panel.app.push_warning_message(_T("This continuation already has a draft. Review it before sending."))
                return
            busy = (panel.service.is_running(target.id) or target.run_status == "running"
                    or target.has_pending_interaction())
            if not busy:
                target.model_key = request.settings.model_key
                target.reasoning_by_model = dict(request.settings.reasoning_by_model)
                target.reply_language = request.settings.reply_language
                target.interaction_mode = request.settings.interaction_mode
                target.demo_mode = request.settings.demo_mode
                target.demo_speed = request.settings.demo_speed
                target.demo_step = request.settings.demo_step
                target.demo_heroes = request.settings.demo_heroes
                target.demo_crew = request.settings.demo_crew
                target.generation_placeholder = request.settings.generation_placeholder
                target.permission_mode = request.settings.permission_mode
            panel._input_text = request.text
            panel._pending_attachments[target.id] = [item for item in request.references if isinstance(item, PendingAttachment)]
            panel._capture_placeholders[target.id] = [item for item in request.references if isinstance(item, CapturePlaceholder)]
            # The editable target draft now owns these durable resources, even
            # if model validation or a concurrent running turn prevents a send.
            request.imported = None
            panel._advance_focus_draft_epoch(request.source_id)
            panel._input_drafts.pop(request.source_id, None)
            panel._pending_attachments.pop(request.source_id, None)
            panel._capture_placeholders.pop(request.source_id, None)
            panel._attachment_mention_editors.pop(request.source_id, None)
            panel._selected_attachments.pop(request.source_id, None)
            self.texts.pop((request.destination[1], request.source_id), None)
            panel._composer_workflow.mark(target.id)
            panel._focus_input = True
            if busy:
                panel.app.push_warning_message(_T("This continuation is busy. Your draft has been kept for review."))
                return
            panel._try_send(target)

        panel.app.schedule_action(finish)
