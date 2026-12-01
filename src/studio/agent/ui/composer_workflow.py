"""Draft lifecycle and reversible reference clearing, outside the draw path."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from time import monotonic
from typing import TYPE_CHECKING

from ..attachment_inputs import CapturePlaceholder, PendingAttachment
from ..attachment_references import remove_attachment_references
from ..frozen_send import FrozenSend
from ....logger import logger

if TYPE_CHECKING:
    from .agent_panel import AgentPanel


@dataclass
class ClearUndo:
    before: str
    after: str
    items: tuple[PendingAttachment | CapturePlaceholder, ...]
    frozen: FrozenSend | None
    epoch: int


class ComposerWorkflow:
    def __init__(self, panel: AgentPanel, *, follow_project: bool = True):
        self.panel = panel
        self.follow_project = follow_project
        self.project_epoch: int | None = None
        self.project_identity = ""
        self.dirty: dict[str, float] = {}
        self.undo: dict[str, ClearUndo] = {}
        self.loaded: set[str] = set()
        self.read_only: set[str] = set()
        self._last_text: tuple[str, str] = ("", "")
        self._switch_pending = False
        self._file_prepared = False

    def mark(self, session_id: str) -> None:
        self.dirty[session_id] = monotonic() + .65

    def text(self, session_id: str) -> str:
        panel = self.panel
        return panel._input_text if panel._session_id == session_id else panel._input_drafts.get(session_id, "")

    def set_text(self, session_id: str, text: str) -> None:
        if self.panel._session_id == session_id:
            self.panel._input_text = text
        else:
            self.panel._input_drafts[session_id] = text

    def save(self, session_id: str) -> None:
        if session_id in self.read_only:
            self.dirty.pop(session_id, None)
            return
        panel = self.panel
        session = panel.service.get_session(session_id)
        if session is None:
            self.dirty.pop(session_id, None)
            return
        legacy_draft = session.local_capture_draft
        try:
            frozen = FrozenSend.freeze(session_id, self.text(session_id), panel._composer_reference_items(session_id), {})
            owned = panel._owned_local_draft(frozen)
            # The complete composer replaces the old local-focus-only draft.
            migrated = bool(session.local_capture_draft)
            session.local_capture_draft = {}
            saved = panel.service.save_composer_draft(session_id, owned["text"], owned["items"])
            if migrated and not saved:
                panel.service.store.save(session, strict=True)
            self.dirty.pop(session_id, None)
        except (OSError, ValueError) as error:
            session.local_capture_draft = legacy_draft
            # Keep the draft dirty for the next save/close boundary.
            self.dirty[session_id] = monotonic() + 5.
            logger.warning("Cannot preserve composer draft: %s", error)

    def restore(self, session_id: str) -> bool:
        if session_id in self.read_only:
            return False
        if session_id in self.loaded:
            return True
        self.loaded.add(session_id)
        saved = self.panel.service.load_composer_draft(session_id)
        if not saved:
            return False
        recovered = FrozenSend.from_dict(dict(session_id=session_id, text=saved.get("text", ""),
                                              items=saved.get("attachments", [])), session_id)
        if recovered is None:
            return False
        self.set_text(session_id, recovered.text)
        self.panel._pending_attachments[session_id] = [item for item in recovered.items if isinstance(item, PendingAttachment)]
        self.panel._capture_placeholders[session_id] = [item for item in recovered.items if isinstance(item, CapturePlaceholder)]
        return True

    def poll(self) -> bool:
        panel = self.panel
        if self.follow_project:
            epoch, _identity, _path = panel.service.project_snapshot()
            if self.project_epoch != epoch:
                if not self._switch_pending:
                    self._switch_pending = True
                    def switch(_context) -> None:
                        self._switch_pending = False
                        if epoch != panel.service.project_snapshot()[0]:
                            return
                        # The first poll only binds the open file. A draft written before the
                        # panel first drew (a prompt card sent to Agent Mode from scene mode)
                        # stays; a file loaded since the view was bound still closes its drafts.
                        viewed = panel.__dict__.get("_view_project_epoch")
                        changed = self.project_epoch is not None or (viewed is not None and viewed != epoch)
                        if panel._session_id and not self._file_prepared and changed:
                            self.before_file_change()
                        follow = panel.service.config.project_conversation_settings()["new_conversation_on_new_project"]
                        if follow or self.project_epoch is None or not panel._session_id:
                            panel._switch_session(panel.service.session_for_current_project().id)
                        else:
                            panel._switch_session(panel._session_id)
                        self.project_epoch = epoch
                        self.project_identity = _identity
                        self._file_prepared = False
                    panel.app.schedule_action(switch)
                return False
        marker = panel._session_id, panel._input_text
        if marker != self._last_text:
            self._last_text = marker
            if marker[0] and panel.service.session_matches_current_project(marker[0]):
                self.mark(marker[0])
        now = monotonic()
        for session_id, due in tuple(self.dirty.items()):
            if due <= now:
                self.dirty.pop(session_id, None)
                panel.app.schedule_action(lambda _context, sid=session_id: self.save(sid))
        return True

    def flush(self) -> None:
        panel = self.panel
        ids = set(self.dirty) | set(panel._pending_attachments) | set(panel._capture_placeholders) | set(panel._input_drafts)
        if panel._session_id:
            ids.add(panel._session_id)
        for session_id in ids - self.read_only:
            self.save(session_id)

    def before_file_change(self) -> None:
        self.flush()
        self._file_prepared = True
        panel = self.panel
        continuation = panel.__dict__.get("_continuation_composer")
        if continuation is not None:
            continuation.before_file_change()
        ids = set(panel._input_drafts) | set(panel._pending_attachments) | set(panel._capture_placeholders) | {panel._session_id}
        for session_id in ids:
            if session_id:
                panel._advance_focus_draft_epoch(session_id)
                if session_id not in self.read_only:
                    panel.cancel_local_send(session_id, "The Blender project changed; review the draft before sending")
                for item in panel._capture_placeholders.get(session_id, ()):
                    panel.app.local_references.detach_capture(item.id)
        # Owned drafts were flushed above. Restore them from their own store on
        # the next file entry; foreign composer input never becomes source data.
        for name in ("_input_drafts", "_pending_attachments", "_capture_placeholders",
                     "_frozen_sends", "_selected_attachments", "_attachment_mention_editors",
                     "_local_owned_attachments", "_draft_replacements"):
            mapping = panel.__dict__.get(name)
            if mapping is not None:
                mapping.clear()
        panel._input_text = ""
        self.loaded.clear()
        self.dirty.clear()
        self.undo.clear()

    def clear(self, session_id: str) -> int:
        panel = self.panel
        items = deepcopy(panel._composer_reference_items(session_id))
        before = self.text(session_id)
        after = remove_attachment_references(before, items)
        frozen = panel._frozen_sends.pop(session_id, None)
        if frozen is not None:
            frozen.cancel("References cleared; review before sending")
        # Replace list ownership, so existing deferred drop closures become stale.
        panel._advance_focus_draft_epoch(session_id)
        self.undo[session_id] = ClearUndo(before, after, items, deepcopy(frozen), panel.focus_draft_epoch(session_id))
        for item in (*items, *(frozen.items if frozen else ())):
            if isinstance(item, CapturePlaceholder):
                panel.app.local_references.detach_capture(item.id)
        panel._pending_attachments[session_id] = []
        panel._capture_placeholders[session_id] = []
        panel._selected_attachments[session_id] = set()
        self.set_text(session_id, after)
        panel._attachment_mentions(session_id).set_items(())
        panel._persist_local_send(session_id)
        self.mark(session_id)
        panel.app._tag_host_redraw()
        return len(items) + (len(frozen.items) if frozen is not None else 0)

    def can_undo(self, session_id: str) -> bool:
        value = self.undo.get(session_id)
        return bool(value is not None and value.epoch == self.panel.focus_draft_epoch(session_id)
                    and self.text(session_id) == value.after and not self.panel._composer_reference_items(session_id)
                    and session_id not in self.panel._frozen_sends)

    def cleared_count(self, session_id: str) -> int:
        value = self.undo.get(session_id)
        return len(value.items) + (len(value.frozen.items) if value.frozen else 0) if value else 0

    def restore_clear(self, session_id: str) -> bool:
        if not self.can_undo(session_id):
            return False
        panel = self.panel
        value = self.undo.pop(session_id)
        panel._advance_focus_draft_epoch(session_id)
        panel._pending_attachments[session_id] = [item for item in value.items if isinstance(item, PendingAttachment)]
        panel._capture_placeholders[session_id] = [replace(item, state="failed", reason="Preparation was interrupted. Sample this location again.")
                                                   for item in value.items if isinstance(item, CapturePlaceholder)]
        if value.frozen is not None:
            # Undo cannot restart the detached worker. Ready evidence survives;
            # unfinished items become explicit retryable failures when inserted.
            recovered = FrozenSend.from_dict(value.frozen.to_dict(), session_id)
            if recovered is not None:
                panel._frozen_sends[session_id] = recovered
            panel._persist_local_send(session_id)
        self.set_text(session_id, value.before)
        panel._attachment_mentions(session_id).set_items(panel._composer_reference_items(session_id))
        self.mark(session_id)
        panel.app._tag_host_redraw()
        return True
