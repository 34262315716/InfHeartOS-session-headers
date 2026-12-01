"""Local mail and account feedback share one owner-safe native mailbox."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from math import ceil
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from slimgui import imgui

from ...i18n import _T
from ..account.error_report import send_issue_report
from ..account.feedback import MAX_FEEDBACK_LENGTH
from ..account.feedback_attachment_upload import FeedbackSelectedFile
from ..assets.paths import app_data_dir
from ..gui.app.style_scopes import push_shell_window, push_text_input
from ..gui.app.themes import get_theme
from ..gui.app.themes.mail import mail_colors
from ..gui.components.mail_controls import MailAttach, MailChoice, MailControls, MailSendClicks, MailToggle
from ..gui.components.mail_conversation import (
    MailAttachment,
    MailConversation,
    MailThreadMessage,
    MailThreadSpec,
)
from ..gui.display_scale import ui_unit
from ..gui.hover_media import draw_media_hover, media_from_path
from ..gui.ime_text_input import ImeTextInput
from ..gui.input_fields import input_field
from ..gui.material_symbols import material_icon
from ..gui.overlay_manager import OverlayLevel
from ..gui.paint import draw_ellipsized_text
from ..gui.panel_header import PanelHeaderAction, PanelHeaderState, draw_panel_header
from ..gui.window_maximize import MAXIMIZE_ACTION, WindowMaximize
from ..gui.panel_resize import draw_window_resize_handles
from ..gui.settings_surfaces import draw_settings_selection, draw_settings_surface
from ..gui.tooltip import HoverRect, request_item_tooltip
from ..gui.widgets import CustomWidgets, mouse_hovering_rect
from ..gui.window_bounds import clamp_pos, get_viewport_safe_rect
from ..inbox.service import get_inbox_service, owner_key_from_state
from .feedback_diagnostics import (
    DiagnosticInput,
    DiagnosticValue,
    FeedbackDiagnostics,
    collect_feedback_diagnostics,
)
from .feedback_mail import FeedbackMailController
from .feedback_attachment_reader import FeedbackAttachmentReader
from .feedback_attachment_editor import FeedbackAttachmentEditor
from .feedback_file_dialogs import FeedbackFileDialogs
from .feedback_polish import FeedbackPolishService
from .feedback_preflight import FeedbackPreflightResult, preflight_feedback

if TYPE_CHECKING:
    from ..account.feedback_attachments import FeedbackAttachment
    from ..inbox.models import InboxMessage
    from ..panels.app import AIStudio
    from .feedback_mail import FeedbackMailEntry

_OWNER = "account:inbox"
_KINDS = {"welcome": "Welcome", "notice": "Tool notes", "tip": "Tip", "milestone": "Milestone"}
_WHITE = (1.0, 1.0, 1.0, 1.0)
_MAIL_GAP = 8  # logical px between mail blocks, matching the theme item spacing
_FEEDBACK_KINDS = {"SUGGESTION": "Feature suggestion", "ISSUE": "Problem report", "OTHER": "Share your workflow"}
_COMPOSER_KINDS: tuple[str, ...] = ("ISSUE", "SUGGESTION", "OTHER")
_FEEDBACK_STATES = {"OPEN": "Awaiting review", "PROCESSING": "Processing", "RESOLVED": "Resolved",
                    "SHELVED": "Shelved", "IGNORED": "Ignored"}
_FEEDBACK_AUTHORS = {"USER": "You", "ADMIN": "InfHeartOS Support", "SYSTEM": "System"}
_CATEGORY_ICONS = {"SUGGESTION": "mail_idea", "ISSUE": "mail_bug", "OTHER": "mail_other"}

_PREFLIGHT_FIELD_LABELS: dict[str, str] = {
    "observed": "Actual result",
    "expected": "Expected result",
    "reproduction": "Reproduction steps",
    "frequency": "Frequency",
}
_COMPOSE_HINTS = {
    "ISSUE": "Describe what went wrong and the steps that lead to it",
    "SUGGESTION": "Describe the feature you'd like and how you'd use it",
    "OTHER": "Describe your workflow or paste a video link",
}
_POLISH_LABELS = {
    "SUGGESTION": "AI improve suggestion",
    "ISSUE": "AI organize problem",
    "OTHER": "AI organize share",
}
_DIAGNOSTIC_LABELS = {
    "task": "Current operation",
    "status": "Task status",
    "error": "Recent error",
    "network": "Network result",
    "cache": "Cache check",
    "stage": "Task stage",
    "retry_count": "Retry count",
}


def _feedback_preflight_status(result: FeedbackPreflightResult, *, completed: bool = False) -> str:
    """Keep the incident check visible without duplicating environment data."""
    if result.kind != "ISSUE":
        return _T("AI rewrite complete; you can keep editing") if completed else ""
    if result.has_missing_fields:
        fields = ", ".join(_T(_PREFLIGHT_FIELD_LABELS[field]) for field in result.missing_fields)
        message = "AI rewrite complete; missing details: {fields}" if completed else "Missing details: {fields}"
        return _T(message).format(fields=fields)
    return _T("AI rewrite complete; you can keep editing" if completed else "Feedback details look complete")


def _search_tokens(query: str) -> tuple[str, ...]:
    return tuple(query.casefold().split())


def _matches_search(tokens: tuple[str, ...], *texts: str) -> bool:
    """Every whitespace-separated term must appear somewhere in the row's text."""
    if not tokens:
        return True
    haystack = "\n".join(texts).casefold()
    return all(token in haystack for token in tokens)


def _feedback_subject(content: str) -> str:
    """The API has no subject field; keep its first line as a short preview."""
    line = next((line.strip() for line in content.splitlines() if line.strip()), _T("Feedback"))
    return line if len(line) <= 80 else line[:79].rstrip() + "…"


@dataclass(frozen=True)
class _MailRow:
    key: str
    title: str
    excerpt: str
    metadata: str
    date: str
    timestamp: str
    unread: bool
    local: InboxMessage | None = None
    feedback: FeedbackMailEntry | None = None


@dataclass
class _SourceState:
    filter: str = "all"
    selected: str = ""
    selected_feedback: int = 0
    retained_unread: str = ""
    feedback_retained_unread: int = 0
    detail: bool = False


class InboxWindow:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._header_state = PanelHeaderState()
        self.maximize = WindowMaximize(app.window_focus.changed)
        self.service = get_inbox_service()
        self.service.sync_owner(app.state)
        self.feedback = FeedbackMailController(app.state)
        self.attachment_reader = FeedbackAttachmentReader(app.state, app_data_dir() / "feedback_mail" / "attachments")
        self._file_dialogs = FeedbackFileDialogs(app)
        self._attachment_editor = FeedbackAttachmentEditor(app, self.feedback, self._file_dialogs)
        self._compose_input = ImeTextInput("##MailFeedbackContent")
        self._reply_input = ImeTextInput("##MailFeedbackReply")
        # Attachments and status below the editor, measured last frame so the
        # editor can fill the rest of the composer.
        # Last frame's height of the rows under the composer editor.
        self._compose_tail_height = 0.
        self.feedback_polish = FeedbackPolishService(app)
        self.visible = False
        self.keyboard_owned = False
        self.rect: tuple[float, float, float, float] | None = None
        self.control_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._position: tuple[float, float] | None = None
        self._size: tuple[float, float] | None = None
        self._host_size: tuple[float, float, float] | None = None
        self._focus = False
        self._owner = self.service.snapshot.owner_key
        self._selected = ""
        self._filter = "all"
        self._search = ""
        self._source = "system"
        self._source_states = {"system": _SourceState(), "feedback": _SourceState()}
        self._composing = False
        self._compose_drafts: dict[str, str] = {}
        self._compose_file_drafts: dict[str, tuple[FeedbackSelectedFile, ...]] = {}
        self._polish_status = ""
        self._feedback_diagnostics = FeedbackDiagnostics()
        # Problem feedback uploads a full error report first unless unchecked.
        self._send_error_report = True
        self._selected_feedback = 0
        self._feedback_retained_unread = 0
        self._feedback_ack: tuple[int, tuple[int, ...]] | None = None
        self._feedback_manual_unread = 0
        self._handled_submission = 0
        self._mail_revision: tuple | None = None
        self._mail_rows: tuple[_MailRow, ...] = ()
        self._conversation = MailConversation()
        self._mail_controls = MailControls()
        self._retained_unread = ""
        self._detail = False
        self._reset_scroll = False
        self._commands: deque[tuple[str, str, str, bool, tuple[int, ...]]] = deque()
        self._toast_until = 0.0
        self._toast_ticket_id = 0
        self._view_revision: tuple[int, str, str] | None = None
        self._messages: tuple[InboxMessage, ...] = ()
        self._dates: dict[str, str] = {}

    @property
    def unread_count(self) -> int:
        snapshot = self.service.snapshot
        owner = owner_key_from_state(self.app.state)
        local = snapshot.unread_count if snapshot.owner_key == owner else 0
        feedback = self.feedback.snapshot
        return local + (feedback.unread_count if feedback.owner_key == owner else 0)

    @property
    def notifications_enabled(self) -> bool:
        return self.service.snapshot.notifications_enabled

    @property
    def feedback_active(self) -> bool:
        return self._source == "feedback" or self._composing or bool(self._selected_feedback)

    @property
    def toast_visible(self) -> bool:
        """Expose the current local reminder so optional surfaces can yield."""
        return (monotonic() < self._toast_until and self.notifications_enabled
                and self.service.snapshot.owner_key == owner_key_from_state(self.app.state))

    def set_notifications_enabled(self, enabled: bool) -> None:
        self._queue("notifications", value=enabled)

    def _queue(self, action: str, identity: str = "", value: bool = True,
               admin_ids: tuple[int, ...] = ()) -> None:
        self._commands.append((self.service.snapshot.owner_key, action, identity, value, admin_ids))

    def tick(self) -> None:
        """Only the main modal timer switches owners or persists UI actions."""
        self.service.sync_owner(self.app.state)
        self.feedback.tick(mailbox_open=self.visible)
        self.attachment_reader.sync_session()
        owner = self.service.snapshot.owner_key
        if owner != self._owner:
            self._cancel_feedback_polish()
            self._owner = owner
            self._selected = ""
            self._retained_unread = ""
            self._detail = False
            self._toast_until = 0.0
            self._toast_ticket_id = 0
            self._view_revision = None
            self._selected_feedback = 0
            self._feedback_retained_unread = 0
            self._feedback_ack = None
            self._composing = False
            self._compose_drafts.clear()
            self._compose_file_drafts.clear()
            self._handled_submission = self.feedback.form.submission_count
            self._reset_source_states()
        polish_result = self.feedback_polish.poll()
        if polish_result is not None:
            form = self.feedback.form
            if polish_result.error:
                self._polish_status = polish_result.error
            elif (self._composing and form.kind == polish_result.kind
                  and form.content.strip() == polish_result.source):
                self.feedback.edit_compose(polish_result.text)
                self._compose_drafts[polish_result.kind] = polish_result.text
                self._polish_status = _feedback_preflight_status(
                    preflight_feedback(polish_result.kind, polish_result.text), completed=True)
        self._attachment_editor.apply_pastes()
        while self._commands:
            command_owner, action, identity, value, admin_ids = self._commands.popleft()
            if command_owner != owner:
                continue
            if action == "read":
                self.service.mark_read(identity, value, owner_key=owner)
            elif action == "archive":
                self.service.archive(identity, value, owner_key=owner)
            elif action == "all_read":
                if identity != "feedback":
                    self.service.mark_all_read(owner_key=owner)
                if identity != "system":
                    self.feedback.mark_all_read()
            elif action == "notifications":
                self.service.set_notifications_enabled(value, owner_key=owner)
                if not value:
                    self._toast_until = 0.0
            elif action == "feedback:refresh":
                self.feedback.refresh(int(identity) if identity else 1)
                if self._selected_feedback:
                    self.feedback.refresh_detail()
            elif action == "feedback:sync":
                self.feedback.request_sync(force=value)
            elif action == "feedback:select":
                self.feedback.select(int(identity))
            elif action == "feedback:refresh_detail":
                self.feedback.refresh_detail()
            elif action == "feedback:read":
                if value:
                    self.feedback.acknowledge_visible(int(identity), admin_ids)
                else:
                    self.feedback.mark_read(int(identity), False)
            elif action == "feedback:archive":
                self.feedback.archive(int(identity), value)
            elif action == "feedback:submit":
                self._submit_feedback()
            elif action == "feedback:reply":
                self.feedback.reply()
            elif action == "feedback:storage":
                self.feedback.retry_storage()
            elif action == "feedback:file:save":
                self._download_attachment(identity)
            elif action == "feedback:files:add":
                self._attachment_editor.choose(identity)
            elif action.startswith("feedback:files:remove:"):
                self._attachment_editor.remove(action.removeprefix("feedback:files:remove:"), identity)
        if self.feedback.form.submission_count != self._handled_submission:
            self._cancel_feedback_polish()
            self._handled_submission = self.feedback.form.submission_count
            self._compose_file_drafts.pop(self.feedback.form.kind, None)
            self._composing = False
            self._set_source("feedback")
            self._filter = "all"
            submission = self.feedback.form.submission
            self._selected = ""
            self._selected_feedback = submission.id if submission is not None else 0
            self._detail = bool(self._selected_feedback)
            self._feedback_ack = None
            self._reset_scroll = True
        # A process-wide consumable queue prevents duplicate reminders in
        # multiple viewports. Exclusive training surfaces hide the mailbox,
        # while an active journey can still use the regular Studio workbench.
        # Hidden studios leave the queue for a visible host.
        studio_visible = (not self.app.scene_mode and not self.app.image_edit.visible
                          and not self.app.chroma_key.visible
                          and not self.app.training_center.visible and not self.app.training_center.legacy_running)
        if studio_visible:
            if not self.notifications_enabled:
                self.service.clear_pending_toasts()
                self.feedback.clear_pending_toasts()
                self._toast_until = 0.0
            else:
                if self.visible:
                    self.service.clear_pending_toasts()
                if monotonic() >= self._toast_until:
                    toast = self.feedback.consume_pending_toast()
                    if toast is not None:
                        reading_latest = (self.visible and self._source == "feedback"
                                          and self._selected_feedback == toast.ticket_id
                                          and self._detail and not self._composing
                                          and self._conversation.at_latest)
                        if not reading_latest:
                            self._toast_ticket_id = toast.ticket_id
                            self._toast_until = monotonic() + 7.0
                    elif not self.visible and self.service.consume_pending_toast() is not None:
                        self._toast_ticket_id = 0
                        self._toast_until = monotonic() + 5.0

    def request_open(self) -> None:
        self.visible = True
        self._focus = True
        self._toast_until = 0.0
        self.service.clear_pending_toasts()
        if self.app.state.logged_in:
            self._queue("feedback:sync", value=False)

    def request_feedback(self, *, compose: bool = True) -> None:
        """Feedback shortcuts open the same mailbox and preserve an existing draft."""
        self.request_open()
        self._set_source("feedback")
        if not compose:
            self._cancel_feedback_polish()
        self._composing = compose
        self._detail = compose or bool(self._selected_feedback)
        self._reset_scroll = True

    def close(self) -> None:
        self._cancel_feedback_polish()
        self.maximize.set(False)
        self.visible = False
        self.keyboard_owned = False
        self.rect = None
        self.control_rects.clear()
        self.app.overlay_manager.invalidate_owner(_OWNER)

    def suspend(self) -> None:
        """A hidden Studio must relinquish input while preserving the reader."""
        self.keyboard_owned = False
        self.rect = None
        self._toast_until = 0.0
        self.control_rects.clear()
        self.app.overlay_manager.invalidate_owner(_OWNER)
        self.app.overlay_manager.invalidate_owner(_OWNER + ":toast")

    def shutdown(self) -> None:
        self.tick()
        self.feedback_polish.shutdown()
        self.attachment_reader.shutdown()
        self._file_dialogs.shutdown()
        self._attachment_editor.shutdown()
        self.feedback.shutdown()
        self.close()
        self.suspend()

    def _record(self, key: str) -> None:
        self.control_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    def _cancel_feedback_polish(self) -> None:
        self.feedback_polish.cancel()
        self._polish_status = ""

    def _clear_feedback_diagnostics(self) -> None:
        self._feedback_diagnostics = FeedbackDiagnostics()
        clear = getattr(self.feedback.form, "clear_diagnostics", None)
        if callable(clear):
            clear()

    def _feedback_runtime_snapshot(self) -> DiagnosticInput:
        """Freeze only current task facts; environment details live elsewhere."""
        snapshot: dict[str, DiagnosticValue] = {}
        client = getattr(self.app, "client", None)
        history = getattr(client, "history", None)
        if history is None:
            history_panel = vars(self.app).get("history_panel")
            history = vars(history_panel).get("_history") if history_panel is not None else None
        items = getattr(history, "items", ()) if history is not None else ()
        if items:
            item = items[0]
            item_values = vars(item) if hasattr(item, "__dict__") else {}
            generation_type = item_values.get(
                "generation_type",
                getattr(item, "generation_type", item_values.get("task_type", getattr(item, "task_type", ""))),
            )
            if not generation_type:
                try:
                    generation_type = str(item.generation_type)
                except (AttributeError, RuntimeError, TypeError):
                    generation_type = ""
            model_name = item_values.get("model", getattr(item, "model", ""))
            if generation_type:
                task_label = str(generation_type)
                if model_name:
                    task_label += " / " + str(model_name)
                snapshot["task"] = task_label
            for key in ("status", "progress_message", "local_stage", "error_message"):
                value = item_values.get(key, getattr(item, key, ""))
                if value:
                    target = ("stage" if key in {"progress_message", "local_stage"}
                              else "error" if key == "error_message" else key)
                    snapshot[target] = str(value)
            task_id = item_values.get("task_id", getattr(item, "task_id", ""))
            task_history = getattr(getattr(self.app, "state", None), "task_history", None)
            try:
                current_task = (task_history.get_task(task_id) if task_id and task_history is not None else None)
            except (AttributeError, RuntimeError, TypeError, ValueError):
                current_task = None
            if current_task is not None:
                retry_count = getattr(current_task, "sync_error_attempts", 0)
                if isinstance(retry_count, int) and retry_count > 0:
                    snapshot["retry_count"] = retry_count
                if getattr(current_task, "error_message", "") and not snapshot.get("error"):
                    snapshot["error"] = str(current_task.error_message)
                if getattr(current_task, "local_stage", "") and not snapshot.get("stage"):
                    snapshot["stage"] = str(current_task.local_stage)
        state = getattr(self.app, "state", None)
        if state is not None:
            if getattr(state, "logged_in", None) is False:
                snapshot["network"] = "account session not signed in"
            task_history = getattr(state, "task_history", None)
            try:
                pending = task_history.find_needs_sync_tasks() if task_history is not None else ()
            except (AttributeError, RuntimeError, TypeError, ValueError):
                pending = ()
            if any(getattr(task, "sync_error_attempts", 0) for task in pending):
                snapshot["network"] = "task status sync failed"
            cache_not_writable = getattr(state, "output_cache_dir_not_writable", None)
            if isinstance(cache_not_writable, bool):
                snapshot["cache"] = "output cache is not writable" if cache_not_writable else "output cache is writable"
        return snapshot

    def _submit_feedback(self) -> None:
        form = self.feedback.form
        # Only pair a report with a problem feedback that will actually be sent.
        if form.kind == "ISSUE" and self._send_error_report and form.can_submit:
            send_issue_report()
        self.feedback.submit()

    def _collect_feedback_diagnostics(self) -> None:
        if self.feedback.form.kind != "ISSUE":
            return
        self._feedback_diagnostics = collect_feedback_diagnostics(self._feedback_runtime_snapshot())
        attach = getattr(self.feedback.form, "set_diagnostics", None)
        if callable(attach):
            attach(self._feedback_diagnostics)

    def _draw_feedback_diagnostics(self, unit: float) -> None:
        """Show the optional runtime summary below the composer actions."""
        if self.feedback.form.kind != "ISSUE":
            return
        width = imgui.get_content_region_avail()[0]
        controls = self._controls()
        height = controls.button_height(unit=unit)
        diagnostics = self._feedback_diagnostics
        if diagnostics.available:
            facts = " · ".join(
                f"{_T(_DIAGNOSTIC_LABELS[fact.key])}: {fact.value}" for fact in diagnostics.facts
            )
            self._text(_T("Attached {count} live facts; environment and hardware are not repeated.").format(
                count=len(diagnostics.facts)), unit, size=11, muted=True)
            self._text(facts, unit, size=11, muted=True)
            if controls.button("##Inbox:compose:diagnostics:clear", _T("Remove runtime summary"),
                               (width, height), unit=unit, icon=material_icon("delete"),
                               enabled=not self.feedback.form.busy):
                self._clear_feedback_diagnostics()
            self.control_rects["compose:diagnostics:clear"] = controls.regions[
                "##Inbox:compose:diagnostics:clear"]

    def _filtered_messages(self) -> tuple[InboxMessage, ...]:
        snapshot = self.service.snapshot
        revision = snapshot.revision, self._filter, self._retained_unread
        if revision != self._view_revision:
            self._messages = tuple(message for message in snapshot.messages
                                   if (message.archived if self._filter == "archived" else
                                       not message.archived and (self._filter != "unread" or not message.read
                                                                or message.message_id == self._retained_unread)))
            self._dates = {message.message_id: datetime.fromtimestamp(message.created_at).strftime("%Y-%m-%d")
                           for message in snapshot.messages}
            self._view_revision = revision
        return self._messages

    def _set_filter(self, key: str) -> None:
        if self._composing:
            self._cancel_feedback_polish()
        self._filter = key
        self._retained_unread = ""
        self._feedback_retained_unread = 0
        self._detail = False
        self._composing = False
        if not any(row.message_id == self._selected for row in self._filtered_messages()):
            self._selected = ""

    def _select(self, message: InboxMessage) -> None:
        self._cancel_feedback_polish()
        if self._source != "system":
            self._set_source("system")
        self._selected_feedback = 0
        self._composing = False
        self._selected = message.message_id
        self._retained_unread = message.message_id if self._filter == "unread" else ""
        self._detail = True
        self._reset_scroll = True
        if not message.read:
            self._queue("read", message.message_id)

    def _select_feedback(self, entry: FeedbackMailEntry) -> None:
        self._cancel_feedback_polish()
        if self._source != "feedback":
            self._set_source("feedback")
        self._selected = ""
        self._selected_feedback = entry.ticket.id
        self._composing = False
        self._detail = True
        self._feedback_retained_unread = entry.ticket.id if self._filter == "unread" else 0
        self._feedback_ack = None
        self._feedback_manual_unread = 0
        self._reset_scroll = True
        self._queue("feedback:select", str(entry.ticket.id))

    def _save_source_state(self) -> None:
        self._source_states[self._source] = _SourceState(
            self._filter, self._selected, self._selected_feedback,
            self._retained_unread, self._feedback_retained_unread, self._detail)

    def _reset_source_states(self) -> None:
        self._source_states = {"system": _SourceState(), "feedback": _SourceState()}
        self._source = "system"
        self._filter = "all"
        self._feedback_manual_unread = 0

    def _set_source(self, source: str) -> None:
        if source not in self._source_states or source == self._source:
            return
        if self._composing:
            self._cancel_feedback_polish()
        self._save_source_state()
        self._source = source
        saved = self._source_states[source]
        self._filter = saved.filter
        self._selected = saved.selected
        self._selected_feedback = saved.selected_feedback
        self._retained_unread = saved.retained_unread
        self._feedback_retained_unread = saved.feedback_retained_unread
        self._detail = saved.detail
        self._composing = False
        self._feedback_ack = None
        self._feedback_manual_unread = 0
        self._reset_scroll = True

    def _visible_rows(self) -> tuple[_MailRow, ...]:
        """Project exactly one mailbox; server-authored text is never translated."""
        snapshot = self.feedback.snapshot
        locale = tuple(_T(value) for value in (*_KINDS.values(), *_FEEDBACK_STATES.values()))
        tokens = _search_tokens(self._search)
        revision = (self.service.snapshot.revision, snapshot.revision, self._source, self._filter,
                    self._retained_unread, self._feedback_retained_unread, locale, tokens)
        if revision == self._mail_revision:
            return self._mail_rows
        rows: list[_MailRow] = []
        if self._source == "system":
            for message in self._filtered_messages():
                title, body = _T(message.title), _T(message.body)
                kind = _T(_KINDS.get(message.kind, "Mail"))
                if not _matches_search(tokens, title, body, kind):
                    continue
                date = self._dates.get(message.message_id, "")
                rows.append(_MailRow("mail:" + message.message_id, title,
                                     body.replace("\n", " "), kind,
                                     date[5:].replace("-", "."), datetime.fromtimestamp(message.created_at).isoformat(),
                                     not message.read, local=message))
        if self._source == "feedback" and snapshot.owner_key == owner_key_from_state(self.app.state):
            for entry in snapshot.entries:
                if entry.archived != (self._filter == "archived"):
                    continue
                if self._filter == "unread" and not entry.unread and entry.ticket.id != self._feedback_retained_unread:
                    continue
                ticket = entry.ticket
                state = _T(_FEEDBACK_STATES.get(ticket.handle_state, ticket.handle_state))
                if not _matches_search(tokens, ticket.content, entry.latest_excerpt, state,
                                       _T(_FEEDBACK_KINDS.get(ticket.kind, ticket.kind))):
                    continue
                title = _feedback_subject(ticket.content)
                rows.append(_MailRow("feedback:" + str(ticket.id), title, entry.latest_excerpt, state,
                                     ticket.update_time[5:10].replace("-", "."), ticket.update_time,
                                     entry.unread, feedback=entry))
        rows.sort(key=lambda row: (row.timestamp, row.key), reverse=True)
        self._mail_rows = tuple(rows)
        self._mail_revision = revision
        return self._mail_rows

    def _resize(self, delta: tuple[float, float], edges: tuple[str, ...]) -> None:
        if self._position is None or self._size is None:
            return
        safe = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, self.app.screen_scale)
        unit = ui_unit(self.app.screen_scale)
        x, y = self._position
        width, height = self._size
        next_width = max(min(360 * unit, safe.width), min(safe.width, width + (-delta[0] if "left" in edges else delta[0]))) if {"left", "right"}.intersection(edges) else width
        next_height = max(min(300 * unit, safe.height), min(safe.height, height + (-delta[1] if "top" in edges else delta[1]))) if {"top", "bottom"}.intersection(edges) else height
        self._size = next_width, next_height
        self._position = clamp_pos((x + width - next_width if "left" in edges else x,
                                    y + height - next_height if "top" in edges else y), self._size, safe)

    def draw(self) -> None:
        self.control_rects.clear()
        self.keyboard_owned = False
        self.rect = None
        if self.service.snapshot.owner_key != owner_key_from_state(self.app.state):
            self.app.overlay_manager.invalidate_owner(_OWNER)
            self.app.overlay_manager.invalidate_owner(_OWNER + ":toast")
            return
        if not self.visible:
            self.app.overlay_manager.invalidate_owner(_OWNER)
            self._draw_toast()
            return
        app = self.app
        unit = ui_unit(app.screen_scale)
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
        host = safe.width, safe.height, unit
        if self._size is None:
            self._size = min(920 * unit, safe.width), min(640 * unit, safe.height)
        if host != self._host_size:
            self._size = min(self._size[0], safe.width), min(self._size[1], safe.height)
            self._host_size = host
        if self._position is None:
            self._position = safe.x_min + (safe.width - self._size[0]) * .5, safe.y_min + (safe.height - self._size[1]) * .5
        self._position = clamp_pos(self._position, self._size, safe)
        window_pos, window_size = self.maximize.rect(safe, self._position, self._size)
        imgui.set_next_window_pos(window_pos, imgui.Cond.ALWAYS)
        imgui.set_next_window_size(window_size, imgui.Cond.ALWAYS)
        if self._focus:
            imgui.set_next_window_focus()
            self._focus = False
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (12 * unit, 12 * unit))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (_MAIL_GAP * unit, _MAIL_GAP * unit))
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_SAVED_SETTINGS |
                 imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_BACKGROUND |
                 imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        try:
            shown = imgui.begin("###InfHeartOSInbox", False, flags)[0]
            try:
                x, y = imgui.get_window_pos()
                width, height = imgui.get_window_size()
                self.rect = x, y, width, height
                draw_settings_surface(imgui.get_window_draw_list(), (x, y), (x + width, y + height),
                                      radius=16 * unit, fill=mail_colors().background,
                                      edge=mail_colors().border, thickness=unit)
                app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner=_OWNER)
                if not shown:
                    return
                self.keyboard_owned = bool(imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS))
                if (self.keyboard_owned and not imgui.is_any_item_active()
                        and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False)):
                    self.close()
                    return
                self._draw_header(unit)
                if not self.visible:
                    return
                self._draw_content(unit)
                if not self.maximize.active:
                    draw_window_resize_handles("##Inbox", self._resize, handle=8 * unit)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()
        self._draw_toast()

    def _draw_header(self, unit: float) -> None:
        actions: tuple[PanelHeaderAction, ...] = ()
        narrow = imgui.get_content_region_avail()[0] < 620 * unit * max(1., self.app.font_manager.font_scale)
        if narrow and self._selected_feedback and self._detail and not self._composing:
            tickets = self.feedback.tickets
            actions = (PanelHeaderAction("back", "material_symbols/arrow_back", "Back to mail"),
                       PanelHeaderAction("refresh", "history/refresh", "Refresh",
                                         not tickets.busy("detail") and not tickets.busy("reply")
                                         and tickets.retry_seconds("detail") == 0))
        elif not self._composing and (not narrow or not self._detail):
            actions = (PanelHeaderAction("all_read", "material_symbols/task_alt", "Mark all as read",
                                         self._source_unread_count() > 0),)
        actions += (self.maximize.header_action(),)
        result = draw_panel_header(self.app.font_manager, self._header_state, "InboxHeader",
                                   "Mail", "account/email", label="MAIL",
                                   draggable=not self.maximize.active, compact=True, actions=actions)
        x, y, w, h = result.title_rect
        self.control_rects["drag"] = ((x, y), (x + w, y + h))
        x, y, w, h = result.close_rect
        self.control_rects["close"] = ((x, y), (x + w, y + h))
        for key, (x, y, w, h) in result.action_rects.items():
            self.control_rects[key] = ((x, y), (x + w, y + h))
        if result.action == MAXIMIZE_ACTION:
            self.maximize.toggle()
        elif result.action == "refresh":
            self._queue("feedback:refresh_detail")
        elif result.action == "back":
            self._detail = False
        elif result.action == "all_read":
            self._queue("all_read", self._source)
        if result.drag_delta != (0.0, 0.0) and self._position is not None:
            self._position = (self._position[0] + result.drag_delta[0],
                              self._position[1] + result.drag_delta[1])
        if result.closed:
            self.close()
        snapshot = self.service.snapshot
        if snapshot.storage_error:
            self._text(_T(snapshot.storage_error), unit)
        if not snapshot.owner_key:
            self._text(_T("Waiting for account identity. Local mail will appear when it is ready."), unit)

    def _text(self, text: str, unit: float, *, size: float = 12,
              strong: bool = False, muted: bool = False) -> None:
        fonts = self.app.font_manager
        imgui.push_font(fonts.bold_font if strong else fonts.medium_font, size * unit * fonts.font_scale)
        colors = mail_colors()
        imgui.push_style_color(imgui.Col.TEXT, colors.muted if muted else colors.text)
        try:
            imgui.text_wrapped(text)
        finally:
            imgui.pop_style_color()
            imgui.pop_font()

    def _controls(self) -> MailControls:
        controls = self._mail_controls
        controls.font = self.app.font_manager.medium_font
        controls.strong_font = self.app.font_manager.bold_font
        controls.font_scale = self.app.font_manager.font_scale
        return controls

    def _button_width(self, label: str, unit: float) -> float:
        return self._controls().button_width(label, unit=unit)

    def _button(self, key: str, label: str, width: float, height: float, unit: float, *,
                selected: bool = False, primary: bool = False, enabled: bool = True) -> bool:
        controls = self._controls()
        clicked = controls.button("##Inbox:" + key, label, (width, height), unit=unit,
                                  kind="feedback" if key == "compose" else "send" if primary else
                                  "choice" if selected else "action",
                                  selected=selected, enabled=enabled)
        self._record(key)
        return clicked

    def _draw_toolbar(self, unit: float) -> None:
        controls = self._controls()
        choices = tuple(MailChoice(key, _T(label), icon=material_icon("mail_" + key)) for key, label in
                        (("all", "All"), ("unread", "Unread"), ("archived", "Archived")))
        selected = controls.segments("##InboxFilters", choices, self._filter,
                                     imgui.get_content_region_avail()[0], unit=unit)
        for choice in choices:
            self.control_rects["filter:" + choice.key] = controls.regions[choice.key]
        if selected:
            self._set_filter(selected)

    def _source_unread_count(self) -> int:
        if self._source == "feedback":
            return self.feedback.snapshot.unread_count
        if self._source == "system":
            return self.service.snapshot.unread_count
        return self.unread_count

    def _draw_sources(self, unit: float) -> None:
        width = imgui.get_content_region_avail()[0]
        controls = self._controls()
        gap = 8 * unit
        height = controls.button_height(unit=unit)
        feedback_count = (self.feedback.snapshot.unread_count
                          if self.feedback.snapshot.owner_key == self._owner else 0)
        sources = (("system", _T("Regular mail"), self.service.snapshot.unread_count, material_icon("mail_regular")),
                   ("feedback", _T("Feedback conversations"), feedback_count, material_icon("mail_feedback")))
        widths = [controls.button_width(label, unit=unit, kind="choice", count=count, icon=icon)
                  for _, label, count, icon in sources]
        compose = _T("Feedback suggestions")
        compose_icon = material_icon("mail_compose")
        compose_width = controls.button_width(compose, unit=unit, icon=compose_icon)
        refresh_width = height
        split = sum(widths) + compose_width + refresh_width + 3 * gap > width
        # Search takes the free span between the sources and Compose; when that
        # span is too tight it gets a full-width row of its own.
        inline_search = not split and sum(widths) + compose_width + refresh_width + 4 * gap + 160 * unit <= width
        if sum(widths) + gap <= width:
            if split:
                widths = [max(widths[0], (width - gap) * .5), max(widths[1], (width - gap) * .5)]
                if sum(widths) + gap > width:
                    widths = [width - gap - widths[1], widths[1]]
        else:
            widths = [width, width]
        origin = tuple(imgui.get_cursor_screen_pos())
        for index, (source, label, count, icon) in enumerate(sources):
            if index and sum(widths) + gap <= width + .1:
                imgui.same_line(spacing=gap)
            if controls.button("##InboxSource:" + source, label, (widths[index], height),
                               unit=unit, kind="choice", selected=self._source == source, count=count, icon=icon):
                self._set_source(source)
            self._record("source:" + source)
        if not split:
            imgui.same_line(spacing=gap)
            compose_x = origin[0] + width - compose_width - refresh_width - gap
            if inline_search:
                sources_end = origin[0] + sum(widths) + gap
                search_width = min(280 * unit, compose_x - sources_end - 2 * gap)
                imgui.set_cursor_screen_pos((compose_x - gap - search_width, origin[1]))
                self._draw_search(search_width, height, unit)
                imgui.same_line(spacing=gap)
            imgui.set_cursor_screen_pos((compose_x, origin[1]))
        else:
            compose_width = max(1., width - refresh_width - gap)
        if controls.button("##InboxCompose", compose, (compose_width, height), unit=unit,
                           kind="feedback", icon=compose_icon):
            self.request_feedback()
        self._record("compose")
        imgui.same_line(spacing=gap)
        tickets = self.feedback.tickets
        if controls.button("##InboxRefresh", "", (refresh_width, height), unit=unit, icon=material_icon("mail_refresh"),
                           enabled=self.app.state.logged_in and not tickets.busy("list")
                           and not self.feedback.syncing and self.feedback.retry_seconds == 0):
            self._queue("feedback:sync", value=True)
        self._record("refresh")
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Refresh"))
        if not inline_search:
            self._draw_search(width, height, unit)

    def _draw_search(self, width: float, height: float, unit: float) -> None:
        changed, value, _ = input_field("##InboxSearch", self._search, hint=_T("Search mail and feedback"),
                                        width=width, height=height, unit=unit)
        self._record("search")
        if changed:
            self._search = value

    def _draw_content(self, unit: float) -> None:
        font_scale = self.app.font_manager.font_scale
        width = imgui.get_content_region_avail()[0]
        narrow = width < 620 * unit * max(1., font_scale)
        # A narrow reader owns the available height. Folder controls return
        # with Back, leaving actual correspondence and Send visible together.
        focused_reader = narrow and (self._detail or self._composing)
        if not focused_reader and not self._composing:
            available = imgui.get_content_region_avail()[1]
            if available < 310 * unit * max(1., font_scale):
                imgui.set_next_window_size_constraints((width, 1.), (width, max(1., available * .36)))
                shown = imgui.begin_child("##MailSourcesViewport", (width, 0.),
                                         imgui.ChildFlags.AUTO_RESIZE_Y | imgui.ChildFlags.ALWAYS_AUTO_RESIZE,
                                         imgui.WindowFlags.NO_BACKGROUND)
                try:
                    if shown:
                        self._draw_sources(unit)
                finally:
                    imgui.end_child()
            else:
                self._draw_sources(unit)
        messages = self._visible_rows()
        if self._selected and not any(row.local and row.local.message_id == self._selected for row in messages):
            self._selected = ""
            self._detail = False
        if (self._selected_feedback and not self._composing
                and not any(row.feedback and row.feedback.ticket.id == self._selected_feedback for row in messages)
                and self.feedback.snapshot.detail is not None):
            self._selected_feedback = 0
            self._detail = False
        width, height = imgui.get_content_region_avail()
        footer_height = max(20 * unit, 16 * unit * font_scale)
        height = max(1., height - footer_height - 8 * unit)
        origin = tuple(imgui.get_cursor_screen_pos())
        if self._composing or narrow and self._detail:
            self._draw_active_reader((width, height), unit, narrow=True)
        elif narrow:
            self._draw_list(messages, (width, height), unit)
        else:
            list_width = min(320 * unit * max(1., font_scale), width * .38)
            self._draw_list(messages, (list_width, height), unit)
            imgui.same_line(spacing=12 * unit)
            self._draw_active_reader((max(1., width - list_width - 12 * unit), height), unit)
        imgui.set_cursor_screen_pos((origin[0], origin[1] + height + 8 * unit))
        self._draw_footer(width, footer_height, unit)

    def _draw_footer(self, width: float, height: float, unit: float) -> None:
        origin = tuple(imgui.get_cursor_screen_pos())
        fonts = self.app.font_manager
        imgui.push_font(fonts.medium_font, 11 * unit * fonts.font_scale)
        try:
            count = _T("%d unread") % self._source_unread_count()
            count_width = imgui.calc_text_size(count)[0]
            dl = imgui.get_window_draw_list()
            if self._source == "system":
                subtitle = _T("On this device")
            elif not self.app.state.logged_in:
                subtitle = _T("Sync paused · Sign in")
            elif self.feedback.syncing:
                subtitle = _T("Syncing feedback...")
            elif self.feedback.retry_seconds > 0:
                subtitle = _T("Sync failed · Retrying")
            elif self.feedback.last_synced_at:
                elapsed = max(0, int(monotonic() - self.feedback.last_synced_at))
                subtitle = (_T("Synced just now") if elapsed < 5 else
                            _T("Synced {seconds}s ago").format(seconds=elapsed))
            else:
                subtitle = _T("Waiting to sync")
            draw_ellipsized_text(dl, origin, (origin[0] + max(1., width - count_width - 12 * unit), origin[1] + height),
                                subtitle, mail_colors().muted, (0., .5))
            draw_ellipsized_text(dl, (origin[0] + width - count_width, origin[1]),
                                (origin[0] + width, origin[1] + height), count, mail_colors().muted, (1., .5))
        finally:
            imgui.pop_font()
        imgui.dummy((width, height))

    def _draw_list(self, messages: tuple[_MailRow, ...], size: tuple[float, float], unit: float) -> None:
        origin = tuple(imgui.get_cursor_screen_pos())
        self.control_rects["list"] = (origin, (origin[0] + size[0], origin[1] + size[1]))
        colors = mail_colors()
        draw_settings_surface(imgui.get_window_draw_list(), origin,
                              (origin[0] + size[0], origin[1] + size[1]),
                              radius=10 * unit, fill=colors.panel, edge=colors.border, thickness=unit)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (10 * unit, 10 * unit))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (_MAIL_GAP * unit, _MAIL_GAP * unit))
        shown = imgui.begin_child("##InboxList:" + self._source, size, imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                                 imgui.WindowFlags.NO_BACKGROUND)
        try:
            if not shown:
                return
            self._draw_toolbar(unit)
            messages = self._visible_rows()
            self._text(_T("Archived" if self._filter == "archived" else "Inbox"), unit, size=12, muted=True)
            if self._source != "system":
                self._draw_feedback_list_status(unit)
            if not messages:
                self._text(_T("No matching mail" if _search_tokens(self._search) else
                              "No unread mail" if self._filter == "unread" else "No mail here yet"),
                           unit, muted=True)
            fonts = self.app.font_manager
            row_height = max(60 * unit, 46 * unit * fonts.font_scale + 14 * unit)
            for message in messages:
                selected = ((message.local is not None and message.local.message_id == self._selected)
                            or (message.feedback is not None and message.feedback.ticket.id == self._selected_feedback))
                width = imgui.get_content_region_avail()[0]
                start = tuple(imgui.get_cursor_screen_pos())
                clicked = CustomWidgets.invisible_button("##Mail:" + message.key, (width, row_height), sound_key="switch")
                self._record(message.key)
                dl = imgui.get_window_draw_list()
                hovered = imgui.is_item_hovered()
                draw_settings_selection(dl, start, (start[0] + width, start[1] + row_height),
                                        selected=selected, hovered=hovered, background=colors.card,
                                        hover=colors.hovered, accent=colors.send,
                                        radius=8 * unit, inset=unit, inner_radius=7 * unit, thickness=unit)
                text_left = start[0] + 12 * unit
                title_y = start[1] + 7 * unit
                title_height = 16 * unit * fonts.font_scale
                text_right = start[0] + width - 12 * unit
                if message.unread:
                    dl.add_circle_filled((text_right - 3 * unit, title_y + title_height * .5), 3 * unit,
                                         imgui.get_color_u32(_WHITE if selected else colors.send))
                    text_right -= 16 * unit
                imgui.push_font(fonts.bold_font if message.unread or selected else fonts.medium_font,
                                12 * unit * fonts.font_scale)
                try:
                    clipped = draw_ellipsized_text(dl, (text_left, title_y), (text_right, title_y + title_height),
                                                  message.title, _WHITE if selected else colors.text, (0., .5))
                finally:
                    imgui.pop_font()
                if hovered and clipped:
                    request_item_tooltip(message.title)
                imgui.push_font(fonts.medium_font, 11 * unit * fonts.font_scale)
                try:
                    date = message.date
                    date_width = imgui.calc_text_size(date)[0]
                    excerpt_y = title_y + title_height + unit
                    meta_y = excerpt_y + 15 * unit * fonts.font_scale
                    meta_bottom = start[1] + row_height - 6 * unit
                    color = _WHITE if selected else colors.muted
                    draw_ellipsized_text(dl, (text_left, excerpt_y),
                                        (start[0] + width - 12 * unit, meta_y),
                                        message.excerpt.replace("\n", " "), color, (0., .5))
                    draw_ellipsized_text(dl, (text_left, meta_y),
                                        (start[0] + width - date_width - 20 * unit, meta_bottom),
                                        message.metadata, color, (0., .5))
                    draw_ellipsized_text(dl, (start[0] + width - date_width - 12 * unit, meta_y),
                                        (start[0] + width - 12 * unit, meta_bottom), date, color, (1., .5))
                finally:
                    imgui.pop_font()
                if clicked:
                    if message.local is not None:
                        self._select(message.local)
                    elif message.feedback is not None:
                        self._select_feedback(message.feedback)
            tickets = self.feedback.tickets
            if self._source != "system" and tickets.page is not None and tickets.page.page < tickets.total_pages:
                label = _T("Load more feedback")
                if self._button("feedback:more", label, imgui.get_content_region_avail()[0],
                                self._controls().button_height(unit=unit), unit,
                                enabled=not tickets.busy("list") and tickets.retry_seconds("list") == 0):
                    self._queue("feedback:refresh", str(tickets.page.page + 1))
        finally:
            imgui.end_child()
            imgui.pop_style_var(2)

    def _draw_feedback_list_status(self, unit: float) -> None:
        snapshot = self.feedback.snapshot
        tickets = self.feedback.tickets
        if not self.app.state.logged_in:
            self._text(_T("Sign in to view feedback"), unit, size=12, muted=True)
        elif tickets.busy("list"):
            self._text(_T("Loading feedback..."), unit, size=12, muted=True)
        error = snapshot.error_map.get("list", "") or snapshot.error_map.get("scan", "")
        if error:
            self._text(_T(error), unit, size=12, muted=True)
        if snapshot.storage_error:
            self._text(_T(snapshot.storage_error), unit, size=12, muted=True)
            label = _T("Retry saving")
            if self._button("feedback:storage", label, min(imgui.get_content_region_avail()[0],
                            self._button_width(label, unit)), self._controls().button_height(unit=unit), unit):
                self._queue("feedback:storage")

    def _draw_active_reader(self, size: tuple[float, float], unit: float, *, narrow: bool = False) -> None:
        if self._composing or self._selected_feedback:
            self._draw_feedback_reader(size, unit, narrow=narrow)
        else:
            self._draw_reader(size, unit, narrow=narrow)

    def _draw_feedback_reader(self, size: tuple[float, float], unit: float, *, narrow: bool) -> None:
        origin = tuple(imgui.get_cursor_screen_pos())
        self.control_rects["reader"] = origin, (origin[0] + size[0], origin[1] + size[1])
        colors = mail_colors()
        draw_settings_surface(imgui.get_window_draw_list(), origin,
                              (origin[0] + size[0], origin[1] + size[1]),
                              radius=10 * unit, fill=colors.panel, edge=colors.border, thickness=unit)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (12 * unit, 12 * unit))
        shown = imgui.begin_child("##FeedbackMailReader", size, imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                                 imgui.WindowFlags.NO_BACKGROUND)
        fonts = self.app.font_manager
        imgui.push_font(fonts.medium_font, 12 * unit * fonts.font_scale)
        try:
            if not shown:
                return
            if self._composing:
                self._draw_feedback_composer(unit)
            else:
                self._draw_feedback_conversation(unit)
        finally:
            imgui.pop_font()
            imgui.end_child()
            imgui.pop_style_var()

    def _draw_feedback_composer(self, unit: float) -> None:
        form = self.feedback.form
        controls = self._controls()
        width = imgui.get_content_region_avail()[0]
        compose_locked = form.busy or self.feedback_polish.busy
        top = controls.composer_top_bar("##Inbox:compose:top", _T("Feedback suggestions"),
                                        _T("To: InfHeartOS Support"), (), form.kind,
                                        _T("Back to mail"), width, back_icon=material_icon("back"),
                                        unit=unit)
        self.control_rects["back"] = controls.regions["##Inbox:compose:top:back"]
        if top.back:
            self._cancel_feedback_polish()
            self._detail = False
            self._composing = False
            return
        imgui.dummy((1., 2 * unit))
        helper = _T(form.message) if form.message and (form.failed or form.over_limit or form.busy) else ""
        if form.retry_seconds:
            helper = _T("Try again in {seconds}s").format(seconds=ceil(form.retry_seconds))
        submit_label = _T("Sending feedback..." if form.busy else "Submit")
        send_icon = material_icon("mail_send")
        scope = "compose:" + form.kind
        attach = self._attachment_editor.attach_action(scope, form.attachments, enabled=not compose_locked)
        footer_height = controls.composer_send_row_height(submit_label, helper, width, icon=send_icon,
                                                          unit=unit, attach=attach)
        width, available = imgui.get_content_region_avail()
        # The category, tool and editor rows scroll together on short hosts;
        # the send row stays outside that child and always reachable.
        shown = imgui.begin_child("##MailComposeFields", (width, max(1., available - footer_height - 8 * unit)),
                                 imgui.ChildFlags.NONE, imgui.WindowFlags.NO_BACKGROUND)
        try:
            if shown:
                self._draw_feedback_compose_fields(unit)
        finally:
            imgui.end_child()
        clicks = controls.composer_send_row("##Inbox:compose:send", submit_label, helper, width,
                                            icon=send_icon, unit=unit,
                                            enabled=form.can_submit and not self.feedback_polish.busy,
                                            attach=attach)
        self.control_rects["compose:send"] = controls.regions["##Inbox:compose:send"]
        self.control_rects[attach.identity] = controls.regions[attach.identity]
        if clicks.attach:
            self._queue("feedback:files:add", scope)
        if clicks.send:
            self._queue("feedback:submit")

    def _choose_feedback_kind(self, selected: str) -> None:
        form = self.feedback.form
        self._cancel_feedback_polish()
        self._compose_drafts[form.kind] = form.content
        self._compose_file_drafts[form.kind] = form.attachments
        previous_kind = form.kind
        form.choose(selected)
        form.attachments = self._compose_file_drafts.get(selected, ())
        if previous_kind == "ISSUE" and selected != "ISSUE":
            self._clear_feedback_diagnostics()
        next_content = self._compose_drafts.get(selected, "")
        if form.content != next_content:
            self.feedback.edit_compose(next_content)
        self._polish_status = ""

    def _draw_feedback_compose_fields(self, unit: float) -> None:
        form = self.feedback.form
        width = imgui.get_content_region_avail()[0]
        controls = self._controls()
        compose_locked = form.busy or self.feedback_polish.busy
        categories = tuple(MailChoice(kind, _T(_FEEDBACK_KINDS[kind]),
                                      icon=material_icon(_CATEGORY_ICONS[kind]))
                           for kind in _COMPOSER_KINDS)
        selected = controls.segments("##InboxCategories", categories, form.kind, width,
                                     unit=unit, enabled=not compose_locked)
        for category in categories:
            self.control_rects["compose:kind:" + category.key] = controls.regions[category.key]
        if selected:
            self._choose_feedback_kind(selected)
        self._compose_drafts.setdefault(form.kind, form.content)
        if not self.app.state.logged_in:
            self._text(_T("Sign in to send feedback"), unit, size=12, muted=True)
            label = _T("Open account center")
            if self._button("compose:login", label, min(width, self._button_width(label, unit)),
                            controls.button_height(unit=unit), unit):
                self.app.settings_panel.open_unified("account")
        issue = form.kind == "ISSUE"
        tools = (MailChoice("##Inbox:compose:diagnostics",
                            _T("Recollect current state" if self._feedback_diagnostics.available
                               else "Collect current state"),
                            icon=material_icon("mail_bug")),) if issue else ()
        tools += (MailChoice("##Inbox:compose:polish", _T(_POLISH_LABELS[form.kind]),
                             icon=material_icon("mail_other")),)
        report_toggle = (MailToggle("Inbox:compose:error_report", _T("Send error report"),
                                    self._send_error_report) if issue else None)
        tool_clicks = controls.composer_tool_row("##Inbox:compose:tools", tools, width, unit=unit,
                                                 toggle=report_toggle, enabled=not compose_locked)
        self.control_rects["compose:polish"] = controls.regions["##Inbox:compose:polish"]
        if issue:
            self.control_rects["compose:diagnostics"] = controls.regions["##Inbox:compose:diagnostics"]
            self.control_rects["compose:error_report"] = controls.regions["Inbox:compose:error_report"]
        if tool_clicks.toggle:
            self._send_error_report = not self._send_error_report
        if tool_clicks.tool == "##Inbox:compose:diagnostics":
            self._collect_feedback_diagnostics()
        if tool_clicks.tool == "##Inbox:compose:polish":
            request_args = [form.kind, form.content]
            if issue and self._feedback_diagnostics.available:
                request_args.append(self._feedback_diagnostics)
            if self.feedback_polish.request(*request_args):
                self._polish_status = "AI is organizing..."
            else:
                self._polish_status = self.feedback_polish.error
        self._draw_feedback_diagnostics(unit)
        # The editor fills what the rows below it leave, measured last frame.
        editor_height = max(120 * unit, imgui.get_content_region_avail()[1] - self._compose_tail_height)
        imgui.begin_disabled(compose_locked)
        scope = push_text_input()
        try:
            flags = imgui.InputTextFlags.WORD_WRAP
            if self._attachment_editor.capture_paste("compose:" + form.kind, "##MailFeedbackContent",
                                                      enabled=not compose_locked):
                flags |= imgui.InputTextFlags.READ_ONLY
            changed, content = self._compose_input.draw(self.app, form.content, (-1., editor_height), flags)
            self._record("compose:content")
            if not content and not self.app.ime_preedit_text(imgui.get_id("##MailFeedbackContent")):
                padding = imgui.get_style().frame_padding
                editor_min = imgui.get_item_rect_min()
                imgui.get_window_draw_list().add_text(
                    (editor_min[0] + padding[0], editor_min[1] + padding[1]),
                    imgui.get_color_u32(mail_colors().muted), _T(_COMPOSE_HINTS[form.kind]))
            self._compose_input.finish(self.app)
        finally:
            scope.pop()
            imgui.end_disabled()
        if changed:
            self.feedback.edit_compose(content)
            self._compose_drafts[form.kind] = content
            self._polish_status = ""
        tail_top = imgui.get_cursor_pos_y()
        self._draw_attachment_draft("compose:" + form.kind, form.attachments, unit, enabled=not compose_locked)
        preflight = preflight_feedback(form.kind, form.content)
        status = "AI is organizing..." if self.feedback_polish.busy else self._polish_status
        if not status:
            status = _feedback_preflight_status(preflight)
        controls.composer_status_row(_T(status), f"{form.length} / {MAX_FEEDBACK_LENGTH}", width,
                                     unit=unit, success=bool(self._polish_status and
                                                             not self.feedback_polish.busy and
                                                             not form.failed and
                                                             not preflight.has_missing_fields))
        self._compose_tail_height = imgui.get_cursor_pos_y() - tail_top

    def _draw_feedback_conversation(self, unit: float) -> None:
        snapshot = self.feedback.snapshot
        tickets = self.feedback.tickets
        detail = snapshot.detail
        error = snapshot.error_map.get("detail", "")
        if detail is None or detail.ticket.id != self._selected_feedback:
            self._text(_T(error or ("Loading ticket..." if tickets.busy("detail") else
                                   "Ticket details are unavailable")), unit, muted=True)
            label = _T("Refresh")
            if self._button("feedback:retry", label, min(imgui.get_content_region_avail()[0],
                            self._button_width(label, unit)), self._controls().button_height(unit=unit), unit,
                            enabled=not tickets.busy("detail") and tickets.retry_seconds("detail") == 0):
                self._queue("feedback:select", str(self._selected_feedback))
            return
        entry = next((item for item in snapshot.entries if item.ticket.id == self._selected_feedback), None)
        if entry is None:
            return
        ticket = detail.ticket
        height = self._controls().button_height(unit=unit)
        width = imgui.get_content_region_avail()[0]
        gap = 6 * unit
        labels = (_T("Mark read" if entry.unread else "Mark unread"),
                  _T("Restore mail" if entry.archived else "Archive"))
        action_width = height
        origin = tuple(imgui.get_cursor_screen_pos())
        text_width = max(1., width - 2 * action_width - 2 * gap)
        fonts = self.app.font_manager
        imgui.push_font(fonts.bold_font, 16 * unit * fonts.font_scale)
        try:
            title_height = imgui.get_font_size() + 2 * unit
            title_end = origin[0] + text_width, origin[1] + title_height
            clipped = draw_ellipsized_text(imgui.get_window_draw_list(), origin, title_end,
                                          _feedback_subject(ticket.content), mail_colors().text, (0., .5))
        finally:
            imgui.pop_font()
        if clipped and mouse_hovering_rect(origin, title_end):
            request_item_tooltip(_feedback_subject(ticket.content))
        imgui.push_font(fonts.medium_font, 11 * unit * fonts.font_scale)
        try:
            metadata_height = imgui.get_font_size() + 2 * unit
            metadata_origin = origin[0], origin[1] + title_height
            metadata_end = origin[0] + text_width, metadata_origin[1] + metadata_height
            metadata = (_T(_FEEDBACK_STATES.get(ticket.handle_state, ticket.handle_state)) +
                        f" · #{ticket.id} · " + _T(_FEEDBACK_KINDS.get(ticket.kind, ticket.kind)))
            draw_ellipsized_text(imgui.get_window_draw_list(), metadata_origin, metadata_end,
                                metadata, mail_colors().muted, (0., .5))
        finally:
            imgui.pop_font()
        header_end = origin[1] + max(title_height + metadata_height, action_width) + _MAIL_GAP * unit
        imgui.set_cursor_screen_pos((origin[0] + width - 2 * action_width - gap, origin[1]))
        rendered_admin_ids = tuple(message.id for message in detail.messages if message.author_kind.upper() == "ADMIN")
        controls = self._controls()
        if controls.button("##FeedbackRead", "", (action_width, action_width), unit=unit,
                           icon=material_icon("mail_read" if entry.unread else "mail_unread")):
            self._queue("feedback:read", str(ticket.id), entry.unread, rendered_admin_ids)
            self._feedback_ack = (ticket.id, rendered_admin_ids)
            self._feedback_manual_unread = 0 if entry.unread else ticket.id
        self._record("feedback:read")
        if imgui.is_item_hovered():
            request_item_tooltip(labels[0])
        imgui.same_line(spacing=gap)
        archived = controls.button("##FeedbackArchive", "", (action_width, action_width), unit=unit,
                                   icon=material_icon("mail_unarchive" if entry.archived else "mail_archived"))
        self._record("feedback:archive")
        if imgui.is_item_hovered():
            request_item_tooltip(labels[1])
        if archived:
            self._queue("feedback:archive", str(ticket.id), not entry.archived)
            self._selected_feedback = 0
            self._feedback_retained_unread = 0
            self._detail = False
            return
        imgui.set_cursor_screen_pos((origin[0], header_end))
        if error:
            self._text(_T(error), unit, size=12, muted=True)
        # Every block owns a fixed slot measured from the footer, so the
        # thread's scroll state (and its floating jump pill) never moves the
        # reply box. One gap separates all blocks; the caption hugs its input.
        gap = _MAIL_GAP * unit
        top = imgui.get_cursor_screen_pos()[1]
        available = imgui.get_content_region_avail()[1]
        footer_y = top + available - height
        imgui.push_font(fonts.medium_font, 12 * unit * fonts.font_scale)
        try:
            label_height = imgui.get_font_size()
        finally:
            imgui.pop_font()
        content_height = max(1., available - height - label_height - 4 * unit - 2 * gap)
        file_height = min(112 * unit, content_height * .55) if tickets.reply_files else 0.
        remaining = max(1., content_height - (file_height + gap if file_height else 0.))
        editor_height = min(90 * unit, max(1., remaining * .35))
        thread_height = max(1., remaining - editor_height)
        label_y = top + thread_height + gap
        editor_y = label_y + label_height + 4 * unit
        messages = (MailThreadMessage("original", _T("You"), ticket.create_time[:16].replace("T", " "),
                                      ticket.content, own=True,
                                      attachments=self._attachment_views(detail.attachments)),) + tuple(
            MailThreadMessage(str(message.id), _T(_FEEDBACK_AUTHORS.get(message.author_kind, message.author_kind)),
                              message.create_time[:16].replace("T", " "), message.content,
                              own=message.author_kind == "USER",
                              attachments=self._attachment_views(message.attachments)) for message in detail.messages)
        spec = MailThreadSpec("", "", "", messages)
        renderer = self._conversation
        renderer.font = self.app.font_manager.medium_font
        renderer.strong_font = self.app.font_manager.bold_font
        renderer.font_scale = self.app.font_manager.font_scale
        renderer.controls = self._controls()
        renderer.draw("##MailConversation:" + str(ticket.id), spec, (width, thread_height),
                      unit=unit, reset_scroll=self._reset_scroll)
        self.control_rects.update(renderer.attachment_regions)
        if renderer.hovered is not None:
            draw_media_hover(self.app, renderer.hovered.media, anchor=HoverRect(renderer.hovered.lo, renderer.hovered.hi))
        if renderer.latest_region is not None:
            self.control_rects["feedback:latest"] = renderer.latest_region
        for action in renderer.attachment_actions:
            self._queue("feedback:file:" + action.kind, action.key)
        self._reset_scroll = False
        visible_admin_ids = tuple(identity for identity in rendered_admin_ids
                                  if str(identity) in renderer.visible_message_keys)
        ack = ticket.id, visible_admin_ids
        if visible_admin_ids and self._feedback_ack != ack and self._feedback_manual_unread != ticket.id:
            self._feedback_ack = ack
            self._queue("feedback:read", str(ticket.id), True, visible_admin_ids)
        imgui.set_cursor_screen_pos((origin[0], label_y))
        self._text(_T("Reply to InfHeartOS Support"), unit, size=12, muted=True)
        imgui.set_cursor_screen_pos((origin[0], editor_y))
        imgui.begin_disabled(tickets.busy("reply"))
        scope = push_text_input()
        try:
            flags = imgui.InputTextFlags.WORD_WRAP
            if self._attachment_editor.capture_paste("reply:" + str(ticket.id), "##MailFeedbackReply",
                                                      enabled=not tickets.busy("reply")):
                flags |= imgui.InputTextFlags.READ_ONLY
            changed, content = self._reply_input.draw(self.app, tickets.reply_content, (-1., editor_height), flags)
            self._record("reply:content")
            self._reply_input.finish(self.app)
        finally:
            scope.pop()
            imgui.end_disabled()
        if changed:
            self.feedback.edit_reply(content)
        if file_height:
            imgui.set_cursor_screen_pos((origin[0], editor_y + editor_height + gap))
        self._draw_attachment_draft("reply:" + str(ticket.id), tickets.reply_files, unit,
                                    enabled=not tickets.busy("reply"), height=file_height)
        status = tickets.errors.get("reply", "") or tickets.reply_message
        if tickets.busy("reply"):
            status = tickets.reply_message or "Sending reply..."
        remaining = tickets.retry_seconds("reply")
        status = _T("Try again in {seconds}s").format(seconds=ceil(remaining)) if remaining else _T(status)
        length = len(tickets.reply_content.strip())
        imgui.set_cursor_screen_pos((origin[0], footer_y))
        reply_scope = "reply:" + str(ticket.id)
        attach = self._attachment_editor.attach_action(reply_scope, tickets.reply_files,
                                                       enabled=not tickets.busy("reply"))
        clicks = self._draw_send_footer("reply:send", _T("Send reply"), length, status, tickets.can_reply, unit,
                                        failed=bool(tickets.errors.get("reply")) or length > MAX_FEEDBACK_LENGTH,
                                        attach=attach)
        if clicks.attach:
            self._queue("feedback:files:add", reply_scope)
        if clicks.send:
            self._queue("feedback:reply")

    def _draw_attachment_draft(self, scope: str, files: tuple[FeedbackSelectedFile, ...], unit: float, *,
                                enabled: bool, height: float | None = None) -> None:
        renderer = self._conversation
        renderer.font, renderer.strong_font = self.app.font_manager.medium_font, self.app.font_manager.bold_font
        renderer.font_scale = self.app.font_manager.font_scale
        renderer.controls = self._controls()
        removals = self._attachment_editor.draw(scope, files, renderer.controls,
                                                unit=unit, enabled=enabled, height=height)
        self.control_rects.update(self._attachment_editor.regions)
        for identity in removals:
            self._queue("feedback:files:remove:" + scope, identity)

    def _attachment_views(self, attachments: tuple[FeedbackAttachment, ...]) -> tuple[MailAttachment, ...]:
        """Images get an inline thumbnail from the owner's preview cache; every file can be downloaded."""
        reader = self.attachment_reader
        owner = self.feedback.owner_key
        views: list[MailAttachment] = []
        for item in attachments:
            image = reader.image(item, owner)
            pending = item.previewable and image is None and reader.image_loading(item.id)
            status = _T(reader.status.get(item.id, ""))
            if pending:
                status = status or _T("Loading preview...")
            elif item.previewable and image is None and reader.image_failed(item.id):
                status = status or _T("Preview unavailable for this file")
            views.append(MailAttachment(
                item.id, item.file_name, item.size_label, save_label=_T("Download"), status=status,
                busy=reader.busy(item.id) or reader.retry_seconds(item.id) > 0,
                media=media_from_path(str(image), title=item.file_name) if image is not None else None,
                preview_pending=pending))
        return tuple(views)

    def _download_attachment(self, identity: str) -> None:
        detail = self.feedback.snapshot.detail
        if detail is None or detail.ticket.id != self._selected_feedback:
            return
        attachments = detail.attachments + tuple(item for message in detail.messages for item in message.attachments)
        attachment = next((item for item in attachments if item.id == identity), None)
        if attachment is None:
            return
        owner = (self.feedback.owner_key, self.app.state._session_revision,
                 self.app.state.base_url, self._selected_feedback)

        def selected(path: Path) -> None:
            if owner == (self.feedback.owner_key, self.app.state._session_revision,
                         self.app.state.base_url, self._selected_feedback):
                self.attachment_reader.start(attachment, path)

        self._file_dialogs.save(attachment.file_name, selected)

    def _draw_send_footer(self, key: str, label: str, length: int, status: str,
                          enabled: bool, unit: float, *, failed: bool = False,
                          attach: MailAttach | None = None) -> MailSendClicks:
        width = imgui.get_content_region_avail()[0]
        controls = self._controls()
        height = controls.button_height(unit=unit)
        icon = material_icon("mail_send")
        button_width = min(width * .6, max(100 * unit, controls.button_width(label, unit=unit, icon=icon)))
        actions_width = button_width + controls.attach_span(attach, unit=unit)
        origin = tuple(imgui.get_cursor_screen_pos())
        end = origin[0] + max(1., width - actions_width - 8 * unit), origin[1] + height
        message = f"{length} / {MAX_FEEDBACK_LENGTH}" + (" · " + status if status else "")
        color = get_theme().palette.danger if failed else mail_colors().muted
        clipped = draw_ellipsized_text(imgui.get_window_draw_list(), origin, end, message, color)
        if clipped and mouse_hovering_rect(origin, end):
            request_item_tooltip(message)
        imgui.dummy((max(1., end[0] - origin[0]), height))
        imgui.same_line(spacing=8 * unit)
        clicks = controls.send_actions("##Inbox:" + key, label, button_width, icon=icon, unit=unit,
                                       enabled=enabled, attach=attach)
        self._record(key)
        if attach is not None:
            self.control_rects[attach.identity] = controls.regions[attach.identity]
        return clicks

    def _draw_reader(self, size: tuple[float, float], unit: float, *, narrow: bool = False) -> None:
        origin = tuple(imgui.get_cursor_screen_pos())
        colors = mail_colors()
        draw_settings_surface(imgui.get_window_draw_list(), origin,
                              (origin[0] + size[0], origin[1] + size[1]),
                              radius=10 * unit, fill=colors.panel, edge=colors.border, thickness=unit)
        fonts = self.app.font_manager
        padding = 12 * unit
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (padding, padding))
        shown = imgui.begin_child("##InboxReader", size, imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                                 imgui.WindowFlags.NO_BACKGROUND)
        try:
            if not shown:
                return
            if self._reset_scroll:
                imgui.set_scroll_y(0)
                self._reset_scroll = False
            message = next((row for row in self.service.snapshot.messages if row.message_id == self._selected), None)
            if message is None:
                self._text(_T("Choose a message to read. Opening the mailbox keeps unread mail unread."), unit, muted=True)
                return
            if narrow:
                if self._button("back", _T("Back to mail"), min(imgui.get_content_region_avail()[0],
                                self._button_width(_T("Back to mail"), unit)), self._controls().button_height(unit=unit), unit):
                    self._detail = False
            # Draw the title block behind its measured, wrapped content.
            header_start = tuple(imgui.get_cursor_screen_pos())
            width = imgui.get_content_region_avail()[0]
            imgui.push_font(fonts.bold_font, 16 * unit * fonts.font_scale)
            try:
                title_height = imgui.calc_text_size(_T(message.title), wrap_width=max(1., width - 24 * unit))[1]
            finally:
                imgui.pop_font()
            meta = _T(_KINDS.get(message.kind, "Mail")) + " · InfHeartOS · " + self._dates.get(message.message_id, "")
            imgui.push_font(fonts.medium_font, 11 * unit * fonts.font_scale)
            try:
                meta_height = imgui.calc_text_size(meta, wrap_width=max(1., width - 24 * unit))[1]
            finally:
                imgui.pop_font()
            header_height = title_height + meta_height + 32 * unit
            draw_settings_surface(imgui.get_window_draw_list(), header_start,
                                  (header_start[0] + width, header_start[1] + header_height),
                                  radius=8 * unit, fill=colors.card, thickness=0.)
            imgui.set_cursor_screen_pos((header_start[0] + 12 * unit, header_start[1] + 12 * unit))
            imgui.push_text_wrap_pos(imgui.get_cursor_pos()[0] + max(1., width - 24 * unit))
            try:
                self._text(_T(message.title), unit, size=16, strong=True)
                imgui.set_cursor_screen_pos((header_start[0] + 12 * unit, imgui.get_cursor_screen_pos()[1]))
                self._text(meta, unit, size=11, muted=True)
            finally:
                imgui.pop_text_wrap_pos()
            imgui.set_cursor_screen_pos((header_start[0], header_start[1] + header_height + 12 * unit))
            for paragraph in _T(message.body).split("\n\n"):
                self._text(paragraph, unit)
                imgui.dummy((0., 5 * unit))
            # Keep short letters' actions at the bottom; long letters scroll naturally.
            actions: list[tuple[str, str]] = []
            if message.action_target:
                actions.append(("action", _T(message.action_label)))
            actions.extend((("read", _T("Mark unread" if message.read else "Mark read")),
                            ("archive", _T("Restore mail" if message.archived else "Archive"))))
            visible_bottom_y = imgui.get_scroll_y() + imgui.get_window_size()[1] - padding
            self._draw_reader_actions(message, actions, width,
                                      visible_bottom_y, unit)
        finally:
            imgui.end_child()
            imgui.pop_style_var()

    def _draw_reader_actions(self, message: InboxMessage, actions: list[tuple[str, str]],
                             width: float, visible_bottom_y: float, unit: float) -> None:
        padding, gap = 8 * unit, 6 * unit
        available = max(1., width - 2 * padding)
        height = self._controls().button_height(unit=unit)
        placements: list[tuple[str, str, float, float, float]] = []
        x, y = 0., 0.
        for key, label in actions:
            button_width = min(available, self._button_width(label, unit))
            if x and x + button_width > available:
                x, y = 0., y + height + gap
            placements.append((key, label, x, y, button_width))
            x += button_width + gap
        block_height = y + height + 2 * padding
        cursor_x, cursor_y = imgui.get_cursor_pos()
        start_y = max(cursor_y + 6 * unit, visible_bottom_y - block_height)
        imgui.set_cursor_pos((cursor_x, start_y))
        start = tuple(imgui.get_cursor_screen_pos())
        draw_settings_surface(imgui.get_window_draw_list(), start,
                              (start[0] + width, start[1] + block_height), radius=8 * unit,
                              fill=mail_colors().card, thickness=0.)
        for key, label, x, y, button_width in placements:
            imgui.set_cursor_screen_pos((start[0] + padding + x, start[1] + padding + y))
            if not self._button(key, label, button_width, height, unit, primary=key == "action"):
                continue
            if key == "action":
                self._navigate(message.action_target)
            elif key == "read":
                self._queue("read", message.message_id, not message.read)
            else:
                self._queue("archive", message.message_id, not message.archived)
                self._selected = ""
                self._retained_unread = ""
                self._detail = False
        imgui.set_cursor_pos((cursor_x, start_y + block_height))
        imgui.dummy((width, 0.))

    def _navigate(self, target: str) -> None:
        if target.startswith("settings:"):
            category = target.partition(":")[2]
            self.app.settings_panel.open_unified(category)
        elif target == "history":
            self.app.settings_panel.open_unified("history")
        elif target == "cards":
            self.app.card_workspace.open_library()

    def _draw_toast(self) -> None:
        if not self.toast_visible:
            self.app.overlay_manager.invalidate_owner(_OWNER + ":toast")
            return
        unit = ui_unit(self.app.screen_scale)
        safe = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, self.app.screen_scale)
        controls = self._controls()
        label = _T("New feedback reply · View conversation") if self._toast_ticket_id else _T("New mail · Open mailbox")
        padding = 8 * unit
        icon = material_icon("mail_all")
        width = min(max(300 * unit, controls.button_width(label, unit=unit, icon=icon) + 2 * padding), safe.width)
        height = min(controls.button_height(unit=unit) + 2 * padding, safe.height)
        imgui.set_next_window_pos((safe.x_max - width, safe.y_max - height), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (padding, padding))
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_SAVED_SETTINGS |
                 imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_FOCUS_ON_APPEARING |
                 imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        try:
            shown = imgui.begin("###InfHeartOSMailToast", False, flags)[0]
            try:
                self.app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner=_OWNER + ":toast")
                if shown:
                    available = imgui.get_content_region_avail()
                    if controls.button("##InboxToastOpen", label, (max(1., available[0]), max(1., available[1])),
                                       unit=unit, kind="send", icon=icon):
                        ticket_id = self._toast_ticket_id
                        self.request_open()
                        if ticket_id:
                            self._set_source("feedback")
                            self._filter = "all"
                            entry = next((row for row in self.feedback.snapshot.entries if row.ticket.id == ticket_id), None)
                            if entry is not None:
                                self._select_feedback(entry)
                    self._record("toast:open")
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var()
            scope.pop()
