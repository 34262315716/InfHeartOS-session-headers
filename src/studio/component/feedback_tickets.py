"""Account-owned ticket browsing and replies; workers publish through the main-thread timer."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from threading import Thread
from time import monotonic
from typing import Literal, TYPE_CHECKING

import requests

from ..account.feedback import (
    FEEDBACK_PAGE_MAX, MAX_FEEDBACK_LENGTH, FeedbackTicketDetail, FeedbackTicketPage,
    fetch_feedback_ticket, list_feedback_tickets, reply_feedback_ticket,
)
from ..account.feedback_attachment_upload import FeedbackAttachmentError, FeedbackSelectedFile, upload_feedback_files
from ..core.exception import AuthFailedException, RateLimitedException, StudioException, ToeknExpiredException
from ...logger import logger
from ...timer import Timer

if TYPE_CHECKING:
    from ..account.core import Account
    from ..account.credential import Credential

Action = Literal["list", "detail", "reply"]
TicketResult = FeedbackTicketPage | FeedbackTicketDetail | None


@dataclass(frozen=True)
class _Request:
    action: Action
    origin: str
    credential: Credential = field(repr=False)
    revision: int
    serial: int
    ticket_id: int = 0
    page: int = 1
    content: str = ""
    files: tuple[FeedbackSelectedFile, ...] = ()


def _failure_message(error: Exception, action: Action) -> str:
    if isinstance(error, (AuthFailedException, ToeknExpiredException)):
        return "Sign in to view feedback"
    if isinstance(error, RateLimitedException):
        return "Too many requests; please try again shortly"
    if isinstance(error, requests.Timeout):
        return ("Reply request timed out; check the ticket before sending again"
                if action == "reply" else "Feedback request timed out")
    if isinstance(error, requests.RequestException):
        return "Network connection failed"
    if isinstance(error, StudioException):
        return str(error) or "Feedback request failed"
    if isinstance(error, FeedbackAttachmentError):
        return str(error)
    return "Feedback request failed"


class FeedbackTickets:
    """Separate generations prevent old pages or details from overwriting new selections."""

    def __init__(self, account: Account, *, clock: Callable[[], float] = monotonic) -> None:
        self.account = account
        self._clock = clock
        self._owner = (account._session_revision, account.base_url)
        self._active = True
        self._serials: dict[Action, int] = {"list": 0, "detail": 0, "reply": 0}
        self._busy: set[Action] = set()
        self._retry_at: dict[Action, float] = {}
        self.threads: dict[Action, Thread] = {}
        self.page: FeedbackTicketPage | None = None
        self.requested_page = 1
        self.selected_id = 0
        self.detail: FeedbackTicketDetail | None = None
        self.reply_drafts: dict[int, str] = {}
        self.reply_attachments: dict[int, tuple[FeedbackSelectedFile, ...]] = {}
        self.errors: dict[Action, str] = {}
        self.reply_message = ""

    def sync_session(self) -> bool:
        with self.account._session_lock:
            owner = (self.account._session_revision, self.account.base_url)
        if owner == self._owner:
            return False
        self._owner = owner
        for action in self._serials:
            self._serials[action] += 1
        self._busy.clear()
        self._retry_at.clear()
        self.page = None
        self.requested_page = 1
        self.selected_id = 0
        self.detail = None
        self.reply_drafts.clear()
        self.reply_attachments.clear()
        self.errors.clear()
        self.reply_message = ""
        return True

    def shutdown(self) -> None:
        self._active = False
        self._busy.clear()

    def busy(self, action: Action) -> bool:
        return action in self._busy

    def retry_seconds(self, action: Action) -> float:
        return max(0.0, self._retry_at.get(action, 0.0) - self._clock())

    @property
    def total_pages(self) -> int:
        return min(FEEDBACK_PAGE_MAX, max(1, (self.page.total + self.page.page_size - 1) // self.page.page_size)) if self.page else 1

    @property
    def reply_content(self) -> str:
        return self.reply_drafts.get(self.selected_id, "")

    def edit_reply(self, content: str) -> None:
        if self.selected_id:
            self.reply_drafts[self.selected_id] = content
            self.errors.pop("reply", None)
            self.reply_message = ""

    @property
    def can_reply(self) -> bool:
        return (self._active and self.detail is not None and self.detail.ticket.id == self.selected_id
                and not self.busy("reply") and not self.busy("detail") and self.retry_seconds("reply") == 0
                and len(self.reply_content.strip()) <= MAX_FEEDBACK_LENGTH
                and bool(self.reply_content.strip() or self.reply_files)
                and self.account.is_logged_in())

    @property
    def reply_files(self) -> tuple[FeedbackSelectedFile, ...]:
        return self.reply_attachments.get(self.selected_id, ())

    def refresh(self, page: int | None = None) -> bool:
        self.sync_session()
        number = page if page is not None else (self.page.page if self.page else self.requested_page)
        self.requested_page = max(1, min(FEEDBACK_PAGE_MAX, number))
        return self._start("list", page=self.requested_page)

    def select(self, ticket_id: int) -> bool:
        self.sync_session()
        self.selected_id = ticket_id
        self.detail = None
        self.reply_message = ""
        self.errors.pop("reply", None)
        if not ticket_id:
            self._serials["detail"] += 1
            self._busy.discard("detail")
            self.errors.pop("detail", None)
            return False
        return self._start("detail", ticket_id=ticket_id)

    def refresh_detail(self) -> bool:
        self.sync_session()
        return bool(self.selected_id) and self._start("detail", ticket_id=self.selected_id)

    def send_reply(self) -> bool:
        self.sync_session()
        if not self.can_reply:
            return False
        return self._start("reply", ticket_id=self.selected_id, content=self.reply_content.strip())

    def _start(self, action: Action, *, ticket_id: int = 0, page: int = 1, content: str = "") -> bool:
        if not self._active or self.retry_seconds(action) > 0 or (action == "reply" and self.busy(action)):
            return False
        with self.account._session_lock:
            revision = self.account._session_revision
            credential = self.account.backend_credential
            origin = self.account.base_url
        if not credential:
            self.errors[action] = "Sign in to view feedback"
            return False
        self._serials[action] += 1
        request = _Request(action, origin, credential, revision, self._serials[action],
                           ticket_id, page, content, self.reply_files if action == "reply" else ())
        self._busy.add(action)
        self.errors.pop(action, None)
        thread = Thread(target=self._send, args=(request,), name="InfHeartOS-ticket-" + action, daemon=True)
        self.threads[action] = thread
        thread.start()
        return True

    def _send(self, request: _Request) -> None:
        result: TicketResult = None
        error: Exception | None = None
        try:
            if request.action == "list":
                result = list_feedback_tickets(request.origin, request.credential, request.page)
            elif request.action == "detail":
                result = fetch_feedback_ticket(request.origin, request.credential, request.ticket_id)
            else:
                def cancelled() -> bool:
                    return (not self._active or self.account._session_revision != request.revision
                            or self._serials["reply"] != request.serial)

                def progress(done: int, total: int) -> None:
                    Timer.put(lambda: self._upload_progress(request, done, total))

                identities = upload_feedback_files(request.origin, request.credential, request.files,
                                                    feedback_id=request.ticket_id,
                                                    progress=progress, cancelled=cancelled)
                if cancelled():
                    raise FeedbackAttachmentError("Attachment upload cancelled")
                if identities:
                    result = reply_feedback_ticket(request.origin, request.credential, request.ticket_id,
                                                   request.content, attachment_ids=identities)
                else:
                    result = reply_feedback_ticket(request.origin, request.credential, request.ticket_id, request.content)
        except Exception as exc:
            error = exc
        Timer.put(lambda: self._finish(request, result, error))

    def _upload_progress(self, request: _Request, done: int, total: int) -> None:
        if (self._active and self.busy("reply") and self._serials["reply"] == request.serial
                and (request.revision, request.origin) == self._owner and request.ticket_id == self.selected_id):
            self.reply_message = "Uploading attachments..." if done < total else "Sending reply..."

    def _finish(self, request: _Request, result: TicketResult, error: Exception | None) -> None:
        if not self._active:
            return
        self.sync_session()
        if not self._active or request.serial != self._serials[request.action] or (request.revision, request.origin) != self._owner:
            return
        self._busy.discard(request.action)
        if error is not None:
            logger.warning("Ticket %s failed (%s)", request.action, type(error).__name__)
            self.errors[request.action] = _failure_message(error, request.action)
            if isinstance(error, RateLimitedException):
                self._retry_at[request.action] = self._clock() + (error.retry_after if error.retry_after is not None else 5.0)
            if isinstance(error, (AuthFailedException, ToeknExpiredException)):
                self.account.on_session_rejected(error)
            return
        if request.action == "list" and isinstance(result, FeedbackTicketPage):
            self.page = result
        elif isinstance(result, FeedbackTicketDetail) and result.ticket.id == request.ticket_id:
            if request.ticket_id == self.selected_id:
                if request.action == "reply":
                    # The successful write supersedes reads started while it
                    # was in flight, including reopening this same ticket.
                    self._serials["detail"] += 1
                    self._busy.discard("detail")
                    self.errors.pop("detail", None)
                self.detail = result
            if request.action == "reply":
                self.reply_drafts.pop(request.ticket_id, None)
                if self.reply_attachments.get(request.ticket_id, ()) == request.files:
                    self.reply_attachments.pop(request.ticket_id, None)
                if request.ticket_id == self.selected_id:
                    self.reply_message = "Reply sent"
                if self.page is not None:
                    self.page = replace(self.page, tickets=tuple(
                        result.ticket if row.id == request.ticket_id else row for row in self.page.tickets))
        else:
            self.errors[request.action] = "Feedback reply is malformed"
