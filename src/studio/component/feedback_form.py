"""Feedback draft state and its single background submission, bound to the sending session."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from threading import Thread
from time import monotonic
from typing import TYPE_CHECKING

import requests

from ...logger import logger
from ...timer import Timer
from ..account.feedback import (
    FEEDBACK_KINDS,
    MAX_FEEDBACK_LENGTH,
    FeedbackDraft,
    FeedbackSubmission,
    submit_feedback,
)
from ..account.feedback_attachment_upload import FeedbackAttachmentError, FeedbackSelectedFile, upload_feedback_files
from ..core.exception import (
    AuthFailedException,
    RateLimitedException,
    StudioException,
    ToeknExpiredException,
)
from .feedback_diagnostics import FeedbackDiagnostics, format_diagnostics_block

if TYPE_CHECKING:
    from ..account.core import Account
    from ..account.credential import Credential

_SESSION_ERRORS = (AuthFailedException, ToeknExpiredException)


@dataclass(frozen=True)
class _Submission:
    origin: str
    credential: Credential = field(repr=False)
    draft: FeedbackDraft
    revision: int
    serial: int
    files: tuple[FeedbackSelectedFile, ...] = ()


def _failure_message(error: Exception) -> str:
    """A UI msgid for ``error``; request details never reach the user."""
    if isinstance(error, _SESSION_ERRORS):
        return "Sign in to send feedback"
    if isinstance(error, requests.Timeout):
        return "Feedback request timed out; it may not have been received"
    if isinstance(error, requests.ConnectionError):
        return "Network connection failed"
    if isinstance(error, RateLimitedException):
        return "Too many requests; please try again shortly"
    if isinstance(error, StudioException):
        return str(error) or "Feedback submission failed"
    if isinstance(error, FeedbackAttachmentError):
        return str(error)
    return "Feedback submission failed"


class FeedbackForm:
    """Main-thread state; the worker only sends a frozen request and queues its outcome."""

    def __init__(self, account: Account, *, clock: Callable[[], float] = monotonic) -> None:
        self.account = account
        self.kind = FEEDBACK_KINDS[0]
        self.content = ""
        self.attachments: tuple[FeedbackSelectedFile, ...] = ()
        self.busy = False
        self.message = ""
        self.failed = False
        self.thread: Thread | None = None
        self._active = True
        self._clock = clock
        self._retry_at = 0.0
        self._serial = 0
        self._owner = (account._session_revision, account.base_url)
        self.submission: FeedbackSubmission | None = None
        self.submission_count = 0
        self.diagnostics = FeedbackDiagnostics()

    def sync_session(self) -> bool:
        """Drop account-owned drafts and invalidate workers before another account draws."""
        with self.account._session_lock:
            owner = (self.account._session_revision, self.account.base_url)
        if owner == self._owner:
            return False
        self._owner = owner
        self._serial += 1
        self.content = ""
        self.attachments = ()
        self.busy = False
        self.submission = None
        self.diagnostics = FeedbackDiagnostics()
        self._retry_at = 0.0
        self._show("", failed=False)
        return True

    @property
    def retry_seconds(self) -> float:
        return max(0.0, self._retry_at - self._clock())

    @property
    def length(self) -> int:
        return len(self.content.strip())

    @property
    def over_limit(self) -> bool:
        return self.length > MAX_FEEDBACK_LENGTH

    @property
    def can_submit(self) -> bool:
        return (self._active and not self.busy and self.retry_seconds == 0
                and 0 < self.length <= MAX_FEEDBACK_LENGTH and self.account.is_logged_in())

    def edit(self, content: str) -> None:
        self.content = content
        if not self.busy:
            self._show("", failed=False)

    def choose(self, kind: str) -> None:
        if kind in FEEDBACK_KINDS:
            self.kind = kind
            # Runtime facts describe an incident only.  Never let a summary
            # captured for a problem report leak into a suggestion/share
            # draft when the user switches categories.
            if kind != "ISSUE":
                self.clear_diagnostics()

    def set_diagnostics(self, diagnostics: FeedbackDiagnostics) -> None:
        """Attach an already-sanitized, user-visible runtime summary."""
        self.diagnostics = diagnostics if diagnostics.available else FeedbackDiagnostics()

    def clear_diagnostics(self) -> None:
        """Remove the optional runtime summary without changing the draft."""
        self.diagnostics = FeedbackDiagnostics()

    def submit(self) -> bool:
        """Start one background request; returns whether it was sent."""
        self.sync_session()
        if not self._active or self.busy or self.retry_seconds > 0:
            return False
        try:
            submission = self._freeze()
        except ValueError as exc:
            self._show(str(exc), failed=True)
            return False
        self.busy = True
        self._show("Sending feedback...", failed=False)
        self.thread = Thread(target=self._send, args=(submission,), name="InfHeartOS-feedback", daemon=True)
        self.thread.start()
        return True

    def shutdown(self) -> None:
        """Results arriving after the owning Studio closed are dropped."""
        self._active = False
        self._serial += 1
        self.busy = False
        self._show("", failed=False)

    def _freeze(self) -> _Submission:
        # Validate the user draft before adding optional runtime facts. A
        # collected summary must never turn an otherwise blank editor into a
        # submit-ready report.
        draft = FeedbackDraft(self.kind, self.content).validated()
        runtime_block = format_diagnostics_block(self.diagnostics)
        if runtime_block:
            content = draft.content + "\n\n" + runtime_block
            if len(content) > MAX_FEEDBACK_LENGTH:
                raise ValueError(
                    "Feedback is too long to include the runtime summary; "
                    "shorten the draft or remove the summary"
                )
            draft = FeedbackDraft(self.kind, content).validated()
        credential = self.account.backend_credential
        if not credential:
            raise ValueError("Sign in to send feedback")
        with self.account._session_lock:
            revision = self.account._session_revision
        self._serial += 1
        return _Submission(self.account.base_url, credential, draft, revision, self._serial, self.attachments)

    def _send(self, submission: _Submission) -> None:
        error: Exception | None = None
        receipt: FeedbackSubmission | None = None
        try:
            def cancelled() -> bool:
                return (not self._active or submission.serial != self._serial
                        or not self._same_session(submission.revision))

            def progress(done: int, total: int) -> None:
                Timer.put(lambda: self._upload_progress(submission, done, total))

            identities = upload_feedback_files(submission.origin, submission.credential, submission.files,
                                                progress=progress, cancelled=cancelled)
            if cancelled():
                raise FeedbackAttachmentError("Attachment upload cancelled")
            receipt = submit_feedback(submission.origin, submission.credential,
                                      replace(submission.draft, attachment_ids=identities))
        except Exception as exc:
            error = exc
        Timer.put(lambda: self._finish(submission, error, receipt))

    def _upload_progress(self, submission: _Submission, done: int, total: int) -> None:
        if (self._active and self.busy and submission.serial == self._serial
                and self._same_session(submission.revision)):
            self._show("Uploading attachments..." if done < total else "Sending feedback...", failed=False)

    def _finish(self, submission: _Submission, error: Exception | None,
                receipt: FeedbackSubmission | None = None) -> None:
        if submission.serial != self._serial:
            return
        self.busy = False
        # A sign-out or another key bumps the revision; its reply must not
        # end or report on the newer session.
        if not self._active or not self._same_session(submission.revision) or self.account.base_url != submission.origin:
            self._show("", failed=False)
            return
        if error is None:
            self.content = ""
            if self.attachments == submission.files:
                self.attachments = ()
            self.diagnostics = FeedbackDiagnostics()
            self.submission = receipt
            self.submission_count += 1
            self._show("Thanks for your feedback", failed=False)
            return
        logger.warning("Feedback submission failed (%s)", type(error).__name__)
        if isinstance(error, _SESSION_ERRORS):
            self.account.on_session_rejected(error)
        if isinstance(error, RateLimitedException):
            self._retry_at = self._clock() + (error.retry_after if error.retry_after is not None else 5.0)
        self._show(_failure_message(error), failed=True)

    def _same_session(self, revision: int) -> bool:
        with self.account._session_lock:
            return self.account._session_revision == revision

    def _show(self, message: str, *, failed: bool) -> None:
        self.message = message
        self.failed = failed
