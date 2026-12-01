"""User feedback through the addon backend's signed ``/v1/sys/feedback`` endpoints.

Submission posts ``{type, content}``: ``type`` is one of ``SUGGESTION`` /
``ISSUE`` / ``OTHER`` and ``content`` holds at most 4000 characters. The
ticket client lists the account's own tickets, reads one ticket with its
public messages and appends a reply. Like every wrapped endpoint the reply is
HTTP 200 with an outer ``code``; only ``code == 0`` means the call succeeded,
while a throttled account is answered HTTP 429 (``-1/-1201``) and becomes a
:class:`RateLimitedException`. Everything here is bpy-free.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import requests

from .network import get_signed_session
from .feedback_transport import JsonValue, _data_mapping, _envelope, _field_id, _field_int, _field_str
from .feedback_attachments import FeedbackAttachment, parse_attachments, validate_attachment_ids
from .feedback_request import feedback_request
from ...logger import logger

if TYPE_CHECKING:
    from .credential import Credential

FEEDBACK_KINDS: tuple[str, ...] = ("SUGGESTION", "ISSUE", "OTHER")
MAX_FEEDBACK_LENGTH = 4000
FEEDBACK_PAGE_SIZE_MAX = 50
FEEDBACK_PAGE_MAX = 10000
_REQUEST_TIMEOUT = (5, 20)


@dataclass(frozen=True)
class FeedbackDraft:
    kind: str
    content: str
    attachment_ids: tuple[str, ...] = ()

    def validated(self) -> FeedbackDraft:
        """The trimmed draft the backend accepts; ``ValueError`` carries a UI msgid."""
        if self.kind not in FEEDBACK_KINDS:
            raise ValueError("Choose a feedback category")
        content = self.content.strip()
        if not content:
            raise ValueError("Describe your feedback first")
        if len(content) > MAX_FEEDBACK_LENGTH:
            raise ValueError("Feedback exceeds the character limit")
        return FeedbackDraft(self.kind, content, validate_attachment_ids(self.attachment_ids))

    @property
    def payload(self) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {"type": self.kind, "content": self.content}
        if self.attachment_ids:
            payload["attachmentIds"] = list(self.attachment_ids)
        return payload


@dataclass(frozen=True)
class FeedbackTicketSummary:
    """One row of the account's ticket list; it carries no public messages."""

    id: int
    kind: str
    content: str
    handle_state: str
    priority: str
    create_time: str
    update_time: str


@dataclass(frozen=True)
class FeedbackMessage:
    """One public ticket message; internal notes are never returned."""

    id: int
    author_kind: str
    content: str
    create_time: str
    attachments: tuple[FeedbackAttachment, ...] = ()


@dataclass(frozen=True)
class FeedbackTicketDetail:
    ticket: FeedbackTicketSummary
    messages: tuple[FeedbackMessage, ...]
    attachments: tuple[FeedbackAttachment, ...] = ()


@dataclass(frozen=True)
class FeedbackTicketPage:
    tickets: tuple[FeedbackTicketSummary, ...]
    total: int
    page: int
    page_size: int


@dataclass(frozen=True)
class FeedbackSubmission:
    id: int
    handle_state: str


def _parse_ticket(raw: Mapping[str, JsonValue]) -> FeedbackTicketSummary:
    return FeedbackTicketSummary(
        id=_field_id(raw, "id"),
        kind=_field_str(raw, "type"),
        content=_field_str(raw, "content"),
        handle_state=_field_str(raw, "handleState"),
        priority=_field_str(raw, "priority"),
        create_time=_field_str(raw, "createTime"),
        update_time=_field_str(raw, "updateTime"),
    )


def _parse_message(raw: Mapping[str, JsonValue]) -> FeedbackMessage:
    return FeedbackMessage(
        id=_field_id(raw, "id"),
        author_kind=_field_str(raw, "authorKind"),
        content=_field_str(raw, "content"),
        create_time=_field_str(raw, "createTime"),
        attachments=parse_attachments(raw.get("attachments", [])),
    )


def submit_feedback(base_url: str, credential: Credential, draft: FeedbackDraft) -> FeedbackSubmission | None:
    """Send one feedback text; returns only when the backend stored it.

    Sent without retries: a replayed signed request reuses its nonce. Raises
    ``ValueError`` for an invalid draft, a missing login or a malformed reply,
    :class:`RateLimitedException` when the account is throttled (HTTP 429),
    the shared backend mapping (``-4`` → authentication family) for business
    rejections, and a safe stage-specific error for transport failures.
    Returns the new ticket receipt, or ``None`` for the legacy ``data="OK"`` reply.
    """
    payload = draft.validated().payload
    if not credential:
        raise ValueError("Sign in to send feedback")
    with feedback_request("submit", sensitive=(credential.token,)) as attempt:
        resp = attempt.received(get_signed_session().post(
            f"{base_url.rstrip('/')}/v1/sys/feedback",
            headers=credential.headers(),
            auth=credential.auth,
            json=payload,
            timeout=_REQUEST_TIMEOUT,
        ))
        body = _envelope(resp)
        if body.get("data") == "OK":
            receipt = None
        else:
            data = _data_mapping(body)
            receipt = FeedbackSubmission(_field_id(data, "id"), _field_str(data, "handleState"))
    logger.info("Feedback submitted: type=%s length=%d", draft.kind, len(draft.content))
    return receipt


def list_feedback_tickets(
    base_url: str,
    credential: Credential,
    page: int = 1,
    page_size: int = 20,
) -> FeedbackTicketPage:
    """Signed ``GET /v1/sys/feedback`` for the account's own tickets (at most 50 per page)."""
    if not credential:
        raise ValueError("Sign in to view feedback")
    resp = get_signed_session().get(
        f"{base_url.rstrip('/')}/v1/sys/feedback",
        headers=credential.headers(),
        auth=credential.auth,
        params={
            "page": max(1, min(FEEDBACK_PAGE_MAX, page)),
            "pageSize": max(1, min(FEEDBACK_PAGE_SIZE_MAX, page_size)),
        },
        timeout=_REQUEST_TIMEOUT,
    )
    data = _data_mapping(_envelope(resp))
    raw_list = data.get("list")
    if not isinstance(raw_list, list):
        raise ValueError("Feedback reply is malformed")
    tickets: list[FeedbackTicketSummary] = []
    for item in raw_list:
        if not isinstance(item, Mapping):
            raise ValueError("Feedback reply is malformed")
        tickets.append(_parse_ticket(item))
    page_result = FeedbackTicketPage(
        tickets=tuple(tickets),
        total=_field_int(data, "total"),
        page=_field_int(data, "page"),
        page_size=_field_int(data, "pageSize"),
    )
    if page_result.total < 0 or not 1 <= page_result.page <= FEEDBACK_PAGE_MAX or not 1 <= page_result.page_size <= FEEDBACK_PAGE_SIZE_MAX:
        raise ValueError("Feedback reply is malformed")
    return page_result


def fetch_feedback_ticket(
    base_url: str,
    credential: Credential,
    ticket_id: int,
) -> FeedbackTicketDetail:
    """Signed ``GET /v1/sys/feedback/{id}`` with the ticket and its public messages."""
    if not credential:
        raise ValueError("Sign in to view feedback")
    resp = get_signed_session().get(
        f"{base_url.rstrip('/')}/v1/sys/feedback/{ticket_id}",
        headers=credential.headers(),
        auth=credential.auth,
        timeout=_REQUEST_TIMEOUT,
    )
    return _parse_detail(_data_mapping(_envelope(resp)))


def _parse_detail(data: Mapping[str, JsonValue]) -> FeedbackTicketDetail:
    raw_messages = data.get("messages")
    if not isinstance(raw_messages, list):
        raise ValueError("Feedback reply is malformed")
    messages: list[FeedbackMessage] = []
    for item in raw_messages:
        if not isinstance(item, Mapping):
            raise ValueError("Feedback reply is malformed")
        messages.append(_parse_message(item))
    return FeedbackTicketDetail(ticket=_parse_ticket(data), messages=tuple(messages),
                                attachments=parse_attachments(data.get("attachments", [])))


def reply_feedback_ticket(
    base_url: str,
    credential: Credential,
    ticket_id: int,
    content: str,
    *,
    attachment_ids: tuple[str, ...] = (),
) -> FeedbackTicketDetail:
    """Signed ``POST /v1/sys/feedback/{id}/replies`` appending one public reply."""
    text = content.strip()
    attachment_ids = validate_attachment_ids(attachment_ids)
    if not text and not attachment_ids:
        raise ValueError("Describe your reply first")
    if len(text) > MAX_FEEDBACK_LENGTH:
        raise ValueError("Reply exceeds the character limit")
    if not credential:
        raise ValueError("Sign in to view feedback")
    payload: dict[str, JsonValue] = {"content": text}
    if attachment_ids:
        payload["attachmentIds"] = list(attachment_ids)
    with feedback_request("reply", sensitive=(credential.token,)) as attempt:
        resp = attempt.received(get_signed_session().post(
            f"{base_url.rstrip('/')}/v1/sys/feedback/{ticket_id}/replies",
            headers=credential.headers(),
            auth=credential.auth,
            json=payload,
            timeout=_REQUEST_TIMEOUT,
        ))
        detail = _parse_detail(_data_mapping(_envelope(resp)))
    logger.info("Feedback reply submitted: ticket=%s length=%d", ticket_id, len(text))
    return detail
