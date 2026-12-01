"""Owner-isolated feedback cache, exact read receipts and durable mail drafts.

This is separate from the template mailbox: feedback text is account content,
and the server remains authoritative for ticket handling and conversation data.
Only the mailbox controller's update path calls this store.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import uuid4

from ...logger import logger
from ..account.feedback import (
    FEEDBACK_KINDS, FeedbackMessage, FeedbackTicketSummary, JsonValue,
)
from ..account.feedback_attachments import parse_attachments
from ..account.feedback_attachment_upload import FeedbackSelectedFile, parse_selected_files
from .store import InboxStore, valid_owner_key


SCHEMA = 2
MAX_STORE_BYTES = 64 * 1024 * 1024
MAX_RECORDS = 10000
MAX_DRAFT_LENGTH = 65536
MAX_ID = 9223372036854775807
SAVE_ERROR = "Feedback mail changes could not be saved. Check local storage and retry."
NEWER_ERROR = "Feedback mail was saved by a newer version. Update InfHeartOS to change it."
DAMAGED_ERROR = "Feedback mail could not be recovered. Its local file was kept unchanged."
RECOVERED_ERROR = "Feedback mail was recovered from a backup. Some recent local changes may be missing."


class NewerFeedbackMailVersion(ValueError):
    """An older add-on must never replace a future version's private drafts."""


@dataclass(frozen=True)
class StoredFeedbackTicket:
    ticket: FeedbackTicketSummary
    latest_message: FeedbackMessage | None = None
    admin_ids: frozenset[int] = frozenset()
    read_admin_ids: frozenset[int] = frozenset()
    forced_unread: bool = False
    archived: bool = False
    checked_update_time: str = ""

    @property
    def unread(self) -> bool:
        return self.forced_unread or bool(self.admin_ids - self.read_admin_ids)


@dataclass
class FeedbackMailState:
    tickets: dict[int, StoredFeedbackTicket] = field(default_factory=dict)
    compose_kind: str = FEEDBACK_KINDS[0]
    compose_content: str = ""
    reply_drafts: dict[int, str] = field(default_factory=dict)
    read_only: bool = False
    storage_error: str = ""
    compose_attachments: tuple[FeedbackSelectedFile, ...] = ()
    reply_attachments: dict[int, tuple[FeedbackSelectedFile, ...]] = field(default_factory=dict)

    def copy(self) -> FeedbackMailState:
        return FeedbackMailState(dict(self.tickets), self.compose_kind,
                                 self.compose_content, dict(self.reply_drafts),
                                 self.read_only, self.storage_error, self.compose_attachments,
                                 dict(self.reply_attachments))


@dataclass(frozen=True)
class FeedbackMailSaveResult:
    state: FeedbackMailState
    saved: bool


def _text(value: JsonValue, *, limit: int = MAX_DRAFT_LENGTH) -> str:
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError("Invalid feedback mail text")
    return value


def _identity(value: JsonValue) -> int:
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 0 < value <= MAX_ID:
        raise ValueError("Invalid feedback mail identity")
    return value


def _boolean(value: JsonValue) -> bool:
    if type(value) is not bool:
        raise ValueError("Invalid feedback mail flag")
    return value


def _ids(value: JsonValue) -> frozenset[int]:
    if not isinstance(value, list) or len(value) > MAX_RECORDS:
        raise ValueError("Invalid feedback mail receipts")
    return frozenset(_identity(item) for item in value)


def _ticket(raw: JsonValue) -> FeedbackTicketSummary:
    if not isinstance(raw, dict):
        raise ValueError("Invalid feedback mail ticket")
    return FeedbackTicketSummary(
        _identity(raw.get("id")), _text(raw.get("kind"), limit=128),
        _text(raw.get("content")), _text(raw.get("handle_state"), limit=128),
        _text(raw.get("priority"), limit=128),
        _text(raw.get("create_time"), limit=128),
        _text(raw.get("update_time"), limit=128))


def _message(raw: JsonValue) -> FeedbackMessage | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("Invalid feedback mail message")
    return FeedbackMessage(_identity(raw.get("id")),
                           _text(raw.get("author_kind"), limit=128),
                           _text(raw.get("content")),
                           _text(raw.get("create_time"), limit=128),
                           parse_attachments(raw.get("attachments", [])))


def _decode(raw: bytes) -> FeedbackMailState:
    if len(raw) > MAX_STORE_BYTES:
        raise ValueError("Feedback mail exceeds its size limit")
    payload: JsonValue = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Invalid feedback mail root")
    version = payload.get("schema")
    if type(version) is int and version > SCHEMA:
        raise NewerFeedbackMailVersion("Newer feedback mail version")
    if type(version) is not int or version not in {1, SCHEMA}:
        raise ValueError("Invalid feedback mail schema")
    rows, drafts = payload.get("tickets"), payload.get("reply_drafts")
    if (not isinstance(rows, dict) or not isinstance(drafts, dict)
            or len(rows) > MAX_RECORDS or len(drafts) > MAX_RECORDS):
        raise ValueError("Invalid feedback mail collection")
    state = FeedbackMailState(compose_kind=_text(payload.get("compose_kind"), limit=128),
                              compose_content=_text(payload.get("compose_content")))
    if state.compose_kind not in FEEDBACK_KINDS:
        raise ValueError("Invalid feedback mail category")
    for key, row in rows.items():
        if not isinstance(row, dict):
            raise ValueError("Invalid feedback mail row")
        identity = _identity(key)
        ticket = _ticket(row.get("ticket"))
        if ticket.id != identity:
            raise ValueError("Mismatched feedback mail ticket")
        admins, read = _ids(row.get("admin_ids")), _ids(row.get("read_admin_ids"))
        if not read.issubset(admins):
            raise ValueError("Unknown feedback mail read receipt")
        state.tickets[identity] = StoredFeedbackTicket(
            ticket, _message(row.get("latest_message")), admins, read,
            _boolean(row.get("forced_unread")), _boolean(row.get("archived")),
            _text(row.get("checked_update_time"), limit=128))
    state.reply_drafts = {_identity(key): _text(value) for key, value in drafts.items()}
    state.compose_attachments = parse_selected_files(payload.get("compose_attachments", []))
    attachments = payload.get("reply_attachments", {})
    if not isinstance(attachments, dict) or len(attachments) > MAX_RECORDS:
        raise ValueError("Invalid feedback attachment drafts")
    state.reply_attachments = {_identity(key): parse_selected_files(value) for key, value in attachments.items()}
    return state


def _encode(state: FeedbackMailState) -> bytes:
    rows: dict[str, JsonValue] = {}
    for identity, row in state.tickets.items():
        ticket, message = row.ticket, row.latest_message
        rows[str(identity)] = {
            "ticket": {"id": str(ticket.id), "kind": ticket.kind,
                       "content": ticket.content, "handle_state": ticket.handle_state,
                       "priority": ticket.priority, "create_time": ticket.create_time,
                       "update_time": ticket.update_time},
            "latest_message": ({"id": str(message.id), "author_kind": message.author_kind,
                                "content": message.content, "create_time": message.create_time,
                                "attachments": [item.to_dict() for item in message.attachments]}
                               if message else None),
            "admin_ids": [str(item) for item in sorted(row.admin_ids)],
            "read_admin_ids": [str(item) for item in sorted(row.read_admin_ids)],
            "forced_unread": row.forced_unread,
            "archived": row.archived,
            "checked_update_time": row.checked_update_time,
        }
    payload = {"schema": SCHEMA, "tickets": rows,
               "compose_kind": state.compose_kind, "compose_content": state.compose_content,
               "reply_drafts": {str(key): value for key, value in state.reply_drafts.items()},
               "compose_attachments": [item.to_dict() for item in state.compose_attachments],
               "reply_attachments": {str(key): [item.to_dict() for item in files]
                                     for key, files in state.reply_attachments.items()}}
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


class FeedbackMailStore:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def path_for_owner(self, owner_key: str) -> Path:
        if not valid_owner_key(owner_key):
            raise ValueError("Invalid feedback mail owner")
        return self.directory / f"{owner_key}.json"

    def load(self, owner_key: str) -> FeedbackMailState:
        path = self.path_for_owner(owner_key)
        try:
            with path.open("rb") as stream:
                raw = stream.read(MAX_STORE_BYTES + 1)
        except FileNotFoundError:
            return FeedbackMailState()
        except OSError:
            logger.warning("Could not read feedback mail", exc_info=True)
            return FeedbackMailState(read_only=True, storage_error=SAVE_ERROR)
        try:
            return _decode(raw)
        except NewerFeedbackMailVersion:
            return FeedbackMailState(read_only=True, storage_error=NEWER_ERROR)
        except (UnicodeError, ValueError, TypeError, OverflowError, RecursionError):
            logger.warning("Recovering damaged feedback mail")
        try:
            with path.with_suffix(".json.bak").open("rb") as stream:
                recovered = _decode(stream.read(MAX_STORE_BYTES + 1))
            recovered.storage_error = RECOVERED_ERROR
            return recovered
        except (OSError, UnicodeError, ValueError, TypeError, OverflowError, RecursionError):
            return FeedbackMailState(read_only=True, storage_error=DAMAGED_ERROR)

    def save(self, owner_key: str, proposed: FeedbackMailState, *,
             previous: FeedbackMailState) -> FeedbackMailSaveResult:
        """Merge action deltas under the same nonblocking lock used by local mail."""
        if proposed.read_only:
            raise OSError("Feedback mail is read-only")
        path = self.path_for_owner(owner_key)
        self.directory.mkdir(parents=True, exist_ok=True)
        with InboxStore._owner_lock(path.with_suffix(".lock")):
            current = self.load(owner_key)
            if current.read_only:
                return FeedbackMailSaveResult(current, False)
            merged = self._merge(current, previous, proposed)
            self._save_snapshot(path, merged)
            return FeedbackMailSaveResult(merged, True)

    @staticmethod
    def _merge(current: FeedbackMailState, previous: FeedbackMailState,
               proposed: FeedbackMailState) -> FeedbackMailState:
        merged = current.copy()
        for identity, row in proposed.tickets.items():
            before, latest = previous.tickets.get(identity), current.tickets.get(identity)
            if before == row:
                continue
            if latest is None:
                merged.tickets[identity] = row
                continue
            old_admins = before.admin_ids if before else frozenset()
            old_read = before.read_admin_ids if before else frozenset()
            admins = latest.admin_ids | row.admin_ids
            read = ((latest.read_admin_ids | (row.read_admin_ids - old_read))
                    - (old_read - row.read_admin_ids)) & admins
            # A scan discovers new messages but cannot implicitly undo another
            # process's explicit read receipt or archive action.
            new_admins = row.admin_ids - old_admins - latest.admin_ids
            summary = (row.ticket if (before is None or row.ticket != before.ticket)
                       and row.ticket.update_time >= latest.ticket.update_time else latest.ticket)
            message = latest.latest_message
            incoming = row.latest_message
            if incoming is not None and (message is None
                    or (incoming.create_time, incoming.id) >= (message.create_time, message.id)):
                message = incoming
            merged.tickets[identity] = replace(
                latest,
                ticket=summary, latest_message=message,
                admin_ids=admins, read_admin_ids=read,
                forced_unread=(row.forced_unread if (before is None and row.forced_unread)
                               or (before is not None and row.forced_unread != before.forced_unread)
                               else latest.forced_unread),
                archived=(False if new_admins else row.archived
                          if (before is None and row.archived)
                          or (before is not None and row.archived != before.archived) else latest.archived),
                checked_update_time=max(row.checked_update_time, latest.checked_update_time))
        for identity in previous.reply_drafts.keys() | proposed.reply_drafts.keys():
            before, after = previous.reply_drafts.get(identity), proposed.reply_drafts.get(identity)
            if before == after:
                continue
            if after is None:
                # A completed send must not remove text a second Blender
                # process has meanwhile saved for this same conversation.
                if merged.reply_drafts.get(identity) == before:
                    merged.reply_drafts.pop(identity, None)
            else:
                merged.reply_drafts[identity] = after
        if proposed.compose_kind != previous.compose_kind:
            merged.compose_kind = proposed.compose_kind
        if proposed.compose_content != previous.compose_content:
            if proposed.compose_content or merged.compose_content == previous.compose_content:
                merged.compose_content = proposed.compose_content
        if proposed.compose_attachments != previous.compose_attachments:
            if proposed.compose_attachments or merged.compose_attachments == previous.compose_attachments:
                merged.compose_attachments = proposed.compose_attachments
        for identity in previous.reply_attachments.keys() | proposed.reply_attachments.keys():
            before_files = previous.reply_attachments.get(identity)
            after_files = proposed.reply_attachments.get(identity)
            if before_files == after_files:
                continue
            if after_files is None:
                if merged.reply_attachments.get(identity) == before_files:
                    merged.reply_attachments.pop(identity, None)
            else:
                merged.reply_attachments[identity] = after_files
        merged.storage_error = RECOVERED_ERROR if current.storage_error == RECOVERED_ERROR else ""
        return merged

    def _save_snapshot(self, path: Path, state: FeedbackMailState) -> None:
        data = _encode(state)
        _decode(data)
        if path.exists():
            previous = path.read_bytes()
            try:
                _decode(previous)
            except NewerFeedbackMailVersion:
                raise OSError("Feedback mail changed to a newer version") from None
            except (UnicodeError, ValueError, TypeError, OverflowError, RecursionError):
                InboxStore._atomic_write(path.with_name(f"{path.name}.corrupt-{uuid4().hex}"), previous)
            else:
                InboxStore._atomic_write(path.with_suffix(".json.bak"), previous)
        InboxStore._atomic_write(path, data)
