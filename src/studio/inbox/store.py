"""Atomic owner-isolated JSON persistence outside the add-on and .blend file."""
from __future__ import annotations

import json
import math
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator
from uuid import uuid4

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from ...logger import logger
from .catalog import MILESTONE_IDS, TEMPLATES
from .models import OwnerInbox, StoredMessage


SCHEMA = 1
MAX_STORE_BYTES = 1024 * 1024
MAX_MESSAGE_TIMESTAMP = 253402214400.0
_OWNER_KEY = re.compile(r"(?:guest|[0-9a-f]{64})\Z")
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
RECOVERED_MESSAGE = "Mailbox history was recovered. Milestone mail is paused because earlier completion records may be missing."
DAMAGED_MESSAGE = "Mailbox history could not be recovered. Milestone mail is paused to avoid repeating earlier congratulations."
NEWER_MESSAGE = "This mailbox was saved by a newer version. Update InfHeartOS to change it."
SAVE_ERROR_MESSAGE = "Mailbox changes could not be saved. Check your local storage and try again."
HISTORY_UNCERTAIN_MESSAGE = "Milestone mail is paused because earlier completion records may be missing."


class NewerMailboxVersion(ValueError):
    """A future schema must never be replaced by an older add-on."""


@dataclass(frozen=True)
class SaveResult:
    inbox: OwnerInbox
    saved: bool
    new_milestones: frozenset[str] = frozenset()


def valid_owner_key(owner_key: str) -> bool:
    return isinstance(owner_key, str) and _OWNER_KEY.fullmatch(owner_key) is not None


def _decode(raw: bytes) -> OwnerInbox:
    if len(raw) > MAX_STORE_BYTES:
        raise ValueError("Mailbox exceeds its size limit")
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Invalid mailbox root")
    version = payload.get("schema")
    if isinstance(version, int) and not isinstance(version, bool) and version > SCHEMA:
        raise NewerMailboxVersion("Newer mailbox version")
    if version != SCHEMA or type(version) is not int:
        raise ValueError("Invalid mailbox version")
    entries = payload.get("messages")
    ledger = payload.get("milestones")
    notifications = payload.get("notifications_enabled", False)
    uncertain = payload.get("milestone_history_uncertain", False)
    if (not isinstance(entries, dict) or not isinstance(ledger, dict)
            or type(notifications) is not bool or type(uncertain) is not bool):
        raise ValueError("Invalid mailbox fields")
    messages: dict[str, StoredMessage] = {}
    for message_id, entry in entries.items():
        if not isinstance(message_id, str) or message_id not in TEMPLATES or not isinstance(entry, dict):
            raise ValueError("Invalid mailbox message")
        timestamp = entry.get("created_at")
        read = entry.get("read")
        archived = entry.get("archived")
        if (not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool)
                or not math.isfinite(timestamp) or not 0 <= timestamp <= MAX_MESSAGE_TIMESTAMP
                or type(read) is not bool or type(archived) is not bool):
            raise ValueError("Invalid mailbox message fields")
        messages[message_id] = StoredMessage(message_id, float(timestamp), read, archived)
    milestones: dict[str, str] = {}
    for milestone_id, digest in ledger.items():
        if (milestone_id not in MILESTONE_IDS or not isinstance(digest, str)
                or _DIGEST.fullmatch(digest) is None):
            raise ValueError("Invalid mailbox milestone ledger")
        milestones[milestone_id] = digest
    return OwnerInbox(messages, milestones, notifications, uncertain,
                      storage_error=HISTORY_UNCERTAIN_MESSAGE if uncertain else "")


def _encode(inbox: OwnerInbox) -> bytes:
    payload = {
        "schema": SCHEMA,
        "notifications_enabled": inbox.notifications_enabled,
        "milestone_history_uncertain": inbox.milestone_history_uncertain,
        "messages": {key: {"created_at": value.created_at, "read": value.read,
                           "archived": value.archived} for key, value in inbox.messages.items()},
        "milestones": inbox.milestones,
    }
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


class InboxStore:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def path_for_owner(self, owner_key: str) -> Path:
        if not valid_owner_key(owner_key):
            raise ValueError("Invalid mailbox owner")
        return self.directory / f"{owner_key}.json"

    def load(self, owner_key: str) -> OwnerInbox:
        path = self.path_for_owner(owner_key)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return OwnerInbox()
        except OSError:
            logger.warning("Could not read local mailbox", exc_info=True)
            return OwnerInbox(read_only=True, storage_error=SAVE_ERROR_MESSAGE)
        try:
            return _decode(raw)
        except NewerMailboxVersion:
            return OwnerInbox(read_only=True, storage_error=NEWER_MESSAGE)
        except (UnicodeError, ValueError, TypeError, OverflowError, RecursionError):
            logger.warning("Recovering damaged local mailbox")
        try:
            recovered = _decode(path.with_suffix(".json.bak").read_bytes())
            recovered.milestone_history_uncertain = True
            recovered.storage_error = RECOVERED_MESSAGE
            return recovered
        except (OSError, UnicodeError, ValueError, TypeError, OverflowError, RecursionError):
            return OwnerInbox(milestone_history_uncertain=True, storage_error=DAMAGED_MESSAGE)

    def save(self, owner_key: str, inbox: OwnerInbox, *, previous: OwnerInbox) -> SaveResult:
        """Merge only this action's changes while holding an inter-process lock.

        Two Blender processes may have different cached views. Whole-file
        replacement alone would silently discard the other process's mail.
        The lock is nonblocking: contention reports a retryable storage error
        instead of stalling Blender's modal timer or a completed user task.
        """
        if inbox.read_only:
            raise OSError("Mailbox is read-only")
        path = self.path_for_owner(owner_key)
        self.directory.mkdir(parents=True, exist_ok=True)
        with self._owner_lock(path.with_suffix(".lock")):
            current = self.load(owner_key)
            if current.read_only:
                return SaveResult(current, False)
            merged, new_milestones = self._merge(current, previous, inbox)
            self._save_snapshot(path, merged)
            return SaveResult(merged, True, new_milestones)

    @staticmethod
    def _merge(current: OwnerInbox, previous: OwnerInbox, proposed: OwnerInbox) -> tuple[OwnerInbox, frozenset[str]]:
        merged = current.copy()
        new_milestones = frozenset(
            key for key in proposed.milestones
            if key not in previous.milestones and key not in current.milestones
            and key not in current.messages and not current.milestone_history_uncertain)
        for key, item in proposed.messages.items():
            before = previous.messages.get(key)
            latest = current.messages.get(key)
            if latest is None:
                if key in MILESTONE_IDS and before is None and key not in new_milestones:
                    continue
                merged.messages[key] = item
            elif before is not None:
                merged.messages[key] = replace(
                    latest, read=item.read if item.read != before.read else latest.read,
                    archived=item.archived if item.archived != before.archived else latest.archived)
        # Keep all known completion evidence, including evidence missing from a
        # recovered backup; new first-success deliveries remain conservative.
        merged.milestones.update({key: value for key, value in proposed.milestones.items()
                                  if key in previous.milestones or key in new_milestones})
        if proposed.notifications_enabled != previous.notifications_enabled:
            merged.notifications_enabled = proposed.notifications_enabled
        merged.milestone_history_uncertain = current.milestone_history_uncertain or proposed.milestone_history_uncertain
        if proposed.storage_error and proposed.storage_error != SAVE_ERROR_MESSAGE:
            merged.storage_error = proposed.storage_error
        return merged, new_milestones

    def _save_snapshot(self, path: Path, inbox: OwnerInbox) -> None:
        data = _encode(inbox)
        _decode(data)
        if path.exists():
            previous = path.read_bytes()
            try:
                _decode(previous)
            except NewerMailboxVersion:
                raise OSError("Mailbox changed to a newer version") from None
            except (UnicodeError, ValueError, TypeError, OverflowError, RecursionError):
                # Preserve the damaged bytes for recovery; do not replace a
                # working backup with them.
                self._atomic_write(path.with_name(f"{path.name}.corrupt-{uuid4().hex}"), previous)
            else:
                self._atomic_write(path.with_suffix(".json.bak"), previous)
        self._atomic_write(path, data)

    @staticmethod
    @contextmanager
    def _owner_lock(path: Path) -> Iterator[None]:
        with path.open("a+b") as stream:
            if os.name == "nt":
                stream.seek(0, os.SEEK_END)
                if stream.tell() == 0:
                    stream.write(b"\0")
                    stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                if os.name == "nt":
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
