"""Thread-safe local mail delivery with cached views and immutable task owners.

Call ``sync_owner`` from an update/timer path. Draw code only reads ``snapshot``.
Milestone callers capture ``owner_key_from_state`` before submitting work and
pass that original key back on actual success, including after account changes.
"""
from __future__ import annotations

import hashlib
import time
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from threading import RLock

from ...logger import logger
from ..account.local_profile import account_profile_key
from ..assets.paths import app_data_dir
from .catalog import CONTEXT_TIPS, MILESTONE_IDS, STARTER_TEMPLATE_IDS, TEMPLATES
from .models import AccountOwnerState, InboxMessage, InboxSnapshot, InboxToast, OwnerInbox, StoredMessage
from .store import InboxStore, SAVE_ERROR_MESSAGE, valid_owner_key


_SERVICE: InboxService | None = None
_SERVICE_LOCK = RLock()
_KIND_SORT_PRIORITY = {"milestone": 0, "welcome": 1, "notice": 2, "tip": 3}


def owner_key_from_state(state: AccountOwnerState | None) -> str:
    """No token, display name, file path or active hero participates in identity."""
    if state is None:
        return "guest"
    # The real Account changes identity under this lock. Minimal state adapters
    # (and fixtures) need only the public identity protocol, hence this optional
    # attribute probe at the boundary rather than a dependency on Account.
    session_lock = getattr(state, "_session_lock", None)
    if session_lock is None:
        return account_profile_key(state) if state.logged_in else "guest"
    with session_lock:
        return account_profile_key(state) if state.logged_in else "guest"


class InboxService:
    def __init__(self, store: InboxStore, *, clock: Callable[[], float] = time.time) -> None:
        self.store = store
        self._clock = clock
        self._lock = RLock()
        self._owners: dict[str, OwnerInbox] = {}
        self._load_retry_after: dict[str, float] = {}
        self._owner_key = ""
        self._snapshot = InboxSnapshot()
        self._revision = 0
        self._pending: deque[InboxToast] = deque()

    @property
    def snapshot(self) -> InboxSnapshot:
        with self._lock:
            return self._snapshot

    def sync_owner(self, state: AccountOwnerState | None) -> InboxSnapshot:
        """Warm an owner once, outside drawing. A missing stable login ID stays blank."""
        owner_key = owner_key_from_state(state)
        with self._lock:
            if owner_key == self._owner_key:
                inbox = self._owners.get(owner_key)
                if (inbox is not None and inbox.read_only and inbox.storage_error == SAVE_ERROR_MESSAGE
                        and self._clock() >= self._load_retry_after.get(owner_key, 0.0)):
                    self._owners.pop(owner_key)
                    self._load_owner(owner_key)
                    self._refresh_snapshot()
                return self._snapshot
            self._pending.clear()
            self._owner_key = owner_key
            if owner_key:
                self._load_owner(owner_key)
            self._refresh_snapshot()
            return self._snapshot

    def record_success(self, owner_key: str, milestone_id: str, event_id: str) -> bool:
        """Persist one verified first success; restored tasks without owners are ignored."""
        if (not valid_owner_key(owner_key) or milestone_id not in MILESTONE_IDS
                or not isinstance(event_id, str) or not event_id.strip()):
            return False
        with self._lock:
            inbox = self._load_owner(owner_key)
            if (inbox.read_only or inbox.milestone_history_uncertain
                    or milestone_id in inbox.milestones or milestone_id in inbox.messages):
                return False
            updated = inbox.copy()
            timestamp = self._clock()
            # Persist only a digest, even when a caller uses a path or server
            # identifier for its stable event ID.
            updated.milestones[milestone_id] = hashlib.sha256(event_id.encode("utf-8")).hexdigest()
            updated.messages[milestone_id] = StoredMessage(milestone_id, timestamp)
            tip_id = CONTEXT_TIPS[milestone_id]
            if tip_id not in updated.messages:
                updated.messages[tip_id] = StoredMessage(tip_id, timestamp, read=True)
            if not self._persist(owner_key, updated, milestone_id=milestone_id):
                return False
            self._queue_toast(owner_key, milestone_id)
            return True

    def deliver_tip(self, owner_key: str, tip_id: str) -> bool:
        """Context tips are read by default and never generate a floating reminder."""
        if not valid_owner_key(owner_key) or tip_id not in TEMPLATES or TEMPLATES[tip_id].kind != "tip":
            return False
        with self._lock:
            inbox = self._load_owner(owner_key)
            if tip_id in inbox.messages or inbox.read_only:
                return False
            updated = inbox.copy()
            updated.messages[tip_id] = StoredMessage(tip_id, self._clock(), read=True)
            return self._persist(owner_key, updated)

    def mark_read(self, message_id: str, read: bool = True, *, owner_key: str | None = None) -> bool:
        with self._lock:
            owner = self._resolve_mutation_owner(owner_key)
            if not owner:
                return False
            inbox = self._owners[owner]
            message = inbox.messages.get(message_id)
            if message is None or message.read == read or inbox.read_only:
                return False
            updated = inbox.copy()
            updated.messages[message_id] = replace(message, read=bool(read))
            saved = self._persist(owner, updated)
            if saved and read:
                self._pending = deque(item for item in self._pending if item.message_id != message_id)
            return saved

    def archive(self, message_id: str, archived: bool = True, *, owner_key: str | None = None) -> bool:
        with self._lock:
            owner = self._resolve_mutation_owner(owner_key)
            if not owner:
                return False
            inbox = self._owners[owner]
            message = inbox.messages.get(message_id)
            if message is None or message.archived == archived or inbox.read_only:
                return False
            updated = inbox.copy()
            updated.messages[message_id] = replace(message, archived=bool(archived))
            saved = self._persist(owner, updated)
            if saved and archived:
                self._pending = deque(item for item in self._pending if item.message_id != message_id)
            return saved

    def mark_all_read(self, *, owner_key: str | None = None) -> bool:
        with self._lock:
            owner = self._resolve_mutation_owner(owner_key)
            if not owner:
                return False
            inbox = self._owners[owner]
            if inbox.read_only or not any(not item.read and not item.archived for item in inbox.messages.values()):
                return False
            updated = inbox.copy()
            updated.messages = {key: replace(item, read=True) if not item.archived else item
                                for key, item in inbox.messages.items()}
            saved = self._persist(owner, updated)
            if saved:
                self._pending.clear()
            return saved

    def set_notifications_enabled(self, enabled: bool, *, owner_key: str | None = None) -> bool:
        with self._lock:
            owner = self._resolve_mutation_owner(owner_key)
            if not owner:
                return False
            inbox = self._owners[owner]
            if inbox.read_only or inbox.notifications_enabled == enabled:
                return False
            updated = inbox.copy()
            updated.notifications_enabled = bool(enabled)
            saved = self._persist(owner, updated)
            if saved and not enabled:
                self._pending.clear()
            return saved

    def consume_pending_toast(self) -> InboxToast | None:
        """Process singleton means multiple viewports consume each reminder only once."""
        with self._lock:
            return self._pending.popleft() if self._pending else None

    def clear_pending_toasts(self) -> None:
        with self._lock:
            self._pending.clear()

    def _resolve_mutation_owner(self, owner_key: str | None) -> str:
        owner = self._owner_key if owner_key is None else owner_key
        # A stale open panel cannot mutate another account after login/logout.
        return owner if owner and owner == self._owner_key and owner in self._owners else ""

    def _load_owner(self, owner_key: str) -> OwnerInbox:
        if owner_key in self._owners:
            return self._owners[owner_key]
        inbox = self.store.load(owner_key)
        self._owners[owner_key] = inbox
        if inbox.read_only:
            if inbox.storage_error == SAVE_ERROR_MESSAGE:
                self._load_retry_after[owner_key] = self._clock() + 5.0
            return inbox
        seeded = inbox.copy()
        timestamp = self._clock()
        for template_id in STARTER_TEMPLATE_IDS:
            if template_id not in seeded.messages:
                seeded.messages[template_id] = StoredMessage(
                    template_id, timestamp,
                    read=template_id != "welcome" or inbox.milestone_history_uncertain)
        if seeded.messages != inbox.messages or inbox.milestone_history_uncertain:
            if self._persist(owner_key, seeded):
                return self._owners[owner_key]
            if self._owners[owner_key].read_only:
                return self._owners[owner_key]
            # Display the useful offline content even if the disk is read-only;
            # retain an honest persistence error and retry on explicit actions.
            seeded.storage_error = SAVE_ERROR_MESSAGE
            self._owners[owner_key] = seeded
        return self._owners[owner_key]

    def _persist(self, owner_key: str, inbox: OwnerInbox, *, milestone_id: str = "") -> bool:
        try:
            result = self.store.save(owner_key, inbox, previous=self._owners[owner_key])
        except (OSError, ValueError, TypeError, OverflowError, RecursionError):
            logger.warning("Could not save local mailbox", exc_info=True)
            self._owners[owner_key].storage_error = SAVE_ERROR_MESSAGE
            if owner_key == self._owner_key:
                self._refresh_snapshot()
            return False
        self._owners[owner_key] = result.inbox
        if owner_key == self._owner_key:
            self._refresh_snapshot()
        return result.saved and (not milestone_id or milestone_id in result.new_milestones)

    def _queue_toast(self, owner_key: str, message_id: str) -> None:
        if owner_key != self._owner_key or not self._owners[owner_key].notifications_enabled:
            return
        # The mailbox dot preserves every unread item. Coalesce bursts to one
        # pending floating hint so a series of successes never fills the screen.
        if not self._pending:
            self._pending.append(InboxToast(owner_key, message_id, TEMPLATES[message_id].title))

    def _refresh_snapshot(self) -> None:
        self._revision += 1
        if not self._owner_key:
            self._snapshot = InboxSnapshot(revision=self._revision)
            return
        inbox = self._owners[self._owner_key]
        messages = []
        for key, stored in inbox.messages.items():
            template = TEMPLATES[stored.template_id]
            messages.append(InboxMessage(key, template.template_id, template.kind,
                                         template.title, template.body, stored.created_at,
                                         stored.read, stored.archived, template.action_label,
                                         template.action_target))
        # JSON key ordering is independent of delivery order. Explicit ties
        # preserve the same list after restart and keep a congratulation above
        # its accompanying quiet tip.
        messages.sort(key=lambda item: (-item.created_at, _KIND_SORT_PRIORITY[item.kind], item.message_id))
        self._snapshot = InboxSnapshot(
            self._owner_key, tuple(messages),
            sum(not item.read and not item.archived for item in messages),
            inbox.notifications_enabled, self._revision, inbox.storage_error)


def get_inbox_service() -> InboxService:
    """Construction performs no file reads/writes and starts no threads or timers."""
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = InboxService(InboxStore(app_data_dir() / "inbox"))
        return _SERVICE


def reset_inbox_service() -> None:
    """Drop only memory and queued hints on add-on shutdown; durable mail stays put."""
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is not None:
            _SERVICE.clear_pending_toasts()
        _SERVICE = None
