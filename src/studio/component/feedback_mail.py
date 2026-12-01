"""Feedback conversations presented by the local mail center.

The remote feedback API remains the source of truth.  This adapter only owns
the mail projection: cached summaries, exact administrator read receipts,
archive state and durable drafts. Network work is scheduled by ``tick`` or
explicit actions; drawing never starts requests or performs disk work.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from hashlib import sha256
from threading import Thread
from time import monotonic
from typing import TYPE_CHECKING
from weakref import WeakSet, WeakValueDictionary

from ..account.feedback import (
    FEEDBACK_PAGE_MAX, FeedbackMessage, FeedbackTicketDetail, FeedbackTicketPage,
    FeedbackTicketSummary, fetch_feedback_ticket, list_feedback_tickets,
)
from ..assets.paths import app_data_dir
from ..inbox.feedback_store import (
    FeedbackMailState, FeedbackMailStore, SAVE_ERROR, StoredFeedbackTicket,
)
from ..account.local_profile import account_profile_key
from ..core.exception import AuthFailedException, RateLimitedException, ToeknExpiredException
from ...logger import logger
from ...timer import Timer
from .feedback_form import FeedbackForm
from .feedback_tickets import FeedbackTickets

if TYPE_CHECKING:
    from ..account.core import Account
    from ..account.credential import Credential


@dataclass(frozen=True)
class FeedbackMailEntry:
    ticket: FeedbackTicketSummary
    latest_message: FeedbackMessage | None
    latest_excerpt: str
    unread: bool
    archived: bool


@dataclass(frozen=True)
class FeedbackMailSnapshot:
    owner_key: str = ""
    entries: tuple[FeedbackMailEntry, ...] = ()
    selected_id: int = 0
    detail: FeedbackTicketDetail | None = None
    unread_count: int = 0
    storage_error: str = ""
    errors: tuple[tuple[str, str], ...] = ()
    revision: int = 0

    @property
    def error_map(self) -> dict[str, str]:
        return dict(self.errors)


@dataclass(frozen=True)
class _ScanRequest:
    owner_key: str
    origin: str
    credential: Credential = field(repr=False)
    ticket_id: int
    serial: int
    session_revision: int
    generation: int


@dataclass(frozen=True)
class _SyncPageRequest:
    owner_key: str
    origin: str
    credential: Credential = field(repr=False)
    page: int
    session_revision: int
    generation: int


@dataclass(frozen=True)
class FeedbackMailToast:
    ticket_id: int
    admin_ids: tuple[int, ...]


# A Studio window exists per viewport. One process-wide receipt prevents a
# discovered reply from announcing itself once per viewport. Durable admin_ids
# suppress old replies again after restart without persisting notification text.
_ANNOUNCED_REPLIES: set[tuple[str, int, int]] = set()
_ANNOUNCED_ORDER: deque[tuple[str, int, int]] = deque()
_ANNOUNCED_LIMIT = 10000
_OPEN_SYNC_SECONDS = 30.0
_CLOSED_SYNC_SECONDS = 60.0
_OLD_PAGES_PER_SYNC = 2
_OLD_THREADS_PER_SYNC = 2
_FORCED_SYNC_MIN_SECONDS = 2.0
_MAIL_CONTROLLERS: WeakSet[FeedbackMailController] = WeakSet()
_SYNC_LEADERS: WeakValueDictionary[tuple[str, int], FeedbackMailController] = WeakValueDictionary()


def _owner_key(account: Account) -> str:
    """Use the same stable origin/account identity as the local mailbox.

    A few pure-Python fixtures predate ``logged_in`` and expose only
    ``is_logged_in``; accepting those fixtures does not weaken real account
    ownership because an account id is still required.
    """
    try:
        logged_in = bool(account.logged_in)
    except AttributeError:
        logged_in = False
    if not logged_in:
        try:
            logged_in = bool(account.is_logged_in())
        except (AttributeError, TypeError):
            logged_in = False
    if not logged_in:
        return "guest"
    identity = account.account_id
    if isinstance(identity, bool) or not isinstance(identity, (str, int)):
        return ""
    account_id = str(identity).strip()
    origin = str(account.account_origin or "").rstrip("/").lower()
    if not account_id or not origin or origin != account.base_url.rstrip("/").lower():
        return ""
    return account_profile_key(account) or sha256((origin + "\0" + account_id).encode("utf-8")).hexdigest()


def _is_admin(message: FeedbackMessage) -> bool:
    return message.author_kind.strip().upper() == "ADMIN"


def _latest_message(messages: tuple[FeedbackMessage, ...]) -> FeedbackMessage | None:
    return max(messages, key=lambda item: (item.create_time, item.id), default=None)


def _merge_detail(previous: FeedbackTicketDetail | None,
                  incoming: FeedbackTicketDetail) -> FeedbackTicketDetail:
    """A late read must not remove a reply already observed by another worker."""
    if previous is None or previous.ticket.id != incoming.ticket.id:
        return incoming
    summary = incoming.ticket if incoming.ticket.update_time >= previous.ticket.update_time else previous.ticket
    messages = {message.id: message for message in previous.messages}
    messages.update({message.id: message for message in incoming.messages})
    attachments = (incoming.attachments if incoming.ticket.update_time >= previous.ticket.update_time
                   else previous.attachments)
    return FeedbackTicketDetail(summary, tuple(sorted(messages.values(),
                                                      key=lambda message: (message.create_time, message.id))), attachments)


def _retry_delay(error: Exception, failures: int) -> float:
    if isinstance(error, RateLimitedException) and error.retry_after is not None:
        return max(1., error.retry_after)
    return min(300., 5. * (2 ** min(6, max(0, failures - 1))))


class FeedbackMailController:
    """Main-thread projection that composes the existing form and ticket clients."""

    def __init__(self, account: Account, *, store: FeedbackMailStore | None = None,
                 clock: Callable[[], float] = monotonic, auto_sync: bool = True) -> None:
        self.account = account
        self.form = FeedbackForm(account, clock=clock)
        self.tickets = FeedbackTickets(account, clock=clock)
        self.store = store or FeedbackMailStore(app_data_dir() / "feedback_mail")
        self._clock = clock
        self._owner = ""
        self._adapter_session = (account._session_revision, account.base_url)
        self._state = FeedbackMailState()
        self._previous = FeedbackMailState()
        self._loaded = False
        self._dirty = False
        self._revision = 0
        self._selected_id = 0
        self._selected_detail: FeedbackTicketDetail | None = None
        self._detail_seen: FeedbackTicketDetail | None = None
        self._submission_count = 0
        self._page_seen: FeedbackTicketPage | None = None
        self._refresh_requested = False
        self._scan_pending: deque[int] = deque()
        self._scan_active: set[int] = set()
        self._scan_serial = 0
        self._scan_generation = 0
        self._scan_threads: dict[int, Thread] = {}
        self._scan_retry_at = 0.0
        self._scan_failures = 0
        self._scan_ticket_failures: dict[int, int] = {}
        self._scan_ticket_retry_at: dict[int, float] = {}
        self._auto_sync = auto_sync
        self._mailbox_open = False
        self._last_synced_at = 0.0
        self._has_synced = False
        self._sync_next_at = 0.0
        self._sync_forced = False
        self._sync_active = False
        self._sync_generation = 0
        self._sync_thread: Thread | None = None
        self._sync_pending_pages: deque[int] = deque()
        self._sync_page_cursor = 2
        self._sync_ticket_cursor = 0
        self._sync_failures = 0
        self._sync_retry_at = 0.0
        self._sync_error = ""
        self._sync_started_at = -_FORCED_SYNC_MIN_SECONDS
        self._auth_rejected = False
        self._pending_toasts: deque[FeedbackMailToast] = deque()
        self._reply_result: FeedbackTicketDetail | None = None
        self._reply_serial = 0
        self._active = True
        self._storage_retry = False
        self._storage_retry_at = 0.0
        self._cached_owners: dict[str, tuple[FeedbackMailState, FeedbackMailState, bool]] = {}
        self._scan_error = ""
        self._snapshot = FeedbackMailSnapshot()
        self._needs_publish = False
        self._status_key: tuple[tuple[tuple[str, str], ...], str, bool] = ((), "", False)
        _MAIL_CONTROLLERS.add(self)

    def _peers(self) -> tuple[FeedbackMailController, ...]:
        """Live viewports share remote observations, never credentials or drafts."""
        return tuple(peer for peer in _MAIL_CONTROLLERS
                     if peer is not self and peer._active and peer._loaded
                     and peer._owner == self._owner and peer._adapter_session == self._adapter_session
                     and peer._owner == _owner_key(peer.account)
                     and peer._adapter_session == (peer.account._session_revision, peer.account.base_url))

    def _sync_leader(self, *, claim: bool = False) -> FeedbackMailController | None:
        key = self._owner, self._adapter_session[0]
        leader = _SYNC_LEADERS.get(key)
        if leader is not None and (not leader._network_ready() or leader._owner != self._owner
                                   or leader._adapter_session != self._adapter_session
                                   or leader._adapter_session != (leader.account._session_revision, leader.account.base_url)):
            leader = None
        if leader is None and claim and self._network_ready():
            _SYNC_LEADERS[key] = self
            return self
        return leader

    @property
    def owner_key(self) -> str:
        return self._owner

    @property
    def snapshot(self) -> FeedbackMailSnapshot:
        return self._snapshot

    def _publish(self) -> None:
        rows = []
        for stored in self._state.tickets.values():
            latest = stored.latest_message
            excerpt = ((latest.content or ", ".join(item.file_name for item in latest.attachments))
                       if latest is not None else stored.ticket.content)
            rows.append(FeedbackMailEntry(stored.ticket, latest, excerpt,
                                          stored.unread, stored.archived))
        rows.sort(key=lambda row: (row.ticket.update_time, row.ticket.id), reverse=True)
        errors = dict(self.tickets.errors)
        if self.form.message and self.form.failed:
            errors["submit"] = self.form.message
        if self._state.storage_error:
            errors["storage"] = self._state.storage_error
        if self._scan_error:
            errors["scan"] = self._scan_error
        if self._sync_error:
            errors["sync"] = self._sync_error
        self._revision += 1
        self._snapshot = FeedbackMailSnapshot(
            owner_key=self._owner, entries=tuple(rows), selected_id=self._selected_id,
            detail=self._selected_detail, unread_count=sum(row.unread and not row.archived for row in rows),
            storage_error=self._state.storage_error, errors=tuple(sorted(errors.items())),
            revision=self._revision)
        self._status_key = (self._snapshot.errors, self.form.message, self.form.failed)
        self._needs_publish = False

    def _current_status(self) -> tuple[tuple[tuple[str, str], ...], str, bool]:
        errors = dict(self.tickets.errors)
        if self.form.message and self.form.failed:
            errors["submit"] = self.form.message
        if self._state.storage_error:
            errors["storage"] = self._state.storage_error
        if self._scan_error:
            errors["scan"] = self._scan_error
        if self._sync_error:
            errors["sync"] = self._sync_error
        return tuple(sorted(errors.items())), self.form.message, self.form.failed

    @property
    def unread_count(self) -> int:
        return self._snapshot.unread_count

    @property
    def compose_content(self) -> str:
        return self.form.content

    @property
    def compose_kind(self) -> str:
        return self.form.kind

    @property
    def last_synced_at(self) -> float:
        leader = self._sync_leader()
        return leader._last_synced_at if leader is not None else self._last_synced_at

    @property
    def syncing(self) -> bool:
        leader = self._sync_leader()
        remote = leader if leader is not None else self
        return remote._sync_active or self.tickets.busy("list") or bool(remote._scan_pending or remote._scan_active)

    @property
    def retry_seconds(self) -> float:
        leader = self._sync_leader()
        remote = leader if leader is not None else self
        deadline = max(remote._scan_retry_at, remote._sync_retry_at)
        return max(0., deadline - self._clock())

    def request_sync(self, *, force: bool = False) -> None:
        """Request a timer-owned sync; ordinary opens only refresh stale data."""
        if force:
            self._sync_forced = True
            leader = self._sync_leader()
            if leader is not None and leader is not self:
                leader._sync_forced = True
                self._sync_forced = False
        elif self._has_synced:
            self._sync_next_at = min(self._sync_next_at, self._last_synced_at + _OPEN_SYNC_SECONDS)

    def consume_pending_toast(self) -> FeedbackMailToast | None:
        while self._pending_toasts:
            toast = self._pending_toasts.popleft()
            stored = self._state.tickets.get(toast.ticket_id)
            if stored is None or stored.archived:
                continue
            unread = tuple(identity for identity in toast.admin_ids if identity not in stored.read_admin_ids)
            keys = tuple((self._owner, toast.ticket_id, identity) for identity in unread)
            if not keys or all(key in _ANNOUNCED_REPLIES for key in keys):
                continue
            for key in keys:
                if key not in _ANNOUNCED_REPLIES:
                    _ANNOUNCED_REPLIES.add(key)
                    _ANNOUNCED_ORDER.append(key)
            while len(_ANNOUNCED_ORDER) > _ANNOUNCED_LIMIT:
                _ANNOUNCED_REPLIES.discard(_ANNOUNCED_ORDER.popleft())
            return FeedbackMailToast(toast.ticket_id, unread)
        return None

    def clear_pending_toasts(self) -> None:
        while self.consume_pending_toast() is not None:
            pass

    def tick(self, *, mailbox_open: bool = False) -> None:
        """Apply asynchronous results and persist cached changes on the main thread."""
        if not self._active:
            return
        self._mailbox_open = mailbox_open
        current_owner = _owner_key(self.account)
        if current_owner != self._owner:
            if self._loaded and self._owner:
                self._capture_drafts()
                self._persist()
                self._cached_owners[self._owner] = (self._state, self._previous, self._dirty)
            # A profile may first acquire its stable account id without another
            # auth revision. Replacing both adapters invalidates all old async
            # callbacks even for that identity-only change.
            self.form.shutdown()
            self.tickets.shutdown()
            self.form = FeedbackForm(self.account, clock=self._clock)
            self.tickets = FeedbackTickets(self.account, clock=self._clock)
            self._submission_count = 0
            self._switch_owner(current_owner)
        else:
            # Preserve an edit made since the previous timer iteration before
            # session clients discard drafts on a credential rotation.
            session = (self.account._session_revision, self.account.base_url)
            if session != self._adapter_session:
                self._capture_drafts()
            form_changed = self.form.sync_session()
            tickets_changed = self.tickets.sync_session()
            # Credential rotation can change a session revision while keeping
            # the same stable account identity. Restore only that owner's draft.
            if form_changed or tickets_changed or session != self._adapter_session:
                self._adapter_session = session
                self._scan_generation += 1
                self._scan_pending.clear()
                self._scan_active.clear()
                self._selected_id = 0
                self._selected_detail = None
                self._detail_seen = None
                self._reset_sync()
                self._needs_publish = True
                self._apply_drafts()
        self._ingest_page()
        self._ingest_detail()
        if self.form.submission_count != self._submission_count:
            self._submission_count = self.form.submission_count
            self._dirty = True
            self.refresh(1)
            self.request_sync(force=True)
            if self.form.submission is not None:
                self.select(self.form.submission.id)
        if (self.tickets.reply_message == "Reply sent" and self.tickets.detail is not None
                and self.tickets._serials["reply"] != self._reply_serial):
            self._reply_result = self.tickets.detail
            self._reply_serial = self.tickets._serials["reply"]
            self.request_sync(force=True)
        self._capture_drafts()
        self._tick_sync()
        self._start_scan_workers()
        if self._dirty:
            self._persist()
        if self._needs_publish or self._current_status() != self._status_key:
            self._publish()

    def refresh(self, page: int | None = None) -> bool:
        """Explicitly refresh one list page; details are scanned at most twice in parallel."""
        if not self._network_ready():
            self.tickets.errors["list"] = "Sign in to view feedback"
            return False
        if self.tickets.busy("list") or self.retry_seconds > 0:
            return False
        started = self.tickets.refresh(page)
        if started:
            self._refresh_requested = True
            self._page_seen = None
            if not self._sync_active:
                self._scan_pending.clear()
                self._scan_active.clear()
                self._scan_generation += 1
            self._scan_error = ""
            self._needs_publish = True
        return started

    def select(self, ticket_id: int) -> bool:
        if not self._network_ready():
            self.tickets.errors["detail"] = "Sign in to view feedback"
            return False
        self._selected_id = int(ticket_id)
        self._selected_detail = None
        self._detail_seen = None
        self._needs_publish = True
        return self.tickets.select(self._selected_id)

    def refresh_detail(self) -> bool:
        return self._network_ready() and self.tickets.refresh_detail()

    def submit(self, kind: str | None = None, content: str | None = None) -> bool:
        if kind is not None:
            self.form.choose(kind)
        if content is not None:
            self.edit_compose(content)
        if not self._network_ready():
            self.form.message = "Sign in to send feedback"
            self.form.failed = True
            return False
        return self.form.submit()

    def reply(self, content: str | None = None) -> bool:
        if content is not None:
            self.edit_reply(content)
        return self._network_ready() and self.tickets.send_reply()

    def edit_compose(self, content: str) -> None:
        self.form.edit(content)
        self._state.compose_content = content
        self._dirty = True

    def edit_reply(self, content: str) -> None:
        self.tickets.edit_reply(content)
        if self._selected_id:
            self._state.reply_drafts[self._selected_id] = content
            self._dirty = True

    def mark_read(self, ticket_id: int, read: bool = True, *, message_id: int | None = None) -> bool:
        stored = self._state.tickets.get(int(ticket_id))
        if stored is None:
            return False
        if read:
            receipts = stored.read_admin_ids
            if message_id is None:
                receipts = receipts | stored.admin_ids
            elif message_id in stored.admin_ids:
                receipts = receipts | {message_id}
            next_row = replace(stored, read_admin_ids=receipts, forced_unread=False)
        else:
            next_row = replace(stored, forced_unread=True)
        if next_row == stored:
            return False
        self._state.tickets[int(ticket_id)] = next_row
        self._share_organization(int(ticket_id), next_row)
        self._dirty = True
        self._needs_publish = True
        return True

    def mark_unread(self, ticket_id: int) -> bool:
        return self.mark_read(ticket_id, False)

    def acknowledge_visible(self, ticket_id: int, admin_ids: tuple[int, ...]) -> bool:
        """Mark only support messages frozen during a completed reader draw.

        A newer reply can arrive between rendering and the UI command's timer
        turn; it must remain unread even if it is already cached by then.
        """
        stored = self._state.tickets.get(int(ticket_id))
        if stored is None:
            return False
        visible = frozenset(admin_ids) & stored.admin_ids
        changed = replace(stored, read_admin_ids=stored.read_admin_ids | visible,
                          forced_unread=False)
        if changed == stored:
            return False
        self._state.tickets[int(ticket_id)] = changed
        self._share_organization(int(ticket_id), changed)
        self._dirty = True
        self._needs_publish = True
        return True

    def mark_all_read(self) -> bool:
        changed = False
        for identity in tuple(self._state.tickets):
            changed = self.mark_read(identity) or changed
        return changed

    def archive(self, ticket_id: int, archived: bool = True) -> bool:
        identity = int(ticket_id)
        stored = self._state.tickets.get(identity)
        if stored is None or stored.archived == archived:
            return False
        self._state.tickets[identity] = replace(stored, archived=bool(archived))
        self._share_organization(identity, self._state.tickets[identity])
        self._dirty = True
        self._needs_publish = True
        return True

    def _share_organization(self, ticket_id: int, stored: StoredFeedbackTicket) -> None:
        for peer in self._peers():
            old = peer._state.tickets.get(ticket_id)
            if old is None:
                continue
            peer._state.tickets[ticket_id] = replace(
                old, read_admin_ids=old.read_admin_ids | stored.read_admin_ids,
                forced_unread=stored.forced_unread, archived=stored.archived)
            peer._dirty = True
            peer._needs_publish = True

    def retry_storage(self) -> None:
        self._storage_retry = True
        self._storage_retry_at = 0.0
        self._dirty = True
        self._needs_publish = True

    def shutdown(self) -> None:
        self._active = False
        self._capture_drafts()
        self._storage_retry = True
        self._storage_retry_at = 0.0
        self._persist()
        self.form.shutdown()
        self.tickets.shutdown()
        self._scan_pending.clear()
        self._sync_pending_pages.clear()
        self._pending_toasts.clear()
        _MAIL_CONTROLLERS.discard(self)

    def _switch_owner(self, owner: str) -> None:
        self._owner = owner
        self._adapter_session = (self.account._session_revision, self.account.base_url)
        cached = self._cached_owners.pop(owner, None)
        if cached is None:
            self._state = self.store.load(owner) if owner else FeedbackMailState()
            self._previous = self._state.copy()
            self._dirty = False
        else:
            self._state, self._previous, self._dirty = cached
        self._loaded = bool(owner)
        self._selected_id = 0
        self._selected_detail = None
        self._detail_seen = None
        self._page_seen = None
        self._scan_pending.clear()
        self._scan_active.clear()
        self._scan_generation += 1
        self._scan_error = ""
        self._scan_retry_at = 0.0
        self._scan_failures = 0
        self._scan_ticket_failures.clear()
        self._scan_ticket_retry_at.clear()
        self._reset_sync()
        self._storage_retry_at = 0.0
        self._storage_retry = False
        leader = self._sync_leader()
        if leader is not None and leader is not self:
            # Joining a viewport reuses observations that may still be waiting
            # for the leader's timer to persist; compose/reply drafts stay local.
            self._state.tickets.update(leader._state.tickets)
            self._last_synced_at = leader._last_synced_at
            self._has_synced = leader._has_synced
            self._sync_error = leader._sync_error
            self._sync_retry_at = leader._sync_retry_at
            self._scan_retry_at = leader._scan_retry_at
            self._scan_failures = leader._scan_failures
            self.tickets.page = leader.tickets.page
            self._page_seen = leader.tickets.page
        self._apply_drafts()
        self._publish()

    def _apply_drafts(self) -> None:
        self.form.choose(self._state.compose_kind)
        if not self.form.busy and self.form.content != self._state.compose_content:
            self.form.edit(self._state.compose_content)
        self.tickets.reply_drafts = dict(self._state.reply_drafts)
        if not self.form.busy:
            self.form.attachments = self._state.compose_attachments
        self.tickets.reply_attachments = dict(self._state.reply_attachments)

    def _capture_drafts(self) -> None:
        # A stale ticket callback may call its own sync_session before our next
        # tick. Its emptied/new-owner fields are not an intentional draft edit.
        if self.form._owner == self._adapter_session and (
                self.form.kind != self._state.compose_kind or self.form.content != self._state.compose_content):
            self._state.compose_kind = self.form.kind
            self._state.compose_content = self.form.content
            self._dirty = True
        if self.tickets._owner == self._adapter_session and self.tickets.reply_drafts != self._state.reply_drafts:
            self._state.reply_drafts = dict(self.tickets.reply_drafts)
            self._dirty = True
        if self.form._owner == self._adapter_session and self.form.attachments != self._state.compose_attachments:
            self._state.compose_attachments = self.form.attachments
            self._dirty = True
        if (self.tickets._owner == self._adapter_session
                and self.tickets.reply_attachments != self._state.reply_attachments):
            self._state.reply_attachments = dict(self.tickets.reply_attachments)
            self._dirty = True

    def _ingest_page(self) -> None:
        page = self.tickets.page
        if (page is None or page is self._page_seen or self.tickets.busy("list")
                or "list" in self.tickets.errors):
            return
        self._page_seen = page
        self._ingest_summary_page(page, scan=self._refresh_requested)
        self._refresh_requested = False

    def _ingest_summary_page(self, page: FeedbackTicketPage, *, scan: bool) -> None:
        for summary in page.tickets:
            old = self._state.tickets.get(summary.id)
            changed = old is None or old.checked_update_time != summary.update_time
            if old is None:
                self._state.tickets[summary.id] = StoredFeedbackTicket(summary)
            elif summary.update_time >= old.ticket.update_time:
                self._state.tickets[summary.id] = replace(old, ticket=summary)
            if old is None or (old.ticket != summary and summary.update_time >= old.ticket.update_time):
                self._dirty = True
                self._needs_publish = True
            if scan and changed:
                self._queue_scan(summary.id)

    def _queue_scan(self, ticket_id: int, *, priority: bool = False) -> None:
        leader = self._sync_leader()
        if leader is not None and leader is not self:
            leader._queue_scan(ticket_id, priority=priority)
            return
        if ticket_id in self._scan_pending or ticket_id in self._scan_active:
            return
        if self._clock() < self._scan_ticket_retry_at.get(ticket_id, 0.):
            return
        if priority:
            self._scan_pending.appendleft(ticket_id)
        else:
            self._scan_pending.append(ticket_id)

    def _ingest_detail(self) -> None:
        detail = self.tickets.detail
        if detail is None or detail.ticket.id != self.tickets.selected_id:
            return
        if detail is self._detail_seen:
            return
        detail = _merge_detail(self._selected_detail, detail)
        self.tickets.detail = detail
        self._detail_seen = detail
        self._selected_detail = detail
        self._needs_publish = True
        self._ingest_detail_value(detail)
        self._share_detail(detail)

    def _share_detail(self, detail: FeedbackTicketDetail) -> None:
        for peer in self._peers():
            peer._ingest_detail_value(detail)
            peer._update_selected_detail(detail)

    def _update_selected_detail(self, detail: FeedbackTicketDetail) -> None:
        if detail.ticket.id == self._selected_id and not self.tickets.busy("reply"):
            merged = _merge_detail(self._selected_detail, detail)
            self.tickets.detail = merged
            self._selected_detail = merged
            self._detail_seen = merged
            self._needs_publish = True

    def _ingest_detail_value(self, detail: FeedbackTicketDetail) -> None:
        identity = detail.ticket.id
        self._scan_ticket_failures.pop(identity, None)
        self._scan_ticket_retry_at.pop(identity, None)
        if not self._scan_ticket_retry_at and self._clock() >= self._scan_retry_at and self._scan_error:
            self._scan_error = ""
            self._needs_publish = True
        old = self._state.tickets.get(identity)
        if old is None:
            old = StoredFeedbackTicket(detail.ticket)
        baseline_known = bool(old.checked_update_time or old.admin_ids)
        admins = frozenset(message.id for message in detail.messages if _is_admin(message))
        new_admins = admins - old.admin_ids
        latest = _latest_message(detail.messages)
        if old.latest_message is not None and (latest is None
                or (latest.create_time, latest.id) < (old.latest_message.create_time, old.latest_message.id)):
            latest = old.latest_message
        summary = detail.ticket if detail.ticket.update_time >= old.ticket.update_time else old.ticket
        updated = replace(
            old, ticket=summary, latest_message=latest,
            admin_ids=old.admin_ids | admins,
            archived=False if new_admins else old.archived,
            checked_update_time=max(old.checked_update_time, detail.ticket.update_time))
        if updated == old and identity in self._state.tickets:
            return
        self._state.tickets[identity] = updated
        if baseline_known and new_admins:
            self._pending_toasts.append(FeedbackMailToast(identity, tuple(sorted(new_admins))))
        self._dirty = True
        self._needs_publish = True

    def _reset_sync(self) -> None:
        self._sync_generation += 1
        self._sync_active = False
        self._sync_thread = None
        self._sync_pending_pages.clear()
        self._sync_forced = False
        self._sync_next_at = 0.
        self._sync_retry_at = 0.
        self._last_synced_at = 0.
        self._has_synced = False
        self._sync_page_cursor = 2
        self._sync_ticket_cursor = 0
        self._sync_failures = 0
        self._sync_error = ""
        self._sync_started_at = -_FORCED_SYNC_MIN_SECONDS
        self._auth_rejected = False
        self._scan_retry_at = 0.
        self._scan_failures = 0
        self._scan_ticket_failures.clear()
        self._scan_ticket_retry_at.clear()
        self._pending_toasts.clear()
        self._reply_result = None
        self._reply_serial = 0

    def _tick_sync(self) -> None:
        if not self._network_ready():
            return
        leader = self._sync_leader(claim=self._auto_sync or self._sync_forced)
        if leader is not None and leader is not self:
            # Any still-live viewport can drive the common timer owner. Weak
            # ownership therefore needs no external heartbeat or surviving UI.
            if self._sync_forced:
                leader._sync_forced = True
                self._sync_forced = False
            leader._tick_sync()
            leader._start_scan_workers()
            return
        now = self._clock()
        if now < max(self._sync_retry_at, self._scan_retry_at):
            return
        peers = self._peers()
        interval = (_OPEN_SYNC_SECONDS if self._mailbox_open or any(peer._mailbox_open for peer in peers)
                    else _CLOSED_SYNC_SECONDS)
        if not self._sync_active:
            if not self._auto_sync and not self._sync_forced:
                return
            if self._sync_forced and now < self._sync_started_at + _FORCED_SYNC_MIN_SECONDS:
                return
            deadline = self._last_synced_at + interval if self._has_synced else 0.
            if not self._sync_forced and not self._sync_error and now < deadline:
                return
            self._sync_active = True
            self._sync_started_at = now
            self._sync_forced = False
            self._sync_error = ""
            self._sync_pending_pages = deque((1,))
            self._needs_publish = True
        if self._sync_thread is None and self._sync_pending_pages:
            self._start_sync_page(self._sync_pending_pages.popleft())
        elif not self._sync_pending_pages and self._sync_thread is None and not self.tickets.busy("list"):
            # Detail workers are deliberately independent from list polling.
            # A permanently malformed/404 conversation must never hold the
            # next page-one discovery hostage; worker slots and per-ticket
            # retry deadlines below provide the bounded detail retry path.
            self._sync_active = False
            self._last_synced_at = now
            self._has_synced = True
            self._sync_next_at = now + interval
            self._sync_failures = 0
            self._sync_error = ""
            self._needs_publish = True
            for peer in peers:
                peer._last_synced_at = now
                peer._has_synced = True
                peer._sync_error = ""
                peer._sync_retry_at = 0.
                peer._needs_publish = True

    def _start_sync_page(self, page: int) -> None:
        with self.account._session_lock:
            credential = self.account.backend_credential
            origin = self.account.base_url
            session_revision = self.account._session_revision
        if not credential:
            self._sync_active = False
            return
        request = _SyncPageRequest(self._owner, origin, credential, page,
                                    session_revision, self._sync_generation)
        self._sync_thread = Thread(target=self._sync_page, args=(request,),
                                   name="InfHeartOS-feedback-mail-sync", daemon=True)
        self._sync_thread.start()

    def _sync_page(self, request: _SyncPageRequest) -> None:
        result: FeedbackTicketPage | None = None
        error: Exception | None = None
        try:
            result = list_feedback_tickets(request.origin, request.credential, request.page)
        except Exception as exc:
            error = exc
        Timer.put(lambda: self._finish_sync_page(request, result, error))

    def _finish_sync_page(self, request: _SyncPageRequest, result: FeedbackTicketPage | None,
                          error: Exception | None) -> None:
        if (not self._active or request.owner_key != self._owner
                or request.owner_key != _owner_key(self.account)
                or request.origin != self.account.base_url
                or request.session_revision != self.account._session_revision
                or request.generation != self._sync_generation):
            return
        self._sync_thread = None
        if error is None and (result is None or result.page != request.page):
            error = ValueError("Feedback reply is malformed")
        if error is not None:
            logger.warning("Feedback mail synchronization failed (%s)", type(error).__name__)
            self._sync_failures += 1
            self._sync_retry_at = self._clock() + _retry_delay(error, self._sync_failures)
            self._sync_error = ("Too many requests; please try again shortly"
                                if isinstance(error, RateLimitedException) else
                                "Feedback conversations could not be refreshed. Try refreshing again.")
            self._sync_active = False
            self._sync_pending_pages.clear()
            self._needs_publish = True
            for peer in self._peers():
                peer._sync_error = self._sync_error
                peer._sync_retry_at = self._sync_retry_at
                peer._needs_publish = True
            if isinstance(error, (AuthFailedException, ToeknExpiredException)):
                self._reject_session(error)
            return
        if result is None:
            return
        self._ingest_summary_page(result, scan=True)
        for peer in self._peers():
            peer._ingest_summary_page(result, scan=False)
            if request.page == 1:
                peer._update_pagination_total(result)
        # Background discovery never changes the user's current manual page.
        # Refreshing only the total keeps Load more available for new pages.
        if request.page == 1:
            self._update_pagination_total(result)
            total = min(FEEDBACK_PAGE_MAX, max(1, (result.total + result.page_size - 1) // result.page_size))
            older_pages = min(_OLD_PAGES_PER_SYNC, total - 1)
            if self._sync_page_cursor > total:
                self._sync_page_cursor = 2
            for _ in range(older_pages):
                self._sync_pending_pages.append(self._sync_page_cursor)
                self._sync_page_cursor = 2 if self._sync_page_cursor >= total else self._sync_page_cursor + 1
            # Some backend deployments update replies without a new ticket
            # timestamp. Rotate bounded known threads even if summaries match.
            selected = tuple(sorted({peer._selected_id for peer in (self, *self._peers())
                                     if peer._selected_id in self._state.tickets}))[:_OLD_THREADS_PER_SYNC - 1]
            known = tuple(identity for identity in sorted(self._state.tickets) if identity not in selected)
            slots = _OLD_THREADS_PER_SYNC - len(selected)
            if known:
                for offset in range(min(slots, len(known))):
                    self._queue_scan(known[(self._sync_ticket_cursor + offset) % len(known)])
                self._sync_ticket_cursor = (self._sync_ticket_cursor + slots) % len(known)
            for identity in selected:
                self._queue_scan(identity, priority=True)

    def _update_pagination_total(self, first_page: FeedbackTicketPage) -> None:
        if self.tickets.busy("list"):
            return
        current = self.tickets.page
        if current is None:
            self.tickets.page = first_page
            self._page_seen = first_page
        elif current.total != first_page.total:
            updated = replace(current, total=first_page.total)
            self.tickets.page = updated
            if self._page_seen is current:
                self._page_seen = updated

    def _start_scan_workers(self) -> None:
        now = self._clock()
        for identity, deadline in tuple(self._scan_ticket_retry_at.items()):
            if now >= deadline:
                self._queue_scan(identity)
        available = 2 - sum(int(peer.tickets.busy("detail")) + int(peer.tickets.busy("reply"))
                            + len(peer._scan_threads) for peer in self._peers())
        available -= int(self.tickets.busy("detail")) + int(self.tickets.busy("reply"))
        if (not self._scan_pending or len(self._scan_threads) >= available or not self._network_ready()
                or self._clock() < max(self._scan_retry_at, self._sync_retry_at)):
            return
        try:
            with self.account._session_lock:
                credential = self.account.backend_credential
                origin = self.account.base_url
                session_revision = self.account._session_revision
        except (AttributeError, TypeError, ValueError):
            return
        while self._scan_pending and len(self._scan_threads) < available:
            identity = self._scan_pending.popleft()
            if identity in self._scan_active:
                continue
            self._scan_active.add(identity)
            self._scan_serial += 1
            request = _ScanRequest(self._owner, origin, credential, identity,
                                   self._scan_serial, session_revision, self._scan_generation)
            thread = Thread(target=self._scan_detail, args=(request,),
                            name="InfHeartOS-feedback-mail-scan", daemon=True)
            self._scan_threads[request.serial] = thread
            thread.start()

    def _scan_detail(self, request: _ScanRequest) -> None:
        result: FeedbackTicketDetail | None = None
        error: Exception | None = None
        try:
            result = fetch_feedback_ticket(request.origin, request.credential, request.ticket_id)
        except Exception as exc:
            error = exc
        Timer.put(lambda: self._finish_scan(request, result, error))

    def _finish_scan(self, request: _ScanRequest, result: FeedbackTicketDetail | None,
                     error: Exception | None) -> None:
        self._scan_threads.pop(request.serial, None)
        if (not self._active or request.owner_key != self._owner
                or request.owner_key != _owner_key(self.account)
                or request.origin != self.account.base_url
                or request.session_revision != self.account._session_revision
                or request.generation != self._scan_generation):
            return
        self._scan_active.discard(request.ticket_id)
        if error is None and (result is None or result.ticket.id != request.ticket_id):
            error = ValueError("Feedback reply is malformed")
        if error is not None:
            logger.warning("Feedback mail detail scan failed (%s)", type(error).__name__)
            self._scan_error = "Feedback conversations could not be refreshed. Try refreshing again."
            self._needs_publish = True
            if isinstance(error, RateLimitedException):
                self._scan_failures += 1
                self._scan_retry_at = max(self._scan_retry_at,
                                          self._clock() + _retry_delay(error, self._scan_failures))
                # Preserve this ticket for the service-level retry deadline;
                # 429 must not be retried by a forced refresh before then.
                self._scan_pending.appendleft(request.ticket_id)
                self._scan_error = "Too many requests; please try again shortly"
                for peer in self._peers():
                    peer._scan_retry_at = self._scan_retry_at
                    peer._scan_failures = self._scan_failures
                    peer._scan_error = self._scan_error
                    peer._needs_publish = True
            elif isinstance(error, (AuthFailedException, ToeknExpiredException)):
                self._reject_session(error)
            else:
                failures = self._scan_ticket_failures.get(request.ticket_id, 0) + 1
                self._scan_ticket_failures[request.ticket_id] = failures
                self._scan_ticket_retry_at[request.ticket_id] = (
                    self._clock() + _retry_delay(error, failures))
            return
        if result is not None and result.ticket.id == request.ticket_id:
            self._ingest_detail_value(result)
            self._share_detail(result)
            if self._clock() >= self._scan_retry_at and not self._scan_ticket_retry_at:
                self._scan_failures = 0
                self._scan_error = ""
            self._update_selected_detail(result)

    def _reject_session(self, error: AuthFailedException | ToeknExpiredException) -> None:
        # Stop all peer viewports immediately, even if the account handler's
        # asynchronous sign-out has not changed the public account fields yet.
        for controller in (self, *self._peers()):
            controller._auth_rejected = True
            controller._scan_pending.clear()
            controller._sync_pending_pages.clear()
            controller._sync_active = False
            controller._needs_publish = True
        self.account.on_session_rejected(error)

    def _persist(self) -> None:
        if (not self._loaded or not self._owner
                or self._clock() < self._storage_retry_at
                or (not self._dirty and not self._storage_retry)):
            return
        self._capture_drafts()
        if self._state.read_only:
            if not self._storage_retry:
                return
            loaded = self.store.load(self._owner)
            if loaded.read_only:
                self._state.storage_error = loaded.storage_error
                self._storage_retry = False
                return
            self._state.read_only = False
        try:
            result = self.store.save(self._owner, self._state, previous=self._previous)
        except (OSError, ValueError, TypeError, OverflowError, RecursionError):
            self._state.storage_error = SAVE_ERROR
            self._storage_retry_at = self._clock() + 5.0
            self._needs_publish = True
            logger.warning("Could not save feedback mail", exc_info=True)
            return
        if result.saved:
            self._state = result.state
            self._previous = self._state.copy()
            self._dirty = False
            self._apply_drafts()
            self._needs_publish = True
        else:
            # Do not replace in-memory unsaved text when a future/corrupt file
            # appeared since the last load; expose the read-only reason.
            self._state.read_only = True
            self._state.storage_error = result.state.storage_error
            self._needs_publish = True
        self._storage_retry = False
        self._storage_retry_at = 0.0

    def _network_ready(self) -> bool:
        return (self._active and not self._auth_rejected and self._owner not in {"", "guest"}
                and self._owner == _owner_key(self.account) and self.account.is_logged_in())
