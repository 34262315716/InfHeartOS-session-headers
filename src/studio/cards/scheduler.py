"""Task-local card state with bounded cloud slots and shared account reservations.

All entry points run on the host's main-thread TIMER. Generation workers retain
their existing queues; this scheduler grants permission before a child submits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import time
from uuid import uuid4

from ...logger import logger


FINAL_PHASES = frozenset({"ready", "preview", "error", "cancelled", "uncertain"})
CLOUD_PHASES = frozenset({"submitting", "running"})
WAIT_CLOUD = "Waiting for a local generation slot"
WAIT_TARGET = "Waiting for another refinement of this model"
ACCOUNT_CHANGED = "The signed-in account changed. Review this card again before spending."
_ACCOUNT_BUDGETS = {}


@dataclass(frozen=True)
class CardTaskSnapshot:
    id: str
    card_id: str
    title: str
    target_label: str
    phase: str
    queue_reason: str
    error: str
    message: str
    created_at: float
    finished_at: float
    progress: float | None
    estimated_credits: int | None
    spent_credits: int
    authorized_credits: float


@dataclass
class CardTask:
    id: str
    engine: object
    source_snapshot: object
    created_at: float = field(default_factory=time.time)
    finished_at: float = 0.
    queue_reason: str = ""
    pending_stage: str = ""
    cloud_stage: str = ""
    target_keys: frozenset = frozenset()
    target_locked: bool = False
    account_key: object = None
    snapshot_owner: object = None
    retained_snapshot: object = None
    pending_result: tuple = ()
    context_bound: bool = False
    # Presentation identity only; gateway authorization retains its own tokens.
    activity_attempt: int = 1

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def snapshot(self):
        engine = self.engine
        return CardTaskSnapshot(self.id, engine.card_id, engine.title, engine.target_label,
            engine.phase, self.queue_reason, engine.error, engine.message, self.created_at,
            self.finished_at, engine.progress, engine.estimated_credits, engine.spent_credits,
            engine.authorized_credits)

    def release_snapshot(self):
        owner, snapshot = self.snapshot_owner, self.retained_snapshot
        self.snapshot_owner = self.retained_snapshot = None
        if owner is not None:
            try:
                if snapshot is not None:
                    owner.release(snapshot)
            finally:
                owner.close()


class CreditReservations:
    """A conservative balance ceiling, never double-subtracting a server refresh."""
    def __init__(self):
        self.balance = None
        self.server_balance = None
        self.held = {}

    def observe(self, balance, *, authoritative=False):
        if type(balance) not in (int, float) or not math.isfinite(balance) or balance < 0:
            return
        if authoritative:
            # Only the account's own changed balance can credit a top-up. An
            # older prepared quote must never replenish locally reserved fees.
            if self.server_balance is not None and balance > self.server_balance and self.balance is not None:
                self.balance += balance - self.server_balance
            self.server_balance = balance
        self.balance = balance if self.balance is None else min(self.balance, balance)

    def available_for(self, task_id):
        if self.balance is None:
            return None
        return max(0, self.balance - sum(value for key, value in self.held.items() if key != task_id))

    def reserve(self, task_id, amount):
        available = self.available_for(task_id)
        if available is not None and amount > available:
            return False
        self.held[task_id] = amount
        return True

    def commit(self, task_id, amount):
        if amount > self.held.get(task_id, 0):
            raise ValueError("The card price exceeds its reserved credits")
        available = self.available_for(task_id)
        if available is not None and amount > available:
            raise ValueError("Insufficient credits after other card reservations")
        self.held[task_id] -= amount
        if self.balance is not None:
            self.balance = max(0, self.balance - amount)


class CardScheduler:
    def __init__(self, app, *, max_concurrent=2, account_key=None):
        self.app = app
        self.max_concurrent = max(1, min(8, int(max_concurrent)))
        self._account_key_override = account_key
        self._local_budget = CreditReservations()
        self.tasks = []
        self._by_engine = {}

    def account_key(self):
        if self._account_key_override is not None:
            return self._account_key_override()
        account = getattr(self.app, "state", None)
        token = getattr(account, "token", None)
        if not isinstance(token, str) or not token:
            return None
        scope = account.session_scope
        return (scope.cache_key if scope else "", str(getattr(account, "account_origin", "")), str(getattr(account, "account_id", "")),
                hashlib.sha256(token.encode("utf-8")).hexdigest())

    def _budget(self, key=None):
        key = self.account_key() if key is None else key
        return self._local_budget if key is None else _ACCOUNT_BUDGETS.setdefault(key, CreditReservations())

    def sync_account(self):
        account = getattr(self.app, "state", None)
        if account is not None:
            self._budget().observe(getattr(account, "credits", None), authoritative=True)

    def add(self, engine, snapshot, *, snapshot_owner=None, retained_snapshot=None):
        target = getattr(engine.refinement, "target", None) or {}
        scope = (target.get("document_id", ""), target.get("scene_id", snapshot.scene_identity))
        keys = frozenset((*scope, identifier) for identifier in target.get("object_ids", ())) if engine.is_refinement else frozenset()
        task = CardTask(uuid4().hex, engine, snapshot, target_keys=keys,
                        snapshot_owner=snapshot_owner, retained_snapshot=retained_snapshot)
        self.tasks.append(task)
        self._by_engine[id(engine)] = task
        engine._scheduler = self
        engine._spending_key = task.id
        return task

    def task_for(self, engine):
        return self._by_engine.get(id(engine))

    def observe_quote(self, engine, available):
        task = self.task_for(engine)
        if task is not None:
            # Bind quotes before any confirmation so switching accounts during
            # verification cannot submit a quote charged to the previous user.
            if task.account_key is None:
                task.account_key = self.account_key()
            self._budget(task.account_key).observe(available)

    def can_afford(self, engine, amount):
        task = self.task_for(engine)
        if task is None:
            return True
        if not task.context_bound and task.account_key is not None and task.account_key != self.account_key():
            return False
        available = self._budget(task.account_key).available_for(task.id)
        return available is None or available >= amount

    def _clear_queue(self, task):
        task.pending_stage = task.queue_reason = ""
        task.engine.queue_reason = ""

    def _settle(self, task):
        engine = task.engine
        if task.cloud_stage:
            child = getattr(engine.refinement, task.cloud_stage)
            if child.phase not in CLOUD_PHASES or engine._uncertain:
                task.cloud_stage = ""
        if engine.phase == "confirm" and not task.cloud_stage:
            # A new quote/insufficient balance can return a two-stage task to
            # review. Its unsubmitted remainder must not occupy either budget.
            # Keep the target lock: the same refinement may still continue.
            self._budget(task.account_key).held.pop(task.id, None)
            engine.release_spending()
        if engine.phase in FINAL_PHASES and not task.cloud_stage:
            task.target_locked = False
            self._budget(task.account_key).held.pop(task.id, None)
            engine.release_spending()
            if not task.finished_at:
                task.finished_at = time.time()
            # Cancelled/failed cards remain retryable. In particular, Forge
            # discards its materializing owner on cancel; this outer reference
            # must keep the exact frozen video frame alive until retry or close.
            if engine.phase in {"ready", "preview"}:
                task.release_snapshot()
        elif engine.phase not in FINAL_PHASES:
            task.finished_at = 0.

    @property
    def running_count(self):
        return sum(bool(task.cloud_stage) for task in self.tasks)

    @property
    def reserved_credits(self):
        return sum(self._budget().held.values())

    def _reason(self, task):
        if task.target_keys and any(other is not task and other.target_locked and
                bool(task.target_keys & other.target_keys) for other in self.tasks):
            return WAIT_TARGET
        return WAIT_CLOUD if self.running_count >= self.max_concurrent else ""

    def request_stage(self, engine, stage):
        task = self.task_for(engine)
        if task is None:
            return engine._submit_now(stage)
        if task.pending_stage or task.cloud_stage:
            return False
        self.sync_account()
        if not task.context_bound and task.account_key is not None and task.account_key != self.account_key():
            return engine._fail(ACCOUNT_CHANGED)
        if not task.context_bound:
            task.account_key = self.account_key()
        needed = engine.reservation_amount(stage)
        if not self._budget(task.account_key).reserve(task.id, needed):
            self._budget(task.account_key).held.pop(task.id, None)
            engine.release_spending()
            engine.phase, engine.error = "confirm", "Insufficient credits after other card reservations"
            return False
        reserved, reason = engine.reserve_spending(stage)
        if not reserved:
            self._budget(task.account_key).held.pop(task.id, None)
            engine.release_spending()
            engine.phase, engine.error = "confirm", reason
            return False
        for other in self.tasks:
            if other is not task:
                self._settle(other)
        if not task.context_bound:
            try:
                task.context_bound = engine.freeze_submission_context()
            except Exception as error:
                self._budget(task.account_key).held.pop(task.id, None)
                engine.release_spending()
                return engine._fail(error)
        task.pending_stage = stage
        engine.phase = "queued"
        return self._try_start(task)

    def _try_start(self, task):
        engine, stage = task.engine, task.pending_stage
        reason = self._reason(task)
        if reason:
            task.queue_reason = engine.queue_reason = reason
            engine.message = reason
            return True
        self._clear_queue(task)
        if not task.context_bound and task.account_key is not None and task.account_key != self.account_key():
            return engine._fail(ACCOUNT_CHANGED)
        self.sync_account()
        needed = engine.reservation_amount(stage)
        if not self._budget(task.account_key).reserve(task.id, needed):
            self._budget(task.account_key).held.pop(task.id, None)
            engine.release_spending()
            engine.phase, engine.error = "confirm", "Insufficient credits after other card reservations"
            return False
        reserved, reason = engine.reserve_spending(stage)
        if not reserved:
            self._budget(task.account_key).held.pop(task.id, None)
            engine.release_spending()
            engine.phase, engine.error = "confirm", reason
            return False
        # Queued quotes expire normally. No new price/consent is silently
        # inferred just because a cloud slot became free.
        required = ("image", "model") if engine.is_refinement and stage == "image" else (stage,)
        if not all(engine._fresh(name) for name in required):
            self._budget(task.account_key).held.pop(task.id, None)
            engine.authorized_credits = 0
            engine._restart_quotes(required)
            return True
        task.cloud_stage = stage
        task.target_locked = bool(task.target_keys)
        accepted = engine._submit_now(stage)
        if not accepted:
            task.cloud_stage = ""
            self._settle(task)
        return accepted

    def validate_dispatch(self, engine):
        task = self.task_for(engine)
        if task is None or task.cloud_stage == "":
            raise ValueError("This card task has no cloud execution slot")
        if not task.context_bound and task.account_key != self.account_key():
            raise ValueError(ACCOUNT_CHANGED)
        self.sync_account()
        price = engine._stage_prices.get(task.cloud_stage)
        available = self._budget(task.account_key).available_for(task.id)
        if price is None or available is not None and price > available:
            raise ValueError("Insufficient credits after other card reservations")
        policy = engine.spending_policy
        if policy.account_key != (task.account_key if task.context_bound else self.account_key()):
            raise ValueError(ACCOUNT_CHANGED)
        if policy.ledger is not None and price > policy.ledger.held.get(task.id, 0):
            raise ValueError("The card price exceeds its reserved authorization")

    def commit(self, engine, price):
        self.validate_dispatch(engine)
        task = self.task_for(engine)
        self._budget(task.account_key).commit(task.id, price)
        engine.spending_policy.commit(task.id, price)

    def poll(self):
        self.sync_account()
        for task in tuple(self.tasks):
            try:
                self._settle(task)
                task.engine.poll()
                self._settle(task)
            except Exception as error:
                logger.exception("Card task polling failed")
                task.engine._fail(error)
        # Stable creation order gives each independently authorized cast a
        # predictable queue without letting a blocked same-target task starve others.
        for task in tuple(self.tasks):
            if task.pending_stage and task.engine.phase == "queued":
                try:
                    self._try_start(task)
                except Exception as error:
                    logger.exception("Card queued task failed")
                    self._clear_queue(task)
                    task.engine._fail(error)

    def cancel(self, task):
        self._clear_queue(task)
        accepted = task.engine.cancel()
        self._budget(task.account_key).held.pop(task.id, None)
        task.engine.release_spending()
        self._settle(task)
        return accepted

    def discard_unstarted(self, task: CardTask) -> None:
        """Rollback only synchronous preparation, never submitted cloud work."""
        if task.cloud_stage or task.pending_stage or task.engine.spent_credits:
            raise ValueError("Cannot discard a card after submission")
        if task not in self.tasks:
            return
        try:
            task.engine.close()
        finally:
            self._budget(task.account_key).held.pop(task.id, None)
            task.engine.release_spending()
            task.release_snapshot()
            self.tasks.remove(task)
            self._by_engine.pop(id(task.engine), None)

    def retry(self, task):
        self._settle(task)
        if task.cloud_stage or task.engine._uncertain:
            return False
        self._clear_queue(task)
        # A new explicit retry may bind an unspent draft to the current login;
        # an already charged pipeline never migrates between accounts.
        if not task.context_bound and task.account_key != self.account_key() and task.engine.spent_credits:
            task.engine.error = ACCOUNT_CHANGED
            return False
        if not task.context_bound:
            task.account_key = self.account_key()
        if task.engine.spending_policy.account_key != task.account_key:
            # Explicit retry after signing in never migrates an old grant.
            from .spending import new_policy
            task.engine.spending_policy = new_policy(account_key=task.account_key)
            task.engine.fast_cast, task.engine.credit_limit = False, 0
        accepted = task.engine.retry()
        if accepted and task.engine.phase not in FINAL_PHASES:
            task.activity_attempt += 1
            task.finished_at = 0.
        return accepted

    def close(self):
        for task in self.tasks:
            try:
                self._clear_queue(task)
                try:
                    task.engine.close()
                finally:
                    self._budget(task.account_key).held.pop(task.id, None)
                    task.engine.release_spending()
                    task.release_snapshot()
            except Exception:
                logger.exception("Card task cleanup failed")
        self._by_engine.clear()
