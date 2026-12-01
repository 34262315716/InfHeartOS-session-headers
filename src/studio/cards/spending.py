"""Session-only spending consent shared by card executors, never persisted."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from uuid import uuid4


MODES = frozenset({"safe", "authorized", "unlimited"})
BUDGET_EXCEEDED = "This session's authorization is exhausted. Confirm this charge separately."
ACCOUNT_CHANGED = "The signed-in account changed. Review this card again before spending."
UNKNOWN_COST = "This usage-based request has no enforceable price ceiling. Confirm this request separately."
PLAN_EXCEEDED = "This charge would pass your usage plan's budget. Confirm it separately."

# What a usage plan set to "Ask before automatic charges" still allows; None holds nothing back.
# ``component/wallet_watcher`` sets it on the main thread each frame.
_plan_allowance: float | None = None


def set_plan_allowance(value: float | None) -> None:
    global _plan_allowance
    _plan_allowance = value if value is None or math.isfinite(value) else None


def exceeds_plan(amount: float | None) -> bool:
    """Whether an automatic charge of ``amount`` (None when unknown) must be confirmed under the usage plan."""
    left = _plan_allowance
    if left is None:
        return False
    return left <= 0 if amount is None else amount > left


def valid_limit(value):
    try:
        return type(value) in {int, float} and math.isfinite(value) and value >= 0
    except OverflowError:
        return False


@dataclass
class SpendingLedger:
    limit: float
    spent: float = 0
    held: dict = field(default_factory=dict)

    @property
    def reserved(self):
        return sum(self.held.values())

    @property
    def remaining(self):
        return max(0, self.limit - self.spent - self.reserved)

    def can_reserve(self, key, amount, *, limit=None):
        return valid_limit(amount) and self.spent + sum(value for owner, value in self.held.items() if owner != key) + amount <= (self.limit if limit is None else limit)

    def reserve(self, key, amount, *, explicit=False, limit=None):
        if not valid_limit(amount) or not explicit and not self.can_reserve(key, amount, limit=limit):
            return False
        self.held[key] = amount
        return True

    def release(self, key):
        self.held.pop(key, None)

    def commit(self, key, amount):
        if not valid_limit(amount) or amount > self.held.get(key, 0):
            raise ValueError("The card price exceeds its reserved authorization")
        self.held[key] -= amount
        self.spent += amount


@dataclass(frozen=True)
class SpendingPolicy:
    mode: str = "safe"
    account_key: object = None
    ledger: SpendingLedger | None = field(default=None, compare=False)
    limit: float | None = None
    id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError("Unknown card spending mode")
        if self.mode == "authorized" and (self.ledger is None or not valid_limit(self.limit)):
            raise ValueError("An authorization needs a finite session limit")

    def automatic(self, *, account_key, amount=None, key="", enforceable=True):
        """A read-only consent check. Reservation must still be atomic at dispatch."""
        if self.account_key != account_key:
            return False, ACCOUNT_CHANGED
        if exceeds_plan(amount if enforceable and valid_limit(amount) else None):
            return False, PLAN_EXCEEDED
        if self.mode == "unlimited":
            return True, ""
        if not enforceable or not valid_limit(amount):
            return False, UNKNOWN_COST
        if amount == 0:
            return True, ""
        if self.mode == "safe":
            return False, "Confirm this charge before continuing"
        allowed = self.ledger.can_reserve(key, amount, limit=self.limit)
        return allowed, "" if allowed else BUDGET_EXCEEDED

    def reserve(self, key, amount, *, account_key, explicit=False):
        if self.account_key != account_key:
            return False, ACCOUNT_CHANGED
        if not valid_limit(amount):
            return False, UNKNOWN_COST
        if self.ledger is not None and not self.ledger.reserve(key, amount, explicit=explicit, limit=self.limit):
            return False, BUDGET_EXCEEDED
        return True, ""

    def release(self, key):
        if self.ledger is not None:
            self.ledger.release(key)

    def commit(self, key, amount):
        if self.ledger is not None:
            self.ledger.commit(key, amount)

    def status(self, account_key):
        ledger = self.ledger
        return dict(mode=self.mode, limit=self.limit,
                    spent=ledger.spent if ledger else 0, reserved=ledger.reserved if ledger else 0,
                    remaining=max(0, self.limit - ledger.spent - ledger.reserved) if ledger else None, account_valid=self.account_key == account_key,
                    session_id=self.id)


def new_policy(mode="safe", limit=0, *, account_key=None, ledger=None):
    if mode not in MODES or not valid_limit(limit):
        raise ValueError("Card spending limits must be finite and non-negative")
    return SpendingPolicy(mode, account_key, (ledger or SpendingLedger(float(limit))) if mode == "authorized" else None,
                          float(limit) if mode == "authorized" else None)
