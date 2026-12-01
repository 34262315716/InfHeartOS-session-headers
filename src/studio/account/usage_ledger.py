"""Local usage history of one account on one server: what the wallet spent, when and on what.

Neither wallet offers a history the add-on can page through cheaply, so
spending is observed: every balance the account refreshes is compared with
the last one. A drop is spending, a rise is a top-up (or a refund). Tasks the
add-on submits add their quoted cost and kind, which splits the spending into
3D, image, video and CP exchanges; the rest (the website, other tools) is
"other". Genesis CP is observed the same way.

Days are local calendar days. Projections use the last seven complete days,
newer days weighing more, and stay unknown until three complete days were
tracked. The usage plan (none, a daily, weekly or monthly budget) and the
reminder settings are stored with the history, one JSON file per account and
server. Everything here is bpy-free.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
from threading import RLock
import time

from ...logger import logger

VERSION = 1
CATEGORIES = ("model", "image", "video", "exchange")
OTHER = "other"
PLAN_MODES = ("none", "day", "week", "month")
OVERRUN_MODES = ("remind", "ask")
# Complete days needed before anything is projected.
MIN_TRACKED_DAYS = 3
WINDOW_DAYS = 7
# Days of history kept on disk; the chart shows the last fourteen.
KEEP_DAYS = 62
# A drop this soon after a noted charge is that charge's kind.
_CHARGE_MATCH_SECONDS = 600.0
_KEEP_CHARGE_KEYS = 400
_ZERO = Decimal(0)


def _decimal(value: object) -> Decimal | None:
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return result if result.is_finite() else None


def local_day(now: float) -> date:
    return datetime.fromtimestamp(now).date()


@dataclass
class DayUsage:
    """One local day: credits and CP that left or arrived, and the quoted charges by kind."""

    spent: Decimal = _ZERO
    topped_up: Decimal = _ZERO
    cp_spent: Decimal = _ZERO
    cp_added: Decimal = _ZERO
    charges: dict[str, Decimal] = field(default_factory=dict)

    def to_dict(self) -> dict:
        data: dict = {}
        for name in ("spent", "topped_up", "cp_spent", "cp_added"):
            value = getattr(self, name)
            if value:
                data[name] = str(value)
        if self.charges:
            data["charges"] = {key: str(value) for key, value in sorted(self.charges.items()) if value}
        return data

    @classmethod
    def from_dict(cls, data: object) -> DayUsage:
        day = cls()
        if not isinstance(data, dict):
            return day
        for name in ("spent", "topped_up", "cp_spent", "cp_added"):
            value = _decimal(data.get(name))
            if value is not None and value >= 0:
                setattr(day, name, value)
        charges = data.get("charges")
        if isinstance(charges, dict):
            for key, raw in charges.items():
                value = _decimal(raw)
                if key in CATEGORIES and value is not None and value > 0:
                    day.charges[key] = value
        return day


@dataclass(frozen=True)
class UsagePlan:
    """How much the user means to spend: no limit, or a budget per day, week (from Monday) or month."""

    mode: str = "none"
    budget: Decimal = _ZERO
    overrun: str = "remind"

    @property
    def active(self) -> bool:
        return self.mode != "none" and self.budget > 0


@dataclass(frozen=True)
class ReminderSettings:
    """When the companion speaks up; each reminder can be switched off."""

    runway: bool = True
    runway_days: int = 3
    plan: bool = True
    cp: bool = True
    cp_below: int = 10
    spend_float: bool = True


@dataclass(frozen=True)
class BalanceChange:
    """A balance moved between two observations: negative is spending, positive a top-up."""

    currency: str  # "credits" or "cp"
    amount: Decimal
    category: str = ""  # the kind of the charge noted just before a drop


@dataclass(frozen=True)
class PeriodUsage:
    """The plan's current period: what it allows, what was used, and the projection to its end."""

    mode: str
    budget: Decimal
    used: Decimal
    days_left: int
    projected: Decimal | None
    overrun: str

    @property
    def fraction(self) -> float:
        return float(self.used / self.budget) if self.budget > 0 else 0.0

    @property
    def remaining(self) -> Decimal:
        return max(_ZERO, self.budget - self.used)


def _weights(count: int) -> tuple[float, ...]:
    if count <= 1:
        return (1.0,) * count
    return tuple(.7 + .6 * index / (count - 1) for index in range(count))


class UsageLedger:
    """The observed history of one account on one server; ``path`` None keeps it in memory."""

    def __init__(self, path: Path | None, *, clock: Callable[[], float] = time.time) -> None:
        self.path = path
        self._clock = clock
        self._lock = RLock()
        self.started: date | None = None
        self.last_credits: Decimal | None = None
        self.last_cp: Decimal | None = None
        self.days: dict[date, DayUsage] = {}
        self._charges: dict[str, tuple[date, str, Decimal]] = {}
        self._last_charge: tuple[str, float] | None = None
        self.plan = UsagePlan()
        self.reminders = ReminderSettings()
        self.dirty = False

    # ------------------------------------------------------------ persistence

    @classmethod
    def load(cls, path: Path, *, clock: Callable[[], float] = time.time) -> UsageLedger:
        ledger = cls(path, clock=clock)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return ledger
        except (OSError, ValueError):
            logger.warning("[Usage] unreadable usage history, starting a new one: %s", path.name)
            return ledger
        if not isinstance(data, dict) or data.get("version") != VERSION:
            return ledger
        ledger.started = _parse_day(data.get("started"))
        last = data.get("last") if isinstance(data.get("last"), dict) else {}
        ledger.last_credits = _decimal(last.get("credits"))
        ledger.last_cp = _decimal(last.get("cp"))
        days = data.get("days") if isinstance(data.get("days"), dict) else {}
        for key, value in days.items():
            day = _parse_day(key)
            if day is not None:
                ledger.days[day] = DayUsage.from_dict(value)
        charges = data.get("charges") if isinstance(data.get("charges"), dict) else {}
        for key, value in charges.items():
            if isinstance(value, list) and len(value) == 3:
                day, category, amount = _parse_day(value[0]), value[1], _decimal(value[2])
                if day is not None and category in CATEGORIES and amount is not None:
                    ledger._charges[str(key)] = (day, category, amount)
        plan = data.get("plan") if isinstance(data.get("plan"), dict) else {}
        budget = _decimal(plan.get("budget"))
        ledger.plan = UsagePlan(plan.get("mode") if plan.get("mode") in PLAN_MODES else "none",
                                budget if budget is not None and budget >= 0 else _ZERO,
                                plan.get("overrun") if plan.get("overrun") in OVERRUN_MODES else "remind")
        reminders = data.get("reminders") if isinstance(data.get("reminders"), dict) else {}
        ledger.reminders = _reminders_from(reminders)
        return ledger

    def to_dict(self) -> dict:
        with self._lock:
            return {
                "version": VERSION,
                "started": self.started.isoformat() if self.started else None,
                "last": {"credits": str(self.last_credits) if self.last_credits is not None else None,
                         "cp": str(self.last_cp) if self.last_cp is not None else None},
                "days": {day.isoformat(): usage.to_dict() for day, usage in sorted(self.days.items())},
                "charges": {key: [day.isoformat(), category, str(amount)]
                            for key, (day, category, amount) in self._charges.items()},
                "plan": {"mode": self.plan.mode, "budget": str(self.plan.budget), "overrun": self.plan.overrun},
                "reminders": {"runway": self.reminders.runway, "runway_days": self.reminders.runway_days,
                              "plan": self.reminders.plan, "cp": self.reminders.cp,
                              "cp_below": self.reminders.cp_below, "spend_float": self.reminders.spend_float},
            }

    def save(self) -> bool:
        """Write the history atomically; returns whether it was written."""
        if self.path is None:
            self.dirty = False
            return False
        with self._lock:
            payload = json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))
            self.dirty = False
        temporary = self.path.with_name(f".{self.path.name}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(payload, encoding="utf-8")
            os.replace(temporary, self.path)
        except OSError as exc:
            self.dirty = True
            logger.warning("[Usage] usage history could not be saved (%s)", type(exc).__name__)
            return False
        return True

    # ------------------------------------------------------------ recording

    def _day(self, day: date) -> DayUsage:
        usage = self.days.get(day)
        if usage is None:
            usage = self.days[day] = DayUsage()
        return usage

    def _prune(self, today: date) -> None:
        oldest = today - timedelta(days=KEEP_DAYS)
        for day in [day for day in self.days if day < oldest]:
            del self.days[day]
        if len(self._charges) > _KEEP_CHARGE_KEYS:
            for key in list(self._charges)[:len(self._charges) - _KEEP_CHARGE_KEYS]:
                del self._charges[key]

    def observe(self, credits: Decimal | None, cp: Decimal | None, now: float | None = None) -> list[BalanceChange]:
        """Compare refreshed balances with the last ones; the first observation is only a baseline."""
        now = self._clock() if now is None else now
        today = local_day(now)
        changes: list[BalanceChange] = []
        with self._lock:
            if self.started is None and (credits is not None or cp is not None):
                self.started = today
                self.dirty = True
            if credits is not None:
                previous, self.last_credits = self.last_credits, credits
                if previous is not None and credits != previous:
                    delta = credits - previous
                    usage = self._day(today)
                    category = ""
                    if delta < 0:
                        usage.spent += -delta
                        if self._last_charge is not None and now - self._last_charge[1] <= _CHARGE_MATCH_SECONDS:
                            category = self._last_charge[0]
                            self._last_charge = None
                    else:
                        usage.topped_up += delta
                    changes.append(BalanceChange("credits", delta, category))
                if previous != credits:
                    self.dirty = True
            if cp is not None:
                previous, self.last_cp = self.last_cp, cp
                if previous is not None and cp != previous:
                    delta = cp - previous
                    usage = self._day(today)
                    if delta < 0:
                        usage.cp_spent += -delta
                    else:
                        usage.cp_added += delta
                    changes.append(BalanceChange("cp", delta))
                if previous != cp:
                    self.dirty = True
            if changes:
                self._prune(today)
        return changes

    def note_charge(self, key: str, category: str, amount: Decimal | float | int | None,
                    now: float | None = None, *, settled: bool = False) -> bool:
        """Count a task once and replace its estimate when settlement arrives."""
        value = _decimal(amount)
        if not key or category not in CATEGORIES or value is None or value < 0 or (value == 0 and not settled):
            return False
        now = self._clock() if now is None else now
        today = local_day(now)
        with self._lock:
            previous = self._charges.get(key)
            if previous is not None:
                day, previous_category, previous_value = previous
                if not settled or previous_category != category or previous_value == value:
                    return False
                usage = self._day(day)
                total = usage.charges.get(category, _ZERO) - previous_value + value
                if total > 0:
                    usage.charges[category] = total
                else:
                    usage.charges.pop(category, None)
                self._charges[key] = (day, category, value)
                self.dirty = True
                return True
            if self.started is None:
                self.started = today
            self._charges[key] = (today, category, value)
            if value > 0:
                usage = self._day(today)
                usage.charges[category] = usage.charges.get(category, _ZERO) + value
                if not settled:
                    self._last_charge = (category, now)
            self.dirty = True
            self._prune(today)
        return True

    def drop_charge(self, key: str) -> bool:
        """A noted task failed or was cancelled before it was charged."""
        with self._lock:
            entry = self._charges.pop(key, None)
            if entry is None:
                return False
            day, category, amount = entry
            if self._last_charge is not None and self._last_charge[0] == category:
                self._last_charge = None
            usage = self.days.get(day)
            if usage is not None and category in usage.charges and amount > 0:
                left = usage.charges[category] - amount
                if left > 0:
                    usage.charges[category] = left
                else:
                    del usage.charges[category]
            self.dirty = True
        return True

    def set_plan(self, plan: UsagePlan) -> None:
        if plan.mode not in PLAN_MODES or plan.overrun not in OVERRUN_MODES or plan.budget < 0:
            raise ValueError("Invalid usage plan")
        with self._lock:
            if plan != self.plan:
                self.plan, self.dirty = plan, True

    def set_reminders(self, reminders: ReminderSettings) -> None:
        with self._lock:
            reminders = _reminders_from(reminders.__dict__)
            if reminders != self.reminders:
                self.reminders, self.dirty = reminders, True

    # ------------------------------------------------------------ reading

    def tracked_days(self, now: float | None = None) -> int:
        """Complete days since the first observation (today is not complete)."""
        now = self._clock() if now is None else now
        if self.started is None:
            return 0
        return max(0, (local_day(now) - self.started).days)

    def _window(self, now: float) -> list[DayUsage]:
        today = local_day(now)
        count = min(WINDOW_DAYS, self.tracked_days(now))
        empty = DayUsage()
        return [self.days.get(today - timedelta(days=offset), empty) for offset in range(count, 0, -1)]

    def _average(self, now: float, pick: Callable[[DayUsage], Decimal]) -> Decimal | None:
        with self._lock:
            if self.tracked_days(now) < MIN_TRACKED_DAYS:
                return None
            window = self._window(now)
        weights = _weights(len(window))
        total = sum((Decimal(str(weight)) * pick(day) for weight, day in zip(weights, window)), _ZERO)
        return total / Decimal(str(sum(weights)))

    def daily_average(self, now: float | None = None) -> Decimal | None:
        """Weighted average credits spent per day over the last complete week; None while learning."""
        return self._average(self._clock() if now is None else now, lambda day: day.spent)

    def cp_daily_average(self, now: float | None = None) -> Decimal | None:
        return self._average(self._clock() if now is None else now, lambda day: day.cp_spent)

    @staticmethod
    def runway(balance: Decimal | None, average: Decimal | None) -> float | None:
        """Days ``balance`` lasts at ``average`` a day: inf without recent spending, None while unknown."""
        if balance is None or average is None:
            return None
        if balance <= 0:
            return 0.0
        if average <= 0:
            return float("inf")
        return float(balance / average)

    def spent_today(self, now: float | None = None) -> Decimal:
        now = self._clock() if now is None else now
        with self._lock:
            usage = self.days.get(local_day(now))
            return usage.spent if usage is not None else _ZERO

    def cp_spent_today(self, now: float | None = None) -> Decimal:
        now = self._clock() if now is None else now
        with self._lock:
            usage = self.days.get(local_day(now))
            return usage.cp_spent if usage is not None else _ZERO

    def history(self, days: int = 14, now: float | None = None) -> list[tuple[date, Decimal]]:
        """Credits spent on each of the last ``days`` days, oldest first, today last."""
        now = self._clock() if now is None else now
        today = local_day(now)
        with self._lock:
            return [(day, self.days[day].spent if day in self.days else _ZERO)
                    for day in (today - timedelta(days=offset) for offset in range(days - 1, -1, -1))]

    def categories(self, days: int = 7, now: float | None = None) -> dict[str, Decimal]:
        """Spending of the last ``days`` days by kind; "other" is what no noted task explains."""
        now = self._clock() if now is None else now
        today = local_day(now)
        totals = {category: _ZERO for category in CATEGORIES}
        spent = _ZERO
        with self._lock:
            for offset in range(days):
                usage = self.days.get(today - timedelta(days=offset))
                if usage is None:
                    continue
                spent += usage.spent
                for category, amount in usage.charges.items():
                    totals[category] += amount
        totals[OTHER] = max(_ZERO, spent - sum(totals.values(), _ZERO))
        return totals

    def period(self, now: float | None = None) -> PeriodUsage | None:
        """The plan's current period, or None without a plan."""
        plan = self.plan
        if not plan.active:
            return None
        now = self._clock() if now is None else now
        today = local_day(now)
        if plan.mode == "day":
            start, end = today, today
        elif plan.mode == "week":
            start = today - timedelta(days=today.weekday())
            end = start + timedelta(days=6)
        else:
            start = today.replace(day=1)
            end = (start.replace(year=start.year + 1, month=1) if start.month == 12
                   else start.replace(month=start.month + 1)) - timedelta(days=1)
        with self._lock:
            used = sum((usage.spent for day, usage in self.days.items() if start <= day <= today), _ZERO)
        days_left = (end - today).days
        average = self.daily_average(now)
        projected = used + average * days_left if average is not None and days_left > 0 else (
            used if days_left == 0 else None)
        return PeriodUsage(plan.mode, plan.budget, used, days_left, projected, plan.overrun)


def _parse_day(value: object) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _reminders_from(data: dict) -> ReminderSettings:
    default = ReminderSettings()

    def flag(name: str) -> bool:
        value = data.get(name)
        return value if isinstance(value, bool) else getattr(default, name)

    def count(name: str, low: int, high: int) -> int:
        value = data.get(name)
        if isinstance(value, bool) or not isinstance(value, int):
            return getattr(default, name)
        return min(high, max(low, value))

    return ReminderSettings(runway=flag("runway"), runway_days=count("runway_days", 1, 30), plan=flag("plan"),
                            cp=flag("cp"), cp_below=count("cp_below", 1, 1000), spend_float=flag("spend_float"))


class UsageBook:
    """One ledger per account and server under ``root``; the active one stays loaded."""

    def __init__(self, root: Path | None, *, clock: Callable[[], float] = time.time) -> None:
        self.root = root
        self._clock = clock
        self._lock = RLock()
        self._key = ""
        self._ledger: UsageLedger | None = None

    def path(self, key: str) -> Path | None:
        return self.root / f"{key}.json" if self.root is not None and key else None

    def ledger(self, key: str) -> UsageLedger | None:
        """The ledger of ``key`` (an account scope's cache key); switching saves the previous one."""
        if not key:
            return None
        with self._lock:
            if key == self._key and self._ledger is not None:
                return self._ledger
            if self._ledger is not None and self._ledger.dirty:
                self._ledger.save()
            path = self.path(key)
            self._ledger = UsageLedger.load(path, clock=self._clock) if path is not None else UsageLedger(
                None, clock=self._clock)
            self._key = key
            return self._ledger

    @property
    def active(self) -> UsageLedger | None:
        return self._ledger

    def note_charge(self, key: str, charge_key: str, category: str, amount: Decimal | float | int | None,
                    *, settled: bool = False) -> None:
        """Record a submitted task for its account; another account's history is saved at once."""
        if not key:
            return
        with self._lock:
            if key == self._key and self._ledger is not None:
                self._ledger.note_charge(charge_key, category, amount, settled=settled)
                return
            path = self.path(key)
            other = UsageLedger.load(path, clock=self._clock) if path is not None else None
            if other is not None and other.note_charge(charge_key, category, amount, settled=settled):
                other.save()

    def drop_charge(self, key: str, charge_key: str) -> None:
        with self._lock:
            if key == self._key and self._ledger is not None:
                self._ledger.drop_charge(charge_key)
                return
            path = self.path(key)
            other = UsageLedger.load(path, clock=self._clock) if path is not None and key else None
            if other is not None and other.drop_charge(charge_key):
                other.save()

    def flush(self) -> None:
        with self._lock:
            if self._ledger is not None and self._ledger.dirty:
                self._ledger.save()


__all__ = ["BalanceChange", "CATEGORIES", "DayUsage", "OTHER", "OVERRUN_MODES", "PLAN_MODES", "PeriodUsage",
           "ReminderSettings", "UsageBook", "UsageLedger", "UsagePlan", "local_day"]
