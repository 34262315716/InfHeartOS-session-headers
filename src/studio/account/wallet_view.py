"""What the wallet surfaces show: balances, how long they last, the battery level and what needs saying.

The account center's wallet, the HUD battery and the viewport companion read
one ``WalletView`` built from the refreshed balances and the account's usage
ledger, so they always agree. Everything here is bpy-free.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from math import isinf

from .usage_ledger import PeriodUsage, ReminderSettings, UsageLedger

# Thirty days of runway or more is a full battery.
FULL_RUNWAY_DAYS = 30.0
LOW_LEVEL = .2
PLAN_WARNING = .8
TONES = ("ok", "low", "critical", "unknown", "off")
# What the companion speaks up about, most urgent first.
ALERTS = ("empty", "plan_100", "low", "cp_low", "plan_80")


@dataclass(frozen=True)
class WalletView:
    signed_in: bool
    loading: bool = False
    credits: Decimal | None = None
    cp: Decimal | None = None
    frozen: Decimal | None = None
    today: Decimal | None = None
    cp_today: Decimal | None = None
    average: Decimal | None = None
    runway: float | None = None  # days; inf without recent spending, None while learning
    cp_runway: float | None = None
    learning: bool = True
    level: float | None = None  # 0..1; None draws a grey full battery
    tone: str = "off"
    plan: PeriodUsage | None = None
    alerts: tuple[str, ...] = ()
    reminders: ReminderSettings = ReminderSettings()

    @property
    def runway_days(self) -> int | None:
        """Whole days the credits last, for display; None while learning or without spending."""
        if self.runway is None or isinf(self.runway):
            return None
        return int(self.runway)

    @property
    def cp_runway_days(self) -> int | None:
        if self.cp_runway is None or isinf(self.cp_runway):
            return None
        return int(self.cp_runway)


def wallet_view(*, signed_in: bool, loading: bool, credits: Decimal | None, cp: Decimal | None,
                frozen: Decimal | None, ledger: UsageLedger | None, now: float) -> WalletView:
    if not signed_in:
        return WalletView(signed_in=False, tone="off")
    reminders = ledger.reminders if ledger is not None else ReminderSettings()
    average = ledger.daily_average(now) if ledger is not None else None
    cp_average = ledger.cp_daily_average(now) if ledger is not None else None
    runway = UsageLedger.runway(credits, average)
    cp_runway = UsageLedger.runway(cp, cp_average)
    plan = ledger.period(now) if ledger is not None else None
    learning = average is None
    if plan is not None:
        level: float | None = max(0.0, 1.0 - plan.fraction)
    elif runway is not None:
        level = 1.0 if isinf(runway) else min(1.0, runway / FULL_RUNWAY_DAYS)
    elif credits is not None and credits <= 0:
        level = 0.0
    else:
        level = None
    if credits is None:
        tone = "unknown"
    elif credits <= 0 or (runway is not None and runway < 1) or (plan is not None and plan.fraction >= 1):
        tone = "critical"
    elif ((level is not None and level <= LOW_LEVEL)
          or (runway is not None and runway < reminders.runway_days)):
        tone = "low"
    elif level is None:
        tone = "unknown"
    else:
        tone = "ok"
    alerts = []
    if credits is not None and credits <= 0:
        alerts.append("empty")
    if plan is not None and reminders.plan:
        if plan.fraction >= 1:
            alerts.append("plan_100")
        elif plan.fraction >= PLAN_WARNING:
            alerts.append("plan_80")
    if (reminders.runway and credits is not None and credits > 0 and runway is not None
            and runway < reminders.runway_days):
        alerts.append("low")
    if reminders.cp and cp is not None and cp < reminders.cp_below:
        alerts.append("cp_low")
    alerts.sort(key=ALERTS.index)
    return WalletView(
        signed_in=True, loading=loading, credits=credits, cp=cp, frozen=frozen,
        today=ledger.spent_today(now) if ledger is not None else None,
        cp_today=ledger.cp_spent_today(now) if ledger is not None else None,
        average=average, runway=runway, cp_runway=cp_runway, learning=learning, level=level, tone=tone,
        plan=plan, alerts=tuple(alerts), reminders=reminders,
    )


def default_exchange_pack(costs: Mapping[int, Decimal], credits: Decimal | None, remembered: int) -> int:
    """The pack the exchange starts on: the remembered one, else 50, else the largest affordable; 0 for none.

    ``costs`` prices each pack in credits; an unknown balance keeps every pack selectable.
    """
    affordable = [pack for pack, cost in sorted(costs.items()) if credits is None or credits >= cost]
    if not affordable:
        return 0
    if remembered in affordable:
        return remembered
    if 50 in affordable:
        return 50
    return affordable[-1]


__all__ = ["ALERTS", "FULL_RUNWAY_DAYS", "TONES", "WalletView", "default_exchange_pack", "wallet_view"]
