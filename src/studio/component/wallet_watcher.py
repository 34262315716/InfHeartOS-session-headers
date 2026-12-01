"""Once per frame: feed the account's refreshed balances to its usage history and publish one ``WalletView``.

The account center's wallet, the HUD battery and the viewport companion read
``app.wallet.view``, so they always show the same numbers. Balance changes seen
this frame (``changes``) let the companion react to spending and top-ups; the
first observation after start-up or an account switch only sets a baseline, so
nothing pops up for what happened while the add-on was closed.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from slimgui import imgui

from ..account import Account
from ..account.usage_ledger import BalanceChange, UsageLedger, UsagePlan, ReminderSettings
from ..account.wallet_view import WalletView, wallet_view
from ..cards.spending import set_plan_allowance as hold_card_charges
from ..permissions import set_plan_allowance as hold_agent_charges

if TYPE_CHECKING:
    from ..panels.app import AIStudio

# Unsaved history is written at most this often, and when the account changes.
_SAVE_SECONDS = 5.0


class WalletWatcher:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.view = WalletView(signed_in=False)
        self.changes: tuple[BalanceChange, ...] = ()
        self.ledger: UsageLedger | None = None
        self._frame = -1
        self._scope_key = ""
        self._baseline = True
        self._next_save = 0.0

    def tick(self) -> WalletView:
        """Observe this frame's balances once; later calls in the same frame return the same view."""
        frame = imgui.get_frame_count()
        if frame == self._frame:
            return self.view
        self._frame = frame
        account = self.app.state
        if not isinstance(account, Account):
            # Smoke hosts substitute the account with a namespace.
            self.changes = ()
            return self.view
        now = time.time()
        signed_in = account.is_logged_in()
        scope = account.session_scope if signed_in else None
        key = scope.cache_key if scope is not None else ""
        book = account.usage_book
        if key != self._scope_key:
            book.flush()
            self._scope_key, self._baseline = key, True
        ledger = book.ledger(key) if key else None
        self.ledger = ledger
        balance = account.tripo_balance
        credits = balance.available_credits if balance is not None else None
        frozen = balance.frozen_credits if balance is not None else None
        cp = account.genesis_cp
        changes: tuple[BalanceChange, ...] = ()
        if ledger is not None and (credits is not None or cp is not None):
            observed = tuple(ledger.observe(credits, cp, now))
            if self._baseline:
                self._baseline = False
            else:
                changes = observed
            if ledger.dirty and now >= self._next_save:
                self._next_save = now + _SAVE_SECONDS
                ledger.save()
        self.changes = changes
        loading = bool(account.credits_loading or account.account_balances_loading)
        self.view = wallet_view(signed_in=signed_in, loading=loading, credits=credits, cp=cp, frozen=frozen,
                                ledger=ledger, now=now)
        # "Ask before automatic charges": Agent and card charges past the plan's remainder ask first.
        plan = self.view.plan
        allowance = float(plan.remaining) if plan is not None and plan.overrun == "ask" else None
        hold_agent_charges(allowance)
        hold_card_charges(allowance)
        return self.view

    def set_plan(self, plan: UsagePlan) -> None:
        if self.ledger is not None:
            self.ledger.set_plan(plan)
            self._frame = -1

    def set_reminders(self, reminders: ReminderSettings) -> None:
        if self.ledger is not None:
            self.ledger.set_reminders(reminders)
            self._frame = -1

    def shutdown(self) -> None:
        hold_agent_charges(None)
        hold_card_charges(None)
        account = self.app.state
        if isinstance(account, Account):
            account.usage_book.flush()


__all__ = ["WalletWatcher"]
