"""Presentation snapshot of the Tripo account for the account center card.

The card is drawn every frame, so it reads one immutable
:class:`TripoAccountView` built from plain ``Account`` fields (no network,
no ``bpy``): whether Tripo issued app credentials for the region, the
device-authorization progress, the connected key and wallet, and the
developers site for top-ups. Credits use up to two decimal places, omitting
trailing zeros. Texts stay message ids here; the card translates them.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from .auth_providers.tripo_web import DENIED_MESSAGE, EXPIRED_MESSAGE
from .tripo_dcc import TripoBalance, developers_url
from .tripo_dcc.device_auth import (
    STATE_APPROVED,
    STATE_DENIED,
    STATE_EXPIRED,
    STATE_FAILED,
    STATE_STARTING,
    STATE_WAITING,
)

if TYPE_CHECKING:
    from .core import Account

_CLIENT_TAIL_CHARS = 6
_CREDITS_QUANTUM = Decimal("0.01")

FAILED_MESSAGE = "Tripo authorization failed: {error}"

# Flow outcomes worth a line under the sign-in button; approval and
# cancellation need no explanation. ``{error}`` is the adapter / transport text.
OUTCOME_MESSAGES: dict[str, str] = {
    STATE_DENIED: DENIED_MESSAGE,
    STATE_EXPIRED: EXPIRED_MESSAGE,
    STATE_FAILED: FAILED_MESSAGE,
}


def format_credits(amount: Decimal | None) -> str:
    """Up to two decimal places without trailing zeros; empty while the wallet is unknown."""
    if amount is None:
        return ""
    return format(amount.quantize(_CREDITS_QUANTUM), "f").rstrip("0").rstrip(".")


def format_remaining(seconds: float) -> str:
    """``m:ss`` for the authorization window."""
    whole = max(0, int(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


def client_tail(client_id: str) -> str:
    return client_id[-_CLIENT_TAIL_CHARS:] if client_id else ""


@dataclass(frozen=True)
class TripoAccountView:
    available: bool  # app credentials exist for the chosen region / environment
    signed_in: bool
    starting: bool  # device code requested, browser not open yet
    waiting: bool  # code shown, polling for the browser approval
    connecting: bool  # approved in the browser, key being checked against the wallet and stored
    user_code: str
    verification_url: str
    remaining: str  # ``m:ss`` left to approve, empty when not waiting
    outcome: str  # STATE_DENIED / STATE_EXPIRED / STATE_FAILED of the last attempt, else empty
    outcome_error: str  # adapter / transport text behind STATE_FAILED
    key_name: str
    client_tail: str
    user_id: int
    region: str
    env: str
    balance_text: str  # up to two decimals, empty while unknown
    frozen_text: str
    balance_loading: bool
    developers_url: str

    @property
    def busy(self) -> bool:
        """A device authorization is in progress; sign-in must not start another."""
        return self.starting or self.waiting or self.connecting

    @property
    def relevant(self) -> bool:
        """Whether the account center should show the Tripo card at all.

        Tripo models always pay with the Tripo key, so the card is only pointless
        where Tripo issued no app credentials and nothing is signed in or running.
        """
        return self.available or self.signed_in or self.busy

    @classmethod
    def from_account(cls, account: "Account", now: float) -> "TripoAccountView":
        flow = account.tripo_login.flow
        region, env = account.tripo_region, account.tripo_env
        record = account.tripo_record
        balance: TripoBalance | None = account.tripo_balance
        signed_in = account.tripo_logged_in
        state = flow.state
        starting = state == STATE_STARTING
        waiting = state == STATE_WAITING
        connecting = state == STATE_APPROVED and not signed_in
        outcome = state if (not signed_in and state in OUTCOME_MESSAGES) else ""
        # The wallet response is authoritative; the stored record covers the
        # moment between restoring the key and the first balance reply.
        client_id, user_id = "", 0
        if signed_in and balance is not None:
            client_id, user_id = balance.client_id, balance.user_id
        elif signed_in and record is not None:
            client_id, user_id = record.client_id, record.user_id
        return cls(
            available=account.tripo_login.is_available(),
            signed_in=signed_in,
            starting=starting,
            waiting=waiting,
            connecting=connecting,
            user_code=flow.user_code if waiting else "",
            verification_url=flow.verification_url if waiting else "",
            remaining=format_remaining(flow.remaining(now)) if waiting else "",
            outcome=outcome,
            outcome_error=flow.error if outcome == STATE_FAILED else "",
            key_name=record.key_name if (record is not None and signed_in) else "",
            client_tail=client_tail(client_id),
            user_id=user_id,
            region=region,
            env=env,
            balance_text=format_credits(balance.available_credits) if (signed_in and balance is not None) else "",
            frozen_text=format_credits(balance.frozen_credits) if (signed_in and balance is not None) else "",
            balance_loading=bool(account.credits_loading) if signed_in else False,
            developers_url=developers_url(region, env),
        )


__all__ = [
    "FAILED_MESSAGE",
    "OUTCOME_MESSAGES",
    "TripoAccountView",
    "client_tail",
    "format_credits",
    "format_remaining",
]
