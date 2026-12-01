"""State of one Tripo device authorization (doc §4.05), independent of threads and UI.

``idle → starting → waiting → approved | denied | expired | failed``. The flow
object only records transitions driven by the caller: :meth:`begin` with the
device code the adapter issued, :meth:`apply` with each token poll, and
:meth:`fail` for transport errors. Time is passed in so the UI can render the
remaining window and tests can pin the clock. ``slow_down`` doubles the poll
interval, as the platform asks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .client import (
    DEVICE_APPROVED,
    DEVICE_DENIED,
    DEVICE_EXPIRED,
    DEVICE_PENDING,
    DEVICE_SLOW_DOWN,
    DeviceCode,
    DeviceTokenResult,
)

STATE_IDLE = "idle"
STATE_STARTING = "starting"  # device code requested, browser not open yet
STATE_WAITING = "waiting"  # browser open, polling for approval
STATE_APPROVED = "approved"
STATE_DENIED = "denied"
STATE_EXPIRED = "expired"
STATE_FAILED = "failed"
STATE_CANCELLED = "cancelled"

TERMINAL_STATES = frozenset({STATE_APPROVED, STATE_DENIED, STATE_EXPIRED, STATE_FAILED, STATE_CANCELLED})
ACTIVE_STATES = frozenset({STATE_STARTING, STATE_WAITING})

MIN_INTERVAL_SECONDS = 1.0
MAX_INTERVAL_SECONDS = 60.0


@dataclass
class DeviceAuthFlow:
    state: str = STATE_IDLE
    code: DeviceCode | None = None
    interval: float = 5.0
    started_at: float = 0.0
    deadline: float = 0.0
    next_poll_at: float = 0.0
    api_key: str = ""  # set on approval; the consumer moves it to durable storage and clears it
    key_name: str = ""
    error: str = ""
    polls: int = field(default=0)

    # Transitions -----------------------------------------------------------
    def start(self) -> None:
        self.reset()
        self.state = STATE_STARTING

    def begin(self, code: DeviceCode, now: float) -> None:
        """The adapter issued ``code``; the browser is about to open."""
        self.code = code
        self.interval = max(MIN_INTERVAL_SECONDS, float(code.interval))
        self.started_at = now
        self.deadline = now + float(code.expires_in)
        self.next_poll_at = now + self.interval
        self.state = STATE_WAITING

    def apply(self, result: DeviceTokenResult, now: float) -> str:
        """Record one ``/cli/device/token`` poll; returns the new state."""
        if self.state != STATE_WAITING:
            return self.state
        self.polls += 1
        if result.status == DEVICE_APPROVED:
            self.api_key = result.api_key
            self.key_name = result.key_name
            self.state = STATE_APPROVED
        elif result.status == DEVICE_DENIED:
            self.state = STATE_DENIED
        elif result.status == DEVICE_EXPIRED:
            self.state = STATE_EXPIRED
        elif result.status == DEVICE_SLOW_DOWN:
            self.interval = min(MAX_INTERVAL_SECONDS, self.interval * 2)
            self.next_poll_at = now + self.interval
        elif result.status == DEVICE_PENDING:
            self.next_poll_at = now + self.interval
            if now >= self.deadline:
                self.state = STATE_EXPIRED
        return self.state

    def fail(self, message: str) -> None:
        """Transport / adapter failure; an approval whose key failed the wallet check also ends here."""
        if self.state in TERMINAL_STATES and self.state != STATE_APPROVED:
            return
        self.error = message
        self.state = STATE_FAILED

    def cancel(self) -> None:
        if self.state in ACTIVE_STATES or self.state == STATE_IDLE:
            self.state = STATE_CANCELLED

    def reset(self) -> None:
        self.state = STATE_IDLE
        self.code = None
        self.interval = 5.0
        self.started_at = 0.0
        self.deadline = 0.0
        self.next_poll_at = 0.0
        self.api_key = ""
        self.key_name = ""
        self.error = ""
        self.polls = 0

    # Queries ---------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES

    @property
    def finished(self) -> bool:
        return self.state in TERMINAL_STATES

    def due(self, now: float) -> bool:
        return self.state == STATE_WAITING and now >= self.next_poll_at

    def remaining(self, now: float) -> float:
        return max(0.0, self.deadline - now) if self.state == STATE_WAITING else 0.0

    @property
    def user_code(self) -> str:
        return self.code.user_code if self.code is not None else ""

    @property
    def verification_url(self) -> str:
        return self.code.verification_url_complete if self.code is not None else ""


__all__ = [
    "ACTIVE_STATES",
    "DeviceAuthFlow",
    "STATE_APPROVED",
    "STATE_CANCELLED",
    "STATE_DENIED",
    "STATE_EXPIRED",
    "STATE_FAILED",
    "STATE_IDLE",
    "STATE_STARTING",
    "STATE_WAITING",
    "TERMINAL_STATES",
]
