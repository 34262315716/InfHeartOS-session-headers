"""Membership state supplied by the add-on backend."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True)
class VipState:
    level: str
    status: str
    expires_at: datetime | None = None

    @classmethod
    def from_payload(cls, payload: dict | None) -> VipState | None:
        if not isinstance(payload, dict):
            return None
        level, status = payload.get("level"), payload.get("status")
        if level not in ("NONE", "VIP1", "VIP2", "VIP3") or status not in ("NONE", "ACTIVE", "EXPIRED"):
            return None
        expiry = payload.get("expiresAt")
        if expiry is None:
            return cls(level, status)
        if not isinstance(expiry, str):
            return None
        try:
            expires_at = datetime.fromisoformat(expiry)
        except ValueError:
            return None
        if expires_at.tzinfo is None:
            return None
        return cls(level, status, expires_at)

    @property
    def effective_status(self) -> str:
        if self.status == "ACTIVE" and self.expires_at is not None and self.expires_at <= datetime.now(UTC):
            return "EXPIRED"
        return self.status

    @property
    def allows_vip1(self) -> bool:
        return self.level == "VIP1" or self.effective_status != "ACTIVE"
