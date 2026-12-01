"""Ordered access tiers and the verified membership mapping."""

from __future__ import annotations

from enum import IntEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .vip import VipState


class AccessTier(IntEnum):
    STANDARD = 0
    PRO = 1
    MAX = 2
    ULTRA = 3


_MEMBERSHIP_TIERS = {"VIP1": AccessTier.PRO}


def resolve_access_tier(vip: VipState | None) -> AccessTier:
    if vip is None or vip.effective_status != "ACTIVE":
        return AccessTier.STANDARD
    return _MEMBERSHIP_TIERS.get(vip.level, AccessTier.STANDARD)
