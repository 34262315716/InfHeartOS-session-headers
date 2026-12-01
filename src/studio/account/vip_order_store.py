"""Recoverable VIP1 purchase requests, stored per account and deployment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import UUID

from .vip_api import VIP1_PLAN_DAYS


PendingVipStatus = Literal["UNKNOWN", "PENDING", "REVIEW"]


@dataclass(frozen=True)
class PendingVipOrder:
    req_id: str
    plan_code: str
    status: PendingVipStatus = "UNKNOWN"


class VipOrderStore:
    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> PendingVipOrder | None:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        if not isinstance(data, dict) or data.get("schema") != 1:
            raise ValueError("Invalid saved VIP order")
        req_id, plan_code, status = data.get("reqId"), data.get("planCode"), data.get("status")
        if (not isinstance(req_id, str) or not isinstance(plan_code, str) or plan_code not in VIP1_PLAN_DAYS
                or status not in ("UNKNOWN", "PENDING", "REVIEW")):
            raise ValueError("Invalid saved VIP order")
        return PendingVipOrder(str(UUID(req_id)), plan_code, status)

    def save(self, order: PendingVipOrder) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": 1, "reqId": order.req_id, "planCode": order.plan_code, "status": order.status}
        handle = NamedTemporaryFile("w", dir=self._path.parent, encoding="utf-8", delete=False)
        temporary = Path(handle.name)
        try:
            with handle:
                json.dump(payload, handle)
            temporary.replace(self._path)
        finally:
            temporary.unlink(missing_ok=True)

    def clear(self) -> None:
        self._path.unlink(missing_ok=True)
