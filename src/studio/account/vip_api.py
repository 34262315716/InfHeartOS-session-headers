"""Signed VIP requests to the add-on backend."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from requests import Response

from .auth_session import decimal_or_none
from .backend_errors import backend_error
from .network import get_signed_session
from .vip import VipState
from ..core.exception import StudioException

if TYPE_CHECKING:
    from .credential import Credential


VipRedeemStatus = Literal["IDLE", "PENDING", "SUCCESS", "FAILED"]
VipOrderStatus = Literal["PENDING", "SUCCESS", "FAILED", "REVIEW"]
VIP1_PLAN_DAYS = {"VIP1_MONTH": 30, "VIP1_QUARTER": 90, "VIP1_YEAR": 365}
_REDEEM_CODE = re.compile(r"VIP[0-9A-F]{32}")
_REQUEST_TIMEOUT = 10
_PURCHASE_TIMEOUT = 30


@dataclass(frozen=True)
class Vip1Plan:
    code: str
    days: int
    purchase_enabled: bool
    reference_price: Decimal | None = None


@dataclass(frozen=True)
class VipOrder:
    req_id: str
    plan_code: str
    status: VipOrderStatus
    reason: str = ""
    credits_consumed: Decimal | None = None


class VipPurchaseRejected(StudioException):
    """The purchase endpoint explicitly refused a submission."""

    def __init__(self, error: StudioException) -> None:
        super().__init__(str(error))
        self.error = error


def normalize_vip_code(code: str) -> str:
    normalized = code.strip().replace("-", "").upper()
    return normalized if len(code) <= 100 and _REDEEM_CODE.fullmatch(normalized) else ""


def _vip_data(response: Response, *, purchase: bool = False) -> dict | list:
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, dict) or type(body.get("code")) is not int:
        raise ValueError("Invalid VIP response")
    error = backend_error(body)
    if error is not None:
        if purchase and body["code"] in (-1, -6):
            raise VipPurchaseRejected(error)
        raise error
    data = body.get("data")
    if not isinstance(data, (dict, list)):
        raise ValueError("Missing VIP response data")
    return data


def redeem_vip(base_url: str, credential: Credential, code: str, req_id: str) -> VipState:
    response = get_signed_session().post(
        f"{base_url.rstrip('/')}/v1/vip/redeem",
        headers=credential.headers(),
        auth=credential.auth,
        json={"code": code, "reqId": req_id},
        timeout=_REQUEST_TIMEOUT,
    )
    data = _vip_data(response)
    if not isinstance(data, dict) or data.get("status") != "SUCCESS" or not isinstance(data.get("changeId"), str):
        raise ValueError("Invalid VIP redemption receipt")
    vip = VipState.from_payload(data.get("vip"))
    if vip is None:
        raise ValueError("Missing redeemed VIP state")
    return vip


def list_vip1_plans(base_url: str, credential: Credential) -> tuple[Vip1Plan, ...]:
    data = _vip_data(get_signed_session().get(
        f"{base_url.rstrip('/')}/v1/vip/plans",
        headers=credential.headers(), auth=credential.auth, timeout=_REQUEST_TIMEOUT,
    ))
    if not isinstance(data, list):
        raise ValueError("Invalid VIP plans")
    plans: dict[str, Vip1Plan] = {}
    for item in data:
        if not isinstance(item, dict) or item.get("level") != "VIP1":
            continue
        code = item.get("planCode")
        days = VIP1_PLAN_DAYS.get(code) if isinstance(code, str) else None
        enabled = item.get("purchaseEnabled")
        if (days is None or item.get("days") != days or item.get("period") != code.removeprefix("VIP1_")
                or not isinstance(enabled, bool) or code in plans):
            raise ValueError("Invalid VIP1 plan")
        reference_price = decimal_or_none(item.get("referencePrice"))
        plans[code] = Vip1Plan(code, days, enabled, reference_price)
    return tuple(plans[code] for code in VIP1_PLAN_DAYS if code in plans)


def _parse_order(data: dict | list, req_id: str, plan_code: str) -> VipOrder:
    if not isinstance(data, dict):
        raise ValueError("Invalid VIP order")
    reply_id = data.get("reqId")
    order_id = data.get("id")
    status = data.get("status")
    if (not isinstance(reply_id, str) or str(UUID(reply_id)) != req_id or data.get("planCode") != plan_code
            or not isinstance(order_id, str) or not order_id.isascii() or not order_id.isdecimal()
            or status not in ("PENDING", "SUCCESS", "FAILED", "REVIEW")):
        raise ValueError("VIP order does not match the request")
    reason = data.get("reason")
    credits_consumed = decimal_or_none(data.get("creditsConsumed"))
    if credits_consumed is not None and credits_consumed < 0:
        credits_consumed = None
    return VipOrder(req_id, plan_code, status, reason if isinstance(reason, str) else "", credits_consumed)


def _order_request_id(plan_code: str, req_id: str) -> str:
    if plan_code not in VIP1_PLAN_DAYS:
        raise ValueError("Unsupported VIP1 plan")
    return str(UUID(req_id))


def purchase_vip1(base_url: str, credential: Credential, plan_code: str, req_id: str) -> VipOrder:
    req_id = _order_request_id(plan_code, req_id)
    data = _vip_data(get_signed_session().post(
        f"{base_url.rstrip('/')}/v1/vip/purchase",
        headers=credential.headers(), auth=credential.auth,
        json={"planCode": plan_code, "reqId": req_id}, timeout=_PURCHASE_TIMEOUT,
    ), purchase=True)
    return _parse_order(data, req_id, plan_code)


def fetch_vip_order(base_url: str, credential: Credential, plan_code: str, req_id: str) -> VipOrder:
    req_id = _order_request_id(plan_code, req_id)
    data = _vip_data(get_signed_session().get(
        f"{base_url.rstrip('/')}/v1/vip/orders/{req_id}",
        headers=credential.headers(), auth=credential.auth, timeout=_REQUEST_TIMEOUT,
    ))
    return _parse_order(data, req_id, plan_code)
