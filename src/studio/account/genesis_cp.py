"""genesis_cp: the addon backend's small currency that settles the official LLM.

Users buy it with Tripo credits through ``POST /v2/billing/exchange`` in
packs of 10 / 50 / 100; the backend precharges and confirms the Tripo credits
through the adapter and books the genesis_cp locally. ``reqId`` is the
idempotency key on both sides (it doubles as the adapter's ``dcc_task_id``):
a replay with the same id returns the first outcome, so a network failure or
an internal error (``-3``) must be retried with the *same* id, while a
``FAILED`` outcome consumes the id and the next attempt needs a new one.
When the adapter cannot tell whether the precharge landed, the first reply is
``-6003`` and every replay reads ``REVIEW``: the backend reconciles it by
hand, so that id is spent too and does not block the next exchange.
Only one exchange per account runs at a time (HTTP 429 with ``-1/-1201``
otherwise, no ``Retry-After``).

``GET /v2/billing/ledger`` pages through the genesis_cp movements (exchange
credits, LLM and web-search debits and refunds). Everything here is bpy-free.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from .auth_session import decimal_or_none
from .backend_errors import (
    CODE_INTERNAL,
    CODE_OK,
    ERR_AUTH_SERVICE_UNAVAILABLE,
    ERR_EXCHANGE_REVIEW,
    ERR_LOGIC_REJECTED,
    raise_for_backend_error,
)
from .network import get_signed_session
from ..core.exception import (
    ExchangeInProgressException,
    ExchangeUnsettledException,
    GenesisCpExchangeReviewException,
)
from ...logger import logger

if TYPE_CHECKING:
    from .credential import Credential

EXCHANGE_PACKS: tuple[int, ...] = (10, 50, 100)
EXCHANGE_RETRY_SECONDS = 3.0
STATUS_PENDING = "PENDING"
STATUS_SUCCESS = "SUCCESS"
STATUS_FAILED = "FAILED"
STATUS_REVIEW = "REVIEW"
_KNOWN_STATUSES = frozenset((STATUS_PENDING, STATUS_SUCCESS, STATUS_FAILED, STATUS_REVIEW))
PENDING_EXCHANGE_FILE = "pending_exchange.json"
LEDGER_PAGE_SIZE_MAX = 50
_EXCHANGE_TIMEOUT = 60  # the backend settles with the adapter before answering
_LEDGER_TIMEOUT = 10
_IN_PROGRESS_MARKER = "进行中"
_QUANTUM = Decimal("0.0001")


@dataclass(frozen=True)
class ExchangeQuote:
    """Pre-exchange cost and estimated Genesis CP for a supported pack."""

    pack: int
    cost_credits: Decimal
    estimated_cp: Decimal


EXCHANGE_QUOTES: tuple[ExchangeQuote, ...] = tuple(
    ExchangeQuote(pack, Decimal(pack), Decimal(pack)) for pack in EXCHANGE_PACKS
)


def exchange_quote(pack: int) -> ExchangeQuote:
    """Return the current advertised quote for ``pack``."""
    for quote in EXCHANGE_QUOTES:
        if quote.pack == pack:
            return quote
    raise ValueError(f"Unsupported exchange pack: {pack}")


def format_genesis_cp(amount: Decimal | None) -> str:
    """Up to four decimal places without trailing zeros; empty while the balance is unknown."""
    if amount is None:
        return ""
    return format(amount.quantize(_QUANTUM), "f").rstrip("0").rstrip(".")


@dataclass(frozen=True)
class ExchangeResult:
    """``BillingExchangeVo``: what one exchange request came to."""

    req_id: str
    pack: int
    credit: Decimal  # genesis_cp credited by this exchange
    genesis_cp: Decimal  # balance after it
    status: str  # PENDING / SUCCESS / FAILED / REVIEW

    @property
    def succeeded(self) -> bool:
        return self.status == STATUS_SUCCESS

    @property
    def failed(self) -> bool:
        return self.status == STATUS_FAILED

    @property
    def under_review(self) -> bool:
        return self.status == STATUS_REVIEW


@dataclass(frozen=True)
class LedgerEntry:
    entry_id: int
    change_amount: Decimal  # positive credit, negative debit
    balance_after: Decimal
    entry_type: str  # EXCHANGE / LLM_DEBIT / LLM_REFUND / SEARCH_DEBIT / SEARCH_REFUND
    req_id: str
    remark: str
    create_time: str


@dataclass(frozen=True)
class LedgerPage:
    entries: tuple[LedgerEntry, ...]
    total: int
    page: int
    page_size: int


@dataclass(frozen=True)
class PendingExchange:
    """An exchange whose outcome this installation has not seen yet; replayed with the same id."""

    req_id: str
    pack: int
    created_at: float


def _json_body(response: object) -> dict:
    """The JSON envelope of a reply, or ``{}`` when the body is not a JSON object."""
    try:
        body = response.json()  # type: ignore[attr-defined]
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _in_progress(body: dict) -> bool:
    return body.get("code") == -1 and body.get("errCode") == ERR_LOGIC_REJECTED and _IN_PROGRESS_MARKER in str(body.get("errMsg") or "")


def _parse_exchange(data: object, req_id: str, pack: int) -> ExchangeResult:
    if not isinstance(data, dict):
        raise ValueError("Exchange reply carries no result")
    credit = decimal_or_none(data.get("credit"))
    balance = decimal_or_none(data.get("genesisCp"))
    status = str(data.get("status") or "").upper()
    if credit is None or balance is None or status not in _KNOWN_STATUSES:
        raise ValueError("Exchange reply is malformed")
    reported_pack = data.get("pack")
    return ExchangeResult(
        req_id=str(data.get("reqId") or req_id),
        pack=reported_pack if isinstance(reported_pack, int) and not isinstance(reported_pack, bool) else pack,
        credit=credit,
        genesis_cp=balance,
        status=status,
    )


def exchange_genesis_cp(base_url: str, credential: Credential, pack: int, req_id: str) -> ExchangeResult:
    """Signed ``POST /v2/billing/exchange``; synchronous on the backend side.

    Sent without retries: the idempotency key belongs to the caller, which
    replays the same ``req_id`` itself. Raises :class:`ExchangeInProgressException`
    while another exchange of the account is running,
    :class:`GenesisCpExchangeReviewException` when its outcome went to manual
    review, :class:`ExchangeUnsettledException` for an internal error that left
    it unsettled, the shared backend mapping for other rejections, and
    ``ValueError`` for a malformed reply.
    """
    if pack not in EXCHANGE_PACKS:
        raise ValueError(f"Unsupported exchange pack: {pack}")
    if not credential:
        raise ValueError("Log in to exchange credits.")
    resp = get_signed_session().post(
        f"{base_url.rstrip('/')}/v2/billing/exchange",
        headers=credential.headers(),
        auth=credential.auth,
        json={"pack": pack, "reqId": req_id},
        timeout=_EXCHANGE_TIMEOUT,
    )
    body = _json_body(resp)
    code, err_code = body.get("code"), body.get("errCode")
    if resp.status_code != 200 or code != CODE_OK:
        logger.warning(
            "[GenesisCP] exchange %s pack=%s answered HTTP %s code=%s errCode=%s errMsg=%s",
            req_id, pack, resp.status_code, code, err_code, body.get("errMsg"),
        )
    if resp.status_code == 429 or _in_progress(body):
        raise ExchangeInProgressException(EXCHANGE_RETRY_SECONDS)
    resp.raise_for_status()
    if err_code == ERR_EXCHANGE_REVIEW:
        raise GenesisCpExchangeReviewException()
    if code == CODE_INTERNAL and err_code != ERR_AUTH_SERVICE_UNAVAILABLE:
        raise ExchangeUnsettledException(str(body.get("errMsg") or f"code={code} errCode={err_code}"))
    raise_for_backend_error(body)
    result = _parse_exchange(body.get("data"), req_id, pack)
    logger.info("[GenesisCP] exchange %s pack=%s status=%s", req_id, pack, result.status)
    return result


def _parse_ledger_entry(raw: object) -> LedgerEntry | None:
    if not isinstance(raw, dict):
        return None
    change = decimal_or_none(raw.get("changeAmount"))
    after = decimal_or_none(raw.get("balanceAfter"))
    entry_id = raw.get("id")
    if change is None or after is None or isinstance(entry_id, bool) or not isinstance(entry_id, int):
        return None
    return LedgerEntry(
        entry_id=entry_id,
        change_amount=change,
        balance_after=after,
        entry_type=str(raw.get("entryType") or ""),
        req_id=str(raw.get("reqId") or ""),
        remark=str(raw.get("remark") or ""),
        create_time=str(raw.get("createTime") or ""),
    )


def fetch_genesis_cp_ledger(
    base_url: str, credential: Credential, page: int = 1, page_size: int = 20
) -> LedgerPage:
    """Signed ``GET /v2/billing/ledger`` (page / pageSize, at most 50 per page)."""
    if not credential:
        raise ValueError("Log in to view the ledger.")
    resp = get_signed_session().get(
        f"{base_url.rstrip('/')}/v2/billing/ledger",
        headers=credential.headers(),
        auth=credential.auth,
        params={"page": max(1, page), "pageSize": min(LEDGER_PAGE_SIZE_MAX, max(1, page_size))},
        timeout=_LEDGER_TIMEOUT,
    )
    resp.raise_for_status()
    body = _json_body(resp)
    raise_for_backend_error(body)
    data = body.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("list"), list):
        raise ValueError("Ledger reply is malformed")
    entries = tuple(entry for entry in (_parse_ledger_entry(raw) for raw in data["list"]) if entry is not None)
    return LedgerPage(
        entries=entries,
        total=max(0, int(data.get("total") or 0)),
        page=max(1, int(data.get("page") or 1)),
        page_size=max(1, int(data.get("pageSize") or page_size)),
    )


class PendingExchangeStore:
    """Owner-only JSON file remembering the exchange whose outcome is still unknown."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> PendingExchange | None:
        try:
            raw = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            logger.warning("[GenesisCP] cannot read %s: %s", self._path, exc)
            return None
        try:
            data = json.loads(raw)
        except ValueError as exc:
            logger.warning("[GenesisCP] ignoring corrupt %s: %s", self._path, exc)
            return None
        if not isinstance(data, dict):
            return None
        req_id = str(data.get("req_id") or "")
        pack = data.get("pack")
        created_at = data.get("created_at")
        if not req_id or isinstance(pack, bool) or pack not in EXCHANGE_PACKS:
            return None
        return PendingExchange(
            req_id=req_id,
            pack=pack,
            created_at=float(created_at) if isinstance(created_at, (int, float)) and not isinstance(created_at, bool) else 0.0,
        )

    def save(self, pending: PendingExchange) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": 1, "req_id": pending.req_id, "pack": pending.pack, "created_at": pending.created_at}
        temporary = self._path.with_name(f".{self._path.name}.{os.getpid()}.tmp")
        with open(temporary, "w", encoding="utf-8", opener=_owner_only_opener) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, self._path)
        try:
            os.chmod(self._path, 0o600)
        except OSError:
            pass

    def clear(self) -> None:
        try:
            self._path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("[GenesisCP] cannot remove %s: %s", self._path, exc)


def _owner_only_opener(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


__all__ = [
    "EXCHANGE_PACKS",
    "EXCHANGE_QUOTES",
    "EXCHANGE_RETRY_SECONDS",
    "PENDING_EXCHANGE_FILE",
    "STATUS_FAILED",
    "STATUS_PENDING",
    "STATUS_REVIEW",
    "STATUS_SUCCESS",
    "ExchangeResult",
    "ExchangeQuote",
    "LedgerEntry",
    "LedgerPage",
    "PendingExchange",
    "PendingExchangeStore",
    "exchange_genesis_cp",
    "exchange_quote",
    "fetch_genesis_cp_ledger",
    "format_genesis_cp",
]
