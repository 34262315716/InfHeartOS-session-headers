"""Client for the enveloped endpoints of the Tripo DCC adapter (doc §4).

Covers device authorization (``/cli/device/code`` / ``/cli/device/token``),
the wallet (``/balance``) and application campaigns (``/campaigns``). The
key alone identifies the user, so there is no binding step. Relay calls
(``/api/**``) are not made here: they
are ordinary apiv3 requests whose headers
:class:`~.request_auth.DccRequestAuth` signs at send time.

Transport rules the adapter imposes and this client owns:

- the body is serialized once and the same bytes are hashed and sent;
- headers are produced right before each attempt (300 s window), so a retry
  re-signs with a fresh timestamp / nonce instead of resending the old ones;
- the session carries no urllib3 retries (they would replay a nonce);
- only idempotent GETs are retried, and only on transport errors / 5xx;
- money fields are parsed as :class:`~decimal.Decimal` (two decimals on the wire);
- a ``6101`` whose ``Date`` header disagrees with the local clock by more than
  the tolerance is retried once with the measured offset applied; the offset
  is written to the shared :class:`~.clock.ClockOffset` every signer reads.
"""

from __future__ import annotations

import json
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from email.utils import parsedate_to_datetime

import requests

from .app_credentials import AppCredentials
from .clock import SHARED_CLOCK_OFFSET, ClockOffset
from .endpoints import dcc_path
from .errors import (
    CODE_DEVICE_CODE_INVALID,
    CODE_DEVICE_DENIED,
    CODE_DEVICE_EXPIRED,
    CODE_DEVICE_SLOW_DOWN,
    CODE_SIGNATURE_INVALID,
    parse_dcc_error,
    raise_for_dcc_error,
)
from .signing import HEADER_REQUEST_ID, signed_headers
from ....logger import logger
from ....network import get_signed_session

Clock = Callable[[], float]
SessionFactory = Callable[[], requests.Session]

ENTRY_DEVICE_CODE = "cli/device/code"
ENTRY_DEVICE_TOKEN = "cli/device/token"
ENTRY_BALANCE = "balance"
ENTRY_CAMPAIGNS = "campaigns"

DEVICE_PENDING = "pending"
DEVICE_APPROVED = "approved"
DEVICE_DENIED = "denied"
DEVICE_EXPIRED = "expired"
DEVICE_SLOW_DOWN = "slow_down"

DEFAULT_TIMEOUT: tuple[float, float] = (10.0, 30.0)
GET_RETRIES = 2
# Local clocks drift; beyond this the adapter's 300 s window is at risk and a
# 6101 is more likely skew than a broken signature.
CLOCK_SKEW_TOLERANCE_SECONDS = 30.0
_JSON_CONTENT_TYPE = "application/json"
_REQUEST_ID_PREFIX = "iho-"


@dataclass(frozen=True)
class Wallet:
    type: str
    sub_type: str  # ``default`` (paid) or ``free`` (granted)
    status: str
    balance: Decimal
    frozen: Decimal


@dataclass(frozen=True)
class TripoBalance:
    """``data`` of ``/balance``; amounts are exact to the cent."""

    client_id: str
    user_id: int  # Tripo account id; the stable key the DCC side correlates users by
    available_credits: Decimal
    frozen_credits: Decimal
    wallets: tuple[Wallet, ...]


@dataclass(frozen=True)
class DeviceCode:
    device_code: str  # keep private; polls with it
    user_code: str  # show to the user for confirmation
    verification_url: str
    verification_url_complete: str  # open this one; it carries the user code
    expires_in: int
    interval: int


@dataclass(frozen=True)
class DeviceTokenResult:
    """One poll of ``/cli/device/token``; ``api_key`` is set once, on approval."""

    status: str  # DEVICE_* constant
    api_key: str = ""
    key_name: str = ""


def _decimal(value: object) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool) or value is None:
        return Decimal(0)
    if isinstance(value, (int, float, str)):
        try:
            return Decimal(str(value))
        except ArithmeticError:
            return Decimal(0)
    return Decimal(0)


def parse_balance(data: dict) -> TripoBalance:
    wallets = tuple(
        Wallet(
            type=str(item.get("type") or ""),
            sub_type=str(item.get("sub_type") or ""),
            status=str(item.get("status") or ""),
            balance=_decimal(item.get("balance")),
            frozen=_decimal(item.get("frozen")),
        )
        for item in data.get("wallets") or ()
        if isinstance(item, dict)
    )
    user = data.get("user_id")
    return TripoBalance(
        client_id=str(data.get("client_id") or ""),
        user_id=int(user) if isinstance(user, int) and not isinstance(user, bool) else 0,
        available_credits=_decimal(data.get("available_credits")),
        frozen_credits=_decimal(data.get("frozen_credits")),
        wallets=wallets,
    )


def parse_device_code(data: dict) -> DeviceCode:
    def _int(value: object, default: int) -> int:
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else default

    return DeviceCode(
        device_code=str(data.get("device_code") or ""),
        user_code=str(data.get("user_code") or ""),
        verification_url=str(data.get("verification_url") or ""),
        verification_url_complete=str(data.get("verification_url_complete") or data.get("verification_url") or ""),
        expires_in=_int(data.get("expires_in"), 900),
        interval=_int(data.get("interval"), 5),
    )


def _json_body(response: requests.Response) -> dict:
    """Decode with ``Decimal`` floats; non-JSON or non-object bodies become ``{}``."""
    try:
        raw = response.content
    except (AttributeError, RuntimeError):
        return {}
    if not raw:
        return {}
    try:
        body = json.loads(raw.decode("utf-8"), parse_float=Decimal)
    except (ValueError, UnicodeDecodeError):
        return {}
    return body if isinstance(body, dict) else {}


def _server_offset_seconds(response: requests.Response, local_now: float) -> float | None:
    """``Date`` header minus the local clock, or ``None`` when absent / unparsable."""
    raw = response.headers.get("Date")
    if not raw:
        return None
    try:
        server = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError):
        return None
    if server.tzinfo is None:
        return None
    return server.timestamp() - local_now


class TripoDccClient:
    """Signed calls to one adapter deployment for one application."""

    def __init__(
        self,
        base_url: str,
        app: AppCredentials,
        *,
        session_factory: SessionFactory = get_signed_session,
        clock: Clock = time.time,
        timeout: tuple[float, float] = DEFAULT_TIMEOUT,
        clock_offset: ClockOffset = SHARED_CLOCK_OFFSET,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._app = app
        self._session_factory = session_factory
        self._clock = clock
        self._timeout = timeout
        # Measured (server - local) seconds; applied to every timestamp we sign
        # and shared with the DccRequestAuth signers of the other services.
        self._clock_offset = clock_offset

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def app(self) -> AppCredentials:
        return self._app

    @property
    def clock_offset(self) -> float:
        return self._clock_offset.get()

    def now(self) -> int:
        return int(self._clock() + self._clock_offset.get())

    # Device authorization --------------------------------------------------
    def device_code(self, client_name: str) -> DeviceCode:
        """Start device authorization; signature only, no API key yet."""
        data = self._call_data("POST", ENTRY_DEVICE_CODE, {"name": client_name} if client_name else {})
        result = parse_device_code(data if isinstance(data, dict) else {})
        if not result.device_code or not result.user_code:
            raise ValueError("Tripo device authorization response is missing device_code or user_code")
        return result

    def device_token(self, device_code: str) -> DeviceTokenResult:
        """One poll; denied / expired / slow-down are outcomes, not exceptions."""
        status, body, _headers = self._send("POST", ENTRY_DEVICE_TOKEN, {"device_code": device_code}, retries=0)
        error = parse_dcc_error(status, body)
        if error is None:
            data = body.get("data") if isinstance(body.get("data"), dict) else {}
            if str(data.get("status") or "") == DEVICE_APPROVED and data.get("apikey"):
                return DeviceTokenResult(DEVICE_APPROVED, api_key=str(data["apikey"]), key_name=str(data.get("name") or ""))
            return DeviceTokenResult(DEVICE_PENDING)
        if error.code == CODE_DEVICE_DENIED:
            return DeviceTokenResult(DEVICE_DENIED)
        if error.code in (CODE_DEVICE_EXPIRED, CODE_DEVICE_CODE_INVALID):
            # 4290: expired / consumed / unknown (documented); 1004: malformed
            # device_code (observed on staging). Both mean "start over".
            return DeviceTokenResult(DEVICE_EXPIRED)
        if error.code == CODE_DEVICE_SLOW_DOWN or status == 429:
            return DeviceTokenResult(DEVICE_SLOW_DOWN)
        raise_for_dcc_error(error)
        raise AssertionError("unreachable")

    # Account -----------------------------------------------------------------
    def balance(self, api_key: str) -> TripoBalance:
        """Wallet of the key's owner; also the cheapest "is this key still valid" probe."""
        data = self._call_data("GET", ENTRY_BALANCE, None, api_key=api_key, retries=GET_RETRIES)
        return parse_balance(data if isinstance(data, dict) else {})

    def campaigns(self) -> list[dict]:
        """Read the deployment's campaign list with application signing only."""
        data = self._call_data("GET", ENTRY_CAMPAIGNS, None)
        if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
            raise ValueError("Tripo campaign response is missing its campaign list")
        return data

    # Transport -----------------------------------------------------------------
    def _call_data(
        self, method: str, entry: str, body: dict | None, *, api_key: str = "", retries: int = 0,
    ) -> dict | list | None:
        status, payload, headers = self._send(method, entry, body, api_key=api_key, retries=retries)
        error = parse_dcc_error(status, payload)
        if error is not None:
            raise_for_dcc_error(error, headers.get("Retry-After"))
        data = payload.get("data")
        return data if isinstance(data, (dict, list)) else None

    def _send(
        self,
        method: str,
        entry: str,
        body: dict | None,
        *,
        api_key: str = "",
        retries: int = 0,
    ) -> tuple[int, dict, dict]:
        """Sign and send once per attempt; returns ``(status, json_body, response_headers)``."""
        method = method.upper()
        path = dcc_path(entry)
        raw = b"" if body is None else json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        skew_retry_left = 1
        attempt = 0
        while True:
            request_id = _REQUEST_ID_PREFIX + secrets.token_hex(8)
            headers = signed_headers(self._app, method, path, raw, api_key=api_key, request_id=request_id, timestamp=self.now())
            if raw:
                headers["Content-Type"] = _JSON_CONTENT_TYPE
            local_now = self._clock()
            try:
                with self._session_factory() as session:
                    response = session.request(method, self._base_url + path, data=raw or None, headers=headers,
                                               timeout=self._timeout, allow_redirects=entry != ENTRY_CAMPAIGNS)
                    status = int(response.status_code)
                    payload = _json_body(response)
                    response_headers = dict(response.headers)
                    offset = _server_offset_seconds(response, local_now)
            except requests.RequestException as exc:
                if attempt < retries:
                    attempt += 1
                    logger.warning("[TripoDCC] %s %s transport error, retry %d: %s", method, path, attempt, exc)
                    continue
                raise
            if status >= 500 and attempt < retries:
                attempt += 1
                logger.warning("[TripoDCC] %s %s HTTP %d, retry %d", method, path, status, attempt)
                continue
            error = parse_dcc_error(status, payload)
            if (
                error is not None
                and error.code == CODE_SIGNATURE_INVALID
                and offset is not None
                and abs(offset - self._clock_offset.get()) > CLOCK_SKEW_TOLERANCE_SECONDS
                and skew_retry_left
            ):
                skew_retry_left -= 1
                logger.warning("[TripoDCC] clock skew %.0fs detected from %s; re-signing", offset, headers[HEADER_REQUEST_ID])
                self._clock_offset.set(offset)
                continue
            if error is not None:
                logger.info("[TripoDCC] %s %s -> %s", method, path, error.describe())
            return status, payload, response_headers


__all__ = [
    "CLOCK_SKEW_TOLERANCE_SECONDS",
    "DEVICE_APPROVED",
    "DEVICE_DENIED",
    "DEVICE_EXPIRED",
    "DEVICE_PENDING",
    "DEVICE_SLOW_DOWN",
    "DeviceCode",
    "DeviceTokenResult",
    "TripoBalance",
    "TripoDccClient",
    "Wallet",
    "parse_balance",
    "parse_device_code",
]
