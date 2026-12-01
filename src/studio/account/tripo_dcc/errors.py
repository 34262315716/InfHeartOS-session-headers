"""Error conventions of the Tripo DCC adapter (doc §3, §4.05, §8).

Enveloped endpoints answer ``{"code", "message", "request_id"[, "data"]}``;
success is ``HTTP 2xx and code == 0``. Adapter refusals use ``61xx`` codes and
are mapped onto the studio exception family so the account layer reacts the
same way it does to the addon backend. The device-authorization endpoints
pass the platform's ``42xx`` codes through unchanged; those are outcomes of the
login flow, not failures, and are returned to the state machine as values.

Relay responses (``/api/**``) are apiv3 bodies; ``relay_errors`` routes a
``61xx`` code in them here and everything else through its apiv3 mapping.

Only ``6103`` (key rejected) says something about the user's key. ``6101`` /
``6102`` mean our own application signature or envelope was refused (wrong
credentials for the region, clock skew, a bug) and must not sign the user out.
``6104`` ("not bound") is retired; should it ever reappear, it falls through
to the generic request failure and keeps the key.
"""

from __future__ import annotations

from dataclasses import dataclass

from ...core.exception import (
    APIRequestException,
    AuthFailedException,
    InsufficientBalanceException,
    RateLimitedException,
    parse_retry_after,
)

CODE_OK = 0
CODE_SIGNATURE_INVALID = 6101
CODE_ENVELOPE_INVALID = 6102
CODE_API_KEY_INVALID = 6103
# 6104 is retired and its number is not reused.
CODE_TASK_TYPE_UNKNOWN = 6105
CODE_STATE_CONFLICT = 6106
CODE_INSUFFICIENT_BALANCE = 6107
CODE_BAD_REQUEST = 6108
CODE_RELAY_PATH_REJECTED = 6109
CODE_CONCURRENCY_LIMIT = 6110
CODE_PAYLOAD_TOO_LARGE = 6111
CODE_INTERNAL = 6199

# Device-authorization outcomes (platform codes, no DCC envelope).
CODE_DEVICE_EXPIRED = 4290
CODE_DEVICE_SLOW_DOWN = 4291
CODE_DEVICE_DENIED = 4292
# Platform parameter error; staging answers it for a malformed ``device_code``.
CODE_DEVICE_CODE_INVALID = 1004

ADAPTER_CODE_MIN = 6100
ADAPTER_CODE_MAX = 6199

_OUTCOME_UNKNOWN_MARKER = "outcome unknown"


@dataclass(frozen=True)
class DccError:
    """One refusal as the adapter reported it."""

    code: int
    http_status: int
    message: str
    request_id: str

    @property
    def is_adapter_code(self) -> bool:
        return ADAPTER_CODE_MIN <= self.code <= ADAPTER_CODE_MAX

    @property
    def outcome_unknown(self) -> bool:
        """``6199`` whose effect is unknown server-side; never retried automatically."""
        return self.code == CODE_INTERNAL and _OUTCOME_UNKNOWN_MARKER in self.message.lower()

    def describe(self) -> str:
        text = f"Tripo DCC request failed: code={self.code} http={self.http_status} {self.message}".rstrip()
        return f"{text} (request_id={self.request_id})" if self.request_id else text


def _int_code(value: object) -> int:
    if isinstance(value, bool):
        return -1
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return -1


def parse_dcc_error(http_status: int, body: dict) -> DccError | None:
    """``None`` when the response is a success envelope, else the refusal."""
    code = _int_code(body.get("code"))
    if 200 <= http_status < 300 and code == CODE_OK:
        return None
    if code == -1:
        code = CODE_INTERNAL if http_status >= 500 else CODE_BAD_REQUEST
    message = str(body.get("message") or body.get("error") or f"HTTP {http_status}")
    return DccError(code=code, http_status=http_status, message=message, request_id=str(body.get("request_id") or ""))


def raise_for_dcc_error(error: DccError, retry_after: str | None = None) -> None:
    """Map an adapter refusal onto the studio exception family."""
    message = error.describe()
    if error.code == CODE_API_KEY_INVALID:
        raise AuthFailedException(message)
    if error.code == CODE_INSUFFICIENT_BALANCE:
        raise InsufficientBalanceException(message)
    if error.code == CODE_CONCURRENCY_LIMIT or error.http_status == 429:
        raise RateLimitedException(message, parse_retry_after(retry_after))
    raise APIRequestException(message)


__all__ = [
    "ADAPTER_CODE_MAX",
    "ADAPTER_CODE_MIN",
    "CODE_API_KEY_INVALID",
    "CODE_BAD_REQUEST",
    "CODE_CONCURRENCY_LIMIT",
    "CODE_DEVICE_CODE_INVALID",
    "CODE_DEVICE_DENIED",
    "CODE_DEVICE_EXPIRED",
    "CODE_DEVICE_SLOW_DOWN",
    "CODE_ENVELOPE_INVALID",
    "CODE_INSUFFICIENT_BALANCE",
    "CODE_INTERNAL",
    "CODE_OK",
    "CODE_PAYLOAD_TOO_LARGE",
    "CODE_RELAY_PATH_REJECTED",
    "CODE_SIGNATURE_INVALID",
    "CODE_STATE_CONFLICT",
    "CODE_TASK_TYPE_UNKNOWN",
    "DccError",
    "parse_dcc_error",
    "raise_for_dcc_error",
]
