"""Tripo apiv3 error mapping for responses that come back through the DCC relay.

Relay responses (``/api/**``) are apiv3 bodies: failures arrive as HTTP
4xx/5xx with ``{code, message, suggestion}`` and the numeric ``code`` is the
authoritative reason (1002 bad key, 2010 no credits, 1007 rate limit, 2000
concurrency limit). A ``61xx`` code is a refusal by the relay itself and
follows the adapter's mapping in :mod:`.errors`.
"""

from __future__ import annotations

from .errors import ADAPTER_CODE_MAX, ADAPTER_CODE_MIN, parse_dcc_error, raise_for_dcc_error
from ...core.exception import (
    APIRequestException,
    AuthFailedException,
    InsufficientBalanceException,
    RateLimitedException,
    parse_retry_after,
)

_AUTH_CODES = frozenset({1002})
_BALANCE_CODES = frozenset({2010})
_RATE_LIMIT_CODES = frozenset({1007, 2000})


def _error_text(status_code: int, body: dict) -> str:
    code = body.get("code")
    message = body.get("message") or f"HTTP {status_code}"
    suggestion = body.get("suggestion")
    text = f"Tripo request failed: code={code} {message}"
    return f"{text} ({suggestion})" if suggestion else text


def _has_adapter_code(body: dict) -> bool:
    code = body.get("code")
    return isinstance(code, int) and not isinstance(code, bool) and ADAPTER_CODE_MIN <= code <= ADAPTER_CODE_MAX


def raise_for_tripo_error(
    status_code: int,
    body: dict,
    retry_after: str | None = None,
) -> None:
    """Map HTTP status plus Tripo ``code`` onto the studio exception family.

    401 / 1002 means the key is unusable (re-login); 429 / 1007 / 2000 ask the
    caller to back off; 2010 is a credit problem; everything else is a plain
    request failure. A ``61xx`` code is a DCC relay refusal and follows the
    adapter's own mapping.
    """
    code = body.get("code")
    if status_code < 400 and code in (None, 0):
        return
    if _has_adapter_code(body):
        error = parse_dcc_error(status_code, body)
        if error is not None:
            raise_for_dcc_error(error, retry_after)
    message = _error_text(status_code, body)
    if status_code == 401 or code in _AUTH_CODES:
        raise AuthFailedException(message)
    if status_code == 429 or code in _RATE_LIMIT_CODES:
        raise RateLimitedException(message, parse_retry_after(retry_after))
    if code in _BALANCE_CODES:
        raise InsufficientBalanceException(message)
    raise APIRequestException(message)


__all__ = ["raise_for_tripo_error"]
