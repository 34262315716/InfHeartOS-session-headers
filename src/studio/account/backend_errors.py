"""Map the addon backend's business envelope onto the studio exception family.

Every backend reply is HTTP 200 with ``{responseId, code, errCode, errMsg}``;
only the codes decide what happened (``errMsg`` is for people). The
backend's own answer table:

======================================  ======  =========  =================================
scenario                                code    errCode    plugin
======================================  ======  =========  =================================
missing DCC headers / adapter ``6103``  ``-4``  ``-4000``  sign out
token expired (defensive)               ``-4``  ``-4001``  sign out
bad HMAC / app id / timestamp / envelope ``-1``  ``-1000``  keep the session, show the message
adapter unreachable, ``6199``, ``6101``  ``-3``  ``-6010``  keep the session, retry later
endpoint retired                        ``-1``  ``-1999``  ask for a newer plugin
insufficient balance                    ``-1``  ``-1201``  point at the wallet
OSS failure                             ``-1``  ``-5001``  show the message
exchange outcome unknown (``6199``)     any     ``-6003``  stop replaying, await manual review
======================================  ======  =========  =================================

Submission parsers, the pre-upload, the status poller and the online history
all call :func:`raise_for_backend_error`, so the same reply raises the same
exception on every path. The balance and generic-error literals of the
previous backend generation stay recognised as a fallback; its authentication
literals do not, since only ``code == -4`` may end the session.
"""

from __future__ import annotations

from ..core.exception import (
    APIRequestException,
    AuthFailedException,
    BackendUnavailableException,
    DeprecatedEndpointException,
    InsufficientBalanceException,
    StudioException,
    ToeknExpiredException,
)

CODE_OK = 0
CODE_INTERNAL = -3
CODE_AUTH = -4
ERR_TOKEN_EXPIRED = -4001
ERR_LOGIC_REJECTED = -1201
ERR_DEPRECATED = -1999
ERR_OSS = -5001
ERR_EXCHANGE_REVIEW = -6003
ERR_AUTH_SERVICE_UNAVAILABLE = -6010

_BALANCE_MARKER = "余额"
# Only ``code == -4`` ends the session, so no message literal maps onto an
# authentication exception.
_LEGACY_MESSAGES: dict[str, type[StudioException]] = {
    "余额不足": InsufficientBalanceException,
    "API请求错误!": APIRequestException,
}
_LEGACY_TEXTS: dict[type[StudioException], str] = {
    AuthFailedException: "Authentication failed!",
    ToeknExpiredException: "Token expired!",
    InsufficientBalanceException: "Insufficient balance!",
    APIRequestException: "API Request Error!",
}


def backend_error(body: dict) -> StudioException | None:
    """The exception a business envelope stands for; ``None`` when it reports success.

    A body without ``code`` is an unwrapped payload and counts as success.
    """
    code = body.get("code")
    if code is None or code == CODE_OK:
        return None
    err_code = body.get("errCode")
    message = str(body.get("errMsg") or "")
    if code == CODE_AUTH:
        if err_code == ERR_TOKEN_EXPIRED:
            return ToeknExpiredException(_LEGACY_TEXTS[ToeknExpiredException])
        return AuthFailedException(_LEGACY_TEXTS[AuthFailedException])
    if err_code == ERR_DEPRECATED:
        return DeprecatedEndpointException()
    if err_code == ERR_AUTH_SERVICE_UNAVAILABLE:
        return BackendUnavailableException()
    legacy = _LEGACY_MESSAGES.get(message)
    if legacy is not None:
        return legacy(_LEGACY_TEXTS[legacy])
    if err_code == ERR_LOGIC_REJECTED and _BALANCE_MARKER in message:
        return InsufficientBalanceException(_LEGACY_TEXTS[InsufficientBalanceException])
    if err_code == ERR_OSS:
        return APIRequestException(message or "Upload service is unavailable")
    return APIRequestException(message or f"Backend request rejected: code={code} errCode={err_code}")


def raise_for_backend_error(body: object) -> None:
    """Raise the exception a business envelope stands for; non-mapping bodies are left to the caller."""
    if not isinstance(body, dict):
        return
    error = backend_error(body)
    if error is not None:
        raise error


__all__ = [
    "CODE_AUTH",
    "CODE_INTERNAL",
    "CODE_OK",
    "ERR_AUTH_SERVICE_UNAVAILABLE",
    "ERR_DEPRECATED",
    "ERR_EXCHANGE_REVIEW",
    "ERR_LOGIC_REJECTED",
    "ERR_OSS",
    "ERR_TOKEN_EXPIRED",
    "backend_error",
    "raise_for_backend_error",
]
