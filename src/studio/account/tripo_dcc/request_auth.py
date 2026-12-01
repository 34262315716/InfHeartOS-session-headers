"""Send-time signing for relay calls made through ``requests``.

The generation provider and the task-status backend hand ``requests`` a JSON
payload and let it serialize the body. The adapter hashes the bytes that
actually leave the socket, so the ``X-Dcc-*`` headers can only be computed on
the :class:`~requests.PreparedRequest`. A :class:`DccRequestAuth` is passed as
``auth=`` and adds them there, reading the exact body and the encoded path
(query excluded). Every invocation signs afresh: timestamps and nonces are
never reused across attempts.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable
from urllib.parse import urlsplit

from requests import PreparedRequest
from requests.auth import AuthBase

from .app_credentials import AppCredentials
from .clock import SHARED_CLOCK_OFFSET
from .signing import signed_headers

Clock = Callable[[], float]
TextProvider = Callable[[], str]
_REQUEST_ID_PREFIX = "iho-"
# apiv3 relay bodies above this are refused with 6111; fail before sending.
RELAY_MAX_BODY_BYTES = 2 * 1024 * 1024


class RelayBodyTooLargeError(ValueError):
    """The relay accepts at most 2 MiB; larger inputs must go through presigned uploads."""


def _body_bytes(request: PreparedRequest) -> bytes:
    body = request.body
    if body is None:
        return b""
    if isinstance(body, bytes):
        return body
    if isinstance(body, str):
        return body.encode("utf-8")
    raise TypeError("Tripo DCC signing needs an in-memory body; streaming uploads must use presigned storage")


class DccRequestAuth(AuthBase):
    """``requests`` auth hook that signs one request for the Tripo DCC adapter."""

    def __init__(
        self,
        app: AppCredentials,
        api_key: TextProvider,
        *,
        clock: Clock = time.time,
        clock_offset: Callable[[], float] | None = None,
        enforce_relay_limit: bool = True,
    ) -> None:
        self._app = app
        self._api_key = api_key
        self._clock = clock
        # Default: the offset the adapter client measured for this process.
        self._clock_offset = SHARED_CLOCK_OFFSET.get if clock_offset is None else clock_offset
        self._enforce_relay_limit = enforce_relay_limit

    def __call__(self, request: PreparedRequest) -> PreparedRequest:
        body = _body_bytes(request)
        if self._enforce_relay_limit and len(body) > RELAY_MAX_BODY_BYTES:
            raise RelayBodyTooLargeError(f"relay request body is {len(body)} bytes; the adapter limit is {RELAY_MAX_BODY_BYTES}")
        path = urlsplit(str(request.url)).path or "/"
        offset = self._clock_offset()
        request.headers.update(
            signed_headers(
                self._app,
                str(request.method or "GET"),
                path,
                body,
                api_key=self._api_key(),
                request_id=_REQUEST_ID_PREFIX + secrets.token_hex(8),
                timestamp=int(self._clock() + offset),
            )
        )
        return request


__all__ = ["DccRequestAuth", "RELAY_MAX_BODY_BYTES", "RelayBodyTooLargeError"]
