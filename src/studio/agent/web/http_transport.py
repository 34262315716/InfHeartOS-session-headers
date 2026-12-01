"""DNS-pinned HTTP(S) GET transport for direct web fetch."""

from __future__ import annotations

import http.client
import os
import socket
import ssl
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit, urlunsplit

from .models import WebError
from .security import ResolvedPublicURL, resolve_public_http_url


@dataclass(frozen=True)
class HTTPPayload:
    status: int
    reason: str
    headers: dict[str, str]
    body: bytes
    truncated: bool
    peer_address: str

    def header(self, name: str, default: str = "") -> str:
        return self.headers.get(name.lower(), default)


def _default_ssl_context() -> ssl.SSLContext:
    configured = (
        os.environ.get("REQUESTS_CA_BUNDLE")
        or os.environ.get("CURL_CA_BUNDLE")
        or ""
    )
    if configured and Path(configured).is_file():
        return ssl.create_default_context(cafile=configured)
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except (ImportError, OSError):
        return ssl.create_default_context()


class PinnedHTTPTransport:
    """Resolve once, validate, then connect to exactly one validated address."""

    def __init__(
        self,
        *,
        resolver=socket.getaddrinfo,
        create_connection=socket.create_connection,
        ssl_context_factory: Callable[[], ssl.SSLContext] = _default_ssl_context,
        clock=time.monotonic,
    ) -> None:
        self._resolver = resolver
        self._create_connection = create_connection
        self._ssl_context_factory = ssl_context_factory
        self._clock = clock

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str],
        timeout: float,
        max_bytes: int,
    ) -> HTTPPayload:
        deadline = self._clock() + max(0.1, float(timeout))
        resolved = resolve_public_http_url(url, resolver=self._resolver)
        last_error: Exception | None = None
        for address in resolved.addresses:
            remaining = deadline - self._clock()
            if remaining <= 0:
                break
            connection = self._connection(resolved, address, remaining)
            try:
                target = self._request_target(resolved.url)
                connection.request("GET", target, headers=headers)
                response = connection.getresponse()
                if 300 <= response.status < 400:
                    body, truncated = b"", False
                else:
                    body, truncated = self._read_body(
                        connection,
                        response,
                        deadline,
                        max_bytes,
                    )
                return HTTPPayload(
                    status=int(response.status),
                    reason=str(response.reason or ""),
                    headers={
                        str(key).lower(): str(value)
                        for key, value in response.getheaders()
                    },
                    body=body,
                    truncated=truncated,
                    peer_address=address,
                )
            except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
                last_error = exc
            finally:
                connection.close()
        if self._clock() >= deadline:
            raise WebError("Pinned web request timed out", code="timeout")
        detail = type(last_error).__name__ if last_error is not None else "connection error"
        raise WebError(
            f"Unable to connect to validated web host: {detail}",
            code="unavailable",
        )

    def _connection(
        self,
        resolved: ResolvedPublicURL,
        address: str,
        timeout: float,
    ) -> http.client.HTTPConnection:
        if resolved.scheme == "https":
            connection: http.client.HTTPConnection = http.client.HTTPSConnection(
                resolved.hostname,
                resolved.port,
                timeout=timeout,
                context=self._ssl_context_factory(),
            )
        else:
            connection = http.client.HTTPConnection(
                resolved.hostname,
                resolved.port,
                timeout=timeout,
            )

        def pinned_create_connection(
            _target,
            timeout_value=None,
            source_address=None,
            *args,
            **kwargs,
        ):
            del args, kwargs
            return self._create_connection(
                (address, resolved.port),
                timeout_value,
                source_address,
            )

        connection._create_connection = pinned_create_connection
        return connection

    def _read_body(
        self,
        connection: http.client.HTTPConnection,
        response: http.client.HTTPResponse,
        deadline: float,
        max_bytes: int,
    ) -> tuple[bytes, bool]:
        chunks = []
        size = 0
        while True:
            remaining_time = deadline - self._clock()
            if remaining_time <= 0:
                raise WebError("Pinned web request timed out", code="timeout")
            if connection.sock is not None:
                connection.sock.settimeout(remaining_time)
            chunk = response.read(min(16 * 1024, max_bytes - size + 1))
            if not chunk:
                return b"".join(chunks), False
            remaining_bytes = max_bytes - size
            if len(chunk) > remaining_bytes:
                chunks.append(chunk[:remaining_bytes])
                return b"".join(chunks), True
            chunks.append(chunk)
            size += len(chunk)
            if size >= max_bytes:
                extra = response.read(1)
                return b"".join(chunks), bool(extra)

    @staticmethod
    def _request_target(url: str) -> str:
        parts = urlsplit(url)
        return urlunsplit(("", "", parts.path or "/", parts.query, ""))


__all__ = ["HTTPPayload", "PinnedHTTPTransport"]
