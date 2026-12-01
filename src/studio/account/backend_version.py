"""``GET /v1/sys/backend-version``: which addon backend the plugin is talking to.

The signed ``X-Dcc-*`` session only exists from backend 6.0.0 on; an older
deployment answers every signed request with ``-4`` and would sign the user
out again right after each login. The probe needs no login, so the account
runs it at start-up: in the development environment a too-old backend pauses
signed requests, in production it is only logged. The reply's ``Date`` header
is kept as a clock-skew reading for troubleshooting (the signer's own offset
comes from the Tripo adapter). Everything here is bpy-free.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from email.utils import parsedate_to_datetime

from .network import get_session

MIN_BACKEND_VERSION: tuple[int, ...] = (6, 0, 0)
_PROBE_TIMEOUT = 3
_VERSION_PATTERN = re.compile(r"(\d+(?:\.\d+)*)")


@dataclass(frozen=True)
class BackendVersion:
    version: str  # e.g. ``6.0.0``; the ``pom.xml`` project version of the deployment
    clock_skew: float | None  # server ``Date`` minus the local clock, seconds; None without a readable header


def parse_version(text: object) -> tuple[int, ...]:
    """``6.1.0-SNAPSHOT`` → ``(6, 1, 0)``; anything without a dotted number is ``()``."""
    if not isinstance(text, str):
        return ()
    match = _VERSION_PATTERN.search(text)
    if match is None:
        return ()
    return tuple(int(part) for part in match.group(1).split("."))


def meets_minimum(version: str) -> bool:
    """Whether the backend is at least the first release with the signed session."""
    parsed = parse_version(version)
    return bool(parsed) and parsed >= MIN_BACKEND_VERSION


def is_outdated(version: str) -> bool:
    """Only a readable version can establish that the backend predates signed sessions."""
    parsed = parse_version(version)
    return bool(parsed) and parsed < MIN_BACKEND_VERSION


def _clock_skew(date_header: str | None) -> float | None:
    if not date_header:
        return None
    try:
        server_time = parsedate_to_datetime(date_header)
    except (TypeError, ValueError):
        return None
    return server_time.timestamp() - time.time()


def fetch_backend_version(base_url: str, session_factory: Callable[[], object] = get_session) -> BackendVersion:
    """Unauthenticated ``GET /v1/sys/backend-version``; raises ``ValueError`` on a business error or a malformed reply."""
    resp = session_factory().get(  # type: ignore[attr-defined]
        f"{base_url.rstrip('/')}/v1/sys/backend-version",
        headers={"Content-Type": "application/json"},
        timeout=_PROBE_TIMEOUT,
    )
    resp.raise_for_status()
    try:
        body = resp.json()
    except ValueError as exc:
        raise ValueError("backend-version reply is not JSON") from exc
    if not isinstance(body, dict):
        raise ValueError("backend-version reply is not an object")
    code = body.get("code")
    if code not in (0, None):
        raise ValueError(f"backend-version rejected: code={code} errCode={body.get('errCode')} {body.get('errMsg') or ''}".rstrip())
    version = body.get("data")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("backend-version reply carries no version")
    return BackendVersion(version=version.strip(), clock_skew=_clock_skew(resp.headers.get("Date")))


__all__ = ["MIN_BACKEND_VERSION", "BackendVersion", "fetch_backend_version", "is_outdated", "meets_minimum", "parse_version"]
