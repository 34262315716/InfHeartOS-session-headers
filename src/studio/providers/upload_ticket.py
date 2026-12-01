"""Provider-neutral, unsigned raw PUTs using short-lived backend capabilities."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, TypeAlias
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter

JsonValue: TypeAlias = str | int | float | bool | None | list['JsonValue'] | dict[str, 'JsonValue']
SessionFactory: TypeAlias = Callable[[], AbstractContextManager[requests.Session]]


@dataclass(frozen=True)
class UploadTarget:
    url: str = field(repr=False)
    headers: dict[str, str] = field(repr=False)
    expires_at: datetime


def _https_url(value: JsonValue) -> str:
    if not isinstance(value, str):
        raise ValueError("Upload ticket contains an invalid URL")
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
        raise ValueError("Upload ticket contains an invalid URL")
    return value


def parse_uploads(data: dict[str, JsonValue]) -> dict[str, UploadTarget]:
    """Validate the entire batch before transferring the first file."""
    upload_map, url_map, uploads = data.get("uploadMap"), data.get("urlMap"), data.get("uploads")
    if (data.get("provider") not in {"aliyun", "aws"} or not isinstance(upload_map, dict) or not upload_map
            or not isinstance(url_map, dict) or not isinstance(uploads, dict)
            or set(upload_map) != set(url_map) or set(upload_map) != set(uploads)):
        raise ValueError("Upload ticket contains incomplete file mappings")
    targets: dict[str, UploadTarget] = {}
    for key, raw in uploads.items():
        _https_url(url_map[key])
        if not isinstance(raw, dict) or raw.get("method") != "PUT":
            raise ValueError("Upload ticket contains an unsupported method")
        headers, expiry = raw.get("headers"), raw.get("expiresAt")
        if (not isinstance(headers, dict) or not isinstance(expiry, str)
                or any(not isinstance(name, str) or not isinstance(value, str) or name.lower().startswith("x-dcc-")
                       or name.lower() in {"authorization", "cookie", "proxy-authorization"}
                       for name, value in headers.items())):
            raise ValueError("Upload ticket contains invalid headers or expiry")
        if not any(name.lower() == "content-type" and value.strip() for name, value in headers.items()):
            raise ValueError("Upload ticket is missing Content-Type")
        try:
            expires_at = datetime.fromisoformat(expiry.replace("Z", "+00:00"))
            if expires_at.tzinfo is None:
                raise ValueError
        except ValueError:
            raise ValueError("Upload ticket contains an invalid expiry") from None
        target = UploadTarget(_https_url(raw.get("url")), dict(headers), expires_at)
        _check_expiry(target)
        targets[key] = target
    return targets


def _check_expiry(target: UploadTarget) -> None:
    if datetime.now(timezone.utc) >= target.expires_at:
        raise ValueError("Upload ticket expired; retry to request a new upload")


class _UploadBody:
    def __init__(self, stream: BinaryIO, size: int, check: Callable[[], None] | None) -> None:
        self.stream, self.size, self.check = stream, size, check

    def __len__(self) -> int:
        return self.size

    def read(self, size: int = -1) -> bytes:
        if self.check is not None:
            self.check()
        return self.stream.read(size)


def put_file(path: str, target: UploadTarget, max_bytes: int, *, session_factory: SessionFactory,
             timeout: float | tuple[float, float] = 300, check: Callable[[], None] | None = None) -> None:
    """No session credentials, redirects, retries, or signed URLs in failures."""
    _check_expiry(target)
    if check is not None:
        check()
    source = Path(path)
    size = source.stat().st_size
    if not source.is_file() or not 0 < size <= max_bytes:
        raise ValueError("Upload file is empty or exceeds the size limit")
    try:
        with session_factory() as session:
            session.trust_env = False
            session.auth = None
            session.headers.clear()
            session.cookies.clear()
            session.mount("https://", HTTPAdapter(max_retries=0))
            with source.open("rb") as stream:
                response = session.put(target.url, data=_UploadBody(stream, size, check),
                                       headers=dict(target.headers), timeout=timeout, allow_redirects=False)
            status = response.status_code
            response.close()
    except (InterruptedError, TimeoutError):
        raise
    except (requests.RequestException, OSError, ValueError):
        if check is not None:
            check()
        raise ValueError("Asset upload failed during transfer") from None
    if not 200 <= status < 300:
        raise ValueError(f"Asset upload failed: HTTP {status}")
    if check is not None:
        check()
