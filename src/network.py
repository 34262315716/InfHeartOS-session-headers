from __future__ import annotations

import ipaddress
import re
import time
from dataclasses import dataclass
from threading import Lock
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter
from requests.sessions import merge_setting
from urllib3.util.retry import Retry


RETRY_TOTAL = 5
RETRY_STATUS_FORCELIST = [429, 500, 502, 503, 504]
RETRY_ALLOWED_METHODS = ["HEAD", "GET", "PUT", "DELETE", "OPTIONS", "TRACE"]
RETRY_BACKOFF_FACTOR = 0.5

RETRY_STRATEGY = Retry(
    total=RETRY_TOTAL,
    status_forcelist=RETRY_STATUS_FORCELIST,
    allowed_methods=RETRY_ALLOWED_METHODS,
    backoff_factor=RETRY_BACKOFF_FACTOR,
)

ADAPTER = HTTPAdapter(max_retries=RETRY_STRATEGY)

DEFAULT_PROXY_URL = "http://127.0.0.1:7890"
# Tiny 204 response: proves the proxy forwards HTTPS without downloading a body.
PROXY_TEST_URL = "https://www.gstatic.com/generate_204"
PROXY_TEST_TIMEOUT = (5, 10)

_PROXY_LOCK = Lock()
_PROXY_ENABLED = False
_PROXY_URL = ""

_OBJECT_ADDRESS_RE = re.compile(r"<([^<>]+?) object at 0x[0-9A-Fa-f]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def _safe_log_url(url: object) -> str:
    value = str(url or "").strip()
    if not value:
        return ""
    parsed = urlsplit(value)
    if not parsed.scheme or not parsed.hostname:
        return value.split("?", 1)[0].split("#", 1)[0]
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port is not None:
        host = f"{host}:{port}"
    return f"{parsed.scheme}://{host}{parsed.path or '/'}"


def format_network_error(
    error: BaseException,
    *,
    url: object = None,
    max_length: int = 240,
) -> str:
    """Return a stable one-line summary for deeply wrapped HTTP failures."""
    outer_name = type(error).__name__
    cause = error
    seen: set[int] = set()
    while id(cause) not in seen:
        seen.add(id(cause))
        next_cause = cause.__cause__ or cause.__context__
        if not isinstance(next_cause, BaseException):
            break
        cause = next_cause

    detail = _WHITESPACE_RE.sub(" ", str(cause)).strip()
    detail = _OBJECT_ADDRESS_RE.sub(r"<\1>", detail)
    cause_name = type(cause).__name__
    request = getattr(error, "request", None)
    safe_url = _safe_log_url(url or getattr(request, "url", ""))
    summary = f"{safe_url} - {outer_name}" if safe_url else outer_name
    if cause_name != outer_name:
        summary += f" ({cause_name})"
    if detail:
        summary += f": {detail}"

    if max_length < 4:
        return summary[:max(0, max_length)]
    if len(summary) > max_length:
        return summary[:max_length - 3].rstrip() + "..."
    return summary


def normalize_proxy_url(proxy_url: str) -> str:
    value = str(proxy_url or "").strip()
    if value and "://" not in value:
        value = f"http://{value}"
    return value


def configure_proxy(enabled: bool, proxy_url: str) -> tuple[bool, str]:
    """Update the plain-Python proxy snapshot used by worker threads."""
    normalized_url = normalize_proxy_url(proxy_url)
    with _PROXY_LOCK:
        global _PROXY_ENABLED, _PROXY_URL
        _PROXY_ENABLED = bool(enabled)
        _PROXY_URL = normalized_url
        return _PROXY_ENABLED, _PROXY_URL


def get_proxy_config() -> tuple[bool, str]:
    with _PROXY_LOCK:
        return _PROXY_ENABLED, _PROXY_URL


@dataclass(frozen=True)
class ProxyCheckResult:
    ok: bool
    latency_ms: int = 0
    status: int = 0
    error: str = ""


def check_proxy(
    proxy_url: str,
    *,
    url: str = PROXY_TEST_URL,
    timeout: tuple[float, float] = PROXY_TEST_TIMEOUT,
) -> ProxyCheckResult:
    """Send one request through *proxy_url*, ignoring the enabled flag and retries."""
    normalized_url = normalize_proxy_url(proxy_url)
    if not normalized_url:
        return ProxyCheckResult(False, error="Proxy URL is empty")
    session = TimeoutSession()
    session.proxies.update({"http": normalized_url, "https": normalized_url})
    started = time.monotonic()
    try:
        with session.get(url, timeout=timeout, stream=True, allow_redirects=False) as response:
            status = int(response.status_code)
    except requests.RequestException as error:
        return ProxyCheckResult(
            False,
            latency_ms=int((time.monotonic() - started) * 1000),
            error=format_network_error(error, url=url),
        )
    finally:
        session.close()
    latency_ms = int((time.monotonic() - started) * 1000)
    if 200 <= status < 400:
        return ProxyCheckResult(True, latency_ms=latency_ms, status=status)
    return ProxyCheckResult(False, latency_ms=latency_ms, status=status, error=f"HTTP {status}")


def _is_loopback_url(url: str) -> bool:
    hostname = urlsplit(str(url)).hostname
    if not hostname:
        return False
    if hostname.lower() == "localhost" or hostname.lower().endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


class TimeoutSession(requests.Session):
    """Session with a finite timeout even when a caller omits one."""

    DEFAULT_TIMEOUT = (10, 60)

    def merge_environment_settings(self, url, proxies, stream, verify, cert):
        request_proxies = dict(proxies or {})
        settings = super().merge_environment_settings(
            url,
            proxies,
            stream,
            verify,
            cert,
        )
        # Keep trust_env enabled so Requests still honors CA bundle and netrc
        # settings, but do not let environment/system proxies override the
        # add-on's explicit proxy snapshot.
        settings["proxies"] = merge_setting(request_proxies, self.proxies)
        return settings

    def request(self, method, url, **kwargs):
        kwargs.setdefault("timeout", self.DEFAULT_TIMEOUT)
        if self.proxies and "proxies" not in kwargs and _is_loopback_url(url):
            kwargs["proxies"] = {"http": None, "https": None}
        return super().request(method, url, **kwargs)


def get_session() -> requests.Session:
    enabled, proxy_url = get_proxy_config()
    session = TimeoutSession()

    if enabled and proxy_url:
        session.proxies.update({"http": proxy_url, "https": proxy_url})

    session.mount("https://", HTTPAdapter(max_retries=RETRY_STRATEGY))
    session.mount("http://", HTTPAdapter(max_retries=RETRY_STRATEGY))
    return session


def get_signed_session() -> requests.Session:
    """:func:`get_session` minus urllib3 retries: a signed request replayed by the transport reuses its nonce and fails."""
    session = get_session()
    session.mount("https://", HTTPAdapter(max_retries=0))
    session.mount("http://", HTTPAdapter(max_retries=0))
    return session
