"""Official web search, source provenance, caching, and guarded direct fetch."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urljoin, urlsplit

from .http_transport import PinnedHTTPTransport
from .models import FetchPage, SearchRequest, SearchResult, WebError
from .official_search import FrozenSearchAccount, OfficialSearch, SearchAccount, freeze_search_account
from .security import (
    canonicalize_url,
    domain_allowed,
    extract_text_content,
    validate_public_http_url,
)
from .session import SessionFactory, default_session_factory


# ``provider`` of every web_search result: the add-on backend's billed search.
OFFICIAL_SEARCH_PROVIDER = "official"
MAX_SOURCE_SESSIONS = 64
MAX_SOURCES_PER_SESSION = 256
MAX_CACHE_ENTRIES = 128
MAX_FETCH_TARGETS = 5
MAX_SEARCH_SNIPPET_CHARS = 2_000
MAX_DIRECT_FETCH_BYTES = 4 * 1024 * 1024
MAX_REDIRECTS = 5
_TEXT_CONTENT_TYPES = {
    "application/json",
    "application/xhtml+xml",
    "text/html",
    "text/markdown",
    "text/plain",
    "text/xml",
}


class WebConfig(Protocol):
    def web_settings(self) -> dict:
        ...


@dataclass(frozen=True)
class _Source:
    id: str
    url: str
    title: str


class WebService:
    def __init__(
        self,
        config: WebConfig,
        *,
        account: SearchAccount | None = None,
        session_factory: SessionFactory = default_session_factory,
        resolver=None,
        pinned_transport: PinnedHTTPTransport | None = None,
        clock=time.monotonic,
    ) -> None:
        self._config = config
        # ``None`` follows the account bound at add-on load (``set_search_account``).
        self._account = account
        self._session_factory = session_factory
        self._resolver = resolver
        self._clock = clock
        transport_args = {"resolver": resolver} if resolver is not None else {}
        self._pinned_transport = pinned_transport or PinnedHTTPTransport(
            **transport_args
        )
        self._lock = threading.RLock()
        self._sources: OrderedDict[str, OrderedDict[str, _Source]] = OrderedDict()
        self._search_cache: OrderedDict[tuple, tuple[float, list[SearchResult]]] = (
            OrderedDict()
        )
        self._fetch_cache: OrderedDict[tuple, tuple[float, FetchPage]] = OrderedDict()

    def freeze_account(self) -> FrozenSearchAccount:
        """Capture this service's injected account, or the installed default."""
        return freeze_search_account(self._account)

    def search(
        self,
        session_id: str,
        request: SearchRequest,
        cancel: threading.Event,
        *,
        account: FrozenSearchAccount | None = None,
    ) -> dict:
        settings = self._settings()
        binding = account if account is not None else self.freeze_account()
        # Every uncached search is billed, so a cache hit also saves genesis_cp.
        cache_key = (binding.cache_namespace, request)
        results = self._cached_search(cache_key)
        cached = results is not None
        if results is None:
            results = self._search_official(
                request,
                cancel,
                float(settings["search_timeout"]),
                binding,
            )
            ttl = int(settings["cache_ttl_seconds"])
            if ttl:
                self._put_cache(self._search_cache, cache_key, results, ttl)

        serialized = []
        for result in results:
            source = self._register_source(session_id, result.url, result.title)
            serialized.append(result.to_dict(source.id))
        return {
            "query": request.query,
            "provider": OFFICIAL_SEARCH_PROVIDER,
            "cached": cached,
            "results": serialized,
        }

    def fetch(
        self,
        session_id: str,
        *,
        source_ids: tuple[str, ...],
        urls: tuple[str, ...],
        user_urls: tuple[str, ...],
        focus: str,
        max_chars: int,
        cancel: threading.Event,
    ) -> dict:
        settings = self._settings()
        targets = self._resolve_targets(session_id, source_ids, urls, user_urls)
        if not targets:
            raise WebError(
                "web_fetch requires a known source_id or a URL from the user message",
                code="invalid_url",
            )
        if len(targets) > MAX_FETCH_TARGETS:
            raise WebError(
                f"web_fetch accepts at most {MAX_FETCH_TARGETS} targets",
                code="invalid_arguments",
            )
        deadline = self._clock() + float(settings["fetch_timeout"])
        ttl = int(settings["cache_ttl_seconds"])

        pages = []
        errors = []
        for target_index, (source_id, url) in enumerate(targets):
            if cancel.is_set():
                raise WebError("Web request cancelled", code="cancelled")
            try:
                self._remaining_timeout(deadline, "Web fetch")
                # Direct fetch re-validates every hop and connects only to the
                # address its pinned transport resolved and checked.
                safe_url = self._validate_fetch_url(url, resolve_host=False)
                cache_key = (safe_url, focus, max_chars)
                page = self._cached_fetch(cache_key)
                cached = page is not None
                if page is None:
                    page = self._direct_fetch(
                        safe_url,
                        focus=focus,
                        max_chars=max_chars,
                        cancel=cancel,
                        timeout=self._remaining_timeout(
                            deadline,
                            "Web fetch",
                        ),
                    )
                self._remaining_timeout(deadline, "Web fetch")
                if ttl:
                    self._put_cache(self._fetch_cache, cache_key, page, ttl)
                entry = page.to_dict(source_id)
                entry["cached"] = cached
                pages.append(entry)
                self._register_source(
                    session_id,
                    page.final_url,
                    page.title or urlsplit(page.final_url).hostname or page.final_url,
                )
            except WebError as exc:
                errors.append(
                    {
                        "source_id": source_id,
                        "url": url,
                        "code": exc.code,
                        "error": str(exc),
                    }
                )
                if exc.code == "timeout":
                    errors.extend(
                        {
                            "source_id": remaining_source_id,
                            "url": remaining_url,
                            "code": "timeout",
                            "error": "Web fetch timed out",
                        }
                        for remaining_source_id, remaining_url in targets[
                            target_index + 1 :
                        ]
                    )
                    break
        if not pages and errors:
            raise WebError(errors[0]["error"], code=errors[0]["code"])
        return {
            "provider": "direct",
            "pages": pages,
            "errors": errors,
        }

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sources.pop(str(session_id), None)

    def remember_sources(self, session_id: str, sources: tuple[dict, ...]) -> None:
        """Restore deterministic source IDs from persisted web tool results."""

        for value in sources:
            if not isinstance(value, dict):
                continue
            url = str(value.get("url") or "")
            if canonicalize_url(url):
                self._register_source(
                    session_id,
                    url,
                    str(value.get("title") or ""),
                )

    def clear_sessions(self) -> None:
        with self._lock:
            self._sources.clear()

    def _settings(self) -> dict:
        settings = self._config.web_settings()
        if not settings.get("enabled", True):
            raise WebError("Web tools are disabled in Agent configuration", code="disabled")
        return settings

    def _remaining_timeout(self, deadline: float, operation: str) -> float:
        remaining = deadline - self._clock()
        if remaining <= 0:
            raise WebError(f"{operation} timed out", code="timeout")
        return remaining

    def _search_official(
        self,
        request: SearchRequest,
        cancel: threading.Event,
        timeout: float,
        account: FrozenSearchAccount,
    ) -> list[SearchResult]:
        results = OfficialSearch(account, self._session_factory).search(
            request,
            cancel,
            timeout,
        )
        normalized = self._normalize_results(results, request)
        if not normalized:
            raise WebError("Web search returned no usable results", code="no_results")
        return normalized

    @staticmethod
    def _normalize_results(
        results: list[SearchResult],
        request: SearchRequest,
    ) -> list[SearchResult]:
        normalized = []
        seen = set()
        for result in results:
            url = canonicalize_url(result.url)
            if (
                not url
                or url in seen
                or not domain_allowed(
                    url,
                    request.allowed_domains,
                    request.blocked_domains,
                )
            ):
                continue
            seen.add(url)
            title = " ".join(result.title.split()).strip()
            snippet = " ".join(result.snippet.split()).strip()[:MAX_SEARCH_SNIPPET_CHARS]
            normalized.append(
                SearchResult(
                    title=title or (urlsplit(url).hostname or url),
                    url=url,
                    snippet=snippet,
                    published_at=result.published_at.strip(),
                )
            )
            if len(normalized) >= request.max_results:
                break
        return normalized

    def _register_source(self, session_id: str, url: str, title: str) -> _Source:
        canonical = canonicalize_url(url)
        if not canonical:
            raise WebError("Web search returned an invalid URL", code="invalid_response")
        source_id = "src_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        source = _Source(source_id, canonical, str(title or "").strip())
        key = str(session_id)
        with self._lock:
            sources = self._sources.setdefault(key, OrderedDict())
            sources[source_id] = source
            sources.move_to_end(source_id)
            while len(sources) > MAX_SOURCES_PER_SESSION:
                sources.popitem(last=False)
            self._sources.move_to_end(key)
            while len(self._sources) > MAX_SOURCE_SESSIONS:
                self._sources.popitem(last=False)
        return source

    def _resolve_targets(
        self,
        session_id: str,
        source_ids: tuple[str, ...],
        urls: tuple[str, ...],
        user_urls: tuple[str, ...],
    ) -> list[tuple[str, str]]:
        with self._lock:
            known = dict(self._sources.get(str(session_id), {}))
        allowed_urls = {
            canonical
            for value in user_urls
            if (canonical := canonicalize_url(value))
        }
        allowed_urls.update(source.url for source in known.values())
        targets: list[tuple[str, str]] = []
        seen = set()
        for source_id in source_ids:
            source = known.get(source_id)
            if source is None:
                raise WebError(
                    f"Unknown web source_id: {source_id}",
                    code="unknown_source",
                )
            if source.url not in seen:
                targets.append((source.id, source.url))
                seen.add(source.url)
        for value in urls:
            canonical = canonicalize_url(value)
            if not canonical or canonical not in allowed_urls:
                raise WebError(
                    "web_fetch URL must come from the user or a prior web_search result",
                    code="url_not_in_context",
                )
            if canonical in seen:
                continue
            source_id = next(
                (
                    source.id
                    for source in known.values()
                    if source.url == canonical
                ),
                "",
            )
            if not source_id:
                source_id = self._register_source(
                    session_id,
                    canonical,
                    urlsplit(canonical).hostname or canonical,
                ).id
            targets.append((source_id, canonical))
            seen.add(canonical)
        return targets

    def _validate_fetch_url(self, url: str, *, resolve_host: bool = True) -> str:
        if self._resolver is None:
            return validate_public_http_url(url, resolve_host=resolve_host)
        return validate_public_http_url(
            url,
            resolver=self._resolver,
            resolve_host=resolve_host,
        )

    def _direct_fetch(
        self,
        url: str,
        *,
        focus: str,
        max_chars: int,
        cancel: threading.Event,
        timeout: float,
    ) -> FetchPage:
        current = url
        original = url
        request_headers = {
            "Accept": (
                "text/html,application/xhtml+xml,application/json,"
                "text/plain;q=0.9,text/markdown;q=0.9"
            ),
            "Accept-Encoding": "identity",
            "User-Agent": "BlenderAIStudio/1.0 (Agent web fetch)",
        }
        # ``max_chars`` limits extracted text, not the position of useful text
        # in the wire payload. Large heads and hidden navigation can precede
        # the article, so retain the full bounded response before extraction.
        byte_limit = MAX_DIRECT_FETCH_BYTES
        deadline = self._clock() + timeout
        try:
            with self._session_factory() as session:
                proxy_routed = bool(getattr(session, "proxies", {}))
                for _redirect in range(MAX_REDIRECTS + 1):
                    if cancel.is_set():
                        raise WebError("Web request cancelled", code="cancelled")
                    remaining = deadline - self._clock()
                    if remaining <= 0:
                        raise WebError("Web fetch timed out", code="timeout")
                    # A configured proxy owns target DNS and is an explicit
                    # trust boundary. Direct requests instead use the pinned
                    # transport, which connects to the validated address.
                    current = self._validate_fetch_url(
                        current,
                        resolve_host=False,
                    )
                    if proxy_routed:
                        response = session.get(
                            current,
                            headers=request_headers,
                            timeout=remaining,
                            stream=True,
                            allow_redirects=False,
                        )
                        try:
                            status = int(getattr(response, "status_code", 0))
                            headers = getattr(response, "headers", {})
                            location = str(headers.get("Location") or "")
                            content_type = str(
                                headers.get("Content-Type") or "text/plain"
                            )
                            content_length = str(
                                headers.get("Content-Length") or ""
                            ).strip()
                            if status in {301, 302, 303, 307, 308}:
                                payload, byte_truncated = b"", False
                            else:
                                payload, byte_truncated = _read_response_bytes(
                                    response,
                                    byte_limit,
                                    cancel=cancel,
                                    deadline=deadline,
                                    clock=self._clock,
                                )
                        finally:
                            response.close()
                    else:
                        result = self._pinned_transport.get(
                            current,
                            headers=request_headers,
                            timeout=remaining,
                            max_bytes=byte_limit,
                        )
                        status = result.status
                        location = result.header("Location")
                        content_type = result.header("Content-Type", "text/plain")
                        content_length = result.header("Content-Length").strip()
                        payload = result.body
                        byte_truncated = result.truncated
                    if status in {301, 302, 303, 307, 308}:
                        if not location:
                            raise WebError(
                                "Web server returned a redirect without a target",
                                code="invalid_response",
                            )
                        current = urljoin(current, location)
                        continue
                    if status < 200 or status >= 300:
                        raise WebError(
                            f"Web page returned HTTP {status}",
                            code="upstream_error",
                        )
                    break
                else:
                    raise WebError("Too many web redirects", code="too_many_redirects")
                mime = content_type.partition(";")[0].strip().lower()
                if mime not in _TEXT_CONTENT_TYPES and not mime.startswith("text/"):
                    raise WebError(
                        f"Unsupported web content type: {mime or 'unknown'}",
                        code="unsupported_content",
                    )
                if content_length.isdigit() and int(content_length) > MAX_DIRECT_FETCH_BYTES:
                    raise WebError(
                        "Web page is too large to fetch safely",
                        code="response_too_large",
                    )
                title, content, text_truncated, digest = extract_text_content(
                    payload,
                    content_type,
                    max_chars=max_chars,
                    focus=focus,
                )
                if not content:
                    raise WebError("Web page contained no readable text", code="no_content")
                return FetchPage(
                    url=original,
                    final_url=current,
                    title=title or (urlsplit(current).hostname or current),
                    content=content,
                    content_type=mime or "text/plain",
                    truncated=byte_truncated or text_truncated,
                    content_hash=digest,
                )
        except WebError:
            raise
        except Exception as exc:
            raise WebError(
                f"Web fetch failed: {type(exc).__name__}",
                code="unavailable",
            ) from exc

    def _cached_search(self, key: tuple) -> list[SearchResult] | None:
        return self._cached(self._search_cache, key)

    def _cached_fetch(self, key: tuple) -> FetchPage | None:
        return self._cached(self._fetch_cache, key)

    def _cached(self, cache: OrderedDict, key: tuple):
        now = self._clock()
        with self._lock:
            item = cache.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at <= now:
                cache.pop(key, None)
                return None
            cache.move_to_end(key)
            return value

    def _put_cache(
        self,
        cache: OrderedDict,
        key: tuple,
        value,
        ttl: int,
    ) -> None:
        with self._lock:
            cache[key] = (self._clock() + ttl, value)
            cache.move_to_end(key)
            while len(cache) > MAX_CACHE_ENTRIES:
                cache.popitem(last=False)


def _read_response_bytes(
    response,
    limit: int,
    *,
    cancel: threading.Event,
    deadline: float,
    clock,
) -> tuple[bytes, bool]:
    chunks = []
    size = 0
    truncated = False
    iterator = response.iter_content(chunk_size=16 * 1024)
    for chunk in iterator:
        if cancel.is_set():
            raise WebError("Web request cancelled", code="cancelled")
        if clock() >= deadline:
            raise WebError("Web fetch timed out", code="timeout")
        if not chunk:
            continue
        remaining = limit - size
        if len(chunk) > remaining:
            chunks.append(chunk[:remaining])
            truncated = True
            break
        chunks.append(chunk)
        size += len(chunk)
        if size >= limit:
            truncated = True
            break
    return b"".join(chunks), truncated


__all__ = ["MAX_FETCH_TARGETS", "OFFICIAL_SEARCH_PROVIDER", "WebService"]
