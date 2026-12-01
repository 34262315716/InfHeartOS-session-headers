"""Agent web search through the add-on backend's ``POST /v1/search/web``.

The backend relays Bocha web search and bills every call in genesis_cp. It
accepts only the LLM Bearer key delivered by ``GET /v1/auth/state`` (the key
of the official models) and always answers with the unified
``{code, errCode, errMsg, data}`` envelope, never the OpenAI error shape.
Everything here is bpy-free; the signed-in account is bound once at add-on
load through :func:`set_search_account`.
"""

from __future__ import annotations

import threading
import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
import uuid
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .models import SearchRequest, SearchResult, WebError
from .session import SessionFactory, default_session_factory

if TYPE_CHECKING:
    import requests

SEARCH_PATH = "/v1/search/web"
# The backend bills per call, not per result: a domain-filtered search asks for
# the backend maximum so the local filter keeps enough candidates.
MAX_BACKEND_COUNT = 50
_FRESHNESS = {"day": "oneDay", "week": "oneWeek", "month": "oneMonth", "year": "oneYear"}
_CODE_OK = 0
_CODE_INTERNAL = -3
_CODE_AUTH = -4
_ERR_INVALID_ARGUMENT = -1000
_ERR_LOGIC_REJECTED = -1201
_ERR_DEPRECATED = -1999
_ERR_ADAPTER_UNAVAILABLE = -6010
_BALANCE_MARKER = "余额"


class SearchAccount(Protocol):
    """The signed-in add-on account as web search sees it."""

    def credentials(self) -> tuple[str, str]:
        """``(backend root URL without /v1, LLM Bearer key)``; an empty key means signed out."""

    def balance_changed(self) -> None:
        """A search was billed; the genesis_cp balance shown to the user is stale."""


_ACCOUNT: SearchAccount | None = None


def set_search_account(account: SearchAccount | None) -> None:
    """Bind (or with ``None`` unbind) the account every web search is billed to."""
    global _ACCOUNT
    _ACCOUNT = account


def search_account() -> SearchAccount | None:
    return _ACCOUNT


@dataclass(frozen=True)
class FrozenSearchAccount:
    base_url: str
    key: str = field(repr=False)
    owner: str
    on_balance_changed: Callable[[], None] | None = field(default=None, repr=False, compare=False)

    @property
    def cache_namespace(self) -> str:
        return hashlib.sha256(repr((self.owner, self.base_url, self.key)).encode()).hexdigest()

    def credentials(self) -> tuple[str, str]:
        return self.base_url, self.key

    def balance_changed(self) -> None:
        if self.on_balance_changed is not None:
            self.on_balance_changed()


@runtime_checkable
class FreezableSearchAccount(Protocol):
    def freeze(self) -> FrozenSearchAccount: ...


def freeze_search_account(account: SearchAccount | None = None) -> FrozenSearchAccount:
    active = account if account is not None else search_account()
    if active is None:
        return FrozenSearchAccount("", "", "signed-out")
    if isinstance(active, FrozenSearchAccount):
        return active
    if isinstance(active, FreezableSearchAccount):
        return active.freeze()
    base_url, key = active.credentials()
    return FrozenSearchAccount(base_url, key, "", active.balance_changed)


class OfficialSearch:
    """One billed ``/v1/search/web`` call per :meth:`search`."""

    def __init__(
        self,
        account: SearchAccount,
        session_factory: SessionFactory = default_session_factory,
    ) -> None:
        self._account = account
        self._session_factory = session_factory

    def search(
        self,
        request: SearchRequest,
        cancel: threading.Event,
        timeout: float,
    ) -> list[SearchResult]:
        _check_cancelled(cancel)
        payload = self._send(request, timeout)
        _check_cancelled(cancel)
        data = _envelope_data(payload)
        self._account.balance_changed()
        return _results(data)

    def _send(self, request: SearchRequest, timeout: float) -> dict:
        base_url, key = self._account.credentials()
        if not key:
            raise WebError(
                "Sign in to the add-on account to use web search",
                code="not_signed_in",
            )
        url = base_url.strip().rstrip("/") + SEARCH_PATH
        try:
            with self._session_factory() as session:
                response = session.post(
                    url,
                    headers={"Authorization": f"Bearer {key}"},
                    json=_request_body(request),
                    timeout=timeout,
                )
                return _json_payload(response)
        except WebError:
            raise
        except Exception as exc:
            raise WebError(
                f"Web search failed: {type(exc).__name__}",
                code="unavailable",
            ) from exc


def _check_cancelled(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise WebError("Web request cancelled", code="cancelled")


def _request_body(request: SearchRequest) -> dict:
    """``SearchWebBo``; a fresh ``reqId`` per call, since every call is a new charge."""
    filtered = bool(request.allowed_domains or request.blocked_domains)
    body: dict[str, object] = {
        "reqId": str(uuid.uuid4()),
        "query": request.query,
        "count": MAX_BACKEND_COUNT if filtered else request.max_results,
    }
    freshness = _FRESHNESS.get(request.recency)
    if freshness:
        body["freshness"] = freshness
    return body


def _json_payload(response: "requests.Response") -> dict:
    status = int(response.status_code)
    if status == 429:
        raise WebError("Web search rate limit reached", code="rate_limit")
    if status in {401, 403}:
        raise WebError("Web search service rejected the account key", code="authentication")
    if status < 200 or status >= 300:
        raise WebError(f"Web search service returned HTTP {status}", code="upstream_error")
    try:
        payload = response.json()
    except ValueError as exc:
        raise WebError(
            "Web search service returned an invalid JSON response",
            code="invalid_response",
        ) from exc
    if not isinstance(payload, dict):
        raise WebError("Web search service returned an invalid response", code="invalid_response")
    return payload


def _envelope_data(payload: dict) -> dict:
    if payload.get("code") != _CODE_OK:
        raise _backend_error(payload)
    data = payload.get("data")
    if not isinstance(data, dict):
        raise WebError("Web search reply carries no result", code="invalid_response")
    return data


def _backend_error(payload: dict) -> WebError:
    """Map a rejected envelope onto a stable tool error code."""
    code = payload.get("code")
    err_code = payload.get("errCode")
    message = str(payload.get("errMsg") or "").strip()
    if code == _CODE_AUTH:
        return WebError(
            "The add-on account session is no longer valid; sign in again to use web search",
            code="authentication",
        )
    if err_code == _ERR_LOGIC_REJECTED and _BALANCE_MARKER in message:
        return WebError(
            "Not enough Genesis CP for web search; exchange credits and try again",
            code="insufficient_balance",
        )
    if err_code == _ERR_DEPRECATED:
        return WebError(
            "This add-on version can no longer use web search; update the add-on",
            code="deprecated",
        )
    detail = message or f"code={code} errCode={err_code}"
    if code == _CODE_INTERNAL or err_code == _ERR_ADAPTER_UNAVAILABLE:
        return WebError(f"Web search service is temporarily unavailable: {detail}", code="unavailable")
    if err_code == _ERR_INVALID_ARGUMENT:
        return WebError(f"Web search rejected the request: {detail}", code="invalid_arguments")
    return WebError(f"Web search was rejected: {detail}", code="rejected")


def _results(data: dict) -> list[SearchResult]:
    """Bocha ``webPages.value`` entries; a reply without pages has no results."""
    pages = data.get("webPages")
    values = pages.get("value") if isinstance(pages, dict) else None
    if not isinstance(values, list):
        return []
    return [
        SearchResult(
            title=str(value.get("name") or ""),
            url=str(value.get("url") or ""),
            snippet=str(value.get("snippet") or value.get("summary") or ""),
            published_at=str(value.get("datePublished") or value.get("dateLastCrawled") or ""),
        )
        for value in values
        if isinstance(value, dict)
    ]


__all__ = [
    "MAX_BACKEND_COUNT",
    "OfficialSearch",
    "SEARCH_PATH",
    "SearchAccount",
    "search_account",
    "set_search_account",
]
