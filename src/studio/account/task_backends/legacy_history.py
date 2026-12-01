"""Task status through the addon backend's ``POST /v2/history`` endpoint.

``POST`` carries the same JSON body as the older ``GET /v2/history``; some
proxies drop a GET body, so the poller no longer relies on it.

The JSON body lists one :class:`TaskQuery` payload per task, at most
``MAX_QUERIES_PER_REQUEST`` of them. The backend's own tasks are looked up
by ``reqId`` alone; a task created on Tripo through the DCC relay is imported
with its vendor and Tripo task id (and, for image-to-model / image-to-image,
the pre-upload set)::

    [
        {"type": "ASYNC_TRIPO", "reqId": "<local id>", "taskId": "<tripo task id>",
         "resourceSetId": 585196527257911298},
        {"reqId": "<local id>"}
    ]

Response shape (business failures arrive as HTTP 200 with a non-zero outer
``code`` and no ``data``)::

    {
        "responseId": "2009467300415012864",
        "code": 0,
        "data": {
            "<reqId>": {
                "state": "SUCCESS",
                "msg": "",
                "usedTime": 38,
                "inline_data": [
                    {"type": "TEXT", "content": "..."},
                    {"type": "IMAGE", "content": "https://..."}
                ]
            }
        }
    }

``code == -4`` is the authentication family (``errCode`` -4000: no login
headers, or the adapter rejected the key / account; -4001 kept defensively);
the key is unusable and the caller asks for re-login. ``-1/-1000`` (signature,
clock or envelope rejected) keeps the session.
``-3/-6010`` means the backend could not reach the Tripo adapter: the poll
says nothing about the tasks and the backend is polled again after a pause.
"""

from __future__ import annotations

from collections.abc import Callable

import requests

from .base import LEGACY_BACKEND, TextProvider
from ..backend_errors import raise_for_backend_error
from ..credential import Credential
from ..task_history import TaskStatus, TaskStatusData, parse_credits_consumed
from ..task_query import MAX_QUERIES_PER_REQUEST, VENDOR_TRIPO, TaskQuery
from ...core.splat import is_splat_path
from ....logger import logger
from ....network import get_signed_session

_INLINE_URL_TYPES = frozenset({"IMAGE", "TEXT", "MODEL", "VIDEO", "AUDIO"})
_REQUEST_TIMEOUT = 10


def raise_for_legacy_business_error(response_json: dict) -> None:
    """Raise when the outer ``code`` says the query itself was rejected.

    Without this an auth failure looks like "every task is missing" and the
    tasks would be marked not found instead of asking the user to log in.
    The mapping is the shared backend table (``account.backend_errors``).
    """
    raise_for_backend_error(response_json)


def extract_inline_urls(inline_data: list[dict[str, str]]) -> list[str]:
    """Result locations from ``inline_data`` (TEXT content is inline, not a URL)."""
    urls: list[str] = []
    for item in inline_data:
        item_type = str(item.get("type", "")).upper()
        content = item.get("content", "")
        if item_type in _INLINE_URL_TYPES and content:
            urls.append(content)
    return urls


def parse_legacy_batch_response(response_json: dict, queries: list[TaskQuery]) -> dict[str, TaskStatusData]:
    """Status of each reported query, keyed by ``req_id``."""
    raise_for_legacy_business_error(response_json)
    result: dict[str, TaskStatusData] = {}
    data = response_json.get("data") or {}
    for query in queries:
        task_info = data.get(query.response_key)
        if task_info is None:
            continue
        inline_data = task_info.get("inline_data") or []
        state = TaskStatus(task_info.get("state", TaskStatus.UNKNOWN.value))
        splat_url = next((
            content for row in inline_data
            if str(row.get("type") or "").upper() == "MODEL"
            and isinstance(content := row.get("content"), str)
            and content.startswith(("http://", "https://"))
            and is_splat_path(content, expected=query.expect_splat)
        ), None)
        result[query.req_id] = TaskStatusData(
            task_id=query.req_id,
            state=state,
            urls=[url for url in extract_inline_urls(inline_data) if url != splat_url],
            progress=1.0 if state == TaskStatus.SUCCESS else 0.0,
            error_message=task_info.get("msg"),
            credits_consumed=(parse_credits_consumed(task_info.get("creditsConsumed"))
                              if state.is_success() and query.task_type == VENDOR_TRIPO and query.imports_vendor_task else None),
            splat_url=splat_url if splat_url is not None else ("" if query.expect_splat else None),
        )
    return result


class LegacyHistoryBackend:
    """Batch status from the addon backend, authenticated with the account session credential."""

    name = LEGACY_BACKEND
    interval = 5.0
    batch_limit = MAX_QUERIES_PER_REQUEST

    def __init__(
        self,
        base_url: TextProvider,
        credential: Callable[[], Credential],
        session_factory: Callable[[], requests.Session] = get_signed_session,
    ) -> None:
        self._base_url = base_url
        # Read once per poll: the session follows re-login and environment switches.
        self._credential = credential
        self._session_factory = session_factory

    def is_ready(self) -> bool:
        # /v2/history needs a login; without a token the backend answers -4000
        # for every poll. Tasks stay pending so they resume after re-login.
        return bool(self._credential())

    def current_token(self) -> str:
        return self._credential().token

    def fetch(self, queries: list[TaskQuery]) -> dict[str, TaskStatusData]:
        return parse_legacy_batch_response(self.fetch_raw(queries), queries)

    def fetch_raw(self, queries: list[TaskQuery]) -> dict:
        url = f"{self._base_url().rstrip('/')}/v2/history"
        credential = self._credential()
        try:
            session = self._session_factory()
            resp = session.post(
                url,
                headers=credential.headers(),
                json=[query.payload() for query in queries],
                timeout=_REQUEST_TIMEOUT,
                auth=credential.auth,
            )
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as e:
            logger.error(f"Failed to fetch task status: {e}")
            raise
