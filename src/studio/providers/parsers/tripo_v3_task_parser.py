"""Tripo OpenAPI v3 submission response: ``{"code": 0, "data": {"task_id": ...}}``.

Errors arrive as HTTP 4xx/5xx with a numeric ``code``; they are mapped onto
the studio exception family by ``tripo_dcc.relay_errors``, so a bad key, an
empty balance or a rate limit surface consistently with the adapter client.
"""

from typing import Any

import requests

from .base import ResponseParser
from ...account.task_query import VENDOR_TRIPO
from ...account.tripo_dcc.relay_errors import raise_for_tripo_error
from ...core.exception import AsyncTaskSubmitted


def _json_body(response: requests.Response) -> dict:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


class TripoV3TaskParser(ResponseParser):
    def parse(self, response: requests.Response) -> list[tuple[str, Any]]:
        body = _json_body(response)
        raise_for_tripo_error(response.status_code, body, response.headers.get("Retry-After"))

        data = body.get("data")
        task_id = str(data.get("task_id") or "") if isinstance(data, dict) else ""
        if not task_id:
            raise ValueError("Invalid Tripo response: missing task id")

        # 轮询键仍是本地 id; Tripo 生成的 task_id 以 ASYNC_TRIPO 供应商交给插件后端 /v2/history 代查
        raise AsyncTaskSubmitted(task_id, task_type=VENDOR_TRIPO)
