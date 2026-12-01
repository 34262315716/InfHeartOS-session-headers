"""Shared validation of signed feedback API envelopes and scalar fields."""
from __future__ import annotations

from collections.abc import Mapping

import requests

from .backend_errors import CODE_OK, raise_for_backend_error
from ..core.exception import RateLimitedException, parse_retry_after
from ...logger import logger

JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
_RATE_LIMIT_MESSAGE = "Too many requests; please try again shortly"


def _envelope(resp: requests.Response) -> Mapping[str, JsonValue]:
    """Validate a wrapped reply and return its body.

    HTTP 429 is authoritative for throttling (checked before
    ``raise_for_status``); any other failure is left to ``requests``. A body
    that is not a mapping with an integer ``code`` is malformed, a non-zero
    ``code`` is mapped by :func:`raise_for_backend_error`.
    """
    if resp.status_code == 429:
        retry_after = parse_retry_after(resp.headers.get("Retry-After"))
        raise RateLimitedException(_RATE_LIMIT_MESSAGE, retry_after)
    resp.raise_for_status()
    body = resp.json()
    if not isinstance(body, Mapping):
        raise ValueError("Feedback request failed")
    code = body.get("code")
    if not isinstance(code, int) or isinstance(code, bool):
        raise ValueError("Feedback request failed")
    if code != CODE_OK:
        error_code = body.get("errCode")
        logger.warning("Feedback rejected: code=%s errCode=%s", code,
                       error_code if type(error_code) is int else None)
        raise_for_backend_error(dict(body))
    return body


def _data_mapping(body: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    """The ``data`` object of a successful envelope, or ``ValueError`` when malformed."""
    data = body.get("data")
    if not isinstance(data, Mapping):
        raise ValueError("Feedback reply is malformed")
    return data


def _field_str(raw: Mapping[str, JsonValue], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str):
        raise ValueError(f"Feedback reply is missing {key}")
    return value


def _field_int(raw: Mapping[str, JsonValue], key: str) -> int:
    value = raw.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"Feedback reply is missing {key}")
    return value


def _field_id(raw: Mapping[str, JsonValue], key: str) -> int:
    """Long IDs may be serialized as decimal strings by the deployed backend."""
    value = raw.get(key)
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if not isinstance(value, int) or isinstance(value, bool) or not 0 < value <= 9223372036854775807:
        raise ValueError(f"Feedback reply is missing {key}")
    return value


