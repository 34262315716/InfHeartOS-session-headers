"""Shared contracts and helpers for outbound webhook providers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import requests


@dataclass(frozen=True)
class WebhookNotification:
    event_id: str
    title: str
    body: str
    severity: str
    source: str
    created_at: float


@dataclass(frozen=True)
class PreparedWebhookRequest:
    endpoint: str
    payload: dict[str, object]
    headers: dict[str, str] | None = None


class WebhookDeliveryError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


RequestBuilder = Callable[
    [WebhookNotification, str, str, int],
    PreparedWebhookRequest,
]
ResponseValidator = Callable[[requests.Response], None]


@dataclass(frozen=True)
class ProviderAdapter:
    build_request: RequestBuilder
    validate_response: ResponseValidator


def limit_text(text: str, limit: int) -> str:
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "…"


def limit_utf8_text(text: str, limit: int) -> str:
    """Truncate text without splitting a UTF-8 sequence."""

    value = str(text or "").strip()
    encoded = value.encode("utf-8")
    if len(encoded) <= limit:
        return value
    suffix = "…"
    suffix_size = len(suffix.encode("utf-8"))
    if limit < suffix_size:
        return ""
    prefix = encoded[: limit - suffix_size].decode("utf-8", errors="ignore")
    return prefix.rstrip() + suffix


def format_notification_text(
    notification: WebhookNotification,
    *,
    body_limit: int,
) -> str:
    severity_icon = {
        "success": "✅",
        "warning": "⚠️",
        "error": "❌",
        "info": "ℹ️",
    }.get(notification.severity, "ℹ️")
    title = limit_text(" ".join(notification.title.split()), 120)
    source = limit_text(" ".join(notification.source.split()), 60)
    body = limit_text(notification.body, body_limit)
    heading = f"{severity_icon} {title}" if title else severity_icon
    if source:
        heading = f"{heading}  [{source}]"
    return f"{heading}\n\n{body}" if body else heading


def require_success_status(
    response: requests.Response,
    provider_name: str,
) -> None:
    if response.status_code == 429 or response.status_code >= 500:
        raise WebhookDeliveryError(
            f"{provider_name} HTTP {response.status_code}",
            retryable=True,
            retry_after=response_retry_after(response),
        )
    if not 200 <= response.status_code < 300:
        raise WebhookDeliveryError(
            f"{provider_name} HTTP {response.status_code}"
        )


def response_json_object(
    response: requests.Response,
    provider_name: str,
) -> dict[str, object]:
    try:
        payload = response.json()
    except (TypeError, ValueError) as exc:
        raise WebhookDeliveryError(
            f"{provider_name} returned invalid JSON"
        ) from exc
    if not isinstance(payload, dict):
        raise WebhookDeliveryError(
            f"{provider_name} returned an invalid response"
        )
    return payload


def parse_retry_after(value: object) -> float | None:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def response_retry_after(response: requests.Response) -> float | None:
    return parse_retry_after(response.headers.get("Retry-After"))
