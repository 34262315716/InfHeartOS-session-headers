"""Protocol adapters for supported outbound notification webhooks."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests

from .webhook_provider import (
    PreparedWebhookRequest,
    ProviderAdapter,
    WebhookDeliveryError,
    WebhookNotification,
    format_notification_text,
    limit_text,
    limit_utf8_text,
    parse_retry_after,
    require_success_status,
    response_json_object,
    response_retry_after,
)


PROVIDER_FEISHU = "feishu"
PROVIDER_WECOM = "wecom"
PROVIDER_DINGTALK = "dingtalk"
PROVIDER_SLACK = "slack"
PROVIDER_DISCORD = "discord"
PROVIDER_GENERIC = "generic"
DEFAULT_PROVIDER = PROVIDER_FEISHU

WEBHOOK_PROVIDER_ITEMS = (
    (
        PROVIDER_FEISHU,
        "Feishu",
        "Send notifications through a Feishu custom bot",
    ),
    (
        PROVIDER_WECOM,
        "WeCom",
        "Send notifications through a WeCom group bot",
    ),
    (
        PROVIDER_DINGTALK,
        "DingTalk",
        "Send notifications through a DingTalk custom bot",
    ),
    (
        PROVIDER_SLACK,
        "Slack",
        "Send notifications through a Slack incoming webhook",
    ),
    (
        PROVIDER_DISCORD,
        "Discord",
        "Send notifications through a Discord webhook",
    ),
    (
        PROVIDER_GENERIC,
        "Generic JSON",
        "Send normalized notification JSON to an HTTPS endpoint",
    ),
)

_FEISHU_RETRYABLE_CODES = frozenset({11232})
_DINGTALK_RETRYABLE_CODES = frozenset({-1})
_WECOM_RETRYABLE_CODES = frozenset({-1})


def _build_feishu_payload(
    notification: WebhookNotification,
    secret: str,
    timestamp: int,
) -> dict[str, object]:
    text = format_notification_text(notification, body_limit=2700)
    # Feishu limits the entire JSON request to 20 KB. ``requests`` escapes
    # non-ASCII text by default, so emoji can occupy twelve JSON bytes each.
    if len(json.dumps(text, ensure_ascii=True).encode("utf-8")) > 18_000:
        text = limit_text(text, 1400)
    payload: dict[str, object] = {
        "msg_type": "text",
        "content": {"text": text},
    }
    if secret:
        timestamp_text = str(timestamp)
        string_to_sign = f"{timestamp_text}\n{secret}"
        digest = hmac.new(
            string_to_sign.encode("utf-8"),
            digestmod=hashlib.sha256,
        ).digest()
        payload["timestamp"] = timestamp_text
        payload["sign"] = base64.b64encode(digest).decode("ascii")
    return payload


def _build_feishu_request(
    notification: WebhookNotification,
    endpoint: str,
    secret: str,
    timestamp: int,
) -> PreparedWebhookRequest:
    return PreparedWebhookRequest(
        endpoint=endpoint,
        payload=_build_feishu_payload(notification, secret, timestamp),
    )


def _validate_feishu_response(response: requests.Response) -> None:
    require_success_status(response, "Feishu")
    payload = response_json_object(response, "Feishu")
    code = payload.get("code", payload.get("StatusCode"))
    if code == 0:
        return
    message = str(
        payload.get("msg", payload.get("StatusMessage", "unknown error"))
    )
    raise WebhookDeliveryError(
        f"Feishu code {code}: {message}",
        retryable=code in _FEISHU_RETRYABLE_CODES,
    )


def _replace_query_parameters(
    endpoint: str,
    parameters: dict[str, str],
) -> str:
    parsed = urlsplit(endpoint)
    query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key not in parameters
    ]
    query.extend(parameters.items())
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            urlencode(query),
            parsed.fragment,
        )
    )


def _build_dingtalk_request(
    notification: WebhookNotification,
    endpoint: str,
    secret: str,
    timestamp: int,
) -> PreparedWebhookRequest:
    if secret:
        timestamp_ms = str(timestamp * 1000)
        string_to_sign = f"{timestamp_ms}\n{secret}"
        digest = hmac.new(
            secret.encode("utf-8"),
            string_to_sign.encode("utf-8"),
            digestmod=hashlib.sha256,
        ).digest()
        endpoint = _replace_query_parameters(
            endpoint,
            {
                "timestamp": timestamp_ms,
                "sign": base64.b64encode(digest).decode("ascii"),
            },
        )
    text = format_notification_text(notification, body_limit=10_000)
    idempotency_source = notification.event_id or (
        f"{notification.created_at}:{notification.title}:{notification.body}"
    )
    return PreparedWebhookRequest(
        endpoint=endpoint,
        payload={
            "msgtype": "text",
            "msgUuid": hashlib.sha256(
                idempotency_source.encode("utf-8")
            ).hexdigest(),
            "text": {"content": limit_utf8_text(text, 18_000)},
        },
    )


def _validate_dingtalk_response(response: requests.Response) -> None:
    require_success_status(response, "DingTalk")
    payload = response_json_object(response, "DingTalk")
    code = payload.get("errcode")
    if code == 0:
        return
    message = str(payload.get("errmsg", "unknown error"))
    raise WebhookDeliveryError(
        f"DingTalk code {code}: {message}",
        retryable=code in _DINGTALK_RETRYABLE_CODES,
    )


def _neutralize_wecom_mentions(text: str) -> str:
    return text.replace("<@", "＜@")


def _build_wecom_request(
    notification: WebhookNotification,
    endpoint: str,
    _secret: str,
    _timestamp: int,
) -> PreparedWebhookRequest:
    text = format_notification_text(notification, body_limit=1800)
    return PreparedWebhookRequest(
        endpoint=endpoint,
        payload={
            "msgtype": "text",
            "text": {
                "content": limit_utf8_text(
                    _neutralize_wecom_mentions(text),
                    2000,
                )
            },
        },
    )


def _validate_wecom_response(response: requests.Response) -> None:
    require_success_status(response, "WeCom")
    payload = response_json_object(response, "WeCom")
    code = payload.get("errcode")
    if code == 0:
        return
    message = str(payload.get("errmsg", "unknown error"))
    raise WebhookDeliveryError(
        f"WeCom code {code}: {message}",
        retryable=code in _WECOM_RETRYABLE_CODES,
    )


def _build_slack_request(
    notification: WebhookNotification,
    endpoint: str,
    _secret: str,
    _timestamp: int,
) -> PreparedWebhookRequest:
    text = format_notification_text(notification, body_limit=3800)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return PreparedWebhookRequest(
        endpoint=endpoint,
        payload={
            "text": limit_text(text, 4000),
            "mrkdwn": False,
        },
    )


def _validate_slack_response(response: requests.Response) -> None:
    require_success_status(response, "Slack")


def _build_discord_request(
    notification: WebhookNotification,
    endpoint: str,
    _secret: str,
    _timestamp: int,
) -> PreparedWebhookRequest:
    text = format_notification_text(notification, body_limit=1900)
    return PreparedWebhookRequest(
        endpoint=_replace_query_parameters(endpoint, {"wait": "true"}),
        payload={
            "content": limit_text(text, 2000),
            "allowed_mentions": {"parse": []},
        },
    )


def _validate_discord_response(response: requests.Response) -> None:
    if response.status_code == 429:
        retry_after = response_retry_after(response)
        if retry_after is None:
            try:
                payload = response.json()
            except (TypeError, ValueError):
                payload = None
            if isinstance(payload, dict):
                retry_after = parse_retry_after(payload.get("retry_after"))
        raise WebhookDeliveryError(
            "Discord HTTP 429",
            retryable=True,
            retry_after=retry_after,
        )
    require_success_status(response, "Discord")
    if response.status_code == 204:
        raise WebhookDeliveryError(
            "Discord did not confirm that the message was saved"
        )


def _build_generic_request(
    notification: WebhookNotification,
    endpoint: str,
    secret: str,
    _timestamp: int,
) -> PreparedWebhookRequest:
    if "\r" in secret or "\n" in secret:
        raise WebhookDeliveryError(
            "Generic JSON bearer token contains invalid characters"
        )
    headers = {"Authorization": f"Bearer {secret}"} if secret else None
    return PreparedWebhookRequest(
        endpoint=endpoint,
        payload={
            "event_type": "notification",
            "event_id": notification.event_id,
            "title": notification.title,
            "body": notification.body,
            "severity": notification.severity,
            "source": notification.source,
            "created_at": notification.created_at,
        },
        headers=headers,
    )


def _validate_generic_response(response: requests.Response) -> None:
    require_success_status(response, "Generic JSON webhook")


_PROVIDER_ADAPTERS = {
    PROVIDER_FEISHU: ProviderAdapter(
        build_request=_build_feishu_request,
        validate_response=_validate_feishu_response,
    ),
    PROVIDER_WECOM: ProviderAdapter(
        build_request=_build_wecom_request,
        validate_response=_validate_wecom_response,
    ),
    PROVIDER_DINGTALK: ProviderAdapter(
        build_request=_build_dingtalk_request,
        validate_response=_validate_dingtalk_response,
    ),
    PROVIDER_SLACK: ProviderAdapter(
        build_request=_build_slack_request,
        validate_response=_validate_slack_response,
    ),
    PROVIDER_DISCORD: ProviderAdapter(
        build_request=_build_discord_request,
        validate_response=_validate_discord_response,
    ),
    PROVIDER_GENERIC: ProviderAdapter(
        build_request=_build_generic_request,
        validate_response=_validate_generic_response,
    ),
}


def get_provider_adapter(provider: str) -> ProviderAdapter | None:
    return _PROVIDER_ADAPTERS.get(provider)
