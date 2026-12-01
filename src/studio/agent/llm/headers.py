"""Per-model extra request headers, with conversation templating.

Some OpenAI-compatible gateways require a header that identifies the caller's
conversation. OpenCode Go is one: from 2026-09-05 it rejects requests that do
not carry x-opencode-session and expects the same id for every request of one
conversation, so it can route and cache prompts.

A provider or model entry in agent_config.json may declare::

    "extra_headers": {"x-opencode-session": "{session_id}"}

Placeholders:

* {session_id}      -- OpenCode-shaped id (ses_ + 26 base62 chars), derived
                       from the chat session and stable for it.
* {raw_session_id}  -- the add-on's own session id, for gateways that accept
                       an opaque value.

Headers are applied after the transport's own defaults; Content-Type and
Accept stay under the transport's control so a misconfiguration cannot break
SSE framing. When the endpoint is OpenCode and no header was declared, the
session header is added automatically.
"""

from __future__ import annotations

import hashlib
from typing import Iterable, Mapping
from urllib.parse import urlsplit

OPENCODE_HEADER = "x-opencode-session"
SESSION_PLACEHOLDER = "{session_id}"
RAW_SESSION_PLACEHOLDER = "{raw_session_id}"

# Headers the transport owns. A gateway that needs different values for these
# needs a code change, not a configuration entry.
TRANSPORT_HEADERS = frozenset({"content-type", "accept"})

_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_OPENCODE_ID_LENGTH = 26
_OPENCODE_PREFIX = "ses_"
_OPENCODE_HOSTS = ("opencode.ai",)


def normalize_extra_headers(value: object) -> dict[str, str]:
    """Return a clean name -> value map from stored configuration.

    Invalid entries are dropped instead of failing a request: a bad header must
    not make the Agent unusable.
    """
    if not isinstance(value, Mapping):
        return {}
    headers: dict[str, str] = {}
    for raw_name, raw_value in value.items():
        name = str(raw_name).strip()
        if not name or raw_value is None or isinstance(raw_value, bool):
            continue
        text = str(raw_value).strip()
        if not text:
            continue
        headers[name] = text
    return headers


def _base62(digest: bytes, length: int = _OPENCODE_ID_LENGTH) -> str:
    number = int.from_bytes(digest, "big")
    chars: list[str] = []
    while number and len(chars) < length:
        number, remainder = divmod(number, 62)
        chars.append(_ALPHABET[remainder])
    if not chars:
        chars.append(_ALPHABET[0])
    return "".join(reversed(chars)).rjust(length, "0")[:_OPENCODE_ID_LENGTH]


def opencode_session_id(session_id: str) -> str:
    """Derive a stable ses_-shaped id from one chat session.

    OpenCode does not publish the generator it uses, only the shape and the
    requirement that a conversation keeps one value. A hash keeps our own
    session identifiers out of the header.
    """
    raw = str(session_id or "").strip()
    if not raw:
        return ""
    digest = hashlib.sha256(("infheartos:session:" + raw).encode("utf-8")).digest()
    return _OPENCODE_PREFIX + _base62(digest)


def is_opencode_endpoint(base_url: str) -> bool:
    try:
        host = (urlsplit(str(base_url or "").strip()).hostname or "").lower()
    except ValueError:
        return False
    return any(host == item or host.endswith("." + item) for item in _OPENCODE_HOSTS)


def resolve_extra_headers(
    model: object,
    session_id: str = "",
    *,
    fallback_session_id: str = "",
) -> dict[str, str]:
    """Resolve one model's headers for the current conversation.

    session_id may be empty for auxiliary requests; fallback_session_id then
    keeps them on a stable id instead of sending a different value per call.
    """
    headers = normalize_extra_headers(getattr(model, "extra_headers", None))
    raw = str(session_id or "").strip() or str(fallback_session_id or "").strip()
    shaped = opencode_session_id(raw) if raw else ""

    resolved: dict[str, str] = {}
    for name, value in headers.items():
        text = value
        if RAW_SESSION_PLACEHOLDER in text:
            text = text.replace(RAW_SESSION_PLACEHOLDER, raw)
        if SESSION_PLACEHOLDER in text:
            text = text.replace(SESSION_PLACEHOLDER, shaped)
        resolved[name] = text

    declared = {name.lower() for name in resolved}
    if (
        shaped
        and OPENCODE_HEADER not in declared
        and is_opencode_endpoint(getattr(model, "base_url", ""))
    ):
        resolved[OPENCODE_HEADER] = shaped
    return resolved


def merge_headers(base: Mapping[str, str], extra: Mapping[str, str] | None) -> dict[str, str]:
    """Apply user-declared headers on top of the transport's own defaults."""
    headers = {str(key): str(value) for key, value in base.items()}
    for raw_name, raw_value in (extra or {}).items():
        name = str(raw_name).strip()
        if not name or name.lower() in TRANSPORT_HEADERS:
            continue
        headers[name] = str(raw_value)
    return headers


def describe(headers: Mapping[str, str], secret_names: Iterable[str] = ("authorization",)) -> str:
    """One-line diagnostic that never prints credential values."""
    hidden = {name.lower() for name in secret_names}
    parts = []
    for name, value in headers.items():
        parts.append(name + "=***" if name.lower() in hidden else name + "=" + value)
    return ", ".join(parts)
