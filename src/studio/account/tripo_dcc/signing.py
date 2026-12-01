"""Request signature and API-key envelope of the Tripo DCC adapter (doc §2).

Signature::

    canonical = METHOD \\n PATH \\n TIMESTAMP \\n NONCE \\n sha256_hex(body)
    X-Dcc-Signature = hex( HMAC-SHA256(hmac_secret, canonical) )

``PATH`` includes the ``/provider/dcc/v1`` prefix and excludes the query
string; ``body`` is the exact bytes put on the wire (an empty body hashes the
empty string). Envelope::

    X-Dcc-Api-Key = v1.<kid>.base64url( nonce(12) || AES-256-GCM(json{"k","t"}) || tag )

without ``=`` padding. Both carry a Unix-second timestamp that the server
accepts within ±300 s, so headers are produced immediately before sending and
never cached. Everything here is deterministic given ``timestamp`` / ``nonce``
so tests can pin the documented vectors.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

from . import aes_gcm
from .app_credentials import AppCredentials

ENVELOPE_VERSION = "v1"
EMPTY_BODY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
# Server-side acceptance window for both timestamps (doc §2.2 / §2.3).
TIMESTAMP_WINDOW_SECONDS = 300
NONCE_HEX_CHARS = 16

HEADER_APP_ID = "X-Dcc-App-Id"
HEADER_TIMESTAMP = "X-Dcc-Timestamp"
HEADER_NONCE = "X-Dcc-Nonce"
HEADER_SIGNATURE = "X-Dcc-Signature"
HEADER_API_KEY = "X-Dcc-Api-Key"
HEADER_REQUEST_ID = "X-Dcc-Request-Id"


def body_sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def canonical_string(method: str, path: str, timestamp: str, nonce: str, body: bytes) -> str:
    """The five LF-joined segments the server signs; ``path`` must not carry a query."""
    if "?" in path:
        raise ValueError("signature path must not include the query string")
    return "\n".join((method.upper(), path, timestamp, nonce, body_sha256(body)))


def sign(hmac_secret: str, canonical: str) -> str:
    return hmac.new(hmac_secret.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256).hexdigest()


def _base64url_no_pad(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _base64url_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def seal_api_key(
    aes_key: bytes,
    kid: str,
    api_key: str,
    *,
    timestamp: int,
    nonce: bytes | None = None,
) -> str:
    """``v1.<kid>.<base64url(nonce || ciphertext || tag)>`` for one request."""
    if len(aes_key) != 32:
        raise ValueError("Tripo DCC aes_key must be 32 bytes")
    nonce = secrets.token_bytes(aes_gcm.NONCE_BYTES) if nonce is None else nonce
    plaintext = json.dumps({"k": api_key, "t": int(timestamp)}, separators=(",", ":")).encode("utf-8")
    sealed = aes_gcm.encrypt(aes_key, nonce, plaintext)
    return f"{ENVELOPE_VERSION}.{kid}.{_base64url_no_pad(nonce + sealed)}"


def open_api_key_envelope(aes_key: bytes, envelope: str) -> tuple[str, str, int]:
    """Inverse of :func:`seal_api_key` → ``(kid, api_key, timestamp)``; used by tests and self-checks."""
    version, kid, payload = envelope.split(".", 2)
    if version != ENVELOPE_VERSION:
        raise ValueError(f"unsupported envelope version {version!r}")
    raw = _base64url_decode(payload)
    nonce, sealed = raw[:aes_gcm.NONCE_BYTES], raw[aes_gcm.NONCE_BYTES:]
    plaintext = json.loads(aes_gcm.decrypt(aes_key, nonce, sealed).decode("utf-8"))
    return kid, str(plaintext["k"]), int(plaintext["t"])


def signed_headers(
    app: AppCredentials,
    method: str,
    path: str,
    body: bytes,
    *,
    api_key: str = "",
    request_id: str = "",
    timestamp: int | None = None,
    nonce: str | None = None,
    envelope_nonce: bytes | None = None,
) -> dict[str, str]:
    """All ``X-Dcc-*`` headers for one request.

    ``api_key`` empty means the two device-authorization endpoints, which take
    the signature only. The optional attribution header (a local account id)
    is never sent: the key alone identifies the user. ``timestamp`` / ``nonce``
    default to now / random and exist for deterministic tests.
    """
    now = int(time.time()) if timestamp is None else int(timestamp)
    timestamp_text = str(now)
    nonce_text = secrets.token_hex(NONCE_HEX_CHARS // 2) if nonce is None else nonce
    headers = {
        HEADER_APP_ID: app.app_id,
        HEADER_TIMESTAMP: timestamp_text,
        HEADER_NONCE: nonce_text,
        HEADER_SIGNATURE: sign(app.hmac_secret, canonical_string(method, path, timestamp_text, nonce_text, body)),
    }
    if api_key:
        headers[HEADER_API_KEY] = seal_api_key(app.aes_key, app.kid, api_key, timestamp=now, nonce=envelope_nonce)
    if request_id:
        headers[HEADER_REQUEST_ID] = request_id
    return headers


__all__ = [
    "EMPTY_BODY_SHA256",
    "ENVELOPE_VERSION",
    "HEADER_API_KEY",
    "HEADER_APP_ID",
    "HEADER_NONCE",
    "HEADER_REQUEST_ID",
    "HEADER_SIGNATURE",
    "HEADER_TIMESTAMP",
    "NONCE_HEX_CHARS",
    "TIMESTAMP_WINDOW_SECONDS",
    "body_sha256",
    "canonical_string",
    "open_api_key_envelope",
    "seal_api_key",
    "sign",
    "signed_headers",
]
