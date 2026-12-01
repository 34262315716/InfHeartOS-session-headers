"""One credential type for every remote call, whatever header the service wants.

Both remote services authenticate with the user's Tripo API key. The addon
backend and the Tripo DCC relay each want the five signed ``X-Dcc-*`` headers
computed over the bytes that actually leave the socket, which only a
``requests`` ``AuthBase`` hook can do. Callers ask a :class:`Credential` for its
static headers and pass its :attr:`auth` to ``requests``, so switching a call
to another backend only changes which credential is handed in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib

from requests.auth import AuthBase

from .backend_names import LEGACY_BACKEND, TRIPO_BACKEND

JSON_CONTENT_TYPE = "application/json"
FINGERPRINT_HEX_CHARS = 16


def key_fingerprint(secret: str) -> str:
    """Short, one-way identity of a key for comparisons and logs; empty for no key."""
    if not secret:
        return ""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:FINGERPRINT_HEX_CHARS]


@dataclass(frozen=True)
class Credential:
    """A token plus the header shape its service expects."""

    token: str  # raw secret; empty means "not signed in"
    header: str = ""  # static request header carrying the token, for services that take one
    scheme: str = ""  # prefix such as ``Bearer``; empty sends the raw token
    provider: str = LEGACY_BACKEND  # backend this credential authenticates against
    # Send-time signer (``requests`` ``auth=``); when set, no static auth header is
    # emitted because the signature covers the final body and path. Two
    # credentials for the same key and service are the same credential, so the
    # signer instance does not take part in equality.
    auth: AuthBase | None = field(default=None, compare=False)

    def __bool__(self) -> bool:
        return bool(self.token)

    @property
    def fingerprint(self) -> str:
        return key_fingerprint(self.token)

    def header_value(self) -> str:
        return f"{self.scheme} {self.token}" if self.scheme else self.token

    def headers(self, content_type: str = JSON_CONTENT_TYPE) -> dict[str, str]:
        """Static auth header (unless a signer owns authentication) plus ``Content-Type`` (pass ``""`` to omit it)."""
        headers: dict[str, str] = {}
        if self.auth is None and self.header and self.token:
            headers[self.header] = self.header_value()
        if content_type:
            headers["Content-Type"] = content_type
        return headers


def dcc_signed_credential(api_key: str, auth: AuthBase) -> Credential:
    """Tripo API key presented to the addon backend: ``auth`` seals it and signs each request at send time."""
    return Credential(token=api_key, provider=LEGACY_BACKEND, auth=auth)


def tripo_relay_credential(api_key: str, auth: AuthBase) -> Credential:
    """Tripo API key carried through the DCC relay: ``auth`` seals it and signs each request at send time."""
    return Credential(token=api_key, provider=TRIPO_BACKEND, auth=auth)
