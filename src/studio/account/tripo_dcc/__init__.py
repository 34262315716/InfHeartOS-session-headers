"""Tripo DCC partner adapter: request signing, API-key envelope and endpoints.

The adapter (``/provider/dcc/v1``) authenticates every request twice: an
HMAC-SHA256 signature over method / path / timestamp / nonce / body proves the
call comes from this add-on, and an AES-256-GCM envelope carries the user's
Tripo API key. Both are pure functions here; nothing in this package imports
``bpy``.
"""

from .app_credentials import AppCredentials, app_credentials_for
from .client import (
    DEVICE_APPROVED,
    DEVICE_DENIED,
    DEVICE_EXPIRED,
    DEVICE_PENDING,
    DEVICE_SLOW_DOWN,
    DeviceCode,
    DeviceTokenResult,
    TripoBalance,
    TripoDccClient,
    Wallet,
)
from .clock import SHARED_CLOCK_OFFSET, ClockOffset
from .dcc_account import TripoAccountRecord, TripoAccountStore
from .device_auth import DeviceAuthFlow
from .errors import DccError, parse_dcc_error, raise_for_dcc_error
from .request_auth import DccRequestAuth, RelayBodyTooLargeError
from .endpoints import (
    DCC_PREFIX,
    ENV_PRODUCTION,
    ENV_STAGING,
    REGION_CN,
    REGION_OV,
    adapter_base_url,
    dcc_path,
    developers_url,
    relay_api_base_url,
)
from .signing import (
    EMPTY_BODY_SHA256,
    body_sha256,
    canonical_string,
    open_api_key_envelope,
    seal_api_key,
    sign,
    signed_headers,
)

__all__ = [
    "AppCredentials",
    "app_credentials_for",
    "DEVICE_APPROVED",
    "DEVICE_DENIED",
    "DEVICE_EXPIRED",
    "DEVICE_PENDING",
    "DEVICE_SLOW_DOWN",
    "DeviceCode",
    "DeviceTokenResult",
    "TripoBalance",
    "TripoDccClient",
    "Wallet",
    "ClockOffset",
    "SHARED_CLOCK_OFFSET",
    "TripoAccountRecord",
    "TripoAccountStore",
    "DeviceAuthFlow",
    "DccError",
    "parse_dcc_error",
    "raise_for_dcc_error",
    "DccRequestAuth",
    "RelayBodyTooLargeError",
    "DCC_PREFIX",
    "ENV_PRODUCTION",
    "ENV_STAGING",
    "REGION_CN",
    "REGION_OV",
    "adapter_base_url",
    "dcc_path",
    "developers_url",
    "relay_api_base_url",
    "EMPTY_BODY_SHA256",
    "body_sha256",
    "canonical_string",
    "open_api_key_envelope",
    "seal_api_key",
    "sign",
    "signed_headers",
]
