"""Interactive login flows, one per backend.

The Tripo device authorization is the only login: its key signs the requests
to the addon backend as well as the relay, so ``Account.login()`` and
``Account.login_tripo()`` drive the same flow.
"""

from __future__ import annotations

from .base import AuthProvider
from .tripo_web import TripoWebLogin

__all__ = [
    "AuthProvider",
    "TripoWebLogin",
]
