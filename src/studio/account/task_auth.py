"""Credentials and URLs a generation task freezes when it is created.

Preferences and the account session belong to Blender's main thread. A task
captures them once at construction; its worker thread then reads only these
plain values and never asks ``Account`` or ``URLConfigManager`` anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .session_scope import SessionScope
    from .credential import Credential


@dataclass(frozen=True)
class TaskAuth:
    backend: Credential  # addon-backend session: pre-upload and the backend's own services
    endpoint: Credential  # model endpoint credential; the relay signer for Tripo-routed models
    backend_base_url: str  # addon-backend service root, e.g. ``{root}/v1/resource/upload-ticket``
    endpoint_url: str  # model endpoint URL with its placeholders resolved

    scope: SessionScope | None = None


__all__ = ["TaskAuth"]
