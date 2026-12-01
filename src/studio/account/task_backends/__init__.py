"""Pluggable task-status backends polled by ``TaskStatusPoller``."""

from .base import (
    LEGACY_BACKEND,
    TaskStatusBackend,
    TextProvider,
)
from .binding import RemoteTaskBinding, resolve_remote_binding
from .legacy_history import LegacyHistoryBackend, parse_legacy_batch_response

__all__ = [
    "LEGACY_BACKEND",
    "TaskStatusBackend",
    "TextProvider",
    "RemoteTaskBinding",
    "resolve_remote_binding",
    "LegacyHistoryBackend",
    "parse_legacy_batch_response",
]
