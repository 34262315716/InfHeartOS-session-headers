"""Task-status backend contract shared by the poller and the sync service.

A backend knows how to ask one remote service for the status of a batch of
tasks and how to translate that service's response and error conventions
into :class:`TaskStatusData` and the studio's exception family. The poller
only depends on this contract, so each backend keeps its own interval, batch
limit and back-off rules. The addon backend's ``/v2/history`` is the only one
registered; it also resolves tasks run on Tripo through the DCC relay.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from ..backend_names import LEGACY_BACKEND
from ..task_history import TaskStatusData
from ..task_query import TaskQuery

__all__ = [
    "LEGACY_BACKEND",
    "TaskStatusBackend",
    "TextProvider",
]

TextProvider = Callable[[], str]


class TaskStatusBackend(Protocol):
    """One remote status source.

    ``fetch`` returns only the tasks the service reported, keyed by
    ``req_id``; tasks missing from the result are treated as "not found" by
    the caller. Authentication, quota and rate-limit failures are raised as
    the studio exception types so the sync service can react per backend
    instead of per task.
    """

    @property
    def name(self) -> str:
        """Stable registry key (``LEGACY_BACKEND``)."""

    @property
    def interval(self) -> float:
        """Preferred seconds between two polls of this backend."""

    @property
    def batch_limit(self) -> int:
        """Maximum query items one ``fetch`` call may carry."""

    def is_ready(self) -> bool:
        """Whether a credential is available; polling is skipped otherwise."""

    def current_token(self) -> str:
        """Credential in use; an auth rejection is reported once per value."""

    def fetch(self, queries: list[TaskQuery]) -> dict[str, TaskStatusData]:
        """Query the remote status of ``queries``."""
