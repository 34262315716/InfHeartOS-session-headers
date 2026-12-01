"""Which status backend polls a submitted task, and what it is asked with.

Every task is polled under our own request ID. A task run on Tripo through
the DCC relay also hands the addon backend its Tripo task ID and the
``ASYNC_TRIPO`` vendor, so ``/v2/history`` can import it, plus the pre-upload
set of its input image when there is one; the task IDs the backend returns
for its own image / video submissions are informational and never enter a
query.
"""

from __future__ import annotations

from dataclasses import dataclass

from .base import LEGACY_BACKEND
from ..session_scope import SessionScope
from ..task_query import TaskQuery, normalize_task_type

STATUS_BACKEND_KEY = "status_backend"
BACKEND_TASK_IDS_KEY = "backend_task_ids"
TASK_TYPE_KEY = "task_type"
RESOURCE_SET_ID_KEY = "resource_set_id"


@dataclass(frozen=True)
class RemoteTaskBinding:
    """How a local task is looked up on its status backend."""

    backend: str  # status backend name
    req_id: str  # local request ID: the poll key
    task_id: str = ""  # vendor task ID of an imported (relay) task
    task_type: str = ""  # vendor; set together with task_id
    resource_set_id: int | None = None  # pre-upload set of a Tripo image-to-model / image-to-image input

    scope: SessionScope | None = None

    @property
    def query(self) -> TaskQuery:
        return TaskQuery(self.req_id, self.task_id, self.task_type, self.resource_set_id, self.scope)


def resource_set_id_from(value: object) -> int | None:
    """A stored pre-upload set as the backend's positive int64, or ``None`` for anything else."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        try:
            parsed = int(value)
        except ValueError:
            return None
        return parsed if parsed > 0 else None
    return None


def resolve_remote_binding(task_id: str, metadata: dict) -> RemoteTaskBinding:
    """Binding from a submitted ``TaskResult.metadata``; legacy when unmarked."""
    scope_data = metadata.get("session_scope")
    scope = SessionScope.from_dict(scope_data) if isinstance(scope_data, dict) else None
    backend = str(metadata.get(STATUS_BACKEND_KEY) or LEGACY_BACKEND)
    task_type = normalize_task_type(str(metadata.get(TASK_TYPE_KEY) or ""))
    remote_ids = [str(value) for value in (metadata.get(BACKEND_TASK_IDS_KEY) or ()) if value]
    # A vendor task ID means something to the addon backend only together with its vendor.
    if not task_type or not remote_ids:
        return RemoteTaskBinding(backend, task_id, scope=scope)
    return RemoteTaskBinding(
        backend, task_id, remote_ids[0], task_type, resource_set_id_from(metadata.get(RESOURCE_SET_ID_KEY)), scope
    )
