"""What the addon backend's ``/v2/history`` needs to find one task.

``reqId`` is our own request ID: the poll key of every task and the key of
the response ``data`` map. The backend looks its own image / video tasks up
by ``reqId`` alone; the local task ids it returns on submission are never
sent back. A task created on Tripo through the DCC relay is unknown to the
backend until the plugin imports it, so its query item also names the vendor
(``type: ASYNC_TRIPO``) and the Tripo ``taskId``; an image-to-model or
image-to-image task may add the pre-upload set that holds its input images
(``resourceSetId``). Once a task is stored, the backend ignores ``type`` and
``taskId``; a ``reqId`` it has never stored comes back ``UNKNOWN`` unless the
item carries both.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .session_scope import SessionScope

# The vendor of tasks the plugin imports into the addon backend: created on Tripo through the DCC relay.
VENDOR_TRIPO = "ASYNC_TRIPO"
# The backend accepts at most this many query items per request.
MAX_QUERIES_PER_REQUEST = 32
# Task kinds recorded before the backend fixed the vendor enum, read back as vendors.
_LEGACY_TASK_TYPES = {"TRIPO_MODEL_GEN": VENDOR_TRIPO}


def normalize_task_type(value: str) -> str:
    """The vendor a stored task kind stands for; unknown values pass through unchanged."""
    return _LEGACY_TASK_TYPES.get(value, value)


@dataclass(frozen=True)
class TaskQuery:
    """One ``/v2/history`` query item."""

    req_id: str
    task_id: str = ""  # vendor task ID (the Tripo task id); the backend's own task ids are informational
    task_type: str = ""  # vendor such as ASYNC_TRIPO; empty means the backend's own task
    resource_set_id: int | None = None  # pre-upload set of a Tripo image-to-model / image-to-image input

    scope: SessionScope | None = None
    expect_splat: bool = False  # Local result validation. Not sent to DCC.

    @property
    def identity(self) -> str:
        return f"{self.scope.cache_key}:{self.req_id}" if self.scope else self.req_id

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_type", normalize_task_type(self.task_type))

    @property
    def imports_vendor_task(self) -> bool:
        """Whether this item asks the backend to import a vendor task (needs both vendor and task ID)."""
        return bool(self.task_type and self.task_id)

    def payload(self) -> dict[str, str | int]:
        """Request form of this item: ``reqId`` alone for the backend's own tasks."""
        if not self.imports_vendor_task:
            return {"reqId": self.req_id}
        item: dict[str, str | int] = {
            "type": self.task_type,
            "reqId": self.req_id,
            "taskId": self.task_id,
        }
        if self.resource_set_id is not None:
            item["resourceSetId"] = self.resource_set_id
        return item

    @property
    def response_key(self) -> str:
        """Key of this task in a ``/v2/history`` response ``data`` map."""
        return self.req_id


__all__ = [
    "MAX_QUERIES_PER_REQUEST",
    "VENDOR_TRIPO",
    "TaskQuery",
    "normalize_task_type",
]
