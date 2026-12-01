"""Main-thread scene import progress; records never retain Blender data."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import time
from uuid import uuid4

from .asset_drag_payload import AssetDragPayload


@dataclass(frozen=True)
class SceneDropStep:
    stage: str
    current: int
    total: int
    label: str = ""


@dataclass
class SceneDropJob:
    id: str
    payload: AssetDragPayload
    created_at: float
    step: SceneDropStep
    status: str = "preparing"
    error: str = ""
    finished_at: float = 0.0
    acknowledged: bool = False
    cancel_requested: bool = False
    cancel_rect: tuple[float, float, float, float] | None = None
    close: Callable[[], None] | None = None
    started_monotonic: float = field(default_factory=time.monotonic)
    # (object name, new content) once a drop replaced an object; announced once with Undo.
    replaced: tuple[str, str] | None = None
    replace_announced: bool = False

    @property
    def active(self) -> bool:
        # A failed rollback has no runnable operator, but its unsafe boundary
        # still blocks scene writes until file replacement/add-on teardown.
        return self.status in {"preparing", "running", "rollback_failed"}


_records: dict[str, SceneDropJob] = {}


def scene_drop_records() -> tuple[SceneDropJob, ...]:
    return tuple(_records.values())


def active_scene_drop() -> SceneDropJob | None:
    return next((record for record in _records.values() if record.active), None)


def scene_drop_progress_visible(record: SceneDropJob, *, now: float | None = None) -> bool:
    """Avoid flashing progress for quick imports; errors remain immediately visible."""
    if record.status in {"error", "rollback_failed"}:
        return True
    elapsed = (time.monotonic() if now is None else now) - record.started_monotonic
    return record.active and elapsed >= 0.2


def begin_scene_drop(payload: AssetDragPayload, total: int) -> SceneDropJob:
    if active_scene_drop() is not None:
        raise ValueError("Wait for the current scene import or cancel it")
    while len(_records) >= 32:
        disposable = next((key for key, value in _records.items() if not value.active), None)
        if disposable is None:
            break
        del _records[disposable]
    record = SceneDropJob(uuid4().hex, payload, time.time(),
                          SceneDropStep("Checking scene assets", 0, total))
    _records[record.id] = record
    return record


def request_scene_drop_cancel(identifier: str) -> bool:
    record = _records.get(identifier)
    if record is None or not record.active or record.status == "rollback_failed":
        return False
    record.cancel_requested = True
    return True


def finish_scene_drop(record: SceneDropJob, status: str, error: str = "") -> None:
    record.status, record.error = status, error
    record.finished_at = time.time()
    record.cancel_rect, record.close = None, None


def cancel_scene_drops(*, clear: bool = True) -> None:
    """Call before file replacement/add-on exit while the old IDs are valid."""
    for record in tuple(_records.values()):
        if record.active:
            record.cancel_requested = True
            if record.close is not None:
                record.close()
    if clear:
        _records.clear()


def acknowledge_scene_drop(identifier: str) -> bool:
    record = _records.get(identifier)
    if record is None or record.active:
        return False
    record.acknowledged = True
    return True
