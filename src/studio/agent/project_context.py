"""Process-local file ownership for conversations and queued Blender work.

Only Blender load handlers advance the epoch. Scene changes, save-as and undo
do not invalidate work. Worker threads never read bpy to determine ownership.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from uuid import uuid4

_lock = RLock()
_epoch = 0
_project_id = uuid4().hex
_filepath = ""
_loading = False
path_saved_listeners: list[Callable[[str, str], None]] = []
# Called on the main thread when Blender starts loading another file.
file_load_listeners: list[Callable[[], None]] = []
_run_epoch: ContextVar[int | None] = ContextVar("infheartos_agent_file_epoch", default=None)


def snapshot() -> tuple[int, str, str]:
    with _lock:
        return _epoch, _project_id, _filepath


def begin_file_load() -> None:
    global _epoch, _loading
    with _lock:
        _epoch += 1
        _loading = True


def set_file(project_id: str, filepath: str) -> None:
    global _project_id, _filepath, _loading
    with _lock:
        _project_id = project_id or uuid4().hex
        _filepath = filepath
        _loading = False


def owner_epoch() -> int:
    value = _run_epoch.get()
    return snapshot()[0] if value is None else value


@contextmanager
def run_owner(epoch: int) -> Iterator[None]:
    token = _run_epoch.set(epoch)
    try:
        yield
    finally:
        _run_epoch.reset(token)


def capture_guard() -> Callable[[], bool]:
    expected = owner_epoch()

    def valid() -> bool:
        with _lock:
            return not _loading and expected == _epoch

    return valid
