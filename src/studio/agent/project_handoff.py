"""Bounded one-load handoff from a historical chat to its original document."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import monotonic


@dataclass(frozen=True)
class PendingHandoff:
    session_id: str
    project_id: str
    path: str
    epoch: int
    expires: float


_pending: PendingHandoff | None = None


def request(session_id: str, project_id: str, path: str, epoch: int) -> None:
    global _pending
    source = Path(path).expanduser()
    if not path or not source.is_file() or source.suffix.lower() != ".blend":
        raise ValueError("The original Blender file is unavailable")
    _pending = PendingHandoff(session_id, project_id, str(source.resolve()), epoch, monotonic() + 120.)


def cancel() -> None:
    global _pending
    _pending = None


def matches_loaded_file(epoch: int, project_id: str, path: str) -> bool:
    pending = _pending
    return bool(pending is not None and monotonic() <= pending.expires
                and epoch == pending.epoch + 1 and project_id == pending.project_id
                and path and str(Path(path).resolve()) == pending.path)


def consume(epoch: int, project_id: str, path: str) -> str:
    """Only the next completed load with both matching identity and path wins."""
    global _pending
    pending = _pending
    if pending is None:
        return ""
    if monotonic() > pending.expires:
        cancel()
        return ""
    if epoch == pending.epoch:
        return ""
    cancel()
    if (epoch != pending.epoch + 1 or project_id != pending.project_id
            or not path or str(Path(path).resolve()) != pending.path):
        return ""
    return pending.session_id
