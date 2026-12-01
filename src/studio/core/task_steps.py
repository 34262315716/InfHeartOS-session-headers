"""Immutable, session-owned snapshots of real Agent TODO steps."""
from __future__ import annotations

from dataclasses import dataclass
from time import monotonic


@dataclass(frozen=True)
class TaskStep:
    identifier: str
    content: str
    status: str


class TaskStepsCache:
    """Retain only the latest list and snapshot, with no process-global owners."""

    def __init__(self):
        self._source = None
        self._checked_at = float("-inf")
        self._steps = ()

    def snapshot(self, todos, *, now=None):
        now = monotonic() if now is None else float(now)
        # todo_write replaces the list atomically. The bounded recheck also
        # accommodates restored sessions and callers that edit a dict in place.
        if todos is self._source and 0 <= now - self._checked_at < .25:
            return self._steps
        steps = tuple(TaskStep(str(item.get("id", "")), str(item.get("content", "")),
                               str(item.get("status", "pending")))
                      for item in todos if isinstance(item, dict))
        self._source, self._checked_at = todos, now
        if steps != self._steps:
            self._steps = steps
        return self._steps


def session_task_steps(session):
    """Call under the session transcript lock; returns only plain frozen values."""
    cache = getattr(session, "_task_steps_snapshot_cache", None)
    if cache is None:
        cache = TaskStepsCache()
        session._task_steps_snapshot_cache = cache
    return cache.snapshot(getattr(session, "todos", ()))
