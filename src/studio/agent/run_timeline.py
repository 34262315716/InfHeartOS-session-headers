"""Where one Agent run spends its time: durations and counts, never content.

The run's worker binds a ``RunTimeline``; model requests, the Blender main
thread, approvals and the Agent loop add spans to it through ``add`` and
``count`` without knowing the session. When the run ends, one JSON line is
appended to a bounded local log for baseline measurement. The log holds
metric names, tool names, the model key, a hashed owner, the number of heroes
working on the turn and an error class: no prompts, results, paths, credentials
or URLs.

This module imports only the standard library, so isolated loaders and
threads that never bound a timeline can call it freely; unbound calls are
no-ops.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = 1
# One rotation keeps at most twice this size on disk.
MAX_LOG_BYTES = 4 * 1024 * 1024
_ERROR_CLASS_CHARS = 60

_CURRENT: ContextVar["RunTimeline | None"] = ContextVar("infheartos_run_timeline", default=None)
_APPEND_LOCK = threading.Lock()


@dataclass
class _Span:
    count: int = 0
    seconds: float = 0.0
    longest: float = 0.0


class RunTimeline:
    """Accumulated spans and counts of one run; safe to update from any thread."""

    def __init__(self, *, kind: str, owner: str, model_key: str = "", team_size: int = 0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.kind = kind
        self.owner_digest = hashlib.sha256(owner.encode()).hexdigest()[:16] if owner else ""
        self.model_key = model_key[:200]
        # Heroes assigned to the turn; 0 when the run has no hero squad.
        self.team_size = max(0, int(team_size))
        self.started_at = time.time()
        self._clock = clock
        self._started = clock()
        self._lock = threading.Lock()
        self._spans: dict[str, _Span] = {}
        self._counts: dict[str, int] = {}

    def add(self, metric: str, seconds: float) -> None:
        seconds = max(0.0, float(seconds))
        with self._lock:
            span = self._spans.setdefault(metric, _Span())
            span.count += 1
            span.seconds += seconds
            span.longest = max(span.longest, seconds)

    def count(self, metric: str, amount: int = 1) -> None:
        with self._lock:
            self._counts[metric] = self._counts.get(metric, 0) + int(amount)

    def record(self, *, status: str, error: str = "") -> dict:
        """The run's line: totals by metric, its end status and error class."""
        with self._lock:
            spans = {name: {"count": span.count, "seconds": round(span.seconds, 3),
                            "longest": round(span.longest, 3)}
                     for name, span in sorted(self._spans.items())}
            counts = dict(sorted(self._counts.items()))
        return {
            "schema": SCHEMA_VERSION,
            "kind": self.kind,
            "owner": self.owner_digest,
            "model": self.model_key,
            "team_size": self.team_size,
            "started_at": round(self.started_at, 3),
            "duration_seconds": round(self._clock() - self._started, 3),
            "status": status,
            "error_class": error_class(error),
            "spans": spans,
            "counts": counts,
        }


def error_class(error: str) -> str:
    """A terminal error's leading class name only, never its message."""
    head = str(error or "").strip().split(":", 1)[0].strip()
    if not head or " " in head:
        return "error" if error else ""
    return head[:_ERROR_CLASS_CHARS]


@contextmanager
def bound(timeline: RunTimeline) -> Iterator[RunTimeline]:
    """Make ``timeline`` the current run for this thread's context."""
    token = _CURRENT.set(timeline)
    try:
        yield timeline
    finally:
        _CURRENT.reset(token)


def current() -> RunTimeline | None:
    return _CURRENT.get()


def add(metric: str, seconds: float) -> None:
    timeline = _CURRENT.get()
    if timeline is not None:
        timeline.add(metric, seconds)


def count(metric: str, amount: int = 1) -> None:
    timeline = _CURRENT.get()
    if timeline is not None:
        timeline.count(metric, amount)


def main_thread_timing(queued: float, ran: float) -> None:
    """``MainThreadRunner`` observer: queueing and execution on Blender's main thread."""
    add("main_thread_queue", queued)
    add("main_thread_run", ran)


def approval_timing(kind: str, waited: float) -> None:
    """``ApprovalCenter`` observer: how long a tool waited for the user's decision."""
    add("approval_wait:" + str(kind)[:40], waited)
    count("user_waits")


def append(path: Path, record: dict) -> None:
    """Append one line, rotating once the log exceeds ``MAX_LOG_BYTES``."""
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with _APPEND_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if path.stat().st_size + len(line) > MAX_LOG_BYTES:
                os.replace(path, path.with_name(path.name + ".1"))
        except FileNotFoundError:
            pass
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line)


__all__ = [
    "MAX_LOG_BYTES",
    "RunTimeline",
    "SCHEMA_VERSION",
    "add",
    "append",
    "approval_timing",
    "bound",
    "count",
    "current",
    "error_class",
    "main_thread_timing",
]
