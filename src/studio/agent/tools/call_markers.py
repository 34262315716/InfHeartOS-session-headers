"""Mark that a tool call which may change the scene is about to run.

The Agent loop binds a marker for each such call (see call_journal). A provider
that runs the call on Blender's main thread captures the marker on the worker
thread before dispatch and calls it on the main thread right before the
operation. The marker returns False when it cannot record the start; the
provider then does not run the operation, so recovery after an exit can tell a
call that never started from one that may have run.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

# Records the start of the current call; False means it must not run.
CallStarted = Callable[[], bool]

_marker: ContextVar[CallStarted | None] = ContextVar("infheartos_call_start_marker", default=None)

# Shown to the model when a start cannot be recorded; the operation did not run.
NOT_RECORDED = ("The Agent could not record this operation before running it, so it did not run. "
                "Retry it; if this repeats, the Agent data folder may not be writable.")


@contextmanager
def mark_call_start(marker: CallStarted) -> Iterator[None]:
    """Bind ``marker`` to the tool call made inside this block."""
    token = _marker.set(marker)
    try:
        yield
    finally:
        _marker.reset(token)


def call_start_marker() -> CallStarted | None:
    """The marker bound by the caller of the current tool call, if any."""
    return _marker.get()


__all__ = ["NOT_RECORDED", "CallStarted", "call_start_marker", "mark_call_start"]
