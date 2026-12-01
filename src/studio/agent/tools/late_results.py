"""Results of tool calls that finish after their caller stopped waiting.

A Blender main-thread operation cannot be interrupted once it starts. When the
caller times out or is cancelled after that point, the tool reports that the
operation is still running and hands its eventual result to the receiver bound
for the current call. The Agent loop records that result as a new observation
linked to the original call, so the model does not repeat the operation.

The receiver is captured on the worker thread before dispatch and may be called
once, later, on the Blender main thread; it must be cheap and thread-safe.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

# (result text, is_error) of one finished tool call.
LateToolResult = Callable[[str, bool], None]

_receiver: ContextVar[LateToolResult | None] = ContextVar("infheartos_late_tool_result", default=None)
# Set when the current call returned before its operation finished (see report_still_running).
_pending: ContextVar[list[bool] | None] = ContextVar("infheartos_late_tool_pending", default=None)


@contextmanager
def receive_late_results(receiver: LateToolResult) -> Iterator[None]:
    """Bind ``receiver`` to the tool call made inside this block."""
    token = _receiver.set(receiver)
    pending = _pending.set([])
    try:
        yield
    finally:
        _pending.reset(pending)
        _receiver.reset(token)


def late_result_receiver() -> LateToolResult | None:
    """The receiver bound by the caller of the current tool call, if any."""
    return _receiver.get()


def report_still_running() -> None:
    """Called by a tool that returns while its operation still runs; the receiver gets its result later."""
    pending = _pending.get()
    if pending is not None:
        pending.append(True)


def late_result_pending() -> bool:
    """The current call returned before its operation finished."""
    return bool(_pending.get())


__all__ = ["LateToolResult", "late_result_pending", "late_result_receiver", "receive_late_results",
           "report_still_running"]
