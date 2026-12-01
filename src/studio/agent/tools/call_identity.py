"""The id of the tool call being run, for tools whose output the user can come back to.

The Agent loop binds each call's id around its dispatch (also for calls run on
worker threads, which copy the context). ``point_to`` records it on the steps
it shows, so what the user did with a guide is reported against the call that
showed it. Outside a call the id is empty.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_call_id: ContextVar[str] = ContextVar("infheartos_tool_call_id", default="")


@contextmanager
def bind_tool_call(call_id: str) -> Iterator[None]:
    """Bind ``call_id`` to the tool call made inside this block."""
    token = _call_id.set(str(call_id or "")[:128])
    try:
        yield
    finally:
        _call_id.reset(token)


def current_tool_call() -> str:
    """The id bound by the caller of the current tool call, or an empty string."""
    return _call_id.get()


__all__ = ["bind_tool_call", "current_tool_call"]
