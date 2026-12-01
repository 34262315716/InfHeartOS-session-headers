"""One native undo boundary per explicit focus action, never per worker result."""
from __future__ import annotations

from typing import Callable
from uuid import uuid4

import bpy


_REQUESTS: dict[str, Callable[[], dict]] = {}
_RESULTS: dict[str, dict] = {}


def execute_request(token: str) -> bool:
    callback = _REQUESTS.pop(token, None)
    if callback is None:
        return False
    _RESULTS[token] = callback()
    return True


def run_undoable(callback: Callable[[], dict]) -> dict:
    token = uuid4().hex
    _REQUESTS[token] = callback
    try:
        # Python operator calls default to undo=False even when the operator
        # declares UNDO. Explicitly record this mutation from the modal TIMER.
        result = bpy.ops.bas.asset_focus_mutation("EXEC_DEFAULT", True, token=token)
        if "FINISHED" not in result or token not in _RESULTS:
            raise RuntimeError("The focus change could not be completed")
        return _RESULTS.pop(token)
    finally:
        _REQUESTS.pop(token, None)
        _RESULTS.pop(token, None)


def clear_requests() -> None:
    _REQUESTS.clear()
    _RESULTS.clear()
