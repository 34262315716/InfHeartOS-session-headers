"""Keep dialog operators registered while their Blender popup is still open.

Blender frees an operator type when its class is unregistered, but an open
``invoke_props_dialog`` / ``invoke_confirm`` / ``invoke_popup`` popup keeps a
pointer to it. Closing that popup afterwards (at the latest when Blender quits)
calls the freed type's ``cancel`` and crashes. Dialog invokes are tracked here so
disabling the add-on can leave those few classes registered instead.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import bpy

from ..logger import logger

_OPEN_RESULTS = frozenset({"RUNNING_MODAL", "INTERFACE"})
_open_dialogs: list[bpy.types.Operator] = []


def track_dialog(operator: bpy.types.Operator, result: set[str]) -> set[str]:
    """Remember ``operator`` when ``result`` left its popup open; returns ``result``."""
    if _OPEN_RESULTS.intersection(result):
        _open_dialogs.append(operator)
    return result


def _is_open(operator: bpy.types.Operator) -> bool:
    # Blender invalidates the Python instance once the popup frees its operator.
    try:
        operator.as_pointer()
        operator.properties
    except ReferenceError:
        return False
    return True


def open_dialog_classes() -> set[type[bpy.types.Operator]]:
    """Classes whose dialog popup is still open; forgets the closed ones."""
    _open_dialogs[:] = [operator for operator in _open_dialogs if _is_open(operator)]
    return {type(operator) for operator in _open_dialogs}


@contextmanager
def keep_open_dialog_classes() -> Iterator[None]:
    """Skip unregistering classes whose popup is open for the duration of the block."""
    keep = open_dialog_classes()
    if not keep:
        yield
        return
    original: Callable[[type], None] = bpy.utils.unregister_class

    def unregister_class(cls: type) -> None:
        if cls in keep:
            logger.warning("Leaving %s registered: its dialog is still open", cls.__name__)
            return
        original(cls)

    bpy.utils.unregister_class = unregister_class
    try:
        yield
    finally:
        bpy.utils.unregister_class = original
