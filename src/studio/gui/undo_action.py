"""Undo one finished operation from a toast button, only while it is still the last one.

A toast's Undo may be clicked after the user did something else; undoing then
would revert the wrong step. The owner records the operation's registered
operator when announcing it and the click checks it is still the newest one.
Blender's memfile undo runs from a timer with the Studio's window, never
inside a modal callback.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import bpy

from ...i18n import _T
from ...logger import logger

if TYPE_CHECKING:
    from ..panels.app import AIStudio


def last_operator(context: bpy.types.Context, idname: str) -> int:
    """The pointer of the newest registered operator when it is ``idname`` (``BAS_OT_...``), else 0."""
    operators = context.window_manager.operators
    last = operators[-1] if operators else None
    return last.as_pointer() if last is not None and last.bl_idname == idname else 0


def undo_if_last(app: AIStudio, idname: str, pointer: int) -> bool:
    """Undo the newest step when it is still ``pointer``; otherwise explain how to undo it."""
    if not pointer or last_operator(bpy.context, idname) != pointer:
        app.push_info_message(_T("Other changes came after it; use Ctrl+Z to step back"))
        return False
    context = app.context
    window, area, region = context.window, context.area, context.region

    def run() -> None:
        try:
            with bpy.context.temp_override(window=window, area=area, region=region):
                bpy.ops.ed.undo()
        except (ReferenceError, RuntimeError):
            logger.exception("Toast undo failed")
        return None

    bpy.app.timers.register(run, first_interval=0.0)
    return True
