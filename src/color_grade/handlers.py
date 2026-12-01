from __future__ import annotations

import bpy
from bpy.app.handlers import persistent

from ..logger import logger

# Blender 各版本名称不一：尽量都挂上
_HANDLER_NAMES = ("exit_pre", "quit_pre")


@persistent
def _color_grade_exit_pre(_dummy):
    try:
        from .operators import on_blender_quit_cleanup

        on_blender_quit_cleanup()
    except Exception:
        logger.exception("Color grade shutdown cleanup failed")


def register():
    for name in _HANDLER_NAMES:
        lst = getattr(bpy.app.handlers, name, None)
        if lst is not None and _color_grade_exit_pre not in lst:
            lst.append(_color_grade_exit_pre)


def unregister():
    for name in _HANDLER_NAMES:
        lst = getattr(bpy.app.handlers, name, None)
        if lst is not None and _color_grade_exit_pre in lst:
            lst.remove(_color_grade_exit_pre)
