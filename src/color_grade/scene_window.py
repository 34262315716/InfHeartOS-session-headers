from __future__ import annotations

import bpy

from ..logger import logger


def _windows_ptr_set(wm: bpy.types.WindowManager) -> set[int]:
    return {w.as_pointer() for w in wm.windows}


def _find_new_window(wm: bpy.types.WindowManager, before: set[int]) -> bpy.types.Window | None:
    for w in wm.windows:
        if w.as_pointer() not in before:
            return w
    return None


def create_work_scene(base_name: str = "Colorista") -> bpy.types.Scene:
    if base_name not in bpy.data.scenes:
        return bpy.data.scenes.new(base_name)
    idx = 1
    while True:
        name = f"{base_name}.{idx:03d}"
        if name not in bpy.data.scenes:
            return bpy.data.scenes.new(name)
        idx += 1


def open_main_window_for_scene(scene: bpy.types.Scene) -> bpy.types.Window:
    wm = bpy.context.window_manager
    before = _windows_ptr_set(wm)
    bpy.ops.wm.window_new()
    win = _find_new_window(wm, before)
    if win is None:
        # Fallback: assume last window is new
        win = wm.windows[-1]
    win.scene = scene
    return win


def close_window(win: bpy.types.Window):
    if win is None:
        return
    try:
        ptr = win.as_pointer()
        if not any(w.as_pointer() == ptr for w in bpy.context.window_manager.windows):
            return
    except Exception:
        logger.debug("Session window is no longer available", exc_info=True)
        return
    try:
        with bpy.context.temp_override(window=win, screen=win.screen):
            bpy.ops.wm.window_close()
    except Exception:
        # Window teardown is best-effort, but retain diagnostics for failed cleanup.
        logger.warning("Unable to close color-grade session window", exc_info=True)


def register():
    pass


def unregister():
    pass
