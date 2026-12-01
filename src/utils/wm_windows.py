"""Create or reuse dedicated Blender editor windows from timer/overlay context.

``bpy.app.timers`` and ImGui draw callbacks often have ``context.window is None``.
``wm.window_new`` then returns CANCELLED without raising. Callers must not fall
back to ``windows[-1]`` and convert the Studio View3D — the resident modal
silently rejects that, which looks like a no-op with no console output.
"""

from __future__ import annotations

import bpy

from ..logger import logger


def window_pointer(window) -> int:
    if window is None:
        return 0
    try:
        return int(window.as_pointer())
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return 0


def window_is_live(window) -> bool:
    return window_pointer(window) != 0


def iter_windows():
    windows = getattr(getattr(bpy.context, "window_manager", None), "windows", None)
    if windows is None:
        return ()
    try:
        return tuple(windows)
    except (ReferenceError, RuntimeError, TypeError):
        return ()


def resolve_host_window(preferred=None):
    """Prefer an explicit host, then the current Window, then any live Window."""
    if window_is_live(preferred):
        return preferred
    window = getattr(bpy.context, "window", None)
    if window_is_live(window):
        return window
    for candidate in iter_windows():
        if window_is_live(candidate):
            return candidate
    return None


def find_area_window(area_type: str, *, dedicated: bool = False):
    """Return ``(window, area)`` for *area_type*, or ``(None, None)``.

    ``dedicated=True`` only reuses a single-area window, never a split inside
    the Studio View3D host.
    """
    for window in iter_windows():
        screen = getattr(window, "screen", None)
        if screen is None:
            continue
        try:
            areas = tuple(screen.areas)
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            continue
        if dedicated and len(areas) != 1:
            continue
        for area in areas:
            try:
                if area.type == area_type:
                    return window, area
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                continue
            if dedicated:
                break
    return None, None


def window_pointers() -> set[int]:
    pointers = set()
    for window in iter_windows():
        pointer = window_pointer(window)
        if pointer:
            pointers.add(pointer)
    return pointers


def call_window_new(host) -> set | None:
    try:
        with bpy.context.temp_override(window=host):
            return bpy.ops.wm.window_new("EXEC_DEFAULT", False)
    except TypeError:
        with bpy.context.temp_override(window=host):
            return bpy.ops.wm.window_new("EXEC_DEFAULT")
    except Exception:
        logger.exception("wm.window_new failed")
        return None


def identify_new_window(before: set[int]):
    for window in iter_windows():
        pointer = window_pointer(window)
        if pointer and pointer not in before:
            return window
    return None


def open_new_editor_window(area_type: str, host=None) -> bool:
    host = host if window_is_live(host) else resolve_host_window()
    if host is None:
        logger.error("No live host Window to open %s", area_type)
        return False
    before = window_pointers()
    result = call_window_new(host)
    if not result or "FINISHED" not in result:
        logger.error("wm.window_new returned %s while opening %s", result, area_type)
        return False
    new_window = identify_new_window(before)
    screen = getattr(new_window, "screen", None)
    areas = getattr(screen, "areas", None)
    if new_window is None or not areas:
        logger.error("wm.window_new finished but no new Window was found for %s", area_type)
        return False
    try:
        areas[0].type = area_type
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        logger.exception("Failed to switch the new window to %s", area_type)
        return False
    return True


def open_editor_window(area_type: str, *, dedicated: bool = False, host=None) -> bool:
    """Reuse a visible editor of *area_type*, or open a dedicated new window."""
    _window, area = find_area_window(area_type, dedicated=dedicated)
    if area is not None:
        try:
            area.tag_redraw()
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            pass
        return True
    return open_new_editor_window(area_type, host=host)
