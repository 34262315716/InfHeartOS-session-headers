from __future__ import annotations

import bpy


def get_session(context: bpy.types.Context) -> bpy.types.PropertyGroup:
    return context.window_manager.bas_chroma_key_session


def _window_ptr_key(win: bpy.types.Window | None) -> str:
    if not win:
        return ""
    try:
        return str(win.as_pointer())
    except Exception:
        return ""


def set_session_active(
        context: bpy.types.Context,
        *,
        active: bool,
        image_path: str = "",
        original_scene: bpy.types.Scene | None = None,
        work_scene: bpy.types.Scene | None = None,
        original_window: bpy.types.Window | None = None,
        session_window: bpy.types.Window | None = None,
) -> None:
    session = get_session(context)
    session.active = bool(active)
    if not active:
        session.original_scene = None
        session.work_scene = None
        session.original_window_key = ""
        session.session_window_key = ""
        session.image_path = ""
        return
    session.image_path = image_path or ""
    session.original_scene = original_scene
    session.work_scene = work_scene
    session.original_window_key = _window_ptr_key(original_window)
    session.session_window_key = _window_ptr_key(session_window)


def find_window_by_key(key: str) -> bpy.types.Window | None:
    if not key:
        return None
    wm = bpy.context.window_manager
    for w in wm.windows:
        try:
            if str(w.as_pointer()) == key:
                return w
        except Exception:
            continue
    return None


def register():
    pass


def unregister():
    pass
