"""One persisted startup choice shared by the start page and settings center."""
from __future__ import annotations

import bpy

from ...utils import get_pref


def set_start_page_on_startup(enabled: bool) -> None:
    """Apply on the host action queue and retain the old value if saving fails."""
    if not isinstance(enabled, bool):
        raise ValueError("Start page visibility must be a boolean")
    preferences = get_pref()
    previous = preferences.studio_show_start_page_on_startup
    if previous == enabled:
        return
    preferences.studio_show_start_page_on_startup = enabled
    try:
        result = bpy.ops.wm.save_userpref()
        if "FINISHED" not in result:
            raise RuntimeError("Could not save the start page preference")
    except Exception:
        preferences.studio_show_start_page_on_startup = previous
        raise
