"""Crash-recovery autosave while Studio is open.

Blender's ``wm_autosave_timer`` skips the autosave whenever a window has a
modal operator and retries every 10 ms. Studio's ``bas.open_ai_studio`` stays
modal for as long as Studio is open, so Blender never autosaves then. While it
is the only modal operator, this package writes the autosave under Blender's
own rules instead:

- *Save & Load > Auto Save > Temporary Files* is on, and ``auto_save_time``
  minutes have passed since the last autosave, manual save of the open file,
  file load or change of these preferences;
- the file has unsaved changes;
- no object is in an edit mode, sculpt or particle edit (texture paint too
  before Blender 5.2), unless global undo is off. These modes defer the write
  until they are left, as Blender's ``autosave_scheduled`` does;
- no Studio scene transaction (scene import, arrangement adjustment) is active.

Blender 5.2 writes the file itself (``wm.save_auto_save``): its location and
name, compression and recovery information, and its own timer restarts too.
Blender 5.0/5.1 get a compressed copy at that location from
``wm.save_as_mainfile``, without save handlers, thumbnail, ``.blend1`` version
or auto-pack; it recovers under its own path instead of the original one.
Either way the open file's path, unsaved state and relative paths do not
change, and quitting treats the file as Blender's own autosave.
"""
from .service import StudioAutosave, autosave_path, current, register, unregister, write_copy

__all__ = ["StudioAutosave", "autosave_path", "current", "register", "unregister", "write_copy"]
