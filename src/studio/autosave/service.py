"""Blender side of the Studio autosave: what it observes, how it writes, its lifecycle."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import os
from pathlib import Path
import time

import bpy
from bpy.app.handlers import persistent

from ...align_object.arrangement_runtime import is_adjusting
from ...i18n import _T
from ...logger import logger
from ...notification import SEVERITY_ERROR, NotificationCenter, notify
from ..gui.scene_drop_jobs import active_scene_drop
from ..ops import AIStudioEntry
from .schedule import (AutosaveSchedule, AutosaveSettings, SessionState, autosave_filename,
                       modes_allow_autosave, operator_rna_idname, tempdir_base)

POLL_SECONDS = 1.0
_STUDIO_OPERATOR = operator_rna_idname(AIStudioEntry.bl_idname)
# Blender 5.2 exposes its own writer, ``wm.save_auto_save``, and autosaves after image undo steps.
_BLENDER_5_2 = bpy.app.version >= (5, 2, 0)
_FAILURE_KEY = "studio-autosave-failure"


def autosave_path() -> Path:
    """Where Blender autosaves the open file (``wm_autosave_location``)."""
    return Path(tempdir_base(bpy.app.tempdir), autosave_filename(bpy.data.filepath, os.getpid()))


def _last_write_age(path: Path) -> float | None:
    try:
        written = path.stat().st_mtime
    except OSError:
        return None
    return max(0.0, time.time() - written)


@contextmanager
def _as_autosave() -> Iterator[None]:
    """Make ``wm.save_as_mainfile`` skip what only manual saves do.

    Blender's autosave runs no save handlers, renders no thumbnail, keeps no
    ``.blend1`` version and packs nothing into the open file.
    """
    handlers = (bpy.app.handlers.save_pre, bpy.app.handlers.save_post, bpy.app.handlers.save_post_fail)
    callbacks = tuple(tuple(handler) for handler in handlers)
    preferences = bpy.context.preferences
    paths = preferences.filepaths
    preview, versions, preferences_dirty = paths.file_preview_type, paths.save_version, preferences.is_dirty
    autopack = bpy.data.use_autopack
    for handler in handlers:
        handler.clear()
    try:
        paths.file_preview_type = "NONE"
        paths.save_version = 0
        bpy.data.use_autopack = False
        yield
    finally:
        bpy.data.use_autopack = autopack
        paths.file_preview_type = preview
        paths.save_version = versions
        preferences.is_dirty = preferences_dirty
        for handler, kept in zip(handlers, callbacks):
            handler[:] = kept


def write_copy(path: Path) -> set[str]:
    """Blender 5.0/5.1: write a compressed copy where Blender autosaves.

    Python cannot store recovery information, so recovering the copy opens it
    under its own path. Its relative paths are therefore rebased onto that
    location; the open file keeps its own.
    """
    with _as_autosave():
        return bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True, compress=True, relative_remap=True)


class StudioAutosave:
    """Writes Blender's autosave while Studio's resident modal operator blocks it."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.schedule = AutosaveSchedule(clock())
        self._failure_notice = ""

    def restart(self) -> None:
        self.schedule.restart(self._clock())

    def poll(self) -> None:
        paths = bpy.context.preferences.filepaths
        settings = AutosaveSettings(paths.use_auto_save_temporary_files, paths.auto_save_time * 60.0)
        if self.schedule.poll(self._clock(), settings, self._observe):
            self.write()

    def _observe(self) -> SessionState:
        studio_modal = other_modal = False
        modes: set[str] = set()
        for window in bpy.context.window_manager.windows:
            for operator in window.modal_operators:
                if operator.bl_idname == _STUDIO_OPERATOR:
                    studio_modal = True
                else:
                    other_modal = True
            active = window.view_layer.objects.active
            modes.add("OBJECT" if active is None else active.mode)
        global_undo = bpy.context.preferences.edit.use_global_undo
        return SessionState(
            studio_modal=studio_modal,
            other_modal=other_modal,
            transaction=active_scene_drop() is not None or is_adjusting(),
            dirty=bpy.data.is_dirty,
            compatible=modes_allow_autosave(modes, global_undo=global_undo, image_steps=_BLENDER_5_2),
            last_write_age=_last_write_age(autosave_path()),
        )

    def write(self) -> bool:
        started = time.perf_counter()
        error = ""
        try:
            result = bpy.ops.wm.save_auto_save() if _BLENDER_5_2 else write_copy(autosave_path())
            if "FINISHED" not in result:
                error = _T("Blender could not write the crash-recovery file")
        except RuntimeError as exc:
            error = str(exc).strip()
        finally:
            # Like Blender, wait a full interval after every attempt, however long it took.
            self.restart()
        elapsed = (time.perf_counter() - started) * 1000
        if error:
            logger.warning(f"Autosave failed after {elapsed:.0f} ms: {error}")
            self._failure_notice = notify(_T("Auto Save failed"), error, severity=SEVERITY_ERROR,
                                          key=_FAILURE_KEY, forward_webhook=False)
            return False
        logger.debug(f"Autosaved while Studio is open in {elapsed:.0f} ms")
        if self._failure_notice:
            NotificationCenter.dismiss(self._failure_notice)
            self._failure_notice = ""
        return True


_SERVICE: StudioAutosave | None = None
_reported_error = ""


def current() -> StudioAutosave | None:
    return _SERVICE


@persistent
def _restart_after_load(*_args: str) -> None:
    if _SERVICE is not None:
        _SERVICE.restart()


@persistent
def _restart_after_save(*args: str) -> None:
    # Saving the open file restarts Blender's timer; a copy saved elsewhere does not.
    if _SERVICE is not None and args and args[0] == bpy.data.filepath:
        _SERVICE.restart()


def _poll() -> float:
    global _reported_error
    try:
        if _SERVICE is not None:
            _SERVICE.poll()
    except Exception as exc:
        # Blender drops a timer whose callback raises; keep polling, log each new error once.
        if repr(exc) != _reported_error:
            _reported_error = repr(exc)
            logger.exception("Studio autosave poll failed")
    return POLL_SECONDS


def register() -> None:
    global _SERVICE
    _SERVICE = StudioAutosave()
    for handlers, callback in ((bpy.app.handlers.load_post, _restart_after_load),
                               (bpy.app.handlers.save_post, _restart_after_save)):
        if callback not in handlers:
            handlers.append(callback)
    if not bpy.app.timers.is_registered(_poll):
        bpy.app.timers.register(_poll, first_interval=POLL_SECONDS, persistent=True)


def unregister() -> None:
    global _SERVICE
    if bpy.app.timers.is_registered(_poll):
        bpy.app.timers.unregister(_poll)
    for handlers, callback in ((bpy.app.handlers.load_post, _restart_after_load),
                               (bpy.app.handlers.save_post, _restart_after_save)):
        while callback in handlers:
            handlers.remove(callback)
    _SERVICE = None
