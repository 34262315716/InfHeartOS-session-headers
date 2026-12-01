"""Blender's autosave timer rules, free of ``bpy`` so that they can be tested.

The reference is ``wm_autosave_timer`` and ``wm_autosave_write_try`` in
``source/blender/windowmanager/intern/wm_files.cc`` (Blender 5.0-5.2).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import PurePath
import re


@dataclass(frozen=True)
class AutosaveSettings:
    """*Save & Load > Auto Save > Temporary Files* and its interval in seconds."""

    enabled: bool
    interval: float


@dataclass(frozen=True)
class SessionState:
    """What the rules read from Blender once an autosave is due."""

    studio_modal: bool
    """Studio's resident modal operator runs; it blocks Blender's own autosave."""
    other_modal: bool
    """Another modal operator runs; Blender itself waits for it to finish."""
    transaction: bool
    """A Studio scene transaction (scene import, arrangement adjustment) is active."""
    dirty: bool
    compatible: bool
    """No object is in a mode that Blender defers autosaves in."""
    last_write_age: float | None
    """Seconds since the autosave file was written, or ``None`` if there is none."""


class AutosaveSchedule:
    """Blender's autosave timer, advanced by polling instead of a ``wmTimer``."""

    def __init__(self, now: float) -> None:
        self._started = now
        self._settings: AutosaveSettings | None = None
        self.scheduled = False
        """Blender's ``autosave_scheduled``: due, but deferred until the mode allows it."""

    def restart(self, now: float) -> None:
        """Wait a full interval again, as after a write, a manual save or a file load."""
        self._started = now
        self.scheduled = False

    def poll(self, now: float, settings: AutosaveSettings, observe: Callable[[], SessionState]) -> bool:
        """Whether to write the autosave now; ``observe`` runs only once one is due."""
        if settings != self._settings:
            if self._settings is not None:
                # Blender restarts its timer whenever these preferences change.
                self.restart(now)
            self._settings = settings
        if not settings.enabled or (not self.scheduled and now - self._started < settings.interval):
            return False
        state = observe()
        if not state.studio_modal or state.other_modal or state.transaction:
            # Without Studio, Blender's own timer runs. Blender retries after any
            # other modal operator, and Studio after its transaction.
            return False
        if not state.dirty:
            # Nothing to recover counts as saved (Blender #146003).
            self.restart(now)
            return False
        if not state.compatible:
            if not self.scheduled:
                self._started = now
                self.scheduled = True
            return False
        age = state.last_write_age
        if age is not None and age < settings.interval:
            # Blender wrote it recently: before Studio opened, or when leaving a
            # mode it had deferred in. Continue from that write.
            self.restart(now - age)
            return False
        return True


# Edit modes, sculpt and particle edit push their own undo steps, so Blender
# defers the autosave there; texture paint pushes image steps.
_DEFERRING_MODES = frozenset({"EDIT", "SCULPT", "PARTICLE_EDIT"})


def modes_allow_autosave(modes: Iterable[str], *, global_undo: bool, image_steps: bool) -> bool:
    """``ED_undosys_autosave_compatible``, judged from ``Object.mode`` values.

    Blender autosaves while the active undo step is a global one, and since 5.2
    (``image_steps``) also an image step. Without global undo it autosaves in
    any mode.
    """
    if not global_undo:
        return True
    deferring = _DEFERRING_MODES if image_steps else _DEFERRING_MODES | {"TEXTURE_PAINT"}
    return deferring.isdisjoint(modes)


def autosave_filename(blend_path: str, pid: int) -> str:
    """The file name ``wm_autosave_location`` gives the open file."""
    if not blend_path:
        return f"{pid}_autosave.blend"
    basename = re.split(r"[\\/]", blend_path)[-1].encode("utf-8", "surrogateescape")
    # ``%.*s`` drops the last six bytes (".blend"); a shorter name stays whole.
    stem = basename[:-6] if len(basename) >= 6 else basename
    return f"{stem.decode('utf-8', 'surrogateescape')}_{pid}_autosave.blend"


_SESSION_DIRECTORY = re.compile(r"blender_[A-Za-z0-9]{6}")


def tempdir_base(session_directory: str) -> str:
    """``BKE_tempdir_base`` from ``bpy.app.tempdir``, its ``blender_XXXXXX`` session directory.

    Blender falls back to the base itself when it cannot create the session directory.
    """
    path = PurePath(session_directory)
    return str(path.parent if _SESSION_DIRECTORY.fullmatch(path.name) else path)


def operator_rna_idname(bl_idname: str) -> str:
    """``bas.open_ai_studio`` as RNA reports it: ``BAS_OT_open_ai_studio``."""
    module, _, name = bl_idname.partition(".")
    return f"{module.upper()}_OT_{name}"
