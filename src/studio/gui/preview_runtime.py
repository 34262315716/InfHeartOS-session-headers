"""Lifetime of the data-blocks a model preview creates.

Preview data is runtime-only: saves and autosaves skip it. Undo, redo and
opening a file free it anyway, so owners are told afterwards, drop their
references without touching them, and reload.

Versions before runtime-only preview data saved an open preview into the
user's file. Opening such a file removes that scene and the data only it uses.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import re
from typing import Protocol
import weakref

import bpy
from bpy.app.handlers import persistent

from ...logger import logger


class PreviewOwner(Protocol):
    def revalidate(self) -> None:
        """Forget preview data that undo or redo freed."""

    def invalidate(self) -> None:
        """Forget all preview data without touching it."""


_OWNERS: weakref.WeakSet[PreviewOwner] = weakref.WeakSet()
# The name and settings every earlier version gave its preview scene.
LEFTOVER_SCENE = re.compile(r"InfHeart Asset Preview(\.\d{3})?")


def runtime_only(item: bpy.types.ID) -> None:
    """Keep a preview data-block out of saved files and autosaves."""
    try:
        item.is_runtime_data = True
    except AttributeError:
        # Embedded data (a scene's master collection) follows its owner.
        pass


def alive(item: bpy.types.ID | None) -> bool:
    """False once Blender has freed the data-block behind a Python reference."""
    if item is None:
        return False
    try:
        item.name
    except ReferenceError:
        return False
    return True


def track(owner: PreviewOwner) -> None:
    _OWNERS.add(owner)


def is_leftover_scene(scene: bpy.types.Scene, shown: set[bpy.types.Scene]) -> bool:
    """A preview scene saved by an earlier version: its name and settings, never shown in a window."""
    return (LEFTOVER_SCENE.fullmatch(scene.name) is not None and not scene.is_runtime_data
            and scene.library is None and scene not in shown and scene.camera is None
            and scene.render.engine == "BLENDER_EEVEE" and scene.render.use_simplify
            and scene.render.simplify_subdivision == 0 and scene.view_settings.view_transform == "AgX"
            and not scene.eevee.use_shadows and not scene.eevee.use_raytracing)


def exclusive_data(roots: set[bpy.types.ID], users: Mapping[bpy.types.ID, set[bpy.types.ID]],
                   keep: Callable[[bpy.types.ID], bool]) -> set[bpy.types.ID]:
    """``roots`` plus, transitively, every data-block used only by them; ``keep`` exempts data.

    ``users`` maps each data-block to the data-blocks that use it, as
    ``bpy.data.user_map()`` does. Anything something else also uses stays.
    """
    uses: dict[bpy.types.ID, set[bpy.types.ID]] = {}
    for item, owners in users.items():
        for owner in owners:
            uses.setdefault(owner, set()).add(item)
    removal = set(roots)
    pending = list(roots)
    while pending:
        # A data-block joins once its last user has joined.
        for item in uses.get(pending.pop(), ()):
            if item not in removal and not keep(item) and users.get(item, set()) <= removal:
                removal.add(item)
                pending.append(item)
    return removal


def remove_leftovers() -> int:
    """Delete preview scenes earlier versions saved into the open file, with the data only they use.

    Returns the number of data-blocks removed. The file stays unmodified:
    saving it for any other reason drops the leftovers on disk too.
    """
    shown = {window.scene for manager in bpy.data.window_managers for window in manager.windows}
    scenes = {scene for scene in bpy.data.scenes if is_leftover_scene(scene, shown)}
    if not scenes:
        return 0
    users = bpy.data.user_map()
    # A scene another one uses (a sequencer strip, a background set) is no longer only a preview.
    scenes = {scene for scene in scenes if not users.get(scene)}
    if not scenes:
        return 0
    removal = exclusive_data(scenes, users, lambda item: item.library is not None or item.use_fake_user)
    bpy.data.batch_remove(list(removal))
    return len(removal)


@persistent
def _after_undo(*_args) -> None:
    for owner in list(_OWNERS):
        owner.revalidate()


@persistent
def _before_load(*_args) -> None:
    for owner in list(_OWNERS):
        owner.invalidate()


@persistent
def _after_load(*_args) -> None:
    try:
        removed = remove_leftovers()
    except Exception:
        # Opening the file must succeed whatever the cleanup meets.
        logger.exception("Could not remove a preview saved by an earlier version")
        return
    if removed:
        logger.info("Removed %d data-blocks of a preview saved by an earlier version", removed)


def _clean_open_file() -> None:
    """The file open while the add-on is enabled or updated has had no load event."""
    _after_load()


def _handlers() -> tuple[tuple[list, Callable[..., None]], ...]:
    handlers = bpy.app.handlers
    return ((handlers.undo_post, _after_undo), (handlers.redo_post, _after_undo),
            (handlers.load_pre, _before_load), (handlers.load_post, _after_load))


def register() -> None:
    for handlers, callback in _handlers():
        if callback not in handlers:
            handlers.append(callback)
    if not bpy.app.timers.is_registered(_clean_open_file):
        bpy.app.timers.register(_clean_open_file, first_interval=.5)


def unregister() -> None:
    for handlers, callback in _handlers():
        while callback in handlers:
            handlers.remove(callback)
    if bpy.app.timers.is_registered(_clean_open_file):
        bpy.app.timers.unregister(_clean_open_file)
