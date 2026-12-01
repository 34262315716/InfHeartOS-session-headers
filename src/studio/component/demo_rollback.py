"""Undo one hero's round ("撤回他这一轮"): put back only the objects that hero touched in the task.

A stage row's menu offers it once the hero changed the scene. From the task journal
(``agent/visibility/journal.py``, ``hero_round``):
- the objects the hero made are removed;
- the objects the hero changed or removed come back as they were just before its first change to
  them, appended from the task's snapshots (``journal_hooks``);
- everything else stays as it is: the other heroes' objects and the user's own changes.

It is one undo step, so Ctrl+Z brings the hero's round back. The journal records it as the user's
step, so the whole-task replay shows it too. Runs on Blender's main thread.
"""
from __future__ import annotations

from dataclasses import dataclass

import bpy

from ..agent.tools.blender_scene import journal_hooks
from ..agent.visibility.journal import JOURNAL, hero_round
from ...logger import logger

_ERRORS = (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError, KeyError, OSError)


@dataclass(frozen=True)
class Rollback:
    """What undoing a round did: objects removed, objects put back, and objects that could not be put back."""

    removed: tuple[str, ...] = ()
    restored: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        return bool(self.removed or self.restored)


def can_roll_back(session_id: str, actor: str) -> bool:
    """The hero changed the scene in the conversation's latest task."""
    return bool(session_id and actor and hero_round(JOURNAL.steps(session_id), actor))


def _drop_orphans(fresh: set[bpy.types.Object], keep: bpy.types.Object) -> None:
    """An appended object brings what it points to; objects among them that no scene shows go again."""
    for obj in fresh:
        if obj != keep and not obj.users_collection:
            try:
                bpy.data.objects.remove(obj, do_unlink=True)
            except _ERRORS:
                logger.exception("A copy appended with %s could not be removed", keep.name)


def _restore(name: str, path: str, scene: bpy.types.Scene) -> bool:
    """Replace ``name`` with its copy in the snapshot ``path``, in the same collections and under the same parent."""
    current = bpy.data.objects.get(name)
    collections = list(current.users_collection) if current is not None else [scene.collection]
    parent = current.parent if current is not None else None
    children = list(current.children) if current is not None else []
    known = set(bpy.data.objects)
    with bpy.data.libraries.load(path, link=False) as (source, target):
        if name not in source.objects:
            return False
        target.objects = [name]
    restored = target.objects[0] if target.objects else None
    if restored is None:
        return False
    fresh = set(bpy.data.objects) - known
    if current is not None:
        bpy.data.objects.remove(current, do_unlink=True)
    restored.name = name
    restored.use_fake_user = False
    if restored.data is not None:
        restored.data.use_fake_user = False
    for slot in restored.material_slots:
        if slot.material is not None:
            slot.material.use_fake_user = False
    for collection in collections:
        if restored.name not in collection.objects:
            collection.objects.link(restored)
    if restored.parent is not None and restored.parent in fresh:
        world = restored.matrix_world.copy()
        restored.parent = parent
        restored.matrix_world = world
    for child in children:
        world = child.matrix_world.copy()
        child.parent = restored
        child.matrix_world = world
    _drop_orphans(fresh, restored)
    return True


def roll_back(session_id: str, actor: str, override: dict, caption: str) -> Rollback:
    """Undo ``actor``'s round in the conversation's latest task, as one undo step named ``caption``."""
    removed: list[str] = []
    restored: list[str] = []
    failed: list[str] = []
    scene = bpy.context.scene
    for name, path in hero_round(JOURNAL.steps(session_id), actor):
        try:
            if not path:
                obj = bpy.data.objects.get(name)
                if obj is not None:
                    bpy.data.objects.remove(obj, do_unlink=True)
                    removed.append(name)
            elif _restore(name, path, scene):
                restored.append(name)
            else:
                failed.append(name)
        except _ERRORS:
            logger.exception("Undoing a hero's round could not put back %s", name)
            failed.append(name)
    result = Rollback(tuple(removed), tuple(restored), tuple(failed))
    if not result.changed:
        return result
    try:
        with bpy.context.temp_override(**override):
            bpy.ops.ed.undo_push(message=caption)
    except _ERRORS:
        logger.exception("Undoing a hero's round could not add its undo step")
    journal_hooks.record_step(session_id, "user", caption, objects=result.restored, removed=result.removed)
    return result


__all__ = ["Rollback", "can_roll_back", "roll_back"]
