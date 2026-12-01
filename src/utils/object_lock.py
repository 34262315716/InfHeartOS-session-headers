"""Object lock: Blender's "Disable Selection" (``hide_select``) applied to whole assets.

A locked object cannot be clicked, box-selected, moved or deleted by accident;
it still catches drops, Ctrl placement and board snapping, which ray cast every
visible object. A lock covers an asset: the object's top-most parent and
everything under it, so no other part of a model can be grabbed either.
Objects the Studio locks for itself (the practice board's frame) stay out of
the list and keep their lock. This module touches only the objects it is given.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import bpy

# The practice scene (``studio/training/practice.py``) locks its decorations itself.
_ROLE_PROP = "iho_training_role"
_DECORATION = "decoration"


def asset_root(obj: bpy.types.Object) -> bpy.types.Object:
    """The asset ``obj`` belongs to: its top-most parent (the arrangement's asset unit)."""
    while obj.parent is not None:
        obj = obj.parent
    return obj


def asset_members(root: bpy.types.Object) -> tuple[bpy.types.Object, ...]:
    """The asset's objects a lock covers: the root and every descendant, without Studio decorations."""
    return tuple(member for member in (root, *root.children_recursive) if not is_decoration(member))


def is_decoration(obj: bpy.types.Object) -> bool:
    getter = getattr(obj, "get", None)
    return callable(getter) and getter(_ROLE_PROP) == _DECORATION


def is_locked(obj: bpy.types.Object) -> bool:
    """Whether the user locked ``obj`` (a collection's selection switch is the collection's own setting)."""
    return bool(getattr(obj, "hide_select", False)) and not is_decoration(obj)


def locked_top(obj: bpy.types.Object) -> bpy.types.Object:
    """The top of ``obj``'s locked branch: the row the list shows and the name an unlock uses."""
    while obj.parent is not None and is_locked(obj.parent):
        obj = obj.parent
    return obj


def locked_roots(objects: Iterable[bpy.types.Object], view_layer: bpy.types.ViewLayer | None = None
                 ) -> tuple[bpy.types.Object, ...]:
    """Locked objects to list, by name: one row per locked tree, visible ones only."""
    rows = []
    for obj in objects:
        if not is_locked(obj) or (obj.parent is not None and is_locked(obj.parent)):
            continue
        try:
            visible = obj.visible_get(view_layer=view_layer) if view_layer is not None else obj.visible_get()
        except RuntimeError:
            visible = False
        if visible:
            rows.append(obj)
    return tuple(sorted(rows, key=lambda obj: obj.name.casefold()))


def lock_roots(objects: Iterable[bpy.types.Object]) -> tuple[bpy.types.Object, ...]:
    """The assets ``objects`` belong to, each once and in order, without Studio decorations."""
    roots: dict[int, bpy.types.Object] = {}
    for obj in objects:
        if obj is None or is_decoration(obj):
            continue
        root = asset_root(obj)
        roots.setdefault(root.as_pointer(), root)
    return tuple(roots.values())


def set_locked(objects: Iterable[bpy.types.Object], locked: bool,
               view_layer: bpy.types.ViewLayer | None = None) -> tuple[bpy.types.Object, ...]:
    """Lock or unlock the assets of ``objects``; returns the roots whose lock changed.

    Locking deselects the asset and clears it as the active object, so nothing
    keeps acting on what can no longer be selected.
    """
    changed = []
    members_changed: set[int] = set()
    for root in lock_roots(objects):
        members = asset_members(root)
        if all(bool(member.hide_select) == locked for member in members):
            continue
        for member in members:
            member.hide_select = locked
            members_changed.add(member.as_pointer())
            if locked and view_layer is not None:
                try:
                    member.select_set(False, view_layer=view_layer)
                except RuntimeError:
                    pass  # Not in this view layer.
        changed.append(root)
    if locked and view_layer is not None:
        active = view_layer.objects.active
        if active is not None and active.as_pointer() in members_changed:
            view_layer.objects.active = None
    return tuple(changed)


def lock_targets(selected: Iterable[bpy.types.Object], under: bpy.types.Object | None
                 ) -> tuple[bpy.types.Object, ...]:
    """What a right-click locks: the unselected object under the pointer, else the selection."""
    if under is not None and not is_locked(under) and not under.select_get():
        return lock_roots((under,))
    return tuple(root for root in lock_roots(selected) if not is_locked(root))
