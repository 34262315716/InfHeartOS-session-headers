from __future__ import annotations

import bpy


def object_is_valid(obj: bpy.types.Object | None) -> bool:
    """Return False when *obj* is None or its RNA datablock was removed."""
    if obj is None:
        return False
    try:
        return obj.name in bpy.data.objects
    except ReferenceError:
        return False


def _safe_predicate(obj: bpy.types.Object, predicate) -> bool:
    if not object_is_valid(obj):
        return False
    try:
        return bool(predicate(obj))
    except ReferenceError:
        return False


def collect_target_objects(
        context: bpy.types.Context,
        predicate,
) -> list[bpy.types.Object]:
    """Collect selected objects by predicate, fallback to active object."""
    selected = [obj for obj in context.selected_objects if _safe_predicate(obj, predicate)]
    if selected:
        return selected

    active = context.active_object
    if _safe_predicate(active, predicate):
        return [active]
    return []


def collect_targets_with_material_slots(context: bpy.types.Context) -> list[bpy.types.Object]:
    return collect_target_objects(
        context,
        lambda obj: bool(obj and len(getattr(obj, "material_slots", [])) > 0),
    )
