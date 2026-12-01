"""What the lead reads of the scene before it splits the work (``dispatch_plan.SceneSummary``).

Runs on Blender's main thread: the squad runtime asks for it there before the heroes start.
"""
from __future__ import annotations

import bpy

from ....utils.canvas_type import is_placeholder_object
from .dispatch_plan import MAX_LISTED_OBJECTS, SceneObject, SceneSummary

# A scene this large is read up to here (the summary lists MAX_LISTED_OBJECTS; the rest are counted).
_READ_LIMIT = 4000


def read_scene(context: bpy.types.Context) -> SceneSummary:
    """The open scene's objects (generation placeholders left out), its frame range and active object."""
    scene = context.scene
    if scene is None:
        return SceneSummary()
    view_layer = context.view_layer
    selected = {obj.name for obj in view_layer.objects.selected} if view_layer is not None else set()
    objects: list[SceneObject] = []
    # Selected objects first, so a large scene still lists what the user pointed at.
    ordered = sorted(scene.objects, key=lambda obj: (obj.name not in selected, obj.name))
    for obj in ordered[:_READ_LIMIT]:
        if is_placeholder_object(obj):
            continue
        faces = len(obj.data.polygons) if obj.type == "MESH" and obj.data is not None else 0
        collection = obj.users_collection[0].name if obj.users_collection else ""
        objects.append(SceneObject(obj.name, obj.type, collection, obj.name in selected, faces,
                                   obj.parent.name if obj.parent is not None else ""))
    active = view_layer.objects.active if view_layer is not None else None
    return SceneSummary(tuple(objects), int(scene.frame_start), int(scene.frame_end),
                        active.name if active is not None else "")


def object_spots(names: tuple[str, ...]) -> dict[str, tuple[float, float, float]]:
    """Where named objects stand (their world location), for parking a hero's pointer by its share."""
    found: dict[str, tuple[float, float, float]] = {}
    for name in names:
        obj = bpy.data.objects.get(name)
        if obj is not None:
            location = obj.matrix_world.translation
            found[name] = (float(location.x), float(location.y), float(location.z))
    return found


__all__ = ["MAX_LISTED_OBJECTS", "object_spots", "read_scene"]
