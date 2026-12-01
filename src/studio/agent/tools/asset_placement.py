"""Place an imported, generated asset: its name, size, position, turn and collection.

Runs on Blender's main thread after a generated model was imported (see
asset_batches). The imported objects keep their hierarchy; the top objects are
moved so the asset's bottom center lands on the requested location, scaled so
its largest dimension matches the requested size and turned about Z. Several
top objects are parented to one empty that carries the asset's name.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import bpy

_MESH_LIKE = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME"})
_ASSET_PROPERTY = "infheartos_generated_asset"


def _bounds(objects: list[bpy.types.Object]) -> tuple[list[float], list[float]]:
    from mathutils import Vector  # Blender host dependency, kept out of ordinary Python tests.

    corners = [obj.matrix_world @ Vector(corner) for obj in objects if obj.type in _MESH_LIKE
               for corner in obj.bound_box]
    if not corners:
        corners = [obj.matrix_world.translation.copy() for obj in objects]
    low = [min(corner[axis] for corner in corners) for axis in range(3)]
    high = [max(corner[axis] for corner in corners) for axis in range(3)]
    return low, high


def place_asset(
    object_names: list[str],
    *,
    name: str,
    size: float | None,
    location: tuple[float, float, float],
    rotation_z: float,
    collection: str,
    copies: tuple[tuple[float, ...], ...] = (),
    box: tuple[float, ...] = (),
) -> dict:
    """Main thread only. Returns the asset's object names, dimensions and location. ``copies`` are the world
    matrices of its placeholder box's copies and ``box`` the box's own: the asset is copied to each copy, moved
    from where it stands as the copy is moved from the box (``copies`` in the result names them)."""
    import bpy  # Blender host dependency, kept out of ordinary Python tests.
    from mathutils import Matrix, Vector

    objects = [bpy.data.objects[item] for item in object_names if item in bpy.data.objects]
    if not objects:
        raise ValueError("The imported model has no objects to place")
    members = set(objects)
    roots = [obj for obj in objects if obj.parent not in members]
    bpy.context.view_layer.update()
    low, high = _bounds(objects)
    largest = max(high[axis] - low[axis] for axis in range(3))
    factor = size / largest if size and largest > 1e-9 else 1.0
    bottom = Vector(((low[0] + high[0]) * 0.5, (low[1] + high[1]) * 0.5, low[2]))
    transform = (Matrix.Translation(Vector(location)) @ Matrix.Rotation(math.radians(rotation_z), 4, "Z")
                 @ Matrix.Scale(factor, 4) @ Matrix.Translation(-bottom))
    for root in roots:
        root.matrix_world = transform @ root.matrix_world

    target = None
    if collection:
        target = bpy.data.collections.get(collection)
        if target is None:
            target = bpy.data.collections.new(collection)
            bpy.context.scene.collection.children.link(target)
    if len(roots) == 1:
        top = roots[0]
        top.name = name
    else:
        top = bpy.data.objects.new(name, None)
        top.empty_display_type = "PLAIN_AXES"
        top.location = location
        (target or bpy.context.scene.collection).objects.link(top)
        bpy.context.view_layer.update()
        for root in roots:
            world = root.matrix_world.copy()
            root.parent = top
            root.matrix_world = world
        objects.append(top)
    if target is not None:
        for obj in objects:
            for owner in tuple(obj.users_collection):
                if owner is not target:
                    owner.objects.unlink(obj)
            if target not in obj.users_collection:
                target.objects.link(obj)
    for obj in objects:
        obj[_ASSET_PROPERTY] = name
    copied: list[str] = []
    if copies and len(box) == 16:
        # Lazy: Blender-only modules, and the placeholder objects live in the Studio's GUI.
        from ...gui.generation_landing import as_matrix, place_copies
        from ...gui.generation_proxies import duplicate_mode

        bpy.context.view_layer.update()
        copied = place_copies(bpy.context, objects, as_matrix(box), [(as_matrix(matrix), ()) for matrix in copies],
                              linked=duplicate_mode(bpy.context) == "INSTANCE")
    bpy.context.view_layer.update()
    low, high = _bounds([obj for obj in objects if obj is not top or obj.type in _MESH_LIKE])
    try:
        bpy.ops.ed.undo_push(message=f"Place {top.name}")
    except RuntimeError:
        pass  # Without a window there is no undo step; the next one includes the placement.
    return {
        "object": top.name,
        "objects": [obj.name for obj in objects],
        "dimensions": [round(high[axis] - low[axis], 4) for axis in range(3)],
        "copies": copied,
        "location": [round(value, 4) for value in top.matrix_world.translation] if len(roots) > 1
        else [round((low[0] + high[0]) * 0.5, 4), round((low[1] + high[1]) * 0.5, 4), round(low[2], 4)],
    }


__all__ = ["place_asset"]
