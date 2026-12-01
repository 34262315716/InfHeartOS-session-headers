import bpy
from mathutils import Vector


def _sync_object_matrices(objects: list[bpy.types.Object]) -> None:
    """Ensure matrix_world reflects RNA location/rotation set in the same operator tick."""
    view_layer = getattr(bpy.context, "view_layer", None)
    if view_layer is None:
        return
    for obj in objects:
        if obj is not None:
            obj.update_tag(refresh={"OBJECT"})
    view_layer.update()


def _objects_bbox_min_z(objects: list[bpy.types.Object]) -> float | None:
    min_z = float("inf")
    for obj in objects:
        if obj is None:
            continue
        mw = obj.matrix_world
        for co in obj.bound_box:
            z = (mw @ Vector(co)).z
            min_z = min(min_z, z)
    return None if min_z == float("inf") else min_z


def clamp_objects_to_ground(
    objects: list[bpy.types.Object],
    ground_z: float = 0.0,
) -> float:
    """Raise objects so their combined bbox min Z is not below ground_z. Returns delta_z."""
    objs = [o for o in objects if o is not None]
    if not objs:
        return 0.0
    _sync_object_matrices(objs)
    min_z = _objects_bbox_min_z(objs)
    if min_z is None or min_z >= ground_z:
        return 0.0
    delta_z = ground_z - min_z
    for obj in objs:
        obj.location.z += delta_z
    return delta_z
