"""Picking point clouds (and Grease Pencil strokes) under the pointer, which Blender's scene ray cast never hits.

``scene.ray_cast`` hits meshes only, so a point cloud (or a scan imported as
points) was invisible to the transform tool's drag pick, Ctrl placement and
drop landings. Here a cloud's points are projected to the region and the
front-most one within a few pixels of the pointer counts as a hit; callers
compare its depth with the ray's own hit and keep the nearer. Projection runs
in numpy on a cached world-space copy of the positions, refreshed when the
cloud's data or transform changes; large clouds are strided to a budget.

Grease Pencil objects are picked the same way through their stroke points on
the current frame (``point_objects``); only callers that name them as
candidates see them, so a stroke hit carries no point index (-1).
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import bpy
import numpy as np
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
from mathutils import Vector

# A point counts as under the pointer within this many pixels (× UI scale).
PICK_RADIUS = 8.0
# At most this many points of a cloud are projected per pick.
POINT_BUDGET = 200_000
_CACHE_LIMIT = 32
_CACHE: dict[int, tuple[tuple, np.ndarray, int]] = {}
# Objects picked through their points: clouds, and Grease Pencil strokes.
POINT_TYPES = frozenset({"POINTCLOUD", "GREASEPENCIL"})


@dataclass(frozen=True)
class PointHit:
    """A cloud point under the pointer: its world location, distance along the ray, the object
    and the point's index in the cloud's evaluated data."""
    location: Vector
    distance: float
    obj: bpy.types.Object
    index: int = -1


def nearest_point(points: np.ndarray, perspective: np.ndarray, size: tuple[int, int], pointer: tuple[float, float],
                  radius: float, origin: np.ndarray) -> int | None:
    """Index of the point nearest the viewer among those within ``radius`` pixels of ``pointer``.

    ``points`` is an (N, 3) world array, ``perspective`` the region's 4×4
    perspective matrix, ``size`` the region's width and height, ``origin`` the
    view origin used to order points by distance. Points behind the view are
    ignored. Returns None when no point is close enough.
    """
    if not len(points):
        return None
    clip = np.c_[points, np.ones(len(points))] @ perspective.T
    w = clip[:, 3]
    front = w > 1e-6
    if not front.any():
        return None
    xy = clip[:, :2] / np.where(front, w, 1.0)[:, None]
    xy = (xy * .5 + .5) * np.asarray(size, dtype=np.float64)
    near = front & (((xy - np.asarray(pointer, dtype=np.float64)) ** 2).sum(axis=1) <= radius * radius)
    if not near.any():
        return None
    candidates = np.flatnonzero(near)
    distance = ((points[candidates] - origin) ** 2).sum(axis=1)
    return int(candidates[np.argmin(distance)])


def _signature(obj: bpy.types.Object) -> tuple:
    data = obj.data
    if obj.type == "GREASEPENCIL":
        # Strokes change with the frame and per layer; the frame and layer state stand in for a point count.
        count = (bpy.context.scene.frame_current,
                 tuple((layer.name, layer.hide, tuple(value for row in layer.matrix_local for value in row))
                       for layer in data.layers))
    else:
        count = len(data.points)
    return (data.session_uid if hasattr(data, "session_uid") else id(data), count,
            tuple(value for row in obj.matrix_world for value in row))


def _stroke_positions(data: bpy.types.GreasePencil) -> np.ndarray:
    """Object-space stroke points of every visible layer's current frame."""
    parts = []
    for layer in data.layers:
        if layer.hide:
            continue
        frame = layer.current_frame()
        if frame is None or frame.drawing is None:
            continue
        attribute = frame.drawing.attributes.get("position")
        count = len(attribute.data) if attribute is not None else 0
        if not count:
            continue
        positions = np.empty(count * 3, dtype=np.float32)
        attribute.data.foreach_get("vector", positions)
        local = np.array(layer.matrix_local, dtype=np.float64)
        parts.append(positions.reshape(count, 3).astype(np.float64) @ local[:3, :3].T + local[:3, 3])
    return np.concatenate(parts) if parts else np.empty((0, 3))


def point_stride(count: int) -> int:
    """The step ``world_points`` keeps every n-th point at, for a cloud of ``count`` points."""
    return max(1, -(-count // POINT_BUDGET))


def world_points(obj: bpy.types.Object) -> np.ndarray:
    """The cloud's evaluated point positions in world space, strided to ``POINT_BUDGET`` and cached.

    Row ``i`` is the cloud's evaluated point ``i * sampled_stride(obj)``.
    """
    return _sampled(obj)[0]


def sampled_stride(obj: bpy.types.Object) -> int:
    """The step between the evaluated points ``world_points`` returns."""
    return _sampled(obj)[1]


def _sampled(obj: bpy.types.Object) -> tuple[np.ndarray, int]:
    key = obj.as_pointer()
    signature = _signature(obj)
    cached = _CACHE.get(key)
    if cached is not None and cached[0] == signature:
        return cached[1], cached[2]
    evaluated = obj.evaluated_get(bpy.context.view_layer.depsgraph)
    data = evaluated.data
    if obj.type == "GREASEPENCIL":
        local = _stroke_positions(data)
    else:
        count = len(data.points)
        attribute = data.attributes.get("position")
        local = np.empty((0, 3))
        if attribute is not None and count:
            positions = np.empty(count * 3, dtype=np.float32)
            attribute.data.foreach_get("vector", positions)
            local = positions.reshape(count, 3).astype(np.float64)
    stride = point_stride(len(local))
    local = local[::stride]
    matrix = np.array(evaluated.matrix_world, dtype=np.float64)
    result = local @ matrix[:3, :3].T + matrix[:3, 3] if len(local) else np.empty((0, 3))
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = (signature, result, stride)
    return result, stride


def clouds(context: bpy.types.Context, exclude: Iterable[bpy.types.Object] = ()) -> list[bpy.types.Object]:
    """Visible point clouds in the view layer, minus ``exclude`` (the dragged selection)."""
    skip = {obj.original for obj in exclude}
    return [obj for obj in context.view_layer.objects
            if obj.type == "POINTCLOUD" and obj.visible_get() and obj not in skip]


def point_objects(context: bpy.types.Context) -> list[bpy.types.Object]:
    """Visible objects the scene ray misses but a point pick finds: clouds and Grease Pencil drawings."""
    return [obj for obj in context.view_layer.objects if obj.type in POINT_TYPES and obj.visible_get()]


def pick_point(context: bpy.types.Context, region: bpy.types.Region, rv3d: bpy.types.RegionView3D,
               pointer: tuple[float, float], candidates: Iterable[bpy.types.Object] | None = None) -> PointHit | None:
    """The front-most cloud point within ``PICK_RADIUS`` of ``pointer`` (region pixels), or None."""
    objects = clouds(context) if candidates is None else [obj for obj in candidates if obj.type in POINT_TYPES]
    if not objects:
        return None
    origin = region_2d_to_origin_3d(region, rv3d, pointer)
    direction = region_2d_to_vector_3d(region, rv3d, pointer)
    perspective = np.array(rv3d.perspective_matrix, dtype=np.float64)
    radius = PICK_RADIUS * context.preferences.system.ui_scale
    best: PointHit | None = None
    for obj in objects:
        points = world_points(obj)
        index = nearest_point(points, perspective, (region.width, region.height), pointer, radius,
                              np.asarray(origin, dtype=np.float64))
        if index is None:
            continue
        location = Vector(points[index])
        distance = (location - origin).dot(direction)
        if distance > 0 and (best is None or distance < best.distance):
            best = PointHit(location, distance, obj,
                            index * sampled_stride(obj) if obj.type == "POINTCLOUD" else -1)
    return best


def nearer_than_ray(hit: PointHit | None, ray_hit: bool, ray_location: Vector | None, origin: Vector,
                    direction: Vector) -> bool:
    """Whether a point hit lies in front of the scene ray's own hit (or the ray hit nothing)."""
    if hit is None:
        return False
    if not ray_hit or ray_location is None:
        return True
    return hit.distance < (ray_location - origin).dot(direction)


def clear_cache() -> None:
    _CACHE.clear()
