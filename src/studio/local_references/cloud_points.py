"""Local references anchored on point clouds: the hit point's index, checked by the cloud's point count.

A cloud has no faces, so a marker cannot follow a triangle as on a mesh. It
follows the point it was picked on instead: the anchor stores that point's
index in the evaluated cloud and its local position, and the cloud's point
count stands in for the mesh topology signature. Moving or deforming the cloud
keeps the marker on its point; a different point count asks for a new pick.
"""
from __future__ import annotations

from collections.abc import Iterable

import bpy
import numpy as np
from mathutils import Vector

POINT_SIGNATURE_PREFIX = "points:"
# A discovered position snaps to the nearest cloud point within this many pixels of the evidence image.
SNAP_RADIUS = 10.0


def is_point_cloud(obj: bpy.types.Object | None) -> bool:
    return obj is not None and obj.type == "POINTCLOUD"


def point_signature(cloud: bpy.types.PointCloud) -> str:
    """The cloud's identity check: its point count (positions may change, as a mesh may deform)."""
    return POINT_SIGNATURE_PREFIX + str(len(cloud.points))


def point_count(evaluated: bpy.types.Object) -> int:
    return len(evaluated.data.points)


def local_positions(evaluated: bpy.types.Object) -> np.ndarray:
    """All evaluated point positions in object space, as an (N, 3) float64 array."""
    data = evaluated.data
    count = len(data.points)
    attribute = data.attributes.get("position")
    if attribute is None or not count:
        return np.empty((0, 3))
    values = np.empty(count * 3, dtype=np.float32)
    attribute.data.foreach_get("vector", values)
    return values.reshape(count, 3).astype(np.float64)


def point_local(evaluated: bpy.types.Object, index: int) -> Vector:
    """One evaluated point's object-space position."""
    data = evaluated.data
    if not 0 <= index < len(data.points):
        raise IndexError("The saved cloud point no longer exists")
    attribute = data.attributes.get("position")
    if attribute is None:
        raise IndexError("The cloud has no point positions")
    return Vector(attribute.data[index].vector)


def point_anchor(obj: bpy.types.Object, evaluated: bpy.types.Object, index: int) -> dict:
    """The anchor fields for cloud point ``index``; ``normal`` points up, as a cloud point has none."""
    local = point_local(evaluated, index)
    world = obj.matrix_world @ local
    return {"local_position": list(local), "local_normal": [0.0, 0.0, 1.0], "world_position": list(world),
            "point_index": int(index)}


def nearest_projected_point(sources: Iterable[bpy.types.Object], depsgraph: bpy.types.Depsgraph,
                            perspective: np.ndarray, size: tuple[int, int], pixel: tuple[float, float],
                            origin: np.ndarray, radius: float = SNAP_RADIUS,
                            ) -> tuple[bpy.types.Object, int, float] | None:
    """The front-most cloud point within ``radius`` pixels of ``pixel`` under a frozen projection.

    ``perspective`` maps world positions to clip space (projection @ view), ``size`` is the image
    in pixels with ``pixel`` measured from its bottom-left, ``origin`` the camera position used to
    order candidates. Returns the object, the point index and its distance from ``origin``.
    """
    best = None
    for obj in sources:
        if not is_point_cloud(obj):
            continue
        evaluated = obj.evaluated_get(depsgraph)
        local = local_positions(evaluated)
        if not len(local):
            continue
        matrix = np.array(obj.matrix_world, dtype=np.float64)
        world = local @ matrix[:3, :3].T + matrix[:3, 3]
        clip = np.c_[world, np.ones(len(world))] @ perspective.T
        w = clip[:, 3]
        front = w > 1e-9
        if not front.any():
            continue
        xy = clip[:, :2] / np.where(front, w, 1.0)[:, None]
        xy = (xy * .5 + .5) * np.asarray(size, dtype=np.float64)
        near = front & (((xy - np.asarray(pixel, dtype=np.float64)) ** 2).sum(axis=1) <= radius * radius)
        if not near.any():
            continue
        candidates = np.flatnonzero(near)
        distances = ((world[candidates] - origin) ** 2).sum(axis=1)
        nearest = int(np.argmin(distances))
        distance = float(np.sqrt(distances[nearest]))
        if best is None or distance < best[2]:
            best = (obj, int(candidates[nearest]), distance)
    return best
