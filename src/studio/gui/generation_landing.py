"""Landing a generation's result where its placeholder stands, on Blender's main thread.

A placeholder that follows a task (``core/generation_placeholders.py``) waits in the "landing" stage once
the task succeeded. ``land`` imports the result file and fits it to where the placeholder object stands
(``generation_proxies.py``): its place, its turn, its size from its scale (a model's or a splat's largest dimension
matches the box, a picture or a clip is as tall as the board, keeping its own proportions) and, for a board, its
layer depth; the result joins the collections the user moved the placeholder object into. The caller removes the
placeholder object and pushes the one undo step that covers both.
"""
from __future__ import annotations

from pathlib import Path

import bpy
from mathutils import Matrix, Vector

from ..core.generation_placeholders import Placeholder, placeholder_matrix
from ..core.model_import import _import_model_objects, points_only_to_cloud
from ..core.splat_import import import_splat
from ...utils.image_plane import import_image_as_plane
from ...utils.video_plane import import_video_as_plane
from .generation_proxies import COLLECTION_PROP
from .scene_video_state import PAUSED_PROP, POSITION_PROP

_MESH_LIKE = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME"})


class LandingError(RuntimeError):
    """The result could not be placed where its placeholder stands."""


def _bounds(objects: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    corners = [obj.matrix_world @ Vector(corner) for obj in objects if obj.type in _MESH_LIKE
               for corner in obj.bound_box]
    if not corners:
        corners = [obj.matrix_world.translation.copy() for obj in objects]
    low = Vector(tuple(min(corner[axis] for corner in corners) for axis in range(3)))
    high = Vector(tuple(max(corner[axis] for corner in corners) for axis in range(3)))
    return low, high


def _pose(item: Placeholder) -> tuple[Vector, Matrix, float]:
    """Where the placeholder stands (its bottom centre), its turn and its size (a box's largest side, a board's
    height), from its object's world matrix."""
    values = placeholder_matrix(item)
    matrix = Matrix((values[0:4], values[4:8], values[8:12], values[12:16]))
    location, rotation, scale = matrix.decompose()
    size = abs(scale.z) if item.board else max(abs(scale.x), abs(scale.y), abs(scale.z))
    return location, rotation.to_matrix().to_4x4(), size


def _fit_on_ground(context: bpy.types.Context, objects: list[bpy.types.Object], item: Placeholder) -> None:
    """Scale the roots so the largest dimension is the box's and stand them on the box's bottom centre, turned as
    the box is."""
    members = set(objects)
    roots = [obj for obj in objects if obj.parent not in members]
    context.view_layer.update()
    low, high = _bounds(objects)
    largest = max(high[axis] - low[axis] for axis in range(3))
    location, rotation, size = _pose(item)
    factor = size / largest if largest > 1e-9 else 1.
    bottom = Vector(((low.x + high.x) * .5, (low.y + high.y) * .5, low.z))
    transform = Matrix.Translation(location) @ rotation @ Matrix.Scale(factor, 4) @ Matrix.Translation(-bottom)
    for root in roots:
        root.matrix_world = transform @ root.matrix_world


def _fit_board(context: bpy.types.Context, obj: bpy.types.Object, item: Placeholder) -> None:
    """An upright board (origin on its bottom edge, facing -Y) as tall as the placeholder board, turned as it is,
    its bottom edge on the placeholder's bottom centre (so it keeps the placeholder's layer depth)."""
    context.view_layer.update()
    height = max((vertex.co.z for vertex in obj.data.vertices), default=1.) if obj.type == "MESH" else 1.
    location, rotation, size = _pose(item)
    scale = size / height if height > 1e-9 else 1.
    obj.matrix_world = Matrix.Translation(location) @ rotation @ Matrix.Scale(scale, 4)


def _join_collections(objects: list[bpy.types.Object], proxy: bpy.types.Object | None) -> None:
    """The result joins the collections the user moved its placeholder object into (not the placeholders' own)."""
    if proxy is None:
        return
    try:
        targets = [collection for collection in proxy.users_collection if not collection.get(COLLECTION_PROP)]
    except ReferenceError:
        return
    if not targets:
        return
    for obj in objects:
        for collection in tuple(obj.users_collection):
            if collection not in targets:
                collection.objects.unlink(obj)
        for collection in targets:
            if obj.name not in collection.objects:
                collection.objects.link(obj)


def as_matrix(values: tuple[float, ...]) -> Matrix:
    return Matrix((values[0:4], values[4:8], values[8:12], values[12:16]))


def place_copies(context: bpy.types.Context, objects: list[bpy.types.Object], source: Matrix,
                 targets: list[tuple[Matrix, tuple[bpy.types.Collection, ...]]], *, linked: bool) -> list[str]:
    """Copies of a placed result, one at each of the placeholder's copies: what stands at ``source`` (the
    original placeholder object's world matrix) stands the same way at each target matrix, in its collections
    (the copy's own, or else the result's). ``linked`` shares the data (an instance); otherwise a full copy. The
    new top objects' names."""
    members = set(objects)
    roots = [obj for obj in objects if obj.parent not in members]
    inverse = source.inverted_safe()
    placed: list[str] = []
    for target, collections in targets:
        mapping: dict[bpy.types.Object, bpy.types.Object] = {}
        for obj in objects:
            copy = obj.copy()
            if obj.data is not None and not linked:
                copy.data = obj.data.copy()
            mapping[obj] = copy
            for collection in collections or tuple(obj.users_collection):
                collection.objects.link(copy)
        for obj, copy in mapping.items():
            if obj.parent in mapping:
                copy.parent = mapping[obj.parent]
                copy.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
        for root in roots:
            mapping[root].matrix_world = target @ inverse @ root.matrix_world
            placed.append(mapping[root].name)
    context.view_layer.update()
    return placed


def land(context: bpy.types.Context, item: Placeholder, proxy: bpy.types.Object | None = None,
         copies: tuple[bpy.types.Object, ...] = (), *, linked: bool = False,
         provider_front: bool = True, weld: bool = False) -> tuple[str, ...]:
    """Import the placeholder's result and fit it to where the placeholder (its object ``proxy``, if it stands in
    the scene) is, then copy it to each of the placeholder's ``copies`` (``linked``: as instances sharing its
    data); the new top objects' names. ``provider_front``: a model result faces the provider's front (+X) and is
    turned, with the turn applied, to face the Front view before it is fitted to the box. ``weld``: a model-material
    result whose glTF meshes are reconnected after import."""
    path = Path(item.result)
    if not path.is_file():
        raise LandingError(f"The generated file is missing: {path.name}")
    if item.kind == "image":
        obj = import_image_as_plane(context, str(path), display_name=item.name)
        if obj is None:
            raise LandingError("The generated picture could not be read")
        _fit_board(context, obj, item)
        objects = [obj]
    elif item.kind == "video":
        obj = import_video_as_plane(context, str(path), display_name=item.name)
        if obj is None:
            raise LandingError("The generated clip could not be read")
        _fit_board(context, obj, item)
        # A landed clip waits on its first frame; the user starts it.
        obj[POSITION_PROP] = 0.
        obj[PAUSED_PROP] = True
        objects = [obj]
    elif item.kind == "splat":
        obj = import_splat(context, str(path), item.name)
        _fit_on_ground(context, [obj], item)
        objects = [obj]
    else:
        objects = points_only_to_cloud(context, _import_model_objects(str(path), context=context,
                                                                      provider_front=provider_front, weld=weld))
        _fit_on_ground(context, objects, item)
    _join_collections(objects, proxy)
    members = set(objects)
    names = [obj.name for obj in objects if obj.parent not in members]
    if copies:
        context.view_layer.update()
        targets = [(copy.matrix_world.copy(), tuple(collection for collection in copy.users_collection
                                                     if not collection.get(COLLECTION_PROP))) for copy in copies]
        names += place_copies(context, objects, as_matrix(placeholder_matrix(item)), targets, linked=linked)
    return tuple(names)


__all__ = ["LandingError", "as_matrix", "land", "place_copies"]
