"""The landing preview of the asset dragged over the scene, from metadata only.

Glue between a drag (payload, frozen placement, drag texture) and the pure
geometry in ``utils/drop_landing.py``; ``components/scene_drop_indicator``
draws the projected result. Pictures take their aspect from the drag texture;
models take a size recorded by an earlier import or by background preview
preparation (``assets/model_extents.py``), and objects already in the scene
are measured directly. Nothing here imports geometry.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import bpy
from mathutils import Matrix, Quaternion, Vector

from .asset_drag_payload import IMAGE_EDIT_DOCUMENT_SOURCE, AssetDragPayload, iter_asset_payloads
from .components.scene_drop_indicator import Point, SceneLandingSpec
from .scene_drop_feedback import project_scene_drop_location
from .scene_drop_placement import SceneDropPlacement
from ..assets.model_extents import model_extent, record_model_extent
from ..assets.service import AssetLibraryService
from ..core.model_import import ModelImportError, _resolve_model_import, requires_provider_normalization
from ..core.splat_conversion import SplatConversionError, splat_extent
from ...utils.drop_landing import (
    BOX_EDGES, LAYER_SHARE, LandingPreview, model_landing, picture_landing, picture_size, ring_points,
    wall_picture_landing,
)
from ...utils.image_plane import BOARD_VIEW_SHARE
from ...utils.placement_alignment import BOARD_CLEARANCE, face_frame, half_depth

if TYPE_CHECKING:
    from ..panels.app import AIStudio

_GEOMETRY = frozenset({"MESH", "CURVE", "SURFACE", "FONT", "META", "POINTCLOUD"})
# Blender's ``bound_box`` corner pairs.
_BOUND_BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def _hierarchy_points(obj: bpy.types.Object) -> list[Vector]:
    return [child.matrix_world @ Vector(corner) for child in (obj, *obj.children_recursive)
            if child.type in _GEOMETRY for corner in child.bound_box]


def object_size(obj: bpy.types.Object) -> tuple[float, float, float] | None:
    """The world-axis size of an object with its children, as a drop would measure its copy."""
    points = _hierarchy_points(obj)
    if not points:
        return None
    return tuple(max(point[axis] for point in points) - min(point[axis] for point in points) for axis in range(3))


def model_size(payload: AssetDragPayload) -> tuple[float, float, float] | None:
    """A model's or point cloud's size as the drop will import it, or None while it has never been measured."""
    if payload.scene_object:
        obj = bpy.data.objects.get(payload.scene_object)
        return object_size(obj) if obj is not None else None
    if payload.media_kind == "splat":
        return splat_size(payload.path)
    found = model_extent(payload.path)
    if found is None and payload.path:
        service = AssetLibraryService._instance
        prepared = service.preview_prep.lookup(payload.path) if service is not None else None
        if prepared is not None and len(prepared.dimensions) == 3:
            try:
                record_model_extent(payload.path, prepared.dimensions, raw=True)
            except OSError:
                pass
            found = (prepared.dimensions[0], prepared.dimensions[1], prepared.dimensions[2]), True
    if found is None:
        return None
    (x, y, z), raw = found
    if raw and payload.source == "history":
        try:
            kind = _resolve_model_import(payload.path)[1]
        except ModelImportError:
            return None
        if not requires_provider_normalization(kind):
            # The drop turns history GLBs a quarter about Z (``ops/asset_drop.py::_import_editable_model``).
            x, y = y, x
    return x, y, z


def splat_size(path: str) -> tuple[float, float, float] | None:
    """A Gaussian Splat file's size from its point centres, remembered per file state like a model's."""
    found = model_extent(path)
    if found is not None:
        return found[0]
    try:
        size = splat_extent(Path(path))
    except (OSError, SplatConversionError):
        return None
    try:
        record_model_extent(path, size)
    except OSError:
        pass
    return size


def _layer_landing(board: bpy.types.Object, placement: SceneDropPlacement, aspect: float) -> LandingPreview:
    """A picture layered on ``board`` as ``ops/asset_drop.py::_place_layer`` stands it."""
    location, front = Vector(placement.location), Vector(placement.normal)
    rotation = board.matrix_world.to_quaternion().to_matrix()
    if (rotation @ Vector((0.0, -1.0, 0.0))).dot(front) < 0.0:
        rotation = rotation @ Matrix.Rotation(math.pi, 3, "Z")
    corners = [board.matrix_world @ Vector(corner) for corner in board.bound_box]
    board_height = half_depth(corners, rotation @ Vector((0.0, 0.0, 1.0))) * 2.0
    height = board_height * LAYER_SHARE
    width, picture_height = picture_size(aspect)
    clearance = max(BOARD_CLEARANCE, board_height * .01)
    axes = (rotation @ Vector((1.0, 0.0, 0.0)), rotation @ Vector((0.0, 1.0, 0.0)), rotation @ Vector((0.0, 0.0, 1.0)))
    return wall_picture_landing(location + front * clearance, axes, height * width / picture_height, height)


def _view_landing(placement: SceneDropPlacement, aspect: float) -> LandingPreview:
    """An edited image faces the viewer, centred on the drop point (``utils/image_plane.face_board_to_view``)."""
    rotation = Quaternion(placement.view[:4]).to_matrix() @ Matrix.Rotation(math.radians(-90.0), 3, "X")
    scale = max(placement.view[4] * BOARD_VIEW_SHARE, 1e-3)
    width, height = picture_size(aspect)
    axes = (rotation @ Vector((1.0, 0.0, 0.0)), rotation @ Vector((0.0, 1.0, 0.0)), rotation @ Vector((0.0, 0.0, 1.0)))
    return wall_picture_landing(Vector(placement.location), axes, width * scale, height * scale)


def landing_for(payload: AssetDragPayload, placement: SceneDropPlacement, aspect: float,
                size: tuple[float, float, float] | None, *, turnable: bool = False) -> LandingPreview:
    """Where ``payload`` lands for ``placement``; ``size`` is the model's (``model_size``).

    ``turnable`` marks a landing the wheel can turn: it shows a front marker on its ring.
    """
    location, normal = Vector(placement.location), Vector(placement.normal)
    push = Vector(placement.push) if placement.push else None
    pointer = Vector(placement.pointer) if placement.pointer else None
    spin = placement.spin if turnable else None
    single = len(iter_asset_payloads(payload)) == 1 and payload.media_kind != "group"
    if single and payload.media_kind in {"image", "video"}:
        if payload.source == IMAGE_EDIT_DOCUMENT_SOURCE and len(placement.view) == 5:
            return _view_landing(placement, aspect)
        if placement.layer:
            board = bpy.data.objects.get(placement.layer)
            if board is not None:
                return _layer_landing(board, placement, aspect)
        width, height = picture_size(aspect)
        if placement.stick:
            return wall_picture_landing(location + normal * BOARD_CLEARANCE, face_frame(normal), width, height)
        return picture_landing(location, normal, width, height, align=placement.align_to_normal, push=push,
                               pointer=pointer, ground=placement.ground, spin=spin)
    return model_landing(location, normal, size if single else None, align=placement.align_to_normal, push=push,
                         pointer=pointer, ground=placement.ground, spin=spin)


def object_box_edges(obj: bpy.types.Object) -> tuple[tuple[Vector, Vector], ...]:
    """World edges of an object's own box (the target an Alt drop replaces)."""
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    return tuple((corners[a], corners[b]) for a, b in _BOUND_BOX_EDGES)


def project_landing(app: AIStudio, landing: LandingPreview | None, *, texture: int = 0,
                    replace: bpy.types.Object | None = None) -> tuple[SceneLandingSpec | None, Point | None]:
    """The landing in ImGui coordinates and the point its caption stands beside; parts behind the view drop out."""

    def point(location: Vector) -> Point | None:
        return project_scene_drop_location(app, (location.x, location.y, location.z))

    def segment(pair: tuple[Vector, Vector] | None) -> tuple[Point, Point] | None:
        if pair is None:
            return None
        start, end = point(pair[0]), point(pair[1])
        return (start, end) if start is not None and end is not None else None

    if replace is not None:
        edges = tuple(edge for edge in (segment(pair) for pair in object_box_edges(replace)) if edge is not None)
        center = point(sum((replace.matrix_world @ Vector(corner) for corner in replace.bound_box), Vector()) / 8.0)
        return SceneLandingSpec(box=edges, tone="warning"), center
    if landing is None:
        return None, None
    ring: tuple[Point, ...] = ()
    if landing.ring_radius > 0.0:
        projected = [point(location) for location in ring_points(landing.ring_center, landing.ring_normal,
                                                                  landing.ring_radius)]
        ring = tuple(projected) if all(item is not None for item in projected) else ()
    box = tuple(edge for edge in (segment((landing.box[a], landing.box[b])) for a, b in BOX_EDGES) if edge is not None) \
        if landing.box else ()
    quad: tuple[Point, ...] = ()
    if landing.quad:
        projected = [point(location) for location in landing.quad]
        quad = tuple(projected) if all(item is not None for item in projected) else ()
    front: tuple[Point, ...] = ()
    if landing.front is not None:
        projected = [point(location) for location in landing.front]
        front = tuple(projected) if all(item is not None for item in projected) else ()
    spec = SceneLandingSpec(ring=ring, ring_dashed=landing.ring_dashed, box=box, quad=quad, texture=texture if quad else 0,
                            stem=segment(landing.stem), link=segment(landing.link), front=front)
    anchor = landing.link[1] if landing.link is not None else landing.ring_center
    return spec, point(anchor)
