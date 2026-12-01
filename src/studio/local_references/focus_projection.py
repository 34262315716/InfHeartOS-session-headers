"""TIMER-only scene projection and pure preview/crowding geometry.

A board marker follows the sampled image pixel through its current UV map.
A model marker follows the evaluated triangle through deformation. Nothing
uses a nearest-vertex fallback, starts playback or writes Blender identities.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d, region_2d_to_origin_3d
from mathutils import Vector

from ...utils.asset_transfer import _video_frame_index, _video_frame_time
from ..gui.scene_video_player import ScenePlaneVideoPlayer
from ..spaces.identity import OBJECT_ID_PROP, SCENE_ID_PROP, identity
from ..gui.scene_box_fx import BOX_SIGNS
from .models import normalize_point
from .discovery_scene import focus_geometry_epoch, focus_source_epoch
from .cloud_points import is_point_cloud, point_signature
from .scene import (SceneReferenceError, _main_thread, _resolve_source, _viewport,
                    board_image_position, cloud_anchor_local, topology_signature)


@dataclass(frozen=True)
class FocusProjection:
    id: str
    position: tuple[float, float] | None = None
    world: tuple[float, float, float] | None = None
    visible: bool = False
    valid: bool = True
    reason: str = ""
    selected: bool = False
    outline: tuple[tuple[float, float], ...] = ()
    # A discovered model part's 3D box: its eight corners on screen (bound_box order; None behind the view).
    box: tuple[tuple[float, float] | None, ...] = ()


@dataclass(frozen=True)
class FocusCluster:
    ids: tuple[str, ...]
    position: tuple[float, float]


def viewport_focus_visibility(space: bpy.types.SpaceView3D) -> tuple[str, bool]:
    """Only visible wire/transparent solid modes expose occluded anchors.

    Blender keeps show_xray enabled when switching to material/rendered mode,
    even though those modes do not display X-Ray. An opaque solid X-Ray slider
    likewise must not reveal points behind the visible surface.
    """
    try:
        shading = space.shading
    except AttributeError:
        # Minimal offline projection contexts have no viewport shading RNA.
        return "SOLID", False
    mode = shading.type
    through = mode == "WIREFRAME" or (
        mode == "SOLID" and shading.show_xray and shading.xray_alpha < 1.0)
    return mode, through


def focus_source_visible(context: bpy.types.Context, obj: bpy.types.Object) -> bool:
    """X-Ray changes occlusion, never view-layer or local-view membership."""
    space = context.space_data
    if isinstance(space, bpy.types.SpaceView3D):
        return obj.visible_get(view_layer=context.view_layer, viewport=space)
    return obj.visible_get(view_layer=context.view_layer)


def viewport_focus_scope(space: bpy.types.SpaceView3D) -> tuple[int, bool]:
    """Local view can exclude an occluder while leaving its source unchanged."""
    if not isinstance(space, bpy.types.SpaceView3D):
        return 0, False
    return (space.local_view.as_pointer() if space.local_view is not None else 0,
            space.use_local_collections)


def preview_position(point: tuple[float, float], image_rect: tuple[float, float, float, float],
                     *, visible_uv: tuple[float, float, float, float] = (0., 0., 1., 1.)) -> tuple[float, float] | None:
    """Map full-image UV into an already letterboxed/cropped preview rect."""
    u, v = point
    left, top, right, bottom = visible_uv
    x, y, width, height = image_rect
    if right <= left or bottom <= top or width <= 0 or height <= 0 or not (left <= u <= right and top <= v <= bottom):
        return None
    return x + (u - left) / (right - left) * width, y + (v - top) / (bottom - top) * height


def cluster_projections(projections: tuple[FocusProjection, ...], *, distance: float = 22.) -> tuple[FocusCluster, ...]:
    """Spatial hash keeps 1,000 points linear; anchors never drift to averages."""
    cells: dict[tuple[int, int], list[int]] = {}
    groups: list[list[str]] = []
    points: list[tuple[float, float]] = []
    radius = max(1., distance)
    for row in projections:
        if not row.visible or row.position is None:
            continue
        x, y = row.position
        cell = (int(x // radius), int(y // radius))
        near = None
        for cx in range(cell[0] - 1, cell[0] + 2):
            for cy in range(cell[1] - 1, cell[1] + 2):
                for index in cells.get((cx, cy), ()):
                    if hypot(points[index][0] - x, points[index][1] - y) < radius:
                        near = index
                        break
                if near is not None:
                    break
            if near is not None:
                break
        if near is None:
            index = len(groups)
            groups.append([row.id])
            points.append(row.position)
            cells.setdefault(cell, []).append(index)
        else:
            groups[near].append(row.id)
    return tuple(FocusCluster(tuple(group), points[index]) for index, group in enumerate(groups))


class ProjectionFrame:
    """Immutable anchors survive view motion; evaluated RNA never survives refresh."""
    MAX_OCCLUSION_HITS = 64

    def __init__(self, context: bpy.types.Context) -> None:
        _main_thread()
        self.context = context
        self.region, self.space, self.view = _viewport(context)
        self.depsgraph = context.evaluated_depsgraph_get()
        self._resolved: dict[tuple, tuple] = {}
        self._topology: dict[tuple, str] = {}
        self._sources: dict[str, bpy.types.Object] | None = None
        self._source_epochs: dict[str, tuple] = {}
        self._anchors: dict[str, tuple] = {}
        self._file_id = ""
        self._external_revisions: tuple = ()

    def refresh(self, context: bpy.types.Context, sources: dict[str, bpy.types.Object],
                *, file_id: str, external_revisions: tuple = ()) -> None:
        self.context = context
        self.region, self.space, self.view = _viewport(context)
        self.depsgraph = context.evaluated_depsgraph_get()
        self._resolved.clear()
        if len(self._topology) > 256:
            self._topology.clear()
        self._sources = sources
        self._source_epochs = {key: focus_source_epoch(obj) for key, obj in sources.items()}
        self._file_id = file_id
        self._external_revisions = external_revisions

    def retain(self, identifiers: set[str]) -> None:
        self._anchors = {key: value for key, value in self._anchors.items() if key in identifiers}

    def _surface_is_visible(self, scene: bpy.types.Scene, obj: bpy.types.Object,
                            world: Vector, pixel: Vector) -> bool:
        origin = region_2d_to_origin_3d(self.region, self.view, pixel)
        ray = world - origin
        distance = ray.length
        if distance <= 1e-8:
            return True
        direction = ray.normalized()
        tolerance = max(1e-4, distance * 1e-5)
        step = max(1e-5, distance * 1e-7)
        traveled = 0.
        if is_point_cloud(obj):
            # The scene ray never hits points: a cloud point is visible unless
            # a drawn surface lies between the view and the point.
            for _index in range(self.MAX_OCCLUSION_HITS):
                remaining = distance - tolerance - traveled
                if remaining <= 0.:
                    return True
                hit, location, _normal, _polygon, target, _matrix = scene.ray_cast(
                    self.depsgraph, origin + direction * traveled, direction, distance=remaining)
                if not hit or target is None:
                    return True
                if focus_source_visible(self.context, target.original):
                    return False
                traveled = max(traveled + step, (location - origin).dot(direction) + step)
            return False
        # Scene ray_cast does not honor local-view membership. Skip only hits
        # that this viewport cannot draw, preserving ordinary front/back tests.
        # Bound repeated coplanar/self hits so malformed geometry cannot stall
        # the UI; an exhausted bound conservatively keeps the focus occluded.
        for _index in range(self.MAX_OCCLUSION_HITS):
            remaining = distance + tolerance - traveled
            if remaining <= 0.:
                return False
            hit, location, _normal, _polygon, target, matrix = scene.ray_cast(
                self.depsgraph, origin + direction * traveled, direction, distance=remaining)
            if not hit or target is None:
                return False
            if focus_source_visible(self.context, target.original):
                return (target.original == obj and (location - world).length <= tolerance
                        and all(abs(matrix[r][c] - obj.matrix_world[r][c]) <= 1e-5
                                for r in range(4) for c in range(4)))
            traveled = max(traveled + step, (location - origin).dot(direction) + step)
        return False

    @staticmethod
    def video_signature(context: bpy.types.Context, obj: bpy.types.Object) -> tuple:
        frame, timestamp = _video_frame_index(context, obj), _video_frame_time(obj)
        player = ScenePlaneVideoPlayer._instance
        if player is not None:
            state = player._states.get(obj.as_pointer())
            if state is not None and state.frame is not None:
                timestamp = float(state.frame.pts)
        return int(obj.session_uid), frame, timestamp

    def resolve(self, metadata: dict) -> tuple[bpy.types.Scene, bpy.types.Object, bpy.types.Mesh]:
        revision = metadata.get("source_file_revision", {})
        key = tuple(metadata.get(field, "") for field in
                    ("source_file_id", "source_scene_id", "source_object_id", "source_mesh_id", "mesh_signature",
                     "source_kind", "kind", "material_id", "image_id", "source_path")) + (
                         revision.get("size"), revision.get("mtime_ns"))
        if key not in self._resolved:
            source = self._sources.get(metadata.get("source_object_id", "")) if self._sources is not None else None
            if self._sources is not None and source is None:
                raise SceneReferenceError("The local reference source is no longer available")
            topology_revision = (focus_geometry_epoch(source), self.context.scene.frame_current) if source is not None else ()
            scene, obj, _saved_mesh = _resolve_source(self.context, metadata, allow_uv_remap=True,
                source_object=source, file_id=self._file_id, topology_cache=self._topology,
                topology_revision=topology_revision)
            mesh = obj.evaluated_get(self.depsgraph).data
            topology_key = ((topology_revision, self.context.view_layer.name) if topology_revision
                            else (mesh.as_pointer(), self.context.view_layer.name))
            signature = self._topology.get(topology_key)
            if signature is None:
                signature = self._topology[topology_key] = (
                    point_signature(mesh) if is_point_cloud(obj) else topology_signature(mesh))
            if signature != metadata.get("mesh_signature"):
                raise SceneReferenceError("The source topology changed; pick the local reference again")
            self._resolved[key] = (scene, obj, mesh)
        return self._resolved[key]

    def project(self, identifier: str, metadata: dict, *, check_occlusion: bool | None = None) -> FocusProjection:
        try:
            if identity(self.context.scene, SCENE_ID_PROP) != metadata.get("source_scene_id"):
                return FocusProjection(identifier, reason="This focus belongs to another space")
            source_id = metadata.get("source_object_id", "")
            obj = self._sources.get(source_id) if self._sources is not None else None
            if obj is None:
                scene, obj, mesh = self.resolve(metadata)
            else:
                scene = self.context.scene
            if not focus_source_visible(self.context, obj):
                return FocusProjection(identifier, reason="The focus source is hidden")
            anchor = metadata.get("anchor", {})
            board = metadata.get("source_kind") in {"image", "video"}
            if metadata.get("source_kind") == "video":
                _uid, frame, timestamp = self.video_signature(self.context, obj)
                if frame != metadata.get("video_frame") or abs(timestamp - metadata.get("video_time", -1.)) > .002:
                    return FocusProjection(identifier, reason="This focus belongs to another video frame")
            geometry_key = (self._source_epochs.get(source_id), self.context.scene.frame_current,
                self.context.view_layer.name, tuple(value for row in obj.matrix_world for value in row),
                self._external_revisions, repr(tuple(metadata.get(key) for key in
                    ("source_file_id", "source_scene_id", "source_mesh_id", "mesh_signature", "source_kind",
                     "kind", "material_id", "material_slot", "image_id", "source_path", "source_file_revision",
                     "view", "anchor", "point", "rect", "part_box"))))
            cached = self._anchors.get(identifier) if self._sources is not None else None
            if cached is not None and cached[0] == geometry_key:
                world, corners, box_world = Vector(cached[1]), cached[2], cached[3]
            else:
                scene, obj, mesh = self.resolve(metadata)
                evaluated = obj.evaluated_get(self.depsgraph)
                if is_point_cloud(obj):
                    local = cloud_anchor_local(mesh, anchor)
                elif board:
                    point = normalize_point(metadata.get("point")) or normalize_point(anchor.get("image_point"))
                    if point is None:
                        raise SceneReferenceError("The saved image point is invalid")
                    local = board_image_position(mesh, evaluated, point, preferred_polygon=anchor.get("polygon_index", -1))
                else:
                    indices, weights = anchor.get("triangle_vertices", ()), anchor.get("barycentric", ())
                    polygon = anchor.get("polygon_index", -1)
                    if (len(indices) != 3 or len(weights) != 3 or not 0 <= polygon < len(mesh.polygons)
                            or any(type(index) is not int or index not in mesh.polygons[polygon].vertices for index in indices)):
                        raise SceneReferenceError("The saved local surface is invalid")
                    local = sum((mesh.vertices[index].co * weight for index, weight in zip(indices, weights)), Vector())
                world = obj.matrix_world @ local
                corners = []
                if board and (rect := metadata.get("rect")):
                    for uv in ((rect[0], rect[1]), (rect[2], rect[1]), (rect[2], rect[3]), (rect[0], rect[3])):
                        try:
                            corners.append(tuple(obj.matrix_world @ board_image_position(mesh, evaluated, uv)))
                        except SceneReferenceError:
                            corners.clear()
                            break
                box_world = ()
                part = metadata.get("part_box")
                if not board and isinstance(part, dict) and part.get("center") and part.get("half"):
                    center, half = part["center"], part["half"]
                    box_world = tuple(tuple(obj.matrix_world @ Vector((center[0] + sx * half[0], center[1] + sy * half[1],
                                                                      center[2] + sz * half[2])))
                                      for sx, sy, sz in BOX_SIGNS)
                if self._sources is not None:
                    self._anchors[identifier] = (geometry_key, tuple(world), tuple(corners), box_world)
            pixel = location_3d_to_region_2d(self.region, self.view, world)
            if pixel is None or not (0 <= pixel.x < self.region.width and 0 <= pixel.y < self.region.height):
                return FocusProjection(identifier, world=tuple(world), reason="The focus is outside the viewport")
            position = (float(pixel.x), float(self.region.height - pixel.y))
            if check_occlusion is None:
                check_occlusion = not viewport_focus_visibility(self.space)[1]
            if check_occlusion:
                if not self._surface_is_visible(scene, obj, world, pixel):
                    return FocusProjection(identifier, position, tuple(world), reason="The focus is occluded")
            outline = []
            for corner in corners:
                projected = location_3d_to_region_2d(self.region, self.view, Vector(corner))
                if projected is not None:
                    outline.append((float(projected.x), float(self.region.height - projected.y)))
            box = []
            for corner in box_world:
                projected = location_3d_to_region_2d(self.region, self.view, Vector(corner))
                box.append(None if projected is None else (float(projected.x), float(self.region.height - projected.y)))
            return FocusProjection(identifier, position, tuple(world), True, selected=obj.select_get(),
                                   outline=tuple(outline), box=tuple(box))
        except (SceneReferenceError, ReferenceError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as error:
            return FocusProjection(identifier, valid=False, reason=str(error))


def project_scene_reference(context: bpy.types.Context, metadata: dict, *, check_occlusion: bool | None = None) -> FocusProjection:
    return ProjectionFrame(context).project(metadata.get("focus_id", metadata.get("id", "")), metadata,
                                            check_occlusion=check_occlusion)
