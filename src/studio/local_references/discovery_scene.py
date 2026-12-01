"""Explicit full-source discovery capture and verified 2D-to-surface adoption."""
from __future__ import annotations

from array import array
from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import bpy
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
import numpy as np
from mathutils import Matrix, Vector

from ...utils import save_image_to_temp_folder
from ...utils.asset_transfer import _video_frame_index, _video_frame_time
from ...utils.asset_video_preview import release_video_preview, request_video_preview, video_preview_ready
from ...utils.canvas_type import (CANVAS_TYPE_IMAGE, CANVAS_TYPE_VIDEO, CANVAS_TYPE_WHITEBOARD, find_video_path,
                                 get_canvas_type, is_placeholder_object)
from ..gui.scene_video_player import ScenePlaneVideoPlayer
from ..gui.scene_box_fx import fit_box
from ..spaces.identity import IDENTITIES, OBJECT_ID_PROP, SCENE_ID_PROP, identity
from ..spaces.provenance import capture_source_locations
from ..spaces.store import document_id
from .cloud_points import is_point_cloud, local_positions, nearest_projected_point, point_anchor, point_signature
from .discovery_capture import capture_isolated_models, frozen_projection_ray
from .models import normalize_point, normalize_rect
from .scene import (IMAGE_ID_PROP, MESH_ID_PROP, ScenePick, SceneReferenceError, _capture_viewport,
                    _file_revision, _image_node, _main_thread, _material_for, _matrix_rows,
                    _surface_triangle, _viewport, board_image_position, pick_scene_reference,
                    topology_signature, material_details)


_EPOCHS: dict[int, int] = {}
_GEOMETRY_EPOCHS: dict[int, int] = {}
_SCENE_GEOMETRY_EPOCHS: dict[int, int] = {}
_USERS = 0
_GLOBAL_EPOCH = 0
_VERIFIED_REVISIONS: OrderedDict[tuple, bool] = OrderedDict()


@bpy.app.handlers.persistent
def _geometry_updated(_scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph) -> None:
    global _GLOBAL_EPOCH
    spatial_change = False
    for update in depsgraph.updates:
        if not (update.is_updated_geometry or update.is_updated_transform or update.is_updated_shading):
            continue
        value = update.id.original
        uid = int(value.session_uid)
        _EPOCHS[uid] = _EPOCHS.get(uid, 0) + 1
        if update.is_updated_geometry:
            _GEOMETRY_EPOCHS[uid] = _GEOMETRY_EPOCHS.get(uid, 0) + 1
        spatial_change = spatial_change or update.is_updated_geometry or update.is_updated_transform
        _GLOBAL_EPOCH += 1
    if spatial_change:
        scene_uid = int(_scene.session_uid)
        _SCENE_GEOMETRY_EPOCHS[scene_uid] = _SCENE_GEOMETRY_EPOCHS.get(scene_uid, 0) + 1


def discovery_geometry_epoch() -> int:
    return _GLOBAL_EPOCH


def focus_source_epoch(obj: bpy.types.Object) -> tuple:
    """Only this source's dependencies invalidate cached immutable anchors."""
    values = [int(obj.session_uid), _EPOCHS.get(int(obj.session_uid), 0),
              int(obj.data.session_uid), _EPOCHS.get(int(obj.data.session_uid), 0)]
    for slot in obj.material_slots:
        material = slot.material
        if material is None:
            values.append(None)
            continue
        values.extend((int(material.session_uid), _EPOCHS.get(int(material.session_uid), 0)))
        tree = material.node_tree
        if tree is not None:
            values.extend((int(tree.session_uid), _EPOCHS.get(int(tree.session_uid), 0)))
            for node in tree.nodes:
                if node.type == "TEX_IMAGE" and node.image is not None:
                    image = node.image
                    values.extend((int(image.session_uid), _EPOCHS.get(int(image.session_uid), 0),
                                   image.is_dirty, image.filepath_raw))
    return tuple(values)


def focus_geometry_epoch(obj: bpy.types.Object) -> tuple[int, int, int, int]:
    uid, mesh_uid = int(obj.session_uid), int(obj.data.session_uid)
    return uid, mesh_uid, _GEOMETRY_EPOCHS.get(uid, 0), _GEOMETRY_EPOCHS.get(mesh_uid, 0)


def focus_scene_geometry_epoch(scene: bpy.types.Scene) -> int:
    return _SCENE_GEOMETRY_EPOCHS.get(int(scene.session_uid), 0)


def start_discovery_tracking() -> None:
    global _USERS
    _USERS += 1
    if _geometry_updated not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_geometry_updated)


def reset_discovery_tracking() -> None:
    global _GLOBAL_EPOCH
    _EPOCHS.clear()
    _GEOMETRY_EPOCHS.clear()
    _SCENE_GEOMETRY_EPOCHS.clear()
    _VERIFIED_REVISIONS.clear()
    _GLOBAL_EPOCH += 1


def stop_discovery_tracking() -> None:
    global _USERS
    _USERS = max(0, _USERS - 1)
    if not _USERS:
        if _geometry_updated in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.remove(_geometry_updated)
        _EPOCHS.clear()
        _GEOMETRY_EPOCHS.clear()
        _SCENE_GEOMETRY_EPOCHS.clear()
        _VERIFIED_REVISIONS.clear()


def selected_visible_meshes(context: bpy.types.Context, *, max_meshes: int = 4096,
                            roots: tuple[bpy.types.Object, ...] | None = None) -> tuple[bpy.types.Object, ...]:
    """Bound source traversal; never silently omit the tail of a selection."""
    selected = tuple(context.selected_objects) if roots is None else roots
    pending = [(obj, obj.type in {"EMPTY", "ARMATURE"}) for obj in reversed(selected)]
    visited: set[int] = set()
    result = []
    depsgraph = None
    evaluated_count = 0
    limit = max(1, min(4096, max_meshes))
    while pending:
        if len(visited) >= 16384:
            raise SceneReferenceError("This selection is too large; discover smaller groups")
        obj, descend = pending.pop()
        uid = int(obj.session_uid)
        if uid in visited:
            continue
        visited.add(uid)
        if is_point_cloud(obj) and obj.visible_get(view_layer=context.view_layer):
            # A cloud is discovered from its points, which the evidence image draws as they are.
            if len(obj.data.points):
                result.append(obj)
                if len(result) > limit:
                    raise SceneReferenceError("This selection is too large; discover smaller groups")
        elif (obj.type == "MESH" and obj.visible_get(view_layer=context.view_layer)
              and not is_placeholder_object(obj)):
            # A generation placeholder object is where a result will land, not something to discover.
            has_surface = bool(obj.data.polygons)
            if not has_surface and obj.modifiers:
                if evaluated_count >= 256:
                    raise SceneReferenceError("Too many procedural meshes; select smaller groups")
                evaluated_count += 1
                if depsgraph is None:
                    depsgraph = context.evaluated_depsgraph_get()
                has_surface = bool(obj.evaluated_get(depsgraph).data.polygons)
            if has_surface:
                result.append(obj)
                if len(result) > limit:
                    raise SceneReferenceError("This selection is too large; discover smaller groups")
        if descend:
            pending.extend((child, True) for child in reversed(obj.children))
    return tuple(result)


def discovery_source_groups(context: bpy.types.Context, scope: str = "selected") -> tuple[tuple[bpy.types.Object, ...], ...]:
    """Ordinary selection is per asset; hierarchy roots remain meaningful groups."""
    if scope not in {"selected", "group", "scene"}:
        raise SceneReferenceError("Unknown discovery scope")
    if scope == "scene":
        sources = selected_visible_meshes(context, roots=tuple(context.scene.objects))
        return (sources,) if sources else ()
    if scope == "group":
        sources = selected_visible_meshes(context)
        return (sources,) if sources else ()
    selected = tuple(context.selected_objects)
    selected_ids = {int(source.session_uid) for source in selected}
    groups, included = [], set()
    for source in selected:
        parent = source.parent
        while parent is not None and int(parent.session_uid) not in selected_ids:
            parent = parent.parent
        if parent is not None and parent.type in {"EMPTY", "ARMATURE"}:
            continue
        values = tuple(obj for obj in selected_visible_meshes(context, roots=(source,))
                       if int(obj.session_uid) not in included)
        if values:
            groups.append(values)
            included.update(int(obj.session_uid) for obj in values)
    return tuple(groups)


def _selected(context: bpy.types.Context) -> tuple[bpy.types.Object, ...]:
    return selected_visible_meshes(context)


def _view_key(context: bpy.types.Context) -> tuple:
    region, space, view = _viewport(context)
    shading, colors = space.shading, context.scene.view_settings
    appearance = (shading.type, shading.light, shading.studio_light, shading.color_type,
        tuple(shading.single_color), shading.background_type, tuple(shading.background_color),
        shading.show_shadows, shading.show_cavity, shading.cavity_type, shading.curvature_ridge_factor,
        shading.curvature_valley_factor, shading.cavity_ridge_factor, shading.cavity_valley_factor,
        shading.show_specular_highlight, shading.show_xray, shading.xray_alpha,
        shading.show_xray_wireframe, shading.xray_alpha_wireframe, shading.wireframe_color_type,
        shading.studiolight_rotate_z, shading.studiolight_intensity, shading.studiolight_background_alpha,
        shading.studiolight_background_blur, shading.use_scene_world, shading.use_scene_lights,
        shading.use_scene_world_render, shading.use_scene_lights_render,
        colors.view_transform, colors.look, colors.exposure, colors.gamma,
        context.scene.display_settings.display_device, context.scene.render.engine)
    return (region.width, region.height, context.view_layer.name,
            tuple(round(float(number), 7) for matrix in (view.view_matrix, view.window_matrix) for row in matrix for number in row),
            appearance)


def discovery_source_signature(context: bpy.types.Context, scope: str = "selected", *, include_view: bool = True) -> tuple:
    """No captures, mesh arrays or filesystem reads; epochs come from depsgraph."""
    try:
        selected = selected_visible_meshes(context, roots=tuple(context.scene.objects)) if scope == "scene" else _selected(context)
        if not selected:
            return ()
        sources = []
        for obj in selected:
            uid, mesh_uid = int(obj.session_uid), int(obj.data.session_uid)
            frozen_video = not include_view and get_canvas_type(obj) == CANVAS_TYPE_VIDEO
            epochs = _GEOMETRY_EPOCHS if frozen_video else _EPOCHS
            row = [uid, mesh_uid, epochs.get(uid, 0), epochs.get(mesh_uid, 0),
                   tuple(float(value) for matrix_row in obj.matrix_world for value in matrix_row)]
            for slot in obj.material_slots:
                material = slot.material
                if material is not None:
                    if frozen_video:
                        row.append(int(material.session_uid))
                        continue
                    row.extend((int(material.session_uid), _EPOCHS.get(int(material.session_uid), 0)))
                    if material.node_tree is not None:
                        row.append(_EPOCHS.get(int(material.node_tree.session_uid), 0))
                        for node in material.node_tree.nodes:
                            if node.type == "TEX_IMAGE" and node.image is not None:
                                image = node.image
                                row.extend((int(image.session_uid), _EPOCHS.get(int(image.session_uid), 0),
                                            image.filepath_raw, tuple(image.size), bool(image.is_dirty)))
            if get_canvas_type(obj) == CANVAS_TYPE_VIDEO:
                row.extend((_video_frame_index(context, obj), _video_frame_time(obj)) if include_view else (find_video_path(obj),))
            sources.append(tuple(row))
        return (int(context.scene.session_uid), context.scene.frame_current, tuple(sorted(sources)),
                _view_key(context) if include_view else scope)
    except (ValueError, ReferenceError, RuntimeError):
        return ()


def _geometry_revision(context: bpy.types.Context, obj: bpy.types.Object) -> str:
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
    mesh = evaluated.data
    if is_point_cloud(obj):
        digest = hashlib.sha256(point_signature(mesh).encode("ascii"))
        digest.update(local_positions(evaluated).astype(np.float32).tobytes())
    else:
        digest = hashlib.sha256(topology_signature(mesh).encode("ascii"))
        coordinates = array("f", [0.]) * (3 * len(mesh.vertices))
        mesh.vertices.foreach_get("co", coordinates)
        digest.update(coordinates.tobytes())
    digest.update(json.dumps(_matrix_rows(obj.matrix_world), separators=(",", ":")).encode("ascii"))
    video = get_canvas_type(obj) == CANVAS_TYPE_VIDEO
    for slot in evaluated.material_slots:
        material = slot.material
        if material is not None:
            if video:
                digest.update(f"{material.session_uid}:{find_video_path(obj)}".encode("utf-8"))
                continue
            digest.update(f"{material.session_uid}:{_EPOCHS.get(int(material.session_uid), 0)}".encode("ascii"))
            if material.node_tree is not None:
                digest.update(str(_EPOCHS.get(int(material.node_tree.session_uid), 0)).encode("ascii"))
                for node in material.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image is not None:
                        image = node.image
                        digest.update(repr((image.session_uid, _EPOCHS.get(int(image.session_uid), 0),
                                            image.filepath_raw, tuple(image.size), image.is_dirty)).encode("utf-8"))
    return digest.hexdigest()


def _revision_matches(context: bpy.types.Context, obj: bpy.types.Object, expected: str) -> bool:
    """A discovery batch hashes each unchanged source once, not once per part."""
    if not _USERS:
        return _geometry_revision(context, obj) == expected
    key = (int(context.scene.session_uid), context.scene.frame_current, expected, focus_source_epoch(obj))
    if key not in _VERIFIED_REVISIONS:
        _VERIFIED_REVISIONS[key] = _geometry_revision(context, obj) == expected
        while len(_VERIFIED_REVISIONS) > 128:
            _VERIFIED_REVISIONS.popitem(last=False)
    return _VERIFIED_REVISIONS[key]


def capture_discovery_source(context: bpy.types.Context, output_dir: str | Path,
                             *, source_objects: tuple[bpy.types.Object, ...] | None = None,
                             scope: str = "selected", orientation: list[list[float]] | None = None) -> dict:
    """Capture selected source without requiring a center ray to hit anything.

    ``video_preview_path`` transfers exactly one retained preview lease to the
    caller, including when ``ready`` is false. The caller releases it after
    evidence preparation or cancellation.
    """
    _main_thread()
    selected = _selected(context) if source_objects is None else source_objects
    if not selected:
        raise SceneReferenceError("Select an image board, video board or model to discover focuses")
    region, space, view = _viewport(context)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    locations = capture_source_locations(context, selected, create=True)
    IDENTITIES.ensure(bpy.data.meshes, MESH_ID_PROP)
    if any(is_point_cloud(source) for source in selected):
        IDENTITIES.ensure(bpy.data.pointclouds, MESH_ID_PROP)
    view_data = dict(view_matrix=_matrix_rows(view.view_matrix), projection_matrix=_matrix_rows(view.window_matrix),
                     viewport_size=[region.width, region.height], point=[.5, .5], frame=context.scene.frame_current,
                     view_layer=context.view_layer.name, state=locations[0].get("view", {}) if locations else {})
    revisions = {identity(obj, OBJECT_ID_PROP): "" for obj in selected}
    view_key = hashlib.sha256(json.dumps([_view_key(context), revisions], sort_keys=True).encode("utf-8")).hexdigest()
    metadata = dict(version=1, id=str(uuid4()), kind="point", source_kind="model", point=[.5, .5],
                    source_file_id=document_id(create=False), source_scene_id=identity(context.scene, SCENE_ID_PROP),
                    source_revision=view_key, source_locations=locations, view=view_data,
                    discovery={"view_key": view_key, "sources": revisions, "mode": "isolated", "scope": scope})
    obj = selected[0]
    kind = get_canvas_type(obj) if len(selected) == 1 and not is_point_cloud(obj) else ""
    lease = ""
    if kind in {CANVAS_TYPE_IMAGE, CANVAS_TYPE_VIDEO, CANVAS_TYPE_WHITEBOARD}:
        evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
        if not len(evaluated.data.polygons):
            raise SceneReferenceError("The selected board has no visible surface")
        material, _slot = _material_for(evaluated, 0)
        node = _image_node(material)
        IDENTITIES.ensure(bpy.data.images, IMAGE_ID_PROP)
        metadata.update(source_kind="video" if kind == CANVAS_TYPE_VIDEO else "image",
                        source_object_id=identity(obj, OBJECT_ID_PROP), source_object=obj.name,
                        source_asset_id="scene:" + identity(obj, OBJECT_ID_PROP),
                        source_mesh_id=identity(obj.data, MESH_ID_PROP), mesh_signature=topology_signature(evaluated.data),
                        image_id=identity(node.image.original, IMAGE_ID_PROP))
        metadata["discovery"]["mode"] = "board"
        if kind == CANVAS_TYPE_VIDEO:
            path = bpy.path.abspath(find_video_path(obj) or "")
            if not Path(path).is_file():
                raise SceneReferenceError("The source video is unavailable")
            frame_index, timestamp = _video_frame_index(context, obj), _video_frame_time(obj)
            player = ScenePlaneVideoPlayer._instance
            frame = player.capture_displayed_frame(obj) if player is not None else None
            if frame is not None:
                # The player publishes a PTS-normalized timeline index. The
                # decoder's preroll counter is not a stable index after seek.
                timestamp = float(frame.pts)
            metadata.update(source_path=path, source_file_revision=_file_revision(path),
                            video_frame=frame_index, video_time=timestamp)
            lease = request_video_preview(path, timestamp=timestamp, frame_index=frame_index, frame=frame)
            path = lease
        else:
            original = bpy.path.abspath(node.image.filepath_raw) if node.image.filepath_raw else ""
            if node.image.is_dirty or node.image.packed_file is not None or not Path(original).is_file():
                original = ""
            metadata.update(source_path=original, source_file_revision=_file_revision(original))
            # Always freeze Blender's actual displayed pixels (including dirty,
            # packed and EXIF-imported images), independently of future edits.
            path = save_image_to_temp_folder(node.image, directory)
            if not path:
                raise SceneReferenceError("The source image could not be captured")
    else:
        path, frozen_view = capture_isolated_models(context, selected, directory,
                                                    orientation=Matrix(orientation) if orientation else None)
        frozen_view["state"] = view_data["state"]
        metadata["view"] = frozen_view
        if len(selected) == 1:
            metadata.update(source_object_id=identity(obj, OBJECT_ID_PROP), source_object=obj.name,
                            source_asset_id="scene:" + identity(obj, OBJECT_ID_PROP))
    # Image export and first-time identity creation can tag Blender data. Take
    # the adoption guard after those local operations have been evaluated.
    context.view_layer.update()
    revisions = {identity(source, OBJECT_ID_PROP): _geometry_revision(context, source) for source in selected}
    view_key = hashlib.sha256(json.dumps([_view_key(context), revisions], sort_keys=True).encode("utf-8")).hexdigest()
    metadata["source_revision"] = view_key
    metadata["discovery"].update(sources=revisions, view_key=view_key)
    return dict(path=str(path), metadata=metadata, view_key=view_key, source_name=obj.name if len(selected)==1 else str(len(selected)),
                video_preview_path=lease, ready=not lease or video_preview_ready(lease))


def freeze_queued_video_sources(context: bpy.types.Context, groups: tuple[tuple[bpy.types.Object, ...], ...],
                                output_dir: str | Path) -> dict[tuple[int, ...], dict]:
    """Acquire the click-time decoded frame before other assets use the queue."""
    result = {}
    try:
        for group in groups:
            if len(group) == 1 and get_canvas_type(group[0]) == CANVAS_TYPE_VIDEO:
                result[tuple(int(obj.session_uid) for obj in group)] = capture_discovery_source(
                    context, output_dir, source_objects=group)
        return result
    except (ValueError, ReferenceError, RuntimeError, OSError):
        for source in result.values():
            lease = source.get("video_preview_path", "")
            if lease:
                release_video_preview(lease)
        raise


def _appearance(metadata: dict, point: tuple[float, float], rect: tuple | None, reason: str) -> dict:
    value = deepcopy(metadata)
    for key in ("anchor", "source_object_id", "source_object", "source_mesh_id", "mesh_signature",
                "material_id", "material_name", "material_slot", "material_details", "local_position", "normal", "face_index"):
        value.pop(key, None)
    value.update(id=str(uuid4()), kind="point", source_kind="model", point=list(point),
                 projection_reason=reason)
    if rect:
        value["rect"] = list(rect)
    return value


def _cloud_point_hit(metadata: dict, sources: list[bpy.types.Object], point: tuple[float, float],
                     depsgraph: bpy.types.Depsgraph, origin: Vector, direction: Vector,
                     ) -> tuple[float, bpy.types.Object, int] | None:
    """The front-most source cloud point drawn within a few evidence pixels of ``point``."""
    view = metadata["view"]
    width, height = view["viewport_size"]
    perspective = np.array(Matrix(view["projection_matrix"]) @ Matrix(view["view_matrix"]), dtype=np.float64)
    pixel = (point[0] * width, (1. - point[1]) * height)
    found = nearest_projected_point(sources, depsgraph, perspective, (width, height), pixel,
                                    np.asarray(origin, dtype=np.float64))
    if found is None:
        return None
    obj, index, _distance = found
    world = obj.matrix_world @ Vector(local_positions(obj.evaluated_get(depsgraph))[index])
    return (world - origin).dot(direction), obj, index


def _isolated_surface(context: bpy.types.Context, metadata: dict, sources: list[bpy.types.Object],
                       point: tuple[float, float]) -> dict:
    """Ray cast only frozen source identities using the evidence camera."""
    origin, direction = frozen_projection_ray(metadata["view"], point)
    depsgraph = context.evaluated_depsgraph_get()
    closest = None
    cloud = _cloud_point_hit(metadata, sources, point, depsgraph, origin, direction)
    for obj in sources:
        if is_point_cloud(obj):
            continue
        evaluated = obj.evaluated_get(depsgraph)
        inverse = obj.matrix_world.inverted_safe()
        local_direction = inverse.to_3x3() @ direction
        if local_direction.length_squared < 1e-20:
            continue
        hit, local, normal, polygon = evaluated.ray_cast(inverse @ origin, local_direction.normalized())
        if not hit:
            continue
        world = obj.matrix_world @ local
        distance = (world-origin).dot(direction)
        if distance >= 0 and (closest is None or distance < closest[0]):
            closest = (distance, obj, evaluated, local, normal, polygon, world)
    if cloud is not None and cloud[0] >= 0 and (closest is None or cloud[0] < closest[0]):
        _distance, obj, index = cloud
        evaluated = obj.evaluated_get(depsgraph)
        anchor = point_anchor(obj, evaluated, index)
        value = deepcopy(metadata)
        value.update(id=str(uuid4()), kind="surface", source_kind="model", point=list(point),
                     source_object_id=identity(obj, OBJECT_ID_PROP), source_object=obj.name,
                     source_asset_id="scene:" + identity(obj, OBJECT_ID_PROP),
                     source_mesh_id=identity(obj.data, MESH_ID_PROP), mesh_signature=point_signature(evaluated.data),
                     local_position=anchor["local_position"], normal=anchor["local_normal"], face_index=-1,
                     anchor=anchor)
        return value
    if closest is None:
        raise SceneReferenceError("The discovered point is outside the selected model")
    _distance, obj, evaluated, local, normal, polygon, world = closest
    triangle, weights = _surface_triangle(evaluated.data, polygon, local)
    value = deepcopy(metadata)
    value.update(id=str(uuid4()), kind="surface", source_kind="model", point=list(point),
                 source_object_id=identity(obj, OBJECT_ID_PROP), source_object=obj.name,
                 source_asset_id="scene:" + identity(obj, OBJECT_ID_PROP),
                 source_mesh_id=identity(obj.data, MESH_ID_PROP), mesh_signature=topology_signature(evaluated.data),
                 local_position=list(local), normal=list(normal), face_index=polygon,
                 anchor=dict(local_position=list(local), local_normal=list(normal), world_position=list(world),
                             polygon_index=polygon, triangle_vertices=list(triangle.vertices),
                             triangle_loops=list(triangle.loops), barycentric=list(weights)))
    material, slot = _material_for(evaluated, polygon)
    if material is not None:
        details = material_details(material.original, slot)
        if details["material_id"]:
            value.update(material_id=details["material_id"], material_name=details["name"],
                         material_slot=slot, material_details=details)
    return value


# A part's 3D box is fitted to the surface points that rays through its picture box hit: this many rays a side.
PART_BOX_RAYS = 6


def _part_points(context: bpy.types.Context, metadata: dict, sources: list[bpy.types.Object],
                 rect: tuple[float, float, float, float], obj: bpy.types.Object) -> list[tuple[float, float, float]]:
    """Where rays through ``rect`` (normalized picture coordinates) hit ``obj``, in its local space: the frozen
    evidence camera for an isolated capture, else the current view."""
    depsgraph = context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    inverse = obj.matrix_world.inverted_safe()
    isolated = metadata.get("discovery", {}).get("mode") == "isolated"
    region = view = None
    if not isolated:
        region, _space, view = _viewport(context)
    x0, y0, x1, y1 = rect
    points = []
    steps = PART_BOX_RAYS
    for row in range(steps):
        for column in range(steps):
            u = x0 + (x1 - x0) * (column + .5) / steps
            v = y0 + (y1 - y0) * (row + .5) / steps
            if isolated:
                origin, direction = frozen_projection_ray(metadata["view"], (u, v))
            else:
                pixel = (u * region.width, (1. - v) * region.height)
                origin = region_2d_to_origin_3d(region, view, pixel)
                direction = region_2d_to_vector_3d(region, view, pixel)
            local_direction = inverse.to_3x3() @ direction
            if local_direction.length_squared < 1e-20:
                continue
            hit, local, _normal, _polygon = evaluated.ray_cast(inverse @ origin, local_direction.normalized())
            if hit:
                points.append((float(local.x), float(local.y), float(local.z)))
    return points


def part_box(context: bpy.types.Context, metadata: dict, rect: tuple[float, float, float, float] | None) -> dict:
    """The 3D box of a discovered model part, in its object's local space ({"center", "half"}), or {} when the
    rays found too little of the object (a board, an appearance without a surface, a part seen edge-on)."""
    rect = normalize_rect(rect)
    if (rect is None or metadata.get("source_kind") != "model" or metadata.get("kind") not in {"surface", "region"}
            or not metadata.get("source_object_id")):
        return {}
    objects = IDENTITIES.ensure(bpy.data.objects, OBJECT_ID_PROP)
    obj = objects.get(metadata["source_object_id"])
    if obj is None or obj.type != "MESH" or is_point_cloud(obj):
        return {}
    sources = [obj]
    try:
        points = _part_points(context, metadata, sources, rect, obj)
    except (SceneReferenceError, ReferenceError, RuntimeError, ValueError, KeyError, TypeError):
        return {}
    fitted = fit_box(points)
    if fitted is None:
        return {}
    return {"center": fitted[0], "half": fitted[1]}


def adopt_discovery_candidate(context: bpy.types.Context, metadata: dict, point: tuple[float, float],
                              rect: tuple[float, float, float, float] | None = None) -> dict:
    """Create a true anchor only after validating source, frame, view and depth."""
    _main_thread()
    point = normalize_point(point)
    rect = normalize_rect(rect)
    if point is None:
        raise SceneReferenceError("The discovered focus has no valid image position")
    # Source validity failures must not become apparently usable 2D results.
    # In particular, late network callbacks cannot recreate deleted sources.
    discovery = metadata.get("discovery", {})
    if metadata.get("source_file_id") != document_id(create=False):
        raise SceneReferenceError("This discovered focus belongs to another Blender file")
    if metadata.get("source_scene_id") != identity(context.scene, SCENE_ID_PROP):
        raise SceneReferenceError("The discovery source space changed")
    objects = IDENTITIES.ensure(bpy.data.objects, OBJECT_ID_PROP)
    source_objects = []
    for key, revision in discovery.get("sources", {}).items():
        obj = objects.get(key)
        if (obj is None or context.scene.objects.get(obj.name) is not obj
                or not _revision_matches(context, obj, revision)):
            raise SceneReferenceError("The discovery source changed before adoption")
        source_objects.append(obj)
    if not source_objects:
        raise SceneReferenceError("The discovery source is no longer available")
    if discovery.get("mode") == "board":
        obj = source_objects[0]
        evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
        material, _slot = _material_for(evaluated, 0)
        node = _image_node(material)
        if identity(node.image.original, IMAGE_ID_PROP) != metadata.get("image_id"):
            raise SceneReferenceError("The source image changed; pick the local reference again")
        if metadata.get("source_path") and _file_revision(metadata["source_path"]) != metadata.get("source_file_revision"):
            raise SceneReferenceError("The source file changed; pick the local reference again")
        if metadata.get("source_kind") == "video" and bpy.path.abspath(find_video_path(obj) or "") != metadata.get("source_path"):
            raise SceneReferenceError("The source video changed; pick the local reference again")
    try:
        if discovery.get("mode") == "board":
            obj = source_objects[0]
            evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
            material, _slot = _material_for(evaluated, 0)
            node = _image_node(material)
            local = board_image_position(evaluated.data, evaluated, point)
            # The point may lie on any UV triangle, not necessarily polygon 0.
            triangle, weights = next((_surface_triangle(evaluated.data, polygon.index, local)
                                      for polygon in evaluated.data.polygons
                                      if _contains(evaluated.data, polygon.index, local)), (None, None))
            if triangle is None:
                raise SceneReferenceError("The discovered board point has no surface")
            value = deepcopy(metadata)
            world = obj.matrix_world @ local
            value.update(id=str(uuid4()), point=list(point), local_position=list(local),
                         anchor=dict(local_position=list(local), world_position=list(world),
                                     triangle_vertices=list(triangle.vertices), triangle_loops=list(triangle.loops),
                                     barycentric=list(weights), polygon_index=triangle.polygon_index, image_point=list(point)))
            if rect:
                value["kind"], value["rect"] = "region", list(rect)
            return value
        if discovery.get("mode") == "isolated":
            value = _isolated_surface(context, metadata, source_objects, point)
            if rect:
                # This remains approximate visual evidence, never a mesh mask.
                value["rect"] = list(rect)
                if box := part_box(context, value, rect):
                    value["part_box"] = box
            return value
        region, _space, view = _viewport(context)
        saved_view = metadata.get("view", {})
        matrices = [saved_view.get(name, ()) for name in ("view_matrix", "projection_matrix")]
        if (any(len(matrix) != 4 or any(len(row) != 4 for row in matrix) for matrix in matrices)
                or saved_view.get("viewport_size") != [region.width, region.height]
                or saved_view.get("frame") != context.scene.frame_current
                or any(abs(float(a) - float(b)) > 1e-6 for name, matrix in
                       (("view_matrix", view.view_matrix), ("projection_matrix", view.window_matrix))
                       for saved_row, row in zip(saved_view.get(name, ()), matrix) for a, b in zip(saved_row, row))):
            raise SceneReferenceError("Restore the discovery view before adopting a surface focus")
        picked = pick_scene_reference(context, (point[0] * region.width, (1. - point[1]) * region.height))
        if picked.video_preview_path:
            release_video_preview(picked.video_preview_path)
        if picked.local_reference.get("source_object_id") not in discovery.get("sources", {}):
            raise SceneReferenceError("The discovered point is occluded or outside the selected model")
        if rect:
            # Conservative footprint validation. A visual box spanning a hole,
            # another model or an occluder stays a 2D appearance suggestion.
            x0, y0, x1, y1 = rect
            dx, dy = (x1 - x0) * .05, (y1 - y0) * .05
            for u, v in ((x0 + dx, y0 + dy), (x1 - dx, y0 + dy),
                         (x1 - dx, y1 - dy), (x0 + dx, y1 - dy)):
                corner = pick_scene_reference(context, (u * region.width, (1. - v) * region.height))
                if corner.video_preview_path:
                    release_video_preview(corner.video_preview_path)
                if corner.local_reference.get("source_object_id") != picked.local_reference.get("source_object_id"):
                    raise SceneReferenceError("The discovered range spans different surfaces")
        value = deepcopy(picked.local_reference)
        # Approximate model boxes stay visual evidence, never mesh regions.
        if rect:
            value["rect"] = list(rect)
            if box := part_box(context, dict(value, discovery=discovery, view=metadata.get("view", {})), rect):
                value["part_box"] = box
        for key in ("source_snapshot_path", "preview_path", "context_path", "evidence_path", "crop_path"):
            if metadata.get(key):
                value[key] = metadata[key]
        value["discovery"] = deepcopy(discovery)
        return value
    except (SceneReferenceError, ReferenceError, RuntimeError, ValueError, KeyError, TypeError) as error:
        if metadata.get("source_kind") in {"image", "video"}:
            # Keep the frozen frame's 2D coordinates, without a wrong scene pin.
            value = _appearance(metadata, point, rect, str(error))
            value["source_kind"] = metadata["source_kind"]
            return value
        return _appearance(metadata, point, rect, str(error))


def _contains(mesh: bpy.types.Mesh, polygon: int, point: Vector) -> bool:
    try:
        _surface_triangle(mesh, polygon, point)
        return True
    except SceneReferenceError:
        return False
