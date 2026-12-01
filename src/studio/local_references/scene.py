"""Explicit main-thread surface picks and bounded, frozen viewport evidence.

These functions run in main-thread modal/TIMER actions, never draw callbacks. A surface anchor uses
evaluated triangle barycentrics; file, object, topology and material identities
are checked before navigation. Neither capture nor focus imports a model.
"""
from __future__ import annotations

from array import array
from copy import deepcopy
from dataclasses import dataclass
import hashlib
from math import isfinite
from pathlib import Path
from threading import current_thread, main_thread
from uuid import uuid4

import bpy
import gpu
import numpy as np
import OpenImageIO as oiio
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
from mathutils import Matrix, Vector

from ...utils import save_image_to_temp_folder
from ...utils.asset_transfer import _video_frame_index, _video_frame_time
from ...utils.asset_video_preview import release_video_preview, request_video_preview, retain_video_preview, video_preview_ready
from ...utils.canvas_type import CANVAS_TYPE_IMAGE, CANVAS_TYPE_VIDEO, CANVAS_TYPE_WHITEBOARD, find_video_path, get_canvas_type
from ...utils.model_reference_render import _reference_render_slot
from ...utils.point_pick import PointHit, nearer_than_ray, pick_point
from ...utils.render import BlenderRenderHelper, with_scene_render_output_settings
from ..gui.scene_video_player import ScenePlaneVideoPlayer
from ..spaces.identity import IDENTITIES, MATERIAL_ID_PROP, OBJECT_ID_PROP, SCENE_ID_PROP, identity
from ..spaces.provenance import capture_source_locations
from ..spaces.store import document_id
from .cloud_points import is_point_cloud, point_anchor, point_signature
from .imaging import _write_image
from .models import normalize_point


Point = tuple[float, float]
Point3 = tuple[float, float, float]
IMAGE_ID_PROP = "bas_local_reference_image_uuid"
MESH_ID_PROP = "bas_local_reference_mesh_uuid"
_BOARD_TYPES = frozenset({CANVAS_TYPE_IMAGE, CANVAS_TYPE_VIDEO, CANVAS_TYPE_WHITEBOARD})
_CAPTURE_MAX_SIZE = 1600
_CLEAN_CAPTURE_DEPTH = 0


def is_clean_capture_active() -> bool:
    """Custom UI handlers must not render into a frozen source viewport."""
    return _CLEAN_CAPTURE_DEPTH > 0


class SceneReferenceError(ValueError):
    """A source cannot safely be used as the selected local reference."""


@dataclass(frozen=True)
class ScenePick:
    local_reference: dict
    image_path: str
    image_point: Point | None
    world_position: Point3
    viewport_point: Point
    video_preview_path: str = ""


@dataclass(frozen=True)
class SceneCapture:
    image_path: str
    metadata: dict
    image_point: Point


def _main_thread() -> None:
    if current_thread() is not main_thread():
        raise RuntimeError("Local references must run on Blender's main thread")


def _viewport(context: bpy.types.Context) -> tuple[bpy.types.Region, bpy.types.SpaceView3D, bpy.types.RegionView3D]:
    region, space = context.region, context.space_data
    if region is None or region.type != "WINDOW" or space is None or space.type != "VIEW_3D":
        raise SceneReferenceError("Local reference picking requires a 3D viewport")
    view = context.region_data or space.region_3d
    if view is None or not region.width or not region.height:
        raise SceneReferenceError("Local reference picking requires a 3D viewport")
    return region, space, view


def _matrix_rows(matrix: Matrix) -> list[list[float]]:
    return [[float(value) for value in row] for row in matrix]


def topology_signature(mesh: bpy.types.Mesh) -> str:
    """Hash connectivity, not vertex coordinates: deformation retains anchors."""
    digest = hashlib.sha256()
    digest.update(f"{len(mesh.vertices)}:{len(mesh.loops)}:{len(mesh.polygons)}".encode("ascii"))
    values = array("i", [0]) * len(mesh.loops)
    mesh.loops.foreach_get("vertex_index", values)
    digest.update(values.tobytes())
    values = array("i", [0]) * len(mesh.polygons)
    mesh.polygons.foreach_get("loop_total", values)
    digest.update(values.tobytes())
    return digest.hexdigest()


def barycentric_weights(point: Point3, a: Point3, b: Point3, c: Point3) -> Point3:
    """Return weights for a nondegenerate triangle, independent of Blender."""
    ab = tuple(b[i] - a[i] for i in range(3))
    ac = tuple(c[i] - a[i] for i in range(3))
    ap = tuple(point[i] - a[i] for i in range(3))
    aa = sum(value * value for value in ab)
    cc = sum(value * value for value in ac)
    cross = sum(ab[i] * ac[i] for i in range(3))
    pab = sum(ap[i] * ab[i] for i in range(3))
    pac = sum(ap[i] * ac[i] for i in range(3))
    denominator = aa * cc - cross * cross
    if abs(denominator) <= max(aa * cc, 1e-30) * 1e-12:
        raise SceneReferenceError("The selected surface triangle is degenerate")
    v, w = (cc * pab - cross * pac) / denominator, (aa * pac - cross * pab) / denominator
    return 1.0 - v - w, v, w


def _surface_triangle(mesh: bpy.types.Mesh, polygon_index: int, point: Vector) -> tuple[bpy.types.MeshLoopTriangle, Point3]:
    mesh.calc_loop_triangles()
    for triangle in mesh.loop_triangles:
        if triangle.polygon_index != polygon_index:
            continue
        coordinates = tuple(tuple(mesh.vertices[index].co) for index in triangle.vertices)
        try:
            weights = barycentric_weights(tuple(point), *coordinates)
        except SceneReferenceError:
            continue
        if min(weights) >= -1e-4 and max(weights) <= 1.0001:
            bounded = tuple(max(0.0, min(1.0, value)) for value in weights)
            total = sum(bounded)
            return triangle, tuple(value / total for value in bounded)
    raise SceneReferenceError("The selected surface could not be resolved")


def interpolate_uv(uvs: tuple[Point, Point, Point], weights: Point3) -> Point:
    """Map arbitrary/flipped UV triangles to normalized top-left image space."""
    u = sum(uvs[index][0] * weights[index] for index in range(3))
    v = sum(uvs[index][1] * weights[index] for index in range(3))
    if not isfinite(u) or not isfinite(v) or min(u, v) < -1e-5 or max(u, v) > 1.00001:
        raise SceneReferenceError("The selected board point is outside its image")
    return min(1.0, max(0.0, u)), min(1.0, max(0.0, 1.0 - v))


def _material_for(evaluated: bpy.types.Object, polygon_index: int) -> tuple[bpy.types.Material | None, int]:
    slot = int(evaluated.data.polygons[polygon_index].material_index)
    return (evaluated.material_slots[slot].material if slot < len(evaluated.material_slots) else None), slot


def _image_node(material: bpy.types.Material | None) -> bpy.types.ShaderNodeTexImage:
    if material is None or material.node_tree is None:
        raise SceneReferenceError("The selected board has no image texture")
    nodes = [node for node in material.node_tree.nodes if node.type == "TEX_IMAGE" and node.image is not None]
    if len(nodes) != 1:
        raise SceneReferenceError("The selected board image is ambiguous")
    node = nodes[0]
    if node.projection != "FLAT":
        raise SceneReferenceError("This board uses an unsupported image projection")
    return node


def _board_uv(mesh: bpy.types.Mesh, loops: tuple[int, int, int], weights: Point3,
              node: bpy.types.ShaderNodeTexImage) -> Point:
    vector_input = node.inputs.get("Vector")
    layer = next((candidate for candidate in mesh.uv_layers if candidate.active_render), mesh.uv_layers.active)
    if vector_input is not None and vector_input.is_linked:
        link = vector_input.links[0]
        if link.from_node.type == "UVMAP":
            if link.from_node.uv_map:
                layer = mesh.uv_layers.get(link.from_node.uv_map)
        elif link.from_node.type != "TEX_COORD" or link.from_socket.name != "UV":
            raise SceneReferenceError("This board uses an unsupported texture mapping")
    if layer is None:
        raise SceneReferenceError("The selected board has no UV map")
    return interpolate_uv(tuple(tuple(layer.data[index].uv) for index in loops), weights)


def _file_revision(path: str) -> dict:
    try:
        stat = Path(path).stat()
        return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    except OSError:
        return {}


def board_image_position(mesh: bpy.types.Mesh, evaluated: bpy.types.Object,
                         point: Point, *, preferred_polygon: int = -1) -> Vector:
    """Invert the rendered UV map without assuming a rectangular board."""
    mesh.calc_loop_triangles()
    matches: list[tuple[int, Vector]] = []
    for triangle in mesh.loop_triangles:
        material, _slot = _material_for(evaluated, triangle.polygon_index)
        node = _image_node(material)
        uvs = [_board_uv(mesh, tuple(triangle.loops), weights, node)
               for weights in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))]
        try:
            weights = barycentric_weights((*point, 0.), *((*uv, 0.) for uv in uvs))
        except SceneReferenceError:
            continue
        if min(weights) < -1e-5 or max(weights) > 1.00001:
            continue
        local = sum((mesh.vertices[index].co * weight for index, weight in zip(triangle.vertices, weights)), Vector())
        matches.append((triangle.polygon_index, local))
    preferred = [position for polygon, position in matches if polygon == preferred_polygon]
    candidates = preferred or [position for _polygon, position in matches]
    if not candidates:
        raise SceneReferenceError("The saved image point is outside the current UV map")
    if any((position - candidates[0]).length > 1e-5 for position in candidates[1:]):
        raise SceneReferenceError("The image point has multiple surface locations")
    return candidates[0]


def _has_image_orientation(path: str) -> bool:
    """Blender boards display raw pixels; generic image previews apply EXIF."""
    header = oiio.ImageInput.open(path)
    if header is None:
        raise SceneReferenceError("The source image could not be captured")
    try:
        return header.spec().get_int_attribute("Orientation", 1) != 1
    finally:
        header.close()


def material_details(material: bpy.types.Material, slot: int) -> dict:
    """Actual bounded shader metadata; linked inputs are never called constants."""
    IDENTITIES.ensure(bpy.data.materials, MATERIAL_ID_PROP)
    details = {"material_id": identity(material, MATERIAL_ID_PROP), "name": material.name,
               "slot_index": slot, "diffuse_color": list(material.diffuse_color),
               "metallic": float(material.metallic), "roughness": float(material.roughness),
               "principled": [], "visual_appearance_is_material": False, "nodes": []}
    tree = material.node_tree
    if tree is None:
        return details
    names = {"Base Color", "Metallic", "Roughness", "IOR", "Alpha", "Emission Color",
             "Emission Strength", "Transmission Weight", "Coat Weight", "Subsurface Weight"}
    details["node_count"] = len(tree.nodes)
    for node in tuple(tree.nodes)[:64]:
        details["nodes"].append({"type": node.bl_idname, "name": node.name[:128], "label": node.label[:128]})
        if node.type != "BSDF_PRINCIPLED" or len(details["principled"]) >= 4:
            continue
        inputs = {}
        for socket in node.inputs:
            if socket.name not in names:
                continue
            if socket.is_linked:
                inputs[socket.name] = {"linked": True}
            elif socket.type in {"RGBA", "VECTOR"}:
                inputs[socket.name] = list(socket.default_value)
            elif socket.type in {"VALUE", "INT", "BOOLEAN"}:
                inputs[socket.name] = socket.default_value
        details["principled"].append({"node": node.name[:128], "inputs": inputs})
    return details


def _cloud_scene_pick(context: bpy.types.Context, point: PointHit, region: bpy.types.Region,
                      view: bpy.types.RegionView3D, region_xy: Point, *, material: bool) -> ScenePick:
    """A local reference on a point cloud follows the picked point (``cloud_points``)."""
    if material:
        raise SceneReferenceError("Point clouds have no material to sample")
    obj = point.obj.original
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
    if not 0 <= point.index < len(evaluated.data.points):
        raise SceneReferenceError("The evaluated surface could not be resolved")
    anchor = point_anchor(obj, evaluated, point.index)
    sources = capture_source_locations(context, (obj,), create=True)
    if not sources or not identity(obj, OBJECT_ID_PROP):
        raise SceneReferenceError("The selected source cannot store a stable identity")
    location = sources[0]
    IDENTITIES.ensure(bpy.data.pointclouds, MESH_ID_PROP)
    data_id = identity(obj.data, MESH_ID_PROP)
    if not data_id:
        raise SceneReferenceError("The selected source cannot store a stable identity")
    x, y = region_xy
    viewport_point = (float(x) / region.width, 1.0 - float(y) / region.height)
    signature = point_signature(evaluated.data)
    view_meta = {"view_matrix": _matrix_rows(view.view_matrix), "projection_matrix": _matrix_rows(view.window_matrix),
                 "viewport_size": [region.width, region.height], "point": list(viewport_point),
                 "frame": context.scene.frame_current, "view_layer": context.view_layer.name,
                 "state": location.get("view", {})}
    object_id = identity(obj, OBJECT_ID_PROP)
    flat = {"version": 1, "id": str(uuid4()), "kind": "surface", "source_kind": "model", "source_path": "",
            "source_asset_id": "scene:" + object_id, "source_object": obj.name, "source_object_id": object_id,
            "source_mesh_id": data_id, "source_scene_id": location["scene_id"],
            "source_file_id": location["document_id"], "source_revision": signature, "mesh_signature": signature,
            "point": list(viewport_point), "local_position": anchor["local_position"],
            "normal": anchor["local_normal"], "face_index": -1, "anchor": anchor, "view": view_meta,
            "source_locations": sources}
    return ScenePick(flat, "", None, tuple(anchor["world_position"]), viewport_point, "")


def pick_scene_reference(context: bpy.types.Context, region_xy: Point, *, material: bool = False) -> ScenePick:
    """Pick a visible mesh surface or point cloud point; x/y are native region pixels, bottom-left."""
    _main_thread()
    region, space, view = _viewport(context)
    x, y = region_xy
    if not (0 <= x < region.width and 0 <= y < region.height):
        raise SceneReferenceError("The selected point is outside the viewport")
    depsgraph = context.evaluated_depsgraph_get()
    origin = region_2d_to_origin_3d(region, view, region_xy)
    direction = region_2d_to_vector_3d(region, view, region_xy)
    hit, location, _normal, _index, obj, world_matrix = context.scene.ray_cast(depsgraph, origin, direction)
    # The scene ray never hits point clouds; a cloud point in front of its hit is the pick.
    point = pick_point(context, region, view, (float(x), float(y)))
    if nearer_than_ray(point, hit, location if hit else None, origin, direction):
        return _cloud_scene_pick(context, point, region, view, region_xy, material=material)
    if not hit or obj is None:
        raise SceneReferenceError("No visible model or board at this point")
    obj = obj.original
    if obj.type != "MESH":
        raise SceneReferenceError("Local surface references currently require a mesh")
    # An instance's matrix does not identify its owning instance. Refuse it
    # rather than silently navigate to the source object's unrelated location.
    if any(abs(world_matrix[row][col] - obj.matrix_world[row][col]) > 1e-5 for row in range(4) for col in range(4)):
        raise SceneReferenceError("Make this instance real before creating a surface reference")
    evaluated = obj.evaluated_get(depsgraph)
    inverse = world_matrix.inverted_safe()
    local_direction = inverse.to_3x3() @ direction
    if local_direction.length_squared < 1e-20:
        raise SceneReferenceError("The selected object's transform is degenerate")
    local_direction.normalize()
    hit, local, normal, polygon_index = evaluated.ray_cast(inverse @ origin, local_direction)
    mesh = evaluated.data
    if not hit or not 0 <= polygon_index < len(mesh.polygons):
        raise SceneReferenceError("The evaluated surface could not be resolved")
    triangle, weights = _surface_triangle(mesh, polygon_index, local)
    sources = capture_source_locations(context, (obj,), create=True)
    if not sources or not identity(obj, OBJECT_ID_PROP):
        raise SceneReferenceError("The selected source cannot store a stable identity")
    location = sources[0]
    IDENTITIES.ensure(bpy.data.meshes, MESH_ID_PROP)
    mesh_id = identity(obj.data, MESH_ID_PROP)
    if not mesh_id:
        raise SceneReferenceError("The selected source cannot store a stable identity")
    world = world_matrix @ local
    viewport_point = (float(x) / region.width, 1.0 - float(y) / region.height)
    kind = get_canvas_type(obj)
    source = {"document_id": location["document_id"], "scene_id": location["scene_id"],
              "object_id": identity(obj, OBJECT_ID_PROP), "object_name": obj.name,
              "mesh_signature": topology_signature(mesh), "source_path": ""}
    metadata = {"schema_version": 1, "kind": "material" if material else "model_surface",
                "source": source, "source_locations": sources,
                "anchor": {"local_position": list(local), "local_normal": list(normal),
                           "world_position": list(world), "polygon_index": polygon_index,
                           "triangle_vertices": list(triangle.vertices), "triangle_loops": list(triangle.loops),
                           "barycentric": list(weights)},
                "view": {"view_matrix": _matrix_rows(view.view_matrix),
                         "projection_matrix": _matrix_rows(view.window_matrix),
                         "viewport_size": [region.width, region.height], "point": list(viewport_point),
                         "frame": context.scene.frame_current, "view_layer": context.view_layer.name,
                         "state": location.get("view", {})}}
    image_path, image_point, preview = "", None, ""
    selected_material, slot = _material_for(evaluated, polygon_index)
    if material and selected_material is None:
        raise SceneReferenceError("The selected surface has no material")
    # A normal model pick already knows the actual face material. Freeze it
    # alongside the surface so switching to that material later needs no
    # second pick or visual-model guess. Missing materials do not block a
    # surface reference; boards retain their image/video sampling semantics.
    if selected_material is not None and (material or kind not in _BOARD_TYPES):
        details = material_details(selected_material.original, slot)
        if material and not details["material_id"]:
            raise SceneReferenceError("The selected material cannot store a stable identity")
        if details["material_id"]:
            metadata["material"] = details
            source.update(material_id=details["material_id"], material_slot=slot)
    if not material and kind in _BOARD_TYPES:
        node = _image_node(selected_material)
        image_point = _board_uv(mesh, tuple(triangle.loops), weights, node)
        metadata["anchor"]["image_point"] = list(image_point)
        source["image_name"] = node.image.name
        if kind == CANVAS_TYPE_VIDEO:
            metadata["kind"] = "video_frame"
            image_path = bpy.path.abspath(find_video_path(obj) or "")
            if not image_path or not Path(image_path).is_file():
                raise SceneReferenceError("The source video is unavailable")
            frame_index, timestamp = _video_frame_index(context, obj), _video_frame_time(obj)
            player = ScenePlaneVideoPlayer._instance
            if player is not None:
                cached_state = player._states.get(obj.as_pointer())
                revision = _file_revision(image_path)
                expected = f"{image_path}|{revision.get('size')}|{revision.get('mtime_ns')}"
                if cached_state is not None and (cached_state.path != image_path or cached_state.source != expected):
                    raise SceneReferenceError("The source video changed; pick the local reference again")
            frame = player.capture_displayed_frame(obj) if player is not None else None
            timestamp = float(frame.pts) if frame is not None else timestamp
            preview = request_video_preview(image_path, timestamp=timestamp, frame_index=frame_index, frame=frame)
            metadata["video"] = {"timestamp": timestamp, "frame_index": frame_index}
        else:
            metadata["kind"] = "image_region"
            IDENTITIES.ensure(bpy.data.images, IMAGE_ID_PROP)
            source["image_id"] = identity(node.image.original, IMAGE_ID_PROP)
            image_path = bpy.path.abspath(node.image.filepath_raw) if node.image.filepath_raw else ""
            if node.image.is_dirty or node.image.packed_file is not None or not Path(image_path).is_file():
                image_path = ""
        source["source_path"] = image_path
        source["file_revision"] = _file_revision(image_path) if image_path else {}
    kind_name = {"image_region": "point", "video_frame": "point", "model_surface": "surface", "material": "material"}[metadata["kind"]]
    flat = {"version": 1, "id": str(uuid4()), "kind": kind_name,
            "source_kind": "video" if metadata["kind"] == "video_frame" else "image" if metadata["kind"] == "image_region" else "model",
            "source_path": source["source_path"], "source_asset_id": "scene:" + source["object_id"],
            "source_object": obj.name, "source_object_id": source["object_id"],
            "source_mesh_id": mesh_id,
            "source_scene_id": source["scene_id"], "source_file_id": source["document_id"],
            "source_revision": source["mesh_signature"], "mesh_signature": source["mesh_signature"],
            "point": list(image_point or viewport_point), "local_position": list(local),
            "normal": list(normal), "face_index": polygon_index,
            "anchor": metadata["anchor"], "view": metadata["view"], "source_locations": sources}
    if "file_revision" in source:
        flat["source_file_revision"] = source["file_revision"]
    if "image_id" in source:
        flat["image_id"] = source["image_id"]
    if "material" in metadata:
        details = metadata["material"]
        flat.update(material_id=details["material_id"], material_name=details["name"],
                    material_slot=slot, material_details=details)
    if "video" in metadata:
        flat.update(video_time=metadata["video"]["timestamp"], video_frame=metadata["video"]["frame_index"])
    return ScenePick(flat, image_path, image_point, tuple(world), viewport_point, preview)


def _resolve_source(context: bpy.types.Context, metadata: dict, *, allow_uv_remap: bool = False,
                    source_object: bpy.types.Object | None = None, file_id: str = "",
                    topology_cache: dict[tuple, str] | None = None,
                    topology_revision: tuple = ()) -> tuple[bpy.types.Scene, bpy.types.Object, bpy.types.Mesh]:
    source = metadata
    if source.get("source_file_id") != (file_id or document_id(create=False)):
        raise SceneReferenceError("This local reference belongs to another Blender file")
    if source_object is None:
        scenes = IDENTITIES.ensure(bpy.data.scenes, SCENE_ID_PROP)
        objects = IDENTITIES.ensure(bpy.data.objects, OBJECT_ID_PROP)
        scene, obj = scenes.get(source.get("source_scene_id", "")), objects.get(source.get("source_object_id", ""))
    else:
        scene, obj = context.scene, source_object
        if (identity(scene, SCENE_ID_PROP) != source.get("source_scene_id")
                or identity(obj, OBJECT_ID_PROP) != source.get("source_object_id")):
            raise SceneReferenceError("The local reference source is no longer available")
    if scene is None or obj is None or scene.objects.get(obj.name) is not obj:
        raise SceneReferenceError("The local reference source is no longer available")
    cloud = is_point_cloud(obj)
    if obj.type != "MESH" and not cloud:
        raise SceneReferenceError("The local reference source is no longer a mesh")
    if source_object is None:
        IDENTITIES.ensure(bpy.data.pointclouds if cloud else bpy.data.meshes, MESH_ID_PROP)
    mesh_id = source.get("source_mesh_id", "")
    if mesh_id and identity(obj.data, MESH_ID_PROP) != mesh_id:
        raise SceneReferenceError("The source mesh changed; pick the local reference again")
    if cloud:
        return _resolve_cloud_source(context, metadata, scene, obj)
    # Resolve in its scene, without navigating until every check has passed.
    layer_name = metadata.get("view", {}).get("view_layer", "")
    layer = scene.view_layers.get(layer_name) if layer_name else scene.view_layers[0]
    if layer is None:
        raise SceneReferenceError("The source view layer is no longer available")
    with context.temp_override(scene=scene, view_layer=layer):
        evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
        mesh = evaluated.data
        topology_key = (topology_revision, layer.name) if topology_revision else (mesh.as_pointer(), layer.name)
        signature = topology_cache.get(topology_key) if topology_cache is not None else None
        if signature is None:
            signature = topology_signature(mesh)
            if topology_cache is not None:
                topology_cache[topology_key] = signature
        if signature != source.get("mesh_signature"):
            raise SceneReferenceError("The source topology changed; pick the local reference again")
        anchor = metadata.get("anchor", {})
        polygon = anchor.get("polygon_index", -1)
        if not isinstance(polygon, int) or not 0 <= polygon < len(mesh.polygons):
            raise SceneReferenceError("The saved local surface is invalid")
        selected_material, slot = _material_for(evaluated, polygon)
        if metadata.get("kind") == "material":
            if source_object is None:
                IDENTITIES.ensure(bpy.data.materials, MATERIAL_ID_PROP)
            if (selected_material is None or slot != source.get("material_slot")
                    or identity(selected_material.original, MATERIAL_ID_PROP) != source.get("material_id")):
                raise SceneReferenceError("The source material changed; pick the local reference again")
        if metadata.get("source_kind") == "image":
            if source_object is None:
                IDENTITIES.ensure(bpy.data.images, IMAGE_ID_PROP)
            node = _image_node(selected_material)
            if identity(node.image.original, IMAGE_ID_PROP) != source.get("image_id"):
                raise SceneReferenceError("The source image changed; pick the local reference again")
            saved_path = source.get("source_path", "")
            if saved_path and (node.image.is_dirty or bpy.path.abspath(node.image.filepath_raw) != saved_path):
                raise SceneReferenceError("The source image changed; pick the local reference again")
        if metadata.get("source_kind") in {"image", "video"} and not allow_uv_remap:
            node = _image_node(selected_material)
            loops, weights = anchor.get("triangle_loops", ()), anchor.get("barycentric", ())
            if len(loops) != 3 or len(weights) != 3 or any(index not in mesh.polygons[polygon].loop_indices for index in loops):
                raise SceneReferenceError("The saved local surface is invalid")
            # UV edits can preserve all mesh connectivity while changing which
            # original pixel the spatial marker denotes. Never silently rebind.
            point = _board_uv(mesh, tuple(loops), tuple(weights), node)
            saved_point = anchor.get("image_point", ())
            if len(saved_point) != 2 or any(abs(point[index] - saved_point[index]) > 1e-5 for index in range(2)):
                raise SceneReferenceError("The source image mapping changed; pick the local reference again")
        if metadata.get("source_kind") == "video":
            if bpy.path.abspath(find_video_path(obj) or "") != source.get("source_path"):
                raise SceneReferenceError("The source video changed; pick the local reference again")
        path = source.get("source_path", "")
        if path and source.get("source_file_revision") != _file_revision(path):
            raise SceneReferenceError("The source file changed; pick the local reference again")
        return scene, obj, mesh


def _resolve_cloud_source(context: bpy.types.Context, metadata: dict, scene: bpy.types.Scene,
                          obj: bpy.types.Object) -> tuple[bpy.types.Scene, bpy.types.Object, bpy.types.PointCloud]:
    """A cloud reference resolves while the point count and the saved point still match."""
    if metadata.get("kind") == "material" or metadata.get("source_kind") in {"image", "video"}:
        raise SceneReferenceError("The local reference source is no longer a mesh")
    layer_name = metadata.get("view", {}).get("view_layer", "")
    layer = scene.view_layers.get(layer_name) if layer_name else scene.view_layers[0]
    if layer is None:
        raise SceneReferenceError("The source view layer is no longer available")
    with context.temp_override(scene=scene, view_layer=layer):
        evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
        data = evaluated.data
        if point_signature(data) != metadata.get("mesh_signature"):
            raise SceneReferenceError("The source topology changed; pick the local reference again")
        index = metadata.get("anchor", {}).get("point_index", -1)
        if type(index) is not int or not 0 <= index < len(data.points):
            raise SceneReferenceError("The saved local surface is invalid")
    return scene, obj, data


def cloud_anchor_local(cloud: bpy.types.PointCloud, anchor: dict) -> Vector:
    """The object-space position of a cloud anchor's point in evaluated ``cloud`` data."""
    index = anchor.get("point_index", -1)
    if type(index) is not int or not 0 <= index < len(cloud.points):
        raise SceneReferenceError("The saved local surface is invalid")
    attribute = cloud.attributes.get("position")
    if attribute is None:
        raise SceneReferenceError("The saved local surface is invalid")
    return Vector(attribute.data[index].vector)


def _capture_viewport_opengl(context: bpy.types.Context, pick: ScenePick, output: Path,
                             width: int, height: int) -> str:
    """Keep Blender 5.1's Eevee capture away from its zero-lens path.

    GPUOffScreen.draw_view3d temporarily sets the View3D lens to zero. Eevee
    5.1 recomputes its projection from that lens, unlike 5.2, which
    consumes the supplied projection matrix. The native viewport operator
    passes no view-matrix override, preserving the real lens and materials.
    """
    region, space, current_view = _viewport(context)
    saved_view = pick.local_reference["view"]
    current_matrices = (_matrix_rows(current_view.view_matrix), _matrix_rows(current_view.window_matrix))
    saved_matrices = (saved_view["view_matrix"], saved_view["projection_matrix"])
    if (saved_view["viewport_size"] != [region.width, region.height]
            or any(not isfinite(value) or not isfinite(saved[row][column])
                   or abs(value - saved[row][column]) > 1e-5
                   for current, saved in zip(current_matrices, saved_matrices)
                   for row, values in enumerate(current) for column, value in enumerate(values))):
        raise SceneReferenceError("The source view changed before capture; sample it again")
    busy = bool(bpy.app.is_job_running("RENDER"))
    owner = object()
    if busy or not BlenderRenderHelper.try_begin_rendering(busy, owner):
        raise SceneReferenceError("Another render is in progress")
    render = context.scene.render
    settings = {name: getattr(render, name) for name in (
        "resolution_x", "resolution_y", "resolution_percentage", "pixel_aspect_x", "pixel_aspect_y",
        "film_transparent", "use_border", "use_crop_to_border", "use_multiview", "use_stamp",
    )}
    try:
        # The shared slot guard preserves every user render and reuses one
        # plugin-owned screenshot slot, restoring the user's active slot.
        with _reference_render_slot(), with_scene_render_output_settings(context.scene, str(output)):
            render.resolution_x, render.resolution_y = width, height
            render.resolution_percentage = 100
            render.pixel_aspect_x = render.pixel_aspect_y = 1.0
            render.film_transparent = False
            render.use_border = render.use_crop_to_border = render.use_multiview = render.use_stamp = False
            render.image_settings.color_mode, render.image_settings.color_depth = "RGBA", "8"
            result = bpy.ops.render.opengl("EXEC_DEFAULT", write_still=True, view_context=True)
            if "FINISHED" not in result or not output.is_file():
                raise SceneReferenceError("The source image could not be captured")
        return str(output)
    finally:
        try:
            for name, value in settings.items():
                setattr(render, name, value)
        finally:
            BlenderRenderHelper.end_rendering(owner)


def _capture_viewport(context: bpy.types.Context, pick: ScenePick, directory: Path) -> str:
    global _CLEAN_CAPTURE_DEPTH
    region, space, _view = _viewport(context)
    if bpy.app.background:
        raise SceneReferenceError("Viewport reference capture requires a visible Blender window")
    view = pick.local_reference["view"]
    source_width, source_height = view["viewport_size"]
    scale = min(1.0, _CAPTURE_MAX_SIZE / max(source_width, source_height))
    width, height = max(1, round(source_width * scale)), max(1, round(source_height * scale))
    output = directory / ("viewport-" + uuid4().hex + ".png")
    offscreen = None
    overlays, gizmos = space.overlay.show_overlays, space.show_gizmo
    _CLEAN_CAPTURE_DEPTH += 1
    try:
        space.overlay.show_overlays = False
        space.show_gizmo = False
        if bpy.app.version[:2] == (5, 1) and space.shading.type in {"MATERIAL", "RENDERED"}:
            if _view.view_perspective == "CAMERA":
                raise SceneReferenceError(
                    "Leave camera view before capturing this reference in Blender 5.1")
            return _capture_viewport_opengl(context, pick, output, width, height)
        offscreen = gpu.types.GPUOffScreen(width, height)
        # draw_view3d owns its framebuffer binding. Bind only for readback;
        # the render itself manages that binding internally.
        offscreen.draw_view3d(context.scene, context.view_layer, space, region,
                              Matrix(view["view_matrix"]), Matrix(view["projection_matrix"]),
                              do_color_management=True)
        with offscreen.bind():
            pixels = gpu.state.active_framebuffer_get().read_color(0, 0, width, height, 4, 0, "UBYTE")
            pixels.dimensions = width * height * 4
            data = np.asarray(pixels, dtype=np.uint8).reshape(height, width, 4)
            _write_image(output, np.ascontiguousarray(data[::-1]))
        return str(output)
    finally:
        space.overlay.show_overlays = overlays
        space.show_gizmo = gizmos
        try:
            if offscreen is not None:
                offscreen.free()
        finally:
            _CLEAN_CAPTURE_DEPTH -= 1


def capture_clean_viewport(
    context: bpy.types.Context,
    output_dir: str | Path,
) -> str:
    """Capture the current View3D pixels without overlays, gizmos, or Studio UI."""
    _main_thread()
    region, _space, view = _viewport(context)
    pick = ScenePick(
        local_reference={
            "view": {
                "viewport_size": [region.width, region.height],
                "view_matrix": _matrix_rows(view.view_matrix),
                "projection_matrix": _matrix_rows(view.window_matrix),
            }
        },
        image_path="",
        image_point=None,
        world_position=(0.0, 0.0, 0.0),
        viewport_point=(0.0, 0.0),
    )
    return _capture_viewport(context, pick, Path(output_dir))


def capture_scene_reference(context: bpy.types.Context, pick: ScenePick, output_dir: str | Path) -> SceneCapture:
    """Capture evidence after picking; video callers poll readiness beforehand."""
    _main_thread()
    scene, _obj, _mesh = _resolve_source(context, pick.local_reference)
    if scene is not context.scene:
        raise SceneReferenceError("The source space changed before reference capture")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = deepcopy(pick.local_reference)
    if pick.video_preview_path:
        if not video_preview_ready(pick.video_preview_path):
            raise SceneReferenceError("The selected video frame is still being prepared")
        job = retain_video_preview(pick.video_preview_path)
        if job is not None:
            try:
                metadata["video_time"] = job.timestamp
            finally:
                release_video_preview(pick.video_preview_path)
        return SceneCapture(pick.video_preview_path, metadata, pick.image_point or pick.viewport_point)
    if pick.image_point is not None:
        path = pick.image_path
        if not path or _has_image_orientation(path):
            image_id = metadata.get("image_id", "")
            images = IDENTITIES.ensure(bpy.data.images, IMAGE_ID_PROP)
            image = images.get(image_id)
            if image is None:
                raise SceneReferenceError("The source image is no longer available")
            path = save_image_to_temp_folder(image, str(directory)) or ""
        if not path or not Path(path).is_file():
            raise SceneReferenceError("The source image could not be captured")
        return SceneCapture(path, metadata, pick.image_point)
    if context.scene.frame_current != metadata["view"]["frame"]:
        raise SceneReferenceError("The scene frame changed before reference capture")
    path = _capture_viewport(context, pick, directory)
    metadata["evidence"] = {"kind": "viewport", "overlays": False, "display_transform_applied": True}
    return SceneCapture(path, metadata, pick.viewport_point)


def focus_scene_reference(context: bpy.types.Context, metadata: dict, *, allow_uv_remap: bool = False) -> tuple[bool, str]:
    """Navigate only to the original valid source; never search names as fallback."""
    _main_thread()
    try:
        _region, space, view = _viewport(context)
        scene, obj, mesh = _resolve_source(context, metadata, allow_uv_remap=allow_uv_remap)
        anchor = metadata["anchor"]
        if is_point_cloud(obj):
            position = cloud_anchor_local(mesh, anchor)
        else:
            indices, weights = anchor["triangle_vertices"], anchor["barycentric"]
            if len(indices) != 3 or len(weights) != 3 or any(not isinstance(index, int) or not 0 <= index < len(mesh.vertices) for index in indices):
                raise SceneReferenceError("The saved local surface is invalid")
            position = sum((mesh.vertices[index].co * float(weight) for index, weight in zip(indices, weights)), Vector())
        if allow_uv_remap and metadata.get("source_kind") in {"image", "video"}:
            with context.temp_override(scene=scene):
                evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
                point = normalize_point(metadata.get("point")) or normalize_point(anchor.get("image_point"))
                if point is None:
                    raise SceneReferenceError("The saved image point is invalid")
                position = board_image_position(mesh, evaluated, point,
                                                preferred_polygon=anchor.get("polygon_index", -1))
        world = obj.matrix_world @ position
        if context.window is None:
            raise SceneReferenceError("Local reference navigation requires a visible Blender window")
        video_time = metadata.get("video_time", -1.0)
        seek_video = metadata.get("source_kind") == "video" and isinstance(video_time, (int, float)) and isfinite(video_time) and video_time >= 0
        player = ScenePlaneVideoPlayer._instance
        if seek_video and player is None:
            raise SceneReferenceError("Video playback is unavailable; reopen InfHeartOS before locating this frame")
        layer_name = metadata.get("view", {}).get("view_layer", "")
        layer = scene.view_layers.get(layer_name) if layer_name else scene.view_layers[0]
        if layer is None or layer.objects.get(obj.name) is not obj or not obj.visible_get(view_layer=layer):
            raise SceneReferenceError("The local reference object is hidden from this view layer")
        if context.window.scene is not scene:
            context.window.scene = scene
        if context.window.view_layer is not layer:
            context.window.view_layer = layer
        for selected in tuple(layer.objects):
            if selected.select_get(view_layer=layer):
                selected.select_set(False, view_layer=layer)
        obj.select_set(True, view_layer=layer)
        layer.objects.active = obj
        state = metadata.get("view", {}).get("state", {})
        view.view_perspective = "ORTHO" if state.get("perspective") == "ORTHO" else "PERSP"
        if state.get("rotation"):
            view.view_rotation = state["rotation"]
        if state.get("distance"):
            view.view_distance = max(.001, float(state["distance"]))
        if state.get("lens"):
            space.lens = float(state["lens"])
        view.view_location = world
        if seek_video:
            # Selection transitions cancel pending seeks. Synchronize first so
            # the regular player tick cannot discard this explicit frame pick.
            with context.temp_override(scene=scene, view_layer=layer):
                player.sync_selection(context)
                player.seek(obj, float(video_time), commit=True)
        context.area.tag_redraw()
        return True, ""
    except (SceneReferenceError, KeyError, IndexError, TypeError, ValueError, ReferenceError, RuntimeError) as exc:
        return False, str(exc)
