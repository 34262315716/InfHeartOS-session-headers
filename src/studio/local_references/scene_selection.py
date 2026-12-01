"""Capture a board's mapping, or the objects a box may select, once while the main-thread press owns them."""
from __future__ import annotations

from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector

from ..spaces.identity import OBJECT_ID_PROP
from .scene import _board_uv, _image_node, _material_for
from .selection_gesture import BoxCandidate, ImagePlaneProjection, continuous_image_plane

# A box started in empty space considers at most this many visible meshes, selected ones first.
BOX_CANDIDATE_LIMIT = 512


def box_candidates(context) -> tuple[BoxCandidate, ...]:
    """Screen rectangles of the visible meshes a box may select, frozen when it starts."""
    region, view = context.region, context.region_data
    selected = set(context.selected_objects)
    meshes = sorted((obj for obj in context.visible_objects if obj.type == "MESH"),
                    key=lambda obj: obj not in selected)[:BOX_CANDIDATE_LIMIT]
    result = []
    for obj in meshes:
        matrix = obj.matrix_world
        points = [location_3d_to_region_2d(region, view, matrix @ Vector(corner)) for corner in obj.bound_box]
        points = [point for point in points if point is not None]
        if not points:
            continue
        left = max(0.0, min(point.x for point in points))
        bottom = max(0.0, min(point.y for point in points))
        right = min(float(region.width), max(point.x for point in points))
        top = min(float(region.height), max(point.y for point in points))
        if right > left and top > bottom:
            result.append(BoxCandidate(obj.name, (left, bottom, right, top), obj in selected))
    return tuple(result)


def frozen_board_projection(context, pick) -> ImagePlaneProjection | None:
    if pick.local_reference.get("source_kind") not in {"image", "video"}:
        return None
    metadata = pick.local_reference
    obj = context.scene.objects.get(metadata.get("source_object", ""))
    if obj is None or obj.get(OBJECT_ID_PROP) != metadata.get("source_object_id"):
        raise ValueError("The local reference source is no longer available")
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
    mesh = evaluated.data
    anchor = metadata["anchor"]
    material, _slot = _material_for(evaluated, anchor["polygon_index"])
    node = _image_node(material)
    image = tuple(_board_uv(mesh, tuple(anchor["triangle_loops"]), weights, node)
                  for weights in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
    # Ordinary imported boards have two triangles. Bound validation of edited
    # boards so a very dense mesh cannot turn pointer-down into a long scan.
    if len(mesh.loop_triangles) > 4096:
        raise ValueError("This board is too complex for box selection; use point sampling")
    samples = []
    invalid_mapping = "This board has a curved surface or discontinuous UVs; use point sampling"
    for triangle in mesh.loop_triangles:
        face_material, _slot = _material_for(evaluated, triangle.polygon_index)
        image_node = _image_node(face_material)
        if image_node.image != node.image:
            raise ValueError(invalid_mapping)
        for index, weights in zip(triangle.vertices, ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))):
            samples.append((tuple(mesh.vertices[index].co), _board_uv(mesh, tuple(triangle.loops), weights, image_node)))
    points = tuple(tuple(mesh.vertices[index].co) for index in anchor["triangle_vertices"])
    if not continuous_image_plane(points, image, samples):
        raise ValueError(invalid_mapping)
    matrix = context.region_data.perspective_matrix @ obj.matrix_world
    width, height = context.region.width, context.region.height
    screen = []
    for index in anchor["triangle_vertices"]:
        coordinate = mesh.vertices[index].co
        clip = matrix @ Vector((*coordinate, 1.0))
        if clip.w <= 1e-8:
            raise ValueError("The selected board is edge-on; adjust the view and try again")
        screen.append(((clip.x / clip.w + 1.0) * width * .5,
                       (clip.y / clip.w + 1.0) * height * .5, float(clip.w)))
    projection = ImagePlaneProjection(tuple(screen), image, tuple(node.image.size))
    projection.image_point((screen[0][0], screen[0][1]))
    return projection
