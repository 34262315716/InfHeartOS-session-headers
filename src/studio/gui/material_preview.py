"""A seamless texture shown on preview shapes inside the model viewport's private scene.

Every shape and every map's material is built once when the texture opens;
switching either only swaps which object is visible and which material its
slot holds, so the viewer reacts at once without reloading 4K images.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import bmesh
import bpy
from mathutils import Vector

from ..seamless.material import build_map_material, build_material

# Preview shapes, in the order the viewer offers them.
SHAPES = ("sphere", "cube", "cylinder", "plane")
# "combined" is the full material; the rest show one map each.
MAPS = ("combined", "base_color", "normal", "occlusion", "roughness", "height")
_SEGMENTS = 64
# Texture tiles across each shape, chosen so a tile covers about the same area everywhere.
_SPHERE_TILES = (2.0, 1.0)
_CYLINDER_TILES = 3.0


@dataclass
class MaterialPreview:
    """The shapes and materials of one texture; only the active shape is visible."""
    objects: dict[str, bpy.types.Object]
    materials: dict[str, bpy.types.Material]
    shape: str = SHAPES[0]
    map: str = MAPS[0]
    corners: list[Vector] = field(default_factory=list)

    @property
    def active(self) -> bpy.types.Object:
        return self.objects[self.shape]

    @property
    def material(self) -> bpy.types.Material:
        return self.materials[self.map]

    def show(self, shape: str, map_name: str) -> None:
        """Make ``shape`` the visible object wearing ``map_name``."""
        if shape != self.shape:
            self.objects[self.shape].hide_viewport = True
            self.objects[shape].hide_viewport = False
            self.shape = shape
        self.map = map_name


def _uv_layer(mesh: bmesh.types.BMesh) -> bmesh.types.BMLayerItem:
    return mesh.loops.layers.uv.verify()


def _planar_uvs(mesh: bmesh.types.BMesh) -> None:
    """Each face projected on its dominant axis, one tile per two units."""
    layer = _uv_layer(mesh)
    for face in mesh.faces:
        axis = max(range(3), key=lambda index: abs(face.normal[index]))
        u_axis, v_axis = [index for index in range(3) if index != axis]
        flip = -1.0 if face.normal[axis] < 0 and axis != 2 else 1.0
        for loop in face.loops:
            co = loop.vert.co
            loop[layer].uv = ((co[u_axis] * flip + 1.0) * 0.5, (co[v_axis] + 1.0) * 0.5)


def _sphere(mesh: bmesh.types.BMesh) -> None:
    # calc_uvs fills an existing layer only; without one every loop keeps (0, 0).
    layer = _uv_layer(mesh)
    bmesh.ops.create_uvsphere(mesh, u_segments=_SEGMENTS, v_segments=_SEGMENTS // 2, radius=1.0, calc_uvs=True)
    for face in mesh.faces:
        face.smooth = True
        for loop in face.loops:
            u, v = loop[layer].uv
            loop[layer].uv = (u * _SPHERE_TILES[0], v * _SPHERE_TILES[1])


def _cylinder(mesh: bmesh.types.BMesh) -> None:
    bmesh.ops.create_cone(mesh, cap_ends=True, cap_tris=False, segments=_SEGMENTS, radius1=1.0, radius2=1.0,
                          depth=2.0)
    mesh.normal_update()
    layer = _uv_layer(mesh)
    for face in mesh.faces:
        if abs(face.normal.z) > 0.5:
            for loop in face.loops:
                loop[layer].uv = ((loop.vert.co.x + 1.0) * 0.5, (loop.vert.co.y + 1.0) * 0.5)
            continue
        face.smooth = True
        centre = face.calc_center_median()
        middle = math.atan2(centre.y, centre.x)
        for loop in face.loops:
            angle = math.atan2(loop.vert.co.y, loop.vert.co.x)
            # Keep the seam face continuous: its corners unwrap next to its centre.
            angle += math.tau * round((middle - angle) / math.tau)
            loop[layer].uv = (angle / math.tau * _CYLINDER_TILES, (loop.vert.co.z + 1.0) * 0.5)


def _cube(mesh: bmesh.types.BMesh) -> None:
    bmesh.ops.create_cube(mesh, size=2.0)
    mesh.normal_update()
    _planar_uvs(mesh)


def _plane(mesh: bmesh.types.BMesh) -> None:
    bmesh.ops.create_grid(mesh, x_segments=1, y_segments=1, size=1.0)
    mesh.normal_update()
    _planar_uvs(mesh)


_BUILDERS = {"sphere": _sphere, "cube": _cube, "cylinder": _cylinder, "plane": _plane}


def _shape_object(scene: bpy.types.Scene, shape: str) -> bpy.types.Object:
    data = bpy.data.meshes.new(f"InfHeart Material {shape}")
    mesh = bmesh.new()
    try:
        _BUILDERS[shape](mesh)
        mesh.to_mesh(data)
    finally:
        mesh.free()
    obj = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(obj)
    return obj


def build_preview(scene: bpy.types.Scene, base_color: str, label: str) -> MaterialPreview:
    """Every shape and map material for the texture at ``base_color``, linked into the preview ``scene``.

    The caller tracks the new data-blocks and frees them with the preview.
    """
    materials = {"combined": build_material(base_color, label, use_uv=True, shared=False)}
    for role in MAPS[1:]:
        materials[role] = build_map_material(base_color, role)
    objects = {shape: _shape_object(scene, shape) for shape in SHAPES}
    for shape, obj in objects.items():
        obj.data.materials.append(materials["combined"])
        obj.hide_viewport = shape != SHAPES[0]
    # Every shape fits the same two-unit box, so switching keeps the camera framing.
    corners = [Vector((x, y, z)) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
    return MaterialPreview(objects=objects, materials=materials, corners=corners)
