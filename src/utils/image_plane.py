import math
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

from ..i18n import _T
from ..studio.core.asset_names import readable_asset_name
from .canvas_type import CANVAS_TYPE_IMAGE, set_canvas_type
from .material_alpha import (
    apply_renderer_material_settings,
    build_alpha_mix_material_nodes,
    ensure_image_datablock,
)


def _create_plane_mesh_from_image(image: bpy.types.Image) -> bpy.types.Mesh:
    width_px = max(int(image.size[0]), 1)
    height_px = max(int(image.size[1]), 1)
    longest = float(max(width_px, height_px))
    half_w = (width_px / longest) * 0.5
    half_h = (height_px / longest) * 0.5

    mesh = bpy.data.meshes.new(f"{image.name}_plane_mesh")
    vertices = [
        (-half_w, -half_h, 0.0),
        (half_w, -half_h, 0.0),
        (half_w, half_h, 0.0),
        (-half_w, half_h, 0.0),
    ]
    faces = [(0, 1, 2, 3)]
    mesh.from_pydata(vertices, [], faces)
    mesh.update()

    uv_layer = mesh.uv_layers.new(name="UVMap")
    # 对应 face 顶点顺序的 UV，保证整图无拉伸覆盖。
    uv_coords = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    for loop_index, loop in enumerate(mesh.loops):
        uv_layer.data[loop_index].uv = uv_coords[loop.vertex_index]
    return mesh


def _ensure_image_plane_material(
        context: bpy.types.Context,
        image: bpy.types.Image,
) -> bpy.types.Material:
    material_name = f"{image.name}_image_plane"
    material = bpy.data.materials.new(material_name)

    apply_renderer_material_settings(material, context)
    build_alpha_mix_material_nodes(material, image, uv_layer_name="UVMap")
    return material


def build_image_plane_from_image(
    context: bpy.types.Context, image: bpy.types.Image, *, display_name: str = "",
) -> bpy.types.Object:
    """由已有 Image 数据块创建画板平面（网格、材质、选中、`adjust_image_plane`）。"""
    image.use_fake_user = True

    mesh = _create_plane_mesh_from_image(image)
    name = readable_asset_name(display_name) or readable_asset_name(Path(image.name).stem, _T("Image"))
    obj = bpy.data.objects.new(name, mesh)
    collection = context.collection or context.scene.collection
    collection.objects.link(obj)

    material = _ensure_image_plane_material(context, image)
    if len(obj.material_slots) == 0:
        obj.data.materials.append(material)
    else:
        obj.material_slots[0].material = material

    if getattr(context, "selected_objects", None):
        for selected_obj in context.selected_objects:
            selected_obj.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj

    adjust_image_plane(context, obj)
    set_canvas_type(obj, CANVAS_TYPE_IMAGE)
    return obj


def import_image_as_plane(
    context: bpy.types.Context, image_file_path: str, *, display_name: str = "",
) -> bpy.types.Object | None:
    """导入图片为网格平面，调整原点和旋转，并标记 canvas_type。"""
    image = ensure_image_datablock(image_file_path)
    if image is None:
        return None
    return build_image_plane_from_image(context, image, display_name=display_name)


def adjust_image_plane(context, obj: bpy.types.Object):
    """调整导入的图片平面：将原点设置为顶点0-1中点，沿X旋转+90度使图片朝向正面。

    导入后图片是躺平状态(面朝上)，顶点0和顶点1是底边的两个点。
    将原点移到它们的中点后，沿X旋转90度使图片竖立朝向正面。
    """
    mesh = obj.data
    if len(mesh.vertices) < 2:
        return

    v0_local = mesh.vertices[0].co.copy()
    v1_local = mesh.vertices[1].co.copy()
    new_origin_local = (v0_local + v1_local) / 2

    for v in mesh.vertices:
        v.co -= new_origin_local

    new_origin_world = obj.matrix_world @ new_origin_local
    obj.matrix_world.translation = new_origin_world

    obj.rotation_euler.x += math.radians(90)
    bpy.context.view_layer.update()

    with context.temp_override(selected_objects=[obj, ], active_object=obj, object=obj):
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)


# A view-facing board's height as a share of the view distance: a comfortable part of the view at any zoom.
BOARD_VIEW_SHARE = 0.5


def face_board_to_view(obj: bpy.types.Object, view_rotation: Quaternion, view_distance: float,
                       centre: Vector) -> None:
    """Turn an adjusted image plane (upright, facing -Y, origin on its bottom edge) to face the viewer, centred."""
    height = max((vertex.co.z for vertex in obj.data.vertices), default=1.0)
    scale = max(view_distance * BOARD_VIEW_SHARE, 1e-3)
    # Rotating -Y-facing geometry by -90 degrees about X makes it face +Z, the view's own axis toward the viewer.
    rotation = view_rotation.to_matrix() @ Matrix.Rotation(math.radians(-90.0), 3, "X")
    location = Vector(centre) - rotation @ Vector((0.0, 0.0, height * scale * 0.5))
    obj.matrix_world = Matrix.LocRotScale(location, rotation, Vector((scale, scale, scale)))
