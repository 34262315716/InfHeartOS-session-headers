from pathlib import Path

import bpy

from ..i18n import _T
from ..studio.core.asset_names import readable_asset_name
from .canvas_type import (
    CANVAS_TYPE_VIDEO,
    VIDEO_DURATION_PROP,
    VIDEO_FPS_PROP,
    VIDEO_HEIGHT_PROP,
    VIDEO_PATH_PROP,
    VIDEO_WIDTH_PROP,
    set_canvas_type,
)
from .image_plane import (
    _ensure_image_plane_material,
    adjust_image_plane,
)
from .material_alpha import ensure_movie_image_datablock
from .mp4_info import get_mp4_info


def _create_plane_mesh_from_dimensions(width_px: int, height_px: int, mesh_name: str) -> bpy.types.Mesh:
    width_px = max(int(width_px), 1)
    height_px = max(int(height_px), 1)
    longest = float(max(width_px, height_px))
    half_w = (width_px / longest) * 0.5
    half_h = (height_px / longest) * 0.5

    mesh = bpy.data.meshes.new(mesh_name)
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
    uv_coords = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    for loop_index, loop in enumerate(mesh.loops):
        uv_layer.data[loop_index].uv = uv_coords[loop.vertex_index]
    return mesh


def _read_video_metadata(
    image: bpy.types.Image,
    video_path: str,
) -> tuple[int, int, float, float]:
    width = max(int(image.size[0]), 0)
    height = max(int(image.size[1]), 0)
    duration = 0.0
    fps = 0.0

    decoder = None
    try:
        from ..studio.video_decoder import FFmpegDecoder

        decoder = FFmpegDecoder(queue_size=1, compute_float=False)
        info = decoder.open(bpy.path.abspath(video_path))
        width = int(info.width) or width
        height = int(info.height) or height
        duration = max(float(info.duration), 0.0)
        fps = max(float(info.fps), 0.0)
    except Exception:
        try:
            info = get_mp4_info(bpy.path.abspath(video_path))
            width = int(info.width) or width
            height = int(info.height) or height
            duration = max(float(info.duration), 0.0)
        except Exception:
            pass
    finally:
        if decoder is not None:
            decoder.close()

    return max(width, 1), max(height, 1), duration, fps


def _store_video_metadata(
    obj: bpy.types.Object,
    width: int,
    height: int,
    duration: float,
    fps: float,
) -> None:
    obj[VIDEO_WIDTH_PROP] = max(int(width), 1)
    obj[VIDEO_HEIGHT_PROP] = max(int(height), 1)
    obj[VIDEO_DURATION_PROP] = max(float(duration), 0.0)
    obj[VIDEO_FPS_PROP] = max(float(fps), 0.0)


def build_video_plane_from_movie(
    context: bpy.types.Context, image: bpy.types.Image, video_path: str, *, display_name: str = "",
) -> bpy.types.Object:
    """由 MOVIE Image 数据块创建视频平面（网格、材质、选中、`adjust_image_plane`）。"""
    image.use_fake_user = True

    width, height, duration, fps = _read_video_metadata(image, video_path)
    mesh = _create_plane_mesh_from_dimensions(width, height, f"{image.name}_video_plane_mesh")
    name = readable_asset_name(display_name) or readable_asset_name(Path(image.name).stem, _T("Video"))
    obj = bpy.data.objects.new(name, mesh)
    obj[VIDEO_PATH_PROP] = bpy.path.abspath(video_path)
    _store_video_metadata(obj, width, height, duration, fps)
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
    set_canvas_type(obj, CANVAS_TYPE_VIDEO)
    return obj


def import_video_as_plane(
    context: bpy.types.Context, video_file_path: str, *, display_name: str = "",
) -> bpy.types.Object | None:
    """导入视频为网格平面，调整原点和旋转，并标记 canvas_type。"""
    image = ensure_movie_image_datablock(video_file_path)
    if image is None:
        return None
    return build_video_plane_from_movie(context, image, video_file_path, display_name=display_name)
