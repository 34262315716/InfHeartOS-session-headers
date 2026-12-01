from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
import vtracer
from OpenImageIO import ImageBuf, ImageBufAlgo
from mathutils import Matrix, Vector

from ..logger import logger
from .material_alpha import (
    apply_renderer_material_settings,
    build_alpha_mix_material_nodes,
)


@dataclass
class _CoordSequence:
    knots: np.ndarray
    fill: tuple[float, float, float, float]
    control_points_a: np.ndarray | None = None
    control_points_b: np.ndarray | None = None

    @property
    def is_linear(self) -> bool:
        return self.control_points_a is None


@dataclass
class _ParsedTrace:
    dimensions: tuple[int, int]
    shapes: list[list[_CoordSequence]]


@dataclass(frozen=True)
class AlphaMeshBuildInfo:
    """与 ``alpha_mesh`` 链路的单位缩放一致，供将贴图空间点映射到物体局部坐标。"""

    unit_scale: float
    fit_scale: float
    width: int
    height: int


def image_bottom_center_local(
        Wpx: int,
        Hpx: int,
        unit_scale: float,
        fit_scale: float,
) -> Vector:
    """整张贴图底边中心在 _create_bmesh 所用的居中像素坐标系中的点，再经与 alpha_mesh 相同变换后的局部向量。

    居中坐标：宽沿 +X，顶为 +H/2、底为 -H/2(与 ``.vert.co`` 与 UV 的 v 定义一致)。
    底边中心取 ``(0, -H/2+0.5, 0)`` 的像素行中心近似。``Wpx`` 保留与 ``AlphaMeshBuildInfo`` 一致。
    """
    _ = Wpx
    y_bot = -0.5 * float(Hpx) + 0.5
    p = Vector((0.0, y_bot, 0.0)) * float(unit_scale)
    rot_x_90 = Matrix.Rotation(math.pi / 2.0, 4, "X")
    p = rot_x_90 @ p
    return p * float(fit_scale)


def _convert_hex_color(value: str) -> float:
    srgb = int(value, 16) / 255.0
    return ((srgb + 0.055) / 1.055) ** 2.4


def _hex_string_to_color(hex_str: str) -> tuple[float, float, float, float]:
    return (
        _convert_hex_color(hex_str[:2]),
        _convert_hex_color(hex_str[2:4]),
        _convert_hex_color(hex_str[4:6]),
        1.0,
    )


def _extract_alpha_as_rgba(
    image_path: str,
    contrast_remap: tuple[float, float] = (0.1, 0.9),
) -> tuple[np.ndarray, tuple[int, int]] | None:
    src = ImageBuf(image_path)
    if not src.initialized:
        logger.error(f"Failed to initialize image: {image_path}")
        return None

    spec = src.spec()
    if spec.alpha_channel == -1:
        logger.debug("Initializing image without alpha")
        return None

    alpha_index = spec.alpha_channel
    alpha_buf = ImageBufAlgo.channels(src, (alpha_index,), ("A",))
    if contrast_remap[0] > 0.0001 or contrast_remap[1] < 0.9999:
        alpha_buf = ImageBufAlgo.contrast_remap(alpha_buf, *contrast_remap)
        alpha_buf = ImageBufAlgo.clamp(alpha_buf, 0, 1)
    rgba_buf = ImageBufAlgo.channels(alpha_buf, (0, 0, 0, 0), ("R", "G", "B", "A"))
    pixels = rgba_buf.get_pixels()
    return pixels, (spec.width, spec.height)


def _opaque_pixel_bbox(
        rgba: np.ndarray,
        alpha_threshold: int = 1,
) -> tuple[int, int, int, int] | None:
    """不透明像素在图像中的轴对齐包围盒。

    坐标系：左上为原点，x 向右，y 向下(与 ``rgba`` 行索引一致)。
    返回 ``(min_x, min_y, max_x, max_y)``，其中 max 为包含端点(inclusive)。
    """
    if rgba.ndim != 3 or rgba.shape[2] < 4:
        return None
    alpha = rgba[:, :, 3]
    if alpha.size == 0:
        return None
    if np.issubdtype(alpha.dtype, np.floating):
        thr = max(float(alpha_threshold) / 255.0, 1e-8)
        mask = alpha > thr
    else:
        mask = alpha > int(alpha_threshold)
    if not np.any(mask):
        return None
    ys, xs = np.nonzero(mask)
    return (
        int(xs.min()),
        int(ys.min()),
        int(xs.max()),
        int(ys.max()),
    )


def _trace_image_to_svg(rgba_pixels: np.ndarray, size: tuple[int, int]) -> str:
    width, height = size
    # Match import_meshed_alpha behavior to reduce noisy edge fragments.
    pixels_flat = rgba_pixels.reshape(width * height, 4).astype(np.int64)
    pixels_tuple = tuple(map(tuple, pixels_flat.tolist()))

    try:
        return vtracer.convert_pixels_to_svg(
            pixels_tuple,  # type: ignore[arg-type]
            size,
            "color",
            "stacked",
            # Keep default behavior aligned with import_meshed_alpha.
            mode="spline",
            filter_speckle=0,
            color_precision=6,
            layer_difference=16,
            corner_threshold=60,
            length_threshold=4.0,
            max_iterations=10,
            splice_threshold=45,
            path_precision=8,
        )
    except Exception as e:
        logger.error(f"Error tracing image: {type(e).__name__}: {e}")
        return ""


def _parse_path_line(path_data: str, fill: str, transform: str) -> list[_CoordSequence]:
    offset_x_str, offset_y_str = transform.split("(")[-1].rstrip(")").split(",")
    offset = np.array((float(offset_x_str), -float(offset_y_str), 0.0), dtype=np.float64)

    line = path_data.strip().lower()
    is_linear = len(line) > 2 and line[2] == ","
    if is_linear:
        line = line.replace(",", " ")
        split_char = "l"
        n_coord_points = 1
    else:
        split_char = "c"
        n_coord_points = 3

    coord_sequences: list[_CoordSequence] = []
    for path_section in line.split("z"):
        path_section = path_section.strip().replace(split_char, "")
        if not path_section:
            continue

        arr = np.fromstring(path_section[1:], dtype=np.float64, sep=" ")
        if not is_linear:
            _, arr = np.split(arr, [2])
            arr = np.roll(arr, 4)

        arr = arr.reshape(arr.shape[0] // 2, 2)
        arr *= np.array((1.0, -1.0))
        arr += offset[:2]
        z = np.zeros((arr.shape[0], 1), dtype=np.float64)
        arr = np.hstack((arr, z))
        arr = np.reshape(arr, (arr.shape[0] // n_coord_points, n_coord_points, 3))

        if is_linear:
            coord_sequences.append(
                _CoordSequence(knots=arr, fill=_hex_string_to_color(fill))
            )
        else:
            coord_sequences.append(
                _CoordSequence(
                    knots=arr[:, 1, :],
                    control_points_a=arr[:, 0, :],
                    control_points_b=arr[:, 2, :],
                    fill=_hex_string_to_color(fill),
                )
            )

    return coord_sequences


def _parse_trace(svg_data: str) -> _ParsedTrace:
    tree = ET.ElementTree(ET.fromstring(svg_data))
    root = tree.getroot()
    dimensions = (int(root.get("width", "1")), int(root.get("height", "1")))

    shapes: list[list[_CoordSequence]] = []
    for child in root:
        path_string = child.attrib.get("d", "")
        if not path_string:
            continue
        fill = child.attrib.get("fill", "#FFFFFF")[1:]
        transform = child.attrib.get("transform", "translate(0,0)")
        parsed_line = _parse_path_line(path_string, fill, transform)
        if parsed_line:
            shapes.append(parsed_line)

    return _ParsedTrace(dimensions=dimensions, shapes=shapes)


def _create_bmesh(parsed: _ParsedTrace) -> bmesh.types.BMesh:
    bm = bmesh.new()
    curve_objects: list[bpy.types.Object] = []
    curve_data_blocks: list[bpy.types.Curve] = []

    origin_offset = np.array(
        (-parsed.dimensions[0] / 2.0, parsed.dimensions[1] / 2.0, 0.0),
        dtype=np.float64,
    )

    try:
        for i, shape in enumerate(parsed.shapes):
            data = bpy.data.curves.new(str(i).zfill(4), "CURVE")
            data.dimensions = "2D"
            data.fill_mode = "FRONT"
            curve_data_blocks.append(data)

            curve_obj = bpy.data.objects.new(data.name, data)
            curve_objects.append(curve_obj)
            curve_obj.color = shape[0].fill

            for path in shape:
                spline = data.splines.new("POLY" if path.is_linear else "BEZIER")
                spline.use_cyclic_u = True
                n_points = path.knots.shape[0]
                if n_points == 0:
                    continue

                if path.is_linear:
                    spline.points.add(n_points - 1)
                    knots = path.knots + origin_offset
                    padding = np.zeros((n_points, 1, 1), dtype=np.float64)
                    padded = np.dstack((knots, padding))
                    spline.points.foreach_set("co", padded.ravel())
                else:
                    spline.bezier_points.add(n_points - 1)
                    knots = path.knots + origin_offset
                    control_a = path.control_points_a + origin_offset  # type: ignore[operator]
                    control_b = path.control_points_b + origin_offset  # type: ignore[operator]
                    spline.bezier_points.foreach_set("co", knots.ravel())
                    spline.bezier_points.foreach_set("handle_left", control_a.ravel())
                    spline.bezier_points.foreach_set("handle_right", control_b.ravel())

            curve_obj.data.offset = -0.00001
            me = curve_obj.to_mesh()
            bm.from_mesh(me)
            curve_obj.to_mesh_clear()

        # Keep close to reference plugin mesh cleanup order.
        bmesh.ops.dissolve_edges(bm, edges=bm.edges)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=0.001)

        uv_layer = bm.loops.layers.uv.verify()
        scaler = Vector((1.0 / max(parsed.dimensions[0], 1), 1.0 / max(parsed.dimensions[1], 1)))
        offset = Vector((0.5, 0.5))
        for face in bm.faces:
            for loop in face.loops:
                loop[uv_layer].uv = loop.vert.co.xy * scaler + offset
    finally:
        for curve_obj in curve_objects:
            if curve_obj.name in bpy.data.objects:
                bpy.data.objects.remove(curve_obj)
        for curve_data in curve_data_blocks:
            if curve_data.name in bpy.data.curves:
                bpy.data.curves.remove(curve_data)

    return bm


def _ensure_image(image_path: str) -> bpy.types.Image | None:
    abs_path = bpy.path.abspath(image_path)
    for image in bpy.data.images:
        if bpy.path.abspath(image.filepath_raw) == abs_path:
            return image

    try:
        return bpy.data.images.load(abs_path, check_existing=True)
    except Exception as e:
        logger.error(f"Failed to load image datablock: {type(e).__name__}: {e}")
        return None


def _ensure_alpha_material(image: bpy.types.Image) -> bpy.types.Material:
    material_name = f"{image.name}_alpha_mesh"
    material = bpy.data.materials.get(material_name)
    if material is None:
        material = bpy.data.materials.new(material_name)

    apply_renderer_material_settings(material, bpy.context)
    build_alpha_mix_material_nodes(material, image, uv_layer_name=None)
    return material


def _local_bound_box_axis_lengths(obj: bpy.types.Object) -> tuple[float, float, float]:
    """物体局部轴对齐包围盒边长(bound_box 已为物体空间)。"""
    corners = [Vector(c) for c in obj.bound_box]
    xs = [p.x for p in corners]
    ys = [p.y for p in corners]
    zs = [p.z for p in corners]
    return (
        max(xs) - min(xs),
        max(ys) - min(ys),
        max(zs) - min(zs),
    )


def _local_mesh_vertex_aabb_extents(obj: bpy.types.Object) -> tuple[float, float, float] | None:
    """当前网格顶点在物体局部空间的轴对齐包围盒边长(与即将写入的 bmesh 同一空间)。"""
    mesh = obj.data if obj and obj.type == "MESH" else None
    if mesh is None or len(mesh.vertices) == 0:
        return None
    co0 = mesh.vertices[0].co
    min_c = Vector(co0)
    max_c = Vector(co0)
    for v in mesh.vertices:
        c = v.co
        min_c.x = min(min_c.x, c.x)
        min_c.y = min(min_c.y, c.y)
        min_c.z = min(min_c.z, c.z)
        max_c.x = max(max_c.x, c.x)
        max_c.y = max(max_c.y, c.y)
        max_c.z = max(max_c.z, c.z)
    return (
        max_c.x - min_c.x,
        max_c.y - min_c.y,
        max_c.z - min_c.z,
    )


def _two_largest_axis_extents(extents: tuple[float, float, float]) -> tuple[float, float]:
    d0, d1, _d2 = sorted(extents, reverse=True)
    return d0, d1


def _fit_scale_full_image_to_plane(
        s0: float,
        s1: float,
        Wpx: int,
        Hpx: int,
        unit_scale: float,
) -> float:
    """将「整图 W×H · unit_scale」对齐到局部平面两主轴跨度 ``s0 >= s1`` 的均匀缩放因子。

    在 ``W*s1`` 与 ``H*s0`` 之间用宽高比决定图像 W/H 与 ``(s0,s1)`` 的对应关系，
    再对两向比例取算术平均(与旧实现形式一致，但分母为整图而非剪影包络)。
    """
    eps = 1e-8
    safe_us = max(float(unit_scale), eps)
    w_denom = max(int(Wpx), 1) * safe_us
    h_denom = max(int(Hpx), 1) * safe_us
    if max(s0, s1) < eps:
        return 1.0
    Wf = float(max(int(Wpx), 1))
    Hf = float(max(int(Hpx), 1))
    if Wf * s1 >= Hf * s0:
        return 0.5 * (s0 / w_denom + s1 / h_denom)
    return 0.5 * (s0 / h_denom + s1 / w_denom)


def alpha_mesh(
        obj: bpy.types.Object,
        image_path: str,
        pixels_per_unit: float = 1024.0,
) -> tuple[bpy.types.Mesh | None, AlphaMeshBuildInfo | None]:
    loc, rot, scale = obj.matrix_world.decompose()
    matrix_world = Matrix.LocRotScale(loc, rot, scale)

    # 必须与 bmesh 顶点同一空间(物体局部)，不能用世界 AABB，否则旋转/缩放物体时比例会错
    old_extents = _local_mesh_vertex_aabb_extents(obj) or _local_bound_box_axis_lengths(obj)
    D1, D2 = _two_largest_axis_extents(old_extents)

    preprocessed = _extract_alpha_as_rgba(image_path)
    if preprocessed is None:
        return None, None

    rgba_pixels, image_size = preprocessed
    Wpx, Hpx = int(image_size[0]), int(image_size[1])
    if opx := _opaque_pixel_bbox(rgba_pixels, alpha_threshold=1):
        logger.debug(
            "Alpha opaque pixel bbox (x_min,y_min,x_max,y_max)=%s, image=%sx%s",
            opx,
            Wpx,
            Hpx,
        )
    svg_data = _trace_image_to_svg(rgba_pixels, image_size)
    if not svg_data:
        return None, None

    parsed = _parse_trace(svg_data)
    if not parsed.shapes:
        logger.error("No trace shapes generated from image alpha")
        return None, None

    bm = _create_bmesh(parsed)
    # Scale mesh by image resolution in a stable way:
    # larger images produce larger meshes while preserving aspect ratio.
    safe_pixels_per_unit = max(float(pixels_per_unit), 1.0)
    unit_scale = 1.0 / safe_pixels_per_unit
    bmesh.ops.scale(bm, verts=bm.verts, vec=Vector((unit_scale, unit_scale, unit_scale)))

    rot_x_90 = Matrix.Rotation(math.pi / 2.0, 4, "X")
    bmesh.ops.rotate(bm, cent=Vector((0.0, 0.0, 0.0)), matrix=rot_x_90, verts=bm.verts)

    eps = 1e-8
    # 整图 W×H·unit_scale 对齐原平面两主轴；不因剪影 tight 包络放大几何
    if max(D1, D2) < eps:
        fit_scale = 1.0
    else:
        fit_scale = _fit_scale_full_image_to_plane(D1, D2, Wpx, Hpx, unit_scale)
    bmesh.ops.scale(bm, verts=bm.verts, vec=Vector((fit_scale, fit_scale, fit_scale)))

    mesh = bpy.data.meshes.new(f"{obj.name}_alpha_mesh")
    bm.to_mesh(mesh)
    bm.free()

    # Keep object transform unchanged while replacing geometry.
    if obj.type == "MESH":
        obj.data = mesh
        obj.matrix_world = matrix_world
        image = _ensure_image(image_path)
        if image is not None:
            material = _ensure_alpha_material(image)
            if len(obj.material_slots) == 0:
                obj.data.materials.append(material)
            else:
                obj.material_slots[0].material = material

    build_info = AlphaMeshBuildInfo(
        unit_scale=float(unit_scale),
        fit_scale=float(fit_scale),
        width=int(Wpx),
        height=int(Hpx),
    )
    return mesh, build_info
