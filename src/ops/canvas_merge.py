from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from statistics import median

import bpy
import numpy as np
import OpenImageIO as oiio
from mathutils import Vector

from ..i18n.translations.zh_HANS import OPS_TCTX
from ..utils import get_temp_folder
from ..utils.canvas_type import is_canvas_object
from ..utils.image_plane import build_image_plane_from_image
from .copy_material_image_to_clipboard import first_image_from_object_materials, _resolve_image_path
from .object_targets import collect_target_objects

_ANGLE_EPS_DEG = 1.0
_MIN_SIZE_WORLD = 1e-6
_MIN_IMAGE_PX = 1


def _is_draw_image_object(obj: bpy.types.Object | None) -> bool:
    return is_canvas_object(obj)


def _world_normal(obj: bpy.types.Object) -> Vector | None:
    mesh = getattr(obj, "data", None)
    if not mesh or len(mesh.polygons) == 0:
        return None
    n = (obj.matrix_world.to_3x3() @ mesh.polygons[0].normal).normalized()
    return n if n.length > 0.0 else None


def _project_min_max(points: list[Vector], axis: Vector) -> tuple[float, float]:
    vals = [p.dot(axis) for p in points]
    return min(vals), max(vals)


def _image_path_from_object(obj: bpy.types.Object) -> str | None:
    image = first_image_from_object_materials(obj)
    if not image:
        return None
    return _resolve_image_path(image)


@dataclass
class _MergeItem:
    path: str
    anchor_u: float
    anchor_v: float
    w_world: float
    h_world: float
    theta: float
    u_min: float
    u_max: float
    v_min: float
    v_max: float
    img_w: int
    img_h: int


def _local_plane_size_world(obj: bpy.types.Object) -> tuple[float, float] | None:
    mesh = getattr(obj, "data", None)
    if not mesh or len(mesh.vertices) == 0:
        return None
    xs = [v.co.x for v in mesh.vertices]
    zs = [v.co.z for v in mesh.vertices]
    local_w = max(xs) - min(xs)
    local_h = max(zs) - min(zs)
    if local_w <= _MIN_SIZE_WORLD or local_h <= _MIN_SIZE_WORLD:
        return None
    x_axis_world = obj.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))
    z_axis_world = obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))
    return local_w * x_axis_world.length, local_h * z_axis_world.length


def _inplane_rot_angle_y(obj: bpy.types.Object, ref_x_axis_world: Vector) -> tuple[float, str | None]:
    x_axis_world = obj.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))
    # 只取 XZ 投影，明确按“绕世界 Y 轴”的旋转来计算。
    x_axis_world.y = 0.0
    ref_x = ref_x_axis_world.copy()
    ref_x.y = 0.0
    if x_axis_world.length <= _MIN_SIZE_WORLD or ref_x.length <= _MIN_SIZE_WORLD:
        return 0, bpy.app.translations.pgettext("Invalid image dimensions")
    x_dir = x_axis_world.normalized()
    ref_dir = ref_x.normalized()
    cross_y = ref_dir.cross(x_dir).y
    dot = max(-1.0, min(1.0, ref_dir.dot(x_dir)))
    ang = math.atan2(cross_y, dot)
    # 合成采样坐标系（图像 top-down）与世界平面旋转方向相反，需取反。
    return float(-ang), None


def _rect_uv_from_anchor(anchor_u: float, anchor_v: float, w: float, h: float, theta: float) -> tuple[float, float, float, float]:
    pts = [(-w * 0.5, 0.0), (w * 0.5, 0.0), (w * 0.5, h), (-w * 0.5, h)]
    c = math.cos(theta)
    s = math.sin(theta)
    uvs = [(anchor_u + (c * x - s * z), anchor_v + (s * x + c * z)) for x, z in pts]
    us = [p[0] for p in uvs]
    vs = [p[1] for p in uvs]
    return min(us), max(us), min(vs), max(vs)


def _read_image_size(path: str) -> tuple[int, int] | None:
    buf = oiio.ImageBuf(path)
    if not buf.initialized:
        return None
    spec = buf.spec()
    return max(int(spec.width), 1), max(int(spec.height), 1)


def _collect_items(
    targets: list[bpy.types.Object],
    u_axis: Vector,
    v_axis: Vector,
    ref_x_axis_world: Vector,
) -> tuple[list[_MergeItem], str | None]:
    items: list[_MergeItem] = []
    for obj in targets:
        path = _image_path_from_object(obj)
        if not path:
            return [], bpy.app.translations.pgettext("No image texture found in materials")
        if not Path(bpy.path.abspath(path)).exists():
            return [], bpy.app.translations.pgettext("Could not resolve image file path")

        wh = _local_plane_size_world(obj)
        if not wh:
            return [], bpy.app.translations.pgettext("Invalid image dimensions")
        w_world, h_world = wh

        theta, err = _inplane_rot_angle_y(obj, ref_x_axis_world)
        if err:
            return [], err

        anchor_world = obj.matrix_world.translation
        anchor_u = anchor_world.dot(u_axis)
        anchor_v = anchor_world.dot(v_axis)
        u_min, u_max, v_min, v_max = _rect_uv_from_anchor(anchor_u, anchor_v, w_world, h_world, theta)
        if (u_max - u_min) <= _MIN_SIZE_WORLD or (v_max - v_min) <= _MIN_SIZE_WORLD:
            return [], bpy.app.translations.pgettext("Invalid image dimensions")

        size = _read_image_size(path)
        if not size:
            return [], bpy.app.translations.pgettext("Failed to load image")
        img_w, img_h = size
        items.append(
            _MergeItem(
                path=path,
                anchor_u=anchor_u,
                anchor_v=anchor_v,
                w_world=w_world,
                h_world=h_world,
                theta=theta,
                u_min=u_min,
                u_max=u_max,
                v_min=v_min,
                v_max=v_max,
                img_w=img_w,
                img_h=img_h,
            )
        )
    return items, None


def _calc_pixel_density(items: list[_MergeItem]) -> float:
    densities: list[float] = []
    for item in items:
        w_world = max(item.u_max - item.u_min, _MIN_SIZE_WORLD)
        h_world = max(item.v_max - item.v_min, _MIN_SIZE_WORLD)
        densities.append(item.img_w / w_world)
        densities.append(item.img_h / h_world)
    # 使用中位数更稳健，避免个别异常图拉高尺寸。
    return max(float(median(densities)), 1.0)


def _oiio_write(buf: oiio.ImageBuf, output_path: str) -> bool:
    try:
        return bool(buf.write(output_path))
    except Exception:
        return False


def _compose_image(
    items: list[_MergeItem],
    out_w: int,
    out_h: int,
    u_min_global: float,
    v_min_global: float,
    px_per_unit: float,
    output_path: str,
) -> bool:
    dst_arr = np.zeros((out_h, out_w, 4), dtype=np.float32)

    for item in items:
        src = oiio.ImageBuf(item.path)
        if not src.initialized:
            return False
        src_arr = np.asarray(src.get_pixels(), dtype=np.float32)
        if src_arr.ndim != 3:
            return False
        if src_arr.shape[2] == 3:
            src_arr = np.concatenate(
                (src_arr, np.ones((src_arr.shape[0], src_arr.shape[1], 1), dtype=np.float32)),
                axis=2,
            )
        elif src_arr.shape[2] > 4:
            src_arr = src_arr[:, :, :4]

        x0 = max(0, int(math.floor((item.u_min - u_min_global) * px_per_unit)))
        x1 = min(out_w, int(math.ceil((item.u_max - u_min_global) * px_per_unit)))
        y_from_bottom_min = (item.v_min - v_min_global) * px_per_unit
        y_from_bottom_max = (item.v_max - v_min_global) * px_per_unit
        y0 = max(0, int(math.floor(out_h - y_from_bottom_max)))
        y1 = min(out_h, int(math.ceil(out_h - y_from_bottom_min)))
        if x0 >= x1 or y0 >= y1:
            continue

        xs = np.arange(x0, x1, dtype=np.float32)
        ys = np.arange(y0, y1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)

        u = u_min_global + (gx + 0.5) / px_per_unit
        v = v_min_global + (out_h - (gy + 0.5)) / px_per_unit

        du = u - item.anchor_u
        dv = v - item.anchor_v
        c = math.cos(item.theta)
        s = math.sin(item.theta)
        # 逆旋转到物体局部平面（底边中点原点，X水平，Z向上）。
        u_local = c * du + s * dv
        v_local = -s * du + c * dv

        su = (u_local / max(item.w_world, _MIN_SIZE_WORLD)) + 0.5
        sv = v_local / max(item.h_world, _MIN_SIZE_WORLD)
        inside = (su >= 0.0) & (su <= 1.0) & (sv >= 0.0) & (sv <= 1.0)
        if not inside.any():
            continue

        src_x = np.clip((su * item.img_w - 0.5).round().astype(np.int32), 0, item.img_w - 1)
        src_y = np.clip(((1.0 - sv) * item.img_h - 0.5).round().astype(np.int32), 0, item.img_h - 1)
        sample = src_arr[src_y, src_x]

        sub = dst_arr[y0:y1, x0:x1]
        src_a = sample[:, :, 3:4] * inside[:, :, None].astype(np.float32)
        inv_a = 1.0 - src_a
        sub[:, :, :3] = sample[:, :, :3] * src_a + sub[:, :, :3] * inv_a
        sub[:, :, 3:4] = src_a + sub[:, :, 3:4] * inv_a
        dst_arr[y0:y1, x0:x1] = sub

    out = oiio.ImageBuf(oiio.ImageSpec(out_w, out_h, 4, oiio.FLOAT))
    out.set_pixels(oiio.ROI(0, out_w, 0, out_h, 0, 1), np.ascontiguousarray(dst_arr, dtype=np.float32))
    return _oiio_write(out, output_path)


class BAS_OT_merge_canvases(bpy.types.Operator):
    bl_idname = "bas.merge_canvases"
    bl_label = "Merge Canvases"
    bl_description = "Merge selected canvases into one canvas by relative position"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return len(collect_target_objects(context, _is_draw_image_object)) >= 2

    def execute(self, context: bpy.types.Context):
        targets = collect_target_objects(context, _is_draw_image_object)
        if len(targets) < 2:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Select at least one canvas"))
            return {"CANCELLED"}

        ref = context.active_object if context.active_object in targets else targets[0]
        ref_n = _world_normal(ref)
        if not ref_n:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Invalid image dimensions"))
            return {"CANCELLED"}

        mismatch_names: list[str] = []
        for obj in targets:
            n = _world_normal(obj)
            if not n:
                mismatch_names.append(obj.name)
                continue
            deg = ref_n.angle(n) * 57.29577951308232
            if deg > _ANGLE_EPS_DEG:
                mismatch_names.append(obj.name)
        if mismatch_names:
            names_text = ", ".join(mismatch_names)
            msg = bpy.app.translations.pgettext("Selected canvases are not on the same orientation plane")
            detail = bpy.app.translations.pgettext("Objects with mismatched orientations: %s") % names_text
            print(f"[BAS][MergeCanvases] {detail}")
            self.report({"ERROR"}, f"{msg} | {detail}")
            return {"CANCELLED"}

        # 合成坐标统一使用世界 X/Z，避免因“活动物体作为参考轴”引入整体旋转偏差。
        u_axis = Vector((1.0, 0.0, 0.0))
        v_axis = Vector((0.0, 0.0, 1.0))
        if u_axis.length == 0.0 or v_axis.length == 0.0:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Invalid image dimensions"))
            return {"CANCELLED"}

        # 旋转角也改为相对世界 X 轴计算，确保不同活动对象下结果一致。
        ref_x_axis_world = Vector((1.0, 0.0, 0.0))
        items, err = _collect_items(targets, u_axis, v_axis, ref_x_axis_world)
        if err:
            self.report({"ERROR"}, err)
            return {"CANCELLED"}

        u_min_global = min(i.u_min for i in items)
        u_max_global = max(i.u_max for i in items)
        v_min_global = min(i.v_min for i in items)
        v_max_global = max(i.v_max for i in items)
        world_w = max(u_max_global - u_min_global, _MIN_SIZE_WORLD)
        world_h = max(v_max_global - v_min_global, _MIN_SIZE_WORLD)

        px_per_unit = _calc_pixel_density(items)
        out_w = max(int(round(world_w * px_per_unit)), _MIN_IMAGE_PX)
        out_h = max(int(round(world_h * px_per_unit)), _MIN_IMAGE_PX)

        try:
            out_dir = get_temp_folder(prefix="canvas_merge", suffix="_img")
        except PermissionError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        output_path = str(Path(out_dir) / "merged_canvas.png")

        if not _compose_image(
            items=items,
            out_w=out_w,
            out_h=out_h,
            u_min_global=u_min_global,
            v_min_global=v_min_global,
            px_per_unit=px_per_unit,
            output_path=output_path,
        ):
            self.report({"ERROR"}, bpy.app.translations.pgettext("Failed to merge canvas images"))
            return {"CANCELLED"}

        image = bpy.data.images.load(output_path, check_existing=False)
        image.use_fake_user = True

        for o in context.selected_objects:
            o.select_set(False)

        new_obj = build_image_plane_from_image(context, image)
        context.view_layer.update()

        mesh = new_obj.data
        xs = [v.co.x for v in mesh.vertices]
        zs = [v.co.z for v in mesh.vertices]
        mesh_w = max(max(xs) - min(xs), _MIN_SIZE_WORLD)
        mesh_h = max(max(zs) - min(zs), _MIN_SIZE_WORLD)
        new_obj.scale.x *= world_w / mesh_w
        new_obj.scale.z *= world_h / mesh_h

        all_corners = [obj.matrix_world @ Vector(c) for obj in targets for c in obj.bound_box]
        min_x = min(p.x for p in all_corners)
        max_x = max(p.x for p in all_corners)
        min_z = min(p.z for p in all_corners)
        max_z = max(p.z for p in all_corners)
        min_y = min(obj.matrix_world.translation.y for obj in targets)
        max_y = max(obj.matrix_world.translation.y for obj in targets)

        new_obj.location.x = (min_x + max_x) * 0.5
        # 画板原点在底边中点，所以 Z 应对齐到底部而非中心。
        new_obj.location.z = min_z
        new_obj.location.y = (min_y + max_y) * 0.5

        context.view_layer.update()
        with context.temp_override(selected_objects=[new_obj], active_object=new_obj, object=new_obj):
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        for obj in targets:
            if obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)

        for o in context.selected_objects:
            o.select_set(False)
        new_obj.select_set(True)
        context.view_layer.objects.active = new_obj
        return {"FINISHED"}
