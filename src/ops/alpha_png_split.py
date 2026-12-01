from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import bpy
from mathutils import Vector

from ..i18n.translations.zh_HANS import OPS_TCTX
from ..utils import get_temp_folder, save_image_to_temp_folder, split_png_loose_parts_with_meta
from ..utils.canvas_type import get_canvas_type, set_canvas_type
from ..utils.material_alpha import (
    apply_renderer_material_settings,
    build_alpha_mix_material_nodes,
    ensure_image_datablock,
)


@dataclass(frozen=True)
class _PngComponentMeta:
    index: int
    output_path: str
    bbox: tuple[int, int, int, int]  # (min_x, min_y, max_x, max_y) inclusive, left-top origin
    area: int


def _get_obj_active_material(obj: bpy.types.Object) -> bpy.types.Material | None:
    if getattr(obj, "active_material", None):
        return obj.active_material
    if obj.material_slots:
        for slot in obj.material_slots:
            if slot.material:
                return slot.material
    return None


def get_alpha_image_from_object(obj: bpy.types.Object) -> str | None:
    if image := get_alpha_image_path_from_object(obj):
        # 1) packed 或者 filepath_raw 不可用：导出到临时目录
        filepath_raw = getattr(image, "filepath_raw", "") or ""
        if image.packed_file or not filepath_raw:
            temp_dir = get_temp_folder(prefix="bas_alpha_img", suffix="_img")
            saved = save_image_to_temp_folder(image, temp_dir)
            if saved and Path(saved).exists():
                return saved
            return None

        # 2) 对外部资源：返回可被 OIIO/OpenImageIO 读取的绝对路径
        abs_path = bpy.path.abspath(filepath_raw)
        if abs_path and Path(abs_path).exists():
            return abs_path

        # 某些情况下 blender 返回的路径可能依然不可直接访问，兜底返回原值
        return filepath_raw or None

    return None


def get_alpha_image_path_from_object(obj: bpy.types.Object) -> bpy.types.Image | None:
    """从物体材质中查找 alpha PNG 的文件路径。

    规则(按你确认的方案)：
    - 优先读取 Principled BSDF 的 `Alpha` 输入上游
    - 上游节点为 Image Texture 时取其 `image`
    - 如果图片没有可读 `filepath_raw` 或被 pack，则保存到插件缓存目录并返回该临时文件路径
    """
    if not obj or obj.type != "MESH":
        return None

    mat = _get_obj_active_material(obj)
    if not mat or not getattr(mat, "use_nodes", False) or not mat.node_tree:
        return None

    tree = mat.node_tree

    principled_nodes = [n for n in tree.nodes if getattr(n, "type", None) == "BSDF_PRINCIPLED"]
    for principled in principled_nodes:
        alpha_input = principled.inputs.get("Alpha")
        if not alpha_input or not alpha_input.is_linked or not alpha_input.links:
            continue

        link = alpha_input.links[0]
        from_node = link.from_node
        if getattr(from_node, "type", None) != "TEX_IMAGE":
            continue

        image = getattr(from_node, "image", None)
        if image is None:
            continue
        return image

    # 兼容新的透明+发光节点网络：回退到任意 Image Texture 节点
    for node in tree.nodes:
        if getattr(node, "type", None) != "TEX_IMAGE":
            continue
        image = getattr(node, "image", None)
        if image is not None:
            return image
    return None


def _ensure_alpha_material(image: bpy.types.Image, uv_layer_name: str) -> bpy.types.Material:
    """创建/更新“带 alpha 输出”的材质节点树，并绑定指定 uv layer。"""
    # 每个 PNG 子图会有不同 image.name，material 也会自然区分开
    material_name = f"{image.name}_alpha_mesh_{uv_layer_name}"
    material = bpy.data.materials.get(material_name)
    if material is None:
        material = bpy.data.materials.new(material_name)

    apply_renderer_material_settings(material, bpy.context)
    build_alpha_mix_material_nodes(material, image, uv_layer_name=uv_layer_name)
    return material


def _get_uv_layer(obj: bpy.types.Object) -> bpy.types.MeshUVLoopLayer | None:
    mesh = obj.data if obj and obj.type == "MESH" else None
    if not mesh:
        return None
    if mesh.uv_layers.active:
        return mesh.uv_layers.active
    if len(mesh.uv_layers) > 0:
        return mesh.uv_layers[0]
    return None


def _calc_uv_bbox(uv_layer: bpy.types.MeshUVLoopLayer) -> tuple[float, float, float, float] | None:
    if uv_layer is None or len(uv_layer.data) == 0:
        return None
    us = [loop.uv.x for loop in uv_layer.data]
    vs = [loop.uv.y for loop in uv_layer.data]
    return min(us), max(us), min(vs), max(vs)


def _png_bbox_to_uv_rect(
        bbox: tuple[int, int, int, int], image_size: tuple[int, int]
) -> tuple[float, float, float, float]:
    """把 PNG 像素 bbox 映射到 Blender UV 空间的矩形。

    bbox 坐标是左上原点(numpy 图像坐标)，且 max_* 为包含值(inclusive)。
    """
    min_x, min_y, max_x, max_y = bbox
    w, h = image_size
    w = max(int(w), 1)
    h = max(int(h), 1)

    u_min = min_x / w
    u_max = (max_x + 1) / w

    # v：像素原点在左上，UV 通常 0~1 且 v 从下往上
    v_min = 1.0 - (max_y + 1) / h
    v_max = 1.0 - min_y / h
    return u_min, u_max, v_min, v_max


def _remap_uv_to_png_bbox(
        obj: bpy.types.Object,
        uv_layer: bpy.types.MeshUVLoopLayer,
        png_bbox: tuple[int, int, int, int],
        image_size: tuple[int, int],
) -> None:
    u_min, u_max, v_min, v_max = _png_bbox_to_uv_rect(png_bbox, image_size)
    du = u_max - u_min
    dv = v_max - v_min
    if abs(du) < 1e-8 or abs(dv) < 1e-8:
        return

    for loop in uv_layer.data:
        u = loop.uv.x
        v = loop.uv.y
        new_u = (u - u_min) / du
        new_v = (v - v_min) / dv
        # clamp，避免浮点误差造成 UV 轻微越界影响采样
        loop.uv.x = max(0.0, min(1.0, new_u))
        loop.uv.y = max(0.0, min(1.0, new_v))

    obj.data.update()


def _aabb_bottom_center_local(mesh: bpy.types.Mesh) -> Vector:
    """网格顶点局部 AABB 的底面中心：((min_x+max_x)/2, (min_y+max_y)/2, min_z)。"""
    if len(mesh.vertices) == 0:
        return Vector((0.0, 0.0, 0.0))
    co0 = mesh.vertices[0].co
    min_c = Vector((co0.x, co0.y, co0.z))
    max_c = Vector((co0.x, co0.y, co0.z))
    for v in mesh.vertices:
        c = v.co
        min_c.x = min(min_c.x, c.x)
        min_c.y = min(min_c.y, c.y)
        min_c.z = min(min_c.z, c.z)
        max_c.x = max(max_c.x, c.x)
        max_c.y = max(max_c.y, c.y)
        max_c.z = max(max_c.z, c.z)
    return Vector(((min_c.x + max_c.x) * 0.5, (min_c.y + max_c.y) * 0.5, min_c.z))


def _translate_mesh_verts_local(mesh: bpy.types.Mesh, delta: Vector) -> None:
    """在物体局部空间平移全部顶点。"""
    if delta.length_squared < 1e-20:
        return
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.translate(bm, vec=delta, verts=bm.verts[:])
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def _separate_mesh_loose_parts(context: bpy.types.Context, obj: bpy.types.Object) -> list[bpy.types.Object]:
    # 只保留该物体的选择，避免生成的 parts 混入其它对象
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="LOOSE")
    bpy.ops.object.mode_set(mode="OBJECT")

    return [o for o in context.selected_objects if o.type == "MESH"]


def _origin_set_to_bottom_center(context: bpy.types.Context, obj: bpy.types.Object, eps: float = 1e-4) -> None:
    """把网格底沿局部 Z 落到 z=0，并补偿物体平移，使顶点世界坐标不变。"""
    obj.data.update_tag()
    obj.data.update()
    md = obj.data
    if len(md.vertices) == 0:
        return

    min_z = min(v.co.z for v in md.vertices)
    if abs(min_z) < eps:
        return

    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.translate(bm, vec=Vector((0.0, 0.0, -min_z)), verts=bm.verts[:])
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    mw = obj.matrix_world
    mw.translation += mw.to_3x3() @ Vector((0.0, 0.0, min_z))


def _origin_set_to_aabb_bottom_center(context: bpy.types.Context, obj: bpy.types.Object, eps: float = 1e-4) -> None:
    """把网格局部 AABB 底面中心移到原点，并补偿物体平移，使顶点世界坐标不变。"""
    obj.data.update_tag()
    obj.data.update()
    md = obj.data
    if len(md.vertices) == 0:
        return

    anchor = _aabb_bottom_center_local(md)
    if anchor.length_squared < eps * eps:
        return

    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.translate(bm, vec=-anchor, verts=bm.verts[:])
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    mw = obj.matrix_world
    mw.translation += mw.to_3x3() @ anchor


def _part_uv_bbox_overlap_score(
        part_uv_bbox: tuple[float, float, float, float] | None,
        png_uv_rect: tuple[float, float, float, float],
) -> float:
    if part_uv_bbox is None:
        return 0.0
    part_u_min, part_u_max, part_v_min, part_v_max = part_uv_bbox
    u_min, u_max, v_min, v_max = png_uv_rect

    inter_u = max(0.0, min(part_u_max, u_max) - max(part_u_min, u_min))
    inter_v = max(0.0, min(part_v_max, v_max) - max(part_v_min, v_min))
    return inter_u * inter_v


def get_alpha_image_pixels_per_unit(obj: bpy.types.Object) -> float:
    if image := get_alpha_image_path_from_object(obj):
        return min(image.size[:])
    return 1024


def _collect_mesh_targets(context: bpy.types.Context) -> list[bpy.types.Object]:
    selected = [obj for obj in context.selected_objects if obj and obj.type == "MESH"]
    if selected:
        return selected
    obj = context.object
    if obj and obj.type == "MESH":
        return [obj]
    return []


class AlphaMeshFromObject(bpy.types.Operator):
    """按 alpha 将带材质的物体生成 alpha_mesh 网格"""

    bl_idname = "bas.alpha_mesh_from_object"
    bl_label = "Extract Mesh"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    pixels_per_unit: bpy.props.FloatProperty(default=1024.0, min=1.0, options={"HIDDEN"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(_collect_mesh_targets(context))

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        targets = _collect_mesh_targets(context)
        if not targets:
            return {"CANCELLED"}
        obj = targets[0]
        self.pixels_per_unit = get_alpha_image_pixels_per_unit(obj)
        print(f"{obj.name} alpha_image_pixels_per_unit: {self.pixels_per_unit}")
        return self.execute(context)

    def execute(self, context: bpy.types.Context):
        targets = _collect_mesh_targets(context)
        if not targets:
            return {"CANCELLED"}

        from ..utils.alpha_mesh import alpha_mesh, image_bottom_center_local

        success = 0
        skipped = 0
        missing_image = 0
        for obj in targets:
            image_path = get_alpha_image_from_object(obj)
            if not image_path:
                skipped += 1
                missing_image += 1
                continue

            anchor_old = _aabb_bottom_center_local(obj.data)
            mesh, build_info = alpha_mesh(
                obj=obj,
                image_path=image_path,
                pixels_per_unit=float(self.pixels_per_unit),
            )
            if mesh is None or build_info is None:
                skipped += 1
                continue

            # 与「整张贴图底边中点」对齐(含底部透明留白)，而非仅与不透明几何底对齐
            p_image_bottom = image_bottom_center_local(
                build_info.width,
                build_info.height,
                build_info.unit_scale,
                build_info.fit_scale,
            )
            _translate_mesh_verts_local(obj.data, anchor_old - p_image_bottom)
            _origin_set_to_bottom_center(context, obj)
            success += 1

        if success == 0:
            message = (
                "No alpha Image Texture found in the material"
                if missing_image == len(targets)
                else "Mesh extraction failed on all target objects, see system console"
            )
            self.report({"ERROR"}, bpy.app.translations.pgettext(message))
            return {"CANCELLED"}
        if skipped:
            self.report({"WARNING"}, f"Extract mesh completed: {success} succeeded, {skipped} skipped")
        return {"FINISHED"}


class SplitByPNGLooseParts(bpy.types.Operator):
    """按 PNG 松散连通域拆分 alpha_mesh 网格，并绑定子 PNG + 重映射 UV"""

    bl_idname = "bas.split_by_png_loose_parts"
    bl_label = "Split by PNG Loose Parts"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    alpha_threshold: bpy.props.IntProperty(default=1, min=0, max=255, options={"HIDDEN"})
    min_area: bpy.props.IntProperty(default=1, min=1, options={"HIDDEN"})
    connectivity: bpy.props.IntProperty(default=8, min=4, max=8, options={"HIDDEN"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(_collect_mesh_targets(context))

    def _execute_single(self, context: bpy.types.Context, obj: bpy.types.Object) -> bool:
        if not obj or obj.type != "MESH":
            return False

        # 1) 获取 alpha PNG 与尺寸
        image_path = get_alpha_image_from_object(obj)
        if not image_path:
            return False

        from ..utils import get_image_size

        size = get_image_size(image_path)
        if not size:
            return False
        w, h = size

        # 2) 拆 PNG，并获得每个连通域 bbox 元数据
        temp_dir = get_temp_folder(prefix="bas_png_split", suffix="_png_parts")
        metas_raw = split_png_loose_parts_with_meta(
            input_path=image_path,
            output_dir=temp_dir,
            alpha_threshold=int(self.alpha_threshold),
            min_area=int(self.min_area),
            connectivity=int(self.connectivity),
        )
        metas: list[_PngComponentMeta] = [
            _PngComponentMeta(
                index=int(m["index"]),
                output_path=str(m["output_path"]),
                bbox=tuple(m["bbox"]),  # type: ignore[arg-type]
                area=int(m["area"]),
            )
            for m in metas_raw
        ]

        if not metas:
            return False

        # 3) 将 mesh 按 loose parts 分离为多个对象
        inherit_canvas_type = get_canvas_type(obj)
        parts = _separate_mesh_loose_parts(context, obj)
        if not parts:
            return False

        # 4) 为每个 part 计算 UV bbox，然后与 PNG bbox 映射矩形做重合度匹配
        part_infos: list[dict] = []
        for p in parts:
            uv_layer = _get_uv_layer(p)
            if not uv_layer:
                return False
            uv_bbox = _calc_uv_bbox(uv_layer)
            set_canvas_type(p, inherit_canvas_type)
            part_infos.append({"obj": p, "uv_layer": uv_layer, "uv_bbox": uv_bbox})

        # 为每个 png component 预计算 UV 矩形(方便求 overlap)
        png_uv_rects: list[tuple[float, float, float, float]] = [
            _png_bbox_to_uv_rect(m.bbox, (w, h)) for m in metas
        ]

        # 计算所有候选配对评分
        pairs: list[tuple[float, int, int]] = []  # (score, part_i, comp_i)
        for part_i, info in enumerate(part_infos):
            for comp_i, comp_rect in enumerate(png_uv_rects):
                score = _part_uv_bbox_overlap_score(info["uv_bbox"], comp_rect)
                pairs.append((score, part_i, comp_i))

        # 贪心一一匹配：先取最高得分 pair
        pairs.sort(key=lambda x: x[0], reverse=True)
        assigned_part = [-1] * len(part_infos)
        used_comp = set()
        for score, part_i, comp_i in pairs:
            if assigned_part[part_i] != -1:
                continue
            if comp_i in used_comp:
                continue
            assigned_part[part_i] = comp_i
            used_comp.add(comp_i)

        # 若仍有未匹配部分，按得分最高的未用 component 再分配一次
        for part_i in range(len(part_infos)):
            if assigned_part[part_i] != -1:
                continue
            candidates = [(s, comp_i) for (s, p_i, comp_i) in pairs if p_i == part_i and comp_i not in used_comp]
            if not candidates:
                # 全部用完，就取得分最高的那个
                candidates = [(s, comp_i) for (s, p_i, comp_i) in pairs if p_i == part_i]
            if not candidates:
                continue
            _, best_comp_i = max(candidates, key=lambda t: t[0])
            assigned_part[part_i] = best_comp_i
            used_comp.add(best_comp_i)

        # 5) 对每个 part 做 UV 重映射 + 材质绑定，并设置原点
        # Blender 的材料/UV 修改依赖 active object，按 part 循环处理
        for part_i, assigned_comp_i in enumerate(assigned_part):
            if assigned_comp_i < 0 or assigned_comp_i >= len(metas):
                continue
            comp = metas[assigned_comp_i]
            p = part_infos[part_i]["obj"]
            uv_layer = part_infos[part_i]["uv_layer"]

            # UV 重新缩放到 [0,1]，让采样对应子图
            _remap_uv_to_png_bbox(
                obj=p,
                uv_layer=uv_layer,
                png_bbox=comp.bbox,
                image_size=(w, h),
            )

            # 绑定对应子 PNG
            child_img = ensure_image_datablock(comp.output_path)
            if child_img:
                child_img.use_fake_user = True
                mat = _ensure_alpha_material(child_img, uv_layer.name)
                if len(p.material_slots) == 0:
                    p.data.materials.append(mat)
                else:
                    p.material_slots[0].material = mat

            # origin：每块网格 AABB 底面中心(便于拖放)
            _origin_set_to_aabb_bottom_center(context, p)

        # 6) 清理：确保回到原对象的选择状态(只保留 parts 选择)
        for o in context.scene.objects:
            if o.type == "MESH":
                # 这里不强制取消选择所有对象，保持用户可继续操作
                pass

        return True

    def execute(self, context: bpy.types.Context):
        targets = _collect_mesh_targets(context)
        if not targets:
            return {"CANCELLED"}

        success = 0
        skipped = 0
        for obj in targets:
            if self._execute_single(context, obj):
                success += 1
            else:
                skipped += 1

        if success == 0:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Failed to split disconnected PNG regions on all target objects"))
            return {"CANCELLED"}
        if skipped:
            self.report(
                {"WARNING"},
                bpy.app.translations.pgettext("Split by PNG completed: %d succeeded, %d skipped") % (success, skipped),
            )
        return {"FINISHED"}


class AlphaMeshSplitByPNGLooseParts(bpy.types.Operator):
    """先提取 alpha_mesh，再按 PNG 松散连通域拆分并绑定子 PNG。"""

    bl_idname = "bas.alpha_mesh_split_by_png_loose_parts"
    bl_label = "Extract Mesh and Split"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    pixels_per_unit: bpy.props.FloatProperty(default=1024.0, min=1.0, options={"HIDDEN"})
    alpha_threshold: bpy.props.IntProperty(default=1, min=0, max=255, options={"HIDDEN"})
    min_area: bpy.props.IntProperty(default=1, min=1, options={"HIDDEN"})
    connectivity: bpy.props.IntProperty(default=8, min=4, max=8, options={"HIDDEN"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(_collect_mesh_targets(context))

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        targets = _collect_mesh_targets(context)
        if not targets:
            return {"CANCELLED"}
        obj = targets[0]
        self.pixels_per_unit = get_alpha_image_pixels_per_unit(obj)
        return self.execute(context)

    def execute(self, context: bpy.types.Context):
        targets = _collect_mesh_targets(context)
        if not targets:
            return {"CANCELLED"}

        success = 0
        skipped = 0

        for obj in targets:
            bpy.ops.object.mode_set(mode="OBJECT")
            for o in context.selected_objects:
                o.select_set(False)
            obj.select_set(True)
            context.view_layer.objects.active = obj

            # 1) 先生成/更新当前对象的 alpha_mesh(就地修改 obj.data)
            try:
                ret = bpy.ops.bas.alpha_mesh_from_object(
                    "EXEC_DEFAULT",
                    pixels_per_unit=float(self.pixels_per_unit or get_alpha_image_pixels_per_unit(obj)),
                )
            except RuntimeError:
                skipped += 1
                continue
            if "CANCELLED" in ret:
                skipped += 1
                continue

            # 2) 再按 PNG 连通域拆分 loose parts + 绑定子 PNG + UV 重映射
            try:
                ret = bpy.ops.bas.split_by_png_loose_parts(
                    "EXEC_DEFAULT",
                    alpha_threshold=int(self.alpha_threshold),
                    min_area=int(self.min_area),
                    connectivity=int(self.connectivity),
                )
            except RuntimeError:
                skipped += 1
                continue
            if "CANCELLED" in ret:
                skipped += 1
                continue

            success += 1

        if success == 0:
            return {"CANCELLED"}
        if skipped:
            self.report(
                {"WARNING"},
                bpy.app.translations.pgettext("Extract and split completed: %d succeeded, %d skipped")
                % (success, skipped),
            )

        return {"FINISHED"}


classes = [
    AlphaMeshFromObject,
    SplitByPNGLooseParts,
    AlphaMeshSplitByPNGLooseParts,
]
