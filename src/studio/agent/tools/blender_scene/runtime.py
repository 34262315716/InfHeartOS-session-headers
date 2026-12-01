"""内置 Blender 场景工具的运行期辅助: 输出上限、JSON 化、窗口预检、版本差异。

规则:
- 模块顶层不 import bpy / mathutils / OpenImageIO; 需要它们的函数只在主线程
  被调用, 在函数体内惰性导入 (仓库对 Blender 专有模块的既有例外)。
- 所有 Blender 版本差异集中在本模块 (is_eevee / job_running / blender_version);
  工具文件里不散落版本 if。对 4.2 与 5.x 之间可能缺失的 API 一律用
  try/except AttributeError 探测后回退, 不猜引入版本号。
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from ...mcp import MCPImage
from ..blender_json import to_jsonable

if TYPE_CHECKING:
    from bpy.types import Action, Collection, ID, Mesh, Object, Scene, ViewLayer, Window, World, bpy_prop_array, bpy_prop_collection, bpy_struct
    from mathutils import Euler, Quaternion, Vector

# Generation placeholder objects and their collection (utils/canvas_type.py): where results will land, not the
# user's scene, so the scene reads leave them out. The tools load on their own, so the names are repeated here.
PLACEHOLDER_PROP = "bas_generation_placeholder"
PLACEHOLDER_COLLECTION_PROP = "bas_generation_placeholders"


def is_placeholder(item: Object | Collection) -> bool:
    """A generation placeholder object, or the collection they live in."""
    try:
        return bool(item.get(PLACEHOLDER_PROP) or item.get(PLACEHOLDER_COLLECTION_PROP))
    except (AttributeError, ReferenceError, TypeError):
        return False


# 输出上限 (与 blender_dev_tools._OUTPUT_CAP_CHARS 对齐)。
MAX_TEXT_CHARS = 30_000
# 结构化 data 自行裁剪到的序列化预算: cap_text 切字符串会把 JSON 切成非法文本,
# 会分页的工具 (get_objects_summary) 按这个预算收缩条目数; 余量留给 [note] 行、
# 统计字段与 text。
MAX_DATA_CHARS = MAX_TEXT_CHARS - 3_000
# get_objects_summary 单次最多列出的对象条目数 (实际还受 MAX_DATA_CHARS 约束)。
DEFAULT_MAX_OBJECTS = 2000
MAX_OBJECTS_LIMIT = 10_000
# 内联图片: 字节上限默认值与可配范围、长边上限、缩放下限。
MAX_IMAGE_BYTES = 786_432
MIN_IMAGE_BYTES_LIMIT = 65_536
MAX_IMAGE_BYTES_LIMIT = 4_194_304
MAX_IMAGE_DIMENSION = 1568
MIN_IMAGE_EDGE = 64
# 错误文案里最多列出多少个候选名。
MAX_NAME_HINTS = 50
# 审批卡 detail 截断长度 (与 blender_dev_tools 一致)。
APPROVAL_DETAIL_CHARS = 2000


# ---------------------------------------------------------------------- 文本


def cap_text(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... (output truncated at {limit} characters)"


def dumps(data: Mapping[str, object]) -> str:
    return json.dumps(to_jsonable(data), ensure_ascii=False, indent=None, separators=(", ", ": "))


def rna_identifier(struct: bpy_struct) -> str:
    """RNA 类型标识 (Object / Mesh / Library ...); stub 里 bl_rna 的类型缺 identifier, 集中标注一次。"""
    return str(struct.bl_rna.identifier)  # pyright: ignore[reportAttributeAccessIssue]


def floats(values: Iterable[float] | Vector | Euler | Quaternion | bpy_prop_array) -> list[float]:
    """mathutils 向量 / 欧拉 / 四元数与 bpy_prop_array (obj.color 等) 转成 JSON 友好的 float 列表。"""
    # stub 的 bpy_prop_array 没有 __iter__ (运行期有)。
    return [float(item) for item in values]  # pyright: ignore[reportGeneralTypeIssues]


def name_hints(names: Iterable[str], *, label: str = "Available") -> str:
    """``Available (N): a, b, c ... (and M more)``; 名字排序, 超出上限只报数量。"""
    ordered = sorted(str(name) for name in names)
    total = len(ordered)
    if total == 0:
        return f"{label}: (none)"
    shown = ordered[:MAX_NAME_HINTS]
    suffix = f" ... (and {total - len(shown)} more)" if total > len(shown) else ""
    return f"{label} ({total}): {', '.join(shown)}{suffix}"


# ---------------------------------------------------------------------- 窗口 / 场景


def resolve_required_window(tool_name: str) -> Window | str:
    """主线程调用 (Provider 对 requires_window 工具的预检): 返回窗口, 或错误文案。

    后台模式与"无任何窗口"分别给出不同提示; 拿到的窗口经 ToolContext.window
    交给 handler, handler 不再重复解析。
    """
    import bpy  # Blender 专有, 惰性

    if bpy.app.background:
        return (
            f"{tool_name} needs an interactive Blender window "
            "(not available in background mode)"
        )
    window = resolve_window()
    if window is None:
        return f"{tool_name} needs an active Blender window (none is open)"
    return window


def resolve_window() -> Window | None:
    """主线程调用: 优先 bpy.context.window, 否则窗口管理器的第一个窗口。

    bpy.app.timers 回调里的 context 不保证带 window; 用 window_manager 兜底
    后, 调用方再以 temp_override(window=...) 给算子补上下文。
    """
    import bpy  # Blender 专有, 惰性

    window = bpy.context.window
    if window is not None:
        return window
    windows = bpy.context.window_manager.windows
    for candidate in windows:
        return candidate
    return None


def iter_id_collections() -> list[tuple[str, bpy_prop_collection[ID]]]:
    """主线程调用: bpy.data 上全部 ID 集合 (identifier, collection), 按名排序。

    用 RNA 属性表 (type == "COLLECTION") 枚举, 不用 dir()+getattr; 集合本身经
    path_resolve 取得, 随 Blender 版本自动包含新增的 ID 类型。
    """
    import bpy  # Blender 专有, 惰性

    found: list[tuple[str, bpy_prop_collection[ID]]] = []
    for prop in bpy.data.bl_rna.properties:
        if prop.type != "COLLECTION":
            continue
        identifier = str(prop.identifier)
        try:
            collection = bpy.data.path_resolve(identifier)
        except (ValueError, RuntimeError):
            continue
        # path_resolve 的静态返回类型是任意 bpy_prop; COLLECTION 属性解析出的一定是集合。
        if not isinstance(collection, bpy.types.bpy_prop_collection):
            continue
        found.append((identifier, collection))
    found.sort(key=lambda item: item[0])
    return found


def data_collection(identifier: str) -> bpy_prop_collection[ID]:
    """主线程调用: 按 RNA 标识取 bpy.data 上的 ID 集合 (materials / images / node_groups ...)。"""
    import bpy  # Blender 专有, 惰性

    collection = bpy.data.path_resolve(identifier)
    if not isinstance(collection, bpy.types.bpy_prop_collection):
        raise KeyError(identifier)
    return collection


def node_base_property_identifiers() -> frozenset[str]:
    """主线程调用: bpy.types.Node 自身的 RNA 属性名 (name / location / mute ...), 供区分节点专有属性。"""
    import bpy  # Blender 专有, 惰性

    return frozenset(str(prop.identifier) for prop in bpy.types.Node.bl_rna.properties)


def new_action(name: str) -> Action:
    """主线程调用: 新建 Action 数据块。"""
    import bpy  # Blender 专有, 惰性

    return bpy.data.actions.new(name)


def rna_enum_identifiers(struct_name: str, property_name: str) -> tuple[str, ...]:
    """主线程调用: Modifier / Constraint / RenderSettings 某个枚举属性的全部 identifier (如 ``type``)。

    动态枚举 (如 ``RenderSettings.engine``) 在没有上下文时可能为空元组, 调用方自行回退。
    """
    import bpy  # Blender 专有, 惰性

    structs = {
        "Modifier": bpy.types.Modifier,
        "Constraint": bpy.types.Constraint,
        "RenderSettings": bpy.types.RenderSettings,
    }
    prop = structs[struct_name].bl_rna.properties[property_name]
    return tuple(str(item.identifier) for item in prop.enum_items)  # pyright: ignore[reportAttributeAccessIssue]


def new_world(name: str) -> World:
    """主线程调用: 新建启用节点的 World 数据块。"""
    import bpy  # Blender 专有, 惰性

    world = bpy.data.worlds.new(name)
    world.use_nodes = True
    return world


def run_object_operator(name: str, objects: Sequence[Object], active: Object, **properties: str | bool | float) -> None:
    """主线程调用: 在临时上下文里对给定对象跑 ``bpy.ops.object.<name>``。

    对象类操作 (modifier_apply / join / origin_set / transform_apply / convert /
    shade_auto_smooth) 只看 context 的 object / selected_editable_objects, 不需要
    窗口; 在 Agent 的 undo operator 内嵌套调用时同属外层那一个 Undo 步骤。
    operator 失败 (poll 不通过或执行报错) 抛 RuntimeError, 由调用方翻译成工具错误。
    """
    import bpy  # Blender 专有, 惰性

    call = bpy.ops.object.__getattribute__(name)
    selection = list(objects)
    with bpy.context.temp_override(
        object=active,
        active_object=active,
        selected_objects=selection,
        selected_editable_objects=selection,
    ):
        result = call(**properties)
    if "FINISHED" not in result:
        raise RuntimeError(f"bpy.ops.object.{name} returned {sorted(result)}")


def shade_mesh(mesh: Mesh, smooth: bool) -> None:
    """主线程调用: 整个网格平滑 / 平直着色 (4.1+ 的 Mesh.shade_smooth / shade_flat)。"""
    if smooth:
        mesh.shade_smooth()
    else:
        mesh.shade_flat()


def bmesh_cleanup(mesh: Mesh, *, merge_distance: float | None, recalc_normals: bool, inside: bool) -> dict[str, int]:
    """主线程调用: 用 bmesh 合并重叠顶点 / 重算法线; 返回顶点与面数变化。"""
    import bmesh  # Blender 专有, 惰性

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        before = {"vertices": len(bm.verts), "faces": len(bm.faces)}
        if merge_distance is not None:
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge_distance)
        if recalc_normals:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            if inside:
                bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        after = {"vertices": len(bm.verts), "faces": len(bm.faces)}
    finally:
        bm.free()
    mesh.update()
    return {
        "vertices_before": before["vertices"],
        "vertices_after": after["vertices"],
        "faces_before": before["faces"],
        "faces_after": after["faces"],
    }


def active_collection(view_layer: ViewLayer) -> Collection:
    """主线程调用: 视图层当前活动的集合 (新对象默认落点), 兜底到场景根集合。"""
    layer_collection = view_layer.active_layer_collection
    if layer_collection is not None and layer_collection.collection is not None:
        return layer_collection.collection
    return view_layer.layer_collection.collection


def new_primitive_mesh(
    name: str,
    primitive: str,
    *,
    size: float,
    segments: int,
    rings: int,
    subdivisions: int,
) -> Mesh:
    """主线程调用: 用 bmesh 生成基本体网格 (不经 operator, 不改选择与活动对象)。

    ``size`` 是整体尺寸 (立方体边长 / 球体直径 / 圆柱直径与高); 与
    ``bpy.ops.mesh.primitive_*_add`` 的 size / radius 语义保持一致。
    """
    import bmesh  # Blender 专有, 惰性
    import bpy

    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    try:
        radius = size / 2.0
        if primitive == "cube":
            bmesh.ops.create_cube(bm, size=size)
        elif primitive == "plane":
            bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=radius)
        elif primitive == "uv_sphere":
            bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=rings, radius=radius)
        elif primitive == "ico_sphere":
            bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius)
        elif primitive == "cylinder":
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=radius, radius2=radius, depth=size)
        elif primitive == "cone":
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments, radius1=radius, radius2=0.0, depth=size)
        elif primitive == "circle":
            bmesh.ops.create_circle(bm, cap_ends=False, segments=segments, radius=radius)
        elif primitive == "monkey":
            bmesh.ops.create_monkey(bm)
            bmesh.ops.scale(bm, vec=(radius, radius, radius), verts=bm.verts)
        else:
            raise ValueError(f"unknown mesh primitive: {primitive}")
        bm.to_mesh(mesh)
    finally:
        bm.free()
    return mesh


def resolve_scene_and_view_layer() -> tuple[Scene, ViewLayer]:
    """主线程调用: (scene, view_layer), 依次取 context → 窗口 → 首个场景。

    timer 上下文通常带 scene / view_layer; 后台模式没有窗口但 context.scene
    仍有值; 最后的兜底保证工具在任何模式下都有确定的场景可读。
    """
    import bpy  # Blender 专有, 惰性

    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    if scene is not None and view_layer is not None:
        return scene, view_layer
    window = resolve_window()
    if window is not None:
        return window.scene, window.view_layer
    scene = bpy.data.scenes[0]
    return scene, scene.view_layers[0]


def current_mode() -> str:
    """Return the active object's mode without another host-module import."""
    _scene, view_layer = resolve_scene_and_view_layer()
    active = view_layer.objects.active
    return str(active.mode) if active is not None else "OBJECT"


# ---------------------------------------------------------------------- 图片打包


_IMAGE_MIME_BY_SUFFIX: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

IMAGE_SUFFIXES: tuple[str, ...] = tuple(_IMAGE_MIME_BY_SUFFIX)


class ImageOps(Protocol):
    """pack_image 需要的两个图像操作 (由 utils.image_processor.ImageProcessor 提供)。"""

    def get_image_size(self, filepath: str) -> tuple[int, int] | None: ...

    def resize_by_max_dimension(
        self,
        input_path: str,
        output_path: str,
        max_dimension: int | None = None,
    ) -> bool: ...


def image_ops() -> ImageOps:
    """默认图像实现; 惰性导入, 因 image_processor 顶层 import OpenImageIO (仅 Blender 内有)。"""
    from .....utils.image_processor import ImageProcessor

    return ImageProcessor


def image_size_limit(requested: int) -> int:
    """0 → 默认上限; 其余夹在 [MIN_IMAGE_BYTES_LIMIT, MAX_IMAGE_BYTES_LIMIT]。"""
    if requested <= 0:
        return MAX_IMAGE_BYTES
    return max(MIN_IMAGE_BYTES_LIMIT, min(int(requested), MAX_IMAGE_BYTES_LIMIT))


def pack_image(
    path: Path,
    *,
    size_limit: int,
    pixel_size: float = 1.0,
    ops: ImageOps | None = None,
    work_dir: Path | None = None,
) -> tuple[MCPImage, str] | str:
    """把磁盘图片缩到模型可用的体积后打包为 MCPImage。

    步骤: HiDPI 先按 pixel_size 归一到逻辑像素 → 长边不超过 MAX_IMAGE_DIMENSION
    → 文件仍超 size_limit 就长边减半重试, 直到达标或短边 ≤ MIN_IMAGE_EDGE。
    缩放产物写进 work_dir (None 时为 path 同目录); 调用方负责删除该临时目录,
    path 位于用户目录 (渲染输出) 时必须传独立的 work_dir 以免留下 *_rN 副本。
    返回 (image, "WxH px, N bytes") 或错误文案。
    """
    mime = _IMAGE_MIME_BY_SUFFIX.get(path.suffix.lower())
    if mime is None:
        return f"Unsupported image format for inline preview: {path.suffix or '(no suffix)'}"
    if not path.is_file():
        return f"Image file was not created: {path}"
    ops = ops if ops is not None else image_ops()
    size = ops.get_image_size(str(path))
    if size is None:
        return f"Could not read image {path.name}"
    width, height = size
    longest = max(width, height)
    target = MAX_IMAGE_DIMENSION
    if pixel_size > 1.0:
        target = min(target, max(MIN_IMAGE_EDGE, int(round(longest / pixel_size))))
    scratch = work_dir if work_dir is not None else path.parent
    current = path
    step = 0
    if longest > target:
        step += 1
        resized = _resize_step(ops, current, target, step, scratch)
        if isinstance(resized, str):
            return resized
        current, (width, height) = resized
    while current.stat().st_size > size_limit and min(width, height) > MIN_IMAGE_EDGE:
        step += 1
        resized = _resize_step(ops, current, max(MIN_IMAGE_EDGE, max(width, height) // 2), step, scratch)
        if isinstance(resized, str):
            return resized
        current, (width, height) = resized
    payload = current.read_bytes()
    image = MCPImage(data=base64.b64encode(payload).decode("ascii"), mime_type=mime)
    return image, f"{width}x{height} px, {len(payload)} bytes"


def _resize_step(
    ops: ImageOps,
    source: Path,
    max_dimension: int,
    step: int,
    scratch: Path,
) -> tuple[Path, tuple[int, int]] | str:
    target = scratch / f"{source.stem}_r{step}{source.suffix}"
    if not ops.resize_by_max_dimension(str(source), str(target), max_dimension):
        return f"Failed to downscale {source.name} to {max_dimension} px"
    size = ops.get_image_size(str(target))
    if size is None or not target.is_file():
        return f"Failed to read downscaled image {target.name}"
    return target, size


# ---------------------------------------------------------------------- 版本差异


_EEVEE_ENGINES: frozenset[str] = frozenset({"BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"})


def is_eevee(engine: str) -> bool:
    """EEVEE 标识 4.2 为 BLENDER_EEVEE_NEXT, 5.0 起改回 BLENDER_EEVEE; 两者都算。"""
    return engine in _EEVEE_ENGINES


def blender_version() -> tuple[int, int, int]:
    """主线程调用; 工具内不直接读 bpy.app.version。"""
    import bpy  # Blender 专有, 惰性

    parts = tuple(int(part) for part in bpy.app.version[:3])
    padded = (parts + (0, 0, 0))[:3]
    return (padded[0], padded[1], padded[2])


def max_id_name_bytes() -> int:
    """主线程调用: 当前 Blender 的 ID 名 UTF-8 字节上限 (5.0 起 255, 之前 63)。"""
    return 255 if blender_version() >= (5, 0, 0) else 63


JobType = Literal["RENDER", "RENDER_PREVIEW", "OBJECT_BAKE", "COMPOSITE", "SHADER_COMPILATION"]


def job_running(job_type: JobType) -> bool | None:
    """主线程调用: ``bpy.app.is_job_running`` 的结果; 该 API 不存在时返回 None。

    job_type 取 ``rna_enum_wm_job_type_items``; 调用方 (渲染完成判定) 收到 None 时
    退回"输出文件存在且 mtime 稳定"。
    """
    import bpy  # Blender 专有, 惰性

    try:
        return bool(bpy.app.is_job_running(job_type))
    except AttributeError:
        return None


__all__ = [
    "APPROVAL_DETAIL_CHARS",
    "DEFAULT_MAX_OBJECTS",
    "ImageOps",
    "JobType",
    "MAX_DATA_CHARS",
    "MAX_IMAGE_BYTES",
    "MAX_IMAGE_BYTES_LIMIT",
    "MAX_IMAGE_DIMENSION",
    "MAX_NAME_HINTS",
    "MAX_OBJECTS_LIMIT",
    "MAX_TEXT_CHARS",
    "MIN_IMAGE_BYTES_LIMIT",
    "MIN_IMAGE_EDGE",
    "active_collection",
    "blender_version",
    "cap_text",
    "current_mode",
    "data_collection",
    "dumps",
    "floats",
    "image_ops",
    "IMAGE_SUFFIXES",
    "image_size_limit",
    "max_id_name_bytes",
    "is_eevee",
    "iter_id_collections",
    "job_running",
    "name_hints",
    "new_action",
    "new_primitive_mesh",
    "node_base_property_identifiers",
    "pack_image",
    "resolve_required_window",
    "resolve_scene_and_view_layer",
    "resolve_window",
    "rna_enum_identifiers",
    "rna_identifier",
    "to_jsonable",
]
