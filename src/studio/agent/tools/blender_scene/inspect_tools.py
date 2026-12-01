"""场景检查工具 (blender.inspect): 对象树摘要、单对象详情、窗口布局 JSON。

三个 handler 都在 Blender 主线程执行, 只读, 不改任何数据。与官方 blender_mcp
同名工具的差异见 implementation_plan §4.1: 对象树有起点与数量上限、旋转按
rotation_mode 返回、修改器/约束带关键参数、布局 JSON 同时给 type 与 ui_type。

模块顶层不 import bpy (惰性, 仓库对 Blender 专有模块的既有例外)。
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import runtime
from .spec import (
    INSPECT_ACTION,
    ToolContext,
    ToolOutcome,
    ToolSpec,
    boolean_param,
    int_arg,
    integer_param,
    object_schema,
    string_param,
)

if TYPE_CHECKING:
    from bpy.types import (
        Area,
        Constraint,
        LayerCollection,
        Mesh,
        Modifier,
        Object,
        Space,
        ViewLayer,
        bpy_struct,
    )

GET_OBJECTS_SUMMARY = "get_objects_summary"
GET_OBJECT_DETAIL_SUMMARY = "get_object_detail_summary"
GET_WINDOW_LAYOUT_JSON = "get_screenshot_of_window_as_json"

# 布局 JSON 中 selected_objects 的列表上限; 超出只给 selected_count。
_MAX_SELECTED_LISTED = 100
# 对象详情里 children 的列表上限 (CAD/建筑导入常见上千子对象); 超出部分只计数,
# 否则 30k 字符的 cap_text 会把 JSON 切成非法文本。
_MAX_CHILDREN_LISTED = 200
# get_objects_summary 分页 offset 的 schema 上限 (只防荒谬值)。
_MAX_OFFSET = 1_000_000
# 装箱后再追加的统计字段 + hint 所需的余量。
_STATS_RESERVE_CHARS = 600

# 修改器摘要: 每类型 1-3 个关键 RNA 属性, 经 path_resolve 读取 (不用 getattr)。
_MODIFIER_SUMMARY_FIELDS: dict[str, tuple[str, ...]] = {
    "SUBSURF": ("levels", "render_levels"),
    "MULTIRES": ("levels", "render_levels"),
    "ARRAY": ("fit_type", "count"),
    "MIRROR": ("use_axis", "mirror_object"),
    "BOOLEAN": ("operation", "operand_type", "object"),
    "NODES": ("node_group",),
    "BEVEL": ("width", "segments"),
    "SOLIDIFY": ("thickness", "offset"),
    "ARMATURE": ("object",),
    "SHRINKWRAP": ("target", "wrap_method"),
    "DISPLACE": ("strength", "texture"),
    "DECIMATE": ("decimate_type", "ratio"),
    "WELD": ("merge_threshold",),
    "SMOOTH": ("factor", "iterations"),
    "WIREFRAME": ("thickness",),
    "SCREW": ("angle", "steps"),
    "REMESH": ("mode", "voxel_size"),
    "CURVE": ("object", "deform_axis"),
    "LATTICE": ("object",),
    "HOOK": ("object",),
    "DATA_TRANSFER": ("object",),
    "MASK": ("vertex_group",),
    "CAST": ("cast_type", "factor"),
    "SIMPLE_DEFORM": ("deform_method", "angle", "factor"),
    "SURFACE_DEFORM": ("target",),
    "MESH_DEFORM": ("object",),
    "WARP": ("object_from", "object_to"),
    "TRIANGULATE": ("quad_method",),
    "EDGE_SPLIT": ("split_angle",),
    "WEIGHTED_NORMAL": ("mode",),
    "VERTEX_WEIGHT_MIX": ("vertex_group_a", "vertex_group_b"),
    "VERTEX_WEIGHT_PROXIMITY": ("vertex_group", "target"),
    "PARTICLE_SYSTEM": ("particle_system",),
}


# ---------------------------------------------------------------------- 通用 helper


def _short_value(value: object) -> str:
    """修改器/约束摘要里的紧凑值文本。"""
    jsonable = runtime.to_jsonable(value)
    if isinstance(jsonable, dict):
        name = jsonable.get("name")
        return str(name) if name is not None else str(jsonable.get("__type__", "?"))
    if isinstance(jsonable, float):
        return f"{jsonable:.4g}"
    if isinstance(jsonable, list):
        return "[" + ", ".join(_short_value(item) for item in jsonable) + "]"
    return str(jsonable)


def _property_summary(struct: bpy_struct, fields: tuple[str, ...]) -> str:
    """按 RNA 属性名读取 struct 的若干属性; 缺失 (版本差异) 的属性静默跳过。"""
    properties = struct.bl_rna.properties
    parts: list[str] = []
    for field in fields:
        if field not in properties:
            continue
        try:
            value = struct.path_resolve(field)
        except (ValueError, RuntimeError):
            continue
        parts.append(f"{field}={_short_value(value)}")
    return ", ".join(parts)


# ---------------------------------------------------------------------- get_objects_summary


@dataclass
class _LayerNode:
    """一次采集的 LayerCollection 快照: 对象与子集合都按名排序, 之后可反复渲染。"""

    layer: LayerCollection
    excluded: bool
    objects: list[Object]
    children: list["_LayerNode"]

    @property
    def object_total(self) -> int:
        """子树内对象条目总数 (链接到多个集合的对象按出现次数计)。"""
        return len(self.objects) + sum(child.object_total for child in self.children)


def _collect_nodes(layer: LayerCollection, *, parent_excluded: bool) -> _LayerNode:
    excluded = parent_excluded or bool(layer.exclude)
    return _LayerNode(
        layer=layer,
        excluded=excluded,
        # Generation placeholder objects are not the user's scene: where a result will land, not an object.
        objects=sorted((obj for obj in layer.collection.objects if not runtime.is_placeholder(obj)),
                       key=lambda item: item.name),
        children=[
            _collect_nodes(child, parent_excluded=excluded)
            for child in sorted(layer.children, key=lambda item: item.collection.name)
            if not runtime.is_placeholder(child.collection)
        ],
    )


def _tree_depth(node: _LayerNode) -> int:
    return 1 + max((_tree_depth(child) for child in node.children), default=-1)


class _Window:
    """对象条目窗口 [offset, offset + limit): 先跳过 offset 条, 再收最多 limit 条。

    遍历顺序 = 深度优先、集合内对象按名、子集合按名; 折叠节点不参与, 所以
    visible_total 是 offset 的有效取值域。
    """

    def __init__(self, offset: int, limit: int) -> None:
        self.skip = max(0, offset)
        self.remaining = max(0, limit)
        self.listed = 0
        self.visible_total = 0

    def slice(self, count: int) -> tuple[int, int]:
        """一个含 count 个对象的集合应列出的下标区间 [start, end)。"""
        self.visible_total += count
        start = min(self.skip, count)
        self.skip -= start
        take = min(count - start, self.remaining)
        self.remaining -= take
        self.listed += take
        return start, start + take


def _iter_layer_collections(layer: LayerCollection) -> Iterator[LayerCollection]:
    yield layer
    for child in layer.children:
        yield from _iter_layer_collections(child)


def _find_layer_collection(root: LayerCollection, name: str) -> LayerCollection | None:
    for layer in _iter_layer_collections(root):
        if layer.collection.name == name:
            return layer
    return None


def _object_entry(obj: Object, view_layer: ViewLayer, *, in_view_layer: bool) -> dict[str, object]:
    entry: dict[str, object] = {
        "name": obj.name,
        "type": obj.type,
        "parent": obj.parent.name if obj.parent is not None else None,
        "data_name": obj.data.name if obj.data is not None else None,
    }
    if in_view_layer:
        entry["selected"] = obj.select_get(view_layer=view_layer)
        entry["visible"] = obj.visible_get(view_layer=view_layer)
        entry["hidden_in_view_layer"] = obj.hide_get(view_layer=view_layer)
    else:
        # 被排除集合里的对象没有 Base: Blender 4.1+ 的 select_get / hide_get /
        # visible_get 对它们静默返回 False 而不报错, 所以按集合排除状态显式给 None。
        entry["selected"] = False
        entry["visible"] = False
        entry["hidden_in_view_layer"] = None
    if obj.instance_type == "COLLECTION" and obj.instance_collection is not None:
        entry["instance_collection"] = obj.instance_collection.name
    return entry


def _render_node(
    node: _LayerNode,
    view_layer: ViewLayer,
    window: _Window,
    depth_left: int,
) -> dict[str, object]:
    """depth_left >= 0 渲染完整节点 (对象窗口 + 子集合); < 0 只留名字、exclude 与计数。"""
    collection = node.layer.collection
    entry: dict[str, object] = {
        "name": collection.name,
        "exclude": bool(node.layer.exclude),
    }
    if depth_left < 0:
        entry["collapsed"] = True
        entry["subtree_objects"] = node.object_total
        entry["child_collections"] = len(node.children)
        return entry
    entry["hide_viewport"] = bool(collection.hide_viewport)
    entry["hidden_in_view_layer"] = bool(node.layer.hide_viewport)
    entry["object_count"] = len(node.objects)
    start, end = window.slice(len(node.objects))
    entry["objects"] = [
        _object_entry(obj, view_layer, in_view_layer=not node.excluded)
        for obj in node.objects[start:end]
    ]
    omitted = len(node.objects) - (end - start)
    if omitted:
        entry["omitted_objects"] = omitted
    entry["children"] = [
        _render_node(child, view_layer, window, depth_left - 1) for child in node.children
    ]
    return entry


def _render_tree(tree: _LayerNode, view_layer: ViewLayer, window: _Window, depth: int) -> dict[str, object]:
    """depth 层以内完整, 再下一层折叠为名字 + 计数; depth < 0 时连子集合名也只留聚合计数。"""
    root = _render_node(tree, view_layer, window, max(depth, 0))
    if depth < 0:
        root["children"] = []
        root["collapsed_children"] = len(tree.children)
        root["collapsed_objects"] = sum(child.object_total for child in tree.children)
    return root


def _fit_summary(
    header: dict[str, object],
    tree: _LayerNode,
    view_layer: ViewLayer,
    *,
    offset: int,
    limit: int,
) -> tuple[dict[str, object], _Window, bool]:
    """把 header + 集合树装进 runtime.MAX_DATA_CHARS。

    先保证集合骨架放得下 (放不下就从最深层起折叠), 再按实测条目长度收缩对象
    窗口。返回 (payload, window, collapsed); 序列化后的 payload 不超预算, 所以
    结果永远是完整 JSON, 不靠 cap_text 切字符串。
    """
    budget = runtime.MAX_DATA_CHARS - _STATS_RESERVE_CHARS
    max_depth = _tree_depth(tree)
    depth = max_depth
    while True:
        payload = dict(header)
        payload["collections"] = [_render_tree(tree, view_layer, _Window(offset, 0), depth)]
        skeleton_size = len(runtime.dumps(payload))
        if skeleton_size <= budget or depth < 0:
            break
        depth -= 1
    collapsed = depth < max_depth

    while True:
        window = _Window(offset, limit)
        payload = dict(header)
        payload["collections"] = [_render_tree(tree, view_layer, window, depth)]
        size = len(runtime.dumps(payload))
        if size <= budget or window.listed == 0:
            return payload, window, collapsed
        # 用本轮实测的平均条目长度估算能放下的条目数; 至少减一条, 保证收敛。
        per_entry = max(1.0, (size - skeleton_size) / window.listed)
        estimate = int((budget - skeleton_size) / per_entry)
        limit = min(window.listed - 1, max(0, estimate))


def get_objects_summary(args: dict[str, object], _context: ToolContext) -> ToolOutcome:
    import bpy  # Blender 专有, 惰性

    scene, view_layer = runtime.resolve_scene_and_view_layer()
    root = view_layer.layer_collection
    start_name = str(args["collection"])
    start = root
    if start_name:
        start = _find_layer_collection(root, start_name)
        if start is None:
            names = (layer.collection.name for layer in _iter_layer_collections(root))
            return ToolOutcome.error(
                f"Collection '{start_name}' is not in view layer '{view_layer.name}'. "
                + runtime.name_hints(names, label="Collections")
            )
    offset = int_arg(args, "offset")
    tree = _collect_nodes(start, parent_excluded=False)
    window = runtime.resolve_window()
    active = view_layer.objects.active
    header: dict[str, object] = {
        "scene": scene.name,
        "view_layer": view_layer.name,
        "active_workspace": window.workspace.name if window is not None else None,
        "active_object": active.name if active is not None else None,
        "object_mode": bpy.context.mode if active is not None else None,
        "camera": scene.camera.name if scene.camera is not None else None,
        "frame_current": scene.frame_current,
        "unit_system": scene.unit_settings.system,
        "unit_scale": scene.unit_settings.scale_length,
    }
    data, page, collapsed = _fit_summary(
        header, tree, view_layer, offset=offset, limit=int_arg(args, "max_objects")
    )
    end = offset + page.listed
    next_offset = end if end < page.visible_total else None
    data["total_objects"] = tree.object_total
    data["listed_objects"] = page.listed
    data["offset"] = offset
    data["next_offset"] = next_offset
    data["truncated"] = next_offset is not None or collapsed
    hints: list[str] = []
    if next_offset is not None:
        hints.append(
            f"Listed object entries {offset}-{end - 1} of {page.visible_total}. Call again with "
            f"offset={next_offset} for the next page, or collection='<name>' to drill into one collection."
        )
    elif offset and page.listed == 0:
        hints.append(f"offset={offset} is past the end; only {page.visible_total} object entries exist.")
    if collapsed:
        hints.append(
            "Deep collections are collapsed to counts to fit the output budget; call again with "
            "collection='<name>' to expand one."
        )
    if hints:
        data["hint"] = " ".join(hints)
    return ToolOutcome(data=data)


# ---------------------------------------------------------------------- get_object_detail_summary


def _rotation_fields(obj: Object) -> dict[str, object]:
    mode = str(obj.rotation_mode)
    if mode == "QUATERNION":
        return {
            "rotation_mode": mode,
            "rotation": runtime.floats(obj.rotation_quaternion),
            "rotation_format": "quaternion [w, x, y, z]",
        }
    if mode == "AXIS_ANGLE":
        return {
            "rotation_mode": mode,
            "rotation": runtime.floats(obj.rotation_axis_angle),
            "rotation_format": "axis-angle [angle_radians, x, y, z]",
        }
    return {
        "rotation_mode": mode,
        "rotation": runtime.floats(obj.rotation_euler),
        "rotation_format": f"euler {mode} radians",
    }


def _visibility(obj: Object, view_layer: ViewLayer) -> dict[str, object]:
    # 不在视图层 (其他场景, 或所在集合被排除) 的对象没有 Base: hide_get / visible_get
    # 对它们静默返回 False 而不报错, 所以先按视图层对象集合显式判定归属。
    in_view_layer = obj.name in view_layer.objects
    info: dict[str, object] = {
        "hide_viewport": bool(obj.hide_viewport),
        "hide_render": bool(obj.hide_render),
        "hide_select": bool(obj.hide_select),
        "in_view_layer": in_view_layer,
    }
    if in_view_layer:
        info["hidden_in_view_layer"] = obj.hide_get(view_layer=view_layer)
        info["visible"] = obj.visible_get(view_layer=view_layer)
    else:
        info["hidden_in_view_layer"] = None
        info["visible"] = None
    return info


def _modifier_entry(modifier: Modifier) -> dict[str, object]:
    kind = str(modifier.type)
    return {
        "name": modifier.name,
        "type": kind,
        "show_viewport": bool(modifier.show_viewport),
        "show_render": bool(modifier.show_render),
        "summary": _property_summary(modifier, _MODIFIER_SUMMARY_FIELDS.get(kind, ())),
    }


def _constraint_entry(constraint: Constraint) -> dict[str, object]:
    entry: dict[str, object] = {
        "name": constraint.name,
        "type": constraint.type,
        "enabled": bool(constraint.enabled),
    }
    if "target" in constraint.bl_rna.properties:
        # 只有部分约束子类型有 target; 已按 RNA 属性表判定, stub 的基类 Constraint 上没有。
        target = constraint.target  # pyright: ignore[reportAttributeAccessIssue]
        entry["target"] = target.name if target is not None else None
    return entry


def _mesh_stats(mesh: Mesh) -> dict[str, object]:
    return {
        "vertices": len(mesh.vertices),
        "edges": len(mesh.edges),
        "polygons": len(mesh.polygons),
        "uv_layers": [layer.name for layer in mesh.uv_layers],
        "color_attributes": [attribute.name for attribute in mesh.color_attributes],
        "evaluated": False,
    }


def get_object_detail_summary(args: dict[str, object], _context: ToolContext) -> ToolOutcome:
    import bpy  # Blender 专有, 惰性

    name = str(args["name"])
    # 按名查找用 in + []: bpy_prop_collection.get 在 stub 里返回类型退化为 None。
    if name not in bpy.data.objects:
        return ToolOutcome.error(
            f"Object '{name}' not found. "
            + runtime.name_hints(bpy.data.objects.keys(), label="Objects")
        )
    obj = bpy.data.objects[name]
    _scene, view_layer = runtime.resolve_scene_and_view_layer()
    data_block = obj.data
    data: dict[str, object] = {
        "name": obj.name,
        "type": obj.type,
        "data_name": data_block.name if data_block is not None else None,
        "data_type": runtime.rna_identifier(data_block) if data_block is not None else None,
        "location": runtime.floats(obj.location),
    }
    data.update(_rotation_fields(obj))
    data["scale"] = runtime.floats(obj.scale)
    data["dimensions"] = runtime.floats(obj.dimensions)
    if bool(args["include_world_matrix"]):
        data["matrix_world"] = [runtime.floats(row) for row in obj.matrix_world]
    data["parent"] = obj.parent.name if obj.parent is not None else None
    if obj.parent is not None:
        data["parent_type"] = obj.parent_type
    children = sorted(child.name for child in obj.children)
    data["children"] = children[:_MAX_CHILDREN_LISTED]
    data["child_count"] = len(children)
    if len(children) > _MAX_CHILDREN_LISTED:
        data["children_omitted"] = len(children) - _MAX_CHILDREN_LISTED
    data["modifiers"] = [_modifier_entry(modifier) for modifier in obj.modifiers]
    data["constraints"] = [_constraint_entry(constraint) for constraint in obj.constraints]
    data["materials"] = [
        slot.material.name if slot.material is not None else None for slot in obj.material_slots
    ]
    data["material_slot_count"] = len(obj.material_slots)
    data["visibility"] = _visibility(obj, view_layer)
    data["collections"] = [collection.name for collection in obj.users_collection]
    data["custom_property_keys"] = sorted(str(key) for key in obj.keys())
    text = ""
    if isinstance(data_block, bpy.types.Mesh):
        data["mesh"] = _mesh_stats(data_block)
        text = "Mesh counts are from the unevaluated mesh datablock (modifiers not applied)."
    return ToolOutcome(text=text, data=data)


# ---------------------------------------------------------------------- get_screenshot_of_window_as_json


def _space_summary(space: Space | None) -> dict[str, object]:
    """按 space.type 分派到子类属性; stub 无法据 type 收窄到 SpaceView3D 等子类, 故逐行标注。"""
    if space is None:
        return {}
    kind = str(space.type)
    if kind == "VIEW_3D":
        summary: dict[str, object] = {
            "shading_type": space.shading.type,  # pyright: ignore[reportAttributeAccessIssue]
            "show_overlays": bool(space.overlay.show_overlays),  # pyright: ignore[reportAttributeAccessIssue]
        }
        region_3d = space.region_3d  # pyright: ignore[reportAttributeAccessIssue]
        if region_3d is not None:
            summary["view_perspective"] = region_3d.view_perspective
            summary["view_location"] = runtime.floats(region_3d.view_location)
            summary["view_distance"] = float(region_3d.view_distance)
            summary["is_camera_view"] = region_3d.view_perspective == "CAMERA"
        return summary
    if kind == "PROPERTIES":
        return {"context": space.context}  # pyright: ignore[reportAttributeAccessIssue]
    if kind == "OUTLINER":
        return {"display_mode": space.display_mode}  # pyright: ignore[reportAttributeAccessIssue]
    if kind == "TEXT_EDITOR":
        text = space.text  # pyright: ignore[reportAttributeAccessIssue]
        return {"text_name": text.name if text is not None else None}
    if kind == "NODE_EDITOR":
        node_tree = space.node_tree  # pyright: ignore[reportAttributeAccessIssue]
        return {
            "tree_type": space.tree_type,  # pyright: ignore[reportAttributeAccessIssue]
            "node_tree_name": node_tree.name if node_tree is not None else None,
        }
    if kind == "IMAGE_EDITOR":
        image = space.image  # pyright: ignore[reportAttributeAccessIssue]
        return {
            "image_name": image.name if image is not None else None,
            "mode": space.mode,  # pyright: ignore[reportAttributeAccessIssue]
        }
    return {}


def _area_entry(area: Area) -> dict[str, object]:
    return {
        "type": area.type,
        "ui_type": area.ui_type,
        "x": int(area.x),
        "y": int(area.y),
        "width": int(area.width),
        "height": int(area.height),
        "space": _space_summary(area.spaces.active),
        "regions": [
            {
                "type": region.type,
                "x": int(region.x),
                "y": int(region.y),
                "width": int(region.width),
                "height": int(region.height),
            }
            for region in area.regions
            if region.width > 0 and region.height > 0
        ],
    }


def get_screenshot_of_window_as_json(_args: dict[str, object], context: ToolContext) -> ToolOutcome:
    import bpy  # Blender 专有, 惰性

    window = context.require_window()
    view_layer = window.view_layer
    active = view_layer.objects.active
    selected: list[dict[str, object]] = []
    selected_count = 0
    for obj in view_layer.objects:
        if not obj.select_get(view_layer=view_layer):
            continue
        selected_count += 1
        if len(selected) < _MAX_SELECTED_LISTED:
            selected.append({"name": obj.name, "type": obj.type})
    data: dict[str, object] = {
        "window": {
            "width": int(window.width),
            "height": int(window.height),
            "screen": window.screen.name,
            "workspace": window.workspace.name,
            "scene": window.scene.name,
            "view_layer": view_layer.name,
        },
        "areas": [_area_entry(area) for area in window.screen.areas],
        "active_object": (
            {
                "name": active.name,
                "type": active.type,
                "mode": active.mode,
                "location": runtime.floats(active.location),
            }
            if active is not None
            else None
        ),
        "selected_objects": selected,
        "selected_count": selected_count,
        "workspaces": [workspace.name for workspace in bpy.data.workspaces],
    }
    return ToolOutcome(data=data)


# ---------------------------------------------------------------------- 工具表


SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=GET_OBJECTS_SUMMARY,
        description=(
            "Summarize the current scene as a tree of collections and objects from the "
            "active view layer: per collection its exclude/hide flags and object_count, "
            "objects (name, type, parent, data name, selected/visible/hidden) and child "
            "collections; plus scene, active object and mode, camera, frame and units. "
            "Read-only. Start here before touching anything. The collection tree is always "
            "complete; object entries are one page of at most max_objects in depth-first "
            "name order, further bounded by the output budget (roughly 150-200 entries). "
            "When truncated, continue with offset=next_offset, or drill into one collection "
            "with collection='<name>'."
        ),
        parameters=object_schema(
            {
                "collection": string_param(
                    "Collection name to start from (must be in the active view layer). "
                    "Empty = the scene root collection.",
                    default="",
                ),
                "max_objects": integer_param(
                    "Maximum number of object entries in this page.",
                    minimum=1,
                    maximum=runtime.MAX_OBJECTS_LIMIT,
                    default=runtime.DEFAULT_MAX_OBJECTS,
                ),
                "offset": integer_param(
                    "Skip this many object entries (depth-first order) before listing; pass "
                    "next_offset from the previous call to page through a large scene.",
                    minimum=0,
                    maximum=_MAX_OFFSET,
                    default=0,
                ),
            }
        ),
        action=INSPECT_ACTION,
        handler=get_objects_summary,
        approval_title="Summarize scene objects",
    ),
    ToolSpec(
        name=GET_OBJECT_DETAIL_SUMMARY,
        description=(
            "Detailed read-only report for one object by exact name: type and data block, "
            "location, rotation (returned in the object's own rotation_mode: euler radians, "
            "quaternion or axis-angle), scale, dimensions, parent and children (first "
            f"{_MAX_CHILDREN_LISTED} names plus child_count), modifiers "
            "and constraints with key settings, material slots, visibility flags, "
            "collections, custom property keys and (for meshes) unevaluated vertex/edge/"
            "polygon counts, UV layers and color attributes. Unknown names get a list of "
            "candidates."
        ),
        parameters=object_schema(
            {
                "name": string_param("Exact object name as shown in the outliner."),
                "include_world_matrix": boolean_param(
                    "Also include the 4x4 world matrix as nested lists.",
                    default=False,
                ),
            },
            required=["name"],
        ),
        action=INSPECT_ACTION,
        handler=get_object_detail_summary,
        approval_title="Inspect object details",
    ),
    ToolSpec(
        name=GET_WINDOW_LAYOUT_JSON,
        description=(
            "Describe the active Blender window layout as JSON (this is NOT a picture; use "
            "get_screenshot_of_window_as_image for pixels): window size, screen, workspace, "
            "scene; every area with type, ui_type, position, size, regions and a per-editor "
            "summary (3D view perspective/shading/overlays, properties tab, outliner mode, "
            "open text/node tree/image); the active object with its mode; selected objects; "
            "and all workspace names. Feed `ui_type` to get_screenshot_of_area_as_image and "
            "workspace names to jump_to_tab_by_name."
        ),
        parameters=object_schema(),
        action=INSPECT_ACTION,
        handler=get_screenshot_of_window_as_json,
        requires_window=True,
        approval_title="Read window layout",
    ),
)


__all__ = [
    "GET_OBJECTS_SUMMARY",
    "GET_OBJECT_DETAIL_SUMMARY",
    "GET_WINDOW_LAYOUT_JSON",
    "SPECS",
    "get_object_detail_summary",
    "get_objects_summary",
    "get_screenshot_of_window_as_json",
]
