"""集合与数据块编辑工具 ``edit_scene_data``: 建 / 改名 / 移动 / 删除集合, 链接对象, 重命名数据块。

结构化场景修改 (``action_ops``) 以对象为目标, 集合本身与非对象数据块 (材质 /
网格 / 图像 ...) 的名字此前只能靠 ``run_python`` 改。这里用一批有序操作覆盖:

- ``create_collection`` / ``rename_collection`` / ``move_collection`` / ``remove_collection``
- ``link_objects`` / ``unlink_objects`` / ``set_collection_visibility``
- ``rename_datablock``: ``bpy.data`` 任一 ID 集合里按名改名 (refuse 重名, 不让 Blender 自动加后缀)

经 ``bas.agent_data_changes`` (kind ``scene_data``) 执行, 一批是一个原生 Undo 步骤;
首个失败处停止, 已应用部分保留并在 ``error`` 指出序号 (与其它批量编辑一致)。
模块顶层不 import bpy; 规范化函数可在无 Blender 环境下单测。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import runtime
from .action_ops import SCENE_COLLECTION_ALIASES
from .action_types import MAX_ID_NAME_CHARS, SceneChangeError, boolean, drop_null_fields, id_name_too_long, text
from .json_types import JsonObject, JsonValue
from .spec import SCENE_EDIT_ACTION, ToolContext, ToolOutcome, ToolSpec, object_schema

if TYPE_CHECKING:
    from bpy.types import Collection, Context, LayerCollection, Scene, ViewLayer

EDIT_SCENE_DATA = "edit_scene_data"

_MAX_OPERATIONS = 64
_MAX_LINKED_OBJECTS = 200
# rename_datablock 允许的 bpy.data 集合 (RNA 标识)。
DATABLOCK_COLLECTIONS: tuple[str, ...] = (
    "actions", "armatures", "cameras", "collections", "curves", "images", "lights", "materials",
    "meshes", "node_groups", "objects", "scenes", "texts", "textures", "worlds",
)
_OP_FIELDS: dict[str, frozenset[str]] = {
    "create_collection": frozenset({"name", "parent"}),
    "rename_collection": frozenset({"name", "new_name"}),
    "move_collection": frozenset({"name", "parent"}),
    "remove_collection": frozenset({"name"}),
    "link_objects": frozenset({"name", "objects", "unlink_others"}),
    "unlink_objects": frozenset({"name", "objects"}),
    "set_collection_visibility": frozenset({"name", "hide_viewport", "hide_render", "exclude"}),
    "rename_datablock": frozenset({"data", "name", "new_name"}),
}
OPS: tuple[str, ...] = tuple(_OP_FIELDS)


class SceneDataError(SceneChangeError):
    """操作的集合 / 数据块 / 名字不成立。"""


@dataclass(frozen=True)
class DataOperation:
    op: str
    params: JsonObject

    def to_dict(self) -> JsonObject:
        return {"op": self.op, **self.params}


# ---------------------------------------------------------------------- 纯规范化


def _names(raw: Mapping[str, JsonValue], where: str) -> list[str]:
    value = raw.get("objects")
    if not isinstance(value, list) or not 1 <= len(value) <= _MAX_LINKED_OBJECTS:
        raise SceneDataError(f"{where}.objects must list 1 to {_MAX_LINKED_OBJECTS} object names")
    names: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip() or len(item) > MAX_ID_NAME_CHARS:
            raise SceneDataError(f"{where}.objects entries must be non-empty object names")
        if item not in names:
            names.append(item)
    return names


def normalize_operations(raw: JsonValue) -> tuple[DataOperation, ...]:
    """校验公开 JSON 列表, 返回按序排列的操作。"""
    if not isinstance(raw, list) or not 1 <= len(raw) <= _MAX_OPERATIONS:
        raise SceneDataError(f"operations must contain 1 to {_MAX_OPERATIONS} items")
    operations: list[DataOperation] = []
    for index, item in enumerate(raw):
        where = f"operations[{index}]"
        if not isinstance(item, dict):
            raise SceneDataError(f"{where} must be an object")
        op = item.get("op")
        if not isinstance(op, str) or op not in _OP_FIELDS:
            raise SceneDataError(f"{where}.op must be one of: {', '.join(OPS)}")
        unknown = sorted(str(key) for key in item if key not in _OP_FIELDS[op] | {"op"})
        if unknown:
            raise SceneDataError(f"{where} has unsupported field(s) for {op}: {', '.join(unknown)}")
        item = drop_null_fields(item)
        params: JsonObject = {"name": text(item, "name", where, required=True, maximum=MAX_ID_NAME_CHARS)}
        if op == "create_collection" or op == "move_collection":
            parent = text(item, "parent", where, required=op == "move_collection", maximum=MAX_ID_NAME_CHARS)
            params["parent"] = parent
        elif op == "rename_collection":
            params["new_name"] = text(item, "new_name", where, required=True, maximum=MAX_ID_NAME_CHARS)
        elif op == "link_objects":
            params["objects"] = _names(item, where)
            params["unlink_others"] = boolean(item, "unlink_others", where, default=False)
        elif op == "unlink_objects":
            params["objects"] = _names(item, where)
        elif op == "set_collection_visibility":
            flags = {key: boolean(item, key, where) for key in ("hide_viewport", "hide_render", "exclude")}
            flags = {key: value for key, value in flags.items() if value is not None}
            if not flags:
                raise SceneDataError(f"{where}: set_collection_visibility needs hide_viewport, hide_render or exclude")
            params.update(flags)
        elif op == "rename_datablock":
            data = text(item, "data", where, required=True)
            if data not in DATABLOCK_COLLECTIONS:
                raise SceneDataError(f"{where}.data must be one of: {', '.join(DATABLOCK_COLLECTIONS)}")
            params["data"] = data
            params["new_name"] = text(item, "new_name", where, required=True, maximum=MAX_ID_NAME_CHARS)
        operations.append(DataOperation(op, params))
    return tuple(operations)


# ---------------------------------------------------------------------- 主线程执行


def _scene_collection(scene: Scene, name: str) -> Collection:
    root = scene.collection
    if name in SCENE_COLLECTION_ALIASES or name == root.name:
        return root
    for candidate in root.children_recursive:
        if candidate.name == name:
            return candidate
    raise SceneDataError(
        f"Collection '{name}' is not in scene '{scene.name}'. "
        + runtime.name_hints((item.name for item in root.children_recursive), label="Collections")
    )


def _child_collection(scene: Scene, name: str) -> Collection:
    """非根集合 (根集合不能改名 / 移动 / 删除)。"""
    collection = _scene_collection(scene, name)
    if collection == scene.collection:
        raise SceneDataError("The scene's root collection cannot be renamed, moved or removed")
    return collection


def _parents_in_scene(scene: Scene, collection: Collection) -> list[Collection]:
    root = scene.collection
    return [parent for parent in (root, *root.children_recursive) if collection.name in parent.children]


def _layer_collection(view_layer: ViewLayer, collection: Collection) -> LayerCollection | None:
    stack = [view_layer.layer_collection]
    while stack:
        layer = stack.pop()
        if layer.collection == collection:
            return layer
        stack.extend(layer.children)
    return None


def _collection_summary(scene: Scene, collection: Collection) -> JsonObject:
    return {
        "name": collection.name,
        "parents": [parent.name for parent in _parents_in_scene(scene, collection)],
        "objects": len(collection.objects),
        "children": [child.name for child in collection.children],
        "hide_viewport": bool(collection.hide_viewport),
        "hide_render": bool(collection.hide_render),
    }


def _require_new_id_name(name: str) -> None:
    reason = id_name_too_long(name, runtime.max_id_name_bytes())
    if reason:
        raise SceneDataError(reason)


def _require_free_collection_name(name: str) -> None:
    _require_new_id_name(name)
    if runtime.data_collection("collections").get(name) is not None:
        raise SceneDataError(f"Collection name '{name}' is already in use")


def _apply(scene: Scene, view_layer: ViewLayer, operation: DataOperation) -> JsonObject:
    params = operation.params
    name = str(params["name"])
    if operation.op == "create_collection":
        _require_free_collection_name(name)
        parent = _scene_collection(scene, str(params.get("parent") or ""))
        collection = runtime.data_collection("collections").new(name)
        parent.children.link(collection)
        return {"op": operation.op, "collection": _collection_summary(scene, collection)}
    if operation.op == "rename_collection":
        collection = _child_collection(scene, name)
        new_name = str(params["new_name"])
        _require_free_collection_name(new_name)
        collection.name = new_name
        return {"op": operation.op, "before": name, "after": collection.name}
    if operation.op == "move_collection":
        collection = _child_collection(scene, name)
        parent = _scene_collection(scene, str(params["parent"]))
        if parent == collection or parent.name in {child.name for child in collection.children_recursive}:
            raise SceneDataError(f"Cannot move '{name}' under itself or one of its descendants")
        for old_parent in _parents_in_scene(scene, collection):
            if old_parent != parent:
                old_parent.children.unlink(collection)
        if collection.name not in parent.children:
            parent.children.link(collection)
        return {"op": operation.op, "collection": _collection_summary(scene, collection)}
    if operation.op == "remove_collection":
        collection = _child_collection(scene, name)
        parents = _parents_in_scene(scene, collection) or [scene.collection]
        moved_objects = [obj.name for obj in collection.objects]
        moved_children = [child.name for child in collection.children]
        for target in parents:
            for obj in list(collection.objects):
                if obj.name not in target.objects:
                    target.objects.link(obj)
            for child in list(collection.children):
                if child.name not in target.children:
                    target.children.link(child)
        runtime.data_collection("collections").remove(collection)
        return {"op": operation.op, "removed": name, "objects_moved_to": [p.name for p in parents],
                "moved_objects": moved_objects, "moved_children": moved_children}
    if operation.op in {"link_objects", "unlink_objects"}:
        collection = _scene_collection(scene, name)
        objects = runtime.data_collection("objects")
        touched: list[str] = []
        for object_name in params["objects"]:  # pyright: ignore[reportGeneralTypeIssues]
            obj = objects.get(str(object_name))
            if obj is None or obj.name not in scene.objects:
                raise SceneDataError(
                    f"Object '{object_name}' is not in scene '{scene.name}'. "
                    + runtime.name_hints((item.name for item in scene.objects), label="Objects")
                )
            if operation.op == "link_objects":
                if obj.name not in collection.objects:
                    collection.objects.link(obj)
                if params.get("unlink_others"):
                    for other in list(obj.users_collection):
                        if other != collection:
                            other.objects.unlink(obj)
            elif obj.name in collection.objects:
                if len(obj.users_collection) == 1:
                    raise SceneDataError(f"Object '{obj.name}' is only in '{collection.name}'; link it elsewhere first or delete it")
                collection.objects.unlink(obj)
            touched.append(obj.name)
        return {"op": operation.op, "collection": collection.name, "objects": touched}
    if operation.op == "set_collection_visibility":
        collection = _scene_collection(scene, name)
        before = _collection_summary(scene, collection)
        if "hide_viewport" in params:
            collection.hide_viewport = bool(params["hide_viewport"])
        if "hide_render" in params:
            collection.hide_render = bool(params["hide_render"])
        result: JsonObject = {"op": operation.op, "before": before, "after": _collection_summary(scene, collection)}
        if "exclude" in params:
            layer = _layer_collection(view_layer, collection)
            if layer is None:
                raise SceneDataError(f"Collection '{name}' is not part of view layer '{view_layer.name}'")
            layer.exclude = bool(params["exclude"])
            result["exclude"] = bool(layer.exclude)
        return result
    if operation.op == "rename_datablock":
        collection_name = str(params["data"])
        items = runtime.data_collection(collection_name)
        item = items.get(name)
        if item is None:
            raise SceneDataError(f"{collection_name} has no '{name}'. " + runtime.name_hints(items.keys(), label=f"Available {collection_name}"))
        if item.library is not None:
            raise SceneDataError(f"'{name}' is linked from a library and cannot be renamed")
        new_name = str(params["new_name"])
        _require_new_id_name(new_name)
        if items.get(new_name) is not None:
            raise SceneDataError(f"{collection_name} already has '{new_name}'")
        item.name = new_name
        return {"op": operation.op, "data": collection_name, "before": name, "after": item.name}
    raise SceneDataError(f"Unsupported operation {operation.op!r}")


def execute_scene_data_edits(_context: Context, payload: JsonObject) -> JsonObject:
    """``bas.agent_data_changes`` 的执行器: 按序应用, 首个失败处停止。"""
    operations = normalize_operations(payload.get("operations"))
    scene, view_layer = runtime.resolve_scene_and_view_layer()
    applied: list[JsonObject] = []
    error: str | None = None
    for position, operation in enumerate(operations):
        try:
            applied.append(_apply(scene, view_layer, operation))
        except SceneChangeError as exc:
            error = f"operations[{position}] ({operation.op}) failed: {exc}"
            break
    result: JsonObject = {
        "scene": scene.name,
        "applied": applied,
        "total": len(operations),
        "error": error,
        "undoable": bool(applied),
    }
    if error is not None and applied:
        result["note"] = (
            f"{len(applied)} of {len(operations)} operations were applied before the failure; they form one "
            "undo step. Fix the failing operation and send the remaining ones."
        )
    return result


def _run_operator(operations: Iterable[DataOperation]) -> JsonObject:
    # 延迟导入注册好的 operator, 避开 src.ops -> Agent tools 的注册环。
    from .....ops.agent_data_action import run_agent_data_action

    return run_agent_data_action("scene_data", {"operations": [operation.to_dict() for operation in operations]})


def edit_scene_data(args: JsonObject, _context: ToolContext) -> ToolOutcome:
    """规范化后经原生 Undo operator 应用一批集合 / 数据块编辑。"""
    try:
        result = _run_operator(normalize_operations(args["operations"]))
    except (KeyError, RuntimeError, SceneChangeError, TypeError, ValueError) as exc:
        return ToolOutcome.error(str(exc))
    return ToolOutcome(data=result, is_error=result.get("error") is not None)


# ---------------------------------------------------------------------- schema


_OPERATION_SCHEMA = {
    "type": "object",
    "description": (
        "One collection / datablock edit. Ops: create_collection(name, parent?) | rename_collection(name, new_name) | "
        "move_collection(name, parent) | remove_collection(name; its objects and children move to the parent) | "
        "link_objects(name, objects, unlink_others?) | unlink_objects(name, objects) | "
        "set_collection_visibility(name, hide_viewport? | hide_render? | exclude?) | "
        "rename_datablock(data, name, new_name). 'Scene Collection' (or an empty parent) means the scene root; "
        "data is a bpy.data collection: " + ", ".join(DATABLOCK_COLLECTIONS) + "."
    ),
    "properties": {
        "op": {"type": "string", "enum": list(OPS)},
        "name": {"type": "string", "description": "Collection name, or the datablock's current name for rename_datablock."},
        "parent": {"type": "string", "description": "Parent collection in this scene."},
        "new_name": {"type": "string", "description": "New unique name."},
        "objects": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": _MAX_LINKED_OBJECTS},
        "unlink_others": {"type": "boolean", "description": "link_objects: remove the objects from their other collections."},
        "hide_viewport": {"type": "boolean"},
        "hide_render": {"type": "boolean"},
        "exclude": {"type": "boolean", "description": "Exclude the collection from the current view layer."},
        "data": {"type": "string", "enum": list(DATABLOCK_COLLECTIONS)},
    },
    "required": ["op", "name"],
    "additionalProperties": False,
}

SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=EDIT_SCENE_DATA,
        description=(
            "Edit collections and datablock names as one undo step: create / rename / move / remove collections, "
            "link or unlink objects, set collection visibility or view-layer exclusion, and rename any bpy.data "
            "datablock (materials, meshes, images, worlds ...). Names must be unique; Blender's automatic "
            "numeric suffixes are never applied. On the first failing operation the earlier ones stay applied "
            "and the error names the operation. Object-level edits belong to apply_scene_changes."
        ),
        parameters=object_schema(
            {
                "operations": {
                    "type": "array",
                    "description": "Ordered edits.",
                    "minItems": 1,
                    "maxItems": _MAX_OPERATIONS,
                    "items": _OPERATION_SCHEMA,
                },
            },
            required=["operations"],
        ),
        action=SCENE_EDIT_ACTION,
        handler=edit_scene_data,
        approval_title="Edit collections and data names",
    ),
)


__all__ = [
    "DATABLOCK_COLLECTIONS",
    "EDIT_SCENE_DATA",
    "OPS",
    "SPECS",
    "DataOperation",
    "SceneDataError",
    "execute_scene_data_edits",
    "normalize_operations",
]
