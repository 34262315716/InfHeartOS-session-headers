"""节点图工具 (Skill ``node-graph-editing`` 门控): 读取与批量编辑节点树。

覆盖材质 / 世界 / 合成器 / 灯光节点树与 ``bpy.data.node_groups`` 里的节点组
(几何节点组也在其中)。读取返回有界的节点、插槽、连线与节点属性; 编辑把一批
操作 (加减节点、改输入默认值、改节点属性、连线、断线) 放进一个原生 Undo
步骤: 先全部规范化, 再在 operator 里顺序执行, 中途失败保留已应用部分并报告
失败的那一条 (整批仍可一键撤销)。

模块顶层不 import bpy; 纯规范化函数可在无 Blender 环境下单测。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from . import runtime
from .action_types import drop_null_fields
from .json_types import JsonObject, JsonValue
from .spec import (
    INSPECT_ACTION,
    SCENE_EDIT_ACTION,
    ToolContext,
    ToolOutcome,
    ToolSpec,
    integer_param,
    object_schema,
    string_param,
)

if TYPE_CHECKING:
    from bpy.types import Context, ID, Node, NodeLink, NodeSocket, NodeTree, Scene, bpy_prop_collection, bpy_struct

GET_NODE_GRAPH = "get_node_graph"
EDIT_NODE_GRAPH = "edit_node_graph"
NODE_GRAPH_SKILL = "node-graph-editing"

TREE_KINDS: tuple[str, ...] = ("material", "world", "compositor", "light", "group")
_KINDS_WITH_NAME = frozenset({"material", "light", "group"})

_OPS = frozenset({"add_node", "remove_node", "set_inputs", "set_properties", "link", "unlink"})
_OP_FIELDS: dict[str, frozenset[str]] = {
    "add_node": frozenset({"type", "name", "label", "location"}),
    "remove_node": frozenset({"node"}),
    "set_inputs": frozenset({"node", "inputs"}),
    "set_properties": frozenset({"node", "properties"}),
    "link": frozenset({"from_node", "from_socket", "to_node", "to_socket"}),
    "unlink": frozenset({"from_node", "from_socket", "to_node", "to_socket"}),
}
_MAX_OPERATIONS = 64
_MAX_NAME_CHARS = 63  # Blender ID / 节点名上限
_MAX_NODES = 500
_DEFAULT_MAX_NODES = 200
_MAX_OFFSET = 10_000
_MAX_STRING_CHARS = 1024
# 可写的插槽类型 -> 期望的 JSON 形状; SHADER / GEOMETRY 等只能连线。
_SCALAR_SOCKET_TYPES = frozenset({"VALUE", "INT", "BOOLEAN", "STRING"})
_ARRAY_SOCKET_TYPES = frozenset({"VECTOR", "RGBA", "ROTATION"})
# 插槽 / 节点属性里可按名引用的 ID 类型 -> bpy.data 集合名。
_ID_COLLECTIONS: dict[str, str] = {
    "OBJECT": "objects",
    "IMAGE": "images",
    "COLLECTION": "collections",
    "MATERIAL": "materials",
    "TEXTURE": "textures",
    "Object": "objects",
    "Image": "images",
    "Collection": "collections",
    "Material": "materials",
    "Texture": "textures",
    "NodeTree": "node_groups",
    "Text": "texts",
}
_WRITABLE_PROPERTY_TYPES = frozenset({"ENUM", "BOOLEAN", "INT", "FLOAT", "STRING", "POINTER"})


class NodeGraphError(ValueError):
    """请求的节点树 / 节点 / 插槽 / 值不成立。"""


# ---------------------------------------------------------------------- 纯规范化


@dataclass(frozen=True)
class NodeOperation:
    """一条已规范化的节点图编辑。"""

    op: str
    node: str = ""
    node_type: str = ""
    new_name: str = ""
    label: str = ""
    location: tuple[float, float] | None = None
    inputs: dict[str, JsonValue] = field(default_factory=dict)
    properties: dict[str, JsonValue] = field(default_factory=dict)
    from_node: str = ""
    from_socket: str | int | None = None
    to_node: str = ""
    to_socket: str | int | None = None

    def to_dict(self) -> JsonObject:
        result: JsonObject = {"op": self.op}
        if self.node:
            result["node"] = self.node
        if self.node_type:
            result["type"] = self.node_type
        if self.new_name:
            result["name"] = self.new_name
        if self.label:
            result["label"] = self.label
        if self.location is not None:
            result["location"] = list(self.location)
        if self.inputs:
            result["inputs"] = dict(self.inputs)
        if self.properties:
            result["properties"] = dict(self.properties)
        if self.from_node:
            result["from_node"] = self.from_node
        if self.from_socket is not None:
            result["from_socket"] = self.from_socket
        if self.to_node:
            result["to_node"] = self.to_node
        if self.to_socket is not None:
            result["to_socket"] = self.to_socket
        return result


def _text(raw: Mapping[str, JsonValue], field_name: str, *, where: str, required: bool = False) -> str:
    value = raw.get(field_name, "")
    if not isinstance(value, str):
        raise NodeGraphError(f"{where}.{field_name} must be a string")
    value = value.strip()
    if required and not value:
        raise NodeGraphError(f"{where}.{field_name} must be a non-empty string")
    if len(value) > _MAX_STRING_CHARS:
        raise NodeGraphError(f"{where}.{field_name} is longer than {_MAX_STRING_CHARS} characters")
    return value


def _socket_key(raw: Mapping[str, JsonValue], field_name: str, *, where: str) -> str | int | None:
    if field_name not in raw:
        return None
    value = raw[field_name]
    if isinstance(value, bool):
        raise NodeGraphError(f"{where}.{field_name} must be a socket name or index")
    if isinstance(value, int):
        if value < 0:
            raise NodeGraphError(f"{where}.{field_name} index must not be negative")
        return value
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise NodeGraphError(f"{where}.{field_name} must be a socket name or index")


def _mapping(raw: Mapping[str, JsonValue], field_name: str, *, where: str) -> dict[str, JsonValue]:
    value = raw.get(field_name)
    if not isinstance(value, dict) or not value:
        raise NodeGraphError(f"{where}.{field_name} must be a non-empty object")
    result: dict[str, JsonValue] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip():
            raise NodeGraphError(f"{where}.{field_name} keys must be non-empty strings")
        result[key.strip()] = item
    return result


def _location(raw: Mapping[str, JsonValue], *, where: str) -> tuple[float, float] | None:
    if "location" not in raw:
        return None
    value = raw["location"]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise NodeGraphError(f"{where}.location must contain exactly two numbers")
    result: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            raise NodeGraphError(f"{where}.location must contain only finite numbers")
        result.append(float(item))
    return (result[0], result[1])


def normalize_operations(raw_operations: JsonValue) -> tuple[NodeOperation, ...]:
    """校验公开 JSON 并返回有界的节点图编辑序列。"""
    if not isinstance(raw_operations, list) or not 1 <= len(raw_operations) <= _MAX_OPERATIONS:
        raise NodeGraphError(f"operations must contain 1 to {_MAX_OPERATIONS} items")
    operations: list[NodeOperation] = []
    for index, raw in enumerate(raw_operations):
        where = f"operations[{index}]"
        if not isinstance(raw, dict):
            raise NodeGraphError(f"{where} must be an object")
        op = raw.get("op")
        if not isinstance(op, str) or op not in _OPS:
            raise NodeGraphError(f"{where}.op must be one of: {', '.join(sorted(_OPS))}")
        unknown = sorted(str(key) for key in raw if key != "op" and key not in _OP_FIELDS[op])
        if unknown:
            raise NodeGraphError(f"{where} has unsupported field(s) for {op}: {', '.join(unknown)}")
        raw = drop_null_fields(raw)
        if op == "add_node":
            node_type = _text(raw, "type", where=where, required=True)
            if any(not (ch.isalnum() or ch == "_") for ch in node_type):
                raise NodeGraphError(f"{where}.type must be a node bl_idname such as ShaderNodeTexImage")
            new_name = _text(raw, "name", where=where)
            if len(new_name) > _MAX_NAME_CHARS:
                raise NodeGraphError(f"{where}.name is longer than {_MAX_NAME_CHARS} characters")
            operations.append(
                NodeOperation(
                    "add_node",
                    node_type=node_type,
                    new_name=new_name,
                    label=_text(raw, "label", where=where),
                    location=_location(raw, where=where),
                )
            )
        elif op == "remove_node":
            operations.append(NodeOperation("remove_node", node=_text(raw, "node", where=where, required=True)))
        elif op == "set_inputs":
            operations.append(
                NodeOperation(
                    "set_inputs",
                    node=_text(raw, "node", where=where, required=True),
                    inputs=_mapping(raw, "inputs", where=where),
                )
            )
        elif op == "set_properties":
            operations.append(
                NodeOperation(
                    "set_properties",
                    node=_text(raw, "node", where=where, required=True),
                    properties=_mapping(raw, "properties", where=where),
                )
            )
        elif op == "link":
            operations.append(
                NodeOperation(
                    "link",
                    from_node=_text(raw, "from_node", where=where, required=True),
                    from_socket=_socket_key(raw, "from_socket", where=where),
                    to_node=_text(raw, "to_node", where=where, required=True),
                    to_socket=_socket_key(raw, "to_socket", where=where),
                )
            )
            last = operations[-1]
            if last.from_socket is None or last.to_socket is None:
                raise NodeGraphError(f"{where} link needs from_socket and to_socket")
        else:
            operation = NodeOperation(
                "unlink",
                from_node=_text(raw, "from_node", where=where),
                from_socket=_socket_key(raw, "from_socket", where=where),
                to_node=_text(raw, "to_node", where=where),
                to_socket=_socket_key(raw, "to_socket", where=where),
            )
            has_target = bool(operation.to_node) and operation.to_socket is not None
            has_source = bool(operation.from_node) and operation.from_socket is not None
            if not has_target and not has_source:
                raise NodeGraphError(
                    f"{where} unlink needs to_node + to_socket (input side) or from_node + from_socket (output side)"
                )
            operations.append(operation)
    return tuple(operations)


# ---------------------------------------------------------------------- 节点树解析 (主线程)


@dataclass(frozen=True)
class TreeRef:
    """已解析的节点树及其宿主。"""

    kind: str
    name: str
    tree: NodeTree
    enabled_nodes: bool = False  # 编辑时为宿主打开了 use_nodes


def _id_by_name(collection_name: str, name: str, *, what: str) -> ID:
    collection = runtime.data_collection(collection_name)
    if name not in collection:
        raise NodeGraphError(
            f"{what} '{name}' not found. " + runtime.name_hints(collection.keys(), label=f"Available {collection_name}")
        )
    return collection[name]


def _compositor_tree(scene: Scene, *, for_edit: bool) -> tuple[NodeTree | None, bool]:
    """场景合成节点树; 4.x 为 scene.node_tree (需 use_nodes), 5.x 迁到 compositing_node_group。"""
    enabled = False
    tree: NodeTree | None
    try:
        tree = scene.node_tree
    except AttributeError:
        tree = None
    if tree is None:
        try:
            tree = scene.compositing_node_group  # pyright: ignore[reportAttributeAccessIssue]
        except AttributeError:
            tree = None
    if tree is None and for_edit:
        try:
            if not scene.use_nodes:
                scene.use_nodes = True
                enabled = True
            tree = scene.node_tree
        except AttributeError:
            tree = None
    return tree, enabled


def resolve_tree(kind: str, name: str, *, for_edit: bool) -> TreeRef:
    """主线程调用: 按 kind / name 找到节点树; 编辑时按需打开宿主的 use_nodes。"""
    if kind not in TREE_KINDS:
        raise NodeGraphError(f"kind must be one of: {', '.join(TREE_KINDS)}")
    if kind in _KINDS_WITH_NAME and not name:
        raise NodeGraphError(f"name is required for kind '{kind}'")
    enabled = False
    if kind == "group":
        group = _id_by_name("node_groups", name, what="Node group")
        return TreeRef(kind, group.name, group)  # pyright: ignore[reportArgumentType]
    if kind == "compositor":
        scene, _view_layer = runtime.resolve_scene_and_view_layer()
        tree, enabled = _compositor_tree(scene, for_edit=for_edit)
        if tree is None:
            raise NodeGraphError(f"Scene '{scene.name}' has no compositor node tree")
        return TreeRef(kind, scene.name, tree, enabled_nodes=enabled)
    if kind == "material":
        owner = _id_by_name("materials", name, what="Material")
    elif kind == "light":
        owner = _id_by_name("lights", name, what="Light")
    else:
        if name:
            owner = _id_by_name("worlds", name, what="World")
        else:
            scene, _view_layer = runtime.resolve_scene_and_view_layer()
            owner = scene.world
            if owner is None:
                raise NodeGraphError(f"Scene '{scene.name}' has no world; pass the world name explicitly")
    if not owner.use_nodes:  # pyright: ignore[reportAttributeAccessIssue]
        if not for_edit:
            raise NodeGraphError(f"{kind.capitalize()} '{owner.name}' does not use nodes (use_nodes is off)")
        owner.use_nodes = True  # pyright: ignore[reportAttributeAccessIssue]
        enabled = True
    tree = owner.node_tree  # pyright: ignore[reportAttributeAccessIssue]
    if tree is None:
        raise NodeGraphError(f"{kind.capitalize()} '{owner.name}' has no node tree")
    return TreeRef(kind, owner.name, tree, enabled_nodes=enabled)


# ---------------------------------------------------------------------- 读取


def _socket_value(socket: NodeSocket) -> JsonValue | None:
    try:
        value = socket.default_value  # pyright: ignore[reportAttributeAccessIssue]
    except AttributeError:
        return None
    return runtime.to_jsonable(value)  # pyright: ignore[reportReturnType]


def _socket_entry(index: int, socket: NodeSocket, *, is_input: bool, with_values: bool) -> JsonObject:
    entry: JsonObject = {
        "index": index,
        "name": socket.name,
        "type": str(socket.type),
    }
    if not socket.enabled:
        entry["enabled"] = False
    if is_input:
        entry["linked"] = bool(socket.is_linked)
        if with_values and not socket.is_linked:
            value = _socket_value(socket)
            if value is not None:
                entry["value"] = value
    else:
        entry["links"] = len(socket.links)
    return entry


_base_node_properties: frozenset[str] | None = None


def _base_property_identifiers() -> frozenset[str]:
    """bpy.types.Node 自身的属性 (name / location / mute ...), 不算节点专有属性; 进程内缓存一次。"""
    global _base_node_properties
    if _base_node_properties is None:
        _base_node_properties = runtime.node_base_property_identifiers()
    return _base_node_properties


def _pointer_type(prop: bpy_struct) -> str:
    try:
        return str(prop.fixed_type.bl_rna.identifier)  # pyright: ignore[reportAttributeAccessIssue]
    except AttributeError:
        return ""


def _specific_properties(node: Node) -> list[bpy_struct]:
    """节点专有、可写的 RNA 属性 (Math.operation / TexImage.image / Mix.data_type ...)。"""
    base = _base_property_identifiers()
    found: list[bpy_struct] = []
    for prop in node.bl_rna.properties:
        identifier = str(prop.identifier)
        if identifier in base or prop.is_readonly or str(prop.type) not in _WRITABLE_PROPERTY_TYPES:
            continue
        if str(prop.type) == "POINTER" and _pointer_type(prop) not in _ID_COLLECTIONS:
            continue
        found.append(prop)
    return found


def _node_properties(node: Node) -> JsonObject:
    result: JsonObject = {}
    for prop in _specific_properties(node):
        identifier = str(prop.identifier)
        try:
            value = node.path_resolve(identifier)
        except (ValueError, RuntimeError):
            continue
        result[identifier] = runtime.to_jsonable(value)  # pyright: ignore[reportArgumentType]
    return result


def _node_entry(node: Node, *, with_values: bool) -> JsonObject:
    entry: JsonObject = {
        "name": node.name,
        "type": str(node.bl_idname),
        "label": node.label,
        "location": runtime.floats(node.location),
        "mute": bool(node.mute),
        "parent": node.parent.name if node.parent is not None else None,
        "inputs": [
            _socket_entry(index, socket, is_input=True, with_values=with_values)
            for index, socket in enumerate(node.inputs)
        ],
        "outputs": [
            _socket_entry(index, socket, is_input=False, with_values=False)
            for index, socket in enumerate(node.outputs)
        ],
        "properties": _node_properties(node),
    }
    return entry


def _link_entry(link: NodeLink) -> JsonObject:
    return {
        "from_node": link.from_node.name,
        "from_socket": link.from_socket.name,
        "to_node": link.to_node.name,
        "to_socket": link.to_socket.name,
        "valid": bool(link.is_valid),
    }


def _tree_summary(ref: TreeRef) -> JsonObject:
    return {
        "kind": ref.kind,
        "name": ref.name,
        "type": str(ref.tree.bl_idname),
        "node_count": len(ref.tree.nodes),
        "link_count": len(ref.tree.links),
    }


def _fits(data: JsonObject) -> bool:
    return len(runtime.dumps(data)) <= runtime.MAX_DATA_CHARS


def get_node_graph(args: JsonObject, _context: ToolContext) -> ToolOutcome:
    """返回节点树的有界快照: 节点 (含插槽与专有属性) 与连线, 超预算时分页。"""
    try:
        ref = resolve_tree(str(args["kind"]), str(args["name"]).strip(), for_edit=False)
    except NodeGraphError as exc:
        return ToolOutcome.error(str(exc))
    node_filter = str(args["node"]).strip()
    offset = max(0, int(args["offset"]))
    limit = max(1, int(args["max_nodes"]))
    nodes = sorted(ref.tree.nodes, key=lambda item: item.name)
    if node_filter:
        nodes = [node for node in nodes if node.name == node_filter]
        if not nodes:
            return ToolOutcome.error(
                f"Node '{node_filter}' not found in {ref.kind} '{ref.name}'. "
                + runtime.name_hints((node.name for node in ref.tree.nodes), label="Nodes")
            )
    page = nodes[offset : offset + limit]
    selected = {node.name for node in page}
    links = [
        _link_entry(link)
        for link in ref.tree.links
        if link.from_node.name in selected or link.to_node.name in selected
    ]
    with_values = True
    while True:
        data: JsonObject = {
            "tree": _tree_summary(ref),
            "offset": offset,
            "nodes": [_node_entry(node, with_values=with_values) for node in page],
            "links": links,
            "values_omitted": not with_values,
        }
        shown = offset + len(page)
        if shown < len(nodes):
            data["next_offset"] = shown
        if _fits(data) or len(page) <= 1:
            break
        if with_values:
            with_values = False
            continue
        page = page[: max(1, len(page) // 2)]
        selected = {node.name for node in page}
        links = [link for link in links if link["from_node"] in selected or link["to_node"] in selected]
    return ToolOutcome(data=data)


# ---------------------------------------------------------------------- 编辑 (主线程, operator 内)


def _find_node(tree: NodeTree, name: str) -> Node:
    if name not in tree.nodes:
        raise NodeGraphError(
            f"Node '{name}' not found. " + runtime.name_hints((node.name for node in tree.nodes), label="Nodes")
        )
    return tree.nodes[name]


def _find_socket(
    sockets: bpy_prop_collection[NodeSocket],
    key: str | int,
    *,
    side: str,
    node_name: str,
) -> NodeSocket:
    items = list(sockets)
    if isinstance(key, int):
        if not 0 <= key < len(items):
            raise NodeGraphError(f"{side} socket index {key} is out of range for '{node_name}' (0..{len(items) - 1})")
        return items[key]
    matches = [socket for socket in items if socket.name == key]
    if not matches:
        matches = [socket for socket in items if socket.identifier == key]
    if not matches:
        raise NodeGraphError(
            f"{side} socket '{key}' not found on '{node_name}'. "
            + runtime.name_hints((f"{index}:{socket.name}" for index, socket in enumerate(items)), label=f"{side} sockets")
        )
    if len(matches) > 1:
        indexes = ", ".join(str(index) for index, socket in enumerate(items) if socket.name == key)
        raise NodeGraphError(f"{side} socket name '{key}' is ambiguous on '{node_name}'; use an index: {indexes}")
    return matches[0]


def _number(raw: JsonValue, *, where: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        raise NodeGraphError(f"{where} must be a finite number")
    return float(raw)


def _numbers(raw: JsonValue, *, where: str, length: int, pad_alpha: bool) -> list[float]:
    if not isinstance(raw, (list, tuple)):
        raise NodeGraphError(f"{where} must be a list of {length} numbers")
    values = [_number(item, where=where) for item in raw]
    if pad_alpha and len(values) == 3 and length == 4:
        values.append(1.0)
    if len(values) != length:
        raise NodeGraphError(f"{where} must contain {length} numbers")
    return values


def _resolve_id_value(type_key: str, raw: JsonValue, *, where: str) -> ID | None:
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise NodeGraphError(f"{where} must be the name of an existing {type_key} datablock (or null)")
    return _id_by_name(_ID_COLLECTIONS[type_key], raw, what=type_key.capitalize())


def _coerce_socket_value(socket: NodeSocket, raw: JsonValue, *, where: str) -> object:
    kind = str(socket.type)
    if kind == "VALUE":
        return _number(raw, where=where)
    if kind == "INT":
        if isinstance(raw, bool) or not isinstance(raw, int):
            if isinstance(raw, float) and raw == int(raw):
                return int(raw)
            raise NodeGraphError(f"{where} must be an integer")
        return raw
    if kind == "BOOLEAN":
        if not isinstance(raw, bool):
            raise NodeGraphError(f"{where} must be a boolean")
        return raw
    if kind == "STRING":
        if not isinstance(raw, str):
            raise NodeGraphError(f"{where} must be a string")
        return raw
    if kind in _ARRAY_SOCKET_TYPES:
        try:
            current = socket.default_value  # pyright: ignore[reportAttributeAccessIssue]
        except AttributeError:
            raise NodeGraphError(f"{where}: socket has no default value") from None
        return _numbers(raw, where=where, length=len(current), pad_alpha=kind == "RGBA")
    if kind in _ID_COLLECTIONS:
        return _resolve_id_value(kind, raw, where=where)
    raise NodeGraphError(f"{where}: {kind} sockets have no editable default value; connect a link instead")


def _set_inputs(tree: NodeTree, operation: NodeOperation) -> JsonObject:
    node = _find_node(tree, operation.node)
    updated: JsonObject = {}
    for key, raw in operation.inputs.items():
        socket_key: str | int = int(key) if key.isdigit() else key
        socket = _find_socket(node.inputs, socket_key, side="Input", node_name=node.name)
        if socket.is_linked:
            raise NodeGraphError(f"input '{socket.name}' of '{node.name}' is linked; unlink it before setting a value")
        where = f"inputs['{key}']"
        value = _coerce_socket_value(socket, raw, where=where)
        try:
            socket.default_value = value  # pyright: ignore[reportAttributeAccessIssue]
        except (AttributeError, TypeError, ValueError) as exc:
            raise NodeGraphError(f"{where} rejected by Blender: {exc}") from None
        updated[socket.name] = _socket_value(socket)
    return {"op": "set_inputs", "node": node.name, "inputs": updated}


def _coerce_property_value(prop: bpy_struct, raw: JsonValue, *, where: str) -> object:
    kind = str(prop.type)
    array_length = int(prop.array_length) if kind in {"BOOLEAN", "INT", "FLOAT"} else 0
    if array_length:
        if not isinstance(raw, (list, tuple)) or len(raw) != array_length:
            raise NodeGraphError(f"{where} must be a list of {array_length} values")
        return _array_values(kind, raw, where=where)
    if kind == "ENUM":
        allowed = [str(item.identifier) for item in prop.enum_items]
        if not isinstance(raw, str) or raw not in allowed:
            raise NodeGraphError(f"{where} must be one of: {', '.join(allowed)}")
        return raw
    if kind == "BOOLEAN":
        if not isinstance(raw, bool):
            raise NodeGraphError(f"{where} must be a boolean")
        return raw
    if kind == "INT":
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise NodeGraphError(f"{where} must be an integer")
        return raw
    if kind == "FLOAT":
        return _number(raw, where=where)
    if kind == "STRING":
        if not isinstance(raw, str):
            raise NodeGraphError(f"{where} must be a string")
        return raw
    return _resolve_id_value(_pointer_type(prop), raw, where=where)


def _array_values(kind: str, raw: Sequence[JsonValue], *, where: str) -> list[object]:
    values: list[object] = []
    for item in raw:
        if kind == "BOOLEAN":
            if not isinstance(item, bool):
                raise NodeGraphError(f"{where} must contain only booleans")
            values.append(item)
        elif kind == "INT":
            if isinstance(item, bool) or not isinstance(item, int):
                raise NodeGraphError(f"{where} must contain only integers")
            values.append(item)
        else:
            values.append(_number(item, where=where))
    return values


def _assign_property(
    node: Node,
    identifier: str,
    value: float | int | bool | str | Sequence[float] | Sequence[int] | Sequence[bool] | ID | None,
) -> None:
    # RNA 属性名来自节点类型, 只能动态写; 上游已按 RNA 定义校验过类型与取值。
    setattr(node, identifier, value)


def _set_properties(tree: NodeTree, operation: NodeOperation) -> JsonObject:
    node = _find_node(tree, operation.node)
    specific = {str(prop.identifier): prop for prop in _specific_properties(node)}
    updated: JsonObject = {}
    for identifier, raw in operation.properties.items():
        prop = specific.get(identifier)
        if prop is None:
            raise NodeGraphError(
                f"'{identifier}' is not an editable property of {node.bl_idname} '{node.name}'. "
                + runtime.name_hints(specific.keys(), label="Editable properties")
            )
        where = f"properties['{identifier}']"
        value = _coerce_property_value(prop, raw, where=where)
        try:
            _assign_property(node, identifier, value)
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            raise NodeGraphError(f"{where} rejected by Blender: {exc}") from None
        try:
            updated[identifier] = runtime.to_jsonable(node.path_resolve(identifier))  # pyright: ignore[reportArgumentType]
        except (ValueError, RuntimeError):
            updated[identifier] = raw
    return {"op": "set_properties", "node": node.name, "properties": updated}


def _add_node(tree: NodeTree, operation: NodeOperation) -> JsonObject:
    if operation.new_name and operation.new_name in tree.nodes:
        raise NodeGraphError(f"a node named '{operation.new_name}' already exists")
    try:
        node = tree.nodes.new(operation.node_type)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise NodeGraphError(
            f"cannot create node type '{operation.node_type}' in {tree.bl_idname}: {exc}. "
            "Use the exact bl_idname (for example ShaderNodeTexImage, ShaderNodeMath, GeometryNodeTransform)."
        ) from None
    if operation.new_name:
        node.name = operation.new_name
    if operation.label:
        node.label = operation.label
    if operation.location is not None:
        node.location = operation.location
    return {
        "op": "add_node",
        "node": node.name,
        "type": str(node.bl_idname),
        "inputs": [socket.name for socket in node.inputs],
        "outputs": [socket.name for socket in node.outputs],
    }


def _remove_node(tree: NodeTree, operation: NodeOperation) -> JsonObject:
    node = _find_node(tree, operation.node)
    removed_links = sum(1 for link in tree.links if link.from_node == node or link.to_node == node)
    name, node_type = node.name, str(node.bl_idname)
    tree.nodes.remove(node)
    return {"op": "remove_node", "node": name, "type": node_type, "removed_links": removed_links}


def _link(tree: NodeTree, operation: NodeOperation) -> JsonObject:
    source = _find_node(tree, operation.from_node)
    target = _find_node(tree, operation.to_node)
    assert operation.from_socket is not None and operation.to_socket is not None
    from_socket = _find_socket(source.outputs, operation.from_socket, side="Output", node_name=source.name)
    to_socket = _find_socket(target.inputs, operation.to_socket, side="Input", node_name=target.name)
    replaced = [link.from_node.name + "." + link.from_socket.name for link in to_socket.links]
    try:
        link = tree.links.new(from_socket, to_socket)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise NodeGraphError(f"Blender refused the link: {exc}") from None
    if link is None:
        raise NodeGraphError(f"Blender refused to link {source.name}.{from_socket.name} -> {target.name}.{to_socket.name}")
    return {
        "op": "link",
        "from": f"{source.name}.{from_socket.name}",
        "to": f"{target.name}.{to_socket.name}",
        "valid": bool(link.is_valid),
        "replaced": [item for item in replaced if item != f"{source.name}.{from_socket.name}"],
    }


def _unlink(tree: NodeTree, operation: NodeOperation) -> JsonObject:
    doomed: list[NodeLink] = []
    if operation.to_node and operation.to_socket is not None:
        target = _find_node(tree, operation.to_node)
        to_socket = _find_socket(target.inputs, operation.to_socket, side="Input", node_name=target.name)
        doomed.extend(link for link in tree.links if link.to_socket == to_socket)
    if operation.from_node and operation.from_socket is not None:
        source = _find_node(tree, operation.from_node)
        from_socket = _find_socket(source.outputs, operation.from_socket, side="Output", node_name=source.name)
        doomed.extend(link for link in tree.links if link.from_socket == from_socket and link not in doomed)
    removed = [f"{link.from_node.name}.{link.from_socket.name} -> {link.to_node.name}.{link.to_socket.name}" for link in doomed]
    for link in doomed:
        tree.links.remove(link)
    return {"op": "unlink", "removed": removed}


def _apply(tree: NodeTree, operation: NodeOperation) -> JsonObject:
    if operation.op == "add_node":
        return _add_node(tree, operation)
    if operation.op == "remove_node":
        return _remove_node(tree, operation)
    if operation.op == "set_inputs":
        return _set_inputs(tree, operation)
    if operation.op == "set_properties":
        return _set_properties(tree, operation)
    if operation.op == "link":
        return _link(tree, operation)
    return _unlink(tree, operation)


def execute_node_edits(_context: Context, payload: JsonObject) -> JsonObject:
    """Operator 主体: 顺序应用一批操作; 失败保留已应用部分并返回 error。"""
    operations = normalize_operations(payload["operations"])
    ref = resolve_tree(str(payload["kind"]), str(payload.get("name") or ""), for_edit=True)
    applied: list[JsonObject] = []
    error: str | None = None
    for index, operation in enumerate(operations):
        try:
            applied.append(_apply(ref.tree, operation))
        except NodeGraphError as exc:
            error = f"operations[{index}] ({operation.op}) failed: {exc}"
            break
    result: JsonObject = {
        "tree": _tree_summary(ref),
        "applied": applied,
        "error": error,
        "undoable": bool(applied),
    }
    if ref.enabled_nodes:
        result["use_nodes_enabled"] = True
    if error is not None and applied:
        result["note"] = (
            f"{len(applied)} of {len(operations)} operations were applied before the failure; "
            "they form one undo step. Fix the failing operation and send the remaining ones."
        )
    return result


def _run_operator(kind: str, name: str, operations: Iterable[NodeOperation]) -> JsonObject:
    # 延迟导入注册好的 operator, 避开 src.ops -> Agent tools 的注册环。
    from .....ops.agent_data_action import run_agent_data_action

    return run_agent_data_action(
        "node_graph",
        {"kind": kind, "name": name, "operations": [operation.to_dict() for operation in operations]},
    )


def edit_node_graph(args: JsonObject, _context: ToolContext) -> ToolOutcome:
    """规范化后经原生 Undo operator 应用一批节点图编辑。"""
    try:
        operations = normalize_operations(args["operations"])
        result = _run_operator(str(args["kind"]), str(args["name"]).strip(), operations)
    except (KeyError, NodeGraphError, RuntimeError, TypeError, ValueError) as exc:
        return ToolOutcome.error(str(exc))
    return ToolOutcome(data=result, is_error=result.get("error") is not None)


# ---------------------------------------------------------------------- schema


_KIND_PARAM = string_param(
    "Which node tree: material (name = material), world (name optional, defaults to the scene world), "
    "compositor (scene compositing tree), light (name = light data), group (name = node group, including "
    "geometry node groups).",
    enum=TREE_KINDS,
)
_NAME_PARAM = string_param("Datablock name for material / light / group / world.", default="")
_SOCKET_REF = {
    "description": "Socket name, or its index when names repeat (see get_node_graph).",
    "anyOf": [{"type": "string"}, {"type": "integer", "minimum": 0}],
}
_OPERATION_SCHEMA = {
    "type": "object",
    "description": "One node graph edit.",
    "properties": {
        "op": {
            "type": "string",
            "enum": sorted(_OPS),
            "description": (
                "add_node(type, name?, label?, location?) | remove_node(node) | set_inputs(node, inputs) | "
                "set_properties(node, properties) | link(from_node, from_socket, to_node, to_socket) | "
                "unlink(to_node+to_socket and/or from_node+from_socket)."
            ),
        },
        "node": {"type": "string", "description": "Exact node name."},
        "type": {"type": "string", "description": "Node bl_idname for add_node, e.g. ShaderNodeTexImage."},
        "name": {"type": "string", "description": "Name for the new node (must be unused)."},
        "label": {"type": "string", "description": "Display label for the new node."},
        "location": {
            "type": "array",
            "description": "Editor position [x, y] for the new node.",
            "minItems": 2,
            "maxItems": 2,
            "items": {"type": "number"},
        },
        "inputs": {
            "type": "object",
            "description": (
                "Unlinked input socket name/index -> value: number, integer, boolean, string, [x,y,z] vector, "
                "[r,g,b(,a)] color, or a datablock name for Object/Image/Collection/Material sockets."
            ),
            "additionalProperties": True,
        },
        "properties": {
            "type": "object",
            "description": (
                "Node-specific RNA property -> value (e.g. operation, blend_type, data_type, interpolation, "
                "image, node_tree); enum values by identifier, datablocks by name."
            ),
            "additionalProperties": True,
        },
        "from_node": {"type": "string", "description": "Source node name."},
        "from_socket": _SOCKET_REF,
        "to_node": {"type": "string", "description": "Target node name."},
        "to_socket": _SOCKET_REF,
    },
    "required": ["op"],
    "additionalProperties": False,
}


SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=GET_NODE_GRAPH,
        description=(
            "Read a node tree (material, world, compositor, light, or node group incl. geometry nodes): nodes "
            "with type, label, location, input sockets (index, type, linked, unlinked default value), outputs, "
            "node-specific properties, and the links between them. Large trees are paged with offset/next_offset; "
            "pass node to inspect one node in full. Use before edit_node_graph to learn exact names and indexes."
        ),
        parameters=object_schema(
            {
                "kind": _KIND_PARAM,
                "name": _NAME_PARAM,
                "node": string_param("Return only this node (exact name).", default=""),
                "offset": integer_param("Node paging offset (nodes are sorted by name).", minimum=0, maximum=_MAX_OFFSET, default=0),
                "max_nodes": integer_param("Nodes per page.", minimum=1, maximum=_MAX_NODES, default=_DEFAULT_MAX_NODES),
            },
            required=["kind"],
        ),
        action=INSPECT_ACTION,
        handler=get_node_graph,
        approval_title="Inspect node graph",
        skill=NODE_GRAPH_SKILL,
    ),
    ToolSpec(
        name=EDIT_NODE_GRAPH,
        description=(
            "Apply 1-64 node graph edits to one node tree as a single undo step: add_node, remove_node, "
            "set_inputs (unlinked default values), set_properties (node-specific RNA properties), link, unlink. "
            "Operations run in order, so a node added earlier can be referenced by its name later. On the first "
            "failing operation the earlier ones stay applied (still one undo step) and the error names the "
            "operation; enabling use_nodes on the owner is automatic. Inspect with get_node_graph first."
        ),
        parameters=object_schema(
            {
                "kind": _KIND_PARAM,
                "name": _NAME_PARAM,
                "operations": {
                    "type": "array",
                    "description": "Ordered edits.",
                    "minItems": 1,
                    "maxItems": _MAX_OPERATIONS,
                    "items": _OPERATION_SCHEMA,
                },
            },
            required=["kind", "operations"],
        ),
        action=SCENE_EDIT_ACTION,
        handler=edit_node_graph,
        approval_title="Edit node graph",
        skill=NODE_GRAPH_SKILL,
    ),
)


__all__ = [
    "EDIT_NODE_GRAPH",
    "GET_NODE_GRAPH",
    "NODE_GRAPH_SKILL",
    "SPECS",
    "TREE_KINDS",
    "NodeGraphError",
    "NodeOperation",
    "TreeRef",
    "edit_node_graph",
    "execute_node_edits",
    "get_node_graph",
    "normalize_operations",
    "resolve_tree",
]
