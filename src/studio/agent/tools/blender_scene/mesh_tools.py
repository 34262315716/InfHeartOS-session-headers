"""网格级操作 (Skill ``mesh-editing`` 门控): 应用修改器、合并、原点、应用变换、着色、转网格、清理。

这些操作此前只能靠 ``run_python`` 调 ``bpy.ops.object.*``, 没有预校验也没有 undo
边界。``edit_mesh_objects`` 把它们收成一批有序操作, 经 ``bas.agent_data_changes``
(kind ``mesh_ops``) 执行为一个原生 Undo 步骤; 需要 operator 的操作由
``runtime.run_object_operator`` 在临时上下文里执行, 着色与 bmesh 清理走数据 API。
首个失败处停止, 已应用部分保留并在 ``error`` 指出序号。

布尔 / 镜像 / 减面等是 "加修改器 + 应用修改器": 先 ``preview_scene_changes`` 的
``add_modifier``, 再这里 ``apply_modifier``。模块顶层不 import bpy。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import runtime
from .action_types import MAX_ID_NAME_CHARS, SceneChangeError, boolean, drop_null_fields, enum, locked, locked_message, number, text
from .json_types import JsonObject, JsonValue
from .spec import SCENE_EDIT_ACTION, ToolContext, ToolOutcome, ToolSpec, object_schema

if TYPE_CHECKING:
    from bpy.types import Context, Object, Scene, ViewLayer

EDIT_MESH_OBJECTS = "edit_mesh_objects"
MESH_SKILL = "mesh-editing"

_MAX_OPERATIONS = 32
_MAX_JOIN_OBJECTS = 100
ORIGIN_MODES: dict[str, str] = {
    "GEOMETRY": "ORIGIN_GEOMETRY",
    "CURSOR": "ORIGIN_CURSOR",
    "CENTER_OF_MASS": "ORIGIN_CENTER_OF_MASS",
    "CENTER_OF_VOLUME": "ORIGIN_CENTER_OF_VOLUME",
    "GEOMETRY_TO_ORIGIN": "GEOMETRY_ORIGIN",
}
ORIGIN_CENTERS: tuple[str, ...] = ("MEDIAN", "BOUNDS")
_MESH_LIKE = frozenset({"MESH", "CURVE", "SURFACE", "FONT", "META"})
_OP_FIELDS: dict[str, frozenset[str]] = {
    "apply_modifier": frozenset({"object", "name"}),
    "apply_all_modifiers": frozenset({"object"}),
    "join": frozenset({"object", "objects"}),
    "set_origin": frozenset({"object", "mode", "center"}),
    "apply_transform": frozenset({"object", "location", "rotation", "scale"}),
    "shade_smooth": frozenset({"object", "smooth", "auto_smooth_angle_degrees"}),
    "convert_to_mesh": frozenset({"object", "keep_original"}),
    "recalculate_normals": frozenset({"object", "inside"}),
    "merge_by_distance": frozenset({"object", "distance"}),
}
OPS: tuple[str, ...] = tuple(_OP_FIELDS)


class MeshEditError(SceneChangeError):
    """操作的对象 / 参数不成立, 或 Blender operator 失败。"""


@dataclass(frozen=True)
class MeshOperation:
    op: str
    params: JsonObject

    def to_dict(self) -> JsonObject:
        return {"op": self.op, **self.params}


# ---------------------------------------------------------------------- 纯规范化


def normalize_operations(raw: JsonValue) -> tuple[MeshOperation, ...]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= _MAX_OPERATIONS:
        raise MeshEditError(f"operations must contain 1 to {_MAX_OPERATIONS} items")
    operations: list[MeshOperation] = []
    for index, item in enumerate(raw):
        where = f"operations[{index}]"
        if not isinstance(item, dict):
            raise MeshEditError(f"{where} must be an object")
        op = item.get("op")
        if not isinstance(op, str) or op not in _OP_FIELDS:
            raise MeshEditError(f"{where}.op must be one of: {', '.join(OPS)}")
        unknown = sorted(str(key) for key in item if key not in _OP_FIELDS[op] | {"op"})
        if unknown:
            raise MeshEditError(f"{where} has unsupported field(s) for {op}: {', '.join(unknown)}")
        item = drop_null_fields(item)
        params: JsonObject = {"object": text(item, "object", where, required=True, maximum=MAX_ID_NAME_CHARS)}
        if op == "apply_modifier":
            params["name"] = text(item, "name", where, required=True)
        elif op == "join":
            params["objects"] = _object_names(item, where, exclude=str(params["object"]))
        elif op == "set_origin":
            params["mode"] = enum(item, "mode", where, tuple(ORIGIN_MODES), required=True)
            params["center"] = enum(item, "center", where, ORIGIN_CENTERS) or "MEDIAN"
        elif op == "apply_transform":
            flags = {key: boolean(item, key, where, default=True) for key in ("location", "rotation", "scale")}
            if not any(flags.values()):
                raise MeshEditError(f"{where}: apply_transform needs at least one of location, rotation, scale")
            params.update(flags)
        elif op == "shade_smooth":
            params["smooth"] = boolean(item, "smooth", where, default=True)
            if "auto_smooth_angle_degrees" in item:
                params["auto_smooth_angle_degrees"] = number(
                    item["auto_smooth_angle_degrees"], f"{where}.auto_smooth_angle_degrees", minimum=0.0, maximum=180.0,
                )
        elif op == "convert_to_mesh":
            params["keep_original"] = boolean(item, "keep_original", where, default=False)
        elif op == "recalculate_normals":
            params["inside"] = boolean(item, "inside", where, default=False)
        elif op == "merge_by_distance":
            params["distance"] = number(item.get("distance", 0.0001), f"{where}.distance", minimum=0.0, maximum=1000.0)
        operations.append(MeshOperation(op, params))
    return tuple(operations)


def _object_names(raw: Mapping[str, JsonValue], where: str, *, exclude: str) -> list[str]:
    value = raw.get("objects")
    if not isinstance(value, list) or not 1 <= len(value) <= _MAX_JOIN_OBJECTS:
        raise MeshEditError(f"{where}.objects must list 1 to {_MAX_JOIN_OBJECTS} object names to join into object")
    names: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip() or len(item) > MAX_ID_NAME_CHARS:
            raise MeshEditError(f"{where}.objects entries must be non-empty object names")
        if item == exclude:
            raise MeshEditError(f"{where}.objects must not include the target object itself")
        if item not in names:
            names.append(item)
    return names


# ---------------------------------------------------------------------- 主线程执行


def _object(scene: Scene, view_layer: ViewLayer, name: str) -> Object:
    obj = scene.objects.get(name)
    if obj is None:
        raise MeshEditError(
            f"Object '{name}' is not in scene '{scene.name}'. "
            + runtime.name_hints((item.name for item in scene.objects), label="Objects")
        )
    if name not in view_layer.objects:
        raise MeshEditError(f"Object '{name}' is not in view layer '{view_layer.name}' (excluded collection?)")
    if obj.library is not None or (obj.data is not None and obj.data.library is not None):
        raise MeshEditError(f"Object '{name}' is linked from a library and cannot be edited")
    if obj.mode != "OBJECT":
        raise MeshEditError(f"Object '{name}' is in {obj.mode} mode; leave it first")
    if locked(obj):
        raise MeshEditError(locked_message(name, resend=False))
    return obj


def _require_mesh(obj: Object, *, what: str) -> None:
    if obj.type != "MESH" or obj.data is None:
        raise MeshEditError(f"Object '{obj.name}' is a {obj.type}; {what} needs a MESH")


def _counts(obj: Object) -> JsonObject:
    if obj.type != "MESH" or obj.data is None:
        return {}
    return {"vertices": len(obj.data.vertices), "faces": len(obj.data.polygons)}


def _run(name: str, objects: list[Object], active: Object, **properties: str | bool | float) -> None:
    try:
        runtime.run_object_operator(name, objects, active, **properties)
    except RuntimeError as exc:
        raise MeshEditError(str(exc)) from exc


def _apply(scene: Scene, view_layer: ViewLayer, operation: MeshOperation) -> JsonObject:
    params = operation.params
    obj = _object(scene, view_layer, str(params["object"]))
    result: JsonObject = {"op": operation.op, "object": obj.name}
    if operation.op == "apply_modifier":
        modifier_name = str(params["name"])
        if modifier_name not in obj.modifiers:
            raise MeshEditError(
                f"Object '{obj.name}' has no modifier '{modifier_name}'. "
                + runtime.name_hints((item.name for item in obj.modifiers), label="Modifiers")
            )
        _run("modifier_apply", [obj], obj, modifier=modifier_name)
        result["applied_modifiers"] = [modifier_name]
    elif operation.op == "apply_all_modifiers":
        names = [modifier.name for modifier in obj.modifiers]
        for modifier_name in names:
            _run("modifier_apply", [obj], obj, modifier=modifier_name)
        result["applied_modifiers"] = names
    elif operation.op == "join":
        _require_mesh(obj, what="join")
        others = [_object(scene, view_layer, str(name)) for name in params["objects"]]  # pyright: ignore[reportGeneralTypeIssues]
        for other in others:
            if other.type != obj.type:
                raise MeshEditError(f"Object '{other.name}' is a {other.type}; join needs the same type as '{obj.name}'")
        _run("join", [obj, *others], obj)
        result["joined"] = [other.name for other in others]
    elif operation.op == "set_origin":
        _run("origin_set", [obj], obj, type=ORIGIN_MODES[str(params["mode"])], center=str(params["center"]))
        result["location"] = runtime.floats(obj.location)
    elif operation.op == "apply_transform":
        if obj.animation_data is not None or len(obj.constraints):
            raise MeshEditError(f"Object '{obj.name}' is animated or constrained; applying its transform would change the result")
        _run(
            "transform_apply", [obj], obj,
            location=bool(params["location"]), rotation=bool(params["rotation"]), scale=bool(params["scale"]), properties=False,
        )
        result["location"] = runtime.floats(obj.location)
        result["scale"] = runtime.floats(obj.scale)
    elif operation.op == "shade_smooth":
        _require_mesh(obj, what="shade_smooth")
        smooth = bool(params["smooth"])
        runtime.shade_mesh(obj.data, smooth)
        result["smooth"] = smooth
        angle = params.get("auto_smooth_angle_degrees")
        if smooth and isinstance(angle, (int, float)):
            _run("shade_auto_smooth", [obj], obj, use_auto_smooth=True, angle=math.radians(float(angle)))
            result["auto_smooth_angle_degrees"] = float(angle)
    elif operation.op == "convert_to_mesh":
        if obj.type not in _MESH_LIKE:
            raise MeshEditError(f"Object '{obj.name}' is a {obj.type}; convert_to_mesh needs one of: {', '.join(sorted(_MESH_LIKE))}")
        _run("convert", [obj], obj, target="MESH", keep_original=bool(params["keep_original"]))
        result["type"] = obj.type
    elif operation.op == "recalculate_normals":
        _require_mesh(obj, what="recalculate_normals")
        result.update(runtime.bmesh_cleanup(obj.data, merge_distance=None, recalc_normals=True, inside=bool(params["inside"])))
    elif operation.op == "merge_by_distance":
        _require_mesh(obj, what="merge_by_distance")
        result.update(runtime.bmesh_cleanup(obj.data, merge_distance=float(params["distance"]), recalc_normals=False, inside=False))  # pyright: ignore[reportArgumentType]
    result.update(_counts(obj))
    return result


def execute_mesh_edits(_context: Context, payload: JsonObject) -> JsonObject:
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


def _run_operator(operations: Iterable[MeshOperation]) -> JsonObject:
    # 延迟导入注册好的 operator, 避开 src.ops -> Agent tools 的注册环。
    from .....ops.agent_data_action import run_agent_data_action

    return run_agent_data_action("mesh_ops", {"operations": [operation.to_dict() for operation in operations]})


def edit_mesh_objects(args: JsonObject, _context: ToolContext) -> ToolOutcome:
    """规范化后经原生 Undo operator 应用一批网格级操作。"""
    try:
        result = _run_operator(normalize_operations(args["operations"]))
    except (KeyError, RuntimeError, SceneChangeError, TypeError, ValueError) as exc:
        return ToolOutcome.error(str(exc))
    return ToolOutcome(data=result, is_error=result.get("error") is not None)


# ---------------------------------------------------------------------- schema


_OPERATION_SCHEMA = {
    "type": "object",
    "description": (
        "One object-level mesh operation. Ops: apply_modifier(object, name) | apply_all_modifiers(object) | "
        "join(object = target, objects = others merged into it) | set_origin(object, mode, center?) | "
        "apply_transform(object, location?, rotation?, scale?; all default true) | "
        "shade_smooth(object, smooth?, auto_smooth_angle_degrees?) | convert_to_mesh(object, keep_original?) | "
        "recalculate_normals(object, inside?) | merge_by_distance(object, distance?)."
    ),
    "properties": {
        "op": {"type": "string", "enum": list(OPS)},
        "object": {"type": "string", "description": "Exact object name in the current scene (join: the target that survives)."},
        "name": {"type": "string", "description": "Modifier name for apply_modifier."},
        "objects": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": _MAX_JOIN_OBJECTS},
        "mode": {"type": "string", "enum": list(ORIGIN_MODES), "description": "set_origin: where the origin goes (GEOMETRY_TO_ORIGIN moves the geometry instead)."},
        "center": {"type": "string", "enum": list(ORIGIN_CENTERS), "description": "set_origin: MEDIAN (default) or BOUNDS center."},
        "location": {"type": "boolean"},
        "rotation": {"type": "boolean"},
        "scale": {"type": "boolean"},
        "smooth": {"type": "boolean", "description": "shade_smooth: false for flat shading."},
        "auto_smooth_angle_degrees": {"type": "number", "minimum": 0, "maximum": 180, "description": "shade_smooth: add the Smooth by Angle modifier with this angle."},
        "keep_original": {"type": "boolean"},
        "inside": {"type": "boolean", "description": "recalculate_normals: point normals inward."},
        "distance": {"type": "number", "minimum": 0, "description": "merge_by_distance: merge threshold in Blender units (default 0.0001)."},
    },
    "required": ["op", "object"],
    "additionalProperties": False,
}

SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=EDIT_MESH_OBJECTS,
        description=(
            "Apply 1-32 object-level mesh operations as one undo step: apply one or all modifiers, join objects, "
            "set the origin, apply transforms, smooth / flat shading (optionally by angle), convert curves or text "
            "to a mesh, recalculate normals and merge vertices by distance. Objects must be in Object mode and in "
            "the current view layer. On the first failing operation the earlier ones stay applied and the error "
            "names the operation. Booleans, mirrors and decimation are add_modifier in apply_scene_changes "
            "followed by apply_modifier here."
        ),
        parameters=object_schema(
            {
                "operations": {
                    "type": "array",
                    "description": "Ordered operations.",
                    "minItems": 1,
                    "maxItems": _MAX_OPERATIONS,
                    "items": _OPERATION_SCHEMA,
                },
            },
            required=["operations"],
        ),
        action=SCENE_EDIT_ACTION,
        handler=edit_mesh_objects,
        approval_title="Edit mesh objects",
        skill=MESH_SKILL,
    ),
)


__all__ = [
    "EDIT_MESH_OBJECTS",
    "MESH_SKILL",
    "OPS",
    "ORIGIN_CENTERS",
    "ORIGIN_MODES",
    "SPECS",
    "MeshEditError",
    "MeshOperation",
    "execute_mesh_edits",
    "normalize_operations",
]
