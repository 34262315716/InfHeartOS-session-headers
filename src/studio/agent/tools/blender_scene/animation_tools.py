"""动画工具 (Skill ``animation-keyframes`` 门控): 关键帧读取、批量编辑与场景帧。

只覆盖对象级 F-Curve (``object.animation_data.action``): 汇总哪些对象有动画、
列出单个对象的 F-Curve 与关键帧、按 F-Curve API 批量插入 / 删除关键帧或改插值
(不改对象当前值, 放进一个原生 Undo 步骤)、跳到某一帧并可改起止帧。
值一律用 Blender 原生单位 (rotation_euler 为弧度), 由 Skill 说明换算。

F-Curve 存放位置随版本变化: 4.2 / 4.3 在 ``action.fcurves``; 4.4 起 Action 分层,
曲线在绑定 slot 的 channelbag 里, 5.0 又移除了 ``action.fcurves`` 兼容访问。
``_fcurve_collection`` / ``_ensure_fcurve`` 把两条路径收拢到一处。

模块顶层不 import bpy; 纯规范化函数可在无 Blender 环境下单测。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from . import runtime
from .action_types import drop_null_fields, locked, locked_message
from .json_types import JsonObject, JsonValue
from .spec import (
    INSPECT_ACTION,
    NAVIGATE_ACTION,
    SCENE_EDIT_ACTION,
    ToolContext,
    ToolOutcome,
    ToolSpec,
    integer_param,
    object_schema,
    string_param,
)

if TYPE_CHECKING:
    from bpy.types import Action, AnimData, Context, FCurve, Object, Scene

GET_ANIMATION_SUMMARY = "get_animation_summary"
GET_KEYFRAMES = "get_keyframes"
EDIT_KEYFRAMES = "edit_keyframes"
JUMP_TO_FRAME = "jump_to_frame"
ANIMATION_SKILL = "animation-keyframes"

_OPS = frozenset({"insert", "remove", "set_interpolation"})
_OP_FIELDS: dict[str, frozenset[str]] = {
    "insert": frozenset({"data_path", "index", "frame", "value", "interpolation"}),
    "remove": frozenset({"data_path", "index", "frame", "frame_start", "frame_end"}),
    "set_interpolation": frozenset({"data_path", "index", "interpolation", "frame_start", "frame_end"}),
}
INTERPOLATIONS: tuple[str, ...] = ("CONSTANT", "LINEAR", "BEZIER")
_MAX_OPERATIONS = 64
_MAX_DATA_PATH_CHARS = 256
_MAX_FRAME = 1_048_574  # Blender 的最大帧号 (MAXFRAME)
_MAX_OBJECTS = 500
_DEFAULT_MAX_OBJECTS = 100
_MAX_KEYFRAMES = 2000
_DEFAULT_MAX_KEYFRAMES = 100
_MAX_PATHS_IN_SUMMARY = 20
_UNCHANGED_FRAME = -1
_ROTATION_PATHS = frozenset({"rotation_euler", "delta_rotation_euler"})


class KeyframeError(ValueError):
    """请求的对象 / 数据路径 / 帧 / 值不成立。"""


# ---------------------------------------------------------------------- 纯规范化


@dataclass(frozen=True)
class KeyframeOperation:
    """一条已规范化的关键帧编辑。index=-1 表示整条数组属性 (value 为等长列表)。"""

    op: str
    data_path: str
    index: int = -1
    frame: float | None = None
    value: float | tuple[float, ...] | None = None
    interpolation: str = ""
    frame_start: float | None = None
    frame_end: float | None = None

    def to_dict(self) -> JsonObject:
        result: JsonObject = {"op": self.op, "data_path": self.data_path, "index": self.index}
        if self.frame is not None:
            result["frame"] = self.frame
        if self.value is not None:
            result["value"] = list(self.value) if isinstance(self.value, tuple) else self.value
        if self.interpolation:
            result["interpolation"] = self.interpolation
        if self.frame_start is not None:
            result["frame_start"] = self.frame_start
        if self.frame_end is not None:
            result["frame_end"] = self.frame_end
        return result


def _frame(raw: Mapping[str, JsonValue], field_name: str, *, where: str, required: bool = False) -> float | None:
    if field_name not in raw:
        if required:
            raise KeyframeError(f"{where}.{field_name} is required")
        return None
    value = raw[field_name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise KeyframeError(f"{where}.{field_name} must be a finite frame number")
    frame = float(value)
    if not -_MAX_FRAME <= frame <= _MAX_FRAME:
        raise KeyframeError(f"{where}.{field_name} is outside Blender's frame range")
    return frame


def _index(raw: Mapping[str, JsonValue], *, where: str) -> int:
    value = raw.get("index", -1)
    if isinstance(value, bool) or not isinstance(value, int) or value < -1 or value > 31:
        raise KeyframeError(f"{where}.index must be an integer from -1 (whole property) to 31")
    return value


def _value(raw: Mapping[str, JsonValue], *, where: str, index: int) -> float | tuple[float, ...]:
    if "value" not in raw:
        raise KeyframeError(f"{where}.value is required for insert")
    value = raw["value"]
    if isinstance(value, bool) or (isinstance(value, (int, float)) and not math.isfinite(float(value))):
        raise KeyframeError(f"{where}.value must be a finite number or a list of finite numbers")
    if isinstance(value, (int, float)):
        if index == -1:
            raise KeyframeError(f"{where}.value must be a list when index is -1 (whole property); give an index for one component")
        return float(value)
    if isinstance(value, (list, tuple)):
        if index != -1:
            raise KeyframeError(f"{where}.value must be a single number when index is given")
        if not 1 <= len(value) <= 32:
            raise KeyframeError(f"{where}.value list must contain 1 to 32 numbers")
        numbers: list[float] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
                raise KeyframeError(f"{where}.value list must contain only finite numbers")
            numbers.append(float(item))
        return tuple(numbers)
    raise KeyframeError(f"{where}.value must be a finite number or a list of finite numbers")


def _interpolation(raw: Mapping[str, JsonValue], *, where: str, required: bool) -> str:
    value = raw.get("interpolation", "")
    if value == "" and not required:
        return ""
    if not isinstance(value, str) or value not in INTERPOLATIONS:
        raise KeyframeError(f"{where}.interpolation must be one of: {', '.join(INTERPOLATIONS)}")
    return value


def normalize_operations(raw_operations: JsonValue) -> tuple[KeyframeOperation, ...]:
    """校验公开 JSON 并返回有界的关键帧编辑序列。"""
    if not isinstance(raw_operations, list) or not 1 <= len(raw_operations) <= _MAX_OPERATIONS:
        raise KeyframeError(f"operations must contain 1 to {_MAX_OPERATIONS} items")
    operations: list[KeyframeOperation] = []
    for position, raw in enumerate(raw_operations):
        where = f"operations[{position}]"
        if not isinstance(raw, dict):
            raise KeyframeError(f"{where} must be an object")
        op = raw.get("op")
        if not isinstance(op, str) or op not in _OPS:
            raise KeyframeError(f"{where}.op must be one of: {', '.join(sorted(_OPS))}")
        unknown = sorted(str(key) for key in raw if key != "op" and key not in _OP_FIELDS[op])
        if unknown:
            raise KeyframeError(f"{where} has unsupported field(s) for {op}: {', '.join(unknown)}")
        raw = drop_null_fields(raw)
        data_path = raw.get("data_path")
        if not isinstance(data_path, str) or not data_path.strip():
            raise KeyframeError(f"{where}.data_path must be a non-empty string such as location or rotation_euler")
        data_path = data_path.strip()
        if len(data_path) > _MAX_DATA_PATH_CHARS:
            raise KeyframeError(f"{where}.data_path is longer than {_MAX_DATA_PATH_CHARS} characters")
        index = _index(raw, where=where)
        if op == "insert":
            operations.append(
                KeyframeOperation(
                    "insert",
                    data_path,
                    index=index,
                    frame=_frame(raw, "frame", where=where, required=True),
                    value=_value(raw, where=where, index=index),
                    interpolation=_interpolation(raw, where=where, required=False),
                )
            )
            continue
        frame_start = _frame(raw, "frame_start", where=where)
        frame_end = _frame(raw, "frame_end", where=where)
        if frame_start is not None and frame_end is not None and frame_start > frame_end:
            raise KeyframeError(f"{where}.frame_start must not exceed frame_end")
        if op == "remove":
            frame = _frame(raw, "frame", where=where)
            if frame is not None and (frame_start is not None or frame_end is not None):
                raise KeyframeError(f"{where} remove takes either frame or a frame_start/frame_end range")
            operations.append(
                KeyframeOperation("remove", data_path, index=index, frame=frame, frame_start=frame_start, frame_end=frame_end)
            )
        else:
            operations.append(
                KeyframeOperation(
                    "set_interpolation",
                    data_path,
                    index=index,
                    interpolation=_interpolation(raw, where=where, required=True),
                    frame_start=frame_start,
                    frame_end=frame_end,
                )
            )
    return tuple(operations)


# ---------------------------------------------------------------------- 读取 (主线程)


def _scene_frames(scene: Scene) -> JsonObject:
    fps_base = float(scene.render.fps_base) or 1.0
    return {
        "name": scene.name,
        "frame_current": int(scene.frame_current),
        "frame_start": int(scene.frame_start),
        "frame_end": int(scene.frame_end),
        "fps": float(scene.render.fps) / fps_base,
    }


class _FCurveCollection(Protocol):
    """``ActionFCurves`` (≤ 4.3) 与 ``ActionChannelbagFCurves`` (4.4+) 共有的最小面。"""

    def __iter__(self) -> Iterator[FCurve]: ...

    def remove(self, fcurve: FCurve) -> None: ...


def _fcurve_collection(animation: AnimData | None) -> _FCurveCollection | None:
    """对象 F-Curve 所在的集合; 没有 Action、未绑定 slot 或 slot 还没有 channelbag 时为 None。"""
    if animation is None or animation.action is None:
        return None
    action = animation.action
    try:
        layers = action.layers
    except AttributeError:  # ≤ 4.3: legacy Action
        return action.fcurves  # pyright: ignore[reportAttributeAccessIssue]
    slot = animation.action_slot
    if slot is None:
        return None
    for layer in layers:
        for strip in layer.strips:
            if strip.type != "KEYFRAME":
                continue
            channelbag = strip.channelbag(slot)  # pyright: ignore[reportAttributeAccessIssue]
            if channelbag is not None:
                return channelbag.fcurves
    return None


def _fcurves(animation: AnimData | None) -> list[FCurve]:
    collection = _fcurve_collection(animation)
    return list(collection) if collection is not None else []


def _fcurve_frame_range(fcurves: Sequence[FCurve]) -> list[float] | None:
    frames = [float(point.co[0]) for fcurve in fcurves for point in fcurve.keyframe_points]
    if not frames:
        return None
    return [min(frames), max(frames)]


def _data_animated(obj: Object) -> bool:
    """对象数据块 (Mesh / Camera / Light ...) 自身是否带 Action 或驱动器。"""
    if obj.data is None:
        return False
    try:
        data_animation = obj.data.animation_data  # pyright: ignore[reportAttributeAccessIssue]
    except AttributeError:
        return False
    return data_animation is not None and (
        data_animation.action is not None or bool(len(data_animation.drivers))
    )


def _object_summary(obj: Object) -> JsonObject:
    animation = obj.animation_data
    action = animation.action if animation is not None else None
    fcurves = _fcurves(animation)
    paths = sorted({f"{fcurve.data_path}[{fcurve.array_index}]" for fcurve in fcurves})
    return {
        "name": obj.name,
        "type": obj.type,
        "action": action.name if action is not None else None,
        "fcurve_count": len(fcurves),
        "keyframe_count": sum(len(fcurve.keyframe_points) for fcurve in fcurves),
        "frame_range": _fcurve_frame_range(fcurves),
        "data_paths": paths[:_MAX_PATHS_IN_SUMMARY],
        "data_paths_truncated": len(paths) > _MAX_PATHS_IN_SUMMARY,
        "nla_tracks": len(animation.nla_tracks) if animation is not None else 0,
        "drivers": len(animation.drivers) if animation is not None else 0,
        "data_animated": _data_animated(obj),
    }


def _is_animated(obj: Object) -> bool:
    animation = obj.animation_data
    if animation is not None and (animation.action is not None or len(animation.nla_tracks) or len(animation.drivers)):
        return True
    return _data_animated(obj)


def _resolve_object(scene: Scene, name: str) -> Object:
    if name not in scene.objects:
        raise KeyframeError(
            f"Object '{name}' is not in scene '{scene.name}'. "
            + runtime.name_hints((item.name for item in scene.objects), label="Objects")
        )
    return scene.objects[name]


def get_animation_summary(args: JsonObject, _context: ToolContext) -> ToolOutcome:
    """场景帧信息与 (有动画的) 对象摘要; 给 object 时只看该对象。"""
    scene, _view_layer = runtime.resolve_scene_and_view_layer()
    name = str(args["object"]).strip()
    offset = max(0, int(args["offset"]))
    limit = max(1, int(args["max_objects"]))
    try:
        if name:
            candidates = [_resolve_object(scene, name)]
        else:
            candidates = sorted((obj for obj in scene.objects if _is_animated(obj)), key=lambda item: item.name)
    except KeyframeError as exc:
        return ToolOutcome.error(str(exc))
    page = candidates[offset : offset + limit]
    data: JsonObject = {
        "scene": _scene_frames(scene),
        "animated_count": len(candidates),
        "offset": offset,
        "objects": [_object_summary(obj) for obj in page],
    }
    if offset + len(page) < len(candidates):
        data["next_offset"] = offset + len(page)
    if name and not _is_animated(candidates[0]):
        data["note"] = f"Object '{name}' has no animation data yet; edit_keyframes creates an action on first insert."
    return ToolOutcome(data=data)


def _keyframe_entry(fcurve: FCurve, limit: int) -> JsonObject:
    points = list(fcurve.keyframe_points)
    entry: JsonObject = {
        "data_path": fcurve.data_path,
        "index": int(fcurve.array_index),
        "group": fcurve.group.name if fcurve.group is not None else None,
        "mute": bool(fcurve.mute),
        "modifiers": len(fcurve.modifiers),
        "keyframe_count": len(points),
        "keyframes": [
            {
                "frame": float(point.co[0]),
                "value": float(point.co[1]),
                "interpolation": str(point.interpolation),
            }
            for point in points[:limit]
        ],
        "truncated": len(points) > limit,
    }
    if fcurve.data_path in _ROTATION_PATHS:
        entry["unit"] = "radians"
    return entry


def get_keyframes(args: JsonObject, _context: ToolContext) -> ToolOutcome:
    """单个对象的 F-Curve 与关键帧 (frame / value / interpolation), 每条曲线有界。"""
    scene, _view_layer = runtime.resolve_scene_and_view_layer()
    try:
        obj = _resolve_object(scene, str(args["object"]).strip())
    except KeyframeError as exc:
        return ToolOutcome.error(str(exc))
    path_filter = str(args["data_path"]).strip()
    limit = max(1, int(args["max_keyframes"]))
    animation = obj.animation_data
    action = animation.action if animation is not None else None
    fcurves = _fcurves(animation)
    if path_filter:
        fcurves = [fcurve for fcurve in fcurves if fcurve.data_path == path_filter]
    fcurves.sort(key=lambda fcurve: (fcurve.data_path, int(fcurve.array_index)))
    data: JsonObject = {
        "object": obj.name,
        "action": action.name if action is not None else None,
        "scene": _scene_frames(scene),
        "fcurves": [_keyframe_entry(fcurve, limit) for fcurve in fcurves],
    }
    if action is None:
        data["note"] = "No action assigned; edit_keyframes creates one on first insert."
    elif path_filter and not fcurves:
        data["note"] = f"No F-Curve uses data_path '{path_filter}'."
    return ToolOutcome(data=data)


# ---------------------------------------------------------------------- 编辑 (主线程, operator 内)


def _property_length(obj: Object, data_path: str) -> int:
    """data_path 在对象上解析出的属性长度: 标量 0, 数组为元素数; 不可解析或非数值抛错。"""
    try:
        value = obj.path_resolve(data_path)
    except (ValueError, RuntimeError, TypeError, AttributeError):
        raise KeyframeError(f"data_path '{data_path}' does not resolve on object '{obj.name}'") from None
    if isinstance(value, bool) or isinstance(value, (int, float)):
        return 0
    try:
        items = list(value)  # pyright: ignore[reportArgumentType]
    except TypeError:
        raise KeyframeError(f"data_path '{data_path}' is not a numeric property") from None
    if not items or any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in items):
        raise KeyframeError(f"data_path '{data_path}' is not a numeric property or array")
    return len(items)


def _component_indexes(obj: Object, operation: KeyframeOperation) -> list[int]:
    length = _property_length(obj, operation.data_path)
    if operation.index == -1:
        expected = length or 1
        if operation.op == "insert" and isinstance(operation.value, tuple) and len(operation.value) != expected:
            raise KeyframeError(
                f"{operation.data_path} has {expected} component(s) but value has {len(operation.value)}"
            )
        return list(range(length)) if length else [0]
    if length == 0 and operation.index != 0:
        raise KeyframeError(f"{operation.data_path} is a scalar; use index 0 or omit index")
    if length and operation.index >= length:
        raise KeyframeError(f"{operation.data_path} has {length} components; index {operation.index} is out of range")
    return [operation.index]


def _ensure_action(obj: Object) -> Action:
    """对象的 Action; 没有动画数据 / Action 时新建 (名字 ``<对象>Action``)。"""
    animation = obj.animation_data
    if animation is None:
        animation = obj.animation_data_create()
    if animation.action is None:
        try:
            animation.action = runtime.new_action(f"{obj.name}Action")
        except (AttributeError, RuntimeError) as exc:
            raise KeyframeError(f"could not assign a new action to '{obj.name}': {exc}") from None
    return animation.action  # pyright: ignore[reportReturnType]


def _find_fcurve(obj: Object, data_path: str, index: int) -> FCurve | None:
    for fcurve in _fcurves(obj.animation_data):
        if fcurve.data_path == data_path and int(fcurve.array_index) == index:
            return fcurve
    return None


def _ensure_fcurve(obj: Object, data_path: str, index: int) -> FCurve:
    """已有则复用; 否则在对象 Action 上新建 (4.4+ 顺带建 slot / layer / channelbag 并绑定 slot)。"""
    existing = _find_fcurve(obj, data_path, index)
    if existing is not None:
        return existing
    action = _ensure_action(obj)
    try:
        try:
            ensure_for_datablock = action.fcurve_ensure_for_datablock
        except AttributeError:  # ≤ 4.3: legacy Action
            return action.fcurves.new(  # pyright: ignore[reportAttributeAccessIssue]
                data_path, index=index, action_group=data_path.split(".")[0].split("[")[0]
            )
        return ensure_for_datablock(obj, data_path, index=index)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise KeyframeError(f"Blender refused to create an F-Curve for {data_path}[{index}]: {exc}") from None


def _matching_points(fcurve: FCurve, operation: KeyframeOperation) -> list[int]:
    """满足 frame / frame_start / frame_end 条件的关键帧下标 (无条件时为全部)。"""
    found: list[int] = []
    for position, point in enumerate(fcurve.keyframe_points):
        frame = float(point.co[0])
        if operation.frame is not None and abs(frame - operation.frame) > 1e-4:
            continue
        if operation.frame_start is not None and frame < operation.frame_start - 1e-4:
            continue
        if operation.frame_end is not None and frame > operation.frame_end + 1e-4:
            continue
        found.append(position)
    return found


def _insert(obj: Object, operation: KeyframeOperation) -> JsonObject:
    indexes = _component_indexes(obj, operation)
    assert operation.frame is not None and operation.value is not None
    written: list[JsonObject] = []
    for position, index in enumerate(indexes):
        value = operation.value[position] if isinstance(operation.value, tuple) else operation.value
        fcurve = _ensure_fcurve(obj, operation.data_path, index)
        point = fcurve.keyframe_points.insert(operation.frame, value, options={"FAST"})
        if operation.interpolation:
            point.interpolation = operation.interpolation
        fcurve.update()
        written.append({"index": index, "frame": float(point.co[0]), "value": float(point.co[1]), "interpolation": str(point.interpolation)})
    action = _ensure_action(obj)
    return {"op": "insert", "data_path": operation.data_path, "action": action.name, "keyframes": written}


def _remove(obj: Object, operation: KeyframeOperation) -> JsonObject:
    indexes = _component_indexes(obj, operation)
    collection = _fcurve_collection(obj.animation_data)
    if collection is None:
        raise KeyframeError(f"object '{obj.name}' has no action to remove keyframes from")
    removed = 0
    emptied: list[str] = []
    for index in indexes:
        fcurve = _find_fcurve(obj, operation.data_path, index)
        if fcurve is None:
            continue
        for position in reversed(_matching_points(fcurve, operation)):
            fcurve.keyframe_points.remove(fcurve.keyframe_points[position], fast=True)
            removed += 1
        if len(fcurve.keyframe_points) == 0:
            emptied.append(f"{operation.data_path}[{index}]")
            collection.remove(fcurve)
        else:
            fcurve.update()
    if removed == 0:
        raise KeyframeError(f"no keyframes matched on {operation.data_path} for the given frame(s)")
    return {"op": "remove", "data_path": operation.data_path, "removed": removed, "removed_fcurves": emptied}


def _set_interpolation(obj: Object, operation: KeyframeOperation) -> JsonObject:
    indexes = _component_indexes(obj, operation)
    if _fcurve_collection(obj.animation_data) is None:
        raise KeyframeError(f"object '{obj.name}' has no action")
    changed = 0
    for index in indexes:
        fcurve = _find_fcurve(obj, operation.data_path, index)
        if fcurve is None:
            continue
        points = list(fcurve.keyframe_points)
        for position in _matching_points(fcurve, operation):
            points[position].interpolation = operation.interpolation
            changed += 1
        fcurve.update()
    if changed == 0:
        raise KeyframeError(f"no keyframes matched on {operation.data_path} for the given frame range")
    return {"op": "set_interpolation", "data_path": operation.data_path, "interpolation": operation.interpolation, "changed": changed}


def _apply(obj: Object, operation: KeyframeOperation) -> JsonObject:
    if operation.op == "insert":
        return _insert(obj, operation)
    if operation.op == "remove":
        return _remove(obj, operation)
    return _set_interpolation(obj, operation)


def execute_keyframe_edits(_context: Context, payload: JsonObject) -> JsonObject:
    """Operator 主体: 顺序应用一批关键帧编辑; 失败保留已应用部分并返回 error。"""
    operations = normalize_operations(payload["operations"])
    scene, _view_layer = runtime.resolve_scene_and_view_layer()
    obj = _resolve_object(scene, str(payload["object"]).strip())
    if obj.library is not None or obj.override_library is not None:
        raise KeyframeError(f"object '{obj.name}' is linked or overridden; its animation is not editable here")
    if locked(obj):
        raise KeyframeError(locked_message(obj.name, resend=False))
    applied: list[JsonObject] = []
    error: str | None = None
    for position, operation in enumerate(operations):
        try:
            applied.append(_apply(obj, operation))
        except KeyframeError as exc:
            error = f"operations[{position}] ({operation.op}) failed: {exc}"
            break
    animation = obj.animation_data
    action = animation.action if animation is not None else None
    fcurves = _fcurves(animation)
    result: JsonObject = {
        "object": obj.name,
        "action": action.name if action is not None else None,
        "fcurve_count": len(fcurves),
        "frame_range": _fcurve_frame_range(fcurves),
        "applied": applied,
        "error": error,
        "undoable": bool(applied),
    }
    if error is not None and applied:
        result["note"] = (
            f"{len(applied)} of {len(operations)} operations were applied before the failure; "
            "they form one undo step. Fix the failing operation and send the remaining ones."
        )
    return result


def _run_operator(name: str, operations: Iterable[KeyframeOperation]) -> JsonObject:
    # 延迟导入注册好的 operator, 避开 src.ops -> Agent tools 的注册环。
    from .....ops.agent_data_action import run_agent_data_action

    return run_agent_data_action(
        "keyframes",
        {"object": name, "operations": [operation.to_dict() for operation in operations]},
    )


def edit_keyframes(args: JsonObject, _context: ToolContext) -> ToolOutcome:
    """规范化后经原生 Undo operator 应用一批关键帧编辑。"""
    try:
        operations = normalize_operations(args["operations"])
        result = _run_operator(str(args["object"]).strip(), operations)
    except (KeyError, KeyframeError, RuntimeError, TypeError, ValueError) as exc:
        return ToolOutcome.error(str(exc))
    return ToolOutcome(data=result, is_error=result.get("error") is not None)


# ---------------------------------------------------------------------- 场景帧


def jump_to_frame(args: JsonObject, _context: ToolContext) -> ToolOutcome:
    """设置当前帧 (经 frame_set 触发求值) 与起止帧; -1 表示不改。"""
    scene, _view_layer = runtime.resolve_scene_and_view_layer()
    before = _scene_frames(scene)
    frame = int(args["frame"])
    start = int(args["frame_start"])
    end = int(args["frame_end"])
    new_start = start if start != _UNCHANGED_FRAME else int(scene.frame_start)
    new_end = end if end != _UNCHANGED_FRAME else int(scene.frame_end)
    if new_start > new_end:
        return ToolOutcome.error(f"frame_start {new_start} must not exceed frame_end {new_end}")
    if start != _UNCHANGED_FRAME:
        scene.frame_start = start
    if end != _UNCHANGED_FRAME:
        scene.frame_end = end
    if frame != _UNCHANGED_FRAME:
        scene.frame_set(frame)
    after = _scene_frames(scene)
    return ToolOutcome(data={"before": before, "after": after, "changed": before != after})


# ---------------------------------------------------------------------- schema


_OBJECT_PARAM = string_param("Exact object name in the current scene.")
_OPERATION_SCHEMA = {
    "type": "object",
    "description": "One keyframe edit on the object's action.",
    "properties": {
        "op": {
            "type": "string",
            "enum": sorted(_OPS),
            "description": (
                "insert(data_path, frame, value, index?, interpolation?) | "
                "remove(data_path, index?, frame | frame_start/frame_end) | "
                "set_interpolation(data_path, interpolation, index?, frame_start?/frame_end?)."
            ),
        },
        "data_path": {
            "type": "string",
            "description": "RNA path on the object: location, rotation_euler, scale, hide_render, or nested like modifiers[\"Subdivision\"].levels.",
        },
        "index": {
            "type": "integer",
            "description": "Array component (0=X, 1=Y, 2=Z); -1 (default) means every component.",
            "minimum": -1,
            "maximum": 31,
        },
        "frame": {"type": "number", "description": "Frame for insert, or the exact frame to remove."},
        "value": {
            "description": "Number for one component, or a list with one number per component when index is -1. Native units (rotation_euler in radians).",
            "anyOf": [{"type": "number"}, {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 32}],
        },
        "interpolation": {"type": "string", "enum": list(INTERPOLATIONS), "description": "Keyframe interpolation."},
        "frame_start": {"type": "number", "description": "Inclusive start of the frame range for remove / set_interpolation."},
        "frame_end": {"type": "number", "description": "Inclusive end of the frame range for remove / set_interpolation."},
    },
    "required": ["op", "data_path"],
    "additionalProperties": False,
}


SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=GET_ANIMATION_SUMMARY,
        description=(
            "Scene frame range, current frame and fps, plus a paged summary of animated objects (or one object): "
            "action name, F-Curve and keyframe counts, keyed frame range, data paths, NLA tracks, drivers and "
            "whether the object data is animated. Start here before reading or editing keyframes."
        ),
        parameters=object_schema(
            {
                "object": string_param("Restrict to one object (exact name); empty lists every animated object.", default=""),
                "offset": integer_param("Paging offset (objects sorted by name).", minimum=0, maximum=10_000, default=0),
                "max_objects": integer_param("Objects per page.", minimum=1, maximum=_MAX_OBJECTS, default=_DEFAULT_MAX_OBJECTS),
            },
        ),
        action=INSPECT_ACTION,
        handler=get_animation_summary,
        approval_title="Summarize animation",
        skill=ANIMATION_SKILL,
    ),
    ToolSpec(
        name=GET_KEYFRAMES,
        description=(
            "List one object's F-Curves (data_path, array index, group, mute, modifiers) with their keyframes "
            "(frame, value, interpolation) in native units; rotation_euler curves are marked radians. Filter by "
            "data_path and bound keyframes per curve with max_keyframes."
        ),
        parameters=object_schema(
            {
                "object": _OBJECT_PARAM,
                "data_path": string_param("Only F-Curves with this exact data_path; empty for all.", default=""),
                "max_keyframes": integer_param("Keyframes per F-Curve.", minimum=1, maximum=_MAX_KEYFRAMES, default=_DEFAULT_MAX_KEYFRAMES),
            },
            required=["object"],
        ),
        action=INSPECT_ACTION,
        handler=get_keyframes,
        approval_title="Read keyframes",
        skill=ANIMATION_SKILL,
    ),
    ToolSpec(
        name=EDIT_KEYFRAMES,
        description=(
            "Apply 1-64 keyframe edits to one object as a single undo step, through the F-Curve API without "
            "changing the object's current values: insert (creates the action / F-Curve when missing), remove "
            "(exact frame or range; empty curves are deleted), set_interpolation. Values use native units "
            "(rotation_euler in radians). On the first failing operation the earlier ones stay applied and the "
            "error names the operation. Read get_keyframes first."
        ),
        parameters=object_schema(
            {
                "object": _OBJECT_PARAM,
                "operations": {
                    "type": "array",
                    "description": "Ordered edits.",
                    "minItems": 1,
                    "maxItems": _MAX_OPERATIONS,
                    "items": _OPERATION_SCHEMA,
                },
            },
            required=["object", "operations"],
        ),
        action=SCENE_EDIT_ACTION,
        handler=edit_keyframes,
        approval_title="Edit keyframes",
        skill=ANIMATION_SKILL,
    ),
    ToolSpec(
        name=JUMP_TO_FRAME,
        description=(
            "Set the scene's current frame (evaluating the depsgraph) and/or its start and end frames; -1 leaves a "
            "value unchanged. Returns the frame settings before and after."
        ),
        parameters=object_schema(
            {
                "frame": integer_param("Current frame to jump to; -1 keeps it.", minimum=-1, maximum=_MAX_FRAME, default=_UNCHANGED_FRAME),
                "frame_start": integer_param("New start frame; -1 keeps it.", minimum=-1, maximum=_MAX_FRAME, default=_UNCHANGED_FRAME),
                "frame_end": integer_param("New end frame; -1 keeps it.", minimum=-1, maximum=_MAX_FRAME, default=_UNCHANGED_FRAME),
            },
        ),
        action=NAVIGATE_ACTION,
        handler=jump_to_frame,
        approval_title="Jump to frame",
        skill=ANIMATION_SKILL,
    ),
)


__all__ = [
    "ANIMATION_SKILL",
    "EDIT_KEYFRAMES",
    "GET_ANIMATION_SUMMARY",
    "INTERPOLATIONS",
    "GET_KEYFRAMES",
    "JUMP_TO_FRAME",
    "SPECS",
    "KeyframeError",
    "KeyframeOperation",
    "edit_keyframes",
    "execute_keyframe_edits",
    "get_animation_summary",
    "get_keyframes",
    "normalize_operations",
    "jump_to_frame",
]
