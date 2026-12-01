"""内置 Blender 场景工具的声明式定义: ToolSpec / ToolOutcome / 参数校验。

一张 ToolSpec 表驱动 schema、权限 action、主线程 handler 与超时; Provider
(``BlenderSceneTools``) 不再为每个工具手写 if-else。

本模块不 import bpy, 可在无 Blender 环境下直载做单元测试。
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ...mcp import MCPImage
from ..main_thread import DeferredJob
from .json_types import JsonObject

if TYPE_CHECKING:
    from bpy.types import Window

# 权限 action (登记于 src/studio/permissions.py::_ACTION_TIERS)。
INSPECT_ACTION = "blender.inspect"
NAVIGATE_ACTION = "blender.navigate"
RENDER_ACTION = "blender.render"
SCENE_EDIT_ACTION = "blender.scene.edit"
ACTIONS: tuple[str, ...] = (
    INSPECT_ACTION,
    NAVIGATE_ACTION,
    RENDER_ACTION,
    SCENE_EDIT_ACTION,
    "blender.scene.create",
)

_TOOL_NAME_MAX_CHARS = 64


@dataclass(frozen=True)
class ToolContext:
    """派发给主线程 handler 的只读上下文。

    workspace_root 由工作线程在派发前解析; window 由 Provider 在主线程预检时
    解析 (仅 requires_window=True 的工具), handler 经 require_window() 取用,
    不再各自 resolve_window() + 报错。
    """

    workspace_root: Path | None = None
    window: Window | None = None

    def require_window(self) -> Window:
        """requires_window 工具的窗口; 缺失说明 spec 没声明 requires_window, 属契约错误。"""
        if self.window is None:
            raise RuntimeError(
                "ToolContext.window is not set; declare requires_window=True on the ToolSpec"
            )
        return self.window


@dataclass(frozen=True)
class ToolOutcome:
    """单层工具结果: 逻辑错误直接 is_error=True, 不做双层 status 信封。

    data 经 runtime.to_jsonable + json.dumps 变成文本; text 与 data 可同时给,
    文本在前、JSON 在后。
    """

    data: Mapping[str, object] | None = None
    text: str = ""
    images: tuple[MCPImage, ...] = ()
    is_error: bool = False

    @classmethod
    def error(cls, message: str) -> "ToolOutcome":
        return cls(text=message, is_error=True)


Handler = Callable[
    [JsonObject, ToolContext],
    ToolOutcome | DeferredJob[ToolOutcome],
]


@dataclass(frozen=True)
class ToolSpec:
    """一个内置工具的完整声明。

    name / description / parameters 直接生成 OpenAI function schema;
    action 决定审批分级; handler 在 Blender 主线程执行 (由 ToolContext 带入
    只读会话信息); timeout_seconds 是等待主线程首次返回的上限 (渐进式任务的
    轮询上限由 DeferredJob 自带); requires_window 为 True 时 Provider 先在主
    线程做窗口预检。skill 非空时工具只在会话激活了该 Skill 后才披露给模型:
    低频专业工具平时只占 Skill 目录里的一行, 不进每轮请求的工具表。
    """

    name: str
    description: str
    parameters: dict[str, object]
    action: str
    handler: Handler
    timeout_seconds: float = 30.0
    requires_window: bool = False
    approval_title: str = ""
    skill: str = ""

    def openai_schema(self) -> dict[str, object]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ---------------------------------------------------------------------- schema helpers


def string_param(
    description: str,
    *,
    enum: Sequence[str] | None = None,
    default: str | None = None,
) -> dict[str, object]:
    schema: dict[str, object] = {"type": "string", "description": description}
    if enum is not None:
        schema["enum"] = list(enum)
    if default is not None:
        schema["default"] = default
    return schema


def integer_param(
    description: str,
    *,
    minimum: int,
    maximum: int,
    default: int | None = None,
) -> dict[str, object]:
    schema: dict[str, object] = {
        "type": "integer",
        "description": description,
        "minimum": minimum,
        "maximum": maximum,
    }
    if default is not None:
        schema["default"] = default
    return schema


def number_param(
    description: str,
    *,
    minimum: float,
    maximum: float,
    default: float | None = None,
) -> dict[str, object]:
    schema: dict[str, object] = {
        "type": "number",
        "description": description,
        "minimum": minimum,
        "maximum": maximum,
    }
    if default is not None:
        schema["default"] = default
    return schema


def boolean_param(description: str, *, default: bool) -> dict[str, object]:
    return {"type": "boolean", "description": description, "default": default}


def object_schema(
    properties: Mapping[str, dict[str, object]] | None = None,
    required: Sequence[str] = (),
) -> dict[str, object]:
    props = dict(properties or {})
    missing = [name for name in required if name not in props]
    if missing:
        raise ValueError(f"required parameters missing from properties: {missing}")
    return {
        "type": "object",
        "properties": props,
        "required": list(required),
        "additionalProperties": False,
    }


# ---------------------------------------------------------------------- validation


@dataclass(frozen=True)
class ValidatedArguments:
    values: dict[str, object]
    notes: tuple[str, ...] = ()


def int_arg(args: Mapping[str, object], name: str) -> int:
    """已校验参数表里的整数参数 (validate_arguments 已把整值浮点归一为 int)。"""
    value = args[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer after validation, got {type(value).__name__}")
    return value


def float_arg(args: Mapping[str, object], name: str) -> float:
    """已校验参数表里的数值参数; int 也接受 (JSON 里 300 与 300.0 等价)。"""
    value = args[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number after validation, got {type(value).__name__}")
    return float(value)


def validate_arguments(
    spec: ToolSpec,
    arguments: Mapping[str, object],
) -> ValidatedArguments | str:
    """按 spec.parameters 校验并规范化参数。

    返回 ValidatedArguments (含缺省填充与 clamp 说明), 或错误文案字符串。
    规则: 未知键 → 错; 缺必填 → 错; 类型不符 → 错; 枚举不符 → 错并附允许值;
    整数/数值越界 → clamp 并记一条 note (模型常给大数, 不为此中断);
    数组/对象写成了 JSON 字符串 → 解析后照常执行并记一条 note。
    """
    properties = spec.parameters.get("properties")
    if not isinstance(properties, dict):
        properties = {}
    required_raw = spec.parameters.get("required")
    required = [str(name) for name in required_raw] if isinstance(required_raw, list) else []

    unknown = sorted(str(key) for key in arguments if str(key) not in properties)
    if unknown:
        allowed = ", ".join(sorted(properties)) or "(none)"
        return f"Unknown parameter(s) {', '.join(unknown)}; allowed: {allowed}"

    values: dict[str, object] = {}
    notes: list[str] = []
    for name in properties:
        schema = properties[name]
        if not isinstance(schema, dict):
            continue
        if name not in arguments:
            if name in required:
                return f"{name} is required"
            if "default" in schema:
                values[name] = schema["default"]
            continue
        raw = arguments[name]
        checked = _validate_value(name, raw, schema, required=name in required, notes=notes)
        if isinstance(checked, _Invalid):
            return checked.message
        values[name] = checked
    return ValidatedArguments(values=values, notes=tuple(notes))


@dataclass(frozen=True)
class _Invalid:
    message: str


_CONTAINER_TYPES: dict[str, type[list] | type[dict]] = {"array": list, "object": dict}
# bool before number: True is an int in Python but a boolean in JSON.
_JSON_KINDS: tuple[tuple[type | tuple[type, ...], str], ...] = (
    (bool, "a boolean"), ((int, float), "a number"), (str, "a string"), (list, "an array"), (dict, "an object"),
)


def _validate_value(
    name: str,
    raw: object,
    schema: Mapping[str, object],
    *,
    required: bool,
    notes: list[str],
) -> object:
    kind = str(schema.get("type", ""))
    if kind == "string":
        if not isinstance(raw, str):
            return _Invalid(f"{name} must be a string")
        enum = schema.get("enum")
        if isinstance(enum, list):
            if raw not in enum:
                return _Invalid(
                    f"{name} must be one of: {', '.join(str(item) for item in enum)}"
                )
        elif required and not raw.strip():
            return _Invalid(f"{name} must be a non-empty string")
        return raw
    if kind == "boolean":
        if not isinstance(raw, bool):
            return _Invalid(f"{name} must be a boolean")
        return raw
    if kind in ("integer", "number"):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return _Invalid(f"{name} must be a{'n integer' if kind == 'integer' else ' number'}")
        if isinstance(raw, float) and not math.isfinite(raw):
            return _Invalid(f"{name} must be a finite number")
        value: int | float = raw
        if kind == "integer":
            if isinstance(raw, float):
                if raw != int(raw):
                    return _Invalid(f"{name} must be an integer")
                value = int(raw)
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if isinstance(minimum, (int, float)) and value < minimum:
            notes.append(f"{name} raised to the minimum {minimum} (was {value})")
            value = int(minimum) if kind == "integer" else float(minimum)
        if isinstance(maximum, (int, float)) and value > maximum:
            notes.append(f"{name} capped at the maximum {maximum} (was {value})")
            value = int(maximum) if kind == "integer" else float(maximum)
        return value
    if kind in _CONTAINER_TYPES:
        expected = _CONTAINER_TYPES[kind]
        if isinstance(raw, str):
            # Models sometimes send a list or an object as a string of JSON, most often after
            # seeing such a call in their history: the call still runs and the note asks for the value.
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = None
            if isinstance(parsed, expected):
                notes.append(f"{name} was sent as a string of JSON and read as an {kind}; send the {kind} itself")
                return parsed
        if not isinstance(raw, expected):
            sent = next((label for types, label in _JSON_KINDS if isinstance(raw, types)), "null")
            return _Invalid(f"{name} must be an {kind}, not {sent}")
    return raw


def validate_spec_table(specs: Sequence[ToolSpec], registered_actions: Sequence[str]) -> list[str]:
    """契约自检 (供单测与启动期断言): 返回问题列表, 空表示通过。"""
    problems: list[str] = []
    seen: set[str] = set()
    registered = set(registered_actions)
    for spec in specs:
        if spec.name in seen:
            problems.append(f"duplicate tool name {spec.name!r}")
        seen.add(spec.name)
        if not spec.name or len(spec.name) > _TOOL_NAME_MAX_CHARS:
            problems.append(f"tool name {spec.name!r} is empty or too long")
        if any(not (ch.isalnum() or ch in "_-") for ch in spec.name):
            problems.append(f"tool name {spec.name!r} has characters outside [A-Za-z0-9_-]")
        if not spec.description.strip() or len(spec.description) > 1024:
            problems.append(f"{spec.name}: description empty or longer than 1024 characters")
        if spec.action not in registered:
            problems.append(f"{spec.name}: action {spec.action!r} is not registered")
        if spec.timeout_seconds <= 0:
            problems.append(f"{spec.name}: timeout_seconds must be positive")
        params = spec.parameters
        if params.get("type") != "object" or params.get("additionalProperties") is not False:
            problems.append(f"{spec.name}: parameters must be an object schema with additionalProperties=false")
        properties = params.get("properties")
        required = params.get("required")
        if not isinstance(properties, dict) or not isinstance(required, list):
            problems.append(f"{spec.name}: parameters need 'properties' dict and 'required' list")
            continue
        for item in required:
            if item not in properties:
                problems.append(f"{spec.name}: required parameter {item!r} missing from properties")
        for prop_name, schema in properties.items():
            if not isinstance(schema, dict) or "type" not in schema or "description" not in schema:
                problems.append(f"{spec.name}.{prop_name}: property needs 'type' and 'description'")
                continue
            # handler 一律 args["x"] 直取: 非必填参数没有 default 就是主线程 KeyError。
            if prop_name not in required and "default" not in schema:
                problems.append(f"{spec.name}.{prop_name}: optional parameter needs a 'default'")
    return problems


__all__ = [
    "ACTIONS",
    "Handler",
    "INSPECT_ACTION",
    "NAVIGATE_ACTION",
    "RENDER_ACTION",
    "SCENE_EDIT_ACTION",
    "ToolContext",
    "ToolOutcome",
    "ToolSpec",
    "ValidatedArguments",
    "boolean_param",
    "float_arg",
    "int_arg",
    "integer_param",
    "number_param",
    "object_schema",
    "string_param",
    "validate_arguments",
    "validate_spec_table",
]
