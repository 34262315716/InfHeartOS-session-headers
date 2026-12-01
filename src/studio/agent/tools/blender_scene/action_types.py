"""结构化场景修改共用的类型与取值工具 (action_ops / action_tools 共用)。

- ``SceneChange``: 一条已规范化的修改 (op, object, params); params 只含 JSON 值,
  能原样往返 operator。
- 取值校验 (向量 / 数字 / 枚举 / 布尔 / 文本) 与 RNA 属性值强制转换。
- ``state(obj)``: 进指纹与预览的对象状态快照 (变换、可见性、父子、集合、修改器、
  约束、材质、自定义属性、灯光 / 相机数据)。

模块顶层不 import bpy。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .json_types import JsonObject, JsonValue

if TYPE_CHECKING:
    from bpy.types import ID, Object, bpy_struct

MAX_NAME_CHARS = 63  # 修改器 / 约束 / 属性等子项名上限
# 引用 ID 名 (对象、集合、材质...) 的宽松上限: Blender 5.0+ 允许 255 字节, 字符数不会更多。
# 新建 / 改名另按当前 Blender 的字节上限校验 (``id_name_too_long``)。
MAX_ID_NAME_CHARS = 255
_MAX_TEXT_CHARS = 1024
_MAX_LIST_ITEMS = 32
_WRITABLE_PROPERTY_TYPES = frozenset({"ENUM", "BOOLEAN", "INT", "FLOAT", "STRING"})
# 本插件自己的簿记属性 (spaces 溯源等) 不向模型暴露, 也不进指纹。
_INTERNAL_PROP_PREFIXES = ("_", "bas_")


class SceneChangeError(ValueError):
    """A preview/apply request is unsafe or stale."""


# Any change may carry it: the user agreed to change an object they locked (``hide_select``).
UNLOCK_FIELD = "unlock"


def locked(obj: Object) -> bool:
    """Whether the user locked ``obj``: the Studio's lock is Blender's Disable Selection."""
    return bool(obj.hide_select)


def unlock_asset(obj: Object) -> None:
    """Unlock the whole asset ``obj`` belongs to, as the Studio's unlock does (``utils/object_lock.py``)."""
    root = obj
    while root.parent is not None:
        root = root.parent
    pending = [root]
    while pending:
        member = pending.pop()
        member.hide_select = False
        pending.extend(member.children)


def locked_message(name: str, *, resend: bool = True) -> str:
    """Why a change to a locked object was refused, and how to go on once the user agrees."""
    then = ('resend the change with "unlock": true (it unlocks the object with its parts and applies the '
            "change in the same undo step)" if resend else
            f'unlock it with apply_scene_changes [{{"op": "properties", "object": "{name}", "hide_select": false, '
            '"unlock": true}] and retry')
    return (f"Object '{name}' is locked: the user made it unselectable so it is not changed by accident. "
            f"Ask the user before changing it; once they agree, {then}.")


@dataclass(frozen=True)
class SceneChange:
    """One normalized edit. ``object_name`` is the target, or the new name for creating ops."""

    op: str
    object_name: str
    params: JsonObject = field(default_factory=dict)

    def to_dict(self) -> JsonObject:
        result: JsonObject = {"op": self.op, "object": self.object_name}
        result.update(self.params)
        return result


# ---------------------------------------------------------------------- 取值校验


def vector(raw: JsonValue, where: str, *, nonzero: bool = False) -> list[float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise SceneChangeError(f"{where} must contain exactly three numbers")
    result: list[float] = []
    for value in raw:
        number_value = number(value, where)
        if nonzero and abs(number_value) < 1e-8:
            raise SceneChangeError(f"{where} values must not be zero")
        result.append(number_value)
    return result


def number(raw: JsonValue, where: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        raise SceneChangeError(f"{where} must be a finite number")
    value = float(raw)
    if minimum is not None and value < minimum:
        raise SceneChangeError(f"{where} must be at least {minimum:g}")
    if maximum is not None and value > maximum:
        raise SceneChangeError(f"{where} must be at most {maximum:g}")
    return value


def integer(raw: JsonValue, where: str, *, minimum: int, maximum: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or not minimum <= raw <= maximum:
        raise SceneChangeError(f"{where} must be an integer from {minimum} to {maximum}")
    return raw


def boolean(raw: Mapping[str, JsonValue], field_name: str, where: str, *, default: bool | None = None) -> bool | None:
    if field_name not in raw:
        return default
    value = raw[field_name]
    if not isinstance(value, bool):
        raise SceneChangeError(f"{where}.{field_name} must be a boolean")
    return value


def text(raw: Mapping[str, JsonValue], field_name: str, where: str, *, required: bool = False, maximum: int = MAX_NAME_CHARS) -> str:
    if field_name not in raw:
        if required:
            raise SceneChangeError(f"{where}.{field_name} is required")
        return ""
    value = raw[field_name]
    if not isinstance(value, str):
        raise SceneChangeError(f"{where}.{field_name} must be a string")
    value = value.strip()
    if required and not value:
        raise SceneChangeError(f"{where}.{field_name} must be a non-empty string")
    if len(value) > maximum:
        raise SceneChangeError(f"{where}.{field_name} is longer than {maximum} characters")
    return value


def enum(raw: Mapping[str, JsonValue], field_name: str, where: str, allowed: Sequence[str], *, required: bool = False) -> str:
    value = text(raw, field_name, where, required=required)
    if value and value not in allowed:
        raise SceneChangeError(f"{where}.{field_name} must be one of: {', '.join(allowed)}")
    return value


def mapping(raw: Mapping[str, JsonValue], field_name: str, where: str, *, required: bool = False) -> dict[str, JsonValue]:
    if field_name not in raw:
        if required:
            raise SceneChangeError(f"{where}.{field_name} is required")
        return {}
    value = raw[field_name]
    if not isinstance(value, dict) or (required and not value):
        raise SceneChangeError(f"{where}.{field_name} must be a non-empty object")
    return {str(key): item for key, item in value.items()}


def id_name_too_long(name: str, limit: int) -> str:
    """新 ID 名超过 ``limit`` 个 UTF-8 字节时返回原因, 否则返回空串。"""
    size = len(name.encode("utf-8"))
    if size <= limit:
        return ""
    return f"Name '{name}' is {size} bytes in UTF-8; this Blender allows at most {limit} bytes"


def drop_null_fields(raw: Mapping[str, JsonValue], keep: frozenset[str] = frozenset()) -> dict[str, JsonValue]:
    """已声明的可选字段传 null 视为未提供; ``keep`` 中的字段 null 有语义 (如清除父级), 原样保留。

    在未知字段校验之后调用: 未知字段即使为 null 也已被拒绝, 必填字段为 null 会按缺失报错。
    """
    return {str(key): value for key, value in raw.items() if value is not None or key in keep}


def reject_unknown(raw: Mapping[str, JsonValue], allowed: Iterable[str], where: str) -> None:
    unknown = sorted(str(key) for key in raw if key not in set(allowed))
    if unknown:
        raise SceneChangeError(f"{where} has unsupported field(s): {', '.join(unknown)}")


def custom_value(raw: JsonValue, where: str) -> JsonValue:
    """自定义属性允许的值: 数字 / 布尔 / 字符串 / 数字列表。"""
    if isinstance(raw, bool) or isinstance(raw, str):
        if isinstance(raw, str) and len(raw) > _MAX_TEXT_CHARS:
            raise SceneChangeError(f"{where} is longer than {_MAX_TEXT_CHARS} characters")
        return raw
    if isinstance(raw, (int, float)):
        return number(raw, where) if isinstance(raw, float) else raw
    if isinstance(raw, list):
        if not 1 <= len(raw) <= _MAX_LIST_ITEMS:
            raise SceneChangeError(f"{where} list must contain 1 to {_MAX_LIST_ITEMS} numbers")
        if all(isinstance(item, int) and not isinstance(item, bool) for item in raw):
            return list(raw)
        return [number(item, where) for item in raw]
    raise SceneChangeError(f"{where} must be a number, boolean, string, or list of numbers")


# ---------------------------------------------------------------------- RNA 属性值 (主线程)


def coerce_property_value(prop: bpy_struct, raw: JsonValue, where: str) -> JsonValue:
    """按 RNA 定义把 JSON 值转成可赋给该属性的值; 指针 / 集合属性不支持。"""
    kind = str(prop.type)
    if kind not in _WRITABLE_PROPERTY_TYPES:
        raise SceneChangeError(f"{where} is a {kind} property, which this tool cannot set; use run_python")
    if bool(prop.is_readonly):
        raise SceneChangeError(f"{where} is read-only")
    array_length = int(prop.array_length) if kind in {"BOOLEAN", "INT", "FLOAT"} else 0  # pyright: ignore[reportAttributeAccessIssue]
    if array_length:
        if not isinstance(raw, (list, tuple)) or len(raw) != array_length:
            raise SceneChangeError(f"{where} must be a list of {array_length} values")
        return [_scalar(kind, item, where) for item in raw]
    if kind == "ENUM":
        allowed = [str(item.identifier) for item in prop.enum_items]  # pyright: ignore[reportAttributeAccessIssue]
        if not isinstance(raw, str) or raw not in allowed:
            raise SceneChangeError(f"{where} must be one of: {', '.join(allowed)}")
        return raw
    if kind == "STRING":
        if not isinstance(raw, str):
            raise SceneChangeError(f"{where} must be a string")
        return raw
    return _scalar(kind, raw, where)


def _scalar(kind: str, raw: JsonValue, where: str) -> JsonValue:
    if kind == "BOOLEAN":
        if not isinstance(raw, bool):
            raise SceneChangeError(f"{where} must be a boolean")
        return raw
    if kind == "INT":
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise SceneChangeError(f"{where} must be an integer")
        return raw
    return number(raw, where)


def writable_properties(owner: bpy_struct) -> dict[str, bpy_struct]:
    """owner 上可由本工具写的 RNA 属性 (标量 / 数组 / 枚举 / 字符串, 非只读)。"""
    return {
        str(prop.identifier): prop
        for prop in owner.bl_rna.properties
        if str(prop.type) in _WRITABLE_PROPERTY_TYPES and not bool(prop.is_readonly)
    }


def coerce_settings(owner: bpy_struct, settings: Mapping[str, JsonValue], where: str) -> dict[str, JsonValue]:
    """把 settings 逐项按 owner 的 RNA 校验; 未知属性名列出候选。"""
    properties = writable_properties(owner)
    coerced: dict[str, JsonValue] = {}
    for key, raw in settings.items():
        prop = properties.get(key)
        if prop is None:
            hints = ", ".join(sorted(properties)[:24])
            raise SceneChangeError(f"{where}.{key} is not a writable property here. Writable: {hints}")
        coerced[key] = coerce_property_value(prop, raw, f"{where}.{key}")
    return coerced


def assign_settings(owner: bpy_struct, settings: Mapping[str, JsonValue]) -> None:
    # RNA 属性名来自数据类型, 只能动态写; coerce_settings 已按 RNA 定义校验过类型与取值。
    for key, value in settings.items():
        setattr(owner, key, value)


# ---------------------------------------------------------------------- 状态快照


def uid(item: ID | None) -> int:
    if item is None:
        return 0
    value = item.session_uid
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else 0


def values(value: Iterable[float]) -> list[float]:
    return [float(item) for item in value]


def _active_rotation(obj: Object) -> list[float]:
    if obj.rotation_mode == "QUATERNION":
        return values(obj.rotation_quaternion)
    if obj.rotation_mode == "AXIS_ANGLE":
        return values(obj.rotation_axis_angle)
    return values(obj.rotation_euler)


def _custom_props(obj: Object) -> JsonObject:
    result: JsonObject = {}
    for key in obj.keys():
        if str(key).startswith(_INTERNAL_PROP_PREFIXES):
            continue
        value = obj[key]
        if isinstance(value, (bool, int, float, str)):
            result[str(key)] = value
        else:
            try:
                result[str(key)] = [float(item) for item in value]  # pyright: ignore[reportGeneralTypeIssues]
            except (TypeError, ValueError):
                result[str(key)] = "(unsupported value)"
    return result


def _data_summary(obj: Object) -> JsonObject | None:
    data = obj.data
    if data is None:
        return None
    summary: JsonObject = {"session_uid": uid(data), "name": data.name, "users": int(data.users)}
    if obj.type == "LIGHT":
        summary.update(
            {
                "light_type": str(data.type),  # pyright: ignore[reportAttributeAccessIssue]
                "color": values(data.color),  # pyright: ignore[reportAttributeAccessIssue]
                "energy": float(data.energy),  # pyright: ignore[reportAttributeAccessIssue]
                "shadow_soft_size": float(data.shadow_soft_size),  # pyright: ignore[reportAttributeAccessIssue]
            }
        )
        if data.type == "SPOT":  # pyright: ignore[reportAttributeAccessIssue]
            summary["spot_size_degrees"] = round(math.degrees(float(data.spot_size)), 4)  # pyright: ignore[reportAttributeAccessIssue]
            summary["spot_blend"] = float(data.spot_blend)  # pyright: ignore[reportAttributeAccessIssue]
        elif data.type == "AREA":  # pyright: ignore[reportAttributeAccessIssue]
            summary["shape"] = str(data.shape)  # pyright: ignore[reportAttributeAccessIssue]
            summary["size"] = float(data.size)  # pyright: ignore[reportAttributeAccessIssue]
            summary["size_y"] = float(data.size_y)  # pyright: ignore[reportAttributeAccessIssue]
    elif obj.type == "CAMERA":
        dof = data.dof  # pyright: ignore[reportAttributeAccessIssue]
        summary.update(
            {
                "camera_type": str(data.type),  # pyright: ignore[reportAttributeAccessIssue]
                "lens": float(data.lens),  # pyright: ignore[reportAttributeAccessIssue]
                "ortho_scale": float(data.ortho_scale),  # pyright: ignore[reportAttributeAccessIssue]
                "clip_start": float(data.clip_start),  # pyright: ignore[reportAttributeAccessIssue]
                "clip_end": float(data.clip_end),  # pyright: ignore[reportAttributeAccessIssue]
                "sensor_width": float(data.sensor_width),  # pyright: ignore[reportAttributeAccessIssue]
                "dof": {
                    "enabled": bool(dof.use_dof),
                    "focus_distance": float(dof.focus_distance),
                    "focus_object": dof.focus_object.name if dof.focus_object is not None else None,
                    "fstop": float(dof.aperture_fstop),
                },
            }
        )
    return summary


def state(obj: Object) -> JsonObject:
    """对象的可比对状态; 进预览 before / after 与指纹。"""
    return {
        "session_uid": uid(obj),
        "name": obj.name,
        "type": obj.type,
        "location": values(obj.location),
        "rotation_mode": obj.rotation_mode,
        "rotation": _active_rotation(obj),
        "scale": values(obj.scale),
        "hide_viewport": bool(obj.hide_viewport),
        "hide_render": bool(obj.hide_render),
        "hide_select": bool(obj.hide_select),
        "display_type": str(obj.display_type),
        "parent": obj.parent.name if obj.parent is not None else None,
        "parent_uid": uid(obj.parent),
        "children": [
            [identifier, name]
            for identifier, name in sorted((uid(child), child.name) for child in obj.children)
        ],
        "collections": sorted(collection.name for collection in obj.users_collection),
        "modifiers": [[modifier.name, str(modifier.type)] for modifier in obj.modifiers],
        "constraints": [[constraint.name, str(constraint.type)] for constraint in obj.constraints],
        "materials": [
            slot.material.name if slot.material is not None else None for slot in obj.material_slots
        ],
        "custom_props": _custom_props(obj),
        "data": _data_summary(obj),
    }


__all__ = [
    "MAX_ID_NAME_CHARS",
    "drop_null_fields",
    "MAX_NAME_CHARS",
    "SceneChange",
    "SceneChangeError",
    "assign_settings",
    "boolean",
    "coerce_property_value",
    "coerce_settings",
    "custom_value",
    "enum",
    "integer",
    "mapping",
    "number",
    "reject_unknown",
    "state",
    "text",
    "uid",
    "values",
    "vector",
    "writable_properties",
]
