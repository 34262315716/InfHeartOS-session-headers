"""把 Blender 运行期常见值转成可 json.dumps 的结构。

被 blender_dev_tools (run_python 的 `result` 捕获) 与 blender_scene (工具返回
data) 共用, 因此独立成模块, 避免两者互相 import。

模块顶层不 import bpy / mathutils: 依靠类型的 __module__ / bl_rna 判定, 需要
bpy 类型时在函数体内惰性导入 (仓库对 Blender 专有模块的既有例外), 无 bpy 时
退化为 repr。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bpy.types import ID, bpy_prop_array, bpy_prop_collection, bpy_struct


@dataclass(frozen=True)
class _BpyTypes:
    """isinstance 判定用的 bpy 类型; 精确标注后 isinstance 才能收窄。"""

    struct: type[bpy_struct]
    id: type[ID]
    prop_array: type[bpy_prop_array]
    prop_collection: type[bpy_prop_collection]


def _bpy_types() -> _BpyTypes | None:
    """无 bpy 或伪 bpy (缺这些类型) 时返回 None。"""
    try:
        import bpy  # Blender 专有, 惰性
    except ImportError:
        return None
    try:
        return _BpyTypes(
            struct=bpy.types.bpy_struct,
            id=bpy.types.ID,
            prop_array=bpy.types.bpy_prop_array,
            prop_collection=bpy.types.bpy_prop_collection,
        )
    except AttributeError:
        return None


def to_jsonable(value: object) -> object:
    """全部 isinstance 判定的 JSON 化。

    mathutils Vector/Euler/Quaternion/Color -> list[float]; Matrix -> list[list];
    bpy_prop_array (obj.color / rotation_axis_angle / 多维数组) 与 bpy_prop_collection
    -> 逐项转换的 list; bpy_struct -> {"__type__": RNA 标识, "name"?: ID 名};
    set -> 排序 list; Path -> str; bytes -> 长度占位; 其余不可序列化值 -> repr。
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((to_jsonable(item) for item in value), key=repr)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    module = type(value).__module__
    if module == "mathutils":
        # 按模块名判定 (不在顶层 import mathutils), 静态类型仍是 object; mathutils 类型
        # 运行期可迭代 (stub 里也没有 __iter__), 这两行只能标注跳过。
        kind = type(value).__name__
        if kind == "Matrix":
            return [[float(item) for item in row] for row in value]  # pyright: ignore[reportGeneralTypeIssues]
        if kind in ("Vector", "Euler", "Quaternion", "Color"):
            return [float(item) for item in value]  # pyright: ignore[reportGeneralTypeIssues]
    types = _bpy_types()
    if types is None:
        return repr(value)
    if isinstance(value, (types.prop_array, types.prop_collection)):
        # 两者都可迭代 (数组元素为标量或子数组, 集合元素为 bpy_struct), 但不是
        # list/tuple 子类, 上面的序列分支接不到; 落到 repr 只剩 "<bpy_float[4], ...>"。
        # stub 的 bpy_prop_array 没有 __iter__ (运行期有)。
        return [to_jsonable(item) for item in value]  # pyright: ignore[reportGeneralTypeIssues]
    if isinstance(value, types.struct):
        # stub 里 bl_rna 的类型缺 identifier (运行期是 bpy.types.Struct, 有)。
        info: dict[str, object] = {"__type__": value.bl_rna.identifier}  # pyright: ignore[reportAttributeAccessIssue]
        if isinstance(value, types.id):
            info["name"] = value.name
        return info
    return repr(value)


__all__ = ["to_jsonable"]
