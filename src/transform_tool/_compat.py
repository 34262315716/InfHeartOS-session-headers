"""Transform Pro 工具激活判定（与 place_tool 独立）。"""
from __future__ import annotations

import bpy


def is_bas_transform_pro_tool_active(context: bpy.types.Context) -> bool:
    tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
    return bool(tool and getattr(tool, "idname", "") == "bas.transform_pro")


def is_bas_transform_pro_object_tool_active(context: bpy.types.Context) -> bool:
    """仅物体模式下的 Transform Pro（用于框选 / 拖物 / 双击切模式）。"""
    if context.mode != "OBJECT":
        return False
    tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
    return bool(tool and getattr(tool, "idname", "") == "bas.transform_pro")


def poll_bas_transform_pro_mouse(context: bpy.types.Context) -> bool:
    if not context.area or context.area.type != "VIEW_3D":
        return False
    return is_bas_transform_pro_object_tool_active(context)
