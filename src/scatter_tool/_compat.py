"""Compatibility with PlaceHelper when both addons are enabled."""
from __future__ import annotations

import bpy


def is_ph_scatter_tool_active(context: bpy.types.Context) -> bool:
    tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
    return bool(tool and getattr(tool, "idname", "") == "ph.scatter_tool")


def is_bas_scatter_tool_active(context: bpy.types.Context) -> bool:
    tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
    return bool(tool and getattr(tool, "idname", "") == "bas.scatter_tool")


def poll_bas_scatter_operators(context: bpy.types.Context) -> bool:
    if is_ph_scatter_tool_active(context):
        return False
    if not is_bas_scatter_tool_active(context):
        return False
    return True
