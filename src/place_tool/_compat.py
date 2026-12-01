"""Compatibility with PlaceHelper when both addons are enabled, and the tool that owns the place operators."""
from __future__ import annotations

import bpy

# The place operators run under the unified transform tool; the legacy place tool id still counts
# until the Studio switches a workspace that kept it.
_OWNING_TOOLS = frozenset({"bas.transform_pro", "bas.place_tool"})


def is_ph_place_tool_active(context: bpy.types.Context) -> bool:
    tool = context.workspace.tools.from_space_view3d_mode("OBJECT", create=False)
    return bool(tool and getattr(tool, "idname", "") == "ph.place_tool")


def is_bas_place_tool_active(context: bpy.types.Context) -> bool:
    tool = context.workspace.tools.from_space_view3d_mode("OBJECT", create=False)
    return bool(tool and getattr(tool, "idname", "") in _OWNING_TOOLS)


def poll_bas_place_operators(context: bpy.types.Context) -> bool:
    if is_ph_place_tool_active(context):
        return False
    if not is_bas_place_tool_active(context):
        return False
    return True
