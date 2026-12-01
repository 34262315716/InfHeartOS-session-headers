"""Which viewport tool the Studio picks, shared by the Studio and the tools themselves."""
from __future__ import annotations

from collections.abc import Iterable

import bpy

# The legacy place tool id: its operators now run under the transform tool (``place_tool/op.py``),
# and a workspace still holding it is switched to the transform tool.
PLACE_TOOL = "bas.place_tool"
TRANSFORM_TOOL = "bas.transform_pro"
SCATTER_TOOL = "bas.scatter_tool"
# The Studio's own object tools; any other tool is the user's choice.
AUTO_TOOLS = frozenset({PLACE_TOOL, TRANSFORM_TOOL})


def tool_for_selection(objects: Iterable[bpy.types.Object]) -> str:
    """One tool for every selection: a drag slides it, and holding Ctrl places it on a surface."""
    return TRANSFORM_TOOL


def active_tool_id(context: bpy.types.Context, mode: str = "OBJECT") -> str:
    tool = context.workspace.tools.from_space_view3d_mode(mode, create=False)
    return tool.idname if tool is not None else ""


def set_selection_tool(context: bpy.types.Context) -> bool:
    """Switch back to the Studio's object tool, for tools that hand control back."""
    if context.mode != "OBJECT":
        return False
    desired = tool_for_selection(context.selected_objects)
    if active_tool_id(context) == desired:
        return True
    return "FINISHED" in bpy.ops.wm.tool_set_by_id(name=desired)
