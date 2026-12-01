from pathlib import Path

import bpy

from .keymap_merge import build_transform_pro_object_bl_keymap
from .object_lock import draw_header_button
from ..utils import get_pref


class BAS_TL_TransformPro(bpy.types.WorkSpaceTool):
    """The Studio's one object tool: a drag slides at its height, Ctrl places on the surface under the pointer."""
    bl_idname = "bas.transform_pro"
    bl_space_type = "VIEW_3D"
    bl_context_mode = "OBJECT"
    bl_label = "BAS Transform"
    bl_description = "Drag to move; hold Ctrl to place on the surface under the pointer (InfHeartOS)"
    bl_widget = "BAS_GZG_transform_pro"
    bl_icon = Path(__file__).resolve().parent.joinpath("icons", "move_view").as_posix()
    bl_keymap = "3D View Tool: Select Box"

    @staticmethod
    def draw_settings(context, layout, tool):
        pref = get_pref()
        prop = bpy.context.scene.bas_transform_pro_tool
        row = layout.row(align=True)
        row.prop(pref, "bas_transform_snap_surface", icon="SNAP_ON" if pref.bas_transform_snap_surface else "SNAP_OFF")
        layout.prop(pref, "bas_corner_drag", text="")
        layout.prop(pref, "bas_place_align_mode")
        row = layout.row(align=True)
        row.prop(prop, "duplicate")
        row.prop(prop, "transform_gizmo_alpha_vary")
        row.prop(prop, "transform_gizmo_show")
        layout.popover(panel="BAS_PT_PlaceTool", text="", icon="PREFERENCES")
        draw_header_button(layout, context)


def register():
    BAS_TL_TransformPro.bl_keymap = build_transform_pro_object_bl_keymap()
    bpy.utils.register_tool(BAS_TL_TransformPro, separator=True)


def unregister():
    bpy.utils.unregister_tool(BAS_TL_TransformPro)
