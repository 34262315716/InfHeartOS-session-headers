"""Switch how the selected point clouds shade: emission or Principled (``utils/point_shading.py``)."""
from __future__ import annotations

import bpy
from bpy.props import EnumProperty

from ..i18n import OPS_TCTX, _T, PROP_TCTX
from ..utils import point_shading


def _clouds(context: bpy.types.Context) -> tuple[bpy.types.Object, ...]:
    return tuple(obj for obj in context.selected_objects if obj.type == "POINTCLOUD")


class BAS_OT_point_cloud_shading(bpy.types.Operator):
    """Show the selected point clouds with emission (their own colours) or Principled (lit by the scene)"""
    bl_idname = "bas.point_cloud_shading"
    bl_label = "Point Cloud Shading"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    shading: EnumProperty(
        items=((point_shading.EMISSION, "Emission", "Their own colors, not lit by the scene"),
               (point_shading.PRINCIPLED, "Principled", "Lit by the scene's lights and shadows")),
        options={"HIDDEN", "SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.mode == "OBJECT" and bool(_clouds(context))

    def execute(self, context: bpy.types.Context) -> set[str]:
        # Point clouds sharing data switch once; a cloud's other materials stay in its slots.
        clouds = {obj.data.as_pointer(): obj.data for obj in _clouds(context)}
        for cloud in clouds.values():
            point_shading.set_shading(cloud, self.shading)
        for obj in _clouds(context):
            obj.update_tag()
        message = _T("Principled shading") if self.shading == point_shading.PRINCIPLED else _T("Emission shading")
        self.report({"INFO"}, message)
        return {"FINISHED"}


classes = (BAS_OT_point_cloud_shading,)
