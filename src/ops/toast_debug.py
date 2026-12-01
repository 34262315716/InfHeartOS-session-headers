from __future__ import annotations

import bpy

from ..i18n.translations.zh_HANS import OPS_TCTX
from ..i18n import PROP_TCTX


# Keep this deliberately within BubbleLogger.MAX_VISIBLE so the developer
# preview exercises representative layouts without changing production limits.
_SINGLE_PREVIEWS = {
    "info": "Toast information preview",
    "success": "Toast success preview",
    "warning": "Toast warning preview",
    "error": "Toast error preview",
}
_OVERVIEW_PREVIEWS = (
    ("error", "内部错误!"),
    ("info", "Saved"),
    ("success", "模型 Model-A 已保存"),
    ("warning", "素材正在上传，请保持 Blender 打开以完成同步并检查上传结果"),
    ("info", "同步完成"),
    ("info", "同步完成"),
)


class BAS_OT_toast_debug(bpy.types.Operator):
    bl_idname = "bas.toast_debug"
    bl_label = "Toast Debug"
    bl_description = "Show Studio toast states for UI debugging"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "INTERNAL"}

    status: bpy.props.EnumProperty(
        name="Toast Type",
        items=[
            ("all", "All", "Show all toast states"),
            ("info", "Info", "Show an info toast"),
            ("success", "Success", "Show a success toast"),
            ("warning", "Warning", "Show a warning toast"),
            ("error", "Error", "Show an error toast"),
        ],
        default="all",
        translation_context=PROP_TCTX,
    )

    def execute(self, context: bpy.types.Context):
        from ..studio.panels.app import AIStudio

        previews = (
            _OVERVIEW_PREVIEWS
            if self.status == "all"
            else ((self.status, _SINGLE_PREVIEWS[self.status]),)
        )
        apps = AIStudio.list_apps()
        for app in apps:
            for status, text in previews:
                getattr(app, f"push_{status}_message")(text)
        return {"FINISHED"}
