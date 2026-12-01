import bpy

from ..config.whiteboard_presets import WHITEBOARD_PRESETS
from ..i18n import OPS_TCTX, PANEL_TCTX
from ..utils import get_custom_icon


class SelectMaskMenu(bpy.types.Menu):
    bl_idname = "BAS_MT_select_mask_menu"
    bl_label = "Select Mask Menu"
    bl_translation_context = PANEL_TCTX

    @classmethod
    def poll(cls, context):
        space_data = context.space_data
        return space_data and space_data.image is not None

    def draw(self, context):
        from ..ops import SelectMask
        SelectMask.draw_select_mask(context, self.layout)


class RenderButtonMenu(bpy.types.Menu):
    bl_idname = "BAS_MT_render_button_menu"
    bl_label = "Render Button Menu"
    bl_translation_context = PANEL_TCTX

    @classmethod
    def poll(cls, context):
        space_data = context.space_data
        return space_data and space_data.image is not None

    def draw(self, context):
        column = self.layout.column(align=True)
        column.scale_y = 1.5
        column.operator("bas.rerender_image", icon="RENDER_STILL")
        column.operator("bas.smart_fix", icon="RENDERLAYERS")


class WhiteboardMenu(bpy.types.Menu):
    bl_idname = "BAS_MT_whiteboard_menu"
    bl_label = "Whiteboard"
    bl_translation_context = PANEL_TCTX

    def draw(self, context):
        layout = self.layout
        layout.operator_context = "INVOKE_DEFAULT"
        for key, preset in WHITEBOARD_PRESETS.items():
            label = f"{preset['name']} ({preset['pixel_size'][0]}x{preset['pixel_size'][1]})"
            try:
                icon_id = get_custom_icon(key)
            except Exception:
                icon_id = 0
            if icon_id:
                op = layout.operator("bas.add_whiteboard", text=label, icon_value=icon_id)
            else:
                op = layout.operator("bas.add_whiteboard", text=label, icon="MESH_PLANE")
            op.preset_key = key


class VideoFrameSendMenu(bpy.types.Menu):
    """Collapsed "Send Current Frame To" / "Send Image To" entries of a canvas's context menu."""
    bl_idname = "BAS_MT_send_video_frame_menu"
    bl_label = "Send Current Frame To"
    bl_translation_context = OPS_TCTX

    TARGETS = (
        ("AGENT", "Agent"),
        ("IMAGE", "Image Reference"),
        ("VIDEO", "Video Reference"),
        ("MODEL", "3D Reference"),
    )

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.operator_context = "EXEC_DEFAULT"
        for target, label in self.TARGETS:
            op = layout.operator("bas.send_video_frame", text=bpy.app.translations.pgettext_iface(label, OPS_TCTX))
            op.target = target
