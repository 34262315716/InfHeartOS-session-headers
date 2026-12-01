import bpy

from .menu import SelectMaskMenu, RenderButtonMenu
from .menu import SelectMaskMenu, RenderButtonMenu, VideoFrameSendMenu, WhiteboardMenu
from .panel import AIStudioImagePanel, AIStudioHistoryPanel, AIStudioScenePanel, AIStudioEditMaskPanel, \
    AIStudioDebugPanel
from .panel import AIStudioImagePanel, AIStudioHistoryPanel, AIStudioScenePanel, AIStudioEditMaskPanel, \
    AIStudioSequencerPanel
from ..i18n.translations.zh_HANS import OPS_TCTX, STUDIO_TCTX
from ..icons import get_icon
from ..utils import get_custom_icon


def draw_sequencer_tools(self, context):
    if context.space_data.type != 'SEQUENCE_EDITOR':
        return
    elif context.space_data.view_type == 'PREVIEW':
        return
    from ..ops.sequencer import (
        SequencerSplit,
        SequencerTrim,
        SequencerMatchFrameRange,
    )
    layout = self.layout
    row = layout.row(align=True)
    row.separator()

    row.operator(
        SequencerSplit.bl_idname,
        text="",
        icon='SPLIT_VERTICAL',
    )
    row.operator(
        SequencerTrim.bl_idname,
        text="",
        icon='AREA_JOIN_LEFT',
    ).direction = "LEFT"
    row.operator(
        SequencerTrim.bl_idname,
        text="",
        icon='AREA_JOIN',
    ).direction = "RIGHT"

    row.separator()

    draw_mirror_tools(context, row)
    row.separator()

    row.operator(
        SequencerMatchFrameRange.bl_idname,
        text="",
        icon='TIME',
    )
    row.separator()

    row.operator(
        "wm.console_toggle",
        text="",
        icon='CONSOLE',
    )


def draw_mirror_tools(context, layout):
    active = context.active_strip
    from ..ops.sequencer import (
        SequencerMirror,
    )
    for i in ("x", "y"):
        emboss = getattr(active, f"use_flip_{i.lower()}", False)
        layout.operator(SequencerMirror.bl_idname, text="",
                        icon_value=get_custom_icon(f"mirror_{i.lower()}"),
                        emboss=True,
                        depress=emboss,
                        ).direction = i.upper()


def _ops_text(msgid: str, msgctxt: str = OPS_TCTX) -> str:
    return bpy.app.translations.pgettext_iface(msgid, msgctxt)


def draw_ai_studio_button(self, context):
    from ..studio.ops import AIStudioEntry

    layout = self.layout
    col = layout.column()
    col.operator(AIStudioEntry.bl_idname, text="", icon_value=get_icon("ai"),
                 depress=AIStudioEntry.interface_is_visible(context))


def draw_ai_studio_edit_button(self, context):
    from ..ops.entry_edit_image import EntryEditImage

    layout = self.layout
    col = layout.column()
    col.operator(EntryEditImage.bl_idname, text="", icon_value=get_icon("ai"))


def draw_ai_studio_object_context_menu(self, context):
    """Add AI Studio canvas/image items to the 3D View object context menu."""
    from ..ops.alpha_png_split import AlphaMeshSplitByPNGLooseParts, AlphaMeshFromObject
    from ..color_grade.operators import BAS_OT_color_grade_modal
    from ..ops.copy_material_image_to_clipboard import CopyMaterialImageToClipboard, has_still_material_image
    from ..ops.canvas_from_clipboard import BAS_OT_canvas_from_clipboard
    from ..ops.canvas_to_reference import BAS_OT_canvas_to_reference_images
    from ..ops.export_material_image import ExportMaterialImage
    from ..ops.fill_material_image_solid import FillMaterialImageSolid
    from ..ops.generate_model_from_object import GenerateModelFromObject
    from ..ops.canvas_merge import BAS_OT_merge_canvases
    from ..ops.canvas_image_tools import (
        BAS_OT_canvas_apply_to_world_environment,
    )
    from ..ops.canvas_image_tools import BAS_OT_canvas_remove_background
    from ..utils.canvas_type import is_canvas_object, is_video_canvas_object

    layout = self.layout
    layout.operator_context = "INVOKE_DEFAULT"
    active = context.active_object
    targets = list(dict.fromkeys(obj for obj in (active, *context.selected_objects) if obj is not None))
    has_video_canvas_target = any(is_video_canvas_object(obj) for obj in targets)
    # Items that read the material image are offered only for objects that carry a still one.
    still_targets = [obj for obj in targets if has_still_material_image(obj)]
    active_has_still_image = active in still_targets
    still_canvas_count = sum(1 for obj in still_targets if is_canvas_object(obj))

    layout.separator()
    from ..transform_tool.object_lock import draw_context_menu

    draw_context_menu(layout, context)
    layout.separator()
    if any(obj.type == "MESH" for obj in still_targets) and AlphaMeshFromObject.poll(context):
        layout.operator(AlphaMeshFromObject.bl_idname, text=_ops_text("Extract Mesh"))
        layout.operator(AlphaMeshSplitByPNGLooseParts.bl_idname, text=_ops_text("Extract Mesh and Split"))
    from ..ops.image_edit_mode import BAS_OT_image_edit_mode

    if BAS_OT_image_edit_mode.poll(context):
        layout.operator(BAS_OT_image_edit_mode.bl_idname, text=_ops_text("Edit Image"))
    if active_has_still_image:
        layout.operator(BAS_OT_color_grade_modal.bl_idname, text=_ops_text("Color Grade (Colorista)"))
    if still_targets:
        layout.operator(GenerateModelFromObject.bl_idname, text=_ops_text("Generate Model (AI)"))
    if BAS_OT_canvas_remove_background.poll(context):
        layout.operator(BAS_OT_canvas_remove_background.bl_idname, text=_ops_text("Remove BG"))
    if has_video_canvas_target:
        from ..ops.video_editor import BAS_OT_open_video_editor, BAS_OT_send_video_canvas_to_track

        layout.operator(BAS_OT_send_video_canvas_to_track.bl_idname, text=_ops_text("Send Video to Track"))
        layout.menu(VideoFrameSendMenu.bl_idname, text=_ops_text(VideoFrameSendMenu.bl_label), icon="IMAGE_DATA")
        layout.operator(BAS_OT_open_video_editor.bl_idname, text=_ops_text("Open Video Editor"))
    if active_has_still_image:
        layout.operator(CopyMaterialImageToClipboard.bl_idname, text=_ops_text("Material -> Clipboard"))
    if BAS_OT_canvas_from_clipboard.poll(context):
        layout.operator(BAS_OT_canvas_from_clipboard.bl_idname, text=_ops_text("Clipboard -> Canvas"))
    if still_canvas_count:
        layout.operator(BAS_OT_canvas_to_reference_images.bl_idname, text=_ops_text("Send to Reference"))
        if not has_video_canvas_target:
            # Same targets as a video canvas's frame menu; an image canvas sends its own image.
            layout.menu(VideoFrameSendMenu.bl_idname, text=_ops_text("Send Image To"), icon="IMAGE_DATA")
        layout.operator(
            BAS_OT_canvas_apply_to_world_environment.bl_idname,
            text=_ops_text("Apply to World"),
        )
    if still_targets:
        layout.operator(FillMaterialImageSolid.bl_idname, text=_ops_text("Fill board"))
    if still_canvas_count >= 2:
        layout.operator(BAS_OT_merge_canvases.bl_idname, text=_ops_text("Merge Canvases"))
    if still_targets:
        layout.operator(ExportMaterialImage.bl_idname, text=_ops_text("Export Image"))
    layout.separator()


def draw_whiteboard_editor_menus(self, context):
    layout = self.layout
    layout.menu(WhiteboardMenu.bl_idname, text=WhiteboardMenu.bl_label)


clss = [
    AIStudioImagePanel,
    AIStudioEditMaskPanel,
    AIStudioHistoryPanel,
    AIStudioScenePanel,
    AIStudioDebugPanel,
    SelectMaskMenu,
    RenderButtonMenu,
    VideoFrameSendMenu,
    WhiteboardMenu,
]

register_classes, unregister_classes = bpy.utils.register_classes_factory(clss)


def register():
    register_classes()
    bpy.types.VIEW3D_HT_header.append(draw_ai_studio_button)
    bpy.types.IMAGE_HT_header.append(draw_ai_studio_edit_button)
    bpy.types.VIEW3D_MT_object_context_menu.prepend(draw_ai_studio_object_context_menu)
    bpy.types.VIEW3D_MT_editor_menus.append(draw_whiteboard_editor_menus)
    bpy.types.SEQUENCER_MT_editor_menus.append(draw_sequencer_tools)


def unregister():
    bpy.types.VIEW3D_HT_header.remove(draw_ai_studio_button)
    bpy.types.IMAGE_HT_header.remove(draw_ai_studio_edit_button)
    bpy.types.VIEW3D_MT_object_context_menu.remove(draw_ai_studio_object_context_menu)
    bpy.types.VIEW3D_MT_editor_menus.remove(draw_whiteboard_editor_menus)
    bpy.types.SEQUENCER_MT_editor_menus.remove(draw_sequencer_tools)
    unregister_classes()
