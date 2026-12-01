from __future__ import annotations

import array

import bpy

from ..i18n.translations.zh_HANS import OPS_TCTX
from .copy_material_image_to_clipboard import first_image_from_object_materials
from .object_targets import collect_targets_with_material_slots
from ..utils.blender_dialogs import track_dialog
from ..i18n import PROP_TCTX


class FillMaterialImageSolid(bpy.types.Operator):
    """Fill the first image texture from the active object's materials with a solid color."""

    bl_idname = "bas.fill_material_image_solid"
    bl_label = "Fill board"
    bl_description = "Fill pixels of the first material image texture with a solid color"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    fill_color: bpy.props.FloatVectorProperty(
        name="Color",
        subtype="COLOR",
        size=3,
        default=(1.0, 1.0, 1.0),
        min=0.0,
        max=1.0,
        translation_context=PROP_TCTX,
    )
    fill_alpha: bpy.props.FloatProperty(
        name="Opacity",
        default=1.0,
        min=0.0,
        max=1.0,
        translation_context=PROP_TCTX,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(collect_targets_with_material_slots(context))

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        return track_dialog(self, context.window_manager.invoke_props_dialog(self, width=320))

    def draw(self, context: bpy.types.Context):
        layout = self.layout
        layout.prop(self, "fill_color", text="")
        layout.prop(self, "fill_alpha")

    def execute(self, context: bpy.types.Context):
        targets = collect_targets_with_material_slots(context)
        if not targets:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No active object"))
            return {"CANCELLED"}

        r, g, b = self.fill_color
        a = self.fill_alpha
        filled = 0
        skipped = 0

        for obj in targets:
            image = first_image_from_object_materials(obj)
            if not image:
                skipped += 1
                continue

            w, h = image.size
            if w < 1 or h < 1:
                skipped += 1
                continue

            n = w * h
            buf = array.array("f", [r, g, b, a]) * n

            if hasattr(image.pixels, "foreach_set"):
                image.pixels.foreach_set(buf)
            else:
                image.pixels = buf.tolist()

            image.update()
            filled += 1

        if filled == 0:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No image texture found in materials"))
            return {"CANCELLED"}
        if skipped:
            self.report({"WARNING"}, bpy.app.translations.pgettext("Filled %d images, skipped %d objects") % (filled, skipped))

        for area in context.screen.areas:
            if area.type == "IMAGE_EDITOR":
                area.tag_redraw()
        return {"FINISHED"}
