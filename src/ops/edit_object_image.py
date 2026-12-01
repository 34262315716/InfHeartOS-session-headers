from __future__ import annotations

import bpy

from ..i18n.translations.zh_HANS import OPS_TCTX
from .copy_material_image_to_clipboard import first_image_from_object_materials, _resolve_image_path


class EditObjectImage(bpy.types.Operator):
    """Open the first image texture from the active object's materials in AI image editor."""

    bl_idname = "bas.edit_object_image"
    bl_label = "Image Edit (AI)"
    bl_description = "Open the first image texture from the active object's materials in AI image editor."
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and len(getattr(obj, "material_slots", [])) > 0

    def execute(self, context: bpy.types.Context):
        obj = context.active_object
        if not obj:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No active object"))
            return {"CANCELLED"}

        image = first_image_from_object_materials(obj)
        if not image:
            self.report(
                {"ERROR"},
                bpy.app.translations.pgettext("No image texture found in materials"),
            )
            return {"CANCELLED"}

        path = _resolve_image_path(image)
        if not path:
            self.report(
                {"ERROR"},
                bpy.app.translations.pgettext("Could not resolve image file path"),
            )
            return {"CANCELLED"}

        return bpy.ops.bas.open_image_in_new_window("INVOKE_DEFAULT", image_path=path)
