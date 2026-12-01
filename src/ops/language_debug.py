"""Developer shortcut that switches Blender's interface language for translation checks."""
from __future__ import annotations

import bpy

from ..i18n import OPS_TCTX, PROP_TCTX
from ..i18n.locales import LANGUAGE_NAMES, SUPPORTED_LOCALES, set_interface_language


class BAS_OT_debug_set_language(bpy.types.Operator):
    bl_idname = "bas.debug_set_language"
    bl_label = "Switch Interface Language"
    bl_description = "Switch Blender's interface language to check the add-on's translations"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "INTERNAL"}

    language: bpy.props.EnumProperty(
        name="Language",
        translation_context=PROP_TCTX,
        items=[(code, LANGUAGE_NAMES[code], "") for code in SUPPORTED_LOCALES],
        default="zh_HANS",
    )

    def execute(self, _context: bpy.types.Context) -> set[str]:
        set_interface_language(self.language)
        return {"FINISHED"}
