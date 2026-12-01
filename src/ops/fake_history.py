from __future__ import annotations

import bpy

from ..i18n.translations.zh_HANS import OPS_TCTX


class BAS_OT_add_fake_history(bpy.types.Operator):
    bl_idname = "bas.add_fake_history"
    bl_label = "Add Fake History"
    bl_description = "Add preview history for every generation type and task state"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "INTERNAL"}

    def execute(self, context: bpy.types.Context):
        from ..studio.clients.history import StudioHistory

        count = StudioHistory.get_instance().add_fake_items()
        self.report({"INFO"}, f"Added {count} fake history items")
        return {"FINISHED"}
