from __future__ import annotations

import bpy

from ..i18n.translations.zh_HANS import OPS_TCTX
from ..online_update_addon import UpdateService


class BAS_OT_test_online_update(bpy.types.Operator):
    bl_idname = "bas.test_online_update"
    bl_label = "Test Online Update"
    bl_description = "Open the Studio update window and run the update without replacing the add-on files"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "INTERNAL"}

    def execute(self, context: bpy.types.Context):
        # Function-local: Studio panels import operators, so a module-level import is circular.
        from ..studio.panels.app import AIStudio

        if UpdateService.job.active:
            self.report({"WARNING"}, "An update is already in progress")
            return {"CANCELLED"}
        if UpdateService.get_last_version_data() is None:
            UpdateService.update_addon_version_info()
            self.report({"WARNING"}, "Fetching version information, try again in a moment")
            return {"CANCELLED"}
        app = AIStudio.get_instance(context) or next(iter(AIStudio.list_apps()), None)
        if app is None:
            self.report({"WARNING"}, "Open InfHeartOS Studio first")
            return {"CANCELLED"}
        UpdateService.job.reset()
        UpdateService.test_mode = True
        app.update_window.open()
        return {"FINISHED"}
