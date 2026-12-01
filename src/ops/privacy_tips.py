from __future__ import annotations

import bpy

from ..logger import logger
from ..utils import base_name, get_pref
from ..utils.blender_dialogs import track_dialog
from ..i18n import PROP_TCTX


def _addon_enabled() -> bool:
    return base_name in bpy.context.preferences.addons


def _persist_privacy_initialization(*, collect_version_data: bool) -> bool:
    """Persist the first-run decision so the startup prompt stays dismissed."""
    if not _addon_enabled():
        # A dialog left open across disabling the add-on has no preferences to write.
        return False
    pref = get_pref()
    pref.collect_version_data = collect_version_data
    pref.init_privacy = True
    try:
        result = bpy.ops.wm.save_userpref()
    except Exception:
        logger.exception("Unable to save privacy prompt dismissal")
        return False
    if "FINISHED" not in result:
        logger.error("Blender did not save privacy prompt dismissal: %s", result)
        return False
    return True


class PrivacyTips(bpy.types.Operator):
    """隐私提示"""
    bl_idname = "bas.privacy_tips"
    bl_label = "InfHeartOS Privacy Tips"

    # The dialog edits its own copy of the preference: a button bound to the
    # add-on preferences outlives them when the add-on is disabled while the
    # dialog is open, and Blender crashes redrawing it.
    collect_version_data: bpy.props.BoolProperty(
        default=True, name="Version Data",
        description="Check this box and we will collect your plugin version, Blender version, and hardware information", translation_context=PROP_TCTX)

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        self.collect_version_data = get_pref().collect_version_data
        wm = context.window_manager
        return track_dialog(self, wm.invoke_props_dialog(operator=self, width=350))

    def execute(self, _context: bpy.types.Context) -> set[str]:
        _persist_privacy_initialization(collect_version_data=self.collect_version_data)
        return {"FINISHED"}

    def cancel(self, _context: bpy.types.Context) -> None:
        # Closing the prompt is a safe dismissal: do not silently opt into
        # device statistics when the user did not confirm the checkbox.
        _persist_privacy_initialization(collect_version_data=False)

    def draw(self, _context: bpy.types.Context) -> None:
        column = self.layout.column()
        column.prop(self, "collect_version_data")
        column.label(
            text="Check this box and we will collect your plugin version, Blender version, and hardware information")
        column.label(text="to better serve you")
        if bpy.app.version >= (4, 2, 0):
            column.separator(type="LINE")
        else:
            column.separator()
        column.separator()
        column.label(text="You can also change this setting later in Preferences")
