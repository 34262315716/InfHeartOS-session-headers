"""Undo integration for file-, asset- and session-owned focus actions."""
import bpy

from ..i18n import _T
from ..studio.local_references.focus_mutations import execute_request


class BAS_OT_asset_focus_mutation(bpy.types.Operator):
    bl_idname = "bas.asset_focus_mutation"
    bl_label = "Change asset focus"
    bl_options = {"INTERNAL", "UNDO"}

    token: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, _context: bpy.types.Context) -> set[str]:
        try:
            return {"FINISHED"} if execute_request(self.token) else {"CANCELLED"}
        except (ValueError, RuntimeError, OSError) as error:
            self.report({"ERROR"}, _T(str(error)))
            return {"CANCELLED"}


classes = (BAS_OT_asset_focus_mutation,)
