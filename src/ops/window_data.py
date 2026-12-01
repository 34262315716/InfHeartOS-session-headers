"""Preferences › Development › Clear Window Data: forget where Studio's panels and windows were left.

Panels, windows and the selection toolbar remember where the user dragged, resized or collapsed them, across
restarts; one dragged somewhere it can no longer be seen (a smaller screen, another monitor) stays lost. This puts
everything back in its default place, in the open Studio views and for the next session. Interface choices (scale,
spacing, theme) are not window data and stay.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import bpy

from ..i18n import OPS_TCTX, _T
from ..logger import logger
from ..utils import get_pref, mark_preferences_changed

if TYPE_CHECKING:
    from ..preferences import BlenderAIStudioPref


def clear_window_preferences(preferences: BlenderAIStudioPref) -> None:
    """The remembered panel and window places kept in the add-on preferences, back to their defaults."""
    preferences.studio_left_panel_width = 0.0
    preferences.studio_right_panel_width = 0.0
    preferences.studio_discovery_panel_places = ""
    preferences.studio_master_move_panel_places = ""
    preferences.studio_companion_places = ""
    preferences.studio_panel_margin_top = 20.0
    preferences.studio_panel_margin_bottom = 20.0
    preferences.activity_narration_position = (-1.0, -1.0)
    preferences.online_history_window_layout = ""
    preferences.scene_toolbar_collapsed = False
    preferences.scene_toolbar_place = (-1.0, -1.0)


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning(f"Could not remove the window data in {path}")


def clear_window_data(preferences: BlenderAIStudioPref) -> None:
    """Forget every remembered window place: the preferences, the open Studio views and the files beside them."""
    # Imported here: the Studio modules import the operators package while they load.
    from ..studio.gui.app.app import IMGUI_INI
    from ..studio.gui.window_bounds import reset_workbench_layout
    from ..studio.image_edit.editor_ui import workspace_preferences_path
    from ..studio.panels.app import AIStudio

    clear_window_preferences(preferences)
    for app in AIStudio.list_apps():
        reset_workbench_layout(app)
        app.reset_tool_bar_layout()
        app.settings_panel.reset_history_window_layout()
        app.forget_window_places()
    # The image workspace's panel widths and the ImGui windows' places (both reloaded at the next start).
    _remove(workspace_preferences_path())
    _remove(IMGUI_INI)


class ClearWindowData(bpy.types.Operator):
    bl_idname = "bas.clear_window_data"
    bl_label = "Clear Window Data"
    bl_description = ("Put panels, windows and the toolbar back in their default places, forgetting where they "
                      "were moved, resized or collapsed")
    bl_translation_context = OPS_TCTX

    def execute(self, context: bpy.types.Context) -> set[str]:
        clear_window_data(get_pref())
        mark_preferences_changed()
        for window in context.window_manager.windows:
            for area in window.screen.areas:
                area.tag_redraw()
        self.report({"INFO"}, _T("Window data cleared"))
        return {"FINISHED"}
