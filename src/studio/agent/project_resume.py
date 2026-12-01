"""Restore Genesis only after an explicitly requested original-file handoff."""
from __future__ import annotations

import bpy

from . import project_context, project_handoff
from ...logger import logger


def after_file_load() -> None:
    if project_handoff.matches_loaded_file(*project_context.snapshot()):
        bpy.app.timers.register(_restore_genesis, first_interval=.25)


def _restore_genesis() -> None:
    if not project_handoff.matches_loaded_file(*project_context.snapshot()):
        return None
    # Deferred imports break the lifecycle -> service -> panels -> lifecycle
    # registration cycle; the callback runs after Blender restores its windows.
    from .runtime.service import AgentService
    from ..panels.app import AIStudio
    from ..panels.types import AIStudioPanelType

    try:
        service = AgentService.get_instance()
        session = service.session_for_current_project()
        for window in bpy.context.window_manager.windows:
            area = next((area for area in window.screen.areas if area.type == 'VIEW_3D'), None)
            if area is None:
                continue
            region = next((region for region in area.regions if region.type == 'WINDOW'), None)
            if region is None:
                continue
            with bpy.context.temp_override(window=window, area=area, region=region):
                bpy.ops.bas.open_ai_studio('INVOKE_DEFAULT')
            for app in AIStudio.list_apps():
                app.welcome_hub.dismiss()
                app.training_center.dismiss()
                app.select_active_panel(AIStudioPanelType.AI_AGENT)
                app.agent_panel._switch_session(session.id)
            break
    except Exception:
        logger.exception("Cannot restore Genesis after opening a conversation's source file")
    return None
