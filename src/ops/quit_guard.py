from __future__ import annotations

import bpy

from ..i18n import _T
from ..logger import logger
from ..studio.agent.runtime.service import AgentService
from ..utils.blender_dialogs import track_dialog

_MAX_LISTED_AGENTS = 6


def _running_agent_titles() -> list[str]:
    """Titles of sessions whose agent thread is alive; never creates the service."""
    service = AgentService.instance_if_created()
    if service is None:
        return []
    titles = []
    for session_id in service.running_session_ids():
        session = service.get_session(session_id)
        titles.append(session.title or session_id if session is not None else session_id)
    return titles


def _stop_running_agents() -> None:
    service = AgentService.instance_if_created()
    if service is None:
        return
    for session_id in service.running_session_ids():
        try:
            service.stop(session_id)
        except Exception:
            logger.exception("Unable to stop agent %s before quit", session_id)


class BAS_OT_quit_guard(bpy.types.Operator):
    """Quit Blender, warning first when agents are still running"""
    bl_idname = "bas.quit_guard"
    bl_label = "Quit Blender"

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        if not _running_agent_titles():
            return self.execute(context)
        return track_dialog(self, context.window_manager.invoke_props_dialog(
            self, width=420, confirm_text=_T("Stop Agents and Quit")))

    def draw(self, _context: bpy.types.Context) -> None:
        titles = _running_agent_titles()
        col = self.layout.column(align=True)
        col.label(text=_T("{count} agent(s) still running:").format(count=len(titles)), icon="ERROR")
        for title in titles[:_MAX_LISTED_AGENTS]:
            col.label(text=f"  • {title[:60]}", translate=False)
        if len(titles) > _MAX_LISTED_AGENTS:
            col.label(text="  " + _T("…and {count} more").format(count=len(titles) - _MAX_LISTED_AGENTS),
                      translate=False)
        col.separator()
        col.label(text=_T("Quitting now will interrupt them. Continue?"), translate=False)

    def execute(self, _context: bpy.types.Context) -> set[str]:
        _stop_running_agents()
        # Delegate to Blender's own quit so unsaved-file prompts still apply.
        bpy.ops.wm.quit_blender("INVOKE_DEFAULT")
        return {"FINISHED"}


classes = (BAS_OT_quit_guard,)
