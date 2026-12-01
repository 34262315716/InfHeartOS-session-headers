import json

import bpy
from bpy.app.translations import pgettext_iface as iface

from ..i18n import OPS_TCTX
from ..studio.agent import get_builtin_mcp_server
from ..utils import get_pref


def _op(msgid: str) -> str:
    return iface(msgid, msgctxt=OPS_TCTX)


class CopyBuiltinMCPConfig(bpy.types.Operator):
    bl_idname = "bas.copy_builtin_mcp_config"
    bl_label = "Copy MCP Connection"
    bl_description = "Copy the built-in MCP URL and Bearer token as JSON"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    def execute(self, context: bpy.types.Context) -> set[str]:
        snapshot = get_builtin_mcp_server().snapshot()
        if snapshot["status"] != "ready":
            self.report({"ERROR"}, _op("Built-in MCP server is not ready"))
            return {"CANCELLED"}
        context.window_manager.clipboard = json.dumps(
            {
                "url": snapshot["endpoint"],
                "headers": {
                    "Authorization": f"Bearer {snapshot['token']}",
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        self.report({"INFO"}, _op("MCP connection copied"))
        return {"FINISHED"}


class RestartBuiltinMCPServer(bpy.types.Operator):
    bl_idname = "bas.restart_builtin_mcp_server"
    bl_label = "Restart MCP Server"
    bl_description = "Restart the loopback MCP server and rotate its Bearer token"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    def execute(self, _context: bpy.types.Context) -> set[str]:
        server = get_builtin_mcp_server()
        if not get_pref().enable_builtin_mcp_server:
            self.report({"ERROR"}, _op("Built-in MCP server is disabled"))
            return {"CANCELLED"}
        if not server.restart(get_pref().builtin_mcp_port):
            self.report(
                {"ERROR"},
                server.error_message or _op("MCP restart failed"),
            )
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            _op("MCP server restarted and token rotated"),
        )
        return {"FINISHED"}
