import bpy
from bpy.app.translations import pgettext_iface as iface

from ..i18n import OPS_TCTX
from ..studio.agent.attachment_approval import (
    AttachmentTransferApprovalManager,
)
from ..utils.blender_dialogs import track_dialog


def _op(msgid: str) -> str:
    return iface(msgid, msgctxt=OPS_TCTX)


class ConfirmAgentAttachmentTransfer(bpy.types.Operator):
    bl_idname = "bas.confirm_agent_attachment_transfer"
    bl_label = "Confirm MCP Attachment Transfer"
    bl_description = "Approve sending local attachments to a remote MCP server"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    request_id: bpy.props.StringProperty(options={"HIDDEN"})

    def invoke(
        self,
        context: bpy.types.Context,
        _event: bpy.types.Event,
    ) -> set[str]:
        details = AttachmentTransferApprovalManager.get_instance().get_details(
            self.request_id
        )
        if details is None:
            return {"CANCELLED"}
        return track_dialog(self, context.window_manager.invoke_props_dialog(self, width=540))

    def draw(self, _context: bpy.types.Context) -> None:
        details = AttachmentTransferApprovalManager.get_instance().get_details(
            self.request_id
        )
        layout = self.layout
        if details is None:
            layout.label(
                text=_op("This approval request has expired."),
                icon="ERROR",
            )
            return

        warning = layout.box()
        warning.alert = True
        warning.label(
            text=_op(
                "This action sends local attachments to a remote MCP server."
            ),
            icon="ERROR",
        )

        target = layout.box()
        target.label(
            text=_op("MCP server: {server}").format(
                server=details.server_name
            ),
            icon="NETWORK_DRIVE",
        )
        target.label(
            text=_op("Tool: {tool}").format(tool=details.tool_name)
        )

        files = layout.box()
        for item in details.items:
            files.label(
                text=_op("{name} — {mime_type}, {size_mb:.2f} MB").format(
                    name=item.name,
                    mime_type=item.mime_type,
                    size_mb=item.size_bytes / (1024 * 1024),
                ),
                icon="IMAGE_DATA"
                if item.mime_type.startswith("image/")
                else "FILE",
            )
        layout.label(text=_op("Choose OK to approve this request once."))

    def execute(self, _context: bpy.types.Context) -> set[str]:
        accepted = AttachmentTransferApprovalManager.get_instance().resolve(
            self.request_id,
            approved=True,
        )
        return {"FINISHED"} if accepted else {"CANCELLED"}

    def cancel(self, _context: bpy.types.Context) -> None:
        AttachmentTransferApprovalManager.get_instance().resolve(
            self.request_id,
            approved=False,
            reason="Attachment transfer approval was declined",
        )
