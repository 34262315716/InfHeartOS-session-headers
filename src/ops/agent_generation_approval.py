from textwrap import wrap

import bpy
from bpy.app.translations import pgettext_iface as iface

from ..i18n import OPS_TCTX, PROP_TCTX, _T
from ..studio.generation.approval import (
    GenerationApprovalDetails,
    GenerationApprovalManager,
    MediaGenerationApprovalDetails,
    PermissionScope,
)
from ..utils.blender_dialogs import track_dialog


def _op(msgid: str) -> str:
    return iface(msgid, msgctxt=OPS_TCTX)


def _prop(msgid: str) -> str:
    return iface(msgid, msgctxt=PROP_TCTX)


def _general(msgid: str) -> str:
    return iface(msgid)


class ConfirmAgentModelGeneration(bpy.types.Operator):
    bl_idname = "bas.confirm_agent_model_generation"
    bl_label = "Confirm AI Generation"
    bl_description = "Approve an AI generation request and account credit charge"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    request_id: bpy.props.StringProperty(options={"HIDDEN"})
    approval_scope: bpy.props.EnumProperty(
        name="Authorization",
        description="Choose how long this generation permission remains valid",
        items=(
            (
                PermissionScope.ONCE.value,
                "Allow Once",
                "Approve only this generation request",
            ),
            (
                PermissionScope.SESSION.value,
                "This Session",
                "Approve matching requests in the current Agent session",
            ),
            (
                PermissionScope.ALWAYS.value,
                "Always Allow",
                "Save a matching permission rule for future sessions",
            ),
        ),
        default=PermissionScope.ONCE.value,
        translation_context=PROP_TCTX,
    )

    def invoke(
        self,
        context: bpy.types.Context,
        _event: bpy.types.Event,
    ) -> set[str]:
        details = GenerationApprovalManager.get_instance().get_details(
            self.request_id
        )
        if details is None:
            return {"CANCELLED"}
        self.approval_scope = PermissionScope.ONCE.value
        return track_dialog(self, context.window_manager.invoke_props_dialog(self, width=520))

    def draw(self, _context: bpy.types.Context) -> None:
        details = GenerationApprovalManager.get_instance().get_details(
            self.request_id
        )
        layout = self.layout
        if details is None:
            layout.label(
                text=_op("This approval request has expired."),
                icon="ERROR",
            )
            return

        if isinstance(details, MediaGenerationApprovalDetails):
            self._draw_media_details(layout, details)
        else:
            self._draw_model_details(layout, details)
        notice = GenerationApprovalManager.get_instance().get_notice(
            self.request_id
        )
        if notice:
            policy = layout.box()
            policy.alert = True
            policy.label(
                text=_op("Manual approval required: {reason}").format(
                    reason=_general(notice)
                ),
                icon="INFO",
            )
        self._draw_authorization_scope(layout, details)

    @staticmethod
    def _draw_cost(
        layout: bpy.types.UILayout,
        details: GenerationApprovalDetails | MediaGenerationApprovalDetails,
    ) -> None:
        cost = (
            str(details.estimated_credits)
            if details.estimated_credits is not None
            else _op("Unknown")
        )
        info = layout.box()
        info.label(
            text=_op("Estimated credits: {credits}").format(credits=cost),
            icon="INFO",
        )
        if details.available_credits is not None:
            info.label(
                text=_op("Current balance: {credits}").format(
                    credits=details.available_credits
                )
            )

    def _draw_authorization_scope(
        self,
        layout: bpy.types.UILayout,
        details: GenerationApprovalDetails | MediaGenerationApprovalDetails,
    ) -> None:
        scope = layout.box()
        scope.label(text=_op("Authorization:"), icon="LOCKED")
        if details.estimated_credits is None:
            scope.label(
                text=_op("Unknown-cost requests can only be allowed once."),
                icon="INFO",
            )
            scope.label(text=_op("Cancel rejects this request."))
            return
        scope.prop(self, "approval_scope", expand=True)
        if self.approval_scope == PermissionScope.SESSION.value:
            scope.label(
                text=_op(
                    "Matching requests up to this cost are allowed for this Agent session."
                )
            )
        elif self.approval_scope == PermissionScope.ALWAYS.value:
            scope.label(
                text=_op(
                    "A matching rule up to this cost is saved in permissions.json."
                )
            )
        else:
            scope.label(text=_op("Only this request will be allowed."))
        scope.label(text=_op("Cancel rejects this request."))

    def _draw_model_details(
        self,
        layout: bpy.types.UILayout,
        details: GenerationApprovalDetails,
    ) -> None:

        warning = layout.box()
        warning.alert = True
        if details.is_text_input:
            warning.label(text=_T("This action spends account credits."), icon="ERROR")
        elif len(details.assets) > 1:
            warning.label(
                text=_T("This action uploads local reference images and spends account credits."),
                icon="ERROR",
            )
        else:
            warning.label(
                text=_op(
                    "This action uploads a local image and spends account credits."
                ),
                icon="ERROR",
            )

        self._draw_cost(layout, details)
        info = layout.box()
        info.label(
            text=_op("Model: {model}").format(model=details.model_name),
            icon="OPTIONS",
        )
        if details.is_text_input or details.assets:
            mode = _T("Text to 3D", PROP_TCTX) if details.is_text_input else _T(details.input_mode, PROP_TCTX)
            info.label(
                text=_T("Input mode: {mode}").format(mode=mode)
            )
        if details.is_text_input:
            info.label(text=_op("Prompt:"))
            for line in wrap(details.prompt, width=42, max_lines=5, placeholder="…"):
                info.label(text=line)
            if details.negative_prompt:
                info.label(text=_T("Negative Prompt", PROP_TCTX))
                for line in wrap(details.negative_prompt, width=42, max_lines=3, placeholder="…"):
                    info.label(text=line)
        elif details.assets:
            info.label(
                text=_T("Reference images: {count}").format(count=len(details.assets))
            )
            for asset in details.assets:
                name = (
                    f"{_T(asset.role_label)}: {asset.name}"
                    if asset.role else asset.name
                )
                info.label(
                    text=_T("Image: {name}").format(name=name),
                    icon="IMAGE_DATA",
                )
                info.label(text=_T("Local path: {path}").format(path=asset.path))
                info.label(
                    text=_T("File: {mime_type}, {size_mb:.2f} MB").format(
                        mime_type=asset.mime_type,
                        size_mb=asset.size_bytes / (1024 * 1024),
                    )
                )
        else:
            info.label(
                text=_op("Image: {name}").format(name=details.image_name),
                icon="IMAGE_DATA",
            )
            info.label(
                text=_op("Local path: {path}").format(path=details.image_path)
            )
            info.label(
                text=_op("File: {mime_type}, {size_mb:.2f} MB").format(
                    mime_type=details.image_mime_type,
                    size_mb=details.image_size_bytes / (1024 * 1024),
                )
            )

        params = layout.box()
        params.label(
            text=_op("Face limit: {face_limit}").format(
                face_limit=details.face_limit
            )
        )
        params.label(
            text=_op("Texture: {texture_type}").format(
                texture_type=_prop(details.texture_type)
            )
        )
        params.label(
            text=_op("Texture quality: {quality}").format(
                quality=_prop(details.texture_quality)
            )
        )
        params.label(
            text=_op("Match physical dimensions: {auto_size}").format(
                auto_size=_prop(details.auto_size)
            )
        )
        for name, value in details.parameters:
            params.label(text=f"{_prop(name)}: {_prop(str(value))}")

    def _draw_media_details(
        self,
        layout: bpy.types.UILayout,
        details: MediaGenerationApprovalDetails,
    ) -> None:
        warning = layout.box()
        warning.alert = True
        if details.assets:
            warning.label(
                text=_op(
                    "This action uploads local reference images and spends account credits."
                ),
                icon="ERROR",
            )
        else:
            warning.label(
                text=_op("This action spends account credits."),
                icon="ERROR",
            )

        self._draw_cost(layout, details)
        info = layout.box()
        media_label = (
            _op("Image")
            if details.generation_type == "IMAGE_GENERATION"
            else _op("Video")
        )
        info.label(
            text=_op("Generation type: {media_type}").format(
                media_type=media_label
            )
        )
        info.label(
            text=_op("Model: {model_name}").format(
                model_name=details.model_name
            )
        )
        prompt_box = layout.box()
        prompt_box.label(text=_op("Prompt:"))
        prompt_box.label(text=details.prompt[:240])

        if details.assets:
            assets = layout.box()
            assets.label(
                text=_op("Reference images: {count}").format(
                    count=len(details.assets)
                )
            )
            for asset in details.assets:
                assets.label(
                    text=_op("{name} — {mime_type}, {size_mb:.2f} MB").format(
                        name=asset.name,
                        mime_type=asset.mime_type,
                        size_mb=asset.size_bytes / (1024 * 1024),
                    )
                )

        if details.parameters:
            params = layout.box()
            for name, value in details.parameters:
                params.label(text=f"{_prop(name)}: {_prop(value)}")

    def execute(self, _context: bpy.types.Context) -> set[str]:
        accepted = GenerationApprovalManager.get_instance().resolve(
            self.request_id,
            approved=True,
            scope=self.approval_scope,
        )
        return {"FINISHED"} if accepted else {"CANCELLED"}

    def cancel(self, _context: bpy.types.Context) -> None:
        GenerationApprovalManager.get_instance().resolve(
            self.request_id,
            approved=False,
            reason="Generation approval was declined",
        )
