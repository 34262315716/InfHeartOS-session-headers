"""Native consent, frozen preview, local export and asynchronous upload."""
from pathlib import Path
import textwrap
import time

import bpy
from bpy_extras.io_utils import ExportHelper

from ..i18n import _T, PROP_TCTX
from ..i18n.translations.zh_HANS import OPS_TCTX
from ..studio.account import error_report as reports
from ..studio.account.error_report_data import ReportOptions, export_report
from ..utils.blender_dialogs import track_dialog

_PREVIEW_LINES = 18


class UploadErrorReport(bpy.types.Operator):
    bl_idname = "bas.upload_error_report"
    bl_label = "Error Report"
    bl_description = "Preview diagnostics, export locally, or choose to upload"
    bl_translation_context = OPS_TCTX

    include_prompts: bpy.props.BoolProperty(name="Include prompts", default=True, options={"SKIP_SAVE"}, translation_context=PROP_TCTX)
    include_history: bpy.props.BoolProperty(name="Include recent generation history", default=True, options={"SKIP_SAVE"}, translation_context=PROP_TCTX)
    include_console: bpy.props.BoolProperty(name="Include detailed logs and console", default=True, options={"SKIP_SAVE"}, translation_context=PROP_TCTX)
    include_crash_log: bpy.props.BoolProperty(name="Include latest Blender crash log", default=True, options={"SKIP_SAVE"}, translation_context=PROP_TCTX)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        self.include_prompts = True
        self.include_history = True
        self.include_console = True
        self.include_crash_log = True
        return track_dialog(self, context.window_manager.invoke_props_dialog(self, width=720, confirm_text=_T("Prepare preview")))

    def draw(self, context: bpy.types.Context) -> None:
        # One plain column without icons, rows or boxes keeps every line on the same left edge.
        layout = self.layout
        layout.label(text=_T("Versions, system type and cache readiness are always included"))
        layout.label(text=_T("No scene files, images, account token or local paths are collected"))
        layout.prop(self, "include_prompts")
        layout.prop(self, "include_history")
        layout.prop(self, "include_console")
        layout.prop(self, "include_crash_log")
        layout.label(text=_T("Known credentials and user paths are redacted; review before sharing"))
        message = reports.status_message()
        if message:
            layout.label(text=_T(message))

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            options = ReportOptions(self.include_prompts, self.include_history, self.include_console, self.include_crash_log)
            snapshot = reports.capture_report(options, context)
            bpy.ops.bas.preview_error_report("INVOKE_DEFAULT", report_id=snapshot.report_id)
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, _T(str(exc)))
            return {"CANCELLED"}


class PreviewErrorReport(bpy.types.Operator):
    bl_idname = "bas.preview_error_report"
    bl_label = "Review Error Report"
    bl_translation_context = OPS_TCTX

    report_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    page: bpy.props.IntProperty(name="Preview page", default=1, min=1, options={"SKIP_SAVE"}, translation_context=PROP_TCTX)
    action: bpy.props.EnumProperty(
        name="Action",
        items=(("EXPORT", "Export locally", "Save this exact report without logging in"), ("UPLOAD", "Upload to service", "Send this exact report to the displayed service")),
        default="UPLOAD", options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )
    confirm_upload: bpy.props.BoolProperty(name="I agree to send this report to the service above", default=False, options={"SKIP_SAVE"}, translation_context=PROP_TCTX)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        try:
            snapshot = reports.get_report(self.report_id)
        except RuntimeError as exc:
            self.report({"ERROR"}, _T(str(exc)))
            return {"CANCELLED"}
        self._preview_lines = [part for line in snapshot.info.splitlines() for part in (textwrap.wrap(line, width=60, replace_whitespace=False, drop_whitespace=False) or [""])]
        self.page = 1
        self.action = "UPLOAD"
        self.confirm_upload = False
        return track_dialog(self, context.window_manager.invoke_props_dialog(self, width=820, confirm_text=_T("Continue")))

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        try:
            snapshot = reports.get_report(self.report_id)
        except RuntimeError as exc:
            layout.label(text=_T(str(exc)), icon="ERROR")
            return
        layout.label(text=_T("Upload destination: %s") % (snapshot.endpoint or _T("Not configured")))
        layout.label(text=_T("Local export does not contact this service"))
        layout.label(text=_T("Frozen report: %s") % snapshot.report_id)
        count = max(1, (len(self._preview_lines) + _PREVIEW_LINES - 1) // _PREVIEW_LINES)
        layout.label(text=_T("Total pages: %d") % count)
        layout.prop(self, "page")
        page = min(self.page, count)
        for line in self._preview_lines[(page - 1) * _PREVIEW_LINES:page * _PREVIEW_LINES]:
            layout.label(text=line, translate=False)
        layout.separator()
        layout.prop(self, "action", expand=True)
        if self.action == "UPLOAD":
            layout.label(text=_T("Uploading associates this report with your signed-in account"))
            layout.label(text=_T("Review the service privacy policy before uploading"))
            layout.prop(self, "confirm_upload")
            if not snapshot.identity.credential:
                layout.label(text=_T("Sign in before uploading; local export does not require signing in"))
            if reports.upload_busy():
                layout.label(text=_T("A report upload is already running"))

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            snapshot = reports.get_report(self.report_id)
            if self.action == "EXPORT":
                bpy.ops.bas.export_error_report("INVOKE_DEFAULT", report_id=snapshot.report_id)
                return {"FINISHED"}
            if not self.confirm_upload:
                # Ask once more instead of failing; the frozen report stays alive for the confirm dialog.
                bpy.ops.bas.confirm_upload_error_report("INVOKE_DEFAULT", report_id=snapshot.report_id)
                return {"FINISHED"}
            reports.upload_error_report_async(snapshot)
            self.report({"INFO"}, _T("Uploading report in background..."))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, _T(str(exc)))
            return {"CANCELLED"}

    def cancel(self, context: bpy.types.Context) -> None:
        reports.discard_report(self.report_id)


class ConfirmUploadErrorReport(bpy.types.Operator):
    bl_idname = "bas.confirm_upload_error_report"
    bl_label = "Upload Error Report"
    bl_translation_context = OPS_TCTX
    bl_options = {"INTERNAL"}

    report_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        return track_dialog(self, context.window_manager.invoke_confirm(
            self, event, title=_T("Upload Error Report"),
            message=_T("Do you agree to send this report to the service?"), confirm_text=_T("Agree and upload")))

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            reports.upload_error_report_async(reports.get_report(self.report_id))
            self.report({"INFO"}, _T("Uploading report in background..."))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, _T(str(exc)))
            return {"CANCELLED"}

    def cancel(self, context: bpy.types.Context) -> None:
        reports.discard_report(self.report_id)


class ExportErrorReport(bpy.types.Operator, ExportHelper):
    bl_idname = "bas.export_error_report"
    bl_label = "Export Error Report"
    bl_translation_context = OPS_TCTX
    filename_ext = ".json"

    report_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN"})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        self.filepath = str(Path(bpy.path.abspath("//")) / ("InfHeartOS-report-%s.json" % time.strftime("%Y%m%d-%H%M%S")))
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            snapshot = reports.get_report(self.report_id)
            path = Path(self.filepath)
            if path.suffix.lower() != ".json":
                path = path.with_suffix(".json")
            export_report(snapshot, path)
            reports.discard_report(self.report_id)
            self.report({"INFO"}, _T("Report exported locally; nothing was uploaded"))
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, _T(str(exc)))
            return {"CANCELLED"}

    def cancel(self, context: bpy.types.Context) -> None:
        reports.discard_report(self.report_id)


classes = (UploadErrorReport, PreviewErrorReport, ConfirmUploadErrorReport, ExportErrorReport)
