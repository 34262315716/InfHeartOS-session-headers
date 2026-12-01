"""Main-thread report capture and lifecycle adapter for native Blender operators."""
from __future__ import annotations

from pathlib import Path
import platform
import tempfile
from threading import current_thread, main_thread
import time
from uuid import uuid4

import bpy

from .core import Account
from .credential import Credential
from ..config.url_config import URLConfigManager
from .error_report_data import (
    JSONValue, ReportIdentity, ReportOptions, ReportSnapshot, latest_crash_log, report_endpoint, serialize_report,
)
from .error_report_transport import UploadManager, UploadRequest, UploadResult
from ...i18n import _T
from ...logger import logger, get_recent_logger_text, get_recent_console_text
from ...network import get_proxy_config
from ...timer import Timer
from ...utils import get_addon_version_str, get_pref

_REPORTS: dict[str, ReportSnapshot] = {}
_UPLOADS = UploadManager()
_LAST_RESULT: tuple[ReportIdentity, UploadResult] | None = None
_MAX_REPORTS = 4
_MAX_TEXT = 60000


def _require_main_thread() -> None:
    if current_thread() is not main_thread():
        raise RuntimeError("Diagnostic snapshots must be captured on the Blender main thread")


def current_identity() -> ReportIdentity:
    _require_main_thread()
    account = Account._INSTANCE
    if account is None:
        return ReportIdentity(URLConfigManager.get_instance().get_service_base_url(), Credential(token=""))
    return ReportIdentity(account.base_url, account.backend_credential, account.account_id, account._session_revision)


def _preferences() -> dict[str, JSONValue]:
    try:
        pref = get_pref()
        return {
            "output_cache_dir_not_writable": bool(pref.output_cache_dir_not_writable),
            "disable_system_prompt": bool(pref.disable_system_prompt),
        }
    except (AttributeError, KeyError, RuntimeError):
        return {"available": False}


def _crash_log_dirs() -> list[Path]:
    # bpy.app.tempdir is this session's blender_* folder; crash logs live in its parent.
    dirs: list[Path] = []
    if bpy.app.tempdir:
        dirs.append(Path(bpy.app.tempdir).parent)
    dirs.append(Path(tempfile.gettempdir()))
    return dirs


def _crash_log_content() -> dict[str, JSONValue]:
    crash = latest_crash_log(_crash_log_dirs(), max_chars=_MAX_TEXT)
    if crash is None:
        return {"found": False}
    return {"found": True, "name": crash.name, "modified": crash.modified, "text": crash.text}


def _optional_content(options: ReportOptions, context: bpy.types.Context) -> dict[str, JSONValue]:
    data: dict[str, JSONValue] = {}
    if options.include_prompts:
        try:
            data["current_scene_prompt"] = context.scene.blender_ai_studio_property.prompt[:_MAX_TEXT]
        except (AttributeError, RuntimeError):
            data["current_scene_prompt"] = ""
    if options.include_history:
        scene_items: list[JSONValue] = []
        try:
            for item in list(context.scene.blender_ai_studio_property.edit_history)[-10:]:
                # Explicit fields prevent arbitrary parameters, responses, paths,
                # or duplicated prompts leaking through a history-only opt-in.
                entry: dict[str, JSONValue] = {
                    "task_id": str(item.task_id),
                    "state": str(item.running_state),
                    "model": str(item.generation_model),
                    "generation_time": str(item.generation_time),
                }
                if options.include_prompts:
                    entry["prompt"] = item.prompt[:_MAX_TEXT]
                scene_items.append(entry)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            data["scene_history_unavailable"] = True
        data["scene_edit_history"] = scene_items
        # Import lazily: history initializes account callbacks and imports ops
        # transitively during Studio startup. Never construct history just to report.
        from ..clients.history.history import StudioHistory

        studio_items: list[JSONValue] = []
        history = StudioHistory._INSTANCE
        if history is not None:
            for item in history.items[:10]:
                entry = {
                    "task_id": item.task_id,
                    "state": item.status,
                    "model": item.model,
                    "elapsed_time": item.elapsed_time,
                    "estimated_cost": item.estimated_cost,
                }
                if options.include_prompts:
                    entry["prompt"] = item.spec.get_prompt()[:_MAX_TEXT]
                studio_items.append(entry)
        data["studio_history"] = studio_items
    if options.include_console:
        # Unstructured logs may repeat prompts and history; the dialog says so.
        # These bounded in-memory tails do not read unrelated files.
        data["logger_recent"] = get_recent_logger_text(limit=500)[-_MAX_TEXT:]
        data["console_recent"] = get_recent_console_text(limit=800)[-_MAX_TEXT:]
    if options.include_crash_log:
        data["blender_crash_log"] = _crash_log_content()
    return data


def capture_report(options: ReportOptions, context: bpy.types.Context) -> ReportSnapshot:
    _require_main_thread()
    identity = current_identity()
    try:
        endpoint = report_endpoint(identity.origin)
    except ValueError:
        endpoint = ""
    report_id = uuid4().hex
    data: dict[str, JSONValue] = {
        "schema": 2,
        "report_id": report_id,
        "timestamp": int(time.time()),
        "blender_version": bpy.app.version_string,
        "addon_version": get_addon_version_str(),
        "environment": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "background": bool(bpy.app.background),
        },
        "preferences": _preferences(),
        "included": {
            "prompts": options.include_prompts,
            "history": options.include_history,
            "detailed_logs": options.include_console,
            "crash_log": options.include_crash_log,
        },
        **_optional_content(options, context),
    }
    info = serialize_report(data, home=str(Path.home()), secrets=(identity.credential.token,))
    snapshot = ReportSnapshot(report_id, info, endpoint, identity, context.window.as_pointer() if context.window else 0)
    while len(_REPORTS) >= _MAX_REPORTS:
        _REPORTS.pop(next(iter(_REPORTS)))
    _REPORTS[report_id] = snapshot
    return snapshot


def get_report(report_id: str) -> ReportSnapshot:
    try:
        return _REPORTS[report_id]
    except KeyError as exc:
        raise RuntimeError("This report preview expired; prepare a new report") from exc


def discard_report(report_id: str) -> None:
    _REPORTS.pop(report_id, None)


def upload_busy() -> bool:
    return _UPLOADS.busy


def status_message() -> str:
    if _UPLOADS.busy:
        return "Uploading report in background..."
    if _LAST_RESULT is not None and _LAST_RESULT[0] == current_identity():
        return _LAST_RESULT[1].message
    return ""


def _record_result(snapshot: ReportSnapshot, result: UploadResult) -> bpy.types.Window | None:
    _require_main_thread()
    if current_identity() != snapshot.identity:
        return None
    window = next((item for item in bpy.context.window_manager.windows if item.as_pointer() == snapshot.window_pointer), None)
    if window is None:
        return None
    global _LAST_RESULT
    _LAST_RESULT = (snapshot.identity, result)
    # No original operator, RNA property, or closed dialog is retained by workers.
    if result.success:
        logger.info("Diagnostic upload completed: accepted")
    else:
        logger.warning("Diagnostic upload completed: failed endpoint=%s %s", snapshot.endpoint, result.detail or result.message)
    return window


def _complete_quietly(snapshot: ReportSnapshot, result: UploadResult) -> None:
    _record_result(snapshot, result)


def _complete(snapshot: ReportSnapshot, result: UploadResult) -> None:
    window = _record_result(snapshot, result)
    if window is None:
        return

    def draw(menu: bpy.types.Menu, context: bpy.types.Context) -> None:
        menu.layout.label(text=_T(result.message), icon="CHECKMARK" if result.success else "ERROR")

    with bpy.context.temp_override(window=window):
        bpy.context.window_manager.popup_menu(draw, title=_T("Error Report"), icon="INFO")
    for area in window.screen.areas:
        area.tag_redraw()


def upload_error_report_async(snapshot: ReportSnapshot, *, notify: bool = True) -> None:
    _require_main_thread()
    if not snapshot.identity.credential:
        raise RuntimeError("Sign in before uploading; local export does not require signing in")
    if current_identity() != snapshot.identity:
        raise RuntimeError("The account or service changed; prepare a new report")
    if not snapshot.endpoint:
        raise RuntimeError("The report service address is invalid")
    enabled, proxy_url = get_proxy_config()
    _UPLOADS.start(UploadRequest(snapshot, proxy_url if enabled else ""), Timer.put,
                   _complete if notify else _complete_quietly)
    discard_report(snapshot.report_id)


def send_issue_report() -> str:
    """Upload a full report ahead of a problem feedback without blocking it.

    The feedback composer's opt-in covers prompts, recent history, detailed
    logs and the latest Blender crash log.  Failures are logged only: the feedback itself must still be sent.
    Returns the report id, or an empty string when no upload started.
    """
    try:
        snapshot = capture_report(ReportOptions(True, True, True, True), bpy.context)
    except (AttributeError, RuntimeError, ValueError) as exc:
        logger.warning("Feedback error report was not captured: %s", exc)
        return ""
    try:
        upload_error_report_async(snapshot, notify=False)
    except RuntimeError as exc:
        discard_report(snapshot.report_id)
        logger.warning("Feedback error report was not uploaded: %s", exc)
        return ""
    return snapshot.report_id


def register() -> None:
    _UPLOADS.register()


def unregister() -> None:
    global _LAST_RESULT
    _UPLOADS.unregister()
    _REPORTS.clear()
    _LAST_RESULT = None
