"""Dispatch explicit chip clicks outside draw, bound to their source session."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..project_context import capture_guard

if TYPE_CHECKING:
    from ...panels.app import AIStudio
    from ..transcript import Message

from ...scene_actions.action_registry import get_action_spec
from ....i18n import _T
from ....logger import logger


_DELIVERED = frozenset({"queued", "running", "sent", "done", "prepared"})


def execute_message_suggestion(app: AIStudio, action_id: str, *, message: Message | None = None,
                               index: int | None = None, target: str = "", session_id: str = "") -> bool:
    spec = get_action_spec(action_id)
    panel = getattr(app, "agent_panel", None)
    if spec is None or panel is None:
        app.push_error_message(_T("This suggestion is unavailable"))
        return False
    session_id = session_id or panel._session_id
    session = panel.service.get_session(session_id)
    if session is None or message is None:
        app.push_error_message(_T("The suggestion conversation is no longer available"))
        return False
    ownership_error = panel.service.conversation_execution_error(session_id)
    if ownership_error:
        app.push_error_message(_T(ownership_error))
        return False
    owner_valid = capture_guard()
    transcript = session.transcript
    with transcript.lock:
        if not any(value is message for value in transcript.messages):
            app.push_error_message(_T("The suggestion conversation is no longer available"))
            return False
        record = next((value for value in message.suggestions
                       if value.get("id") == spec.id and value.get("target", "") == target), None)
        if record is None or not record.get("enabled", True):
            app.push_error_message(_T("This suggestion is unavailable"))
            return False
        if record.get("status") in _DELIVERED:
            return False
        # Only the target of the clicked, persisted record is a user request.
        # A callback argument cannot inject a different message or tool name.
        prompt = str(record.get("target", "")).strip()
        if spec.id == "write_intent" and not prompt and record.get("label") in {"回答这个问题", "继续描述目标"}:
            app.push_error_message(_T("Reopen this conversation to refresh the older suggestion"))
            return False
        record["status"], record["status_reason"] = "queued", "Suggestion queued"
        transcript.version += 1

    def status(value, reason=""):
        with transcript.lock:
            record["status"], record["status_reason"] = value, reason
            transcript.version += 1
        # Run from the modal queue, never the draw callback. Checkpoints after
        # sending may have raced this status update, so save the final state.
        store = getattr(panel.service, "store", None)
        if store is not None and panel.service.get_session(session_id) is session:
            try:
                store.save(session)
            except Exception:
                logger.exception("Cannot persist suggestion status")

    def run(_context):
        try:
            if (app.is_closed() or app.should_exit()
                    or panel.service.get_session(session_id) is not session
                    or not any(value is message for value in transcript.messages)):
                status("failed", "The suggestion conversation is no longer available")
                app.push_error_message(_T("The suggestion conversation is no longer available"))
                return
            ownership_error = panel.service.conversation_execution_error(session_id)
            if not owner_valid() or ownership_error:
                reason = ownership_error or "The Blender project changed. The suggestion was not started."
                status("failed", reason)
                app.push_error_message(_T(reason))
                return
            # Legacy write_intent records with text get the same real send
            # path. A new followup has no dependency on the scene selection.
            if spec.id == "followup" or (spec.id == "write_intent" and prompt):
                if not prompt:
                    raise ValueError("This suggestion has no executable request")
                outcome = panel.send_suggestion(session_id, prompt)
                status(outcome, {"sent": "Suggestion sent", "queued": "Suggestion queued",
                                 "failed": "Suggestion could not be sent"}.get(outcome, ""))
                return
            status("running", "Running suggestion")

            def complete(result):
                successful = result.status == "success"
                status("done" if successful else "failed", result.message)
                if not successful:
                    app.push_error_message(_T(result.message))

            accepted = app._execute_asset_suggestion(spec.id, message=message,
                session_id=session_id, on_done=complete)
            if not accepted:
                status("failed", "This suggestion cannot run right now")
            elif spec.execution_mode in {"draft", "analysis"}:
                status("prepared", "Suggestion preparation opened")
        except Exception as error:
            logger.exception("Suggestion execution failed")
            status("failed", str(error))
            app.push_error_message(_T(str(error)))

    try:
        app.schedule_action(run)
    except Exception as error:
        # Queue setup is the only work that happens inside draw. Do not save
        # files here or leave a disabled chip when scheduling was refused.
        with transcript.lock:
            record["status"], record["status_reason"] = "failed", str(error)
            transcript.version += 1
        logger.exception("Cannot queue suggestion execution")
        app.push_error_message(_T(str(error)))
        return False
    return True
