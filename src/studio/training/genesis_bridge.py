"""Host adapters for dedicated Genesis drafts; preparing never sends a request."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import TYPE_CHECKING

from ..agent.transcript import PlanBlock, ToolCallBlock
from . import tool_scope

if TYPE_CHECKING:
    from ..agent.runtime.service import AgentService
    from ..agent.sessions import Session


@dataclass(frozen=True)
class PreparedSession:
    session_id: str
    draft_text: str
    resumed: bool


def _validate_scene(owner_id: str, attempt_id: str, scene_id: str, *, manual: bool = False) -> dict:
    # Avoid the host/runtime import cycle and defer Blender imports until the
    # host calls this adapter on the main thread.
    from .journey_scene import JourneyScene, inspect_scene
    if manual and scene_id:
        # Manual lessons admit native learner edits for host inspection only.
        # Tool execution retains its independent bounded-scene validation.
        return JourneyScene(owner_id, attempt_id, scene_id=scene_id, manual=True).snapshot()
    return inspect_scene(owner_id, attempt_id, scene_id)


def prepare_session(service: AgentService, *, lesson_id: str, attempt_id: str,
                    owner_id: str, scene_id: str, existing_session_id: str = "",
                    model_key: str = "", draft_text: str = "", live: bool = False,
                    generic: bool = False, manual: bool = False) -> PreparedSession:
    """Validate the current practice before opening a fresh or matching draft.

    The caller switches AgentPanel through its normal _switch_session path so
    its prior composer text, references and attachment placeholders are saved.
    Missing persisted sessions are an explicit recovery issue, never recreated
    silently. Resume only restores local capability; it does not send or retry.
    """
    _validate_scene(owner_id, attempt_id, scene_id, manual=manual)
    identity = dict(lesson_id=lesson_id, attempt_id=attempt_id,
                    owner_id=owner_id, scene_id=scene_id)
    if existing_session_id:
        session = service.get_session(existing_session_id)
        if session is None:
            raise ValueError("The previous training conversation is unavailable; inspect the saved attempt before starting a new one")
        if service.is_running(session.id):
            raise ValueError("The training conversation is still running; pause it and wait before reopening")
        tool_scope.activate_session(session, **identity)
        tool_scope.set_model_submission(session, live)
        tool_scope.set_scene_capabilities(session, generic=generic)
        service.store.save(session, strict=True)
        return PreparedSession(session.id, str(session.composer_draft.get("text", "")), True)
    session = service.create_session()
    tool_scope.bind_session(session, **identity)
    tool_scope.activate_session(session, **identity)
    tool_scope.set_model_submission(session, live)
    tool_scope.set_scene_capabilities(session, generic=generic)
    session.title = "训练场 / 实操练习"
    if model_key and service.config.resolve_model(model_key) is not None:
        session.model_key = model_key
    if not draft_text:
        draft_text = (
            "这是街角展台训练。请先用 training_inspect_scene 检查本次练习对象，"
            "再提交计划供我审阅；只有批准后才执行。只允许操作这次训练场景，"
            "不调用生成服务、脚本、文件工具或外部工具。"
            + ("目标：检查招牌比例，仅调整招牌，保留店体、雨棚和其他对象。"
               if "revise" in lesson_id or "repair" in lesson_id else
               "目标：建立店体、雨棚和招牌的简单体块，完成后检查实际对象。")
        )
    service.save_composer_draft(session.id, draft_text, [], metadata={"training_attempt": attempt_id})
    service.store.save(session, strict=True)
    return PreparedSession(session.id, draft_text, False)


def pause_session(service: AgentService, session_id: str) -> bool:
    """Freeze new scene writes; does not claim a remote model task is cancelled."""
    session = service.get_session(session_id)
    if session is None:
        return True
    stable = tool_scope.pause_session(session)
    service.store.save(session, strict=True)
    return stable


def observe_session(service: AgentService, session_id: str, *, attempt_id: str,
                    owner_id: str, scene_id: str) -> dict:
    """Report correlated tool evidence, never infer success from assistant prose.

    The host still inspects the actual owned scene before advancing the lesson;
    a successful historical edit does not prove its objects still exist today.
    """
    session = service.get_session(session_id)
    if session is None:
        return {"status": "missing", "session_id": session_id, "actions": []}
    with session.transcript.lock:
        value = tool_scope.scope(session)
        if (value.get("kind") != tool_scope.TRAINING_SCOPE
                or any(value.get(key) != expected for key, expected in
                       (("attempt_id", attempt_id), ("owner_id", owner_id), ("scene_id", scene_id)))):
            return {"status": "wrong_attempt", "session_id": session_id, "actions": []}
        plans = []
        actions = []
        seen = set()
        for message in session.transcript.messages[value["plan_start_index"]:]:
            for block in message.blocks:
                if isinstance(block, PlanBlock):
                    plans.append({"call_id": block.call_id, "status": block.status})
                elif isinstance(block, ToolCallBlock) and block.status == "success" and block.tool_name in tool_scope.WRITE_TOOLS:
                    try:
                        event = json.loads(block.result)
                    except (ValueError, TypeError):
                        continue
                    if (not isinstance(event, dict) or event.get("schema") != 1
                            or event.get("training_action") != block.tool_name
                            or event.get("session_id") != session_id
                            or any(event.get(key) != value[key] for key in tool_scope.IDENTITY_FIELDS)
                            or not event.get("event_id") or event["event_id"] in seen
                            or not any(plan["call_id"] == event.get("plan_call_id") and plan["status"] == "approved" for plan in plans)):
                        continue
                    seen.add(event["event_id"])
                    actions.append(event)
        return {"session_id": session_id, "status": session.run_status,
                "paused": value["paused"], "stable": tool_scope.is_stable(session),
                "interaction_mode": session.interaction_mode,
                "plan": plans[-1] if plans else {}, "actions": actions}
