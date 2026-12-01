"""Fail-closed capabilities for an explicitly entered Genesis training attempt.

Persisted scope records ownership, not permission to resume execution. A live
activation belongs to the exact Session instance and Blender file epoch; the
host must validate its practice scene before calling activate_session again.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import json
import threading
from weakref import WeakKeyDictionary

from ..agent.project_context import capture_guard
from ..agent.sessions import Session
from ..agent.transcript import PlanBlock
from ..theme_collections import tool_scope as theme_scope

TRAINING_SCOPE = "training"
INSPECT_TOOL = "training_inspect_scene"
CREATE_TOOL = "training_create_blocks"
ADJUST_TOOL = "training_adjust_sign"
PRIMITIVE_TOOL = "training_create_primitive"
TRANSFORM_TOOL = "training_transform_object"
GENERIC_TOOLS = frozenset({PRIMITIVE_TOOL, TRANSFORM_TOOL})
READ_TOOLS = frozenset({INSPECT_TOOL})
WRITE_TOOLS = frozenset({CREATE_TOOL, ADJUST_TOOL}) | GENERIC_TOOLS
CONTROL_TOOLS = frozenset({"todo_write", "question", "submit_plan"})
ALLOWED_TOOLS = READ_TOOLS | WRITE_TOOLS | CONTROL_TOOLS
IDENTITY_FIELDS = ("lesson_id", "attempt_id", "owner_id", "scene_id")


@dataclass
class _Activation:
    identity: tuple[str, ...]
    guard: Callable[[], bool]
    paused: bool = False
    writes: int = 0


_lock = threading.RLock()
_active: WeakKeyDictionary[Session, _Activation] = WeakKeyDictionary()


def _identifier(value: str) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 128 and value == value.strip()


def parse_scope(raw: dict) -> dict:
    if (not isinstance(raw, dict) or raw.get("kind") != TRAINING_SCOPE
            or type(raw.get("schema")) is not int or raw["schema"] != 1
            or any(not _identifier(raw.get(key)) for key in IDENTITY_FIELDS)
            or type(raw.get("paused")) is not bool
            or type(raw.get("plan_start_index")) is not int
            or raw["plan_start_index"] < 0
            or type(raw.get("allow_model_submission")) is not bool):
        return {"kind": "invalid"}
    if "allow_generic_objects" in raw and type(raw["allow_generic_objects"]) is not bool:
        return {"kind": "invalid"}
    return dict(raw)


def scope(session: Session) -> dict:
    return parse_scope(session.tool_scope)


def _identity(value: dict) -> tuple[str, ...]:
    return tuple(value[key] for key in IDENTITY_FIELDS)


def bind_session(session: Session, *, lesson_id: str, attempt_id: str,
                 owner_id: str, scene_id: str) -> None:
    """Bind a newly created, empty session; never repurpose a user's chat."""
    with session.transcript.lock:
        if session.tool_scope or session.transcript.messages or session.api_messages or session.composer_draft:
            raise ValueError("Training requires a new empty conversation")
        value = dict(schema=1, kind=TRAINING_SCOPE, lesson_id=lesson_id,
                     attempt_id=attempt_id, owner_id=owner_id, scene_id=scene_id,
                     paused=True, plan_start_index=0, allow_model_submission=False)
        if parse_scope(value).get("kind") != TRAINING_SCOPE:
            raise ValueError("Invalid training ownership")
        session.tool_scope = value
        session.training_scope_required = True
        session.interaction_mode = "plan"
        session.mark_updated()


def activate_session(session: Session, *, lesson_id: str, attempt_id: str,
                     owner_id: str, scene_id: str) -> None:
    """Host-only after validating the scene. This does not submit or resume a run."""
    expected = (lesson_id, attempt_id, owner_id, scene_id)
    with session.transcript.lock, _lock:
        value = scope(session)
        if value.get("kind") != TRAINING_SCOPE or _identity(value) != expected:
            raise ValueError("The training conversation belongs to another attempt")
        existing = _active.get(session)
        if existing is not None and existing.writes:
            raise ValueError("Wait for the current practice action to finish")
        session.tool_scope = dict(value, paused=False)
        _active[session] = _Activation(expected, capture_guard())
        session.mark_updated()


def set_model_submission(session: Session, enabled: bool) -> None:
    """Explicit user choice for online model requests; defaults off."""
    with session.transcript.lock:
        value = scope(session)
        if value.get("kind") != TRAINING_SCOPE:
            raise ValueError("Invalid training scope")
        session.tool_scope = dict(value, allow_model_submission=bool(enabled))
        session.mark_updated()


def set_scene_capabilities(session: Session, *, generic: bool = False) -> None:
    """Host chooses supported tools before a run; model arguments cannot expand it."""
    with session.transcript.lock, _lock:
        value = scope(session)
        if value.get("kind") != TRAINING_SCOPE:
            raise ValueError("Invalid training scope")
        entry = _active.get(session)
        if entry is not None and entry.writes:
            raise ValueError("Wait for the current practice action before changing capabilities")
        session.tool_scope = dict(value, allow_generic_objects=bool(generic))
        session.mark_updated()


def allowed_scene_tools(session: Session) -> frozenset[str]:
    value = scope(session)
    if value.get("kind") != TRAINING_SCOPE:
        return frozenset()
    return READ_TOOLS | (WRITE_TOOLS if value.get("allow_generic_objects", False)
                         else WRITE_TOOLS - GENERIC_TOOLS)


def model_submission_error(session: Session) -> str:
    raw = session.tool_scope
    if raw in (None, {}) and not session.__dict__.get("training_scope_required", False):
        return ""
    # Image-to-scene and the card Rewrite/Translate conversations ("text_only", no tools) send as usual.
    if (isinstance(raw, dict) and raw.get("kind") in {"image_scene", "text_only"}
            and not session.__dict__.get("training_scope_required", False)):
        return ""
    if (theme_scope.parse(raw).get("kind") == theme_scope.KIND
            and not session.__dict__.get("training_scope_required", False)):
        return ""
    value = scope(session)
    if value.get("kind") != TRAINING_SCOPE:
        return "This conversation has an invalid tool scope; no model request was sent."
    if not value["allow_model_submission"]:
        return "Model submission is unavailable for this training step; no service request was made."
    with _lock:
        entry = _active.get(session)
        if entry is None or entry.identity != _identity(value) or not entry.guard():
            return "Re-enter this training attempt before sending a model request."
        if entry.paused or value["paused"]:
            return "Training is paused. Resume it before sending another model request."
    return ""


def allows_model_submission(session: Session) -> bool:
    return not model_submission_error(session)


def pause_session(session: Session) -> bool:
    """Freeze new writes immediately; False means an entered write is finishing."""
    with session.transcript.lock, _lock:
        value = scope(session)
        if value.get("kind") != TRAINING_SCOPE:
            raise ValueError("Invalid training scope")
        session.tool_scope = dict(value, paused=True)
        entry = _active.get(session)
        if entry is not None:
            entry.paused = True
        session.mark_updated()
        return entry is None or entry.writes == 0


def is_stable(session: Session) -> bool:
    with _lock:
        entry = _active.get(session)
        return entry is None or entry.writes == 0


def approved_plan_id(session: Session) -> str:
    with session.transcript.lock:
        value = scope(session)
        if value.get("kind") != TRAINING_SCOPE:
            return ""
        for message in reversed(session.transcript.messages[value["plan_start_index"]:]):
            for block in reversed(message.blocks):
                if isinstance(block, PlanBlock):
                    return block.call_id if block.status == "approved" else ""
    return ""


def check_call(session: Session, name: str, arguments_json: str) -> str:
    with session.transcript.lock, _lock:
        value = scope(session)
        if value.get("kind") != TRAINING_SCOPE or name not in ALLOWED_TOOLS:
            return "This training conversation only supports its owned practice scene and planning controls"
        if name in CONTROL_TOOLS:
            return ""
        if name not in allowed_scene_tools(session):
            return "This action is not enabled for the current training route"
        entry = _active.get(session)
        if entry is None or entry.identity != _identity(value) or not entry.guard():
            return "Re-enter this training attempt before using its scene tools"
        if name in WRITE_TOOLS:
            if value["paused"] or entry.paused:
                return "Training is paused; no new practice edits will be dispatched"
            if session.interaction_mode == "plan" or not approved_plan_id(session):
                return "Submit a plan and obtain approval before editing the practice scene"
        try:
            arguments = json.loads(arguments_json)
        except (ValueError, TypeError):
            return "Invalid training arguments: expected a JSON object"
        if not isinstance(arguments, dict):
            return "Invalid training arguments: expected a JSON object"
        # Tools have no model-selectable ownership override. Reject even a
        # matching one so future adapters cannot accidentally trust it.
        if any(key in arguments for key in (*IDENTITY_FIELDS, "session_id")):
            return "Training ownership is supplied by the host, not tool arguments"
        return ""


@contextmanager
def write_lease(session: Session, name: str, arguments_json: str) -> Iterator[dict]:
    """Main-thread recheck closes the queued-call / pause / file-change race."""
    with session.transcript.lock, _lock:
        error = check_call(session, name, arguments_json)
        if error:
            raise ValueError(error)
        value = scope(session)
        entry = _active[session]
        entry.writes += 1
    try:
        yield value
    finally:
        with _lock:
            entry.writes -= 1
