"""Enforced tool boundary for dedicated image-to-scene conversations.

This is a session capability, independent of role prompts and permission mode.
Only the explicit UI entry creates it. Ordinary Genesis conversations retain
their existing tools. No Blender access is needed on the Agent worker thread.
"""
from __future__ import annotations

from contextlib import nullcontext
import json

from ..training import tool_scope as training_scope
from ..theme_collections import tool_scope as theme_scope


SCENE_SCOPE = "image_scene"
# A conversation that only returns text (the card Rewrite and Translate actions): no tools at all.
TEXT_SCOPE = "text_only"
CREATE_TOOL = "create_scene_from_reference"
SLOTS_TOOL = "inspect_scene_refinement_slots"
CONTROL_TOOLS = frozenset({"todo_write", "question", "submit_plan"})
SCENE_TOOLS = frozenset({
    CREATE_TOOL, SLOTS_TOOL, "get_objects_summary", "get_object_detail_summary",
    "get_screenshot_of_window_as_json", "get_screenshot_of_window_as_image",
    "get_screenshot_of_area_as_image",
})
ALLOWED_TOOLS = SCENE_TOOLS | CONTROL_TOOLS
_TEXT_ONLY = "This conversation only returns text; it cannot call tools."
_DENIED = "This image-to-scene conversation only supports its associated scene transaction and read-only inspection. Start a normal Agent Mode conversation for other actions."


def _lock(session):
    return getattr(getattr(session, "transcript", None), "lock", None) or nullcontext()


def bind_scene_session(session, request_id):
    """Called by Image to scene after creating a dedicated session, before send."""
    identifier = str(request_id or "")
    if not identifier or len(identifier) > 128:
        raise ValueError("The image-scene request identity is invalid")
    with _lock(session):
        session.tool_scope = {"schema": 1, "kind": SCENE_SCOPE,
                              "request_id": identifier, "scene_id": ""}


def bind_text_session(session):
    """A conversation that answers in text only: it calls no tools and asks for no approvals."""
    with _lock(session):
        session.tool_scope = {"schema": 1, "kind": TEXT_SCOPE}


def scope(session):
    """Malformed persisted capabilities stay restricted instead of failing open."""
    raw = getattr(session, "tool_scope", None)
    if session.__dict__.get("training_scope_required", False):
        return training_scope.parse_scope(raw)
    if isinstance(raw, dict) and raw.get("kind") == theme_scope.KIND:
        return theme_scope.parse(raw)
    if raw is None or raw == {}:
        return None
    if isinstance(raw, dict) and raw.get("kind") == TEXT_SCOPE:
        return {"schema": 1, "kind": TEXT_SCOPE}
    if isinstance(raw, dict) and raw.get("kind") == training_scope.TRAINING_SCOPE:
        return training_scope.parse_scope(raw)
    if (not isinstance(raw, dict) or raw.get("schema") != 1 or raw.get("kind") != SCENE_SCOPE
            or not isinstance(raw.get("request_id"), str) or not raw["request_id"]
            or len(raw["request_id"]) > 128 or not isinstance(raw.get("scene_id", ""), str)):
        return {"kind": "invalid"}
    return dict(raw)


def allowed_names(session):
    value = scope(session)
    if value is None:
        return None
    if value.get("kind") == theme_scope.KIND:
        return theme_scope.names(value)
    if value.get("kind") == training_scope.TRAINING_SCOPE:
        return training_scope.ALLOWED_TOOLS
    return ALLOWED_TOOLS if value.get("kind") == SCENE_SCOPE else frozenset()


def check_call(session, name, arguments_json):
    """Return a refusal before routing, approvals, file binding or provider I/O."""
    value = scope(session)
    if value is None:
        return ""
    if value.get("kind") == theme_scope.KIND:
        return theme_scope.check(session, name, arguments_json)
    if value.get("kind") == training_scope.TRAINING_SCOPE:
        return training_scope.check_call(session, name, arguments_json)
    if value.get("kind") == TEXT_SCOPE:
        return _TEXT_ONLY
    if value.get("kind") != SCENE_SCOPE or name not in ALLOWED_TOOLS:
        return _DENIED
    if name not in {CREATE_TOOL, SLOTS_TOOL}:
        return ""
    try:
        arguments = json.loads(arguments_json)
    except (ValueError, TypeError):
        return "Invalid scoped tool arguments: expected a JSON object"
    if not isinstance(arguments, dict):
        return "Invalid scoped tool arguments: expected a JSON object"
    if name == CREATE_TOOL and arguments.get("request_id") != value["request_id"]:
        return "This conversation can only create the scene for its frozen reference request"
    if name == SLOTS_TOOL and (not value.get("scene_id") or arguments.get("scene_id") != value["scene_id"]):
        return "This conversation can only inspect slots in its own successfully created scene"
    return ""


def remember_created_scene(session, name, result):
    """Accept ownership only from the trusted built-in transaction's result."""
    if name != CREATE_TOOL or bool(getattr(result, "is_error", True)):
        return
    value = scope(session)
    if not value or value.get("kind") != SCENE_SCOPE:
        return
    try:
        data = json.loads(result.text)
    except (ValueError, TypeError, AttributeError):
        return
    if (not isinstance(data, dict) or data.get("request_id") != value["request_id"]
            or not isinstance(data.get("scene_id"), str) or not data["scene_id"]
            or len(data["scene_id"]) > 128):
        return
    with _lock(session):
        # Recheck if the session changed while a tool was waiting for Blender.
        current = scope(session)
        if current and current.get("request_id") == value["request_id"]:
            session.tool_scope = dict(current, scene_id=data["scene_id"])


def is_scoped(session):
    """The persisted training marker keeps a missing capability fail-closed."""
    return bool(session.__dict__.get("training_scope_required", False)) or getattr(session, "tool_scope", None) not in (None, {})
