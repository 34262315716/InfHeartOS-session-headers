"""Small allowlist for public commentary facts, independent of Blender and UI.

Only known tool schemas are inspected. Shell/code tools, reasoning, arbitrary
result text and nested payloads never become commentary. A goal is an intention;
only an explicitly validated import receipt describes a scene change.
"""
from __future__ import annotations

import json
import re

from ..visibility.safe_text import safe_phrase


def _json_object(value):
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or len(value) > 16_384:
        return {}
    try:
        parsed = json.loads(value)
    except (ValueError, RecursionError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


_SUBJECT_FIELDS = {
    "get_object_detail_summary": "name",
    "get_animation_summary": "object",
    "get_keyframes": "object",
    "jump_to_view3d_object_by_name": "name",
    "jump_to_view3d_object_data_by_name": "name",
    "jump_to_tab_by_name": "name",
}
_GOAL_FIELDS = {"generate_image": "prompt", "generate_video": "prompt", "web_search": "query"}


def tool_semantics(block, tool_name, state):
    """Return (subject, goal, fact, count), with bounded immutable values.

    Unknown tools are deliberately not asked for arguments or results. Results
    are accessed only for the exact import receipt schema; all extra keys are
    ignored. Do not add free-form summary/reasoning fields here.
    """
    subject = goal = fact = ""
    count = 0
    if tool_name in _SUBJECT_FIELDS or tool_name in _GOAL_FIELDS:
        arguments = _json_object(getattr(block, "arguments", ""))
        subject = safe_phrase(arguments.get(_SUBJECT_FIELDS.get(tool_name, "")), limit=32)
        goal = safe_phrase(arguments.get(_GOAL_FIELDS.get(tool_name, "")))
    if tool_name == "import_generated_model" and state == "completed":
        result = _json_object(getattr(block, "result", ""))
        names = result.get("imported_objects")
        if (result.get("status") == "imported" and isinstance(names, list)
                and 0 < len(names) <= 256 and all(isinstance(name, str) and name for name in names)):
            count = len(names)
            subject = "、".join(value for name in names[:2] if (value := safe_phrase(name, limit=24)))
            fact = "imported"
    return subject, goal, fact, count


def reading_seconds(text, *, important=False):
    """Respect prose length; short cards can follow detailed events promptly."""
    text = str(text or "")
    cjk = sum(1 for char in text if "\u2e80" <= char <= "\u9fff" or "\uac00" <= char <= "\ud7af")
    words = len(re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text))
    return min(16.0, max(3.5 if important else 2.5, 0.9 + cjk / 7.5 + words / 4.0))
