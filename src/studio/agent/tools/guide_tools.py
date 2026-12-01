"""``point_to``: show the user where to look or act, without doing it for them.

The Agent names up to twelve places in order (a Studio control, a Blender
editor or a scene object) and says in one sentence per place what the user
should do there. The user walks through them one step at a time: the viewport
frames the current target, the Agent's pointer glides to it (no click is
injected), the Properties editor can switch to a tab and light a property
with Blender's own search, and the card offers Previous, Replay, Next and,
when asked for, "Do it for me". A step may carry a check (a property value,
the selection, the mode, a modifier or a Properties tab) that completes it
when the user does it. The tool only publishes a guide to the presence bus;
it never changes Blender data. What the user did with a guide is reported back
to the model once (``guide_result_note``).
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
import re
import threading
from typing import TYPE_CHECKING

from ..mcp import MCPToolResult
from ..visibility.presence import CHECK_KINDS, MAX_GUIDE_STEPS, PRESENCE, GuideCheck, GuideEnd, GuideStep
from .call_identity import current_tool_call

if TYPE_CHECKING:
    from ..sessions import Session


POINT_TO_TOOL = "point_to"
# Studio controls the Agent can point at, by public key, and the English names their chips show
# (translated in the guide context).
CONTROL_NAMES = {"header.workbench": "Workbench", "header.scene": "Scene", "header.mode": "Scene",
                 "header.assets": "Craft Bench", "activity_island": "Activity island", "spaces": "Creative spaces",
                 "asset_panel": "Craft Bench", "agent_panel": "Agent panel"}
CONTROL_KEYS = tuple(CONTROL_NAMES)
# Small controls whose click is the step itself; panels are places to look, not to click.
CLICK_CONTROLS = ("header.workbench", "header.scene", "header.mode", "header.assets", "activity_island", "spaces")
EDITOR_TYPES = ("VIEW_3D", "PROPERTIES", "OUTLINER", "IMAGE_EDITOR", "UV", "ShaderNodeTree", "GeometryNodeTree",
                "CompositorNodeTree", "TEXT_EDITOR", "SEQUENCE_EDITOR", "DOPESHEET", "TIMELINE", "FCURVES",
                "NLA_EDITOR", "FILES", "ASSETS", "SPREADSHEET", "CONSOLE", "INFO", "PREFERENCES")
# SpaceProperties.context identifiers; whether a tab is shown depends on the active object.
PROPERTIES_TABS = ("TOOL", "RENDER", "OUTPUT", "VIEW_LAYER", "SCENE", "WORLD", "COLLECTION", "OBJECT", "MODIFIER",
                   "SHADERFX", "PARTICLES", "PHYSICS", "CONSTRAINT", "DATA", "BONE", "BONE_CONSTRAINT", "MATERIAL",
                   "TEXTURE")
# Editors whose own search or filter can light a named row.
LABEL_EDITORS = ("PROPERTIES", "OUTLINER")
# A property check reads an RNA path from one of these roots ("object" is the active object,
# "material" its active material); the path is resolved by Blender, never evaluated.
CHECK_ROOTS = ("scene", "object", "world", "view_layer", "material")
_CHECK_PATH = re.compile(r'(?:scene|object|world|view_layer|material)'
                         r'(?:\.[A-Za-z][A-Za-z0-9_]*|\[\d{1,4}\]|\["[^"\\]{1,64}"\])+')
_CHECK_IDENT = re.compile(r"[A-Z][A-Z0-9_]{1,31}")
JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
_MAX_MESSAGE = 200
_MAX_NAME = 128
_MAX_TITLE = 24
_MAX_LABEL = 64
_MAX_PATH = 160
_MAX_VALUE = 64

_DESCRIPTION = (
    "Point the user at places in the interface or the scene, in order, and say in one short sentence per place "
    "(in the user's language) what to do there. Use it when the user must act themselves (choose, check, "
    "confirm, install) or asks where something is, instead of describing locations in prose. Put a whole "
    "sequence in one call as steps; the user walks through them with Next and can replay each one. Targets: a "
    "Studio control (kind 'control', key one of: " + ", ".join(CONTROL_KEYS) + "), a Blender editor (kind "
    "'editor', key an Area.ui_type such as PROPERTIES or OUTLINER) or a scene object (kind 'object', key its "
    "exact name). For a setting in the Properties editor also give tab (the Properties tab, e.g. RENDER or "
    "MATERIAL) and label (the property's English UI label, e.g. 'Render Engine'): the tab is switched and the "
    "row is lit with Blender's own search. For the Outliner, label is the exact name of the row to filter. "
    "It only shows: it never clicks, selects or changes anything, and it returns at once. Set offer_help on a "
    "step you could do yourself; the user's 'Do it for me' arrives as their next message. Give a step a check "
    "when its result can be read, so it completes itself when the user does it: {kind: property, path: "
    "'scene.render.engine', equals: 'CYCLES'}, {kind: selected, object: 'Chair'}, {kind: active, object: "
    "'Chair'}, {kind: mode, value: 'EDIT'}, {kind: modifier, value: 'BEVEL'} or {kind: tab, value: 'MATERIAL'}. "
    "Use the question tool when you need an answer."
)
_CHECK_SCHEMA = {
    "type": "object",
    "description": "What shows the step is done; the step then completes itself.",
    "properties": {
        "kind": {"type": "string", "enum": list(CHECK_KINDS)},
        "path": {"type": "string", "maxLength": _MAX_PATH,
                 "description": "property: an RNA path from scene, object (the active object), world, view_layer "
                                "or material (its active material), e.g. scene.render.engine or scene.cycles.device."},
        "equals": {"type": "string", "maxLength": _MAX_VALUE,
                   "description": "property: the value that completes the step, e.g. CYCLES, GPU, true or 0.5."},
        "object": {"type": "string", "maxLength": _MAX_NAME,
                   "description": "selected / active / modifier: the exact object name (modifier: empty for the "
                                  "active object)."},
        "value": {"type": "string", "maxLength": 32,
                  "description": "mode: an Object.mode such as EDIT or SCULPT; modifier: a modifier type such as "
                                 "BEVEL; tab: a Properties tab such as MATERIAL."},
    },
    "required": ["kind"],
    "additionalProperties": False,
}
_STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["control", "editor", "object"], "description": "What the target is."},
        "key": {"type": "string", "minLength": 1, "maxLength": _MAX_NAME,
                "description": "Control key, editor ui_type or exact object name."},
        "title": {"type": "string", "maxLength": _MAX_TITLE,
                  "description": "A short name for the target shown beside it (2-6 words, user's language)."},
        "message": {"type": "string", "minLength": 1, "maxLength": _MAX_MESSAGE,
                    "description": "One short sentence: what the user should do there."},
        "tab": {"type": "string", "enum": list(PROPERTIES_TABS),
                "description": "Properties editor only: the tab to switch to."},
        "label": {"type": "string", "maxLength": _MAX_LABEL,
                  "description": "Properties: the property's English UI label to search for. Outliner: the exact "
                                 "name of the row to filter."},
        "offer_help": {"type": "boolean", "default": False,
                       "description": "Offer 'Do it for me' when you could do this step yourself."},
        "check": _CHECK_SCHEMA,
    },
    "required": ["kind", "key", "message"],
    "additionalProperties": False,
}


def _text(value: JsonValue, limit: int) -> str:
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def _check(value: JsonValue) -> GuideCheck | str:
    """A validated check, or the reason it was refused."""
    if not isinstance(value, dict):
        return "check must be an object"
    kind = value.get("kind")
    if kind not in CHECK_KINDS:
        return "check kind must be one of: " + ", ".join(CHECK_KINDS)
    if kind == "property":
        path, equals = value.get("path"), value.get("equals")
        if not isinstance(path, str) or len(path) > _MAX_PATH or not _CHECK_PATH.fullmatch(path.strip()):
            return ("a property check needs path: an RNA path from " + ", ".join(CHECK_ROOTS)
                    + ", such as scene.render.engine")
        if isinstance(equals, bool):
            equals = "true" if equals else "false"
        elif isinstance(equals, (int, float)) and math.isfinite(equals):
            equals = format(equals, "g")
        equals = _text(equals, _MAX_VALUE)
        if not equals:
            return "a property check needs equals: the value that completes the step"
        return GuideCheck(kind, value=equals, path=path.strip())
    name = value.get("object")
    name = name.strip()[:_MAX_NAME] if isinstance(name, str) else ""
    if kind in {"selected", "active"}:
        return GuideCheck(kind, name=name) if name else f"a {kind} check needs object: the exact object name"
    raw = value.get("value")
    if kind == "tab":
        if raw not in PROPERTIES_TABS:
            return "a tab check needs value: one of " + ", ".join(PROPERTIES_TABS)
        return GuideCheck(kind, value=raw)
    raw = raw.strip().upper() if isinstance(raw, str) else ""
    if not _CHECK_IDENT.fullmatch(raw):
        return f"a {kind} check needs value: " + ("an Object.mode such as EDIT or SCULPT" if kind == "mode"
                                                    else "a modifier type such as BEVEL")
    return GuideCheck(kind, value=raw, name=name if kind == "modifier" else "")


def _step(value: JsonValue) -> GuideStep | str:
    """A validated step, or the reason it was refused."""
    if not isinstance(value, dict):
        return "each step must be an object"
    kind, key = value.get("kind"), value.get("key")
    if kind not in {"control", "editor", "object"} or not isinstance(key, str) or not key.strip():
        return "each step needs kind (control, editor or object) and a key"
    key = key.strip()[:_MAX_NAME]
    if kind == "control" and key not in CONTROL_KEYS:
        return "Unknown control key. Use one of: " + ", ".join(CONTROL_KEYS)
    if kind == "editor" and key not in EDITOR_TYPES:
        return "Unknown editor. Use one of: " + ", ".join(EDITOR_TYPES)
    message = _text(value.get("message"), _MAX_MESSAGE)
    if not message:
        return "each step needs a short message saying what to do"
    tab = value.get("tab") or ""
    if tab and (kind != "editor" or key != "PROPERTIES" or tab not in PROPERTIES_TABS):
        return "tab is only for the PROPERTIES editor and must be one of: " + ", ".join(PROPERTIES_TABS)
    label = _text(value.get("label"), _MAX_LABEL)
    if label and (kind != "editor" or key not in LABEL_EDITORS):
        return "label is only for the PROPERTIES or OUTLINER editor"
    check = None
    if value.get("check") is not None:
        check = _check(value.get("check"))
        if isinstance(check, str):
            return check
    return GuideStep(kind, key, message, title=_text(value.get("title"), _MAX_TITLE), tab=tab or "", label=label,
                     offer_help=value.get("offer_help") is True, check=check)


def parse_steps(arguments_json: str) -> tuple[GuideStep, ...] | str:
    """Steps from a call's arguments (``steps`` or one top-level step), or why they were refused."""
    try:
        arguments = json.loads(arguments_json) if arguments_json.strip() else {}
    except ValueError as exc:
        return f"Invalid tool arguments (not JSON): {exc}"
    if not isinstance(arguments, dict):
        return "Invalid tool arguments: expected a JSON object"
    raw = arguments.get("steps")
    if raw is None:
        raw = [arguments]
    if not isinstance(raw, list) or not raw:
        return "point_to needs steps: a list of one or more places"
    if len(raw) > MAX_GUIDE_STEPS:
        return f"point_to shows at most {MAX_GUIDE_STEPS} steps at a time"
    steps = []
    for value in raw:
        step = _step(value)
        if isinstance(step, str):
            return "point_to: " + step
        steps.append(step)
    return tuple(steps)


# A "Try it yourself" guide's steps carry this before their demonstrate call's id.
TRY_SOURCE = "try:"
GUIDE_RESULT_OBSERVATION = (
    "Guide results the host recorded since your last reply (facts about what the user did in guide mode, "
    "not their words):\n"
)


def guide_outcomes(end: GuideEnd) -> list[tuple[str, dict]]:
    """What the user did with each point_to call's steps, numbered as that call numbered them."""
    guide = end.guide
    sources: dict[str, list[int]] = {}
    for index, step in enumerate(guide.steps):
        if step.source:
            sources.setdefault(step.source, []).append(index)
    results = []
    for source, indexes in sources.items():
        numbers = {index: number for number, index in enumerate(indexes, 1)}
        results.append((source, {
            "steps": len(indexes),
            "done": [numbers[index] for index in indexes if index in guide.done],
            "helped": [numbers[index] for index in indexes if index in guide.helped and index in guide.done],
            "completed": end.reason == "done",
            "reached": max((numbers[index] for index in indexes if index <= guide.index), default=1),
        }))
    return results


def _numbers(values: list[int]) -> str:
    return ", ".join(str(value) for value in values)


def guide_result_note(outcomes: list[tuple[str, dict]]) -> str:
    """One observation listing what the user did with each guide: by point_to call, or by the
    demonstrate call whose steps they tried themselves (sources ``try:<call id>``)."""
    lines = []
    for call_id, outcome in outcomes:
        steps = int(outcome.get("steps", 0))
        done = [int(value) for value in outcome.get("done", ())]
        helped = [int(value) for value in outcome.get("helped", ())]
        tried = call_id.startswith(TRY_SOURCE)
        name = f"demonstrate {call_id[len(TRY_SOURCE):]}" if tried else f"point_to {call_id}"
        if outcome.get("completed"):
            line = (f"- {name}: the user tried the steps themselves and went through all {steps}" if tried else
                    f"- {name}: the user went through all {steps} step{'s' if steps != 1 else ''}")
        else:
            reached = int(outcome.get("reached", 1))
            line = (f"- {name}: the user tried the steps themselves and stopped at step {reached} of {steps}"
                    if tried else f"- {name}: the user closed the guide at step {reached} of {steps}")
        own = [value for value in done if value not in helped]
        if own:
            line += f"; checks confirmed step{'s' if len(own) > 1 else ''} {_numbers(own)}"
        if helped:
            line += (f"; the demo showed step{'s' if len(helped) > 1 else ''} {_numbers(helped)} again" if tried else
                     f"; you did step{'s' if len(helped) > 1 else ''} {_numbers(helped)} for them")
        lines.append(line + ".")
    return GUIDE_RESULT_OBSERVATION + "\n".join(lines)


class GuideTools:
    """Provider for ``point_to``; display only, so it needs no approval."""

    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name == POINT_TO_TOOL

    @staticmethod
    def get_openai_tools(_session: Session) -> list[dict]:
        return [{
            "type": "function",
            "function": {
                "name": POINT_TO_TOOL,
                "description": _DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "steps": {"type": "array", "minItems": 1, "maxItems": MAX_GUIDE_STEPS, "items": _STEP_SCHEMA,
                                  "description": "The places to show, in the order the user should visit them."},
                    },
                    "required": ["steps"],
                    "additionalProperties": False,
                },
            },
        }]

    @staticmethod
    def call(session: Session, tool_name: str, arguments_json: str, cancel: threading.Event, *,
             timeout: float | None) -> MCPToolResult:
        del cancel, timeout
        if tool_name != POINT_TO_TOOL:
            return MCPToolResult(f"Unknown internal tool: {tool_name}", is_error=True)
        steps = parse_steps(arguments_json)
        if isinstance(steps, str):
            return MCPToolResult(steps, is_error=True)
        source = current_tool_call()
        if source:
            steps = tuple(replace(step, source=source) for step in steps)
        session_id = str(session.root_session_id or session.id or "")
        guide = PRESENCE.show_guide(session_id, steps)
        total = len(guide.steps) if guide is not None else len(steps)
        first = total - len(steps) + 1
        shown = (f"step {first}" if len(steps) == 1 else f"steps {first}-{total}") + f" of a {total}-step guide"
        helped = any(step.offer_help for step in steps)
        return MCPToolResult(
            f"Shown to the user as {shown}. It stays until they finish or collapse it; they move through the "
            "steps themselves" + (" and 'Do it for me' arrives as their next message" if helped else "")
            + ". Do not repeat the instructions in prose."
        )
