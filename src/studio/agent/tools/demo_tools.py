"""``demonstrate``: do interface work in front of the user, the way a person would show it.

In demo mode (the composer's Demo switch) the Agent shows modeling and interface work instead of
doing it out of sight: it sends every step at once, each a concrete action with a short caption,
and the viewport plays them at a person's pace. The Agent's pointer glides to each target, key
caps or the menu path say what is pressed, a drag line carries the value, and the action runs
for real as one undo step. The user can pause, replay a step, change the speed or stop, watch
it again, or try the same steps themselves with each one checked.

This module validates the steps and waits for the demo (``visibility/demo.py``); it never
touches Blender. The actions run on Blender's main thread (``component/demo_actions.py``).
Nothing is locked: reading, looking things up and generating work as usual, and work the
actions cannot show (sculpting, painting, vertex-by-vertex topology) is done directly.

Each hero demonstrates on a track of its own: the call's speaker (the hero whose message holds
the call) names the track, so squad members show their work side by side, each with a pointer.
The conversation's speed and step-by-step choice apply from the first step. A message the user
writes meanwhile stops the demo once its current step is done, so the hero reads it before the
next one; steps the user took over are reported as theirs.
"""
from __future__ import annotations

import json
import math
import re
import threading
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..mcp import MCPToolResult
from ..visibility.crew import CREW
from ..visibility.demo import DEMO, MAX_STEPS, SPEEDS, Demo, DemoStep
from .call_identity import current_tool_call

if TYPE_CHECKING:
    from ..sessions import Session
    from ..transcript import Transcript


DEMONSTRATE_TOOL = "demonstrate"
JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
# Primitives and the label Blender's Add > Mesh menu gives each (translated where it is drawn).
PRIMITIVES = {"cube": "Cube", "cylinder": "Cylinder", "uv_sphere": "UV Sphere", "ico_sphere": "Ico Sphere",
              "cone": "Cone", "torus": "Torus", "plane": "Plane", "circle": "Circle", "monkey": "Monkey",
              "grid": "Grid"}
SIDES = ("top", "bottom", "front", "back", "left", "right", "all", "none")
AXES = ("X", "Y", "Z")
VIEWS = {"FRONT": ("Numpad 1",), "BACK": ("Ctrl", "Numpad 1"), "RIGHT": ("Numpad 3",), "LEFT": ("Ctrl", "Numpad 3"),
         "TOP": ("Numpad 7",), "BOTTOM": ("Ctrl", "Numpad 7"), "CAMERA": ("Numpad 0",), "SELECTED": ("Numpad .",),
         "ALL": ("Home",)}
# Modifiers a demo can add, the Add Modifier menu's category for each and the settings it may set.
MODIFIERS = {
    "BEVEL": ("Generate", {"width": float, "segments": int, "limit_method": str, "angle_limit": float}),
    "SUBSURF": ("Generate", {"levels": int, "render_levels": int}),
    "MIRROR": ("Generate", {"use_axis": list, "use_bisect_axis": list, "use_clip": bool}),
    "SOLIDIFY": ("Generate", {"thickness": float, "offset": float}),
    "ARRAY": ("Generate", {"count": int, "relative_offset_displace": list}),
    "WEIGHTED_NORMAL": ("Normals", {"keep_sharp": bool}),
    "TRIANGULATE": ("Generate", {}),
    "DECIMATE": ("Generate", {"ratio": float}),
    "WIREFRAME": ("Generate", {"thickness": float}),
    "SCREW": ("Generate", {"angle": float, "steps": int, "axis": str}),
    "SIMPLE_DEFORM": ("Deform", {"deform_method": str, "angle": float, "factor": float, "deform_axis": str}),
    "DISPLACE": ("Deform", {"strength": float}),
}
_MODIFIER_LABELS = {"BEVEL": "Bevel", "SUBSURF": "Subdivision Surface", "MIRROR": "Mirror", "SOLIDIFY": "Solidify",
                    "ARRAY": "Array", "WEIGHTED_NORMAL": "Weighted Normal", "TRIANGULATE": "Triangulate",
                    "DECIMATE": "Decimate", "WIREFRAME": "Wireframe", "SCREW": "Screw",
                    "SIMPLE_DEFORM": "Simple Deform", "DISPLACE": "Displace"}
PROPERTIES_TABS = ("RENDER", "OUTPUT", "VIEW_LAYER", "SCENE", "WORLD", "OBJECT", "MODIFIER", "PHYSICS", "DATA",
                   "MATERIAL")
_PROPERTY_PATH = re.compile(r'(?:scene|object|world|view_layer|material)'
                            r'(?:\.[A-Za-z][A-Za-z0-9_]*|\[\d{1,4}\])+')
_NAME = re.compile(r"[^\x00-\x1f]{1,63}")
_HEX = re.compile(r"#?([0-9a-fA-F]{6})")
_MAX_CAPTION = 40
_MAX_TITLE = 40
_LIMIT = 1000.0
ACTIONS = ("add", "select", "mode", "select_faces", "move", "rotate", "scale", "extrude", "inset", "bevel",
           "loop_cut", "modifier", "smooth", "material", "property", "view")

_DESCRIPTION = (
    "Demonstrate interface work: do it in front of the user at a person's pace. The viewport plays your steps "
    "in order: your pointer moves to each target, the keys or menu path show, drags carry their value and the "
    "action really happens, one undo step each; the user can pause, replay, change speed, stop, watch again or "
    "try the steps themselves. Send the whole sequence in one call (at most " + str(MAX_STEPS) + " steps), each "
    "with a caption of a few words in the user's language. Actions and their fields: add {primitive: "
    + ", ".join(PRIMITIVES) + "; optional name, location [x,y,z], size, depth, vertices}; select {object}; "
    "mode {mode: OBJECT or EDIT; optional select_mode: VERT, EDGE or FACE}; select_faces {side: "
    + ", ".join(SIDES) + "; optional object} (edit mode, faces whose normal points that way in world space); "
    "move {offset [x,y,z]; optional object}; rotate {axis: X, Y or Z, degrees; optional object}; scale "
    "{factor or [x,y,z]; optional object} (object mode moves the object, edit mode the selection); extrude "
    "{distance} (the selected faces along their normals; negative goes inward); inset {thickness; optional "
    "depth}; bevel {width; optional segments} (the selected edges, or the edges of the selected faces); "
    "loop_cut {axis: X, Y or Z; optional cuts, object} (loops around the object across that axis); modifier "
    "{type: " + ", ".join(MODIFIERS) + "; optional object, settings}; smooth {optional object, angle} (shade "
    "auto smooth); material {color: '#RRGGBB'; optional object, metallic, roughness, name}; property {path: an "
    "RNA path from scene, object, world, view_layer or material, value; optional tab (Properties tab) and "
    "label (the property's English UI label)}; view {view: " + ", ".join(VIEWS) + "}. The call returns when "
    "the demo ends and says what each step made. Sculpting, painting and vertex-by-vertex topology cannot be "
    "demonstrated: do those directly and say so."
)
_STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "caption": {"type": "string", "minLength": 1, "maxLength": _MAX_CAPTION,
                    "description": "What the step does, a few words in the user's language."},
        "object": {"type": "string", "maxLength": 63, "description": "An exact object name."},
        "primitive": {"type": "string", "enum": list(PRIMITIVES)},
        "name": {"type": "string", "maxLength": 63},
        "location": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "size": {"type": "number"}, "depth": {"type": "number"}, "vertices": {"type": "integer"},
        "mode": {"type": "string", "enum": ["OBJECT", "EDIT"]},
        "select_mode": {"type": "string", "enum": ["VERT", "EDGE", "FACE"]},
        "side": {"type": "string", "enum": list(SIDES)},
        "offset": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "axis": {"type": "string", "enum": list(AXES)},
        "degrees": {"type": "number"},
        "factor": {"description": "A number or [x, y, z]."},
        "distance": {"type": "number"}, "thickness": {"type": "number"}, "width": {"type": "number"},
        "segments": {"type": "integer"}, "cuts": {"type": "integer"},
        "type": {"type": "string", "enum": list(MODIFIERS)},
        "settings": {"type": "object"},
        "angle": {"type": "number"},
        "color": {"type": "string"}, "metallic": {"type": "number"}, "roughness": {"type": "number"},
        "path": {"type": "string", "maxLength": 160}, "value": {"description": "A string, number or boolean."},
        "tab": {"type": "string", "enum": list(PROPERTIES_TABS)}, "label": {"type": "string", "maxLength": 64},
        "view": {"type": "string", "enum": list(VIEWS)},
    },
    "required": ["action", "caption"],
    "additionalProperties": False,
}


def _number(value: JsonValue, low: float, high: float) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value) if low <= value <= high else None


def _vector(value: JsonValue, low: float = -_LIMIT, high: float = _LIMIT) -> tuple[float, float, float] | None:
    if not isinstance(value, list) or len(value) != 3:
        return None
    numbers = tuple(_number(item, low, high) for item in value)
    return numbers if all(number is not None for number in numbers) else None


def _name(value: JsonValue) -> str:
    return value.strip() if isinstance(value, str) and _NAME.fullmatch(value.strip()) else ""


def _length(value: float) -> str:
    """A length as the overlay shows it, with the minus sign people write."""
    text = format(round(value, 3), "g") + " m"
    return text.replace("-", "−")


def _axis_of(offset: tuple[float, float, float]) -> str:
    moving = [axis for axis, amount in zip(AXES, offset) if abs(amount) > 1e-9]
    return moving[0] if len(moving) == 1 else ""


def _settings(kind: str, value: JsonValue) -> dict | str:
    allowed = MODIFIERS[kind][1]
    if value is None:
        return {}
    if not isinstance(value, dict):
        return "modifier settings must be an object"
    result = {}
    for key, raw in value.items():
        expected = allowed.get(key)
        if expected is None:
            return f"{kind} settings can set: " + (", ".join(allowed) or "nothing")
        if expected is float:
            number = _number(raw, -_LIMIT, _LIMIT)
            if number is None:
                return f"{key} must be a number"
            result[key] = number
        elif expected is int:
            if isinstance(raw, bool) or not isinstance(raw, int) or not 0 <= raw <= 64:
                return f"{key} must be a whole number from 0 to 64"
            result[key] = raw
        elif expected is bool:
            if not isinstance(raw, bool):
                return f"{key} must be true or false"
            result[key] = raw
        elif expected is str:
            if not isinstance(raw, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]{0,31}", raw):
                return f"{key} must be an enum identifier such as ANGLE"
            result[key] = raw
        else:
            if (not isinstance(raw, list) or not 1 <= len(raw) <= 3
                    or not all(isinstance(item, (bool, int, float)) for item in raw)):
                return f"{key} must be a list of up to three values"
            result[key] = list(raw)
    return result


def _color(value: JsonValue) -> tuple[float, float, float] | None:
    if isinstance(value, str):
        match = _HEX.fullmatch(value.strip())
        if match is None:
            return None
        digits = match.group(1)
        return tuple(int(digits[index:index + 2], 16) / 255 for index in (0, 2, 4))
    vector = _vector(value, 0.0, 1.0)
    return vector


def _step(value: JsonValue) -> DemoStep | str:
    """A validated step, or the reason it was refused."""
    if not isinstance(value, dict):
        return "each step must be an object"
    action = value.get("action")
    if action not in ACTIONS:
        return "each step needs action: one of " + ", ".join(ACTIONS)
    caption = " ".join(value["caption"].split())[:_MAX_CAPTION] if isinstance(value.get("caption"), str) else ""
    if not caption:
        return "each step needs a caption: a few words in the user's language"
    allowed = {"action", "caption"} | _FIELDS[action]
    extra = sorted(set(value) - allowed)
    if extra:
        return f"{action} does not take: " + ", ".join(extra)
    target = _name(value.get("object"))
    if value.get("object") is not None and not target:
        return "object must be an exact object name"
    params: dict = {"object": target} if target else {}
    if action == "add":
        primitive = value.get("primitive")
        if primitive not in PRIMITIVES:
            return "add needs primitive: one of " + ", ".join(PRIMITIVES)
        params["primitive"] = primitive
        if value.get("name") is not None:
            name = _name(value.get("name"))
            if not name:
                return "name must be a short object name"
            params["name"] = name
        for key, low, high in (("size", 1e-4, _LIMIT), ("depth", 1e-4, _LIMIT)):
            if value.get(key) is not None:
                number = _number(value.get(key), low, high)
                if number is None:
                    return f"{key} must be a positive number up to {int(_LIMIT)}"
                params[key] = number
        if value.get("vertices") is not None:
            count = value.get("vertices")
            if isinstance(count, bool) or not isinstance(count, int) or not 3 <= count <= 256:
                return "vertices must be a whole number from 3 to 256"
            params["vertices"] = count
        if value.get("location") is not None:
            location = _vector(value.get("location"))
            if location is None:
                return "location must be [x, y, z] in meters"
            params["location"] = location
        return DemoStep(action, caption, params, keys=("Shift", "A"), path=("Add", "Mesh", PRIMITIVES[primitive]))
    if action == "select":
        if not target:
            return "select needs object: the exact object name"
        return DemoStep(action, caption, params)
    if action == "mode":
        mode, select_mode = value.get("mode"), value.get("select_mode")
        if mode is None and select_mode is None:
            return "mode needs mode (OBJECT or EDIT) or select_mode (VERT, EDGE or FACE)"
        if mode is not None and mode not in {"OBJECT", "EDIT"}:
            return "mode must be OBJECT or EDIT"
        if select_mode is not None and select_mode not in {"VERT", "EDGE", "FACE"}:
            return "select_mode must be VERT, EDGE or FACE"
        if mode == "OBJECT" and select_mode is not None:
            return "select_mode applies in edit mode"
        params.update({key: item for key, item in (("mode", mode), ("select_mode", select_mode)) if item})
        keys = (("Tab",) if mode else ()) + ((str({"VERT": 1, "EDGE": 2, "FACE": 3}[select_mode]),)
                                             if select_mode else ())
        return DemoStep(action, caption, params, keys=keys)
    if action == "select_faces":
        side = value.get("side")
        if side not in SIDES:
            return "select_faces needs side: one of " + ", ".join(SIDES)
        params["side"] = side
        return DemoStep(action, caption, params, keys=("A",) if side == "all" else ("Alt", "A") if side == "none" else ())
    if action == "move":
        offset = _vector(value.get("offset"))
        if offset is None or not any(offset):
            return "move needs offset: [x, y, z] in meters, not all zero"
        params["offset"] = offset
        axis = _axis_of(offset)
        amount = sum(offset) if axis else math.sqrt(sum(item * item for item in offset))
        return DemoStep(action, caption, params, keys=("G", axis) if axis else ("G",), value=_length(amount),
                        drag=True)
    if action == "rotate":
        axis, degrees = value.get("axis"), _number(value.get("degrees"), -3600, 3600)
        if axis not in AXES or degrees is None or not degrees:
            return "rotate needs axis (X, Y or Z) and degrees"
        params.update(axis=axis, degrees=degrees)
        text = format(round(degrees, 2), "g")
        return DemoStep(action, caption, params, keys=("R", axis, text.replace("-", "−")),
                        value=text.replace("-", "−") + "°", drag=True)
    if action == "scale":
        raw = value.get("factor")
        factor = _vector(raw, -100, 100) if isinstance(raw, list) else _number(raw, -100, 100)
        if factor is None or factor == 0:
            return "scale needs factor: a number or [x, y, z]"
        params["factor"] = factor
        shown = factor if isinstance(factor, float) else max(factor, key=abs)
        return DemoStep(action, caption, params, keys=("S",), value="×" + format(round(shown, 3), "g"), drag=True)
    if action in {"extrude", "inset", "bevel"}:
        key = {"extrude": "distance", "inset": "thickness", "bevel": "width"}[action]
        low = -_LIMIT if action == "extrude" else 1e-5
        amount = _number(value.get(key), low, _LIMIT)
        if amount is None or not amount:
            return f"{action} needs {key} in meters" + ("" if action == "extrude" else ", above zero")
        params[key] = amount
        if action == "inset" and value.get("depth") is not None:
            depth = _number(value.get("depth"), -_LIMIT, _LIMIT)
            if depth is None:
                return "depth must be a number in meters"
            params["depth"] = depth
        if action == "bevel" and value.get("segments") is not None:
            segments = value.get("segments")
            if isinstance(segments, bool) or not isinstance(segments, int) or not 1 <= segments <= 16:
                return "segments must be a whole number from 1 to 16"
            params["segments"] = segments
        keys = {"extrude": ("E",), "inset": ("I",), "bevel": ("Ctrl", "B")}[action]
        return DemoStep(action, caption, params, keys=keys, value=_length(amount), drag=True)
    if action == "loop_cut":
        axis = value.get("axis")
        cuts = value.get("cuts", 1)
        if axis not in AXES:
            return "loop_cut needs axis: X, Y or Z"
        if isinstance(cuts, bool) or not isinstance(cuts, int) or not 1 <= cuts <= 16:
            return "cuts must be a whole number from 1 to 16"
        params.update(axis=axis, cuts=cuts)
        return DemoStep(action, caption, params, keys=("Ctrl", "R"), value=str(cuts) if cuts > 1 else "")
    if action == "modifier":
        kind = value.get("type")
        if kind not in MODIFIERS:
            return "modifier needs type: one of " + ", ".join(MODIFIERS)
        settings = _settings(kind, value.get("settings"))
        if isinstance(settings, str):
            return settings
        params.update(type=kind, settings=settings)
        return DemoStep(action, caption, params,
                        path=("Add Modifier", MODIFIERS[kind][0], _MODIFIER_LABELS[kind]))
    if action == "smooth":
        if value.get("angle") is not None:
            angle = _number(value.get("angle"), 0.0, 180.0)
            if angle is None:
                return "angle must be degrees from 0 to 180"
            params["angle"] = angle
        return DemoStep(action, caption, params, path=("Object", "Shade Auto Smooth"))
    if action == "material":
        color = _color(value.get("color"))
        if color is None:
            return "material needs color: '#RRGGBB'"
        params["color"] = color
        for key in ("metallic", "roughness"):
            if value.get(key) is not None:
                number = _number(value.get(key), 0.0, 1.0)
                if number is None:
                    return f"{key} must be from 0 to 1"
                params[key] = number
        if value.get("name") is not None:
            name = _name(value.get("name"))
            if not name:
                return "name must be a short material name"
            params["name"] = name
        return DemoStep(action, caption, params, path=("Material", "New"))
    if action == "property":
        path = value.get("path")
        if not isinstance(path, str) or not _PROPERTY_PATH.fullmatch(path.strip()):
            return "property needs path: an RNA path from scene, object, world, view_layer or material"
        raw = value.get("value")
        if isinstance(raw, float) and not math.isfinite(raw) or not isinstance(raw, (str, int, float, bool)):
            return "property needs value: a string, number or boolean"
        params.update(path=path.strip(), value=raw)
        tab = value.get("tab")
        if tab is not None and tab not in PROPERTIES_TABS:
            return "tab must be one of: " + ", ".join(PROPERTIES_TABS)
        label = " ".join(value["label"].split())[:64] if isinstance(value.get("label"), str) else ""
        params.update(tab=tab or "", label=label)
        shown = ("On" if raw else "Off") if isinstance(raw, bool) else str(raw)
        return DemoStep(action, caption, params, value=shown[:24])
    view = value.get("view")
    if view not in VIEWS:
        return "view needs view: one of " + ", ".join(VIEWS)
    params["view"] = view
    return DemoStep(action, caption, params, keys=VIEWS[view])


_FIELDS = {
    "add": {"primitive", "name", "location", "size", "depth", "vertices"},
    "select": {"object"},
    "mode": {"mode", "select_mode", "object"},
    "select_faces": {"side", "object"},
    "move": {"offset", "object"},
    "rotate": {"axis", "degrees", "object"},
    "scale": {"factor", "object"},
    "extrude": {"distance", "object"},
    "inset": {"thickness", "depth", "object"},
    "bevel": {"width", "segments", "object"},
    "loop_cut": {"axis", "cuts", "object"},
    "modifier": {"type", "settings", "object"},
    "smooth": {"angle", "object"},
    "material": {"color", "metallic", "roughness", "name", "object"},
    "property": {"path", "value", "tab", "label"},
    "view": {"view"},
}


def parse_demo(arguments_json: str) -> tuple[str, tuple[DemoStep, ...]] | str:
    """The demo's title and steps from a call's arguments, or why they were refused."""
    try:
        arguments = json.loads(arguments_json) if arguments_json.strip() else {}
    except ValueError as exc:
        return f"Invalid tool arguments (not JSON): {exc}"
    if not isinstance(arguments, dict):
        return "Invalid tool arguments: expected a JSON object"
    raw = arguments.get("steps")
    if not isinstance(raw, list) or not raw:
        return "demonstrate needs steps: a list of one or more actions"
    if len(raw) > MAX_STEPS:
        return f"demonstrate shows at most {MAX_STEPS} steps at a time; split the work into parts"
    steps = []
    for number, value in enumerate(raw, 1):
        step = _step(value)
        if isinstance(step, str):
            return f"demonstrate step {number}: {step}"
        steps.append(step)
    title = " ".join(arguments["title"].split())[:_MAX_TITLE] if isinstance(arguments.get("title"), str) else ""
    return title, tuple(steps)


DEMO_MODE_SYSTEM_PROMPT = (
    "Demo mode is on: the user wants to watch you work in the interface the way a person would show it. Do "
    "modeling and interface work with demonstrate: plan the whole result first, then send every step in one "
    "call, one action per step, each with a short caption in the user's language; check the scene before and "
    "after. Reading the scene, looking things up and generating images, videos or models are not interface "
    "work; do them as usual. Work demonstrate cannot show (sculpting, painting, vertex-by-vertex topology) you "
    "do directly and say so in one sentence. After a demo, reply in one or two sentences; the user saw it. "
    "If the user writes while you demonstrate, the demo stops after its current step: read the message and go on "
    "from what is in the scene. A step the user did themselves counts as done."
)


def demo_result_text(demo: Demo | None, *, cancelled: bool) -> str:
    """What the demo did, for the model: each step's result, and how it ended."""
    if demo is None:
        return "The demo was closed before it ended."
    lines = []
    for number, (step, result) in enumerate(zip(demo.steps, demo.results), 1):
        if result is None:
            continue
        if result.by_user:
            state = "done by the user themselves"
        else:
            state = ("done" + (f": {result.note}" if result.note else "")) if result.ok else f"failed: {result.note}"
        lines.append(f"{number}. {step.action} ({step.caption}) — {state}")
    ran = demo.done_steps()
    total = len(demo.steps)
    if demo.status == "finished":
        head = f"Demonstrated all {total} steps; the scene now has the result."
    elif demo.status == "failed":
        head = f"The demo stopped at step {demo.index + 1} of {total} because the action failed; fix it and continue."
    elif cancelled:
        head = f"The run was stopped after {ran} of {total} steps."
    elif demo.reason == "message":
        head = (f"The user wrote while you demonstrated, so the demo stopped after {ran} of {total} steps; "
                "those changes stay in the scene. Read their message, then continue from there.")
    else:
        head = f"The user stopped the demo after {ran} of {total} steps; those changes stay in the scene."
    return "\n".join([head, *lines])


@runtime_checkable
class _DemoSession(Protocol):
    """Session face for the composer's Demo switch; test doubles may omit it."""

    demo_mode: bool


@runtime_checkable
class _PacedSession(Protocol):
    """Session face for the conversation's demo speed and step-by-step choice."""

    demo_speed: float
    demo_step: bool


@runtime_checkable
class _ChatSession(Protocol):
    """Session face for the transcript and the queue of messages written during a turn."""

    transcript: Transcript
    queued_messages: list


@runtime_checkable
class _CallBlock(Protocol):
    call_id: str


def demo_mode_on(session: Session) -> bool:
    """The conversation's Demo switch is on."""
    return isinstance(session, _DemoSession) and session.demo_mode


def demo_pace(session: Session) -> tuple[float, bool]:
    """The conversation's demo speed (one of SPEEDS) and whether it plays step by step."""
    if not isinstance(session, _PacedSession):
        return 1.0, False
    speed = session.demo_speed if session.demo_speed in SPEEDS else 1.0
    return speed, session.demo_step is True


def call_speaker(session: Session, call_id: str) -> dict:
    """The hero whose message holds the call ``call_id``, as the transcript recorded it."""
    if not call_id or not isinstance(session, _ChatSession):
        return {}
    with session.transcript.lock:
        for message in reversed(session.transcript.messages):
            if any(isinstance(block, _CallBlock) and block.call_id == call_id for block in message.blocks):
                return dict(message.speaker or {})
    return {}


def speaker_actor(speaker: dict) -> str:
    """The track a speaker demonstrates on: the hero, else the agent; "" for the conversation's own."""
    for key in ("role_state_id", "role_id", "agent_name"):
        value = speaker.get(key)
        if isinstance(value, str) and value and value != "default":
            return value[:128]
    return ""


STAGE_STOPPED = ("The user stopped the demo before this change, so it did not run. Read what they say, or ask "
                 "them how to go on.")


def stage_tool(session: Session, session_id: str, tool_name: str, arguments: str, names: tuple[str, ...],
               cancel: threading.Event) -> tuple[Demo | None, str]:
    """Show a scene tool's change on the stage before it runs (Demo on).

    The hero's pointer goes to the change, and the change takes its turn with the other heroes'. Returns the
    track and "go" when the change may run now, or "stopped" when the user stopped the demo first. Returns
    (None, "direct") when nobody plays the stage, and the tool then runs at once. The caller reports the
    tool's result to the track (``DEMO.report``).
    """
    speaker = call_speaker(session, current_tool_call())
    actor = speaker_actor(speaker)
    speed, step_by_step = demo_pace(session)
    DEMO.set_step_by_step(session_id, step_by_step)
    step = DemoStep("tool", "", {"tool": tool_name, "arguments": arguments[:4096], "objects": list(names)[:24]})
    demo = DEMO.start(session_id, "", (step,), source=current_tool_call(), single=True, actor=actor,
                      speaker=speaker, speed=speed)
    if demo is None:
        return None, "direct"
    if CREW.paused(session_id, actor):
        # The user paused this hero while it was thinking: its next change waits for them.
        DEMO.pause(demo.id, True)
    answer = DEMO.wait_claim(demo.id, cancel)
    if answer == "direct":
        DEMO.close(demo.id)
        return None, "direct"
    return (demo if answer == "go" else None), answer


def user_wrote(session: Session) -> bool:
    """The user wrote a message the running turn will read at its next step."""
    if not isinstance(session, _ChatSession):
        return False
    with session.transcript.lock:
        return any(isinstance(entry, dict) and entry.get("mode") == "steer" and not entry.get("card_action_id")
                   and entry.get("source") != "parent" and (str(entry.get("text", "")).strip() or entry.get("message"))
                   for entry in session.queued_messages)


class DemoTools:
    """Provider for ``demonstrate``; offered while the Demo switch is on. Its steps edit the scene
    the way the user would, each an undo step, so it asks no further approval."""

    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name == DEMONSTRATE_TOOL

    @staticmethod
    def get_openai_tools(session: Session) -> list[dict]:
        if not demo_mode_on(session):
            return []
        return [{
            "type": "function",
            "function": {
                "name": DEMONSTRATE_TOOL,
                "description": _DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "maxLength": _MAX_TITLE,
                                  "description": "What the demo makes, a few words in the user's language."},
                        "steps": {"type": "array", "minItems": 1, "maxItems": MAX_STEPS, "items": _STEP_SCHEMA},
                    },
                    "required": ["steps"],
                    "additionalProperties": False,
                },
            },
        }]

    @staticmethod
    def call(session: Session, tool_name: str, arguments_json: str, cancel: threading.Event, *,
             timeout: float | None) -> MCPToolResult:
        del timeout
        if tool_name != DEMONSTRATE_TOOL:
            return MCPToolResult(f"Unknown internal tool: {tool_name}", is_error=True)
        if not demo_mode_on(session):
            return MCPToolResult("demonstrate is for demo mode; do the work directly.", is_error=True)
        parsed = parse_demo(arguments_json)
        if isinstance(parsed, str):
            return MCPToolResult(parsed, is_error=True)
        title, steps = parsed
        session_id = str(session.root_session_id or session.id or "")
        call_id = current_tool_call()
        speaker = call_speaker(session, call_id)
        speed, step_by_step = demo_pace(session)
        DEMO.set_step_by_step(session_id, step_by_step)
        demo = DEMO.start(session_id, title, steps, source=call_id, actor=speaker_actor(speaker), speaker=speaker,
                          speed=speed)
        if demo is None:
            return MCPToolResult("demonstrate needs at least one step", is_error=True)
        ended = DEMO.wait(demo.id, cancel, interrupt=lambda: user_wrote(session))
        if cancel.is_set() and ended is not None and ended.status == "playing":
            DEMO.stop(demo.id)
            ended = DEMO.get(demo.id) or ended
        text = demo_result_text(ended, cancelled=cancel.is_set())
        return MCPToolResult(text, is_error=ended is not None and ended.status == "failed")


__all__ = ["ACTIONS", "DEMONSTRATE_TOOL", "DEMO_MODE_SYSTEM_PROMPT", "DemoTools", "MODIFIERS", "PRIMITIVES",
           "SIDES", "STAGE_STOPPED", "VIEWS", "call_speaker", "demo_mode_on", "demo_pace", "demo_result_text",
           "parse_demo", "speaker_actor", "stage_tool", "user_wrote"]
