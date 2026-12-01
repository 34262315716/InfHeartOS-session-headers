"""One vocabulary for what an Agent is doing, shared by every surface.

Each tool maps to a small set of action kinds. A kind has a short label, an
icon and a sentence; the activity island, the Workbench activity row, the
execution steps and the commentary all describe work with it. Subjects come
only from the bounded allowlist (``safe_text``), the editor names
below and the computer tools' own target receipt, so code, commands, typed text
and arbitrary tool output never reach the interface.

Phrases are English message ids with format arguments; the presentation layer
translates them with the shared ``_T`` (see ``render``).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
import json
import re
from typing import TYPE_CHECKING

from .presence import ControlTarget
from .safe_text import safe_phrase

if TYPE_CHECKING:
    from ..runtime.narration_snapshot import NarrationAction


@dataclass(frozen=True)
class ActionKind:
    key: str
    chip: str
    noun: str
    icon: str
    phrase: str
    subject_phrase: str = ""
    color: str = "think"


@dataclass(frozen=True)
class Phrase:
    """A message id, its arguments, and which arguments are message ids too.

    ``literal`` marks a template that is not itself a message id. ``prefix``
    and ``suffix`` are names from the operating system (an app, a button),
    already in the user's language.
    """

    msgid: str
    args: tuple[tuple[str, str], ...] = ()
    localized: frozenset[str] = frozenset()
    literal: bool = False
    prefix: str = ""
    suffix: str = ""


THINK = "think"
KINDS: dict[str, ActionKind] = {
    THINK: ActionKind(THINK, "Thinking", "Thinking", "", "Thinking"),
    "observe": ActionKind("observe", "Viewing", "Screen check", "material_symbols/visibility",
                          "Looking at the interface", "Looking at {subject}", "see"),
    "inspect": ActionKind("inspect", "Reading", "Read", "material_symbols/view_in_ar",
                          "Reading the scene", "Reading “{subject}”", "read"),
    "organize": ActionKind("organize", "Navigating", "Viewpoint", "material_symbols/my_location",
                           "Moving the view", "Moving the view to “{subject}”", "read"),
    "edit": ActionKind("edit", "Editing", "Edit", "material_symbols/edit",
                       "Editing the scene", "Editing “{subject}”", "edit"),
    "generate": ActionKind("generate", "Generating", "Generate", "material_symbols/auto_awesome",
                           "Generating", "", "gen"),
    "verify": ActionKind("verify", "Checking", "Check", "material_symbols/task_alt",
                         "Checking the result", "", "read"),
    "control": ActionKind("control", "In control", "Computer", "material_symbols/ads_click",
                          "Operating the computer", "", "control"),
    "code": ActionKind("code", "Code", "Code", "material_symbols/code", "Running code"),
    "search": ActionKind("search", "Research", "Research", "material_symbols/search",
                         "Looking up information", "Looking up “{subject}”"),
    "plan": ActionKind("plan", "Plan", "Plan", "material_symbols/dashboard_customize", "Updating the plan"),
    "delegate": ActionKind("delegate", "Squad", "Squad", "material_symbols/hub", "Working with the squad"),
    "point": ActionKind("point", "Look", "Guide", "material_symbols/pan_tool_alt",
                        "Pointing something out", "Asking you to look at {subject}", "point"),
    "execute": ActionKind("execute", "Working", "Tools", "material_symbols/bolt", "Running a tool"),
}

_KIND_TOOLS = {
    "observe": ("get_screenshot_of_window_as_image", "get_screenshot_of_area_as_image",
                "get_clean_view3d_as_image", "get_screenshot_of_window_as_json",
                "computer_state", "computer_window_state", "computer_windows", "computer_apps"),
    "inspect": ("get_objects_summary", "get_object_detail_summary", "get_node_graph", "get_scene_settings",
                "get_animation_summary", "get_keyframes", "get_blendfile_summary_datablocks",
                "get_blendfile_summary_missing_files", "get_blendfile_summary_of_linked_libraries",
                "get_blendfile_summary_path_info", "get_blendfile_summary_usage_guess", "search_scene_entities",
                "get_scene_entity_relations", "inspect_scene_refinement_slots", "preview_scene_changes",
                "training_inspect_scene", "inspect_local_images"),
    "organize": ("jump_to_tab_by_name", "jump_to_tab_by_space_type", "jump_to_view3d_object_by_name",
                 "jump_to_view3d_object_data_by_name", "jump_to_frame"),
    "edit": ("apply_scene_changes", "edit_scene_data", "edit_mesh_objects", "edit_node_graph",
             "edit_scene_settings", "edit_keyframes", "create_scene_from_reference", "import_generated_model",
             "training_create_blocks", "training_adjust_sign", "training_create_primitive",
             "training_transform_object", "demonstrate"),
    "generate": ("generate_image", "generate_video", "generate_model", "create_3d_assets", "render_viewport_to_path"),
    "verify": ("get_generation_task", "render_thumbnail_to_path", "verify_scene_contract", "verify_image_crop"),
    "control": ("computer_click", "computer_type", "computer_key", "computer_set_value", "computer_scroll",
                "computer_drag", "computer_move", "computer_launch_app"),
    "code": ("run_python", "run_command", "write_file", "edit_file", "reload_addon"),
    "search": ("web_search", "web_fetch", "glob_files", "grep_files", "read_file", "list_directory",
               "list_generation_models", "get_infheartos_capabilities", "mcp_read_resource", "mcp_list_resources",
               "mcp_list_prompts", "mcp_get_prompt", "list_addons", "inspect_attachment", "list_attachments",
               "read_attachment", "search_attachments", "skill_load", "skill_read_resource", "skill_search"),
    "plan": ("todo_write", "submit_plan"),
    "delegate": ("spawn_subagent", "send_subagent", "wait_subagents", "list_subagents", "cancel_subagent"),
    "point": ("point_to",),
}
TOOL_KINDS: dict[str, str] = {tool: kind for kind, tools in _KIND_TOOLS.items() for tool in tools}
# Computer tools that act on the screen rather than only describing it.
CONTROL_TOOLS = frozenset(_KIND_TOOLS["control"])

# Blender editor identifiers (Area.ui_type) and what users call them.
_EDITORS = {
    "VIEW_3D": "the 3D Viewport", "PROPERTIES": "the Properties editor", "OUTLINER": "the Outliner",
    "IMAGE_EDITOR": "the Image Editor", "UV": "the UV Editor", "ShaderNodeTree": "the Shader Editor",
    "GeometryNodeTree": "the Geometry Node Editor", "CompositorNodeTree": "the Compositor",
    "TextureNodeTree": "the Texture Node Editor", "NODE_EDITOR": "the Node Editor",
    "TEXT_EDITOR": "the Text Editor", "SEQUENCE_EDITOR": "the Video Sequencer", "CLIP_EDITOR": "the Movie Clip Editor",
    "DOPESHEET": "the Dope Sheet", "TIMELINE": "the Timeline", "FCURVES": "the Graph Editor",
    "DRIVERS": "the Drivers editor", "NLA_EDITOR": "the Nonlinear Animation editor", "CONSOLE": "the Python Console",
    "INFO": "the Info editor", "FILES": "the File Browser", "ASSETS": "the Asset Browser",
    "SPREADSHEET": "the Spreadsheet", "PREFERENCES": "the Preferences",
}
_WINDOW_SUBJECTS = {
    "get_screenshot_of_window_as_image": "the whole window",
    "get_clean_view3d_as_image": "the 3D Viewport",
    "get_screenshot_of_window_as_json": "the window layout",
    "computer_state": "the screen",
    "computer_window_state": "an app window",
    "computer_windows": "the open windows",
    "computer_apps": "the open apps",
}
_TOOL_PHRASES = {
    "skill_load": "Using a skill", "skill_read_resource": "Reading a skill file", "skill_search": "Finding a skill",
    "generate_image": "Generating an image", "generate_video": "Generating a video",
    "generate_model": "Generating a 3D model", "create_3d_assets": "Generating 3D assets",
    "render_viewport_to_path": "Rendering the viewport", "render_thumbnail_to_path": "Rendering a preview",
    "verify_scene_contract": "Checking the scene", "get_generation_task": "Checking the generation",
    "run_python": "Running Python", "run_command": "Running a command", "write_file": "Writing a file",
    "edit_file": "Editing a file", "reload_addon": "Reloading an add-on",
    "computer_click": "Clicking", "computer_type": "Typing", "computer_key": "Pressing keys",
    "computer_set_value": "Setting a value", "computer_scroll": "Scrolling", "computer_drag": "Dragging",
    "computer_move": "Moving the pointer", "computer_launch_app": "Opening an app",
    "jump_to_frame": "Moving to a frame", "submit_plan": "Submitting a plan",
}
# Computer actions naming their target element, from the tools' window snapshot.
_CONTROL_LABEL_PHRASES = {
    "computer_click": "Clicking “{label}”", "computer_type": "Typing into “{label}”",
    "computer_key": "Pressing “{label}”", "computer_set_value": "Setting “{label}”",
    "computer_scroll": "Scrolling “{label}”", "computer_drag": "Dragging “{label}”",
    "computer_launch_app": "Opening {label}",
}
# What an approval allows, tense-free, naming the element from the tools' window snapshot.
_CONTROL_TARGET_CARDS = {
    "computer_click": "Click “{label}”", "computer_type": "Type into “{label}”", "computer_key": "Press “{label}”",
    "computer_set_value": "Set “{label}”", "computer_scroll": "Scroll “{label}”", "computer_drag": "Drag “{label}”",
    "computer_launch_app": "Open {label}",
}
# Skill tools: titled with the skill, not as research.
SKILL_TOOLS = frozenset({"skill_load", "skill_read_resource", "skill_search"})
_SKILL_CARDS = {"skill_load": "Use skill · {skill}", "skill_read_resource": "Read skill file · {skill}",
                "skill_search": "Find a skill"}
_CARD_PHRASES = {
    "generate_image": "Generate an image", "generate_video": "Generate a video",
    "generate_model": "Generate a 3D model", "create_3d_assets": "Generate 3D assets",
    "render_viewport_to_path": "Render the viewport", "render_thumbnail_to_path": "Render a preview",
    "verify_scene_contract": "Check the scene", "get_generation_task": "Check the generation",
    "run_python": "Run Python", "run_command": "Run a command", "write_file": "Write a file",
    "edit_file": "Edit a file", "reload_addon": "Reload an add-on",
    "computer_click": "Click", "computer_type": "Type text", "computer_key": "Press keys",
    "computer_set_value": "Set a value", "computer_scroll": "Scroll", "computer_drag": "Drag",
    "computer_move": "Move the pointer", "computer_launch_app": "Open an app",
    "web_search": "Search the web", "web_fetch": "Read a web page", "read_file": "Read a file",
    "glob_files": "Find files", "grep_files": "Search files", "list_directory": "List a folder",
    "submit_plan": "Submit a plan", "jump_to_frame": "Move to a frame", "point_to": "Point something out",
    "demonstrate": "Demonstrate the work",
}
_KIND_CARDS = {
    "observe": "Interface · {subject}", "inspect": "Read the scene", "organize": "Move the view",
    "edit": "Edit the scene", "generate": "Generate", "verify": "Check the result",
    "control": "Operate the computer", "code": "Run code", "search": "Look up information",
    "plan": "Update the plan", "delegate": "Work with the squad", "point": "Point something out",
}
_SUBJECT_CARDS = {
    "inspect": "Read “{subject}”", "organize": "Move the view · “{subject}”", "edit": "Edit “{subject}”",
    "search": "Look up “{subject}”",
}
# A computer tool's result may open with one bounded receipt line naming its
# target (see computer_tools); nothing else in a result is ever shown here.
TARGET_RECEIPT = "[target] "
_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z_]{0,39}")
# A key combination such as "cmd+s": key names only, never typed text.
KEY_NAME = re.compile(r"[A-Za-z0-9]{1,12}")
_KEY_COMBO = re.compile(r"[A-Za-z0-9]{1,12}(?:\+[A-Za-z0-9]{1,12}){0,4}")


def tool_kind(tool_name: str) -> str:
    """Unknown tools stay generic; their names, code and arguments are not described."""
    return TOOL_KINDS.get(str(tool_name or ""), "execute")


def kind(key: str) -> ActionKind:
    return KINDS.get(key, KINDS["execute"])


def editor_label(ui_type: str) -> str:
    """A message id for a Blender editor; unknown types read as "an editor"."""
    return _EDITORS.get(str(ui_type or ""), "an editor")


def _arguments(text: str) -> dict:
    if not isinstance(text, str) or not text or len(text) > 16_384:
        return {}
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


# The only tool whose arguments refine its description (by an identifier).
DETAIL_TOOLS = frozenset({"get_screenshot_of_area_as_image"})


def tool_detail(tool_name: str, arguments: str) -> str:
    """One bounded identifier that refines a call: the editor a screenshot shows."""
    if tool_name not in DETAIL_TOOLS:
        return ""
    value = _arguments(arguments).get("area_ui_type")
    return value if isinstance(value, str) and _IDENTIFIER.fullmatch(value) else ""


def target_receipt(result: str) -> str:
    """The safe target line a computer tool put first in its result, if any."""
    if not isinstance(result, str) or not result.startswith(TARGET_RECEIPT):
        return ""
    line = result[len(TARGET_RECEIPT):len(TARGET_RECEIPT) + 160].split("\n", 1)[0]
    # "App · “Label”": each part is checked on its own, the separator and quotes are ours.
    parts = []
    for part in line.split(" · ", 1):
        quoted = len(part) > 2 and part.startswith("“") and part.endswith("”")
        text = _target_text(part[1:-1] if quoted else part, 36)
        if text:
            parts.append(f"“{text}”" if quoted else text)
    return " · ".join(parts)


def _target_text(text: str, limit: int) -> str:
    return text if _KEY_COMBO.fullmatch(text) else safe_phrase(text, limit=limit)


def _observe_subject(tool: str, detail: str) -> str:
    if tool == "get_screenshot_of_area_as_image":
        return editor_label(detail)
    return _WINDOW_SUBJECTS.get(tool, "the interface")


def control_phrase(control: ControlTarget) -> Phrase:
    """A computer action with its app and element, from the tools' own receipt."""
    label = _target_text(control.label, 36)
    if label and control.tool in _CONTROL_LABEL_PHRASES:
        return Phrase(_CONTROL_LABEL_PHRASES[control.tool], (("label", label),), prefix=safe_phrase(control.app, limit=28))
    return Phrase(_TOOL_PHRASES.get(control.tool, KINDS["control"].phrase), prefix=safe_phrase(control.app, limit=28))


def control_card_phrase(control: ControlTarget) -> Phrase:
    """What an approval would allow, tense-free: "Finder · Click “Save”"."""
    label = _target_text(control.label, 36)
    app = safe_phrase(control.app, limit=28)
    if label and control.tool in _CONTROL_TARGET_CARDS:
        return Phrase(_CONTROL_TARGET_CARDS[control.tool], (("label", label),), prefix=app)
    return Phrase(_CARD_PHRASES.get(control.tool, _KIND_CARDS["control"]), prefix=app)


def action_phrase(action: NarrationAction | None, *, control: ControlTarget | None = None) -> tuple[str, Phrase]:
    """Kind and sentence for a running call; a finished or absent call is thinking.

    ``control`` is the computer tools' description of the current target; it
    replaces the generic control sentence while that call runs.
    """
    if control is not None:
        return "control", control_phrase(control)
    if action is None or action.state not in {"running", "pending"}:
        return THINK, Phrase(KINDS[THINK].phrase)
    entry = kind(action.category or "execute")
    tool = action.tool
    subject = safe_phrase(action.subject, limit=40)
    goal = safe_phrase(action.goal, limit=40)
    if entry.key == "observe":
        return entry.key, Phrase(entry.subject_phrase, (("subject", _observe_subject(tool, action.detail)),),
                                 frozenset({"subject"}))
    if entry.key == "control":
        return entry.key, Phrase(_TOOL_PHRASES.get(tool, entry.phrase))
    if entry.key == "search" and goal and tool not in SKILL_TOOLS:
        return entry.key, Phrase(entry.subject_phrase, (("subject", goal),))
    if tool in _TOOL_PHRASES:
        return entry.key, Phrase(_TOOL_PHRASES[tool])
    if subject and entry.subject_phrase:
        return entry.key, Phrase(entry.subject_phrase, (("subject", subject),))
    return entry.key, Phrase(entry.phrase)


def card_phrase(tool_name: str, arguments: str = "", result: str = "") -> Phrase:
    """A short, tense-free title for one call in the conversation's execution steps."""
    tool = str(tool_name or "")
    key = tool_kind(tool)
    if key == "observe":
        subject = _observe_subject(tool, tool_detail(tool, arguments))
        return Phrase(_KIND_CARDS["observe"], (("subject", subject),), frozenset({"subject"}))
    if key == "control":
        return Phrase(_CARD_PHRASES.get(tool, _KIND_CARDS["control"]), suffix=target_receipt(result))
    if tool in {"point_to", "demonstrate"}:
        return Phrase(_CARD_PHRASES[tool])
    values = _arguments(arguments)
    if tool in SKILL_TOOLS:
        # "Use skill · scene-health-check"; the transcript shows the skill's display name.
        skill = safe_phrase(values.get("name"), limit=64)
        if tool == "skill_search" or not skill:
            return Phrase(_SKILL_CARDS["skill_search"] if tool == "skill_search" else _SKILL_CARDS[tool].split(" · ")[0])
        return Phrase(_SKILL_CARDS[tool], (("skill", skill),))
    if key in _SUBJECT_CARDS:
        field = "query" if key == "search" else "object" if tool in {"get_animation_summary", "get_keyframes"} else "name"
        subject = safe_phrase(values.get(field), limit=40)
        if subject and (key != "search" or tool == "web_search"):
            return Phrase(_SUBJECT_CARDS[key], (("subject", subject),))
    if tool in _CARD_PHRASES:
        return Phrase(_CARD_PHRASES[tool])
    if key in _KIND_CARDS:
        return Phrase(_KIND_CARDS[key])
    return Phrase("Tool call: {name}", (("name", safe_phrase(tool, limit=48) or "tool"),))


@lru_cache(maxsize=512)
def _cached_card(tool_name: str, arguments: str, receipt: str) -> Phrase:
    return card_phrase(tool_name, arguments, receipt)


def tool_card_phrase(tool_name: str, arguments: str, result: str) -> Phrase:
    """``card_phrase`` cached for draw paths; only a computer receipt line of the result is read."""
    receipt = result[:200] if isinstance(result, str) and result.startswith(TARGET_RECEIPT) else ""
    arguments = arguments if isinstance(arguments, str) and len(arguments) <= 16_384 else ""
    return _cached_card(str(tool_name or ""), arguments, receipt)


# Skill tools are named as such in a message's steps instead of as research.
_SKILL_STEP = "skill"
_SKILL_STEP_NOUN = "Use skill"


def steps_phrase(tool_names: Iterable[str]) -> Phrase | None:
    """What a message's calls did, by kind: "Screen check · Read ×2 · Edit"."""
    counts = Counter(_SKILL_STEP if name in SKILL_TOOLS else tool_kind(name)
                     for name in tool_names if name and name != "todo_write")
    if not counts:
        return None
    parts = []
    names = []
    for index, (key, count) in enumerate(counts.most_common(3)):
        part = f"p{index}"
        parts.append("{" + part + "}" + (f" ×{count}" if count > 1 else ""))
        names.append((part, _SKILL_STEP_NOUN if key == _SKILL_STEP else kind(key).noun))
    if len(counts) > 3:
        parts.append("…")
    return Phrase(" · ".join(parts), tuple(names), frozenset(part for part, _ in names), literal=True)


def render(phrase: Phrase, translate: Callable[[str], str]) -> str:
    """Translate a phrase on the main thread with the shared ``_T``."""
    values = {name: translate(value) if name in phrase.localized else value for name, value in phrase.args}
    template = phrase.msgid if phrase.literal else translate(phrase.msgid)
    try:
        text = template.format(**values)
    except (KeyError, IndexError, ValueError):
        text = template
    return " · ".join(part for part in (phrase.prefix, text, phrase.suffix) if part)


ACTION_MSGIDS = tuple(dict.fromkeys((
    *(value for entry in KINDS.values() for value in (entry.chip, entry.noun, entry.phrase, entry.subject_phrase) if value),
    *_EDITORS.values(), "an editor", *_WINDOW_SUBJECTS.values(), "the interface",
    *_TOOL_PHRASES.values(), *_CONTROL_LABEL_PHRASES.values(), *_CONTROL_TARGET_CARDS.values(), *_CARD_PHRASES.values(),
    *_KIND_CARDS.values(), *_SUBJECT_CARDS.values(), "Tool call: {name}",
    *_SKILL_CARDS.values(), "Use skill", "Read skill file",
)))
