"""Pure capability descriptions shared by cards and behavior-driven entry points.

These values describe an existing execution route. They never invent a second
executor, query Blender, inspect files or submit a request. Detailed preflight
remains with the host that owns the frozen input and execution backend.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


AVAILABILITY_STATES = frozenset({"ready", "needs_input", "adaptable", "blocked"})
_ARRANGEMENT_ACTIONS = frozenset({"arrange_grid", "arrange_row", "arrange_column"})
_LOCAL_ACTIONS = frozenset({"add_camera", "apply_scale", "align_x", "ground_assets"}) | _ARRANGEMENT_ACTIONS
_MISSING_INPUT_REASONS = frozenset({
    "Select objects before using this card",
    "Select assets to place on the ground",
    "Extract subject supports one image at a time; choose one image",
    "Activate a 3D viewport before adding a camera from its view",
    "Select at least two objects and an active alignment target",
    "Select at least two assets to arrange",
    "Choose one model or model hierarchy for this card",
    "Select at least one static mesh to refine",
    "Drop a prompt card into a text input",
    "This command belongs in the Agent Mode input",
    "Choose two to six separate references to fuse",
})


@dataclass(frozen=True)
class Capability:
    id: str
    card_id: str
    input_scope: str
    effect: str
    output: str
    trigger_contexts: tuple[str, ...]
    input_kinds: tuple[str, ...] = ()
    min_targets: int = 0
    max_targets: int | None = None
    changes_scene: bool = False
    starts_task: bool = False

    def __post_init__(self):
        object.__setattr__(self, "trigger_contexts", tuple(self.trigger_contexts))
        object.__setattr__(self, "input_kinds", tuple(self.input_kinds))


@dataclass(frozen=True)
class Availability:
    state: str = "ready"
    reason: str = ""
    label: str = ""

    def __post_init__(self):
        if self.state not in AVAILABILITY_STATES:
            raise ValueError("Unknown card availability state")


def capability_for(card) -> Capability:
    """Adapt catalog metadata without importing Blender or the catalog loader."""
    kind = str(getattr(card, "kind", ""))
    card_id = str(getattr(card, "id", ""))
    action_id = str(getattr(card, "action_id", "") or card_id)
    inputs = tuple(getattr(card, "input_kinds", ()) or ())
    if kind == "prompt":
        scope = "genesis_prompt" if (getattr(card, "source", "") == "command" or str(getattr(card, "base_card_id", "")).startswith("command:")) else "prompt"
        return Capability("prompt:insert", card_id, scope, "insert_text", "text",
                          ("prompt_selection", "prompt_focus"))
    if kind == "preset":
        return Capability("generation:configure", card_id, "generation_parameters", "apply_parameters",
                          "configuration", ("generation_parameters",))
    if kind == "agent":
        return Capability("agent:" + action_id, card_id, "genesis_session", "send_instruction", "task",
                          ("genesis_focus",), starts_task=True)
    if kind == "workflow":
        return Capability("workflow:" + card.workflow_ref, card_id, "workflow_goal", "prepare_workflow", "task", ())
    if kind == "generation":
        fusion = action_id == "reference_fusion"
        return Capability("generation:" + action_id, card_id, "scene_assets", "prepare_generation",
                          str(getattr(card, "output_kind", "")), ("scene_selection",), inputs,
                          min_targets=2 if fusion else 1, max_targets=6 if fusion else 1, starts_task=True)
    if kind == "image_edit" and action_id == "extract_subject":
        return Capability("image_edit:" + action_id, card_id, "image_asset", "extract_subject", "image",
                          ("scene_selection", "image_asset"), inputs, min_targets=1, max_targets=1,
                          starts_task=True)
    if kind == "local":
        creates = action_id == "add_camera"
        return Capability("local:" + action_id, card_id, "scene" if creates else "scene_objects",
                          "create_object" if creates else "modify_objects", "object",
                          ("scene_empty", "scene_selection") if creates else ("scene_selection",),
                          inputs, min_targets=0 if creates else 2 if action_id == "align_x" or action_id in _ARRANGEMENT_ACTIONS else 1,
                          changes_scene=True)
    return Capability("unsupported:" + card_id, card_id, "unsupported", "unsupported", "", ())


def build_capability_registry(cards=()) -> Mapping[str, Capability]:
    """Map each card to its callable capability; configuration cards may share IDs."""
    result = {}
    for card in cards:
        capability = capability_for(card)
        if capability.card_id in result:
            raise ValueError("Duplicate card identity in capability registry")
        result[capability.card_id] = capability
    return MappingProxyType(result)


def normalize_availability(value) -> Availability:
    if isinstance(value, Availability):
        return value
    if isinstance(value, Mapping):
        return Availability(str(value.get("state", "ready")), str(value.get("reason", "")),
                            str(value.get("label", "")))
    if isinstance(value, str):
        return Availability("needs_input" if value in _MISSING_INPUT_REASONS else "blocked", value) if value else Availability()
    if value is None:
        return Availability()
    return Availability(str(value.state), str(getattr(value, "reason", "")), str(getattr(value, "label", "")))


def card_availability(card, *, selection_count=0, selection_kinds=(), prompt_focused=False,
                      prompt_kind="", generation=None, reason="", state=None,
                      adaptation_reason="", label="") -> Availability:
    """Cheap semantic guidance, never a substitute for execution-time validation.

    An explicit host state/reason is authoritative. This module does not claim
    an asset conversion is possible unless the host supplies its real route.
    """
    if state is not None:
        return Availability(str(state), str(reason), str(label))
    if adaptation_reason:
        return Availability("adaptable", str(adaptation_reason), str(label))
    if reason:
        return Availability("needs_input" if reason in _MISSING_INPUT_REASONS else "blocked", str(reason), str(label))
    capability = capability_for(card)
    kind = str(getattr(card, "kind", ""))
    if capability.input_scope == "unsupported":
        return Availability("blocked", "This card has no supported execution action")
    if kind == "prompt":
        if not prompt_focused:
            return Availability("needs_input", "Choose a prompt input for this card", "Choose input")
        if capability.input_scope == "genesis_prompt" and prompt_kind != "genesis":
            return Availability("needs_input", "This command belongs in the Agent Mode input", "Choose input")
        return Availability(label="Fill draft")
    if kind == "preset":
        values = generation or {}
        if not values.get("focused"):
            return Availability("needs_input", "Open a generation panel to apply these parameters", "Choose generation panel")
        preset = getattr(card, "preset", {}) or {}
        if (str(preset.get("generation_type", "")) != str(values.get("generation_type", ""))
                or str(preset.get("model_id", "")) != str(values.get("model_id", ""))):
            return Availability("needs_input", "Choose the generation model saved in this card", "Choose generation model")
        return Availability(label="Apply parameters")
    if kind == "agent":
        return Availability(label="Send to Agent Mode")
    if kind == "workflow":
        return Availability("needs_input", "Review the steps and enter a goal before starting", "Prepare workflow")
    count = max(0, int(selection_count))
    if kind == "generation" and capability.id == "generation:reference_fusion" and not 2 <= count <= 6:
        return Availability("needs_input", "Choose two to six separate references to fuse", "Choose references")
    if count < capability.min_targets:
        reason = ("Select at least two assets to arrange" if getattr(card, "action_id", "") in _ARRANGEMENT_ACTIONS
                  else "Select at least two objects and an active alignment target" if capability.min_targets == 2
                  else "Choose an asset for this card")
        return Availability("needs_input", reason, "Choose target")
    if capability.max_targets is not None and count > capability.max_targets:
        return Availability("needs_input", "Choose one asset for this card", "Choose target")
    kinds = tuple(selection_kinds)
    if kind in {"generation", "image_edit"} and (not kinds or any(item not in capability.input_kinds for item in kinds)):
        return Availability("blocked", "This card does not support the selected asset type")
    if kind == "local" and getattr(card, "action_id", "") == "apply_scale" and (
            not kinds or any(item != "model" for item in kinds)):
        return Availability("blocked", "Apply scale supports mesh models only, not boards or cameras")
    if kind == "local" and getattr(card, "action_id", "") not in _LOCAL_ACTIONS:
        return Availability("blocked", "Unknown local action card")
    return Availability(label="Extract subject" if kind == "image_edit" else "Prepare task" if kind == "generation" else "Use card")
