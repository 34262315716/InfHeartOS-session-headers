"""Safe, declarative registry for actions exposed as executable suggestions.

The adviser may propose an action, but it never gets to choose an arbitrary
operator or tool.  Consumers resolve the id through :func:`get_action_spec`
and then dispatch it through the existing scene-action UI/service.
This module intentionally has no Blender, network, or filesystem dependency.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ActionSpec:
    """The stable UI and safety contract for one suggestion action."""

    id: str
    label: str
    icon: str
    category: str = "local"
    execution_mode: str = "local"
    requires_confirmation: bool = False


# Keep this list deliberately small.  Adding a new executable suggestion is an
# explicit code change and therefore goes through the normal action dispatcher.
_SPECS = (
    ActionSpec("capture_image", "Capture current view", "media/camera"),
    ActionSpec("copy_image", "Copy image", "tools/image/copy"),
    ActionSpec("export_image", "Export image", "context_menu/export", requires_confirmation=True),
    ActionSpec("send_reference", "Send to image references", "commands/create_reference_board", category="transfer"),
    ActionSpec("send_genesis", "Attach to Agent Mode", "navigation/roles", category="transfer"),
    ActionSpec("prepare_model", "Convert to 3D", "generation/model", category="prepare", execution_mode="draft"),
    ActionSpec("prepare_video", "Convert to video", "generation/video", category="prepare", execution_mode="draft"),
    ActionSpec("think", "Help me think", "prompt/light", category="analysis", execution_mode="analysis"),
    ActionSpec("write_intent", "Write an idea", "prompt/optimize", category="intent", execution_mode="draft"),
    ActionSpec("followup", "Continue with this request", "prompt/optimize", category="conversation", execution_mode="submit"),
)
ACTION_SPECS = {spec.id: spec for spec in _SPECS}
ACTION_IDS = frozenset(ACTION_SPECS)


def get_action_spec(action_id: object, *, available_action_ids=None) -> ActionSpec | None:
    """Resolve an action only when it is in the built-in and caller allowlists."""

    if not isinstance(action_id, str):
        return None
    spec = ACTION_SPECS.get(action_id.strip())
    if spec is None:
        return None
    if available_action_ids is not None and spec.id not in available_action_ids:
        return None
    return spec


def action_contract() -> tuple[dict, ...]:
    """Return a JSON-serialisable contract suitable for an adviser prompt."""

    return tuple({
        "action": spec.id,
        "label": spec.label,
        "category": spec.category,
        "execution_mode": spec.execution_mode,
        "requires_confirmation": spec.requires_confirmation,
    } for spec in _SPECS)


def structured_suggestion_prompt() -> str:
    """Prompt fragment for optional action chips; it grants no tool access."""
    return (
        "When useful, append one JSON object with a 'suggestions' array of up to "
        "3 concrete next steps. Each item contains action (one of the supplied "
        "InfHeartOS action ids), label, reason, and target. Derive suggestions "
        "from the user's latest goal, selected assets, workflow stage, and the "
        "last action already completed; do not return a fixed universal menu. "
        "Prefer one recommended next step, one low-cost alternative, and one "
        "exploratory option. The reason must state the concrete context that "
        "triggered the suggestion (for example, a frozen video frame or an "
        "existing model), not generic praise. Write labels in the "
        "user's language, preferably under 16 characters, with concrete verbs. "
        "Use action='followup' for a conversational choice or a request the user "
        "can send next. Its target MUST be the complete, specific user request "
        "that will be submitted immediately when clicked, not your previous "
        "answer, a generic 'continue', or instructions merely to focus an input. "
        "Only followup may repeat, with different targets. Existing asset actions "
        "open their established action or draft workflows. Do not invent tools, "
        "action ids, asset paths, or permission overrides. A click follows normal "
        "session permissions and does not bypass payment or destructive-action "
        "confirmation. Suggest concrete answers to your alternatives when useful; "
        "omit suggestions if there is no meaningful next step. Example: "
        '{"suggestions":[{"action":"followup","label":"优化模型",'
        '"reason":"继续完善当前模型","target":"请优化当前模型的结构和细节。"},'
        '{"action":"followup","label":"产品渲染",'
        '"reason":"展示模型效果","target":"请为当前模型制作一张产品渲染图。"}]} '
        "Never claim a suggested action has already run."
    )


__all__ = ["ActionSpec", "ACTION_IDS", "ACTION_SPECS", "action_contract",
           "get_action_spec", "structured_suggestion_prompt"]
