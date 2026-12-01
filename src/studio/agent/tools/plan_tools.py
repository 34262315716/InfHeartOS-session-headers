"""Plan Mode submission tool for top-level Agent chats.

The model-facing tool only describes and validates a plan submission.  The
runtime owns its asynchronous lifecycle: a valid call becomes a persisted
``PlanBlock``, the current worker yields, and the UI later appends the
matching tool result (approve / request changes / cancel) before starting a
continuation worker.

While a session is in Plan Mode, the router filters the exposed tool list
down to :data:`PLAN_MODE_TOOL_NAMES` so the model can only research, ask
questions, maintain todos, delegate read-only subagents, and finally submit
the plan.
"""

from __future__ import annotations

import json

from ..sessions import Session

SUBMIT_PLAN_TOOL = "submit_plan"

_TITLE_MAX_CHARS = 200
_PLAN_MAX_CHARS = 100_000

_DESCRIPTION = (
    "Submit the implementation plan for user review. This pauses the run until "
    "the user approves the plan, requests changes, or cancels. Call this only "
    "as the final action of the turn, after research is complete; it must be "
    "the ONLY tool call in the response and every delegated subagent must have "
    "completed first."
)

PLAN_MODE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "read_file",
        "list_directory",
        "glob_files",
        "grep_files",
        "inspect_attachment",
        "read_attachment",
        "search_attachment",
        "list_attachment",
        "web_search",
        "web_fetch",
        "list_addons",
        "inspect_scene_refinement_slots",
        "run_python",
        "skill_load",
        "skill_read_resource",
        "skill_search",
        "todo_write",
        "question",
        "submit_plan",
        "spawn_subagent",
        "wait_subagents",
        "list_subagents",
        "send_subagent",
        "cancel_subagent",
    }
)

PLAN_MODE_SYSTEM_PROMPT = (
    "This session is in Plan Mode. Your goal is to produce a comprehensive "
    "implementation plan, NOT to implement anything. Do not modify files, "
    "scenes, settings, or any other state. Research the workspace and the "
    "Blender scene using read-only inspection only; any run_python code must "
    "be strictly non-mutating. When requirements are ambiguous, ask "
    "clarifying questions with the question tool. Then write a comprehensive "
    "implementation plan in markdown covering: goals, concrete ordered steps "
    "with file paths, risks, and verification steps, and submit it via "
    "submit_plan as the final action of the turn. submit_plan must be called "
    "alone, never batched with other tools in the same response. After "
    "submitting, wait for the user. If the user requests changes, revise the "
    "plan and submit it again with submit_plan. Do not ask for plan approval "
    "via the question tool - submit_plan IS the approval flow."
)

PLAN_MODE_SUBAGENT_SYSTEM_PROMPT = (
    "You are a research subagent inside a planning phase. Perform read-only "
    "investigation only; never mutate files, scenes, or settings. Report your "
    "findings to your parent."
)


class PlanValidationError(ValueError):
    """Invalid model-authored plan submission."""


def parse_plan_arguments(arguments_json: str) -> tuple[str, str]:
    """Validate one submit_plan call and return ``(title, plan)``."""

    try:
        payload = json.loads(arguments_json) if arguments_json.strip() else {}
    except ValueError as exc:
        raise PlanValidationError(
            f"Invalid plan arguments (not JSON): {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise PlanValidationError("Invalid plan arguments: expected an object")

    raw_title = payload.get("title")
    if not isinstance(raw_title, str) or not raw_title.strip():
        raise PlanValidationError(
            "Invalid plan arguments: title must be a non-empty string"
        )
    raw_plan = payload.get("plan")
    if not isinstance(raw_plan, str) or not raw_plan.strip():
        raise PlanValidationError(
            "Invalid plan arguments: plan must be a non-empty string"
        )
    return raw_title.strip()[:_TITLE_MAX_CHARS], raw_plan.strip()[:_PLAN_MAX_CHARS]


def render_plan_result(status: str, *, feedback: str = "") -> str:
    """Return the structured tool result consumed by the model."""

    if status == "approved":
        payload: dict = {
            "status": "approved",
            "message": (
                "The user approved this plan. Plan mode is now off. Implement "
                "the plan now: create/refresh the todo list from the plan "
                "steps with todo_write, then execute the steps one by one."
            ),
        }
    elif status == "rejected":
        payload = {
            "status": "revision_requested",
            "message": (
                "The user requested changes to this plan. Revise the plan "
                "taking the feedback into account, then submit the revised "
                "plan with submit_plan again."
            ),
            "feedback": feedback,
        }
    else:
        payload = {
            "status": "cancelled",
            "message": "The user cancelled this plan and ended the run.",
        }
    return json.dumps(payload, ensure_ascii=False)


class PlanTools:
    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name == SUBMIT_PLAN_TOOL

    def get_openai_tools(self, session: Session) -> list[dict]:
        # Only the top-level chat Agent in Plan Mode can submit a plan for
        # user review; subagents report findings to their parent instead.
        if session.kind != "chat" or session.interaction_mode != "plan":
            return []
        return [
            {
                "type": "function",
                "function": {
                    "name": SUBMIT_PLAN_TOOL,
                    "description": _DESCRIPTION,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "title": {
                                "type": "string",
                                "description": "Short human-readable plan title.",
                            },
                            "plan": {
                                "type": "string",
                                "description": (
                                    "The full implementation plan in markdown: "
                                    "context summary, concrete ordered steps "
                                    "with file paths, risks, and verification "
                                    "steps."
                                ),
                            },
                        },
                        "required": ["title", "plan"],
                        "additionalProperties": False,
                    },
                },
            }
        ]


__all__ = [
    "PLAN_MODE_SUBAGENT_SYSTEM_PROMPT",
    "PLAN_MODE_SYSTEM_PROMPT",
    "PLAN_MODE_TOOL_NAMES",
    "SUBMIT_PLAN_TOOL",
    "PlanTools",
    "PlanValidationError",
    "parse_plan_arguments",
    "render_plan_result",
]
