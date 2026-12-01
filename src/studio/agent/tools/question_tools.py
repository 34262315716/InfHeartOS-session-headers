"""Structured human-in-the-loop questions for top-level Agent chats.

The model-facing tool only describes and validates a question request.  The
runtime owns its asynchronous lifecycle: a valid call becomes a persisted
``QuestionBlock``, the current worker yields, and the UI later appends the
matching tool result before starting a continuation worker.

When every question has a recommended option, the run does not stop: the
block is "assumed", the recommended answers become the tool result at once,
and a different choice the user makes later reaches the model as a message.

Question and option arrays intentionally have no product-level count limits.
The provider/model context window is the practical upper bound.  Every question
also accepts a custom free-form answer, including questions without options.
"""

from __future__ import annotations

import json
import re

from ..sessions import Session

QUESTION_TOOL = "question"

_DESCRIPTION = (
    "Ask the user structured questions while working, then wait for their answers. "
    "Use this only when the answer materially changes the task and cannot be learned "
    "from the conversation, workspace, or safe inspection. Use it to gather missing "
    "requirements, preferences, or implementation decisions. Do not use it for routine "
    "progress updates, rhetorical questions, or security approval; file, command, and "
    "generation permissions remain separate. Put related questions in one call and do "
    "not combine this call with other tools in the same response. Each question may have "
    "any number of options, including none for a free-form-only question. A custom answer "
    "field is always added by the UI, so do not add an 'Other' option. Mark the option you "
    "would choose with recommended: true and put it first. When every question has a "
    "recommended option, the task does not wait: the result returns your recommended answers "
    "at once with status \"assumed\", you continue with them, and if the user picks something "
    "else later their choice arrives as a message. Without a recommendation the task waits "
    "for the user, so recommend whenever you can."
)
# Labels that end in "(Recommended)" also count as recommended, as earlier models wrote them.
_RECOMMENDED_SUFFIX = re.compile(r"\s*[（(](?:recommended|推荐)[）)]\s*$", re.IGNORECASE)
_ASSUMED_NOTE = (
    "The user has not answered yet. Continue with these recommended answers now; if the user "
    "picks something else, their choice arrives as a message and you adjust the affected work."
)


class QuestionValidationError(ValueError):
    """Invalid model request or user answer."""


def _stable_id(value: object, fallback: str, used: set[str]) -> str:
    raw = str(value or "").strip()
    candidate = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_.-") or fallback
    unique = candidate
    suffix = 2
    while unique in used:
        unique = f"{candidate}_{suffix}"
        suffix += 1
    used.add(unique)
    return unique


def parse_question_arguments(arguments_json: str) -> list[dict]:
    """Validate and normalize one model-authored Question tool call."""

    try:
        payload = json.loads(arguments_json) if arguments_json.strip() else {}
    except ValueError as exc:
        raise QuestionValidationError(
            f"Invalid question arguments (not JSON): {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise QuestionValidationError(
            "Invalid question arguments: expected an object"
        )
    raw_questions = payload.get("questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise QuestionValidationError(
            "Invalid question arguments: questions must be a non-empty array"
        )

    question_ids: set[str] = set()
    questions: list[dict] = []
    for question_index, raw_question in enumerate(raw_questions):
        if not isinstance(raw_question, dict):
            raise QuestionValidationError(
                f"Invalid question at index {question_index}: expected an object"
            )
        text = str(raw_question.get("question") or "").strip()
        if not text:
            raise QuestionValidationError(
                f"Invalid question at index {question_index}: question text is required"
            )
        raw_options = raw_question.get("options", [])
        if raw_options is None:
            raw_options = []
        if not isinstance(raw_options, list):
            raise QuestionValidationError(
                f"Invalid question at index {question_index}: options must be an array"
            )

        option_ids: set[str] = set()
        options: list[dict] = []
        for option_index, raw_option in enumerate(raw_options):
            if not isinstance(raw_option, dict):
                raise QuestionValidationError(
                    "Invalid option at question index "
                    f"{question_index}, option index {option_index}: expected an object"
                )
            label = str(raw_option.get("label") or "").strip()
            if not label:
                raise QuestionValidationError(
                    "Invalid option at question index "
                    f"{question_index}, option index {option_index}: label is required"
                )
            options.append(
                {
                    "id": _stable_id(
                        raw_option.get("id"),
                        f"option_{option_index + 1}",
                        option_ids,
                    ),
                    "label": label,
                    "description": str(
                        raw_option.get("description") or ""
                    ).strip(),
                    "recommended": raw_option.get("recommended") is True
                    or _RECOMMENDED_SUFFIX.search(label) is not None,
                }
            )

        questions.append(
            {
                "id": _stable_id(
                    raw_question.get("id"),
                    f"question_{question_index + 1}",
                    question_ids,
                ),
                "question": text,
                "options": options,
                "multiple": bool(raw_question.get("multiple", False)),
            }
        )
    return questions


def recommended_answers(questions: list[dict]) -> list[dict] | None:
    """The recommended answer to every question, or None when one has no recommendation.

    A single-choice question needs exactly one recommended option; a multiple-choice
    question takes all of its recommended options.
    """

    answers: list[dict] = []
    for question in questions:
        chosen = [str(option.get("id") or "") for option in question.get("options", [])
                  if isinstance(option, dict) and option.get("recommended") is True]
        if not chosen or (len(chosen) > 1 and not question.get("multiple")):
            return None
        answers.append({"question_id": str(question.get("id") or ""),
                        "selected_option_ids": chosen, "custom": ""})
    return answers


def normalize_question_answers(
    questions: list[dict],
    raw_answers: object,
) -> list[dict]:
    """Validate a complete UI answer set and return its persisted form."""

    if not isinstance(raw_answers, list):
        raise QuestionValidationError("Answers must be an array")
    answers_by_id: dict[str, dict] = {}
    for raw_answer in raw_answers:
        if not isinstance(raw_answer, dict):
            raise QuestionValidationError("Each answer must be an object")
        question_id = str(raw_answer.get("question_id") or "").strip()
        if not question_id or question_id in answers_by_id:
            raise QuestionValidationError(
                "Each question must have exactly one answer"
            )
        answers_by_id[question_id] = raw_answer

    known_ids = {str(question.get("id") or "") for question in questions}
    unknown_ids = set(answers_by_id).difference(known_ids)
    if unknown_ids:
        raise QuestionValidationError(
            f"Answers contain unknown question ids: {', '.join(sorted(unknown_ids))}"
        )

    normalized: list[dict] = []
    for question in questions:
        question_id = str(question.get("id") or "")
        raw_answer = answers_by_id.get(question_id)
        if raw_answer is None:
            raise QuestionValidationError(
                f"Question '{question_id}' has not been answered"
            )
        raw_selected = raw_answer.get("selected_option_ids", [])
        if not isinstance(raw_selected, list):
            raise QuestionValidationError(
                f"Selected options for '{question_id}' must be an array"
            )
        selected = list(
            dict.fromkeys(
                str(option_id).strip()
                for option_id in raw_selected
                if str(option_id).strip()
            )
        )
        options = {
            str(option.get("id") or ""): option
            for option in question.get("options", [])
            if isinstance(option, dict)
        }
        invalid = [option_id for option_id in selected if option_id not in options]
        if invalid:
            raise QuestionValidationError(
                f"Answer for '{question_id}' contains unknown options"
            )
        custom = str(raw_answer.get("custom") or "").strip()
        if custom:
            # A custom answer is always an alternative to predefined choices.
            selected = []
        if not bool(question.get("multiple")) and len(selected) > 1:
            raise QuestionValidationError(
                f"Question '{question_id}' accepts only one predefined option"
            )
        if not selected and not custom:
            raise QuestionValidationError(
                f"Question '{question_id}' requires a selection or custom answer"
            )
        normalized.append(
            {
                "question_id": question_id,
                "selected_option_ids": selected,
                "custom": custom,
            }
        )
    return normalized


def render_question_result(
    questions: list[dict],
    answers: list[dict],
    *,
    status: str = "answered",
) -> str:
    """Return the structured tool result consumed by the model."""

    answers_by_id = {
        str(answer.get("question_id") or ""): answer for answer in answers
    }
    rendered = []
    for question in questions:
        question_id = str(question.get("id") or "")
        answer = answers_by_id.get(question_id, {})
        option_labels = {
            str(option.get("id") or ""): str(option.get("label") or "")
            for option in question.get("options", [])
            if isinstance(option, dict)
        }
        rendered.append(
            {
                "question_id": question_id,
                "question": str(question.get("question") or ""),
                "selected": [
                    option_labels[option_id]
                    for option_id in answer.get("selected_option_ids", [])
                    if option_id in option_labels
                ],
                "custom": str(answer.get("custom") or ""),
            }
        )
    result: dict[str, object] = {"status": status, "answers": rendered}
    if status == "assumed":
        result["note"] = _ASSUMED_NOTE
    return json.dumps(result, ensure_ascii=False)


class QuestionTools:
    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name == QUESTION_TOOL

    def get_openai_tools(self, session: Session) -> list[dict]:
        # Subagents report missing information to their parent.  Letting many
        # concurrent workers address the user directly makes ownership and
        # continuation ordering ambiguous.
        if session.kind != "chat":
            return []
        return [
            {
                "type": "function",
                "function": {
                    "name": QUESTION_TOOL,
                    "description": _DESCRIPTION,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "questions": {
                                "type": "array",
                                "description": (
                                    "Related questions to present together. There is "
                                    "no fixed question-count limit."
                                ),
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": {
                                            "type": "string",
                                            "description": "Optional stable question id.",
                                        },
                                        "question": {
                                            "type": "string",
                                            "description": "Complete question text.",
                                        },
                                        "options": {
                                            "type": "array",
                                            "description": (
                                                "Predefined choices; omit or use an "
                                                "empty array for free-form-only input. "
                                                "There is no fixed option-count limit."
                                            ),
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "id": {"type": "string"},
                                                    "label": {"type": "string"},
                                                    "description": {
                                                        "type": "string"
                                                    },
                                                    "recommended": {
                                                        "type": "boolean",
                                                        "description": (
                                                            "The option you would choose. With one "
                                                            "per question the task continues without "
                                                            "waiting."
                                                        ),
                                                    },
                                                },
                                                "required": ["label"],
                                                "additionalProperties": False,
                                            },
                                        },
                                        "multiple": {
                                            "type": "boolean",
                                            "description": (
                                                "Allow selecting multiple predefined "
                                                "options. Defaults to false."
                                            ),
                                        },
                                    },
                                    "required": ["question"],
                                    "additionalProperties": False,
                                },
                            }
                        },
                        "required": ["questions"],
                        "additionalProperties": False,
                    },
                },
            }
        ]

__all__ = [
    "QUESTION_TOOL",
    "QuestionTools",
    "QuestionValidationError",
    "normalize_question_answers",
    "parse_question_arguments",
    "recommended_answers",
    "render_question_result",
]
