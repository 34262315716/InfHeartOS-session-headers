"""模型可调用的会话任务清单工具。

声明式设计: todo_write 只更新 Session.todos + 通知 UI, 不做任何调度。
"下一步做什么"由模型在 agent_loop 里看着清单自主决定;
活跃项由 agent_loop._build_api_messages 每轮回注给模型。
"""

from __future__ import annotations

import json
import threading

from ..mcp import MCPToolResult
from ..sessions import Session

TODO_WRITE_TOOL = "todo_write"
TODO_STATUSES = ("pending", "in_progress", "completed", "cancelled")

_MAX_ITEMS = 64
_MAX_CONTENT_CHARS = 2000
_TERMINAL_CONTEXT_CONTENT_CHARS = 240
_RESUME_CONTEXT_CONTENT_CHARS = 480

_PERSISTENT_TODO_NOTE = (
    "[Authoritative persistent task list for this session. It contains unfinished "
    "work from the current or a previous Agent run. Continue the in_progress item "
    "first, then pending items in order; do not redo completed/cancelled work and "
    "do not claim the overall task is complete while any item is pending or "
    "in_progress. Never silently drop or replace an unfinished item. If the user's "
    "latest message explicitly changes or abandons the old goal, mark superseded "
    "items cancelled via todo_write before replanning. Update statuses in real "
    "time, one completion at a time.]\n"
)
_TODO_RESUME_NOTE = (
    "[Start-of-turn recovery snapshot of unfinished work from this same session; "
    "later todo_write results supersede this snapshot. Resume the in_progress item "
    "first, then the remaining pending items. Do not silently discard or replace "
    "these items. If the user's new message explicitly changes or abandons the old "
    "goal, mark the superseded items cancelled via todo_write before planning the "
    "new work.]\n"
)
_RUN_RESUME_NOTE = (
    "[The previous Agent run in this same session ended with status "
    '"{status}". Treat the current user message as a continuation of the existing '
    "conversation and do not assume interrupted actions completed.]\n"
)
_CHECKPOINT_RESUME_NOTE = (
    "[The previous run paused at its checkpoint after {rounds} tool rounds; it did not fail. "
    "Tools requested in its last response did not run. Continue the unfinished task from the "
    "current state without repeating completed steps.]\n"
)
_SERVICE_PAUSE_RESUME_NOTE = (
    "[The previous run paused because the model service stayed busy or unavailable; it did not fail. "
    "Its last model request never completed. Continue the unfinished task from the current state "
    "without repeating completed steps.]\n"
)
_NO_PROGRESS_RESUME_NOTE = (
    "[The previous run paused because its last {rounds} tool rounds made no visible progress "
    "(repeated failures or the same call); it did not fail. Tools requested in its last response "
    "did not run. Try a different approach instead of repeating those calls.]\n"
)
_BLOCKER_RESUME_NOTES = {
    "balance": "the account balance ran out",
    "auth": "the model service rejected the credentials",
}
_BLOCKER_RESUME_NOTE = (
    "[The previous run paused because {cause}; it did not fail, and that has since been fixed. "
    "Its last model request never completed. Continue the unfinished task from the current state "
    "without repeating completed steps.]\n"
)
_INTERRUPTED_RESUME_NOTE = (
    "[The previous run was interrupted when Blender or the add-on exited. Inspect the current "
    "scene before repeating any step that may not have finished; changes made after the last "
    "save of the file may be missing.]\n"
)
_FILE_SWITCH_RESUME_NOTE = (
    "[The previous run paused because another file was opened; its file is open again. Inspect the "
    "current scene before repeating any step that may not have finished.]\n"
)
_RECOVERY_RESUME_NOTE = (
    "[The previous run was interrupted and the file was reopened. Inspect the current scene first, then "
    "redo only what is missing; do not repeat changes that are present.{lost}{unknown}]\n"
)
_RECOVERY_LOST = (" These scene changes were made but the file was reopened from a save made before "
                  "them, so they are probably missing now: {calls}.")
_RECOVERY_UNKNOWN = (" These calls were running when Blender exited and may or may not have changed "
                     "the scene: {calls}.")
_RESUMABLE_RUN_STATUSES = frozenset(
    {"incomplete", "interrupted", "error", "cancelled"}
)

_DESCRIPTION = (
    "Manage the structured task list for the current session.\n"
    "\n"
    "Use this tool proactively when: the task requires 3+ distinct steps (not 3 tool "
    "calls for one conceptual step); the user gives multiple tasks in one message; "
    "new follow-up work is discovered mid-task. Skip it when: the task is a single "
    "straightforward action; it takes fewer than 3 trivial steps; the request is "
    "purely conversational. Never add linting, searching, or reading files as todos.\n"
    "\n"
    "Rules: list order is priority; exactly ONE item may be in_progress at a time; "
    "mark an item in_progress BEFORE starting it; mark it completed IMMEDIATELY "
    "after the work is actually done and verified - never based on intent; if a "
    "step fails, cancel it and add a revised item. Existing unfinished items may "
    "come from an interrupted earlier run of this same session: preserve and resume "
    "them. Never silently drop or replace unfinished items; only cancel one when the "
    "user explicitly supersedes it or you replace it with a concrete revised item. "
    "Always returns the full list.\n"
    "\n"
    "Update status in real time as you work. Do NOT batch completions: never keep "
    "working through several items and then mark them all completed in one call. "
    "The moment one item is done, call this tool to record it completed and set "
    "the next item to in_progress, THEN continue working. A correct run of a "
    "6-item list calls this tool at least 6 times, one completion at a time."
)


def summarize_todos(todos: list[dict]) -> str:
    """如 "5 todos: 2 completed, 1 in_progress, 2 pending"。"""
    if not todos:
        return "0 todos"
    counts = {status: 0 for status in TODO_STATUSES}
    for item in todos:
        status = item.get("status", "")
        if status in counts:
            counts[status] += 1
    parts = [
        f"{count} {status}"
        for status in ("completed", "in_progress", "pending", "cancelled")
        if (count := counts[status])
    ]
    return f"{len(todos)} todos: " + ", ".join(parts)


def render_persistent_todo_context(todos: list[dict]) -> str:
    """Render authoritative model context only while the list has open work."""

    snapshot = [
        (
            dict(item)
            if item.get("status") in ("pending", "in_progress")
            else {
                "id": item.get("id"),
                "content": str(item.get("content", ""))[
                    :_TERMINAL_CONTEXT_CONTENT_CHARS
                ],
                "status": item.get("status"),
            }
        )
        for item in todos
    ]
    if not any(
        item.get("status") in ("pending", "in_progress") for item in snapshot
    ):
        return ""
    return _PERSISTENT_TODO_NOTE + json.dumps(
        {"todos": snapshot},
        ensure_ascii=False,
    )


def render_run_resume_message(
    previous_run_status: str,
    todos: list[dict],
    model_text: str,
    *,
    checkpoint_rounds: int = 0,
    checkpoint_reason: str = "",
    recovery: dict[str, list[str]] | None = None,
) -> str:
    """Bind the previous terminal boundary and unfinished work to the next turn.

    ``recovery`` lists scene changes an exit or a file switch left missing
    ("lost") or uncertain ("unknown"); the model is told to check them before
    repeating anything.
    """

    if checkpoint_reason == "service_busy":
        model_text = _SERVICE_PAUSE_RESUME_NOTE + model_text
    elif checkpoint_reason == "no_progress":
        model_text = _NO_PROGRESS_RESUME_NOTE.format(rounds=checkpoint_rounds) + model_text
    elif checkpoint_reason in _BLOCKER_RESUME_NOTES:
        model_text = _BLOCKER_RESUME_NOTE.format(cause=_BLOCKER_RESUME_NOTES[checkpoint_reason]) + model_text
    elif checkpoint_rounds:
        model_text = _CHECKPOINT_RESUME_NOTE.format(rounds=checkpoint_rounds) + model_text
    if recovery and (recovery.get("lost") or recovery.get("unknown")):
        model_text = _RECOVERY_RESUME_NOTE.format(
            lost=_RECOVERY_LOST.format(calls="; ".join(recovery["lost"])) if recovery.get("lost") else "",
            unknown=_RECOVERY_UNKNOWN.format(calls="; ".join(recovery["unknown"])) if recovery.get("unknown") else "",
        ) + model_text
    elif checkpoint_reason == "file_switch":
        model_text = _FILE_SWITCH_RESUME_NOTE + model_text
    elif previous_run_status == "interrupted":
        model_text = _INTERRUPTED_RESUME_NOTE + model_text

    unfinished = [
        {
            "id": item.get("id"),
            "content": str(item.get("content", ""))[
                :_RESUME_CONTEXT_CONTENT_CHARS
            ],
            "status": item.get("status"),
        }
        for item in todos
        if item.get("status") in ("pending", "in_progress")
    ]
    if not unfinished and previous_run_status not in _RESUMABLE_RUN_STATUSES:
        return model_text
    if not unfinished:
        return (
            _RUN_RESUME_NOTE.format(status=previous_run_status)
            + f"\n[Current user message]\n{model_text}"
        )
    payload = json.dumps(
        {
            "previous_run_status": previous_run_status,
            "todos": unfinished,
        },
        ensure_ascii=False,
    )
    return f"{_TODO_RESUME_NOTE}{payload}\n\n[Current user message]\n{model_text}"


class TodoTools:
    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name == TODO_WRITE_TOOL

    def get_openai_tools(self, _session: Session) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": TODO_WRITE_TOOL,
                    "description": _DESCRIPTION,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "merge": {
                                "type": "boolean",
                                "description": (
                                    "false (default): replace the entire list with a "
                                    "fresh plan. true: update existing items by id and "
                                    "append new ones."
                                ),
                            },
                            "todos": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": {
                                            "type": "string",
                                            "description": "Short unique item id.",
                                        },
                                        "content": {
                                            "type": "string",
                                            "description": "Task description.",
                                        },
                                        "status": {
                                            "type": "string",
                                            "enum": list(TODO_STATUSES),
                                        },
                                    },
                                    "required": ["id", "content", "status"],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": ["todos"],
                        "additionalProperties": False,
                    },
                },
            }
        ]

    def call(
        self,
        session: Session,
        tool_name: str,
        arguments_json: str,
        _cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        del timeout
        if tool_name != TODO_WRITE_TOOL:
            return MCPToolResult(f"Unknown internal tool: {tool_name}", is_error=True)
        try:
            arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError as exc:
            return MCPToolResult(
                f"Invalid tool arguments (not JSON): {exc}",
                is_error=True,
            )
        if not isinstance(arguments, dict):
            return MCPToolResult(
                "Invalid tool arguments: expected a JSON object",
                is_error=True,
            )
        try:
            incoming = self._validate(arguments)
        except (TypeError, ValueError) as exc:
            return MCPToolResult(str(exc), is_error=True)

        merge = arguments.get("merge", False)
        with session.transcript.lock:
            previous_status = {
                item["id"]: item.get("status") for item in session.todos
            }
            if merge:
                todos = [dict(item) for item in session.todos]
                index_by_id = {item["id"]: i for i, item in enumerate(todos)}
                for item in incoming:
                    position = index_by_id.get(item["id"])
                    if position is None:
                        index_by_id[item["id"]] = len(todos)
                        todos.append(item)
                    else:
                        todos[position] = item
            else:
                todos = incoming
                incoming_ids = {item["id"] for item in incoming}
                dropped = [
                    item
                    for item in session.todos
                    if item.get("status") in ("pending", "in_progress")
                    and item.get("id") not in incoming_ids
                ]
                if dropped:
                    dropped_ids = ", ".join(str(item.get("id")) for item in dropped)
                    return MCPToolResult(
                        "Cannot replace the task list while omitting unfinished "
                        f"items ({dropped_ids}). Preserve them, or include them as "
                        "cancelled when the user explicitly superseded that work.",
                        is_error=True,
                    )
            if len(todos) > _MAX_ITEMS:
                return MCPToolResult(
                    f"Todo list exceeds {_MAX_ITEMS} items; consolidate before adding more",
                    is_error=True,
                )
            session.todos = todos
            session.mark_updated()
        session.transcript.touch()

        text = json.dumps(
            {"todos": todos, "summary": summarize_todos(todos)},
            ensure_ascii=False,
        )
        in_progress = sum(1 for item in todos if item["status"] == "in_progress")
        if in_progress > 1:
            text += (
                f"\nwarning: {in_progress} items in_progress, expected exactly one"
            )
        newly_completed = sum(
            1
            for item in todos
            if item["status"] == "completed"
            and previous_status.get(item["id"]) != "completed"
        )
        if newly_completed > 1:
            text += (
                f"\nwarning: {newly_completed} items marked completed in a single "
                "call. Do not batch completions - update the list right after "
                "finishing EACH item."
            )
        # 固定 nudge: 紧贴最近一次 tool result, 比远处的系统提示更难被中弱模型忽略。
        remaining = sum(
            1 for item in todos if item["status"] in ("pending", "in_progress")
        )
        if remaining:
            text += (
                "\nReminder: keep exactly one item in_progress; the moment it is "
                "done, call todo_write again to mark it completed before moving on."
            )
        return MCPToolResult(text)

    @staticmethod
    def _validate(arguments: dict) -> list[dict]:
        if "merge" in arguments and not isinstance(arguments["merge"], bool):
            raise TypeError("merge must be a boolean")
        raw_todos = arguments.get("todos")
        if not isinstance(raw_todos, list):
            raise TypeError("todos must be an array")
        if len(raw_todos) > _MAX_ITEMS:
            raise ValueError(f"todos must contain at most {_MAX_ITEMS} items")
        todos: list[dict] = []
        seen_ids: set[str] = set()
        for index, raw in enumerate(raw_todos):
            if not isinstance(raw, dict):
                raise TypeError(f"todos[{index}] must be an object")
            item_id = raw.get("id")
            content = raw.get("content")
            status = raw.get("status")
            if not isinstance(item_id, str) or not item_id.strip():
                raise ValueError(f"todos[{index}].id must be a non-empty string")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"todos[{index}].content must be a non-empty string")
            if status not in TODO_STATUSES:
                raise ValueError(
                    f"todos[{index}].status must be one of: {', '.join(TODO_STATUSES)}"
                )
            item_id = item_id.strip()
            if item_id in seen_ids:
                raise ValueError(f"duplicate todo id: {item_id}")
            seen_ids.add(item_id)
            todos.append(
                {
                    "id": item_id,
                    "content": content.strip()[:_MAX_CONTENT_CHARS],
                    "status": status,
                }
            )
        return todos


__all__ = [
    "TodoTools",
    "TODO_WRITE_TOOL",
    "TODO_STATUSES",
    "render_persistent_todo_context",
    "render_run_resume_message",
    "summarize_todos",
]
