"""模型可调用的 subagent 工具。"""

from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING

from ..config import AgentConfig
from ..mcp import MCPToolResult
from ..sessions import Session

if TYPE_CHECKING:
    # 只用于标注. 运行期导入会形成 tools -> runtime -> service -> agent_loop -> tools
    # 的环: 谁先进入 ``tools`` 包 (如 mcp.builtin_tools) 就会在 agent_loop 处失败。
    from ..runtime.subagent_coordinator import SubagentCoordinator

_SPAWN_TOOL = "spawn_subagent"
_WAIT_TOOL = "wait_subagents"
_LIST_TOOL = "list_subagents"
_SEND_TOOL = "send_subagent"
_CANCEL_TOOL = "cancel_subagent"
_FINAL_STATUSES = frozenset(
    {"completed", "incomplete", "interrupted", "error", "cancelled"}
)
_TOOL_NAMES = frozenset(
    {_SPAWN_TOOL, _WAIT_TOOL, _LIST_TOOL, _SEND_TOOL, _CANCEL_TOOL}
)
_INTERRUPTED_WAIT_NOTE = ("A new message arrived for you, so this wait ended early; the subagents "
                          "are still running. Handle the message, then wait again if needed.")


class SubagentTools:
    def __init__(
        self,
        coordinator: SubagentCoordinator,
        config: AgentConfig,
    ):
        self._coordinator = coordinator
        self._config = config

    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name in _TOOL_NAMES

    def can_spawn(self, session: Session) -> bool:
        """depth 0..max_spawn_depth-1 可委派；到达 leaf 后不再暴露委派工具。"""
        return session.spawn_depth < self._config.max_spawn_depth

    def get_openai_tools(self, session: Session) -> list[dict]:
        if not self.can_spawn(session):
            return []
        available_agents = self._config.list_agent_definitions(
            include_disabled=False,
        )
        if available_agents:
            agent_lines = "\n".join(
                f"- {definition.key} ({definition.name}): "
                f"{definition.description or 'No description provided.'}"
                for definition in available_agents
            )
        else:
            agent_lines = "- No enabled agent configurations."
        return [
            {
                "type": "function",
                "function": {
                    "name": _SPAWN_TOOL,
                    "description": (
                        "Start an independent subagent for a bounded task and return its agent ID "
                        "immediately. Give the subagent complete instructions and all context it "
                        "needs because it starts with a fresh conversation. Call this tool multiple "
                        "times for independent work that should run in parallel.\n"
                        "USE FOR: reasoning-heavy subtasks, work that would flood your context with "
                        "intermediate data, or independent parallel workstreams.\n"
                        "DO NOT USE FOR: a single straightforward action; work that takes one or two "
                        "tool calls; re-delegating your entire goal to one worker with no added "
                        "value. Do those yourself with available tools.\n\n"
                        f"Available agents:\n{agent_lines}"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "agent": {
                                "type": "string",
                                "description": (
                                    "Configured agent name. Defaults to 'default'. Choose from "
                                    "the available agents listed in the tool description."
                                ),
                            },
                            "task_name": {
                                "type": "string",
                                "description": "A short human-readable name for the delegated task.",
                            },
                            "prompt": {
                                "type": "string",
                                "description": (
                                    "Complete task instructions and all necessary context for the "
                                    "subagent."
                                ),
                            },
                            "model": {
                                "type": "string",
                                "description": (
                                    "Optional one-time model key override, for example "
                                    "'openai/gpt-5.6'. Use 'inherit' to explicitly inherit "
                                    "the caller's model."
                                ),
                            },
                        },
                        "required": ["prompt"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": _WAIT_TOOL,
                    "description": (
                        "Wait for one or more descendant subagents and return their current "
                        "statuses, final results, and errors. A timeout ends only this wait and "
                        "does not cancel the subagents. The wait also ends early when a new "
                        "message arrives for you (interrupted: true); read it, then wait again "
                        "if the work still needs the subagents."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "agent_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Agent IDs returned by spawn_subagent.",
                            },
                            "timeout_seconds": {
                                "type": "number",
                                "description": (
                                    "Optional wait timeout in seconds. A timeout does not cancel "
                                    "the subagents."
                                ),
                            },
                        },
                        "required": ["agent_ids"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": _LIST_TOOL,
                    "description": (
                        "List subagents created by this agent. Returns lifecycle metadata and "
                        "short result previews, not full transcripts."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "recursive": {
                                "type": "boolean",
                                "description": (
                                    "Include all descendants instead of only direct children."
                                ),
                            }
                        },
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": _SEND_TOOL,
                    "description": (
                        "Send instructions to a descendant subagent. A running subagent takes "
                        "them as guidance at its next step (status: steered); a finished, "
                        "paused or failed one continues its existing conversation with them."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "agent_id": {
                                "type": "string",
                                "description": "A descendant subagent ID.",
                            },
                            "prompt": {
                                "type": "string",
                                "description": "The follow-up instructions.",
                            },
                        },
                        "required": ["agent_id", "prompt"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": _CANCEL_TOOL,
                    "description": (
                        "Request cancellation of one running descendant subagent. The "
                        "subagents it started stop with it."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "agent_id": {
                                "type": "string",
                                "description": "A descendant subagent ID.",
                            }
                        },
                        "required": ["agent_id"],
                        "additionalProperties": False,
                    },
                },
            },
        ]

    def call(
        self,
        session: Session,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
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
            if tool_name == _SPAWN_TOOL:
                return self._spawn(session, arguments)
            if tool_name == _WAIT_TOOL:
                return self._wait(session, arguments, cancel, timeout)
            if tool_name == _LIST_TOOL:
                return self._list(session, arguments)
            if tool_name == _SEND_TOOL:
                return self._send(session, arguments)
            if tool_name == _CANCEL_TOOL:
                return self._cancel(session, arguments)
        except (TypeError, ValueError) as exc:
            return MCPToolResult(str(exc), is_error=True)
        except Exception as exc:
            return MCPToolResult(f"{type(exc).__name__}: {exc}", is_error=True)
        return MCPToolResult(f"Unknown internal tool: {tool_name}", is_error=True)

    def _spawn(self, session: Session, arguments: dict) -> MCPToolResult:
        if not self.can_spawn(session):
            raise ValueError(
                f"Subagent depth limit reached ({self._config.max_spawn_depth}). "
                "Complete the task directly instead of spawning another subagent."
            )
        prompt = arguments.get("prompt")
        task_name = arguments.get("task_name", "")
        agent_name = arguments.get("agent", "default")
        model_override = arguments.get("model", "")
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if not isinstance(task_name, str):
            raise TypeError("task_name must be a string")
        if not isinstance(agent_name, str):
            raise TypeError("agent must be a string")
        if not isinstance(model_override, str):
            raise TypeError("model must be a string")
        definition = self._config.resolve_agent_definition(agent_name)
        model_key = self._config.resolve_agent_model_key(
            definition,
            session.model_key,
            override=model_override,
        )
        child = self._coordinator.spawn(
            session,
            prompt=prompt,
            task_name=task_name,
            agent_name=definition.key,
            model_key=model_key,
            agent_system_prompt=definition.system_prompt,
        )
        return MCPToolResult(
            json.dumps(
                {
                    "agent_id": child.id,
                    "agent": child.agent_name,
                    "task_name": child.task_name,
                    "model": child.model_key,
                    "status": child.run_status,
                },
                ensure_ascii=False,
            )
        )

    def _list(self, session: Session, arguments: dict) -> MCPToolResult:
        recursive = arguments.get("recursive", False)
        if not isinstance(recursive, bool):
            raise TypeError("recursive must be a boolean")
        return MCPToolResult(
            json.dumps(
                {
                    "agents": self._coordinator.list(
                        session,
                        recursive=recursive,
                    )
                },
                ensure_ascii=False,
            )
        )

    def _send(self, session: Session, arguments: dict) -> MCPToolResult:
        agent_id = arguments.get("agent_id")
        prompt = arguments.get("prompt")
        if not isinstance(agent_id, str):
            raise TypeError("agent_id must be a string")
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        return MCPToolResult(
            json.dumps(
                self._coordinator.send(session, agent_id, prompt),
                ensure_ascii=False,
            )
        )

    def _cancel(self, session: Session, arguments: dict) -> MCPToolResult:
        agent_id = arguments.get("agent_id")
        if not isinstance(agent_id, str):
            raise TypeError("agent_id must be a string")
        target = self._coordinator.get_descendant(session, agent_id)
        accepted = self._coordinator.cancel(
            target.id,
            requester=session,
        )
        return MCPToolResult(
            json.dumps(
                {
                    "agent_id": target.id,
                    "task_name": target.task_name,
                    "status": target.run_status,
                    "accepted": accepted,
                },
                ensure_ascii=False,
            )
        )

    def _wait(
        self,
        session: Session,
        arguments: dict,
        cancel: threading.Event,
        fallback_timeout: float | None,
    ) -> MCPToolResult:
        agent_ids = arguments.get("agent_ids")
        if not isinstance(agent_ids, list) or not all(
            isinstance(agent_id, str) for agent_id in agent_ids
        ):
            raise TypeError("agent_ids must be an array of strings")
        if "timeout_seconds" in arguments:
            requested_timeout = arguments["timeout_seconds"]
            if isinstance(requested_timeout, bool) or not isinstance(
                requested_timeout, (int, float)
            ):
                raise TypeError("timeout_seconds must be a number")
            wait_timeout = float(requested_timeout)
        else:
            wait_timeout = fallback_timeout
        results, timed_out, cancelled, interrupted = self._coordinator.wait(
            session,
            agent_ids,
            wait_timeout,
            cancel,
        )
        payload = {
            "agents": [result.to_dict() for result in results],
            "timed_out": timed_out,
            "cancelled": cancelled,
            "interrupted": interrupted,
        }
        if interrupted:
            payload["note"] = _INTERRUPTED_WAIT_NOTE
        return MCPToolResult(json.dumps(payload, ensure_ascii=False))

    def unreported_ids(self, session: Session) -> list[str]:
        """Subagents of ``session`` an earlier run left running or unread (see SubagentCoordinator)."""
        return self._coordinator.unreported_ids(session)

    @staticmethod
    def spawned_agent_id(tool_result: MCPToolResult) -> str:
        """从成功的 spawn/send 结果中提取 agent ID，供完成屏障跟踪。"""
        if tool_result.is_error:
            return ""
        try:
            payload = json.loads(tool_result.text)
        except (TypeError, ValueError):
            return ""
        if not isinstance(payload, dict):
            return ""
        return str(payload.get("agent_id") or "").strip()

    @staticmethod
    def terminal_agent_ids(tool_result: MCPToolResult) -> set[str]:
        """从 wait 结果中提取已经结束的 agent ID。"""
        if tool_result.is_error:
            return set()
        try:
            payload = json.loads(tool_result.text)
        except (TypeError, ValueError):
            return set()
        if not isinstance(payload, dict):
            return set()
        agents = payload.get("agents")
        if not isinstance(agents, list):
            return set()
        return {
            str(agent.get("agent_id") or "").strip()
            for agent in agents
            if isinstance(agent, dict)
            and str(agent.get("status") or "") in _FINAL_STATUSES
            and str(agent.get("agent_id") or "").strip()
        }


__all__ = ["SubagentTools"]
