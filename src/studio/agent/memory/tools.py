"""模型工具 ``propose_memory``: 候选记忆经审批卡片逐条勾选后才落盘。

流程 (工具工作线程): 规范化 → 跳过已知内容 → 向 ApprovalCenter 提交一张
``memory`` 票据并阻塞等待 → 用户勾选的 id 经 ``resolution.data`` 回传 →
``AgentMemory.add`` 写入 (项目级经主线程)。拒绝 / 超时 / 取消都不写盘, 且
文案相互区分。完全访问从不弹卡: 新候选直接全部保存, 用户可在记忆设置里删除;
其他档位总是询问。

本模块不依赖 bpy。
"""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .models import (
    KINDS,
    MAX_CONTENT_CHARS,
    MAX_PROPOSALS,
    MAX_REASON_CHARS,
    MAX_TAGS,
    SCOPE_PROJECT,
    SCOPES,
    JsonObject,
    JsonValue,
    MemoryDataError,
    MemoryEntry,
    normalize_proposals,
)
from .service import AgentMemory
from ..mcp import MCPToolResult
from ...approvals import APPROVAL_KIND_MEMORY, SCOPE_ONCE, ApprovalCenter
from ...permissions import PermissionMode, normalize_permission_mode

PROPOSE_MEMORY_TOOL = "propose_memory"
DEFAULT_APPROVAL_TIMEOUT_SECONDS = 120.0
_MIN_APPROVAL_TIMEOUT_SECONDS = 20.0

_DECLINED = "The user declined to save these memory entries. Do not propose the same entries again in this conversation."
_TIMED_OUT = "The memory request expired before the user reviewed it; nothing was saved. Continue without it."
_CANCELLED = "Agent tool call was cancelled"
_NEXT_TURN = "Saved entries are part of the system prompt from the next conversation turn."
_SAVED_WITHOUT_ASKING = (
    "Saved without asking because this conversation has full access; the user can review or remove "
    "them in the memory settings. " + _NEXT_TURN
)


@runtime_checkable
class _MemorySession(Protocol):
    id: str
    root_session_id: str
    display_title: str


@runtime_checkable
class _PermissionedSession(Protocol):
    permission_mode: str


@dataclass(frozen=True)
class MemoryProposalDetails:
    """审批卡片 payload: 候选条目 + 模型给出的理由。"""

    entries: tuple[MemoryEntry, ...]
    reason: str
    session_title: str


def _session_identity(session: object) -> tuple[str, str, str]:
    """(会话 id, 权限身份 (根会话), 标题); 非会话对象视为匿名。"""
    if not isinstance(session, _MemorySession):
        return "", "", ""
    own = str(session.id or "")
    root = str(session.root_session_id or "") or own
    return own, root, str(session.display_title or "")


def _has_full_access(session: object) -> bool:
    return (isinstance(session, _PermissionedSession)
            and normalize_permission_mode(session.permission_mode) is PermissionMode.FULL)


class MemoryTools:
    """``propose_memory`` 的 Provider (router 协议: handles / get_openai_tools / call)。"""

    def __init__(self, memory: AgentMemory, *, center: ApprovalCenter | None = None) -> None:
        self._memory = memory
        self._center = center or ApprovalCenter.get_instance()

    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name == PROPOSE_MEMORY_TOOL

    def get_openai_tools(self, _session: object) -> list[dict]:
        if not self._memory.enabled():
            return []
        return [
            {
                "type": "function",
                "function": {
                    "name": PROPOSE_MEMORY_TOOL,
                    "description": (
                        "Propose 1-8 short notes to remember for later conversations. The user reviews the "
                        "list and saves only the entries they tick; approved entries are injected into future "
                        "system prompts. scope 'user' applies across all projects (preferences, habits, "
                        "tooling); scope 'project' is stored inside this .blend file (naming conventions, "
                        "scene decisions, asset locations). Propose only durable, standalone statements; "
                        "never secrets, credentials, file contents or details of the current task. Entries "
                        "whose content is already remembered are skipped without asking."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "entries": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": MAX_PROPOSALS,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "scope": {"type": "string", "enum": list(SCOPES)},
                                        "content": {
                                            "type": "string",
                                            "maxLength": MAX_CONTENT_CHARS,
                                            "description": "One standalone sentence, in the user's language.",
                                        },
                                        "kind": {"type": "string", "enum": list(KINDS), "default": "fact"},
                                        "tags": {
                                            "type": "array",
                                            "items": {"type": "string"},
                                            "maxItems": MAX_TAGS,
                                            "description": "Optional short lowercase keywords.",
                                        },
                                    },
                                    "required": ["scope", "content"],
                                    "additionalProperties": False,
                                },
                            },
                            "reason": {
                                "type": "string",
                                "maxLength": MAX_REASON_CHARS,
                                "description": "Why these are worth remembering; shown to the user.",
                            },
                        },
                        "required": ["entries"],
                        "additionalProperties": False,
                    },
                },
            }
        ]

    def call(
        self,
        session: object,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        if tool_name != PROPOSE_MEMORY_TOOL:
            return MCPToolResult(f"Unknown internal tool: {tool_name}", is_error=True)
        if cancel.is_set():
            return MCPToolResult(_CANCELLED, is_error=True)
        if not self._memory.enabled():
            return MCPToolResult("Agent memory is disabled in the settings; nothing was saved.", is_error=True)
        try:
            arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError as exc:
            return MCPToolResult(f"Invalid tool arguments (not JSON): {exc}", is_error=True)
        if not isinstance(arguments, dict):
            return MCPToolResult("Invalid tool arguments: expected a JSON object", is_error=True)
        try:
            return self._propose(session, arguments, cancel, timeout)
        except MemoryDataError as exc:
            return MCPToolResult(str(exc), is_error=True)
        except OSError as exc:
            return MCPToolResult(f"Memory could not be written: {exc}", is_error=True)

    # ------------------------------------------------------------------
    def _propose(
        self,
        session: object,
        arguments: dict[str, JsonValue],
        cancel: threading.Event,
        timeout: float | None,
    ) -> MCPToolResult:
        own_id, identity, title = _session_identity(session)
        reason = arguments.get("reason", "")
        if not isinstance(reason, str):
            raise MemoryDataError("reason must be a string")
        reason = " ".join(reason.split())[:MAX_REASON_CHARS]
        proposals = normalize_proposals(arguments.get("entries"), source=own_id)

        skipped: list[JsonObject] = []
        candidates: list[MemoryEntry] = []
        known = {scope: {entry.key for entry in self._memory.entries(scope)} for scope in SCOPES}
        project_writable = self._memory.project_writable()
        for entry in proposals:
            if entry.key in known[entry.scope]:
                skipped.append({"scope": entry.scope, "content": entry.content, "reason": "already remembered"})
            elif entry.scope == SCOPE_PROJECT and not project_writable:
                skipped.append({"scope": entry.scope, "content": entry.content, "reason": "project memory is unavailable outside Blender"})
            else:
                candidates.append(entry)
        if not candidates:
            return MCPToolResult(_dumps({"saved": [], "skipped": skipped, "note": "Nothing new to remember."}))
        if _has_full_access(session):
            return self._save(candidates, skipped, cancel, note=_SAVED_WITHOUT_ASKING, empty_note="Nothing new was saved.")

        wait = DEFAULT_APPROVAL_TIMEOUT_SECONDS if timeout is None else min(DEFAULT_APPROVAL_TIMEOUT_SECONDS, float(timeout))
        resolution = self._center.submit(
            kind=APPROVAL_KIND_MEMORY,
            payload=MemoryProposalDetails(entries=tuple(candidates), reason=reason, session_title=title),
            cancel=cancel,
            timeout=max(wait, _MIN_APPROVAL_TIMEOUT_SECONDS),
            session_id=identity,
            scopes=(SCOPE_ONCE,),
        )
        if resolution.cancelled:
            return MCPToolResult(_CANCELLED, is_error=True)
        if resolution.timed_out:
            return MCPToolResult(_TIMED_OUT, is_error=True)
        if not resolution.approved:
            return MCPToolResult(_DECLINED, is_error=True)

        selected = _selected_entries(candidates, resolution.data)
        for entry in candidates:
            if entry not in selected:
                skipped.append({"scope": entry.scope, "content": entry.content, "reason": "not selected by the user"})
        return self._save(selected, skipped, cancel, note=_NEXT_TURN,
                          empty_note="The user saved none of the proposed entries.")

    def _save(
        self,
        entries: Sequence[MemoryEntry],
        skipped: list[JsonObject],
        cancel: threading.Event,
        *,
        note: str,
        empty_note: str,
    ) -> MCPToolResult:
        saved = self._memory.add(entries, cancel) if entries else ()
        payload: JsonObject = {
            "saved": [{"id": entry.id, "scope": entry.scope, "content": entry.content} for entry in saved],
            "skipped": skipped,
            "note": note if saved else empty_note,
        }
        return MCPToolResult(_dumps(payload))


def _selected_entries(candidates: Sequence[MemoryEntry], data: str) -> tuple[MemoryEntry, ...]:
    """``resolution.data`` 是 UI 回传的勾选 id 列表 (JSON); 空串按全部勾选处理。"""
    if not data.strip():
        return tuple(candidates)
    try:
        raw = json.loads(data)
    except ValueError:
        return tuple(candidates)
    if not isinstance(raw, list):
        return tuple(candidates)
    wanted = {str(item) for item in raw}
    return tuple(entry for entry in candidates if entry.id in wanted)


def _dumps(payload: JsonObject) -> str:
    return json.dumps(payload, ensure_ascii=False)


__all__ = [
    "DEFAULT_APPROVAL_TIMEOUT_SECONDS",
    "PROPOSE_MEMORY_TOOL",
    "MemoryProposalDetails",
    "MemoryTools",
]
