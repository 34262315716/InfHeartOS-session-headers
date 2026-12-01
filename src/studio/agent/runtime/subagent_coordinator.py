"""Subagent 会话创建、等待与完成状态管理。

Subagent 复用普通 Session 和 agent loop；本模块维护父子关系、运行状态，
以及 spawn 深度上限(默认 flat: 仅主会话可委派)。不对并发或 MCP / Blender
操作增加额外锁。
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from .activity_records import begin_activity_run
from ..messages import build_user_message
from ..queued_messages import is_pending_steer
from ..sessions import Session
from ..sessions.index import indexed_flag
from ..transcript import ErrorBlock, SubagentBlock, TextBlock

try:
    from ....logger import logger
except (ImportError, ValueError):  # Allow isolated loading in tests/tools.
    logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .service import AgentService


_FINAL_STATUSES = frozenset(
    {"completed", "incomplete", "interrupted", "error", "cancelled"}
)
_RESULT_PREVIEW_CHARS = 400
_INTERRUPTED_ERROR = "Subagent was interrupted because Blender or the add-on exited."
_STEERED_NOTE = ("The subagent is still running; it takes these instructions as guidance at its next step. "
                 "Wait for it as usual.")
# Guidance that reached a subagent after its last step; the delegating agent may send it again.
_UNAPPLIED_GUIDANCE = "[Guidance that arrived after this subagent finished was not applied: {guidance}]"


def waiting_message(session: Session) -> bool:
    """A message the session's run takes at its next step is waiting; waits end early for it."""
    with session.transcript.lock:
        return any(is_pending_steer(entry) and not entry.get("delivery_error")
                   for entry in session.queued_messages)


@dataclass(frozen=True)
class SubagentResult:
    agent_id: str
    task_name: str
    agent_name: str
    status: str
    result: str
    error: str

    def to_dict(self) -> dict:
        return asdict(self)


def extract_final_assistant_text(session: Session) -> str:
    """提取当前回合最后一条 assistant 消息中的可见文本。"""
    with session.transcript.lock:
        for message in reversed(session.transcript.messages):
            if message.role == "user":
                return ""
            if message.role != "assistant":
                continue
            return "".join(
                block.text for block in message.blocks if isinstance(block, TextBlock)
            ).strip()
    return ""


def extract_terminal_error(session: Session) -> str:
    """返回当前回合最后一条 assistant 消息中的终止错误。"""
    with session.transcript.lock:
        for message in reversed(session.transcript.messages):
            if message.role == "user":
                return ""
            if message.role != "assistant":
                continue
            errors = [
                block.message for block in message.blocks if isinstance(block, ErrorBlock)
            ]
            return "\n".join(error for error in errors if error).strip()
    return ""


class SubagentCoordinator:
    def __init__(self, service: "AgentService"):
        self._service = service
        self._condition = threading.Condition()

    def spawn(
        self,
        parent_session: Session,
        prompt: str,
        task_name: str = "",
        agent_name: str = "default",
        model_key: str = "",
        agent_system_prompt: str = "",
    ) -> Session:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Subagent prompt cannot be empty")

        max_depth = self._service.config.max_spawn_depth
        parent_depth = max(0, int(getattr(parent_session, "spawn_depth", 0)))
        if parent_depth >= max_depth:
            raise ValueError(
                f"Subagent depth limit reached ({max_depth}). "
                "Complete the task directly instead of spawning another subagent."
            )

        display_name = " ".join((task_name or prompt).split())
        if len(display_name) > 48:
            display_name = display_name[:48] + "…"
        root_session_id = parent_session.root_session_id or parent_session.id
        child = Session(
            title=display_name,
            model_key=(
                model_key
                or parent_session.model_key
                or self._service.config.default_model_key
            ),
            kind="subagent",
            parent_session_id=parent_session.id,
            root_session_id=root_session_id,
            agent_name=agent_name or "default",
            agent_system_prompt=agent_system_prompt,
            task_name=task_name.strip() or display_name,
            spawn_depth=parent_depth + 1,
            interaction_mode=parent_session.interaction_mode,
            permission_mode=parent_session.permission_mode,
            reply_language=parent_session.reply_language,
        )
        with parent_session.transcript.lock:
            child.search_account = parent_session.search_account
            child.reply_interface_locale = parent_session.reply_interface_locale
            child.project_id = parent_session.project_id
            child.project_path = parent_session.project_path
            child.reasoning_by_model = dict(parent_session.reasoning_by_model)
            from ...core.source_locations import merge_source_locations
            origins = merge_source_locations(getattr(parent_session, "run_source_locations", ()) or
                                             getattr(parent_session, "source_locations", ()))
            child.source_locations = [dict(value, session_id=child.id) for value in origins]
            child.run_source_locations = merge_source_locations(child.source_locations)
        child.run_status = "running"
        child.started_at = time.time()
        child.begin_source_run()
        begin_activity_run(child)
        child.mark_updated()

        message = child.transcript.add_message("user")
        with child.transcript.lock:
            message.blocks.append(TextBlock(text=prompt))
            child.api_messages.append(build_user_message(prompt))
        child.transcript.touch()

        self._service._register_session(child)
        self._append_parent_block(parent_session, child)
        self._service.store.save(parent_session)
        self._service.store.save(child)
        logger.info(
            "Subagent started: id=%s parent=%s root=%s agent=%s model=%s task=%s",
            child.id,
            child.parent_session_id,
            child.root_session_id,
            child.agent_name,
            child.model_key,
            child.task_name,
        )
        cancel = threading.Event()
        try:
            self._service._start_session_turn(
                child,
                cancel,
                thread_name=f"subagent-{child.id[:8]}",
            )
        except Exception as exc:
            self.complete(child, cancel, error=f"{type(exc).__name__}: {exc}")
            raise
        self._stop_if_owner_stopped(parent_session, child)

        with self._condition:
            self._condition.notify_all()
        return child

    def _stop_if_owner_stopped(self, owner: Session, child: Session) -> None:
        # ``AgentService.stop`` signals the owner before listing its subagents.
        # Checking after the child's run is registered closes the gap between
        # the two, so a subagent started by a stopping tool call still stops.
        if self._service.run_stopped(owner.id):
            self._service.stop(child.id)

    def begin_run(self, session: Session) -> None:
        """将已有 subagent 切回 running，用于 follow-up 回合。"""
        if session.kind != "subagent":
            return
        with self._condition:
            with session.transcript.lock:
                session.run_status = "running"
                session.final_result = ""
                session.run_error = ""
                session.started_at = time.time()
                session.finished_at = None
                session.begin_source_run()
                begin_activity_run(session)
                session.mark_updated()
                session.transcript.version += 1
            self._service.store.save(session)
            self._sync_parent_block(session)
        logger.info(
            "Subagent resumed: id=%s parent=%s root=%s agent=%s model=%s task=%s",
            session.id,
            session.parent_session_id,
            session.root_session_id,
            session.agent_name,
            session.model_key,
            session.task_name,
        )

    def wait(
        self,
        requester: Session,
        agent_ids: list[str],
        timeout: float | None,
        cancel: threading.Event,
    ) -> tuple[list[SubagentResult], bool, bool, bool]:
        """等待所有目标结束，返回(results, timed_out, cancelled, interrupted)。

        ``interrupted``: a message for the requester arrived (see waiting_message),
        so the wait ended early; the subagents keep running.
        """
        unique_ids = list(dict.fromkeys(str(agent_id).strip() for agent_id in agent_ids))
        unique_ids = [agent_id for agent_id in unique_ids if agent_id]
        if not unique_ids:
            raise ValueError("agent_ids must contain at least one agent ID")

        targets: list[Session] = []
        for agent_id in unique_ids:
            target = self._service.get_session(agent_id)
            if target is None or target.kind != "subagent":
                raise ValueError(f"Unknown subagent: {agent_id}")
            if not self._is_descendant(requester.id, target):
                raise ValueError(
                    f"Subagent {agent_id} is not a descendant of session {requester.id}"
                )
            targets.append(target)

        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        timed_out = False
        cancelled = False
        interrupted = False
        with self._condition:
            while any(target.run_status not in _FINAL_STATUSES for target in targets):
                if cancel.is_set():
                    cancelled = True
                    break
                if waiting_message(requester):
                    interrupted = True
                    break
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        break
                    self._condition.wait(timeout=min(remaining, 0.25))
                else:
                    self._condition.wait(timeout=0.25)
            results = [self._result_from_session(target) for target in targets]
            for target in targets:
                if target.run_status in _FINAL_STATUSES:
                    self.mark_reported(target)
        return results, timed_out, cancelled, interrupted

    def unreported_ids(self, requester: Session) -> list[str]:
        """Direct subagents of ``requester`` still running, or finished with a result it has not read.

        A run that paused for a question leaves its subagents working; the run
        that continues after the answer waits for them through these IDs.
        """
        with self._condition:
            with requester.transcript.lock:
                unread = {str(event.get("agent_id") or "") for event in requester.pending_subagent_events}
            return [session.id for session in self._service.list_subagents(requester.id)
                    if session.run_status not in _FINAL_STATUSES or session.id in unread]

    def list(
        self,
        requester: Session,
        *,
        recursive: bool = False,
    ) -> list[dict]:
        sessions = self._service.list_subagents(requester.id, recursive=recursive)
        snapshots: list[dict] = []
        for session in sessions:
            with session.transcript.lock:
                snapshots.append(
                    {
                        "agent_id": session.id,
                        "parent_session_id": session.parent_session_id,
                        "task_name": session.task_name,
                        "agent_name": session.agent_name,
                        "model": session.model_key,
                        "status": session.run_status,
                        "started_at": session.started_at,
                        "finished_at": session.finished_at,
                        "result_preview": session.final_result[:_RESULT_PREVIEW_CHARS],
                        "error": session.run_error[:_RESULT_PREVIEW_CHARS],
                    }
                )
        return snapshots

    def send(
        self,
        requester: Session,
        agent_id: str,
        prompt: str,
    ) -> dict:
        target = self._resolve_descendant(requester, agent_id)
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Subagent prompt cannot be empty")
        with self._condition:
            # A running subagent takes the instructions at its next step; its run does
            # not end in between, because completion settles under the same condition.
            if self._service.is_running(target.id) or target.run_status == "running":
                self._service.steer_subagent(target, prompt)
                return {
                    "agent_id": target.id,
                    "task_name": target.task_name,
                    "status": "steered",
                    "note": _STEERED_NOTE,
                }
        # follow-up 前同步父会话的交互模式与权限档位, 保证子 agent 的工具
        # 白名单一致且不会比父会话更宽松。
        if (
            target.interaction_mode != requester.interaction_mode
            or target.permission_mode != requester.permission_mode
        ):
            with target.transcript.lock:
                target.interaction_mode = requester.interaction_mode
                target.permission_mode = requester.permission_mode
                target.transcript.version += 1
        if not self._service.send(target.id, prompt):
            raise RuntimeError(f"Unable to start subagent {target.id}")
        self._stop_if_owner_stopped(requester, target)
        return {
            "agent_id": target.id,
            "task_name": target.task_name,
            "status": target.run_status,
        }

    def get_descendant(self, requester: Session, agent_id: str) -> Session:
        return self._resolve_descendant(requester, agent_id)

    def cancel(
        self,
        agent_id: str,
        *,
        requester: Session | None = None,
    ) -> bool:
        """请求取消一个 subagent 及它委派出去的后代 (停止按所有权传播)。

        返回是否有运行收到了停止信号; 自身已结束但后代仍在运行时也会停止后代。
        """
        if requester is None:
            target = self._service.get_session(str(agent_id).strip())
        else:
            target = self._resolve_descendant(requester, agent_id)
        if target is None or target.kind != "subagent":
            return False
        return self._service.stop(target.id)

    def complete(
        self,
        session: Session,
        cancel: threading.Event,
        *,
        error: str = "",
    ) -> None:
        if session.kind != "subagent":
            return

        final_text = extract_final_assistant_text(session)
        terminal_error = error.strip() or extract_terminal_error(session)
        if cancel.is_set() and getattr(self._service, "_shutdown_done", False):
            status = "interrupted"
            terminal_error = terminal_error or _INTERRUPTED_ERROR
            block_status = "error"
            block_result = terminal_error
            with session.transcript.lock:
                if (
                    not session.transcript.messages
                    or session.transcript.messages[-1].role != "assistant"
                ):
                    message = session.transcript.add_message("assistant")
                else:
                    message = session.transcript.messages[-1]
                if not any(
                    isinstance(block, ErrorBlock)
                    and block.message == terminal_error
                    for block in message.blocks
                ):
                    message.blocks.append(ErrorBlock(message=terminal_error))
                    session.transcript.version += 1
        elif cancel.is_set():
            status = "cancelled"
            block_status = "cancelled"
            block_result = "Cancelled by user"
        elif terminal_error:
            status = "error"
            block_status = "error"
            block_result = terminal_error
        elif (checkpoint := session.paused_round_checkpoint()) is not None:
            status = "incomplete"
            terminal_error = {
                "service_busy": ("Paused because the model service stayed busy before finishing. "
                                 "Continue it with send_subagent once the service is available."),
                "no_progress": (f"Paused because its last {checkpoint.rounds} tool rounds made no visible "
                                "progress. Continue it with send_subagent and different guidance if the "
                                "work is still needed."),
                "balance": ("Paused because the account balance ran out. Continue it with send_subagent "
                            "after the user tops up."),
                "auth": ("Paused because the model service rejected the credentials. Continue it with "
                         "send_subagent after the user logs in or updates the key."),
                "token_limit": ("Paused because the task used the user's token limit. Stop and tell the user; "
                                "do not continue it with send_subagent until the user allows more."),
            }.get(checkpoint.reason, f"Paused at its checkpoint after {checkpoint.rounds} tool rounds before "
                                     "finishing. Continue it with send_subagent if the work is still needed.")
            block_status = "error"
            block_result = terminal_error
        elif session.unfinished_todos():
            status = "incomplete"
            block_status = "error"
            block_result = "Subagent turn ended before the task list was completed"
        else:
            status = "completed"
            block_status = "error"
            block_result = "Subagent turn ended before this operation completed"

        session.finalize_open_blocks(block_status, block_result)

        with self._condition:
            with session.transcript.lock:
                # Guidance sent after the run's last step is returned rather than lost.
                unapplied = [str(entry.get("text", "")).strip() for entry in session.queued_messages
                             if is_pending_steer(entry)]
                if unapplied:
                    session.queued_messages = [entry for entry in session.queued_messages
                                               if not is_pending_steer(entry)]
                    final_text = (final_text + "\n\n" + _UNAPPLIED_GUIDANCE.format(
                        guidance=" / ".join(unapplied)[:2000])).strip()
                session.run_status = status
                session.final_result = final_text
                session.run_error = terminal_error
                session.finished_at = time.time()
                session.finish_source_run()
                session.mark_updated()
                session.transcript.version += 1
            self._service.store.save(session)
            record_result = getattr(self._service, "_record_activity_result", None)
            if callable(record_result):
                record_result(session)
            self._sync_parent_block(session, queue_event=True)
            self._condition.notify_all()
        error_type = terminal_error.split(":", 1)[0] if terminal_error else ""
        logger.info(
            "Subagent finished: id=%s parent=%s root=%s agent=%s model=%s "
            "task=%s status=%s result_chars=%d error_type=%s",
            session.id,
            session.parent_session_id,
            session.root_session_id,
            session.agent_name,
            session.model_key,
            session.task_name,
            status,
            len(final_text),
            error_type,
        )

    def mark_reported(self, session: Session) -> None:
        """移除已经通过 wait 返回给 Agent 的完成事件，避免下回合重复注入。"""
        parent = self._service.get_session(session.parent_session_id)
        if parent is None:
            return
        changed = False
        with parent.transcript.lock:
            remaining = [
                event
                for event in parent.pending_subagent_events
                if str(event.get("agent_id") or "") != session.id
            ]
            if len(remaining) != len(parent.pending_subagent_events):
                parent.pending_subagent_events = remaining
                parent.mark_updated()
                parent.transcript.version += 1
                changed = True
        if changed:
            self._service.store.save(parent)

    def refresh_parent(self, session: Session) -> None:
        """会话角色等展示身份变化后刷新父会话中的任务卡。"""
        if session.kind == "subagent":
            self._sync_parent_block(session)

    def recover_interrupted(self) -> None:
        """把磁盘上遗留的 running subagent 恢复为 error。"""
        subagents = [
            session
            for session in self._service._all_sessions()
            if session.kind == "subagent"
            and (indexed_flag(session, "needs_recovery")
                 or indexed_flag(session, "legacy_parent_repair", False))
        ]
        for session in subagents:
            parent = self._service.get_session(session.parent_session_id)
            if parent is not None and self._append_parent_block(parent, session):
                self._service.store.save(parent)
            if session.run_status != "running":
                continue
            # Its open calls learn from the journal whether they ran before the exit.
            self._service._reconcile_interrupted_calls(session)
            session.finalize_open_blocks("error", _INTERRUPTED_ERROR)
            message = session.transcript.add_message("assistant")
            with session.transcript.lock:
                message.blocks.append(ErrorBlock(message=_INTERRUPTED_ERROR))
            session.transcript.touch()
            self.complete(
                session,
                threading.Event(),
                error=_INTERRUPTED_ERROR,
            )

    def _is_descendant(self, ancestor_id: str, target: Session) -> bool:
        current = target
        visited: set[str] = set()
        while current.parent_session_id:
            if current.parent_session_id == ancestor_id:
                return True
            if current.parent_session_id in visited:
                return False
            visited.add(current.parent_session_id)
            parent = self._service.get_session(current.parent_session_id)
            if parent is None:
                return False
            current = parent
        return False

    def _resolve_descendant(self, requester: Session, agent_id: str) -> Session:
        target = self._service.get_session(str(agent_id).strip())
        if target is None or target.kind != "subagent":
            raise ValueError(f"Unknown subagent: {agent_id}")
        if not self._is_descendant(requester.id, target):
            raise ValueError(
                f"Subagent {target.id} is not a descendant of session {requester.id}"
            )
        return target

    @staticmethod
    def _append_parent_block(parent: Session, child: Session) -> bool:
        with parent.transcript.lock:
            if any(
                isinstance(block, SubagentBlock) and block.agent_id == child.id
                for message in parent.transcript.messages
                for block in message.blocks
            ):
                return False
            if (
                not parent.transcript.messages
                or parent.transcript.messages[-1].role != "assistant"
            ):
                message = parent.transcript.add_message("assistant")
            else:
                message = parent.transcript.messages[-1]
            message.blocks.append(
                SubagentBlock(
                    agent_id=child.id,
                    task_name=child.task_name,
                    agent_name=child.agent_name,
                    status=child.run_status,
                    result_preview=(
                        child.final_result or child.run_error
                    )[:_RESULT_PREVIEW_CHARS],
                    started_at=child.started_at or time.time(),
                    finished_at=child.finished_at,
                )
            )
            parent.mark_updated()
            parent.transcript.version += 1
        return True

    def _sync_parent_block(
        self,
        child: Session,
        *,
        queue_event: bool = False,
    ) -> None:
        parent = self._service.get_session(child.parent_session_id)
        if parent is None:
            return
        child.usage.mirror_to(parent.usage, child.id)
        with child.transcript.lock:
            status = child.run_status
            result = child.final_result
            error = child.run_error
            started_at = child.started_at
            finished_at = child.finished_at
            event = {
                "agent_id": child.id,
                "task_name": child.task_name,
                "agent_name": child.agent_name,
                "status": status,
                "result": result,
                "error": error,
                "finished_at": finished_at,
            }
        with parent.transcript.lock:
            for message in parent.transcript.messages:
                for block in message.blocks:
                    if isinstance(block, SubagentBlock) and block.agent_id == child.id:
                        block.agent_name = child.agent_name
                        block.status = status
                        block.result_preview = (result or error)[:_RESULT_PREVIEW_CHARS]
                        block.started_at = started_at or block.started_at
                        block.finished_at = finished_at
            if queue_event:
                parent.pending_subagent_events = [
                    pending
                    for pending in parent.pending_subagent_events
                    if str(pending.get("agent_id") or "") != child.id
                ]
                parent.pending_subagent_events.append(event)
            parent.mark_updated()
            parent.transcript.version += 1
        self._service.store.save(parent)

    @staticmethod
    def _result_from_session(session: Session) -> SubagentResult:
        with session.transcript.lock:
            return SubagentResult(
                agent_id=session.id,
                task_name=session.task_name,
                agent_name=session.agent_name,
                status=session.run_status,
                result=session.final_result,
                error=session.run_error,
            )


__all__ = [
    "SubagentCoordinator",
    "SubagentResult",
    "extract_final_assistant_text",
    "extract_terminal_error",
]
