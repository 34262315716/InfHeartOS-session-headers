"""AgentService: agent 子系统的全局单例入口。

持有配置 / MCP 管理器 / 会话集合 / 每会话工作线程。
UI(每个 3D 视口一个 AIStudio 实例)只保存"当前查看的会话 id",
切换会话不影响任何工作线程的运行状态。
"""

from __future__ import annotations

import atexit
from copy import deepcopy
import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, Protocol, cast

from . import agent_loop, appearance_check
from .squad_runtime import CHECKPOINT_CONTINUE_KEY, SquadRuntime
from .squad_state import project_squad_state
from .activity_records import (
    RunActivityRecords,
    RunActivityResult,
    activity_run_id,
    begin_activity_run,
    card_output_asset,
    capture_activity_result,
)
from .subagent_coordinator import (
    SubagentCoordinator,
    extract_final_assistant_text,
    extract_terminal_error,
)
from ..visibility.crew import CREW
from ..visibility.demo import DEMO, MAX_HEROES as DEMO_MAX_HEROES, SPEEDS as DEMO_SPEEDS
from .. import new_chat_settings
from ..visibility.journal import JOURNAL
from ..visibility.presence import PRESENCE
from ..language import REPLY_LANGUAGES
from ..coding_approval import CodingApprovalManager
from ..config import ENABLE_ATTACHMENTS, OFFICIAL_PROVIDER_NAME, AgentConfig
from ...model_services.config import get_shared_config, resolve_for_purpose
from ...model_services.requests import model_binding, official_balance
from ..input_budget import InputBudgetResult, validate_model_inputs, validate_conversation_inputs, validate_request_inputs
from ...training import tool_scope as training_scope
from ..attachment_transport import freeze_attachment_uploader
from ..web.official_search import freeze_search_account
from ..attachment_inputs import PendingAttachment, normalize_attachment_inputs, expanded_attachment_inputs
from ..attachment_references import AttachmentReferenceError, prepare_attachment_references
from ..queued_messages import (queued_message_has_content, queued_message_model_text,
                               queued_message_sources_available, restore_queued_message)
from ..user_messages import prepare_user_message, set_user_message_model_text, user_message_api
from ..terminal_errors import retain_error_detail, same_terminal_error
from ..outcomes import pending_outcome_tasks, publish_output_assets
from ..roles.stage_evidence import stage_artifacts
from ...core.source_locations import merge_source_locations
from ...inbox.milestones import capture_owner
from ..llm import cancel_active_stream
from ..messages import (
    SUBAGENT_EVENT_OBSERVATION,
    project_messages_for_model,
)
from ..mcp import (
    Doctor,
    MCPManager,
    MCPRuntime,
    MCPRuntimeError,
    RuntimeInstaller,
    ToolState,
    blender_locale_hint,
)
from ...permissions import PERMISSION_MODES
from ..memory import AgentMemory
from ..memory.tools import MemoryTools
from ..scene_context import capture_scene_snapshot, render_scene_prompt
from ..sessions import Session, SessionStore
from ..sessions.session import GUIDE_OUTCOME_LIMIT
from ..sessions.index import indexed_flag, indexed_text, history_visible, is_loaded, update_project_path
from ..sessions.history_query import HistoryProject, project_options, query_sessions
from ..sessions.ownership import execution_error as project_execution_error
from ..sessions.continuation import build_continuation, can_continue, find_continuation
from .. import project_context, project_handoff, run_timeline
from ..skills import (
    SkillRegistry,
    SkillTools,
    parse_explicit_skill_invocation,
)
from .. import tools as _agent_tools
from ..roles import (
    RoleJobRunner,
    RoleSystem,
    StageResult,
)
from ..roles.models import RoleAssignment, RoleDefinition, StageRequirement, TaskJob
from ..roles.localization import active_locale as role_content_locale
from ..roles.presentation import hero_presentation, hero_voice_prompt
from ..tools import (
    AgentToolRouter,
    BlenderDevTools,
    BlenderSceneTools,
    ComputerTools,
    FileTools,
    GenerationTools,
    ShellTools,
    SubagentTools,
    TodoTools,
)
from ..tools.todo_tools import render_run_resume_message
from ..tools.demo_tools import DemoTools
from ..tools.guide_tools import GuideTools, guide_result_note
from ..tools.plan_tools import PlanTools, render_plan_result
from ..tools.question_tools import (
    QuestionTools,
    QuestionValidationError,
    normalize_question_answers,
    render_question_result,
)
from ..tools.workspace import (
    WorkspaceContext,
    bind_workspace,
    unbind_workspace,
    workspace_for_session,
)
from ..transcript import (
    CheckpointBlock,
    ErrorBlock,
    Message,
    PlanBlock,
    QuestionBlock,
    TextBlock,
    ToolCallBlock,
)
from ..workspace_bind import WorkspaceBindGate
from ..call_journal import DONE, LOST, NOT_RUN, UNKNOWN, file_session, journal_for, reconcile
from ..token_budget import budget_for, bound as bound_token_budget

if TYPE_CHECKING:
    from ..config import ModelOption

try:
    from ....logger import logger
except (ImportError, ValueError):  # Allow isolated loading in tests/tools.
    logger = logging.getLogger(__name__)

# Content authoring is an optional extension point for lightweight lifecycle
# test harnesses; the real add-on exports it from ``agent.tools``.
try:
    AgentContentTools = _agent_tools.AgentContentTools
except AttributeError:
    # Lightweight lifecycle harnesses may load AgentService with a reduced
    # tools package; the production package exports these providers.
    AgentContentTools = None
try:
    NotificationTools = _agent_tools.NotificationTools
except AttributeError:
    NotificationTools = None
try:
    AttachmentTools = _agent_tools.AttachmentTools
except AttributeError:
    AttachmentTools = None
try:
    WebTools = _agent_tools.WebTools
except AttributeError:
    WebTools = None
try:
    MCPResourceTools = _agent_tools.MCPResourceTools
except AttributeError:
    MCPResourceTools = None
try:
    from ..memory.blend_store import write_project_memory
except ImportError:  # bpy 不可用 (无 Blender 的测试脚手架): 项目级记忆只读
    write_project_memory = None


class _SessionIdentity(Protocol):
    id: str
    root_session_id: str


_QUEUED_MESSAGE_LIMIT = 10
# 工作线程等待主线程采集场景状态头的上限; 超时则本 run 不带场景头。
_SCENE_SNAPSHOT_TIMEOUT_SECONDS = 2.0
_CHAT_INTERRUPTED_ERROR = (
    "This Agent run was interrupted because Blender or the add-on exited. It continues by itself "
    "when this file is open in Studio again; its unfinished task list was preserved."
)
# What the model reads for a call an exit left open, by call_journal.reconcile outcome.
_RECOVERED_CALL_RESULTS = {
    NOT_RUN: "Blender exited before this call started, so it did not run. Run it again if it is still needed.",
    UNKNOWN: ("Blender exited while this call was running, so whether it changed the scene is unknown. "
              "Inspect the scene before repeating it."),
    DONE: "{result}\n[This call finished before Blender exited.]",
    LOST: ("The file was reopened from a save made before this call, so any change it made is probably missing "
           "now. Inspect the scene and redo it if needed. Its result was: {result}"),
}
# Result of a call still open when another file was opened; the run pauses there.
_FILE_SWITCH_RESULT = "The task paused because another file was opened before this call finished."
# Automatic continuations allowed without a user message in between, per reason
# (see Session.auto_continue_reason). One for an interruption, so a run that
# keeps crashing Blender is not restarted again and again; switching files back
# and forth is the user's doing.
_AUTO_CONTINUE_LIMITS = {"interrupted": 1, "file_switch": 5, "balance": 4, "auth": 3, "service_busy": 4}
# Reasons whose blocker is gone once the chat's file is open again.
_REOPEN_REASONS = frozenset({"interrupted", "file_switch"})
# An interruption older than this waits for the user instead.
_INTERRUPTED_RESUME_WINDOW_SECONDS = 12 * 3600.0
# A pause on a quota the add-on cannot observe, or on a busy service, is retried this often.
_QUOTA_RETRY_SECONDS = 30 * 60.0
_SERVICE_BUSY_RETRY_SECONDS = 10 * 60.0

@dataclass(frozen=True)
class SessionDeletePreview:
    session_id: str
    title: str
    session_ids: tuple[str, ...]
    session_count: int
    subagent_count: int
    message_count: int
    cache_bytes: int
    running_session_ids: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        return (
            self.message_count == 0
            and self.subagent_count == 0
            and self.cache_bytes == 0
        )


@dataclass(frozen=True)
class SessionDeleteResult:
    deleted_ids: tuple[str, ...]
    cache_directories: tuple[str, ...]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScheduledDeliveryResult:
    """Result of accepting a scheduled message into an ordinary chat."""

    status: Literal[
        "delivered",
        "queued",
        "missing_session",
        "queue_full",
        "failed",
    ]
    session_id: str = ""
    error: str = ""


@dataclass(frozen=True)
class RunFinishedEvent:
    """一次顶层聊天回合终结的只读快照, 供 UI 层监听 (视口通知等)。"""

    session_id: str
    title: str
    status: str
    error: str
    final_text: str
    origin_label: str
    job_id: str
    run_id: str = ""
    message_id: str = ""


@dataclass(frozen=True)
class RunWaitingEvent:
    """一次顶层聊天回合转入持久暂停的只读快照, 供 UI 层监听 (提示音等)。"""

    session_id: str
    title: str
    job_id: str


# UI 层在插件注册时挂接; 回调发生在 worker 线程, 实现方必须线程安全且
# 自行捕获异常 (本模块保持无 UI 依赖, 不为监听器兜底)。
run_finished_listeners: list[Callable[[RunFinishedEvent], None]] = []
run_waiting_listeners: list[Callable[[RunWaitingEvent], None]] = []


class AgentService(SquadRuntime):
    _instance: "AgentService | None" = None
    _instance_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "AgentService":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
                atexit.register(cls._instance.shutdown)
            return cls._instance

    @classmethod
    def instance_if_created(cls) -> "AgentService | None":
        """Return the live service without triggering lazy creation."""
        with cls._instance_lock:
            return cls._instance

    @classmethod
    def shutdown_instance(cls) -> None:
        """插件卸载时调用: 有实例才停, 不触发惰性创建。"""
        with cls._instance_lock:
            instance, cls._instance = cls._instance, None
        if instance is not None:
            instance.shutdown()

    @classmethod
    def reload_model_config_if_created(cls) -> None:
        """Apply provider edits to a running Agent without creating the service."""

        with cls._instance_lock:
            instance = cls._instance
        if instance is not None:
            instance.config.reload()

    def __init__(self) -> None:
        self._shutdown_done = False
        # Created empty even when persisted conversations are restored below.
        self._activity_records = RunActivityRecords()
        self.config = get_shared_config()
        self.skills = SkillRegistry(self.config)
        self.role_system = RoleSystem(self.config.data_dir)
        self.mcp = MCPManager()
        self.runtime_installer: RuntimeInstaller | None = None
        self.mcp_doctor = Doctor(self.config.mcp_server_configs, lambda: self.mcp.runtime)
        self._configure_mcp()
        self.mcp.ensure_started_async()

        self.store = SessionStore(self.config.sessions_dir)
        self._sessions_lock = threading.Lock()
        self._continuation_lock = threading.Lock()
        # Scene changes of runs and file saves, to resume without repeating a change (see call_journal).
        self.calls = journal_for(self.config.data_dir)
        # Model tokens of each task, against the user's task token limit (see token_budget).
        self.tokens = budget_for(self.config.data_dir)
        # Chats continue_ready_tasks looks at; seeded from the index on its first look.
        self._auto_continue_lock = threading.Lock()
        self._auto_continue_candidates: set[str] | None = None
        # The official balance seen at each balance pause, by checkpoint uid; a rise means an exchange.
        self._balance_baselines: dict[int, Decimal | None] = {}
        self._sessions: dict[str, Session] = {}
        self._order: list[str] = []  # 新会话在前
        self._deleting_ids: set[str] = set()
        self._session_revision = 0
        self._session_ids_cache_revision = -1
        self._session_ids_cache: frozenset[str] = frozenset()
        self._active_project_session = ""
        self._active_project_epoch = -1
        for session in self.store.load_indexed():
            self._sessions[session.id] = session
            self._order.append(session.id)
            self._restore_workspace_binding(session)

        self._runs_lock = threading.Lock()
        self._cancels: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._suggestion_requests = None
        self._outcomes_lock = threading.Lock()
        self._outcomes_pending: dict[tuple[str, str], Session] = {}
        self._outcomes_stop = threading.Event()
        self._outcomes_thread: threading.Thread | None = None
        self.subagents = SubagentCoordinator(self)
        self.role_runner = RoleJobRunner(
            self.role_system,
            self._execute_role_stage,
        )
        coding_approval = CodingApprovalManager.get_instance()
        self.workspace_bind_gate = WorkspaceBindGate(
            self._resolve_workspace,
            self.bind_session_workspace,
        )
        self._generation_outcome_tools = GenerationTools(
            config=self.config, outcome_callback=self._track_generation_outcome,
        )
        self.memory = AgentMemory(
            self.config,
            workspace_root_for=self._workspace_root_for,
            project_writer=write_project_memory,
        )
        self.tools = AgentToolRouter(
            self.mcp,
            SkillTools(self.skills),
            SubagentTools(self.subagents, self.config),
            TodoTools(),
            self._generation_outcome_tools,
            notifications=(NotificationTools() if NotificationTools is not None else None),
            project_error=lambda session: project_execution_error(session, self.get_session),
            questions=QuestionTools(),
            plans=PlanTools(),
            files=FileTools(self._resolve_workspace, coding_approval.approve),
            shell=ShellTools(self._resolve_workspace, coding_approval.approve),
            blender_dev=BlenderDevTools(
                self._resolve_workspace,
                coding_approval.approve,
            ),
            blender_scene=(
                BlenderSceneTools(self._resolve_workspace, coding_approval.approve)
                if self.config.blender_tools_enabled()
                else None
            ),
            computer=ComputerTools(coding_approval.approve),
            coding_approval=coding_approval,
            workspace_gate=self.workspace_bind_gate,
            content_authoring=(
                AgentContentTools(self.role_system, self.skills)
                if AgentContentTools is not None
                else None
            ),
            attachments=(AttachmentTools() if AttachmentTools is not None else None),
            web=(
                WebTools(self.config, coding_approval.approve)
                if WebTools is not None
                else None
            ),
            memory=MemoryTools(self.memory),
            mcp_resources=(MCPResourceTools(self.mcp) if MCPResourceTools is not None else None),
            guide=GuideTools(),
            demo=DemoTools(),
        )
        self._recover_interrupted_chats()
        self.subagents.recover_interrupted()
        for session in self._all_sessions():
            if not indexed_flag(session, "pending_outcomes"):
                continue
            for task_id in pending_outcome_tasks(session):
                self._track_generation_outcome(session, task_id, [{"status": "unknown"}])
        from ..component_readiness import ComponentReadinessService
        from ....utils.computer_use_deps import get_cua_component_manager

        self.component_readiness = ComponentReadinessService(self, get_cua_component_manager())
        self.component_readiness.refresh()
        project_context.path_saved_listeners.append(self.remember_project_path)
        project_context.file_load_listeners.append(self.pause_for_file_switch)
        _epoch, project_id, path = project_context.snapshot()
        self.remember_project_path(project_id, path)

    def _track_generation_outcome(self, session, task_id, assets):
        """Track only tasks actually returned to this session by local tools."""
        if not task_id or self._shutdown_done or self.get_session(session.id) is not session:
            return
        key = session.id, task_id
        active = any(asset.get("status") not in {"available", "failed", "cancelled"} for asset in assets)
        with self._outcomes_lock:
            if active:
                self._outcomes_pending[key] = session
            else:
                self._outcomes_pending.pop(key, None)
            if self._outcomes_pending and self._outcomes_thread is None:
                thread = threading.Thread(target=self._refresh_generation_outcomes, daemon=True,
                                          name="InfHeartOS generation outcomes")
                self._outcomes_thread = thread
                thread.start()

    def _refresh_generation_outcomes(self):
        """Resolve local snapshots through GenerationService's existing Timer bridge.

        File validation/hashing and session persistence stay off the draw/main
        thread. No provider polling/submission is performed by this observer.
        """
        retry_after = {}
        while not self._outcomes_stop.wait(.75):
            with self._outcomes_lock:
                if not self._outcomes_pending:
                    self._outcomes_thread = None
                    return
                targets = list(self._outcomes_pending.items())[:8]
                # Fair bounded batches, including when many sessions submit.
                for key, session in targets:
                    self._outcomes_pending.pop(key)
                    self._outcomes_pending[key] = session
            for key, session in targets:
                if self._outcomes_stop.is_set():
                    return
                if self.get_session(session.id) is not session:
                    with self._outcomes_lock:
                        self._outcomes_pending.pop(key, None)
                    continue
                if time.monotonic() < retry_after.get(key, 0):
                    continue
                try:
                    snapshot = self._generation_outcome_tools.service.get_task(key[1])
                    if self._outcomes_stop.is_set() or self.get_session(session.id) is not session:
                        continue
                    result = self._generation_outcome_tools._snapshot_result(session, snapshot)
                    if self._outcomes_stop.is_set() or self.get_session(session.id) is not session:
                        continue
                    with session.transcript.lock:
                        changed = publish_output_assets(session, None, result.output_assets)
                        if session.companion_squad:
                            changed = self._refresh_companion_outcomes(session, key[1], result.output_assets) or changed
                        if getattr(session, "card_action_results", None):
                            changed = self._refresh_card_outcomes(session, key[1], result.output_assets) or changed
                        if changed:
                            session.transcript.touch()
                            session.mark_updated()
                    if changed and not self._outcomes_stop.is_set() and self.get_session(session.id) is session:
                        self.store.save(session)
                except (OSError, RuntimeError, ValueError, KeyError):
                    # A different .blend may be open, or its main-thread queue
                    # may be shutting down. Keep the last truthful state.
                    retry_after[key] = time.monotonic() + 5.0

    # ------------------------------------------------------------------
    # 会话管理
    @property
    def session_revision(self) -> int:
        """Changes whenever a session is registered or removed."""
        return self._session_revision

    def list_sessions(self) -> list[Session]:
        """返回用户聊天会话；subagent 会话不进入顶层会话列表。"""
        with self._sessions_lock:
            return [
                self._sessions[sid]
                for sid in self._order
                if sid in self._sessions and self._sessions[sid].kind == "chat"
                and not self._sessions[sid].archived
                and (sid == self.__dict__.get("_active_project_session")
                     or history_visible(self._sessions[sid]))
            ]

    def _all_sessions(self) -> list[Session]:
        with self._sessions_lock:
            return [self._sessions[sid] for sid in self._order if sid in self._sessions]

    def get_session(self, session_id: str) -> Session | None:
        with self._sessions_lock:
            return self._sessions.get(session_id)

    def project_snapshot(self) -> tuple[int, str, str]:
        return project_context.snapshot()

    def session_for_current_project(self) -> Session:
        """Return the working chat owned by this file, independently of browsing."""
        epoch, project_id, path = project_context.snapshot()
        handoff_id = project_handoff.consume(epoch, project_id, path)
        handoff = self.get_session(handoff_id) if handoff_id else None
        if handoff is not None and handoff.kind == "chat" and handoff.project_id == project_id:
            self.activate_session(handoff.id)
            return handoff
        active = self.get_session(self.__dict__.get("_active_project_session", ""))
        if (self.__dict__.get("_active_project_epoch") == epoch and active is not None
                and active.project_id == project_id and not active.archived):
            return active
        restored = self.get_session(self.store.project_session(project_id))
        if restored is not None and not restored.archived and restored.project_id == project_id:
            self.activate_session(restored.id)
            return restored
        session = self.create_session()
        self.activate_session(session.id)
        return session

    def remember_project_path(self, project_id: str, path: str) -> None:
        """Save As updates source navigation without opening history bodies."""
        if not project_id or not path or self._shutdown_done:
            return
        try:
            self.store.remember_project_path(project_id, path)
        except (OSError, sqlite3.Error):
            logger.exception("Cannot preserve conversation source file path")
            return
        with self._sessions_lock:
            for session in self._sessions.values():
                if session.project_id == project_id:
                    update_project_path(session, path)
            self._session_revision += 1

    def activate_session(self, session_id: str) -> bool:
        """Activate an owned chat; browsing other files never changes recents."""
        session = self.get_session(session_id)
        if session is None or session.kind != "chat":
            return False
        epoch, project_id, _path = project_context.snapshot()
        if session.project_id != project_id:
            return False
        self._active_project_session = session_id
        self._active_project_epoch = epoch
        self.store.remember_project(project_id, session_id)
        return True

    def session_matches_current_project(self, session_id: str) -> bool:
        session = self.get_session(session_id)
        return session is not None and not project_execution_error(session, self.get_session)

    def conversation_execution_error(self, session_id: str) -> str:
        session = self.get_session(session_id)
        if session is None:
            return "Conversation is unavailable"
        return training_scope.model_submission_error(session) or project_execution_error(session, self.get_session)

    def find_current_project_continuation(self, source_id: str) -> Session | None:
        """Query an existing portable continuation without creating or activating it."""
        destination = project_context.snapshot()
        guard = project_context.capture_guard()
        if not guard():
            return None
        with self._sessions_lock:
            source = self._sessions.get(source_id)
            if source is None or source_id in self._deleting_ids or not can_continue(source):
                return None
            sessions = tuple(session for session in self._sessions.values()
                             if session.id not in self._deleting_ids)
            target = find_continuation(source, sessions, destination[1])
        if not guard() or project_context.snapshot() != destination:
            return None
        return target

    def continue_session_in_current_project(self, source_id: str, *,
                                            expected_project: tuple[int, str, str] | None = None, notice: str = "",
                                            reuse_existing: bool = False) -> Session:
        """Create independent context, optionally reusing the current file's copy.

        The default retains the explicit copy action. First-send callers opt in
        to lookup and creation under one lock, so concurrent sends cannot make
        duplicate continuations. Browsing uses the read-only lookup above.
        """
        destination = expected_project or project_context.snapshot()
        guard = project_context.capture_guard()
        with self._continuation_lock:
            if not guard() or project_context.snapshot() != destination:
                raise ValueError("The current file changed. Try continuing the conversation again.")
            source = self.get_session(source_id)
            if source is None or source.kind != "chat":
                raise ValueError("Conversation is unavailable")
            # Scoped training/refinement sessions must not become unrestricted chats.
            if not can_continue(source):
                raise ValueError("Continue this conversation from its original workspace")
            if reuse_existing:
                existing = self.find_current_project_continuation(source_id)
                if existing is not None:
                    if not guard() or project_context.snapshot() != destination:
                        raise ValueError("The current file changed. Try continuing the conversation again.")
                    return existing
                if self.is_running(source_id) or source.run_status == "running":
                    raise ValueError("Wait for the source conversation to finish before continuing it here")
            _epoch, project_id, project_path = destination
            target = build_continuation(source, self.store.directory,
                                        project_id=project_id, project_path=project_path, notice=notice)
            try:
                if not guard() or project_context.snapshot() != destination:
                    raise ValueError("The current file changed. Try continuing the conversation again.")
                self.store.save(target, strict=True)
                if not guard() or project_context.snapshot() != destination:
                    raise ValueError("The current file changed. Try continuing the conversation again.")
                self._register_session(target)
                # Asset copying may run on a worker. Only the UI completion action
                # activates this chat, so intervening browsing keeps its selection.
            except Exception:
                # No half-created chat is shown after a failed asset/history write.
                with self._sessions_lock:
                    self._sessions.pop(target.id, None)
                    if target.id in self._order:
                        self._order.remove(target.id)
                        self._session_revision += 1
                self.store.delete_many((target.id,))
                raise
            return target

    def history_sessions(self, *, scope: str = "current", search: str = "",
                         project_id: str = "", include_archived: bool = False,
                         conversation_type: str = "all") -> list[Session]:
        _epoch, current_project_id, current_path = project_context.snapshot()
        return query_sessions(self._all_sessions(), current_project_id, scope=scope,
                              search=search, project_id=project_id, include_archived=include_archived,
                              current_path=current_path, conversation_type=conversation_type)

    def history_projects(self) -> tuple[HistoryProject, ...]:
        _epoch, project_id, project_path = project_context.snapshot()
        return project_options(self._all_sessions(), project_id, project_path)

    def rename_session(self, session_id: str, title: str) -> bool:
        session = self.get_session(session_id)
        if session is None or not title.strip():
            return False
        session.title = title.strip()[:160]
        session.mark_updated()
        self.store.save(session)
        self._session_revision += 1
        return True

    def pin_session(self, session_id: str, pinned: bool = True) -> bool:
        session = self.get_session(session_id)
        if session is None:
            return False
        session.pinned = bool(pinned)
        self.store.save(session)
        self._session_revision += 1
        return True

    def archive_session(self, session_id: str, archived: bool = True) -> bool:
        session = self.get_session(session_id)
        if session is None or any(self.is_running(item.id) for item in (session, *self.list_subagents(session_id, recursive=True))):
            return False
        session.archived = bool(archived)
        self.store.save(session)
        self._session_revision += 1
        return True

    def save_composer_draft(self, session_id: str, text: str, attachments: list[dict],
                            metadata: dict | None = None) -> bool:
        session = self.get_session(session_id)
        if session is None:
            return False
        # The JSON roundtrip both detaches ownership and rejects live RNA/UI
        # objects before they can enter persistent conversation state.
        draft = json.loads(json.dumps({"text": text, "attachments": attachments,
                                       "metadata": metadata or {}}, ensure_ascii=False))
        with session.transcript.lock:
            if (session.composer_draft == draft
                    and not session.__dict__.get("_composer_draft_save_pending", False)):
                return False
            session.composer_draft = draft
            session.mark_updated()
            # Keep this runtime flag through a failed write. A retry has the
            # same in-memory draft but still needs to reach durable storage.
            session.__dict__["_composer_draft_save_pending"] = True
        self.store.save(session, strict=True)
        with session.transcript.lock:
            if session.composer_draft == draft:
                session.__dict__["_composer_draft_save_pending"] = False
        self._session_revision += 1
        return True

    def load_composer_draft(self, session_id: str) -> dict:
        session = self.get_session(session_id)
        if session is None:
            return {}
        with session.transcript.lock:
            return json.loads(json.dumps(session.composer_draft, ensure_ascii=False))

    def get_children(self, session_id: str) -> list[Session]:
        with self._sessions_lock:
            return [
                self._sessions[sid]
                for sid in self._order
                if sid in self._sessions
                and self._sessions[sid].parent_session_id == session_id
            ]

    def list_subagents(
        self,
        parent_session_id: str,
        *,
        recursive: bool = False,
    ) -> list[Session]:
        if not recursive:
            return self.get_children(parent_session_id)

        result: list[Session] = []
        pending = [parent_session_id]
        seen = {parent_session_id}
        while pending:
            parent_id = pending.pop(0)
            for child in self.get_children(parent_id):
                if child.id in seen:
                    continue
                seen.add(child.id)
                result.append(child)
                pending.append(child.id)
        return result

    def list_orphan_subagents(self) -> list[Session]:
        """返回直接父会话缺失的孤立 subagent 根节点。"""
        with self._sessions_lock:
            return [
                self._sessions[sid]
                for sid in self._order
                if sid in self._sessions
                and self._sessions[sid].kind == "subagent"
                and (
                    not self._sessions[sid].parent_session_id
                    or self._sessions[sid].parent_session_id
                    not in self._sessions
                )
            ]

    def is_orphan_lineage(self, session_id: str) -> bool:
        """当前 subagent 或任一祖先缺失时返回 True。"""
        with self._sessions_lock:
            current = self._sessions.get(session_id)
            if current is None or current.kind != "subagent":
                return False
            seen: set[str] = set()
            while current.kind == "subagent":
                if current.id in seen:
                    return True
                seen.add(current.id)
                if not current.parent_session_id:
                    return True
                parent = self._sessions.get(current.parent_session_id)
                if parent is None:
                    return True
                current = parent
            return False

    def get_lineage(self, session_id: str) -> list[Session]:
        """返回 root → current 的可用父链；缺失父节点时保留当前可解析部分。"""
        lineage: list[Session] = []
        current = self.get_session(session_id)
        seen: set[str] = set()
        while current is not None and current.id not in seen:
            seen.add(current.id)
            lineage.append(current)
            if not current.parent_session_id:
                break
            current = self.get_session(current.parent_session_id)
        lineage.reverse()
        return lineage

    def session_ids_snapshot(self) -> tuple[int, frozenset[str]]:
        """Return a cheap revisioned snapshot for per-viewport UI cleanup."""

        with self._sessions_lock:
            if self._session_ids_cache_revision != self._session_revision:
                self._session_ids_cache = frozenset(self._sessions)
                self._session_ids_cache_revision = self._session_revision
            return self._session_revision, self._session_ids_cache

    def running_session_ids(self) -> frozenset[str]:
        with self._runs_lock:
            return frozenset(
                session_id
                for session_id, thread in self._threads.items()
                if thread.is_alive()
            )

    def _register_session(self, session: Session) -> None:
        with self._sessions_lock:
            if session.id in self._deleting_ids:
                raise RuntimeError(f"Session {session.id} is being deleted")
            self._sessions[session.id] = session
            if session.id in self._order:
                self._order.remove(session.id)
            self._order.insert(0, session.id)
            self._session_revision += 1

    def create_session(self) -> Session:
        """A new empty chat; it starts from the user's last composer choices (see new_chat_settings)."""
        session = Session(model_key="")
        _epoch, session.project_id, session.project_path = project_context.snapshot()
        session._ephemeral_empty = True
        self._apply_new_chat_settings(session)
        self._register_session(session)
        return session

    def _apply_new_chat_settings(self, session: Session) -> None:
        config = getattr(self, "config", None)
        if config is None:
            return
        try:
            saved = config.new_chat_settings(DEMO_SPEEDS)
        except (AttributeError, OSError, TypeError, ValueError):
            logger.exception("Cannot read the new chat settings")
            return
        if saved["reuse"] and saved["last"]:
            new_chat_settings.apply(session, saved["last"],
                                    model_available=lambda key: config.resolve_model(key) is not None)

    def remember_new_chat_settings(self, session: Session) -> None:
        """Keep ``session``'s composer values for the next new chat; called after a choice by hand."""
        if session.kind != "chat" or session.tool_scope or session.training_scope_required:
            return
        try:
            self.config.remember_new_chat_settings(new_chat_settings.capture(session), DEMO_SPEEDS)
        except (OSError, TypeError, ValueError):
            logger.exception("Cannot remember the new chat settings")

    def deliver_scheduled_message(
        self,
        *,
        prompt: str,
        target_session_id: str = "",
        create_new_session: bool = False,
        origin_label: str = "",
    ) -> ScheduledDeliveryResult:
        """Deliver through the same send/followup paths used by the composer."""

        prompt = prompt.strip()
        if not prompt:
            return ScheduledDeliveryResult("failed", error="Message is empty")

        if create_new_session:
            session = self.create_session()
            if self.send(session.id, prompt, origin_label=origin_label):
                return ScheduledDeliveryResult("delivered", session_id=session.id)
            try:
                self.delete_session_tree(session.id)
            except (OSError, ValueError) as exc:
                return ScheduledDeliveryResult(
                    "failed",
                    session_id=session.id,
                    error=f"Message delivery failed; empty chat cleanup failed: {exc}",
                )
            return ScheduledDeliveryResult("failed", error="Message delivery failed")

        session = self.get_session(target_session_id)
        if session is None or session.kind != "chat":
            return ScheduledDeliveryResult("missing_session")
        if self.send(session.id, prompt, origin_label=origin_label):
            return ScheduledDeliveryResult("delivered", session_id=session.id)

        if self.get_session(session.id) is None:
            return ScheduledDeliveryResult("missing_session")
        if not (self.is_running(session.id) or self.is_waiting_for_user(session.id)):
            return ScheduledDeliveryResult("failed", session_id=session.id)
        if self.queue_message(session.id, prompt, "followup"):
            return ScheduledDeliveryResult("queued", session_id=session.id)
        if self.get_session(session.id) is None:
            return ScheduledDeliveryResult("missing_session")
        if self.is_running(session.id) or self.is_waiting_for_user(session.id):
            return ScheduledDeliveryResult("queue_full", session_id=session.id)
        return ScheduledDeliveryResult("failed", session_id=session.id)

    # ------------------------------------------------------------------
    # Role-centered durable task API
    def role_definitions(self) -> list[RoleDefinition]:
        return self.role_system.roles()

    def role_workflows(self):
        return self.role_system.workflows()

    def role_teams(self):
        return self.role_system.teams()

    def role_command_sets(self):
        return self.role_system.command_sets()

    def role_jobs(self, *, active_only: bool = False):
        return self.role_system.jobs(active_only=active_only)

    def mount_role_task(
        self,
        goal: str,
        *,
        workflow_id: str = "",
        team_id: str = "",
        project_id: str = "",
        auto_run: bool = True,
        retry_limit: int = 1,
        start: bool = True,
        translations: dict[str, dict[str, str]] | None = None,
    ) -> TaskJob:
        """Persist a role team task and optionally start its resumable runner."""

        job = self.role_system.mount_task(
            goal,
            workflow_id=workflow_id,
            team_id=team_id,
            project_id=project_id,
            auto_run=auto_run,
            retry_limit=retry_limit,
            translations=translations,
        )
        from ...spaces.provenance import capture_if_available
        job.source_locations = capture_if_available()
        job.inbox_owner_key = capture_owner()
        self.role_system.save_job(job)
        if start and job.status != "blocked":
            self.role_runner.start(job.id)
        return self.role_system.get_job(job.id) or job

    def start_role_job(self, job_id: str) -> TaskJob:
        self.role_runner.start(job_id)
        job = self.role_system.get_job(job_id)
        if job is None:
            raise ValueError(f"Unknown task job: {job_id}")
        return job

    def resume_role_job(self, job_id: str) -> TaskJob:
        self.role_runner.resume(job_id)
        job = self.role_system.get_job(job_id)
        if job is None:
            raise ValueError(f"Unknown task job: {job_id}")
        return job

    def stop_role_job(self, job_id: str) -> bool:
        return self.role_runner.stop(job_id)

    def activate_role(
        self,
        session_id: str,
        role_id: str,
        role_state_id: str = "",
    ) -> Session:
        """Attach a persistent role to an ordinary chat session."""

        session = self.get_session(session_id)
        if session is None:
            raise ValueError(f"Unknown session: {session_id}")
        if self.is_running(session_id) or session.run_status == "running" or session.has_pending_interaction():
            raise ValueError("Stop the current response before changing role")
        role = self.role_system.registry.find_role(role_id)
        if role is None or not role.enabled:
            raise ValueError(f"Role is unavailable: {role_id}")
        state = (
            self.role_system.store.load_role_state(role_state_id)
            if role_state_id
            else self.role_system.ensure_role_state(role.id)
        )
        if state is None or state.role_id != role.id:
            raise ValueError("Role state does not belong to the selected role")
        try:
            self.select_agent_role(session_id, role.runtime_profile)
        except ValueError:
            # A role may intentionally use the default runtime profile.
            pass
        with session.transcript.lock:
            session.role_id = role.id
            session.role_state_id = state.id
            session.agent_system_prompt = self._role_base_prompt(role, state.id)
            session.mark_updated()
            session.transcript.version += 1
        self.store.save(session)
        return session

    def equip_role(self, session_id: str, role_id: str) -> Session:
        """Choose a hero without replacing the user's favorite commands."""

        if self.is_running(session_id):
            raise ValueError("Stop the current response before changing role")
        role = self.role_system.registry.find_role(role_id)
        if role is None or not role.enabled:
            raise ValueError(f"Role is unavailable: {role_id}")
        session = self.activate_role(session_id, role.id)
        self.config.set_last_role(role.id)
        return session

    def refresh_role_prompt(self, role_id: str, state_id: str = "") -> int:
        """Apply a changed role profile to idle sessions using that instance."""

        changed = 0
        for session in self._all_sessions():
            if session.role_id != role_id:
                continue
            if state_id and session.role_state_id != state_id:
                continue
            if self.is_running(session.id) or session.run_status == "running" or session.has_pending_interaction():
                continue
            role = self.role_system.registry.find_role(role_id)
            if role is None:
                continue
            with session.transcript.lock:
                session.agent_system_prompt = self._role_base_prompt(
                    role,
                    session.role_state_id or state_id,
                )
                session.mark_updated()
                session.transcript.version += 1
            self.store.save(session)
            changed += 1
        return changed

    def _role_base_prompt(self, role: RoleDefinition, state_id: str) -> str:
        # role.behavior is the reusable template; role_profile applies state
        # overrides and equipped talents without mutating that definition.
        behavior, talents = self.role_system.role_profile(role.id, state_id)
        state = self.role_system.store.load_role_state(state_id) if state_id else None
        voice = hero_voice_prompt(hero_presentation(role, state, role_content_locale()))
        memories = self.role_system.memories_for_role(
            state_id,
            approved_only=True,
        )[:5]
        memory_lines = "\n".join(f"- {item.content}" for item in memories)
        talent_lines = "\n".join(
            f"- {talent.localized('name')}: {talent.prompt}"
            for talent in talents
            if talent.prompt
        )
        return "\n".join(
            (
                f"You are operating as the role '{role.name}'.",
                role.mission or role.description,
                role.system_prompt,
                "Behavior policy:",
                f"- initiative={behavior.initiative:.2f}; planning={behavior.planning:.2f}; "
                f"creativity={behavior.creativity:.2f}; risk={behavior.risk_tolerance:.2f}; "
                f"verification={behavior.verification:.2f}; communication={behavior.communication:.2f}",
                f"- priorities: {', '.join(behavior.priorities) or 'task completion'}",
                f"- ask before: {', '.join(behavior.ask_before) or 'nothing beyond configured permissions'}",
                f"- stop conditions: {', '.join(behavior.stop_conditions) or 'an unresolved blocker'}",
                f"- plan before action: {behavior.plan_before_action}",
                f"- verify after action: {behavior.verify_after_action}",
                "Equipped role talents:",
                talent_lines or "- none",
                "Relevant approved role memories:",
                memory_lines or "- none",
                voice,
            )
        )

    def _role_prompt(
        self,
        role: RoleDefinition,
        state_id: str,
        stage: StageRequirement,
        job: TaskJob,
    ) -> str:
        base_prompt = self._role_base_prompt(role, state_id)
        previous = "\n".join(
            f"- {checkpoint.stage_id}: {checkpoint.output_summary}"
            for checkpoint in job.checkpoints[: job.current_stage_index]
            if checkpoint.output_summary
        )
        return "\n".join(
            (
                base_prompt,
                "The user granted one confirmation for this mounted task. "
                "Respect all tool permissions and stop on a blocker; do not ask "
                "for a second stage confirmation.",
                f"Task goal: {job.goal}",
                f"Current stage: {stage.name}",
                f"Stage goal: {stage.goal}",
                f"Required capabilities: {', '.join(stage.required_tags) or 'none'}",
                f"Expected outputs: {', '.join(stage.output_types) or 'report'}",
                "Previous stage outputs:",
                previous or "- none",
                "Finish with a concise result summary and any artifact paths.",
            )
        )

    def _execute_role_stage(
        self,
        job: TaskJob,
        stage: StageRequirement,
        assignment: RoleAssignment,
        cancel: threading.Event,
    ) -> StageResult:
        role = self.role_system.registry.find_role(assignment.role_id)
        state = self.role_system.store.load_role_state(assignment.role_state_id)
        if role is None or state is None:
            return StageResult(status="failed", error="Assigned role state is unavailable.")
        session = self.create_session()
        try:
            # Use the low-level runtime profile only as an implementation detail;
            # the role prompt below is the user-facing behavior contract.
            try:
                self.select_agent_role(session.id, role.runtime_profile)
            except ValueError:
                pass
            with session.transcript.lock:
                session.role_id = role.id
                session.role_state_id = state.id
                session.job_id = job.id
                session.stage_id = stage.id
                session.run_source_locations = merge_source_locations(getattr(job, "source_locations", ()))
                session.source_locations = merge_source_locations(session.run_source_locations)
                session.agent_system_prompt = self._role_prompt(
                    role,
                    state.id,
                    stage,
                    job,
                )
                session.mark_updated()
                session.transcript.version += 1
            self.store.save(session)
            prompt = (
                f"Mounted task stage '{stage.name}'.\n"
                f"Execute the stage goal now:\n{stage.goal}\n"
                "Do not broaden the scope beyond this stage."
            )
            if not self.send(session.id, prompt):
                return StageResult(status="failed", error="Unable to start the role session.")
            deadline = time.time() + stage.timeout_seconds
            while self.is_running(session.id):
                if cancel.is_set():
                    self.stop(session.id)
                    return StageResult(status="paused", error="Role stage was stopped.")
                if time.time() >= deadline:
                    self.stop(session.id)
                    return StageResult(status="failed", error="Role stage timed out.")
                time.sleep(0.2)
            with session.transcript.lock:
                status = session.run_status
                result = session.final_result.strip()
                error = session.run_error.strip()
            if status != "completed":
                return StageResult(
                    status="failed",
                    summary=result,
                    session_ids=(session.id,),
                    error=error or f"Role session ended with status: {status}",
                )
            artifacts = stage_artifacts(session, stage)
            return StageResult(
                status="accepted" if artifacts else "partial",
                summary=result,
                artifacts=artifacts,
                session_ids=(session.id,),
                evidence_verified=bool(artifacts),
                difficulty=0.5,
                memory=(
                    f"Observed stage '{stage.name}' for a mounted task.\n{result}"
                    if result and artifacts
                    else ""
                ),
                error="" if artifacts else "The response ended without observed stage outputs; review before continuing.",
                memory_tags=stage.required_tags,
            )
        finally:
            # The session remains available as an auditable execution record.
            pass

    def latest_session(self) -> Session:
        sessions = self.list_sessions()
        return sessions[0] if sessions else self.create_session()

    def preview_delete_session(self, session_id: str) -> SessionDeletePreview:
        """Summarize the complete session subtree affected by deletion."""

        with self._sessions_lock:
            root = self._sessions.get(session_id)
            if root is None:
                raise ValueError(f"Unknown session: {session_id}")
            subtree = self._session_subtree_locked(session_id)

        running = self.running_session_ids()
        message_count = 0
        for session in subtree:
            with session.transcript.lock:
                message_count += len(session.transcript.messages)
        return SessionDeletePreview(
            session_id=root.id,
            title=root.display_title,
            session_ids=tuple(session.id for session in subtree),
            session_count=len(subtree),
            subagent_count=sum(session.kind == "subagent" for session in subtree),
            message_count=message_count,
            cache_bytes=sum(self._session_cache_size(session.id) for session in subtree),
            running_session_ids=tuple(
                session.id for session in subtree if session.id in running
            ),
        )

    def delete_session_tree(self, session_id: str) -> SessionDeleteResult:
        return self.delete_sessions((session_id,))

    def delete_sessions(self, requested_ids: tuple[str, ...] | list[str]) -> SessionDeleteResult:
        """Delete one session and every descendant after staging persisted data.

        Deletion is rejected while any affected session is running.  Marking the
        subtree and checking the run registry happen under a shared lock order so
        no new turn can start between the check and disk staging.
        """

        subtree: list[Session]
        session_ids: tuple[str, ...]
        with self._sessions_lock:
            unique_ids = tuple(dict.fromkeys(requested_ids))
            if not unique_ids or any(value not in self._sessions for value in unique_ids):
                raise ValueError("One or more conversations are unavailable")
            merged = {}
            for value in unique_ids:
                merged.update((item.id, item) for item in self._session_subtree_locked(value))
            subtree = list(merged.values())
            session_ids = tuple(session.id for session in subtree)
            self._deleting_ids.update(session_ids)
            with self._runs_lock:
                running_ids = tuple(
                    value
                    for value in session_ids
                    if (
                        (thread := self._threads.get(value)) is not None
                        and thread.is_alive()
                    )
                )
            if running_ids:
                self._deleting_ids.difference_update(session_ids)
                raise ValueError(
                    "Stop the chat and its subagents before deleting it"
                )

        requests = getattr(self, "_suggestion_requests", None)
        if requests is not None:
            requests.cancel_sessions(session_ids)
        try:
            warnings = self.store.delete_many(session_ids)
        except (OSError, ValueError):
            with self._sessions_lock:
                self._deleting_ids.difference_update(session_ids)
            raise

        with self._sessions_lock:
            for value in session_ids:
                self._sessions.pop(value, None)
            removed = set(session_ids)
            self._order = [value for value in self._order if value not in removed]
            self._deleting_ids.difference_update(session_ids)
            self._session_revision += 1

        self._activity_records_store().discard_sessions(session_ids)
        for session_id in session_ids:
            self.calls.forget(session_id)
        for session in subtree:
            if session.kind == "chat":
                self.tools.clear_permission_session(session.id)
        for value in session_ids:
            unbind_workspace(value)

        cache_directories: list[str] = []
        for value in session_ids:
            cache_dir = self._session_cache_dir(value)
            cache_directories.append(str(cache_dir))
            try:
                if cache_dir.is_symlink():
                    cache_dir.unlink(missing_ok=True)
                elif cache_dir.exists():
                    shutil.rmtree(cache_dir)
            except OSError as exc:
                warnings.append(f"Unable to remove session cache {cache_dir}: {exc}")

        return SessionDeleteResult(
            deleted_ids=session_ids,
            cache_directories=tuple(cache_directories),
            warnings=tuple(warnings),
        )

    def _session_subtree_locked(self, session_id: str) -> list[Session]:
        result: list[Session] = []
        pending = [session_id]
        seen: set[str] = set()
        while pending:
            current_id = pending.pop(0)
            if current_id in seen:
                continue
            seen.add(current_id)
            current = self._sessions.get(current_id)
            if current is None:
                continue
            result.append(current)
            pending.extend(
                candidate.id
                for candidate in self._sessions.values()
                if candidate.parent_session_id == current_id
            )
        return result

    def _session_cache_dir(self, session_id: str) -> Path:
        cache_root = (Path(self.config.data_dir) / "cache").resolve(strict=False)
        if not session_id or Path(session_id).name != session_id:
            raise ValueError(f"Invalid session cache path: {session_id}")
        return cache_root / session_id

    def _session_cache_size(self, session_id: str) -> int:
        directory = self._session_cache_dir(session_id)
        if not directory.is_dir() or directory.is_symlink():
            return 0
        total = 0
        try:
            for root, _, files in os.walk(directory, followlinks=False):
                for name in files:
                    try:
                        total += (Path(root) / name).stat().st_size
                    except OSError:
                        continue
        except OSError:
            return total
        return total

    def select_agent_role(self, session_id: str, agent_name: str) -> Session:
        """Select an execution profile without replacing the session's hero.

        The legacy method/config identifiers remain compatible with stored
        custom profiles and subagent delegation. A hero owns its prompt and
        memory; profiles supply the model and low-level task configuration.
        """
        session = self.get_session(session_id)
        if session is None:
            raise ValueError(f"Unknown session: {session_id}")
        if self.is_running(session_id) or session.run_status == "running" or session.has_pending_interaction():
            raise ValueError("Cannot change task configuration while the session is running")

        definition = self.config.resolve_agent_definition(agent_name)
        model_key = self.config.resolve_agent_model_key(
            definition,
            session.model_key,
        )
        with session.transcript.lock:
            session.agent_name = definition.key
            # Preserve the exact hero/stage prompt, including a mounted job's
            # context and approved memories. Unassigned conversations and
            # delegated agents retain the existing custom-profile behavior.
            if not session.role_id:
                session.agent_system_prompt = definition.system_prompt
            session.model_key = model_key
            session.mark_updated()
            session.transcript.version += 1
        self.store.save(session)
        if session.kind == "subagent":
            self.subagents.refresh_parent(session)
        return session

    def resolve_speaker_identity(self, session_id: str) -> dict:
        """Read the current identity outside UI drawing; historical messages freeze it."""
        from ..speaker_identity import resolve_current_speaker

        session = self.get_session(session_id)
        if session is None:
            return {}
        with session.transcript.lock:
            return resolve_current_speaker(session, self.config, self.role_system)

    # ------------------------------------------------------------------
    # 编码工作区绑定
    def _restore_workspace_binding(self, session: Session) -> None:
        """会话加载时恢复工作区绑定; 目录已失效则静默置空字段。"""

        root = session.workspace_root
        if not root:
            return
        try:
            bind_workspace(session.id, root)
        except (ValueError, OSError):
            session.workspace_root = ""

    def _workspace_root_for(self, session: object) -> str:
        """记忆门面用: 已绑定工作区的根目录, 未绑定为空串。"""

        context = self._resolve_workspace(session)
        return str(context.root) if context is not None else ""

    def _resolve_workspace(self, session: object) -> WorkspaceContext | None:
        """编码工具的 workspace 解析器: 子 agent 回退到根会话的绑定。"""

        context = workspace_for_session(session)
        if context is not None or session is None:
            return context
        identity = cast(_SessionIdentity, session)
        try:
            root_id = str(identity.root_session_id or "")
            own_id = str(identity.id or "")
        except AttributeError:
            return None
        if root_id and root_id != own_id:
            return workspace_for_session(SimpleNamespace(id=root_id))
        return None

    def bind_session_workspace(self, session_id: str, root: str) -> str:
        """绑定会话工作区并随会话持久化; 目录无效抛 ValueError。"""

        session = self.get_session(session_id)
        if session is None:
            raise ValueError(f"Unknown session: {session_id}")
        context = bind_workspace(session.id, root)
        with session.transcript.lock:
            session.workspace_root = str(context.root)
            session.mark_updated()
            session.transcript.version += 1
        self.store.save(session)
        return str(context.root)

    def unbind_session_workspace(self, session_id: str) -> None:
        session = self.get_session(session_id)
        unbind_workspace(session_id)
        if session is None:
            return
        with session.transcript.lock:
            session.workspace_root = ""
            session.mark_updated()
            session.transcript.version += 1
        self.store.save(session)

    # ------------------------------------------------------------------
    # 运行控制
    def is_running(self, session_id: str) -> bool:
        with self._runs_lock:
            thread = self._threads.get(session_id)
            return thread is not None and thread.is_alive()

    def is_waiting_for_user(self, session_id: str) -> bool:
        session = self.get_session(session_id)
        if session is None:
            return False
        if session.run_status != agent_loop.TURN_WAITING_FOR_USER:
            return False
        with session.transcript.lock:
            return (
                session.run_status == agent_loop.TURN_WAITING_FOR_USER
                and session.has_pending_interaction()
            )

    def any_running(self) -> bool:
        with self._runs_lock:
            return any(t.is_alive() for t in self._threads.values())

    def _recover_interrupted_chats(self) -> None:
        """Settle chat runs that cannot still have a live worker after startup."""

        for session in self._all_sessions():
            if session.kind != "chat":
                continue
            if not indexed_flag(session, "needs_recovery"):
                continue
            if (
                session.run_status == agent_loop.TURN_WAITING_FOR_USER
                and (session.has_pending_question() or session.has_pending_plan())
                and session.has_unpaired_api_tool_calls()
            ):
                # This is an intentional durable pause, not an interrupted
                # Python worker. The inline card remains answerable after restart.
                continue
            if (
                session.run_status != "running"
                and not session.has_open_blocks()
                and not session.has_unpaired_api_tool_calls()
            ):
                continue
            # The run ended around its last saved activity, not when this start found it.
            last_active = session.updated_at
            stopped = bool(session.stop_requested_at)
            # Calls the exit left open learn from the journal whether they ran; finished
            # changes the reopened file probably lacks are found too (see call_journal).
            findings = {} if stopped else self._reconcile_interrupted_calls(session)
            review = bool(findings.get("lost") or findings.get("unknown"))
            if stopped:
                # The user stopped this run before the exit: it ends as stopped and is not continued.
                session.finalize_open_blocks("cancelled", "Cancelled by user")
            else:
                session.finalize_open_blocks("error", _CHAT_INTERRUPTED_ERROR)
                if not review:
                    self._append_terminal_error(session, _CHAT_INTERRUPTED_ERROR, message_id=_CHAT_INTERRUPTED_ERROR)
            with session.transcript.lock:
                session.run_status = "cancelled" if stopped else "interrupted"
                session.final_result = extract_final_assistant_text(session)
                session.run_error = "" if stopped else _CHAT_INTERRUPTED_ERROR
                session.finished_at = min(last_active, time.time()) if last_active else time.time()
                if review:
                    # Changes may be missing or uncertain: the user continues after a check.
                    session.recovery_findings = findings
                    self._pause_for_recovery(session, findings)
                session.mark_updated()
                session.transcript.version += 1
            if getattr(session, "_card_action_run_id", ""):
                self._record_activity_result(session)
            self._finish_companion_squad(session, session.run_status)
            self.store.save(session)
            self.watch_for_auto_continue(session.id)

    def _reconcile_interrupted_calls(self, session: Session) -> dict[str, list[str]]:
        """Settle the calls of the interrupted run from the call journal.

        Each open call that may change the scene gets a result saying whether it did
        not run, may have run, ran, or ran but is probably lost because the file was
        reopened from an earlier save. Returns "tool(arguments)" labels of the run's
        changes that are probably missing ("lost") or uncertain ("unknown").
        """
        records = self.calls.calls(session.id)
        if not records:
            return {}
        current = file_session()
        run_start = float(session.started_at or 0.0)
        findings: dict[str, list[str]] = {"lost": [], "unknown": []}
        with session.transcript.lock:
            blocks = [block for message in session.transcript.messages for block in message.blocks
                      if isinstance(block, ToolCallBlock) and block.call_id in records
                      and records[block.call_id].intent_at >= run_start]
        for block in blocks:
            record = records[block.call_id]
            open_call = block.status in {"pending", "running"}
            if not open_call and block.status != "success":
                continue
            outcome = reconcile(record, precise_start=self.tools.marks_call_start(block.tool_name),
                                current_file=current, saved_after=self.calls.saved_after(record))
            if outcome in findings:
                findings[outcome].append(f"{block.tool_name}({block.arguments[:160]})")
            if not open_call:
                continue
            with session.transcript.lock:
                block.status = "success" if outcome == DONE and record.status == "success" else "error"
                block.result = _RECOVERED_CALL_RESULTS[outcome].format(result=(record.result or block.result)[:2000])
                block.finished_at = time.time()
        return {key: value for key, value in findings.items() if value}

    @staticmethod
    def _pause_for_recovery(session: Session, findings: dict[str, list[str]]) -> None:
        """Pause the interrupted run with a check notice and "Continue task"; caller holds the lock."""
        AgentService._add_pause_checkpoint(session, CheckpointBlock(
            reason="recovery", paused_at=time.time(),
            marker=f"{len(findings.get('lost', ()))}:{len(findings.get('unknown', ()))}"))

    @staticmethod
    def _add_pause_checkpoint(session: Session, checkpoint: CheckpointBlock) -> None:
        """Show where the stopped run paused, in its last reply; caller holds the lock.

        It replaces an earlier pause of the same run, e.g. a file switch whose
        unsaved changes turned out to be missing.
        """
        messages = session.transcript.messages
        message = next((item for item in reversed(messages) if item.role == "assistant" and not item.host_only), None)
        if message is None or any(item.role == "user" and not item.host_only
                                  for item in messages[messages.index(message):]):
            message = session.transcript.add_message("assistant")
        message.blocks[:] = [block for block in message.blocks if not isinstance(block, CheckpointBlock)]
        message.blocks.append(checkpoint)

    @staticmethod
    def _append_terminal_error(session: Session, message_text: str, *, message_id: str = "") -> None:
        """Attach one visible terminal error to the current assistant turn."""

        with session.transcript.lock:
            message = None
            run_id = activity_run_id(session)
            for candidate in reversed(session.transcript.messages):
                if candidate.role == "user" and not candidate.host_only:
                    break
                if candidate.run_id and candidate.run_id != run_id:
                    continue
                if candidate.role != "assistant" or candidate.host_only:
                    continue
                for block in candidate.blocks:
                    if isinstance(block, ErrorBlock) and same_terminal_error(block.message, message_text):
                        if retain_error_detail(block, message_text) or not candidate.run_id:
                            candidate.run_id = run_id
                            session.transcript.version += 1
                        return
                if message is None:
                    message = candidate
            if message is None:
                squad = session.companion_squad
                heroes = squad.get("heroes", ()) if squad.get("run_id") == activity_run_id(session) else ()
                speaker = heroes[min(int(squad.get("stage_index", 0)), len(heroes) - 1)]["speaker"] if heroes else {}
                message = Message(role="assistant", speaker=speaker, run_id=run_id)
                session.transcript.messages.append(message)
            else:
                message.run_id = run_id
            if not any(
                isinstance(block, ErrorBlock) and block.message == message_text
                for block in message.blocks
            ):
                terminal = ErrorBlock(message=message_text, message_id=message_id)
                squad = session.companion_squad
                if squad.get("run_id") == run_id:
                    for key, observation in squad.get("observations", {}).items():
                        if observation.get("error"):
                            name = str(observation.get("hero_name") or "Hero")
                            retain_error_detail(terminal, f"{name} [{key}]: {observation['error']}")
                message.blocks.append(terminal)
                session.transcript.version += 1

    def _resume_model_text(
        self,
        session: Session,
        model_text: str,
        unfinished_todos: list[dict],
    ) -> str:
        """Place persisted unfinished work next to the new user message.

        Callers run this before appending that message, so a checkpoint pause
        of the previous run is still the current run's pause here.
        """

        checkpoint = session.paused_round_checkpoint()
        recovery, session.recovery_findings = session.recovery_findings, {}
        if not recovery and session.run_status == "interrupted":
            # Continued by the user without an earlier check, e.g. after a file switch.
            recovery = self._reconcile_interrupted_calls(session)
        return render_run_resume_message(
            session.run_status,
            unfinished_todos,
            model_text,
            checkpoint_rounds=checkpoint.rounds if checkpoint is not None else 0,
            checkpoint_reason=checkpoint.reason if checkpoint is not None else "",
            recovery=recovery,
        )

    def _begin_chat_run(self, session: Session) -> None:
        """Persist a durable run-start boundary before the worker is launched."""

        with session.transcript.lock:
            session.run_status = "running"
            session.final_result = ""
            session.run_error = ""
            session.started_at = time.time()
            session.finished_at = None
            session.stop_requested_at = 0.0
            session.paused_for_file_switch = False
            session.begin_source_run()
            begin_activity_run(session)
            session.mark_updated()
            session.transcript.version += 1
        # Saving here preserves the just-appended user message even if Blender
        # exits during the first network request, before any tool checkpoint.
        self.store.save(session)

    def _activity_records_store(self) -> RunActivityRecords:
        # Lazy initialization also supports the lightweight lifecycle harnesses
        # that construct AgentService with __new__ and inert collaborators.
        records = getattr(self, "_activity_records", None)
        if records is None:
            with self._instance_lock:
                records = getattr(self, "_activity_records", None)
                if records is None:
                    records = self._activity_records = RunActivityRecords()
                    if getattr(self, "_shutdown_done", False):
                        records.close()
        return records

    def activity_results_snapshot(self) -> tuple[RunActivityResult, ...]:
        """Return this runtime's completed turns, including still-unread runs."""
        return self._activity_records_store().snapshot()

    def card_results_snapshot(self) -> tuple[RunActivityResult, ...]:
        """Return durable card outcomes without replaying old unread notices."""
        with self._sessions_lock:
            sessions = tuple(session for session in self._sessions.values()
                             if indexed_flag(session, "has_card_results"))
        signature = tuple((session.id, id(session), session.transcript.version if is_loaded(session) else session.updated_at)
                          for session in sessions)
        cached = getattr(self, "_card_results_snapshot_cache", None)
        if cached is not None and cached[0] == signature:
            return cached[1]
        values = []
        for session in sessions:
            if is_loaded(session):
                with session.transcript.lock:
                    stored = tuple(session.card_action_results.values())
            else:
                stored = tuple(session.card_action_results.values())
            values.extend(record for item in stored
                          if (record := RunActivityResult.from_card_result(item)) is not None)
        result = tuple(values)
        self._card_results_snapshot_cache = (signature, result)
        return result

    def acknowledge_activity_result(self, key: str) -> bool:
        """Mark only an exact completed run read across all Studio viewports."""
        return self._activity_records_store().acknowledge(str(key))

    def activity_result_is_read(self, key: str) -> bool:
        return self._activity_records_store().is_read(str(key))

    def acknowledge_activity_messages(self, session_id: str, message_ids) -> tuple[str, ...]:
        """Share read state for exact visible answers, without scanning history."""
        return self._activity_records_store().acknowledge_messages(str(session_id), message_ids)

    def _record_activity_result(self, session: Session) -> RunActivityResult | None:
        record = capture_activity_result(session)
        self._activity_records_store().publish(record)
        card_record = record or capture_activity_result(session, card_terminal=True)
        if card_record is not None and card_record.card_action_id:
            with session.transcript.lock:
                session.card_action_results[card_record.card_action_id] = card_record.card_result_dict()
                session.transcript.version += 1
        return record

    def _refresh_card_outcomes(self, session: Session, task_id: str, assets) -> bool:
        """Update the original card after download, even during a later run."""
        available = [asset for value in assets if str(value.get("task_id", "")) == task_id
                     and (asset := card_output_asset(value)) is not None]
        if not available:
            return False
        changed = False
        with session.transcript.lock:
            for action_id, previous in tuple(session.card_action_results.items()):
                if task_id not in previous.get("output_task_ids", ()):
                    continue
                old_assets = previous.get("output_assets", [])
                merged = [item for item in old_assets if item.get("task_id") != task_id] + available
                if merged == old_assets:
                    continue
                updated = dict(previous, output_assets=merged, revision=str(previous.get("run_id", "")) + ":" + uuid.uuid4().hex)
                session.card_action_results[action_id] = updated
                changed = True
            if changed:
                session.transcript.version += 1
        return changed

    def _finish_chat_run(
        self,
        session: Session,
        cancel: threading.Event,
        *,
        unexpected_error: str = "",
    ) -> None:
        """Close one top-level chat run without discarding its resumable todos."""

        terminal_error = unexpected_error.strip() or extract_terminal_error(session)
        switched, session.paused_for_file_switch = session.paused_for_file_switch, False
        if cancel.is_set() and switched and not session.stop_requested_at and not unexpected_error.strip():
            # Another file was opened: the run pauses until its file is open again.
            status = "interrupted"
            terminal_error = ""
            block_status = "error"
            block_result = _FILE_SWITCH_RESULT
            with session.transcript.lock:
                self._add_pause_checkpoint(session, CheckpointBlock(reason="file_switch", paused_at=time.time()))
        elif cancel.is_set() and self._shutdown_done and not session.stop_requested_at:
            status = "interrupted"
            terminal_error = terminal_error or _CHAT_INTERRUPTED_ERROR
            self._append_terminal_error(session, terminal_error,
                                        message_id=_CHAT_INTERRUPTED_ERROR if terminal_error == _CHAT_INTERRUPTED_ERROR else "")
            block_status = "error"
            block_result = terminal_error
        elif cancel.is_set():
            status = "cancelled"
            block_status = "cancelled"
            block_result = "Cancelled by user"
        elif terminal_error:
            status = "error"
            block_status = "error"
            block_result = terminal_error
        elif session.paused_round_checkpoint() is not None or session.unfinished_todos():
            status = "incomplete"
            block_status = "error"
            block_result = "Agent turn ended before the task list was completed"
        else:
            status = "completed"
            block_status = "error"
            block_result = "Agent turn ended before this operation completed"

        session.finalize_open_blocks(block_status, block_result)
        # Settle squad results before freezing activity records or notifications.
        # Hero execution states remain untouched so resume never repeats a done stage.
        self._finish_companion_squad(session, status)
        squad = session.companion_squad
        if squad and squad.get("run_id") == activity_run_id(session):
            status = str(squad.get("status", status))
        with session.transcript.lock:
            session.run_status = status
            session.final_result = extract_final_assistant_text(session)
            if squad and squad.get("run_id") == activity_run_id(session):
                projection = project_squad_state(squad)
                if projection.get("result_summary"):
                    session.final_result = str(projection["result_summary"])
            session.run_error = terminal_error
            session.finished_at = time.time()
            session.finish_source_run()
            session.mark_updated()
            session.transcript.version += 1
        # Guides the user went through while this run worked are reported before the next message.
        self._flush_guide_results(session)
        record = self._record_activity_result(session)
        self.store.save(session)
        if session.auto_continue_reason():
            self.watch_for_auto_continue(session.id)
        origin_label = session.origin_label
        session.origin_label = ""
        event = RunFinishedEvent(
            session_id=session.id,
            title=session.display_title,
            status=status,
            error=terminal_error,
            final_text=session.final_result,
            origin_label=origin_label,
            job_id=session.job_id,
            run_id=activity_run_id(session),
            message_id=record.message_id if record is not None else "",
        )
        for listener in tuple(run_finished_listeners):
            listener(event)

    def _notify_chat_waiting(self, session: Session) -> None:
        """广播一次顶层聊天回合转入等待用户输入; 子 agent 的暂停不外发。"""

        if session.kind != "chat":
            return
        event = RunWaitingEvent(
            session_id=session.id,
            title=session.display_title,
            job_id=session.job_id,
        )
        for listener in tuple(run_waiting_listeners):
            listener(event)

    def _capture_user_speaker(self, session: Session) -> dict:
        """Capture local human identity before send/enqueue, never while draining."""
        if session.kind != "chat":
            return {}
        from ...account.local_profile import capture_user_speaker
        from ..speaker_identity import freeze_speaker_identity

        return freeze_speaker_identity(
            capture_user_speaker(),
            self.store.directory / f"{session.id}.assets" / "speakers",
        )

    def request_suggestions(self, session_id: str, message_index: int | None = None) -> bool:
        """Request fresh next steps for the last reply without sending a chat turn.

        Invoke outside transcript drawing locks. The async worker owns only
        suggestion metadata; drafts, attachments and execution permissions remain
        owned by their existing workflows.
        """
        from .suggestion_requests import SuggestionRequests

        session = self.get_session(session_id)
        if session is None or self.conversation_execution_error(session_id):
            return False
        with self._sessions_lock:
            # Capture the live UI locale here, before the worker snapshots its
            # language policy; restored chats may not have started a new turn.
            session.reply_interface_locale = role_content_locale()
            requests = getattr(self, "_suggestion_requests", None)
            if requests is None:
                requests = self._suggestion_requests = SuggestionRequests(self)
        return requests.request(session_id, message_index)

    def suggestion_request_state(self, session_id: str, message_index: int) -> dict:
        """Read-only, IO-free state for a reply footer: idle/loading/failed."""
        requests = getattr(self, "_suggestion_requests", None)
        return (requests.state(session_id, message_index) if requests is not None
                else {"status": "idle", "error": ""})

    def input_error(self, session_id: str) -> InputBudgetResult | None:
        """Return the rejection reason for the latest submitted input."""
        return self.__dict__.get("_input_errors", {}).get(session_id)

    def compact_context(self, session_id: str) -> bool:
        """Start explicit local maintenance without creating or reopening a reply."""
        session = self.get_session(session_id)
        if (session is None or session.kind != "chat" or self._shutdown_done
                or session.has_pending_interaction() or session.run_status == "running"):
            return False
        if (training_scope.model_submission_error(session)
                or project_execution_error(session, self.get_session)):
            return False
        try:
            model = deepcopy(resolve_for_purpose(self.config, "genesis", session_model_key=session.model_key))
            reasoning = self.config.genesis_reasoning_level(session, model)
            tools = self.tools.get_openai_tools(session)
        except (ValueError, RuntimeError) as error:
            session.usage.maintenance_status = "failed"
            session.usage.maintenance_error = str(error)
            return False
        cancel = threading.Event()
        epoch = project_context.owner_epoch()
        thread = threading.Thread(target=self._compact_context_worker,
            args=(session, cancel, epoch, model, reasoning, tools),
            name=f"AgentCompact-{session.id[:8]}", daemon=True)
        with self._sessions_lock:
            if session.id not in self._sessions or session.id in self._deleting_ids:
                return False
            with self._runs_lock:
                if session.id in self._threads:
                    return False
                session.usage.maintenance_status = "running"
                session.usage.maintenance_error = ""
                self._cancels[session.id] = cancel
                self._threads[session.id] = thread
                thread.start()
        return True

    def _compact_context_worker(self, session: Session, cancel: threading.Event, epoch: int,
                                model: ModelOption, reasoning: str, tools: list[dict]) -> None:
        try:
            with project_context.run_owner(epoch), bound_token_budget(agent_loop._task_allowance(session, self.config)):
                changed = agent_loop._compact_session(session, model, self.config, cancel,
                    response_input=None, reasoning_level=reasoning, tools=tools, manual=True)
                valid = project_context.capture_guard()()
            session.usage.maintenance_status = ("cancelled" if cancel.is_set() or not valid
                                                else "completed" if changed else "unchanged")
        except Exception as error:
            session.usage.maintenance_status = "failed"
            session.usage.maintenance_error = str(error)
            logger.exception("Context maintenance failed [session %s]", session.id[:8])
        finally:
            try:
                session.mark_updated()
                session.transcript.touch()
                self.store.save(session)
            finally:
                self._cleanup_run(session.id, cancel)

    def send(
        self,
        session_id: str,
        text: str,
        attachment_paths: list[str | PendingAttachment] | None = None,
        *,
        origin_label: str = "",
        attachment_labels: dict[str, str] | None = None,
        card_action_id: str = "",
        companion_target: str = "",
        automatic: bool = False,
    ) -> bool:
        """追加用户消息并启动一个回合。会话已在运行时返回 False。

        origin_label 标记本回合的来源 (如定时任务名), 供回合结束通知使用;
        普通发送传空串, 顺带清掉上一来源的残留标记。``automatic`` 表示宿主
        自动续跑 (continue_automatically), 不重置自动续跑计数。
        """
        text = text.strip()
        if text == "/compat":
            return self.compact_context(session_id)
        image_paths: list[str] = []
        file_paths: list[str] = []
        attachment_inputs = ()
        if ENABLE_ATTACHMENTS:
            try:
                attachment_inputs = normalize_attachment_inputs(attachment_paths or ())
            except (OSError, ValueError):
                return False
            for item in expanded_attachment_inputs(attachment_inputs):
                path = item.path
                if item.media_kind == "image":
                    image_paths.append(path)
                else:
                    file_paths.append(path)
        try:
            # Deleted or forged references must fail before registering any files,
            # changing the session title, draining queued text, or starting a turn.
            prepare_attachment_references(text, attachment_inputs, display_labels=attachment_labels)
        except AttachmentReferenceError:
            return False
        session = self.get_session(session_id)
        if session is not None:
            training_error = training_scope.model_submission_error(session)
            if training_error:
                self.__dict__.setdefault("_input_errors", {})[session_id] = InputBudgetResult(False, training_error)
                return False
            ownership_error = project_execution_error(session, self.get_session)
            if ownership_error:
                self.__dict__.setdefault("_input_errors", {})[session_id] = InputBudgetResult(False, ownership_error)
                return False
        if (
            (not text and not image_paths and not file_paths)
            or session is None
            or self.is_running(session_id)
            or session.run_status == "running"
            or session.has_pending_interaction()
        ):
            return False
        if "role_system" in self.__dict__ and not (card_action_id or session._next_card_action_id):
            card_error = self._ordinary_card_execution_error(session)
            if card_error:
                self.__dict__.setdefault("_input_errors", {})[session_id] = InputBudgetResult(False, card_error)
                return False
        try:
            model = resolve_for_purpose(self.config, "genesis", session_model_key=session.model_key)
        except ValueError as exc:
            self.__dict__.setdefault("_input_errors", {})[session_id] = InputBudgetResult(False, str(exc))
            return False
        budget = validate_model_inputs(model, attachment_inputs)
        if budget.allowed and model.input_limits:
            budget = validate_conversation_inputs(model, attachment_inputs, session.api_messages,
                int(self.config.request_option("max_history_images", 6)))
        if not budget.allowed:
            self.__dict__.setdefault("_input_errors", {})[session_id] = budget
            return False
        self.__dict__.setdefault("_input_errors", {}).pop(session_id, None)
        if companion_target:
            try:
                self._validate_companion_target(session, companion_target)
            except ValueError as exc:
                self.__dict__.setdefault("_input_errors", {})[session_id] = InputBudgetResult(False, str(exc))
                return False
        user_speaker = self._capture_user_speaker(session)
        try:
            prepared = prepare_user_message(
                session, text, attachment_inputs, speaker=user_speaker,
                store=self.__dict__.get("store"), attachment_labels=attachment_labels,
            )
        except (OSError, ValueError):
            return False
        from ...spaces.provenance import capture_if_available
        origins = (prepared.source_locations or capture_if_available()
                   or merge_source_locations(getattr(session, "run_source_locations", ())))
        origins = [dict(value, session_id=session.id, job_id=session.job_id, stage_id=session.stage_id) for value in origins]
        with session.transcript.lock:
            session.run_source_locations = merge_source_locations(origins)
            session.source_locations = merge_source_locations(session.source_locations, origins)
        message = prepared.message
        text = "\n".join(block.text for block in message.blocks if block.kind == "text")
        if not automatic and session.kind == "chat":
            # The user wrote to the conversation: its guide steps aside without disappearing.
            # A subagent's task leaves the guide where it is.
            PRESENCE.collapse_guides(session.root_session_id or session.id)
            # What the Agent changes from now on is a new task in the journal (the replay plays one task); the
            # heroes who built at once in the last one leave the stage.
            JOURNAL.new_task(session.root_session_id or session.id)
            CREW.clear(session.root_session_id or session.id)

        self._inject_pending_subagent_events(session)
        # 取消/崩溃后遗留的排队消息先按原文补投, 保证不丢用户输入。
        # An explicit card and a prepared card draft each own a complete run.
        # Retained queue entries must not contaminate that card's return value.
        action_id = str(card_action_id or getattr(session, "_next_card_action_id", "") or "")[:256]
        flushed_queue = False if action_id else self._append_queued_messages(session, include_cards=False)
        unfinished_todos = session.unfinished_todos()
        session.ensure_title_from(text or Path((image_paths or file_paths)[0]).stem)
        model_text = self._activate_explicit_skill(session, prepared.model_text)
        if not flushed_queue:
            model_text = self._resume_model_text(
                session,
                model_text,
                unfinished_todos,
            )
        set_user_message_model_text(message, model_text)
        with session.transcript.lock:
            session.transcript.messages.append(message)
            session.api_messages.append(user_message_api(message, model_text))
        session.mark_updated()
        session.transcript.touch()
        if session.kind == "subagent":
            self.subagents.begin_run(session)
        else:
            session.origin_label = origin_label
            session._next_run_automatic = automatic
            if not automatic:
                session.auto_continues = 0
            session._next_card_action_id = action_id
            session._next_companion_target = companion_target
            self._begin_chat_run(session)

        cancel = threading.Event()
        try:
            self._start_session_turn(
                session,
                cancel,
                thread_name=(
                    f"subagent-{session.id[:8]}"
                    if session.kind == "subagent"
                    else f"agent-turn-{session.id[:8]}"
                ),
            )
        except Exception as exc:
            self.__dict__.setdefault("_input_errors", {})[session_id] = InputBudgetResult(
                False, f"{type(exc).__name__}: {exc}")
            if session.kind == "subagent":
                self.subagents.complete(
                    session,
                    cancel,
                    error=f"{type(exc).__name__}: {exc}",
                )
            elif not self.is_running(session.id):
                error = f"{type(exc).__name__}: {exc}"
                self._append_terminal_error(session, error)
                self._finish_chat_run(
                    session,
                    cancel,
                    unexpected_error=error,
                )
            return False
        return True

    def _activate_explicit_skill(self, session: Session, text: str) -> str:
        invocation = parse_explicit_skill_invocation(text, self.skills)
        if invocation is None:
            return text
        content = SkillTools.render_skill(invocation.definition)
        try:
            activated = session.activate_skill(
                invocation.definition,
                content,
                activation="explicit",
            )
        except ValueError as exc:
            return (
                f"{invocation.model_text}\n\n"
                f"[Explicit Skill activation failed: {exc}]"
            )
        if activated:
            with session.transcript.lock:
                session.api_messages.append({"role": "system", "content": content})
        return invocation.model_text

    def queue_message(
        self, session_id: str, text: str, mode: str = "steer", *,
        card_action_id: str = "", attachment_paths: list[str | PendingAttachment] | None = None,
        attachment_labels: dict[str, str] | None = None,
    ) -> bool:
        """运行中把消息推入旁路队列; 会话空闲时退化为普通发送。

        mode: steer=当前回合的下个轮次边界注入(跳过本批剩余工具),
        followup=当前回合结束后作为新回合投递。
        """
        text = text.strip()
        session = self.get_session(session_id)
        self.__dict__.setdefault("_input_errors", {}).pop(session_id, None)
        if text == "/compat":
            return self.compact_context(session_id)
        if session is not None and session.usage.maintenance_status == "running":
            return False
        if (not text and not attachment_paths) or session is None or session.kind != "chat":
            return False
        ownership_error = self.conversation_execution_error(session_id)
        if ownership_error:
            self._input_errors[session_id] = InputBudgetResult(False, ownership_error)
            return False
        if (
            not self.is_running(session_id)
            and not session.has_pending_interaction()
        ):
            options = {"card_action_id": card_action_id} if card_action_id else {}
            if attachment_paths or attachment_labels:
                options.update(attachment_paths=attachment_paths, attachment_labels=attachment_labels)
            return self.send(session_id, text, **options)
        with session.transcript.lock:
            if len(session.queued_messages) >= _QUEUED_MESSAGE_LIMIT:
                self._input_errors[session_id] = InputBudgetResult(False, "Message queue is full")
                return False
        try:
            if attachment_paths and not ENABLE_ATTACHMENTS:
                return False
            inputs = normalize_attachment_inputs(attachment_paths or ()) if ENABLE_ATTACHMENTS else ()
            prepare_attachment_references(text, inputs, display_labels=attachment_labels)
        except (OSError, ValueError) as exc:
            self.__dict__.setdefault("_input_errors", {})[session_id] = InputBudgetResult(False, str(exc))
            return False
        if not text and not inputs:
            return False
        if inputs:
            try:
                model = resolve_for_purpose(self.config, "genesis", session_model_key=session.model_key)
            except ValueError as exc:
                self.__dict__.setdefault("_input_errors", {})[session_id] = InputBudgetResult(False, str(exc))
                return False
            budget = validate_model_inputs(model, inputs)
            if budget.allowed and model.input_limits:
                with session.transcript.lock:
                    history = list(session.api_messages) + [
                        user_message_api(restore_queued_message(entry), queued_message_model_text(entry))
                        for entry in session.queued_messages if queued_message_has_content(entry)
                    ]
                budget = validate_conversation_inputs(model, inputs, history,
                    int(self.config.request_option("max_history_images", 6)))
            if not budget.allowed:
                self.__dict__.setdefault("_input_errors", {})[session_id] = budget
                return False
        try:
            prepared = prepare_user_message(
                session, text, inputs, speaker=self._capture_user_speaker(session),
                store=self.__dict__.get("store"), attachment_labels=attachment_labels,
            )
        except (OSError, ValueError) as exc:
            self.__dict__.setdefault("_input_errors", {})[session_id] = InputBudgetResult(False, str(exc))
            return False
        origins = prepared.source_locations or merge_source_locations(session.run_source_locations)
        display_text = "\n".join(block.text for block in prepared.message.blocks if block.kind == "text")
        with session.transcript.lock:
            if len(session.queued_messages) >= _QUEUED_MESSAGE_LIMIT:
                self._input_errors[session_id] = InputBudgetResult(False, "Message queue is full")
                return False
            session.queued_messages.append(
                {
                    "id": uuid.uuid4().hex,
                    "text": display_text,
                    "mode": "followup" if card_action_id else mode if mode in ("steer", "followup") else "steer",
                    "card_action_id": str(card_action_id or "")[:256],
                    "created_at": time.time(),
                    "speaker": prepared.message.speaker,
                    "message": prepared.message.to_dict(),
                    "model_text": prepared.model_text,
                    "source_locations": merge_source_locations(origins),
                    "attachment_roots": prepared.attachment_roots,
                }
            )
            session.mark_updated()
            session.transcript.version += 1
        self.__dict__.setdefault("_input_errors", {}).pop(session_id, None)
        self._save_queued_state(session)
        # A worker may finish while local evidence is being prepared. It will
        # already have checked its queue, so complete that handoff here.
        if (not self.is_running(session_id) and not session.has_pending_interaction()
                and session.run_status not in {"cancelled", "interrupted", "error"}):
            self._deliver_queued_messages(session)
        return True

    def steer_subagent(self, session: Session, text: str) -> None:
        """Queue instructions from the delegating agent; the running subagent takes them at its next step."""
        prepared = prepare_user_message(session, text, (), speaker=self._capture_user_speaker(session),
                                        store=self.__dict__.get("store"))
        with session.transcript.lock:
            session.queued_messages.append({
                "id": uuid.uuid4().hex,
                "text": text,
                "mode": "steer",
                "card_action_id": "",
                "created_at": time.time(),
                "source": "parent",
                "speaker": prepared.message.speaker,
                "message": prepared.message.to_dict(),
                "model_text": prepared.model_text,
                "source_locations": [],
                "attachment_roots": prepared.attachment_roots,
            })
            session.mark_updated()
            session.transcript.version += 1
        self._save_queued_state(session)

    def _save_queued_state(self, session: Session) -> None:
        """An accepted in-memory queue mutation must not be submitted twice."""
        try:
            self.store.save(session)
        except (OSError, sqlite3.Error) as exc:
            logger.warning("Unable to save queued conversation state: %s", exc)

    def pop_queued_message(self, session_id: str, message_id: str) -> dict | None:
        """Claim an entry for editing atomically against worker-side delivery."""
        session = self.get_session(session_id)
        if session is None or self.conversation_execution_error(session_id):
            return None
        with session.transcript.lock:
            for index, entry in enumerate(session.queued_messages):
                if entry.get("id") == message_id:
                    claimed = deepcopy(entry)
                    session.queued_messages.pop(index)
                    if entry.get("card_action_id"):
                        action_id = str(entry["card_action_id"])
                        record = RunActivityResult(
                            key="card-queue:" + action_id, session_id=session.id, title=session.display_title,
                            status="cancelled", message="Card task removed from queue",
                            started_at=float(entry.get("created_at", 0)), finished_at=time.time(),
                            revision="cancelled:" + message_id, card_action_id=action_id,
                        )
                        session.card_action_results[action_id] = record.card_result_dict()
                    session.mark_updated()
                    session.transcript.version += 1
                    break
            else:
                return None
        self._save_queued_state(session)
        return claimed

    def steer_queued_message(self, session_id: str, message_id: str) -> bool:
        """把排队消息升级为 steer(引导): 当前回合的下个工具边界注入。

        回合恰好已结束时直接把队列作为新回合投递, 保证"推入"立即生效。
        """
        session = self.get_session(session_id)
        if session is None:
            return False
        if self.conversation_execution_error(session_id):
            return False
        changed = False
        with session.transcript.lock:
            for entry in session.queued_messages:
                if entry.get("id") == message_id:
                    if entry.get("card_action_id"):
                        return False  # A card must retain its own run/result.
                    entry["mode"] = "steer"
                    session.transcript.version += 1
                    changed = True
                    break
        if not changed:
            return False
        self._save_queued_state(session)
        if not self.is_running(session_id):
            self._deliver_queued_messages(session)
        return True

    def revoke_queued_message(self, session_id: str, message_id: str) -> bool:
        session = self.get_session(session_id)
        if session is None:
            return False
        with session.transcript.lock:
            card_request = next((entry for entry in session.queued_messages
                                 if entry.get("id") == message_id and entry.get("card_action_id")), None)
            kept = [
                entry
                for entry in session.queued_messages
                if entry.get("id") != message_id
            ]
            if len(kept) == len(session.queued_messages):
                return False
            session.queued_messages = kept
            session.transcript.version += 1
            if card_request:
                action_id = str(card_request["card_action_id"])
                record = RunActivityResult(
                    key="card-queue:" + action_id, session_id=session.id, title=session.display_title,
                    status="cancelled", message="Card task removed from queue",
                    started_at=float(card_request.get("created_at", 0)), finished_at=time.time(),
                    revision="cancelled:" + message_id, card_action_id=action_id,
                )
                session.card_action_results[action_id] = record.card_result_dict()
        session.mark_updated()
        self._save_queued_state(session)
        return True

    def _append_queued_messages(self, session: Session, *, include_cards=True) -> bool:
        """Drain ordinary messages in batches; each card occupies one run."""
        if self.conversation_execution_error(session.id):
            return False
        with session.transcript.lock:
            queued = [
                entry
                for entry in session.queued_messages
                if queued_message_has_content(entry)
            ]
            if not queued:
                session.queued_messages = []
                return False
            if queued[0].get("card_action_id"):
                if not include_cards:
                    return False
                count = 1
            else:
                count = next((index for index, entry in enumerate(queued)
                              if entry.get("card_action_id")), len(queued))
            remainder, queued = queued[count:], queued[:count]
            messages = [restore_queued_message(entry) for entry in queued]
            if any(not queued_message_sources_available(message) for message in messages):
                for entry in queued:
                    entry["delivery_error"] = "An attachment file is unavailable. Remove or replace it before sending."
                session.transcript.version += 1
                self.__dict__.setdefault("_input_errors", {})[session.id] = InputBudgetResult(
                    False, "An attachment file is unavailable. Remove or replace it before sending.")
                return False
            if any(block.kind in {"image", "file"} for message in messages for block in message.blocks):
                try:
                    model = resolve_for_purpose(self.config, "genesis", session_model_key=session.model_key)
                except ValueError as exc:
                    for entry in queued:
                        entry["delivery_error"] = str(exc)
                    session.transcript.version += 1
                    self.__dict__.setdefault("_input_errors", {})[session.id] = InputBudgetResult(False, str(exc))
                    return False
                budget = InputBudgetResult(True)
                for message in messages:
                    media = [PendingAttachment(block.path, display_classification=(block.path, "image"))
                             for block in message.blocks if block.kind == "image"]
                    budget = validate_model_inputs(model, media)
                    if not budget.allowed:
                        break
                if budget.allowed:
                    history = list(session.api_messages) + [user_message_api(message, queued_message_model_text(entry))
                                                           for message, entry in zip(messages, queued)]
                    projected = project_messages_for_model(history, supports_vision=model.supports_vision,
                        supports_file_input=model.supports_file_input,
                        max_history_images=int(self.config.request_option("max_history_images", 6)))
                    budget = validate_request_inputs(model, projected)
                if not budget.allowed:
                    for entry in queued:
                        entry["delivery_error"] = budget.reason
                    session.transcript.version += 1
                    self.__dict__.setdefault("_input_errors", {})[session.id] = budget
                    return False
            unfinished_todos = session.unfinished_todos()
            api_messages = []
            for index, (entry, message) in enumerate(zip(queued, messages)):
                model_text = self._activate_explicit_skill(session, queued_message_model_text(entry))
                if index == 0:
                    model_text = self._resume_model_text(
                        session,
                        model_text,
                        unfinished_todos,
                    )
                set_user_message_model_text(message, model_text)
                api_messages.append(user_message_api(message, model_text))
            # Build the complete batch before consuming it. A validation or
            # preparation failure leaves its editable queue entries intact.
            session.queued_messages = remainder
            session.auto_continues = 0
            session._next_card_action_id = str(queued[0].get("card_action_id", "") or "")[:256]
            session.transcript.messages.extend(messages)
            session.api_messages.extend(api_messages)
            origins = merge_source_locations(*(entry.get("source_locations", ()) for entry in queued))
            if origins:
                session.run_source_locations = [dict(value, session_id=session.id, job_id=session.job_id,
                                                     stage_id=session.stage_id) for value in origins]
                session.source_locations = merge_source_locations(session.source_locations, origins)
            title = str(queued[0].get("text", "")).strip() or next(
                (block.name or Path(block.path).stem for block in messages[0].blocks if block.kind in {"image", "file"}), ""
            )
            session.ensure_title_from(title)
            session.mark_updated()
            session.transcript.version += 1
        return True

    def _deliver_queued_messages(self, session: Session) -> None:
        """回合结束后投递排队消息(followup 及边界竞态残留的 steer), 自动开新回合。"""
        if session.has_pending_interaction() or self.conversation_execution_error(session.id):
            return
        with session.transcript.lock:
            if session.__dict__.get("_queued_delivery_active"):
                session.__dict__["_queued_delivery_retry"] = True
                return
            session.__dict__["_queued_delivery_active"] = True
        # Never block the main thread behind a worker that may be waiting for
        # its scene snapshot. A fast worker records another wake-up instead.
        claimed = True
        try:
            while True:
                self._deliver_queued_batch(session)
                with session.transcript.lock:
                    if session.__dict__.pop("_queued_delivery_retry", False):
                        continue
                    session.__dict__["_queued_delivery_active"] = False
                    claimed = False
                    return
        finally:
            if claimed:
                with session.transcript.lock:
                    session.__dict__["_queued_delivery_active"] = False
                    session.__dict__.pop("_queued_delivery_retry", None)

    def _deliver_queued_batch(self, session: Session) -> None:
        """Start at most one queue-owned run while holding the delivery claim."""
        if self.is_running(session.id) or session.run_status == "running":
            return
        if session.has_pending_interaction() or self.conversation_execution_error(session.id):
            return
        if not self._append_queued_messages(session):
            return
        cancel = threading.Event()
        self._begin_chat_run(session)
        try:
            self._start_session_turn(
                session,
                cancel,
                thread_name=f"agent-turn-{session.id[:8]}",
            )
        except Exception as exc:
            if self.is_running(session.id):
                return  # 其他入口已抢先启动新回合; 消息已进入共享会话上下文
            error = f"{type(exc).__name__}: {exc}"
            self._append_terminal_error(session, error)
            self._finish_chat_run(
                session,
                cancel,
                unexpected_error=error,
            )

    def _inject_pending_subagent_events(self, session: Session) -> bool:
        with session.transcript.lock:
            if not session.pending_subagent_events:
                return False
            events = [dict(event) for event in session.pending_subagent_events]
            session.pending_subagent_events = []
            session.api_messages.append(
                {
                    "role": "user",
                    "content": SUBAGENT_EVENT_OBSERVATION
                    + json.dumps(
                        {"subagents": events},
                        ensure_ascii=False,
                    ),
                }
            )
            session.mark_updated()
            session.transcript.version += 1
        return True

    def _start_session_turn(
        self,
        session: Session,
        cancel: threading.Event,
        *,
        thread_name: str,
    ) -> threading.Thread:
        training_error = training_scope.model_submission_error(session)
        if training_error:
            raise RuntimeError(training_error)
        ownership_error = project_execution_error(session, self.get_session)
        if ownership_error:
            raise RuntimeError(ownership_error)
        model_snapshot = deepcopy(resolve_for_purpose(self.config, "genesis", session_model_key=session.model_key))
        model_snapshot = replace(model_snapshot, attachment_uploader=freeze_attachment_uploader())
        parent = self.get_session(session.parent_session_id) if session.parent_session_id else None
        if parent is not None:
            session.usage.mirror_to(parent.usage, session.id)
        search_account = session.search_account if session.parent_session_id else None
        if search_account is None:
            search_account = (parent.search_account if parent is not None and parent.search_account is not None
                              else freeze_search_account())
        reasoning_snapshot = self.config.genesis_reasoning_level(session, model_snapshot)
        if session.companion_squad.get("run_id") != activity_run_id(session):
            self._prepare_companion_squad(session)
            self.store.save(session)
        if threading.current_thread() is threading.main_thread():
            session.reply_interface_locale = role_content_locale()
        thread = threading.Thread(
            target=self._run_for_project,
            args=(session, cancel, project_context.owner_epoch(), model_snapshot, reasoning_snapshot),
            name=thread_name,
            daemon=True,
        )
        with self._sessions_lock:
            if (
                session.id not in self._sessions
                or session.id in self._deleting_ids
            ):
                raise RuntimeError(f"Session {session.id} is unavailable")
            with self._runs_lock:
                existing = self._threads.get(session.id)
                if existing is not None and existing.is_alive():
                    raise RuntimeError(f"Session {session.id} is already running")
                session.search_account = search_account
                self._cancels[session.id] = cancel
                self._threads[session.id] = thread
        requests = getattr(self, "_suggestion_requests", None)
        if requests is not None:
            requests.cancel_sessions((session.id,))
        # 每 run 重置工作区绑定卡片的拒绝记忆(所有 run 都经由本方法启动;
        # 记忆按权限根会话记, 子 agent 的 run 启动不会清掉根会话的标记)。
        self.workspace_bind_gate.reset(session.id)
        # 本 run 的记忆系统消息: 已批准条目 + 工作区 AGENTS.md, 回合内不再变化。
        session.memory_prompt = self.memory.system_prompt(session)
        session.scene_prompt = self._scene_prompt()
        thread.start()
        return thread

    def _scene_prompt(self) -> str:
        """场景状态头: 在主线程采集一次 (UI 线程直接读, 工作线程排队等待有限时长)。

        任何失败 (无 Blender、timer 已停、超时) 都只让本 run 不带场景头, 不阻断启动。
        """
        settings = self.config.scene_context_settings()
        if not settings["enabled"]:
            return ""
        try:
            from ....timer import Timer
            from ....utils import get_addon_version_str

            capture = Timer.wait_run(capture_scene_snapshot, timeout=_SCENE_SNAPSHOT_TIMEOUT_SECONDS)
            snapshot = capture(get_addon_version_str())
        except Exception as exc:
            logger.debug("Scene snapshot unavailable for this run: %s", exc)
            return ""
        return render_scene_prompt(snapshot, max_chars=settings["max_prompt_chars"])

    def delete_message(self, session_id: str, message_index: int) -> bool:
        """删除一条消息并重建模型记忆。会话运行中拒绝删除。"""
        session = self.get_session(session_id)
        if (
            session is None
            or self.is_running(session_id)
            or session.has_pending_interaction()
        ):
            return False
        with session.transcript.lock:
            messages = session.transcript.messages
            if not (0 <= message_index < len(messages)):
                return False
            messages.pop(message_index)
            session.rebuild_api_messages()
            session.transcript.version += 1
        requests = getattr(self, "_suggestion_requests", None)
        if requests is not None:
            requests.cancel_sessions((session.id,))
        session.mark_updated()
        self.store.save(session)
        return True

    def retry_message(self, session_id: str, message_index: int) -> bool:
        """保留指定用户消息并截断后续记录，然后原样重启该回合。"""
        session = self.get_session(session_id)
        if (
            session is None
            or self.is_running(session_id)
            or session.run_status == "running"
            or session.has_pending_interaction()
        ):
            return False
        if self.conversation_execution_error(session_id):
            return False
        with session.transcript.lock:
            messages = session.transcript.messages
            if (
                not (0 <= message_index < len(messages))
                or messages[message_index].role != "user"
            ):
                return False
            # Retry belongs to this exact message, not the latest run or draft.
            session._next_card_action_id = messages[message_index].card_action_id
            del messages[message_index + 1 :]
            session.queued_messages.clear()
            session.pending_subagent_events.clear()
            session.todos.clear()
            session.rebuild_api_messages()
            session.transcript.version += 1
        session.mark_updated()
        if session.kind == "subagent":
            self.subagents.begin_run(session)
        else:
            self._begin_chat_run(session)

        cancel = threading.Event()
        try:
            self._start_session_turn(
                session,
                cancel,
                thread_name=(
                    f"subagent-{session.id[:8]}"
                    if session.kind == "subagent"
                    else f"agent-turn-{session.id[:8]}"
                ),
            )
        except Exception as exc:
            if session.kind == "subagent":
                self.subagents.complete(
                    session,
                    cancel,
                    error=f"{type(exc).__name__}: {exc}",
                )
            elif not self.is_running(session.id):
                error = f"{type(exc).__name__}: {exc}"
                self._append_terminal_error(session, error)
                self._finish_chat_run(
                    session,
                    cancel,
                    unexpected_error=error,
                )
            return False
        return True

    def stop(self, session_id: str) -> bool:
        """Signal the run and every running subagent it owns; True when any run was signalled.

        Stopping follows ownership: subagents started by this session, or by one
        of its subagents, stop with it instead of continuing to change the scene
        or spend in the background. The owner is signalled before its subagents
        are listed, so a subagent registered later sees ``run_stopped`` instead.
        Each worker still finishes its current operation and reports its own
        cancelled result to its parent.
        """
        session = self.get_session(session_id)
        maintenance = session is not None and session.usage.maintenance_status == "running"
        signalled, stopped = self._signal_run(session_id)
        self._remember_stop([identifier for identifier in stopped if not (maintenance and identifier == session_id)])
        return signalled

    def _signal_run(self, session_id: str) -> tuple[bool, list[str]]:
        """Signal the run and its running subagents (see stop); returns whether any run was
        signalled and the ids of the runs signalled."""
        with self._runs_lock:
            owner = self._cancels.get(session_id)
        cancels = [owner] if owner is not None else []
        if owner is not None:
            owner.set()
        owned = [child.id for child in self.list_subagents(session_id, recursive=True)]
        with self._runs_lock:
            stopped = [identifier for identifier in (session_id, *owned) if identifier in self._cancels]
            cancels.extend(self._cancels[child_id] for child_id in owned if child_id in self._cancels)
        for cancel in cancels:
            cancel.set()
            cancel_active_stream(cancel)
        return bool(cancels), stopped

    def pause_for_file_switch(self) -> None:
        """Another file is opening: running chats pause and continue when their file is open again.

        Called on Blender's main thread by the load handler. Subagents stop with
        their chat. When the chat's file is open again, its scene changes that
        were not saved before the switch are checked first (see continue_ready_tasks).
        """
        with self._runs_lock:
            running = list(self._cancels)
        for session_id in running:
            session = self.get_session(session_id)
            if session is None or session.kind != "chat":
                continue
            if session.usage.maintenance_status != "running":
                session.paused_for_file_switch = True
            self._signal_run(session_id)

    def _remember_stop(self, session_ids: list[str]) -> None:
        """Save that the user stopped these runs: an exit before they settle is no interruption,
        so they are not continued automatically after a restart."""
        now = time.time()
        for identifier in session_ids:
            session = self.get_session(identifier)
            if session is None:
                continue
            with session.transcript.lock:
                session.stop_requested_at = now
                session.mark_updated()
            try:
                self.store.save(session)
            except (OSError, sqlite3.Error):
                logger.exception("Cannot save the stop request of conversation %s", identifier[:8])

    def continue_after_checkpoint(self, session_id: str, text: str) -> bool:
        """Continue a run that paused at its round checkpoint, as the user asking to continue.

        ``text`` is the user's visible message. The next run gets the same
        round budget again; the resume note tells the model it was a pause.
        """
        session = self.get_session(session_id)
        if session is None or session.kind != "chat" or session.paused_round_checkpoint() is None:
            return False
        # A squad resumes the paused task with the same duties (see _prepare_companion_squad).
        session.__dict__[CHECKPOINT_CONTINUE_KEY] = text
        if self.send(session_id, text):
            return True
        session.__dict__.pop(CHECKPOINT_CONTINUE_KEY, None)
        return False

    def continue_ready_tasks(self, label: str, *, now: float | None = None) -> tuple[str, ...]:
        """Continue chats whose blocker is gone, as if the user pressed "Continue task".

        Called on the main thread about every two seconds. A chat qualifies when it
        was interrupted by an exit or a file switch, or paused on its balance, its
        credentials or a busy service (``Session.auto_continue_reason``), belongs to
        the open file, and has not used up its automatic continuations. An
        interrupted chat whose scene changes are probably missing or uncertain
        waits for the user instead. ``label`` is the visible, localized
        continuation message.
        """
        now = time.time() if now is None else now
        with self._auto_continue_lock:
            if self._auto_continue_candidates is None:
                self._auto_continue_candidates = {
                    session.id for session in self._all_sessions()
                    if indexed_text(session, "auto_continue", session.auto_continue_reason)}
            candidates = tuple(self._auto_continue_candidates)
        settled: set[str] = set()
        started: list[str] = []
        for session_id in candidates:
            session = self.get_session(session_id)
            if session is None:
                settled.add(session_id)
                continue
            if self.is_running(session_id):
                continue  # A run that just paused is still finishing; look again when it is done.
            reason = session.auto_continue_reason()
            if (not reason or session.has_pending_interaction()
                    or session.auto_continues >= _AUTO_CONTINUE_LIMITS[reason]
                    or (reason in _REOPEN_REASONS
                        and now - float(session.finished_at or 0.0) > _INTERRUPTED_RESUME_WINDOW_SECONDS)):
                settled.add(session_id)
                continue
            if not self.session_matches_current_project(session_id) or not self._blocker_gone(session, reason, now):
                continue
            if reason in _REOPEN_REASONS and self._hold_for_recovery(session):
                settled.add(session_id)  # Changes are probably missing or uncertain: the user continues.
                continue
            if self.continue_automatically(session_id, label):
                settled.add(session_id)
                started.append(session_id)
        if settled:
            with self._auto_continue_lock:
                self._auto_continue_candidates -= settled
        return tuple(started)

    def _hold_for_recovery(self, session: Session) -> bool:
        """Before an interrupted chat continues by itself, check its scene changes in the
        call journal; when some are probably missing or uncertain, pause it for the user."""
        findings = self._reconcile_interrupted_calls(session)
        if not findings:
            return False
        with session.transcript.lock:
            session.recovery_findings = findings
            self._pause_for_recovery(session, findings)
            session.mark_updated()
            session.transcript.version += 1
        self.store.save(session)
        return True

    def _blocker_gone(self, session: Session, reason: str, now: float) -> bool:
        if reason in _REOPEN_REASONS:
            return True  # Its file is open again.
        checkpoint = session.paused_round_checkpoint()
        if checkpoint is None:
            return False
        waited = now - checkpoint.paused_at
        if reason == "service_busy":
            return waited >= _SERVICE_BUSY_RETRY_SECONDS
        try:
            model = resolve_for_purpose(self.config, "genesis", session_model_key=session.model_key)
        except ValueError:
            return False  # Still logged out, or the model is not configured.
        if model_binding(model) != checkpoint.marker:
            return True  # A new login, key or model.
        if reason == "auth":
            return False
        if checkpoint.provider == OFFICIAL_PROVIDER_NAME:
            # The first known balance after the pause is the baseline; an exchange raises it.
            balance = official_balance()
            baseline = self._balance_baselines.get(checkpoint.uid)
            if baseline is None:
                self._balance_baselines[checkpoint.uid] = balance
            elif balance is not None and balance > baseline:
                return True
        return waited >= _QUOTA_RETRY_SECONDS

    def continue_automatically(self, session_id: str, label: str) -> bool:
        """Start a continuation the user did not ask for; it counts toward ``_AUTO_CONTINUE_LIMITS``."""
        session = self.get_session(session_id)
        if session is None or session.kind != "chat":
            return False
        with session.transcript.lock:
            session.auto_continues += 1
        # A squad resumes the paused task's duties (see _prepare_companion_squad).
        session.__dict__[CHECKPOINT_CONTINUE_KEY] = label
        if self.send(session_id, label, automatic=True):
            logger.info("Agent chat continued by itself [session %s]: %s", session_id[:8],
                        session.run_status)
            return True
        session.__dict__.pop(CHECKPOINT_CONTINUE_KEY, None)
        with session.transcript.lock:
            session.auto_continues -= 1
        return False

    def watch_for_auto_continue(self, session_id: str) -> None:
        """Have continue_ready_tasks look at this chat again, e.g. after its run paused."""
        with self._auto_continue_lock:
            if self._auto_continue_candidates is not None:
                self._auto_continue_candidates.add(session_id)

    def retry_now(self, session_id: str) -> bool:
        """End the wait of a round paused on an unavailable model service so it retries at once."""
        session = self.get_session(session_id)
        return session is not None and agent_loop.request_retry_now(session)

    def run_stopped(self, session_id: str) -> bool:
        """True while the session's current run has been asked to stop."""
        with self._runs_lock:
            cancel = self._cancels.get(session_id)
        return cancel is not None and cancel.is_set()

    def answer_question(
        self,
        session_id: str,
        call_id: str,
        answers: object,
    ) -> tuple[bool, str]:
        """Resolve one persisted Question and resume without a new user message."""

        return self._resolve_question(
            session_id,
            call_id,
            answers=answers,
            skipped=False,
        )

    def change_assumed_answer(self, session_id: str, call_id: str, question_id: str,
                              option_id: str, text: str) -> bool:
        """Pick another option for a question the run answered with its recommendation.

        The block records the user's choice, and ``text`` (the visible, localized
        message) tells the model: as steering while the run works, or as a new
        message once it has finished. Only single-choice questions change here.
        """
        session = self.get_session(session_id)
        if session is None:
            return False
        with session.transcript.lock:
            block = next((item for message in session.transcript.messages for item in message.blocks
                          if isinstance(item, QuestionBlock) and item.call_id == call_id
                          and item.status == "assumed"), None)
            question = next((item for item in block.questions if item.get("id") == question_id),
                            None) if block is not None else None
            if (question is None or question.get("multiple")
                    or option_id not in {option.get("id") for option in question.get("options", ())}):
                return False
            previous = deepcopy(block.answers)
            block.answers = [dict(answer, selected_option_ids=[option_id], custom="")
                             if answer.get("question_id") == question_id else answer
                             for answer in block.answers]
            session.mark_updated()
            session.transcript.version += 1
        if self.queue_message(session_id, text, "steer"):
            return True
        with session.transcript.lock:
            block.answers = previous
            session.transcript.version += 1
        return False

    def skip_question(self, session_id: str, call_id: str) -> tuple[bool, str]:
        """Return a structured skipped result and let the Agent reconsider."""

        return self._resolve_question(
            session_id,
            call_id,
            answers=[],
            skipped=True,
        )

    def cancel_question(self, session_id: str, call_id: str) -> tuple[bool, str]:
        """Cancel the paused Agent run while still pairing its tool call."""

        return self._resolve_question(
            session_id,
            call_id,
            answers=[],
            skipped=True,
            cancelled=True,
        )

    def _resolve_question(
        self,
        session_id: str,
        call_id: str,
        *,
        answers: object,
        skipped: bool,
        cancelled: bool = False,
    ) -> tuple[bool, str]:
        session = self.get_session(session_id)
        if session is None or session.kind != "chat":
            return False, "Question session is unavailable"
        training_error = training_scope.model_submission_error(session)
        if training_error and not cancelled:
            return False, training_error
        ownership_error = project_execution_error(session, self.get_session)
        if ownership_error and not cancelled:
            return False, ownership_error
        # The Question block becomes visible a few frames before the yielding
        # worker has necessarily left _threads. Refuse that tiny race rather
        # than start two workers; the next UI frame can submit normally.
        if self.is_running(session_id):
            return False, "Question is still entering the waiting state"

        identifier = str(call_id or "").strip()
        result = ""
        now = time.time()
        with session.transcript.lock:
            pending = session.pending_question()
            if (
                not isinstance(pending, QuestionBlock)
                or pending.call_id != identifier
                or pending.status != "waiting"
            ):
                return False, "Question has already been resolved"
            try:
                normalized = (
                    []
                    if skipped
                    else normalize_question_answers(pending.questions, answers)
                )
            except QuestionValidationError as exc:
                return False, str(exc)

            if skipped:
                result = json.dumps(
                    {
                        "status": "cancelled" if cancelled else "skipped",
                        "message": (
                            "The user cancelled this Agent run."
                            if cancelled
                            else "The user skipped these questions."
                        ),
                    },
                    ensure_ascii=False,
                )
                pending.status = "cancelled" if cancelled else "skipped"
            else:
                result = render_question_result(pending.questions, normalized)
                pending.status = "answered"
            pending.answers = normalized
            pending.result = result
            pending.finished_at = now
            session.api_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": identifier,
                    "content": result,
                }
            )
            session.run_status = "cancelled" if cancelled else "running"
            session.run_error = ""
            session.finished_at = now if cancelled else None
            if cancelled:
                session.final_result = extract_final_assistant_text(session)
            session.mark_updated()
            session.transcript.version += 1
        if not cancelled:
            # Subagents kept working while the user answered; the continuation reads what they finished.
            self._inject_pending_subagent_events(session)
        # Persist the paired tool result before launching the continuation. A
        # host exit after this point is recoverable as an interrupted run.
        self.store.save(session)

        if cancelled:
            self._finish_companion_squad(session, "cancelled")
            self.store.save(session)
            return True, ""

        cancel = threading.Event()
        try:
            self._start_session_turn(
                session,
                cancel,
                thread_name=f"agent-question-resume-{session.id[:8]}",
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._append_terminal_error(session, error)
            self._finish_chat_run(
                session,
                cancel,
                unexpected_error=error,
            )
            return False, error
        return True, ""

    def set_training_live_mode(self, session_id: str, enabled: bool) -> bool:
        """Record explicit user consent to use a configured model for training."""
        session = self.get_session(session_id)
        if session is None or training_scope.scope(session).get("kind") != training_scope.TRAINING_SCOPE:
            return False
        training_scope.set_model_submission(session, enabled)
        self.store.save(session, strict=True)
        return True

    def set_interaction_mode(self, session_id: str, mode: str) -> bool:
        """切换会话交互模式(agent/plan); 运行中或有待处理交互时拒绝。"""

        if mode not in {"agent", "plan"}:
            return False
        session = self.get_session(session_id)
        if (
            session is None
            or session.kind != "chat"
            or self.is_running(session_id)
            or session.has_pending_interaction()
        ):
            return False
        with session.transcript.lock:
            if session.interaction_mode == mode:
                return True
            session.interaction_mode = mode
            session.mark_updated()
            session.transcript.version += 1
        self.store.save(session)
        return True

    def set_team_mode(self, session_id: str, enabled: bool) -> bool:
        """Turn the chat's Team toggle on or off; it applies from the next goal on.

        Off, one hero plans, builds and checks a creation goal; on, the work is
        split among several heroes. A running task keeps the heroes it started with.
        Team and Demo work together: each hero demonstrates on a track of its own.
        """
        session = self.get_session(session_id)
        if session is None or session.kind != "chat":
            return False
        with session.transcript.lock:
            if session.team_mode == enabled:
                return True
            session.team_mode = enabled
            session.mark_updated()
            session.transcript.version += 1
        self.store.save(session)
        return True

    def set_demo_mode(self, session_id: str, enabled: bool) -> bool:
        """Turn the chat's Demo switch on or off, also while a turn runs.

        On, the Agent plays interface work in front of the user at a person's pace
        (demonstrate); nothing is locked, and it works with Team. A running turn
        takes the change from its next step; turning it off while a demo plays
        finishes that demo at once, without its animation.
        """
        session = self.get_session(session_id)
        if session is None or session.kind != "chat" or session.tool_scope or session.training_scope_required:
            return False
        with session.transcript.lock:
            if session.demo_mode == enabled:
                return True
            session.demo_mode = enabled
            session.mark_updated()
            session.transcript.version += 1
        if not enabled:
            DEMO.rush_session(str(session.root_session_id or session.id))
        self.store.save(session)
        return True

    def set_demo_heroes(self, session_id: str, count: int) -> bool:
        """How many heroes the chat's demo puts on stage: 0 lets the task decide, 1–8 is exactly that many.

        A number is also kept as the menu's count (``demo_crew``), which Auto leaves as it is. It applies from the
        next goal on; a running task keeps the heroes it started with.
        """
        session = self.get_session(session_id)
        if session is None or session.kind != "chat" or type(count) is not int or not 0 <= count <= DEMO_MAX_HEROES:
            return False
        with session.transcript.lock:
            if session.demo_heroes == count and (count == 0 or session.demo_crew == count):
                return True
            session.demo_heroes = count
            if count:
                session.demo_crew = count
            session.mark_updated()
            session.transcript.version += 1
        self.store.save(session)
        return True

    def set_generation_placeholder(self, session_id: str, enabled: bool) -> bool:
        """Whether a 3D generation in this chat puts a box in the scene where its model will land."""
        session = self.get_session(session_id)
        if session is None or session.kind != "chat":
            return False
        with session.transcript.lock:
            if session.generation_placeholder == enabled:
                return True
            session.generation_placeholder = enabled
            session.mark_updated()
            session.transcript.version += 1
        self.store.save(session)
        return True

    def set_demo_pace(self, session_id: str, speed: float, step_by_step: bool) -> bool:
        """The chat's demo speed and step-by-step choice; a demo playing now follows at once."""
        session = self.get_session(session_id)
        if session is None or session.kind != "chat" or speed not in DEMO_SPEEDS:
            return False
        with session.transcript.lock:
            if (session.demo_speed, session.demo_step) == (speed, step_by_step):
                return True
            session.demo_speed = speed
            session.demo_step = step_by_step
            session.mark_updated()
            session.transcript.version += 1
        stage = str(session.root_session_id or session.id)
        DEMO.set_session_speed(stage, speed)
        DEMO.set_step_by_step(stage, step_by_step)
        self.store.save(session)
        return True

    def record_guide_outcome(self, session_id: str, call_id: str, outcome: dict) -> bool:
        """Keep what the user did with a guide; the model hears of it before the next message."""
        session = self.get_session(session_id)
        if session is None or not call_id:
            return False
        with session.transcript.lock:
            outcomes = session.guide_outcomes
            outcomes.pop(call_id, None)
            outcomes[call_id] = dict(outcome, at=time.time(), reported=False)
            while len(outcomes) > GUIDE_OUTCOME_LIMIT:
                outcomes.pop(next(iter(outcomes)))
            session.mark_updated()
            session.transcript.version += 1
        if not self.is_running(session_id) and not session.has_pending_interaction():
            self._flush_guide_results(session)
        self.store.save(session)
        return True

    @staticmethod
    def _flush_guide_results(session: Session) -> None:
        """Tell the model once what the user did with its guides.

        Call between runs only (from a finished run or an idle conversation), so the
        note never lands inside a run's tool calls; the next message follows it.
        """
        with session.transcript.lock:
            waiting = [(call_id, outcome) for call_id, outcome in session.guide_outcomes.items()
                       if not outcome.get("reported")]
            if not waiting:
                return
            session.api_messages.append({"role": "user", "content": guide_result_note(waiting)})
            for _call_id, outcome in waiting:
                outcome["reported"] = True
            session.transcript.version += 1

    def set_reply_language(self, session_id: str, language: str) -> bool:
        """Save a conversation preference between turns; children inherit it."""
        session = self.get_session(session_id)
        if (language not in REPLY_LANGUAGES or session is None or session.kind != "chat"
                or self.is_running(session_id) or session.has_pending_interaction()):
            return False
        with session.transcript.lock:
            session.reply_language = language
            session.mark_updated()
            session.transcript.version += 1
        self.store.save(session)
        for child in self._all_sessions():
            if child.kind == "subagent" and child.root_session_id == session.id:
                with child.transcript.lock:
                    child.reply_language = language
                    child.mark_updated()
                self.store.save(child)
        return True

    def set_permission_mode(self, session_id: str, mode: str) -> bool:
        """切换会话权限档位(ask / auto / full), 纯会话级, 不依赖全局设置。

        与交互模式不同, 运行中也允许切换: 档位在每次工具调用前重新读取,
        不改变已暴露的工具列表。活跃的子 agent 同步继承, 保证它们不会比
        父会话更宽松。
        """

        if mode not in PERMISSION_MODES:
            return False
        session = self.get_session(session_id)
        if session is None or session.kind != "chat":
            return False
        with session.transcript.lock:
            changed = session.permission_mode != mode
            if changed:
                session.permission_mode = mode
                session.mark_updated()
                session.transcript.version += 1
        if not changed:
            return True
        self.store.save(session)
        for child in self._all_sessions():
            if child.kind != "subagent" or child.root_session_id != session.id:
                continue
            with child.transcript.lock:
                if child.permission_mode == mode:
                    continue
                child.permission_mode = mode
                child.transcript.version += 1
            self.store.save(child)
        return True

    def approve_plan(self, session_id: str, call_id: str) -> tuple[bool, str]:
        """Approve the pending plan, leave Plan Mode, and resume the turn."""

        return self._resolve_plan(session_id, call_id, action="approve")

    def reject_plan(
        self,
        session_id: str,
        call_id: str,
        feedback: str,
    ) -> tuple[bool, str]:
        """Request plan changes and resume the turn while staying in Plan Mode."""

        feedback = str(feedback or "").strip()
        if not feedback:
            return False, "Revision feedback is required"
        return self._resolve_plan(
            session_id,
            call_id,
            action="reject",
            feedback=feedback,
        )

    def cancel_plan(self, session_id: str, call_id: str) -> tuple[bool, str]:
        """Cancel the paused Agent run while still pairing its tool call."""

        return self._resolve_plan(session_id, call_id, action="cancel")

    def _resolve_plan(
        self,
        session_id: str,
        call_id: str,
        *,
        action: str,
        feedback: str = "",
    ) -> tuple[bool, str]:
        session = self.get_session(session_id)
        if session is None or session.kind != "chat":
            return False, "Plan session is unavailable"
        training_error = training_scope.model_submission_error(session)
        if training_error and action != "cancel":
            return False, training_error
        ownership_error = project_execution_error(session, self.get_session)
        if ownership_error and action != "cancel":
            return False, ownership_error
        # The Plan block becomes visible a few frames before the yielding
        # worker has necessarily left _threads. Refuse that tiny race rather
        # than start two workers; the next UI frame can submit normally.
        if self.is_running(session_id):
            return False, "Plan review is still entering the waiting state"

        identifier = str(call_id or "").strip()
        now = time.time()
        with session.transcript.lock:
            pending = session.pending_plan()
            if (
                not isinstance(pending, PlanBlock)
                or pending.call_id != identifier
                or pending.status != "waiting"
            ):
                return False, "Plan has already been resolved"

            if action == "approve":
                result = render_plan_result("approved")
                pending.status = "approved"
                session.interaction_mode = "agent"
            elif action == "reject":
                result = render_plan_result("rejected", feedback=feedback)
                pending.status = "rejected"
                pending.feedback = feedback
            else:
                result = render_plan_result("cancelled")
                pending.status = "cancelled"
            pending.result = result
            pending.finished_at = now
            session.api_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": identifier,
                    "content": result,
                }
            )
            session.run_status = "cancelled" if action == "cancel" else "running"
            session.run_error = ""
            session.finished_at = now if action == "cancel" else None
            if action == "cancel":
                session.final_result = extract_final_assistant_text(session)
            session.mark_updated()
            session.transcript.version += 1
        # Persist the paired tool result before launching the continuation. A
        # host exit after this point is recoverable as an interrupted run.
        self.store.save(session)

        if action == "cancel":
            self._finish_companion_squad(session, "cancelled")
            self.store.save(session)
            return True, ""

        cancel = threading.Event()
        try:
            self._start_session_turn(
                session,
                cancel,
                thread_name=f"agent-plan-resume-{session.id[:8]}",
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._append_terminal_error(session, error)
            self._finish_chat_run(
                session,
                cancel,
                unexpected_error=error,
            )
            return False, error
        return True, ""

    def save_plan_markdown(self, session_id: str, call_id: str) -> tuple[bool, str]:
        """把一次计划评审的内容导出为 markdown 文件, 记录 saved_path。"""

        session = self.get_session(session_id)
        if session is None:
            return False, "Plan session is unavailable"
        identifier = str(call_id or "").strip()
        target: PlanBlock | None = None
        with session.transcript.lock:
            for message in reversed(session.transcript.messages):
                for block in reversed(message.blocks):
                    if isinstance(block, PlanBlock) and block.call_id == identifier:
                        target = block
                        break
                if target is not None:
                    break
            if target is None:
                return False, "Plan is unavailable"
            title = target.title
            content = target.content

        workspace_root = session.workspace_root
        if workspace_root and Path(workspace_root).is_dir():
            directory = Path(workspace_root) / ".blender_ai" / "plans"
        else:
            directory = Path(self.config.data_dir) / "plans" / session.id
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:48] or "plan"
        filename = f"{slug}-{time.strftime('%Y%m%d-%H%M%S')}.md"
        path = directory / filename
        try:
            directory.mkdir(parents=True, exist_ok=True)
            path.write_text(f"# {title}\n\n{content}\n", encoding="utf-8")
        except OSError as exc:
            return False, str(exc)
        with session.transcript.lock:
            target.saved_path = str(path)
            session.mark_updated()
            session.transcript.version += 1
        self.store.save(session)
        return True, str(path)

    def _run_for_project(self, session: Session, cancel: threading.Event, epoch: int,
                         model_snapshot: ModelOption | None = None,
                         reasoning_snapshot: str | None = None) -> None:
        with session.transcript.lock:
            team_size = sum(1 for hero in session.companion_squad.get("heroes", ()) if hero.get("turn_assigned"))
            automatic, session._next_run_automatic = session._next_run_automatic, False
        timeline = run_timeline.RunTimeline(
            kind=session.kind, owner=session.id, team_size=team_size,
            model_key=model_snapshot.key if model_snapshot is not None else session.model_key)
        if automatic:
            timeline.count("host_continues")
        elif session.kind == "chat":
            # A message of the user starts a new task with a new token allowance (see token_budget)
            # and new appearance checks (see appearance_check).
            self.tokens.reset(session.id)
            appearance_check.ALLOWANCE.reset(session.id)
        with project_context.run_owner(epoch), run_timeline.bound(timeline):
            try:
                self._run(session, cancel, model_snapshot, reasoning_snapshot)
            finally:
                self._record_run_timeline(session, timeline)

    def _record_run_timeline(self, session: Session, timeline: run_timeline.RunTimeline) -> None:
        """Append the settled run's timings for baseline measurement; never fails a run."""
        record = timeline.record(status=session.run_status, error=session.run_error)
        try:
            run_timeline.append(Path(self.config.data_dir) / "metrics" / "agent_runs.jsonl", record)
        except (OSError, TypeError, ValueError) as error:
            logger.debug("Agent run timeline was not written: %s", error)

    def _run(self, session: Session, cancel: threading.Event,
             model_snapshot: ModelOption | None = None,
             reasoning_snapshot: str | None = None) -> None:
        unexpected_error = ""
        outcome: str | None = None
        try:
            from ..speaker_identity import freeze_speaker_identity

            speaker = freeze_speaker_identity(
                self.resolve_speaker_identity(session.id),
                self.store.directory / f"{session.id}.assets" / "speakers",
            )
            outcome = self._run_companion_turn(session, cancel, model_snapshot, speaker, reasoning_snapshot)
        except Exception as e:  # 工作线程兜底: 任何未预期异常都进 transcript
            unexpected_error = f"{type(e).__name__}: {e}"
            logger.exception(
                "Agent worker crashed [session %s]: %s",
                session.id[:8],
                unexpected_error,
            )
            self._append_terminal_error(session, unexpected_error)
            session.transcript.touch()
        finally:
            try:
                waiting_for_user = (
                    outcome == agent_loop.TURN_WAITING_FOR_USER
                    and not cancel.is_set()
                    and not unexpected_error
                    and session.has_pending_interaction()
                )
                if waiting_for_user:
                    self._finish_companion_squad(session, agent_loop.TURN_WAITING_FOR_USER)
                    self.store.save(session)
                    self._notify_chat_waiting(session)
                elif session.kind == "subagent":
                    self.subagents.complete(
                        session,
                        cancel,
                        error=unexpected_error,
                    )
                else:
                    self._finish_chat_run(
                        session,
                        cancel,
                        unexpected_error=unexpected_error,
                    )
            finally:
                self._cleanup_run(session.id, cancel)
                if (
                    session.kind == "chat"
                    and not cancel.is_set()
                    and not self._shutdown_done
                    and outcome != agent_loop.TURN_WAITING_FOR_USER
                ):
                    self._deliver_queued_messages(session)

    def _cleanup_run(self, session_id: str, cancel: threading.Event) -> None:
        current_thread = threading.current_thread()
        with self._runs_lock:
            if self._cancels.get(session_id) is cancel:
                self._cancels.pop(session_id, None)
            if self._threads.get(session_id) is current_thread:
                self._threads.pop(session_id, None)

    def _configure_mcp(self) -> None:
        """Rebuild the MCP server set together with the subprocess runtime env."""
        runtime = MCPRuntime(
            root=self.config.mcp_runtime_dir,
            settings=self.config.mcp_runtime_settings(),
            locale_hint=blender_locale_hint(),
        )
        self.mcp.configure(self.config.mcp_server_configs(), runtime)
        settings = runtime.settings
        managed = {
            "uv_version": str(settings["managed_uv_version"]),
            "node_version": str(settings["managed_node_version"]),
            "download_base_url": str(settings["download_base_url"]),
        }
        if self.runtime_installer is None:
            self.runtime_installer = RuntimeInstaller(runtime, **managed)
        else:
            # Keep any in-flight install state; only refresh sources/versions.
            self.runtime_installer.configure(runtime, **managed)
        components = getattr(self, "component_readiness", None)
        if components is not None:
            components.refresh()

    def install_managed_runtime(self, tool: str, *, restart_errors: bool = True) -> bool:
        """Download a private uv/Node copy; restarts errored stdio servers on success."""
        installer = self.runtime_installer
        if installer is None or self._shutdown_done:
            return False

        def after_install(state: ToolState) -> None:
            if state.state != "installed" or self._shutdown_done or not restart_errors:
                return
            for name, status, _error, _count in self.mcp.statuses():
                if status == "error":
                    self.mcp.restart(name)
            # Refresh the doctor so the panel flips the requirement to "found".
            self.mcp_doctor.run_async(include_network=False)

        return installer.install_async(tool, on_done=after_install)

    def run_mcp_doctor(self, include_network: bool = False) -> bool:
        """Re-run the environment diagnosis on a worker thread."""
        return self.mcp_doctor.run_async(include_network=include_network)

    def _require_no_running_stdio_servers(self, msgid: str) -> None:
        """Raise a translatable error naming the running stdio servers.

        ``msgid`` is a complete sentence with a ``{servers}`` placeholder; the
        two callers each own their own sentence so translators never have to
        assemble fragments.
        """
        running = [
            entry["name"]
            for entry in self.mcp.snapshot()
            if entry["transport"] == "stdio" and entry["status"] in ("starting", "ready")
        ]
        if running:
            raise MCPRuntimeError(msgid, servers=", ".join(running))

    def remove_managed_runtime(self, tool: str) -> None:
        """Delete the private uv/Node copy; refuses while a stdio server may be using it."""
        installer = self.runtime_installer
        if installer is None:
            return
        self._require_no_running_stdio_servers(
            "Stop the running MCP servers ({servers}) before removing a private runtime copy."
        )
        installer.uninstall(tool)
        self._refresh_mcp_doctor_if_used()

    def clear_mcp_runtime_caches(self) -> int:
        """Empty the uv/npm caches; uvx environments live there, so servers must be stopped."""
        installer = self.runtime_installer
        if installer is None:
            return 0
        self._require_no_running_stdio_servers(
            "Stop the running MCP servers ({servers}) before clearing the runtime caches."
        )
        freed = installer.clear_caches()
        self._refresh_mcp_doctor_if_used()
        return freed

    def select_runtime_executable(self, family: str, path: str) -> None:
        """Pin which uvx/npx copy MCP servers use (empty path = automatic)."""
        key = {"uv": "uv_executable", "node": "node_executable"}.get(family)
        if key is None:
            raise MCPRuntimeError("Unknown runtime family: {family}", family=family)
        self.set_mcp_runtime_settings(**{key: path})
        self._refresh_mcp_doctor_if_used()

    def reload_config(self) -> None:
        self.config.reload()
        self.skills.reload()
        self.role_system.reload()
        self._configure_mcp()
        self.mcp.ensure_started_async()
        self._refresh_mcp_doctor_if_used()
        # permissions.json 手工编辑随配置重载一并生效, 不再要求重启 Blender。
        self.tools.reload_permission_policies()

    def _refresh_mcp_doctor_if_used(self) -> None:
        """Re-diagnose after config changes, but only once the panel asked for it."""
        if self.mcp_doctor.snapshot()["report"] is not None:
            self.mcp_doctor.run_async(include_network=False)
        components = getattr(self, "component_readiness", None)
        if components is not None:
            components.refresh()

    def mcp_runtime(self) -> MCPRuntime | None:
        return self.mcp.runtime

    def set_mcp_runtime_settings(self, **changes: object) -> None:
        """Persist runtime network settings; affects the next MCP spawn."""
        self.config.set_mcp_runtime_settings(**changes)
        self._configure_mcp()

    def set_web_settings(self, **changes: object) -> None:
        """Persist Agent web tool settings; tools read them on the next call."""

        self.config.set_web_settings(**changes)

    def set_reply_settings(self, **changes: object) -> None:
        """Persist the reply detail and custom instructions; the next model request uses them."""

        self.config.set_reply_settings(**changes)

    def set_creation_settings(self, **changes: object) -> None:
        """Persist the creation method; the next model request uses it."""

        self.config.set_creation_settings(**changes)

    def refresh_skills(self) -> None:
        """Rescan Skill roots without reconnecting MCP servers."""

        self.skills.reload()

    def set_mcp_server_enabled(self, name: str, enabled: bool) -> None:
        """Persist one MCP server's enable flag and apply it immediately.

        Enabling starts the server right away so the user gets feedback (or a
        runtime error to act on) without a separate start click.
        """
        if name not in self.config.mcp_server_configs():
            raise MCPRuntimeError("Unknown MCP server: {name}", name=name)
        self.config.set_mcp_server_enabled(name, enabled)
        self._configure_mcp()
        if enabled:
            self.mcp.start_server(name)
        self._refresh_mcp_doctor_if_used()

    def refresh_roles(self) -> None:
        """Rescan role, command, workflow, and team definitions."""
        self.role_system.reload()

    def set_skill_enabled(self, skill_path: str, enabled: bool) -> None:
        """Persist and apply one Skill's configured enable state."""

        self.skills.set_enabled(skill_path, enabled)

    def deactivate_skill(self, session_id: str, identifier: str) -> bool:
        """The user stopped a skill in this chat; refused while a turn runs."""
        session = self.get_session(session_id)
        if (session is None or self.is_running(session_id) or session.has_pending_interaction()
                or not session.deactivate_skill(identifier)):
            return False
        self.store.save(session)
        return True

    def skill_snapshots(self, session_id: str = "") -> list[dict]:
        """UI snapshot enriched with activation state for the selected session."""

        session = self.get_session(session_id) if session_id else None
        active: dict[str, list[dict]] = {}
        if session is not None:
            with session.transcript.lock:
                for item in session.active_skills:
                    path = str(
                        Path(str(item.get("path", "")))
                        .expanduser()
                        .resolve(strict=False)
                    )
                    active.setdefault(path, []).append(dict(item))

        snapshots = self.skills.snapshot()
        for entry in snapshots:
            path = str(
                Path(str(entry.get("path", "")))
                .expanduser()
                .resolve(strict=False)
            )
            loaded_versions = active.get(path, [])
            current_hash = str(entry.get("content_hash", ""))
            entry["loaded"] = bool(loaded_versions)
            entry["loaded_current"] = bool(current_hash) and any(
                str(item.get("content_hash", "")) == current_hash
                for item in loaded_versions
            )
            entry["loaded_activations"] = sorted(
                {
                    str(item.get("activation", "implicit"))
                    for item in loaded_versions
                }
            )
        return snapshots

    def save_all(self) -> None:
        for session in self._all_sessions():
            self.store.save(session)

    def shutdown(self) -> None:
        if self._shutdown_done:
            return
        self._shutdown_done = True
        if self.remember_project_path in project_context.path_saved_listeners:
            project_context.path_saved_listeners.remove(self.remember_project_path)
        if self.pause_for_file_switch in project_context.file_load_listeners:
            project_context.file_load_listeners.remove(self.pause_for_file_switch)
        requests = getattr(self, "_suggestion_requests", None)
        if requests is not None:
            requests.close()
        # Close before joining workers so a late completion cannot repopulate
        # an already-shut-down service or replay it when Studio is reopened.
        self._activity_records_store().close()
        components = getattr(self, "component_readiness", None)
        if components is not None:
            components.close()
        if hasattr(self, "_outcomes_stop"):
            self._outcomes_stop.set()
            with self._outcomes_lock:
                self._outcomes_pending.clear()
                outcomes_thread = self._outcomes_thread
            if outcomes_thread is not None and outcomes_thread.is_alive():
                outcomes_thread.join(timeout=2)
        self.role_runner.shutdown()
        with self._runs_lock:
            cancels = list(self._cancels.values())
            threads = list(self._threads.values())
        for cancel in cancels:
            cancel.set()
            cancel_active_stream(cancel)
        for thread in threads:
            if thread.is_alive():
                thread.join(timeout=2)
        self.save_all()
        self.mcp.shutdown()
        self.tools.clear_permission_sessions()
