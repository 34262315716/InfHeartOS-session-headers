"""统一暴露/调用 MCP 工具和 Agent 内部工具。"""

from __future__ import annotations

import json
import logging
import math
import threading
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..attachments import (
    AttachmentBindingError,
    AttachmentTransferDetails,
    AttachmentTransferItem,
    bind_attachment_arguments,
)
from ..coding_approval import permission_session_id
from ..llm import ToolCallDraft
from ..mcp import MCPManager, MCPToolResult
from ..sessions import Session
from ..sessions.ownership import execution_error as project_execution_error
from ..project_context import capture_guard
from ..skills import SkillTools
from .generation_tools import GenerationTools
from .notification_tools import NotificationTools
from .plan_tools import PLAN_MODE_TOOL_NAMES, PlanTools
from .question_tools import QuestionTools
from .subagent_tools import SubagentTools
from .todo_tools import TodoTools
from .training_tools import TrainingTools
from .demo_tools import DemoTools
from .guide_tools import GuideTools
from .theme_tools import ThemeTools
from ...approvals import approvals_from
from ...theme_collections import tool_scope as theme_scope
from ...training.tool_scope import INSPECT_TOOL as TRAINING_INSPECT_TOOL, TRAINING_SCOPE
from ...refinement.tool_scope import (
    SCENE_TOOLS, allowed_names, check_call, is_scoped, remember_created_scene, scope,
)

try:
    from ....logger import logger
except (ImportError, ValueError):  # Allow isolated loading in tests/tools.
    logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..attachment_approval import AttachmentTransferApprovalManager
    from ..coding_approval import CodingApprovalManager
    from ..memory.tools import MemoryTools
    from ..workspace_bind import WorkspaceBindGate
    from .mcp_resource_tools import MCPResourceTools
    from .attachment_tools import AttachmentTools
    from .blender_dev_tools import BlenderDevTools
    from .blender_scene import BlenderSceneTools
    from .content_authoring_tools import AgentContentTools
    from .computer_tools import ComputerTools
    from .file_tools import FileTools
    from .shell_tools import ShellTools
    from .web_tools import WebTools


_GENERATION_TOOL_PATTERNS = {
    "IMAGE_GENERATION": (
        "generate_image",
        "image_generate",
        "image_generation",
        "text_to_image",
        "image_to_image",
    ),
    "VIDEO_GENERATION": (
        "generate_video",
        "video_generate",
        "video_generation",
        "text_to_video",
        "image_to_video",
    ),
    "MODEL_GENERATION": (
        "generate_model",
        "model_generate",
        "model_generation",
        "generate_3d",
        "3d_generation",
        "image_to_3d",
        "text_to_3d",
    ),
}


# 可并发的内部工具: 只读、不占 Blender 主线程、不改会话状态。同一批 tool_calls
# 里连续出现时由 agent_loop 并行执行; 写入类 (write_file / edit_file / run_command)、
# 主线程场景工具、子代理与交互屏障工具一律串行, 保证批内顺序语义。
_CONCURRENT_FILE_TOOLS = frozenset({"read_file", "list_directory", "glob_files", "grep_files"})
_CONCURRENT_WEB_TOOLS = frozenset({"web_search", "web_fetch"})
_CONCURRENT_ATTACHMENT_TOOLS = frozenset(
    {"inspect_attachment", "read_attachment", "search_attachment", "list_attachment"}
)
_CONCURRENT_SKILL_TOOLS = frozenset({"skill_search", "skill_read_resource"})
_CONCURRENT_MCP_RESOURCE_TOOLS = frozenset(
    {"mcp_list_resources", "mcp_read_resource", "mcp_list_prompts", "mcp_get_prompt"}
)
# Plan Mode offers only PLAN_MODE_TOOL_NAMES and refuses any other call, so a
# plan never changes anything, even when full access asks for nothing.
_PLAN_MODE_UNAVAILABLE = (
    "This tool is unavailable in Plan Mode. Submit the plan with submit_plan; it runs "
    "once the user approves it. To act directly, the user picks Execute in the "
    "composer's mode menu."
)


@runtime_checkable
class _ScopedSession(Protocol):
    """Session face for scene-conversation tool scoping; test doubles may omit it."""

    tool_scope: dict


@runtime_checkable
class _ModalSession(Protocol):
    """Session face for Plan / Agent interaction modes; test doubles may omit it."""

    interaction_mode: str


def _tool_scope(session: object) -> dict | None:
    return session.tool_scope if isinstance(session, _ScopedSession) else None


def _interaction_mode(session: object) -> str:
    return session.interaction_mode if isinstance(session, _ModalSession) else "agent"


def _external_generation_type(tool: dict | str) -> str:
    if isinstance(tool, dict):
        function = tool.get("function", {})
        name = str(function.get("name") or "")
        description = str(function.get("description") or "")
    else:
        name = str(tool)
        description = ""
    candidate = f"{name} {description}".lower().replace("-", "_")
    for generation_type, patterns in _GENERATION_TOOL_PATTERNS.items():
        if any(pattern in candidate for pattern in patterns):
            return generation_type
    return ""


class AgentToolTurn:
    """一次 Agent 回合的工具上下文。

    只跟踪本回合成功创建（以及之前的运行因提问暂停而留下、仍在运行）、但尚未通过
    wait 返回终态的 subagent。这个集合不持久化，也不是任务注册表；它仅用于防止当前
    Agent 在委派结果返回前提前结束。
    """

    def __init__(
        self,
        router: "AgentToolRouter",
        session: Session,
        cancel: threading.Event,
    ) -> None:
        self._router = router
        self._session = session
        self._cancel = cancel
        # Subagents an earlier run left running or unread (it paused for a question) are waited for too.
        self._pending_subagent_ids: dict[str, None] = dict.fromkeys(router._subagents.unreported_ids(session))

    def get_openai_tools(self) -> list[dict]:
        return self._router.get_openai_tools(self._session)

    def is_concurrent_safe(self, tool_name: str) -> bool:
        return self._router.is_concurrent_safe(self._session, tool_name)

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def has_pending_subagents(self) -> bool:
        return bool(self._pending_subagent_ids)

    def call(
        self,
        tool_name: str,
        arguments_json: str,
        *,
        timeout: float | None = 120.0,
    ) -> MCPToolResult:
        try:
            # Approvals file under the root chat's permissions; this names the asking session.
            with approvals_from(self._session.id):
                result = self._router.call(
                    self._session,
                    tool_name,
                    arguments_json,
                    self._cancel,
                    timeout=timeout,
                )
        except Exception as exc:
            # A provider defect fails this one call; the run, its other calls and
            # the conversation continue, and the model decides what to do next.
            logger.exception("Agent tool %s failed [session %s]", tool_name, self._session.id[:8])
            return MCPToolResult(
                f"The tool {tool_name} failed unexpectedly ({type(exc).__name__}: {str(exc)[:500]}). "
                "Other work in this run continues.",
                is_error=True,
            )
        if tool_name in {"spawn_subagent", "send_subagent"}:
            agent_id = self._router._subagents.spawned_agent_id(result)
            try:
                status = json.loads(result.text).get("status")
            except (AttributeError, TypeError, ValueError):
                status = ""
            if agent_id and status != "busy":
                self._pending_subagent_ids[agent_id] = None
        elif tool_name == "wait_subagents":
            for agent_id in self._router._subagents.terminal_agent_ids(result):
                self._pending_subagent_ids.pop(agent_id, None)
        return result

    def completion_barrier_call(self) -> ToolCallDraft | None:
        """构造运行时 wait 调用；没有待回收任务时返回 None。"""
        if not self._pending_subagent_ids or self._cancel.is_set():
            return None
        arguments = json.dumps(
            {"agent_ids": list(self._pending_subagent_ids)},
            ensure_ascii=False,
        )
        return ToolCallDraft(
            index=0,
            call_id=f"subagent_wait_{uuid.uuid4().hex}",
            name="wait_subagents",
            arguments=arguments,
        )


class AgentToolRouter:
    def __init__(
        self,
        mcp: MCPManager,
        skills: SkillTools,
        subagents: SubagentTools,
        todos: TodoTools,
        generation: GenerationTools | None = None,
        attachment_approval: AttachmentTransferApprovalManager | None = None,
        *,
        project_error: Callable[[Session], str] | None = None,
        notifications: NotificationTools | None = None,
        questions: QuestionTools | None = None,
        plans: PlanTools | None = None,
        files: "FileTools | None" = None,
        shell: "ShellTools | None" = None,
        blender_dev: "BlenderDevTools | None" = None,
        computer: "ComputerTools | None" = None,
        coding_approval: "CodingApprovalManager | None" = None,
        workspace_gate: "WorkspaceBindGate | None" = None,
        content_authoring: "AgentContentTools | None" = None,
        attachments: "AttachmentTools | None" = None,
        blender_scene: "BlenderSceneTools | None" = None,
        web: "WebTools | None" = None,
        memory: "MemoryTools | None" = None,
        mcp_resources: "MCPResourceTools | None" = None,
        training: TrainingTools | None = None,
        guide: GuideTools | None = None,
        demo: DemoTools | None = None,
    ) -> None:
        self._project_error = project_error or project_execution_error
        self._mcp = mcp
        self._skills = skills
        self._subagents = subagents
        self._todos = todos
        self._notifications = notifications
        self._questions = questions
        self._plans = plans
        self._memory = memory
        self._generation = generation
        self._attachment_approval = attachment_approval
        # 内部能力 Provider(文件/shell/Blender 闭环/场景/computer use/web);
        # coding_approval 负责在分发前把会话身份绑到工作线程(Provider 的
        # 审批回调不带 session)。
        self._coding_providers = tuple(
            provider
            for provider in (files, shell, blender_dev, blender_scene, computer, web)
            if provider is not None
        )
        self._files = files
        self._web = web
        self._blender_dev = blender_dev
        self._blender_scene = blender_scene
        self._computer = computer
        self._coding_approval = coding_approval
        # 依赖工作区的 Provider 在构造时显式分组: 未绑定工作区时 workspace_gate
        # 弹卡片引导绑定; BlenderDevTools 不依赖工作区, 不经过网关。
        self._workspace_gated_providers = tuple(
            provider for provider in (files, shell) if provider is not None
        )
        self._workspace_gate = workspace_gate
        self._content_authoring = content_authoring
        self._attachments = attachments
        self._mcp_resources = mcp_resources
        self._themes = ThemeTools()
        self._training = training if training is not None else TrainingTools()
        # Pointing the user at a place is display only; it needs no workspace or approval.
        self._guide = guide
        # A demo edits the scene the way the user would, one undo step per step, in demo mode only.
        self._demo = demo

    def _generation_routing_mode(self, generation_type: str) -> str:
        if self._generation is None:
            return "auto"
        try:
            resolver = self._generation.routing_mode
        except AttributeError:
            return "builtin_first"
        return str(resolver(generation_type))

    @property
    def attachment_approval_manager(self) -> AttachmentTransferApprovalManager:
        if self._attachment_approval is None:
            from ..attachment_approval import AttachmentTransferApprovalManager

            self._attachment_approval = (
                AttachmentTransferApprovalManager.get_instance()
            )
        return self._attachment_approval

    def get_openai_tools(self, session: Session) -> list[dict]:
        if (_tool_scope(session) or {}).get("kind") == theme_scope.KIND:
            allowed = theme_scope.names(session.tool_scope)
            providers = (self._themes, self._generation)
            return [schema for provider in providers if provider is not None
                    for schema in provider.get_openai_tools(session)
                    if schema.get("function", {}).get("name") in allowed]
        if is_scoped(session):
            allowed = allowed_names(session) or frozenset()
            # Build from trusted providers, not the combined MCP list. An
            # external tool using an allowed name must never impersonate one.
            scene_provider = self._training if scope(session).get("kind") == TRAINING_SCOPE else self._blender_scene
            providers = (scene_provider, self._todos, self._questions, self._plans)
            tools = [schema for provider in providers if provider is not None
                     for schema in provider.get_openai_tools(session)
                     if schema.get("function", {}).get("name") in allowed]
            if _interaction_mode(session) == "plan":
                tools = [schema for schema in tools
                         if schema.get("function", {}).get("name") in PLAN_MODE_TOOL_NAMES
                         or (scope(session).get("kind") == TRAINING_SCOPE
                             and schema.get("function", {}).get("name") == TRAINING_INSPECT_TOOL)]
            return tools
        generation_tools = (
            self._generation.get_openai_tools(session) if self._generation else []
        )
        mcp_tools = self._mcp.get_openai_tools()
        if self._generation is not None:
            mcp_tools = [
                schema
                for schema in mcp_tools
                if not (
                    (generation_type := _external_generation_type(schema))
                    and self._generation_routing_mode(generation_type)
                    == "builtin_only"
                )
            ]
        internal_tools = [
            *self._skills.get_openai_tools(session),
            *self._subagents.get_openai_tools(session),
            *self._todos.get_openai_tools(session),
            *(
                self._notifications.get_openai_tools(session)
                if self._notifications is not None
                else []
            ),
            *(
                self._questions.get_openai_tools(session)
                if self._questions is not None
                else []
            ),
            *(
                schema
                for provider in self._coding_providers
                for schema in provider.get_openai_tools(session)
            ),
            *(
                self._content_authoring.get_openai_tools(session)
                if self._content_authoring
                else []
            ),
            *(
                self._attachments.get_openai_tools(session)
                if self._attachments is not None
                else []
            ),
            *(
                self._memory.get_openai_tools(session)
                if self._memory is not None
                else []
            ),
            *(
                self._mcp_resources.get_openai_tools(session)
                if self._mcp_resources is not None
                else []
            ),
            *(
                self._plans.get_openai_tools(session)
                if self._plans is not None
                else []
            ),
            *(
                self._guide.get_openai_tools(session)
                if self._guide is not None
                else []
            ),
            *(
                self._demo.get_openai_tools(session)
                if self._demo is not None
                else []
            ),
        ]
        prefer_builtin = self._generation is not None and any(
            self._generation_routing_mode(generation_type)
            in {"builtin_first", "builtin_only"}
            for generation_type in _GENERATION_TOOL_PATTERNS
        )
        if prefer_builtin:
            tools = [*generation_tools, *internal_tools, *mcp_tools]
        else:
            tools = [*mcp_tools, *internal_tools, *generation_tools]
        if _interaction_mode(session) == "plan":
            tools = [
                schema
                for schema in tools
                if schema.get("function", {}).get("name") in PLAN_MODE_TOOL_NAMES
            ]
        return tools

    def start_turn(
        self,
        session: Session,
        cancel: threading.Event,
    ) -> AgentToolTurn:
        return AgentToolTurn(self, session, cancel)

    def marks_call_start(self, tool_name: str) -> bool:
        """The tool's provider records its start right before running it on Blender's
        main thread (see call_markers), so a call without that record did not run."""
        return bool((self._blender_scene is not None and self._blender_scene.handles(tool_name))
                    or (self._blender_dev is not None and tool_name == "run_python"
                        and self._blender_dev.handles(tool_name)))

    def is_concurrent_safe(self, session: Session, tool_name: str) -> bool:
        """工具可与同批相邻的并发工具同时执行。

        只认由内部 Provider 实际处理的只读工具, 同名外部 MCP 工具不算; 文件
        工具还要求工作区已绑定, 否则并发调用会各弹一张绑定卡片。
        """
        if _tool_scope(session) not in (None, {}):
            return False
        if tool_name in _CONCURRENT_SKILL_TOOLS:
            return self._skills.handles(tool_name)
        if tool_name in _CONCURRENT_ATTACHMENT_TOOLS:
            return self._attachments is not None and self._attachments.handles(tool_name)
        if tool_name in _CONCURRENT_WEB_TOOLS:
            return self._web is not None and self._web.handles(tool_name)
        if tool_name in _CONCURRENT_MCP_RESOURCE_TOOLS:
            return self._mcp_resources is not None and self._mcp_resources.handles(tool_name)
        if tool_name in _CONCURRENT_FILE_TOOLS:
            if self._files is None or not self._files.handles(tool_name):
                return False
            return self._workspace_gate is None or self._workspace_gate.is_bound(session)
        return False

    def clear_permission_session(self, session_id: str) -> None:
        if self._generation is not None:
            self._generation.clear_permission_session(session_id)
        if self._web is not None:
            self._web.clear_session(session_id)
        if self._coding_approval is not None:
            self._coding_approval.clear_session(session_id)

    def clear_permission_sessions(self) -> None:
        if self._generation is not None:
            self._generation.clear_permission_sessions()
        if self._web is not None:
            self._web.clear_sessions()
        if self._coding_approval is not None:
            self._coding_approval.clear_sessions()

    def reload_permission_policies(self) -> None:
        if self._generation is not None:
            self._generation.reload_permission_policies()

    def call(
        self,
        session: Session,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None = 120.0,
    ) -> MCPToolResult:
        if is_scoped(session):
            return self._call_scoped(session, tool_name, arguments_json, cancel, timeout=timeout)
        if _interaction_mode(session) == "plan" and tool_name not in PLAN_MODE_TOOL_NAMES:
            return MCPToolResult(_PLAN_MODE_UNAVAILABLE, is_error=True)
        # Session attachment reads remain available while browsing history.
        # Every executable route checks file ownership before approvals or I/O.
        if self._attachments is None or not self._attachments.handles(tool_name):
            ownership_error = self._project_error(session)
            if ownership_error:
                return MCPToolResult(ownership_error, is_error=True)
        if self._skills.handles(tool_name):
            return self._skills.call(
                session,
                tool_name,
                arguments_json,
                cancel,
                timeout=timeout,
            )
        if self._subagents.handles(tool_name):
            return self._subagents.call(
                session,
                tool_name,
                arguments_json,
                cancel,
                timeout=timeout,
            )
        if self._todos.handles(tool_name):
            return self._todos.call(
                session,
                tool_name,
                arguments_json,
                cancel,
                timeout=timeout,
            )
        if self._notifications is not None and self._notifications.handles(tool_name):
            return self._notifications.call(
                session,
                tool_name,
                arguments_json,
                cancel,
                timeout=timeout,
            )
        if self._questions is not None and self._questions.handles(tool_name):
            # Valid Question calls are intercepted by agent_loop so they can
            # yield the worker and persist a continuation boundary. Reaching
            # the synchronous router path is always a runtime integration bug.
            return MCPToolResult(
                "Question could not enter the interactive waiting state",
                is_error=True,
            )
        if self._plans is not None and self._plans.handles(tool_name):
            # Valid submit_plan calls are intercepted by agent_loop so they can
            # yield the worker and persist a continuation boundary. Reaching
            # the synchronous router path is always a runtime integration bug.
            return MCPToolResult(
                "Plan submission could not enter the interactive waiting state",
                is_error=True,
            )
        if self._attachments is not None and self._attachments.handles(tool_name):
            return self._attachments.call(
                session,
                tool_name,
                arguments_json,
                cancel,
                timeout=timeout,
            )
        if self._memory is not None and self._memory.handles(tool_name):
            return self._memory.call(
                session,
                tool_name,
                arguments_json,
                cancel,
                timeout=timeout,
            )
        if self._mcp_resources is not None and self._mcp_resources.handles(tool_name):
            return self._mcp_resources.call(
                session,
                tool_name,
                arguments_json,
                cancel,
                timeout=timeout,
            )
        if self._guide is not None and self._guide.handles(tool_name):
            return self._guide.call(session, tool_name, arguments_json, cancel, timeout=timeout)
        if self._demo is not None and self._demo.handles(tool_name):
            return self._demo.call(session, tool_name, arguments_json, cancel, timeout=timeout)
        for provider in self._coding_providers:
            if provider.handles(tool_name):
                return self._call_coding_provider(
                    provider,
                    session,
                    tool_name,
                    arguments_json,
                    cancel,
                    timeout=timeout,
                )
        if self._generation and self._generation.handles(tool_name):
            bound_arguments = self._bind_file_arguments(
                session,
                arguments_json,
                self._generation.get_file_param_descriptors(tool_name),
                allow_local_paths=True,
            )
            if isinstance(bound_arguments, MCPToolResult):
                return bound_arguments
            return self._generation.call(
                session,
                tool_name,
                bound_arguments,
                cancel,
                timeout=timeout,
            )
        if self._content_authoring and self._content_authoring.handles(tool_name):
            return self._content_authoring.call(
                session,
                tool_name,
                arguments_json,
                cancel,
                timeout=timeout,
            )
        external_generation_type = _external_generation_type(tool_name)
        if (
            external_generation_type
            and self._generation is not None
            and self._generation_routing_mode(external_generation_type)
            == "builtin_only"
        ):
            return MCPToolResult(
                "External generation is disabled by the global generation routing "
                "policy. Use the matching built-in generation tool.",
                is_error=True,
            )
        project_guard = capture_guard()
        if not project_guard():
            return MCPToolResult("The Blender project changed. Review the previous conversation before starting more external tools.", is_error=True)
        gate_error = self._approve_mcp_call(
            session,
            tool_name,
            arguments_json,
            cancel,
            timeout=timeout,
        )
        if gate_error is not None:
            return gate_error
        descriptors = self._mcp.get_file_param_descriptors(tool_name)
        allow_local_paths = self._mcp.allows_local_file_paths(tool_name)
        if not allow_local_paths:
            approval_error = self._approve_remote_attachments(
                session,
                tool_name,
                arguments_json,
                descriptors,
                cancel,
                timeout=timeout,
            )
            if approval_error is not None:
                return approval_error
        bound_arguments = self._bind_file_arguments(
            session,
            arguments_json,
            descriptors,
            allow_local_paths=allow_local_paths,
        )
        if isinstance(bound_arguments, MCPToolResult):
            return bound_arguments
        # Approval and attachment preparation may outlive a File > New/Open.
        # Already submitted external requests retain their old session result;
        # no new external call may inherit a different open Blender file.
        if not project_guard():
            return MCPToolResult("The Blender project changed. The external tool was not submitted.", is_error=True)
        return self._mcp.call(
            tool_name,
            bound_arguments,
            timeout=120.0 if timeout is None else timeout,
        )

    def _call_scoped(self, session: Session, tool_name: str, arguments_json: str,
                     cancel: threading.Event, *, timeout: float | None) -> MCPToolResult:
        denied = check_call(session, tool_name, arguments_json)
        if denied:
            return MCPToolResult(denied, is_error=True)
        ownership_error = self._project_error(session)
        if ownership_error:
            return MCPToolResult(ownership_error, is_error=True)
        if (_interaction_mode(session) == "plan"
                and scope(session).get("kind") != theme_scope.KIND
                and tool_name not in PLAN_MODE_TOOL_NAMES
                and not (scope(session).get("kind") == TRAINING_SCOPE and tool_name == TRAINING_INSPECT_TOOL)):
            return MCPToolResult(_PLAN_MODE_UNAVAILABLE, is_error=True)
        if scope(session).get("kind") == TRAINING_SCOPE and self._training.handles(tool_name):
            return self._training.call(session, tool_name, arguments_json, cancel, timeout=timeout)
        if scope(session).get("kind") == theme_scope.KIND:
            if tool_name in theme_scope.PLAN_TOOLS:
                return self._themes.call(session, tool_name, arguments_json, cancel, timeout=timeout)
            if self._generation is None:
                return MCPToolResult("Generation service is unavailable", is_error=True)
            bound = self._bind_file_arguments(session, arguments_json,
                self._generation.get_file_param_descriptors(tool_name), allow_local_paths=True)
            if isinstance(bound, MCPToolResult):
                return bound
            # Recheck after attachment binding before entering the existing fee approval.
            error = theme_scope.check(session, tool_name, arguments_json)
            if error:
                return MCPToolResult(error, is_error=True)
            try:
                bound = theme_scope.production_arguments(session, tool_name, bound)
            except (ValueError, OSError) as exc:
                return MCPToolResult(str(exc), is_error=True)
            result = self._generation.call(session, tool_name, bound, cancel, timeout=timeout)
            if not result.is_error and tool_name in (*theme_scope.GENERATORS.values(), "get_generation_task"):
                payload = json.loads(result.text)
                if payload.get("task_id"):
                    raw = session.tool_scope
                    raw["submitted_task"] = payload["task_id"]
                    owner = theme_scope.service(raw)
                    try:
                        owner.record_job(raw["collection_id"], raw["slot_id"], raw["digest"], payload)
                        owner.collect_output(raw["collection_id"], payload["task_id"], payload)
                    except (ValueError, OSError) as exc:
                        # The task already exists in GenerationService/history. Report it
                        # as submitted even when local collection import needs retry.
                        payload["collection_import_error"] = str(exc)
                        return MCPToolResult(json.dumps(payload, ensure_ascii=False))
            return result
        if tool_name in SCENE_TOOLS:
            provider = self._blender_scene
            if provider is None or not provider.handles(tool_name):
                return MCPToolResult("The built-in scene tool is unavailable", is_error=True)
            result = self._call_coding_provider(provider, session, tool_name, arguments_json, cancel, timeout=timeout)
            remember_created_scene(session, tool_name, result)
            return result
        if tool_name == "todo_write" and self._todos.handles(tool_name):
            return self._todos.call(session, tool_name, arguments_json, cancel, timeout=timeout)
        if tool_name in {"question", "submit_plan"}:
            # Agent loop intercepts these approved session-only controls before
            # dispatch, as in ordinary conversations. Never fall back to MCP.
            return MCPToolResult("This control must enter the interactive waiting state", is_error=True)
        return MCPToolResult("The scoped scene tool is unavailable", is_error=True)

    def _call_coding_provider(
        self,
        provider: "FileTools | ShellTools | BlenderDevTools | BlenderSceneTools | ComputerTools | WebTools",
        session: Session,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        """分发编码工具; 调用期间把会话身份绑到审批管理器的当前线程。

        依赖工作区的 Provider 先经 workspace_gate 确保绑定: 未绑定时弹出
        绑定卡片, 用户选定目录后原调用透明继续; 拒绝/超时/取消则直接返回
        错误文案, 不再调 Provider。
        """

        if self._workspace_gate is not None and any(
            provider is gated for gated in self._workspace_gated_providers
        ):
            gate_error = self._workspace_gate.ensure(
                session,
                tool_name,
                cancel,
                timeout=timeout,
            )
            if gate_error is not None:
                return MCPToolResult(gate_error, is_error=True)
        if self._coding_approval is None:
            return provider.call(
                session,
                tool_name,
                arguments_json,
                cancel,
                timeout=timeout,
            )
        with self._coding_approval.bind_call_session(session):
            return provider.call(
                session,
                tool_name,
                arguments_json,
                cancel,
                timeout=timeout,
            )

    def _approve_mcp_call(
        self,
        session: Session,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult | None:
        """外部 MCP 工具按 annotations 分级后走编码审批同一张卡片。

        分级与卡片内容由 CodingApprovalManager 决定(readOnlyHint 直接放行);
        返回 None 表示放行, 否则是给模型的错误结果。
        """

        if self._coding_approval is None:
            return None
        server_name, raw_tool_name = self._mcp.tool_identity(tool_name)
        if not server_name:
            # 未知工具交给 MCP 管理器报错, 不为幻觉出来的工具名弹卡。
            return None
        try:
            self._coding_approval.approve_mcp_call(
                session,
                server_name=server_name,
                tool_name=raw_tool_name or tool_name,
                annotations=self._mcp.tool_annotations(tool_name),
                arguments_json=arguments_json,
                cancel=cancel,
                timeout=120.0 if timeout is None else max(0.0, float(timeout)),
            )
        except RuntimeError as exc:
            return MCPToolResult(str(exc), is_error=True)
        return None

    @staticmethod
    def _bind_file_arguments(
        session: Session,
        arguments_json: str,
        descriptors: dict[str, dict],
        *,
        allow_local_paths: bool,
    ) -> str | MCPToolResult:
        if not descriptors:
            return arguments_json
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
            bound = bind_attachment_arguments(
                arguments,
                descriptors,
                session.resolve_attachment,
                allow_local_paths=allow_local_paths,
            )
        except AttachmentBindingError as exc:
            return MCPToolResult(str(exc), is_error=True)
        return json.dumps(bound, ensure_ascii=False)

    def _approve_remote_attachments(
        self,
        session: Session,
        tool_name: str,
        arguments_json: str,
        descriptors: dict[str, dict],
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult | None:
        remote_params = {
            name
            for name, descriptor in descriptors.items()
            if descriptor.get("transport") == "data_uri"
        }
        if not remote_params:
            return None
        try:
            arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError:
            return None  # 普通参数错误由统一绑定路径报告。
        if not isinstance(arguments, dict):
            return None
        records = []
        seen_ids: set[str] = set()
        for name in remote_params:
            value = arguments.get(name)
            values = value if isinstance(value, list) else [value]
            for item in values:
                if not isinstance(item, str):
                    continue
                record = session.resolve_attachment(item)
                if record is None or record.id in seen_ids:
                    continue
                seen_ids.add(record.id)
                records.append(record)
        if not records:
            return None

        server_name, raw_tool_name = self._mcp.tool_identity(tool_name)
        # 完全访问档位下附件外发不再单独弹卡(旁路放行并写审计)。
        if (
            self._coding_approval is not None
            and self._coding_approval.allows_attachment_upload(
                session,
                f"mcp:{server_name}::{raw_tool_name or tool_name}",
            )
        ):
            return None
        details = AttachmentTransferDetails(
            server_name=server_name,
            tool_name=raw_tool_name or tool_name,
            items=tuple(
                AttachmentTransferItem(
                    name=record.name,
                    mime_type=record.mime_type,
                    size_bytes=record.size_bytes,
                )
                for record in records
            ),
        )
        del timeout  # The chat's run pauses on the card until the user decides or stops it.
        try:
            self.attachment_approval_manager.request_approval(
                details,
                cancel,
                timeout=math.inf,
                session_id=permission_session_id(session),
            )
        except RuntimeError as exc:
            return MCPToolResult(str(exc), is_error=True)
        return None


__all__ = ["AgentToolRouter", "AgentToolTurn"]
