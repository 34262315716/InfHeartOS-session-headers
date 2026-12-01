"""内置 Blender 场景工具 Provider: 官方 blender_mcp 能力的进程内实现。

官方 blender_mcp 是 "MCP 子进程 <-TCP-> Blender 扩展 exec()" 三层结构; 本插件
自身运行在 Blender 进程内, 于是把它的 Blender 侧工具做成与 BlenderDevTools
同一路径的内置 Provider: 不经 MCP 协议、不依赖 uvx / 网络 / 官方扩展。

调用链 (工作线程):
  call() -> 参数校验 (spec.validate_arguments) -> 审批 (coding_approval.approve)
        -> MainThreadRunner.run_deferred(start)     [主线程: 窗口预检 -> handler]
        -> ToolOutcome -> MCPToolResult(text, is_error, images)

requires_window 工具的窗口在主线程预检时解析一次, 经 ToolContext.window 交给
handler (handler 用 context.require_window() 取用, 不再各自解析 + 报错)。

设计约束与 blender_dev_tools.py 相同: 模块顶层不 import bpy; 参数/业务错误
一律返回 is_error=True 的 MCPToolResult, 不向上抛异常。
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from ...mcp import MCPToolResult
from ...visibility.demo import DEMO, StepResult
from ...visibility.crew import CREW
from ...visibility.journal import REPLAY_GUARD
from ..blender_dev_tools import ApprovalCallable, WorkspaceLike
from ..call_identity import current_tool_call
from ..demo_tools import STAGE_STOPPED, call_speaker, demo_mode_on, speaker_actor, stage_tool
from ..call_markers import NOT_RECORDED, call_start_marker
from ..late_results import late_result_receiver, report_still_running
from ..main_thread import (
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_ERROR,
    STATUS_JOB_RUNNING,
    STATUS_STILL_RUNNING,
    STATUS_TIMEOUT,
    DeferredJob,
    Dispatcher,
    MainThreadRunner,
)
from . import (
    action_tools,
    animation_tools,
    blendfile_tools,
    capture_tools,
    data_tools,
    image_review_tools,
    inspect_tools,
    journal_hooks,
    mesh_tools,
    navigate_tools,
    node_tools,
    presence_hooks,
    render_tools,
    refinement_tools,
    runtime,
    scene_settings_tools,
    semantic_tools,
    verification_tools,
)
from .json_types import JsonValue
from .spec import (
    ACTIONS,
    ToolContext,
    ToolOutcome,
    ToolSpec,
    ValidatedArguments,
    validate_arguments,
)

_APPROVAL_TIMEOUT_SECONDS = 120.0
# A staged change names the objects it may touch from its arguments (the player finds them on the main thread).
_MAX_STAGED_NAMES = 24
# While heroes build at once, every name a change gives is checked against the others' objects.
_MAX_CHECKED_NAMES = 256


def _strings(values: JsonValue, found: list[str] | None = None, *, limit: int = _MAX_STAGED_NAMES) -> tuple[str, ...]:
    """Short strings anywhere in a call's arguments, in order: the names it may touch."""
    found = [] if found is None else found
    if len(found) >= limit:
        return tuple(found)
    if isinstance(values, str):
        if 0 < len(values) <= 64 and values not in found:
            found.append(values)
    elif isinstance(values, dict):
        for value in values.values():
            _strings(value, found, limit=limit)
    elif isinstance(values, (list, tuple)):
        for value in values:
            _strings(value, found, limit=limit)
    return tuple(found)


def _intrusion_text(name: str, owner: str, label: str, own: tuple[str, ...]) -> str:
    """Why a hero building at once may not change another hero's object, and what to do instead."""
    yours = (" Yours start with " + ", ".join(own) + ".") if own else ""
    return (f"{name} belongs to {owner} ({label}) in this task; heroes building at once change only their own "
            f"objects, so nothing was changed.{yours} If {owner}'s object needs a change, say so in your reply.")


@runtime_checkable
class _SkillHost(Protocol):
    """Session 上与 Skill 门控相关的最小面; 只读调用方 (测试、smoke) 可能传 None。"""

    active_skills: list[dict]


@runtime_checkable
class _SessionIdentity(Protocol):
    """Session 上标识所属对话的最小面; 视口标记按根会话归属 (子 Agent 记在其根会话下)。"""

    id: str
    root_session_id: str


def active_skill_identifiers(session: object) -> frozenset[str]:
    """会话已激活的 Skill 标识; 非会话对象视为没有激活任何 Skill。"""
    if not isinstance(session, _SkillHost):
        return frozenset()
    return frozenset(
        str(item.get("identifier") or "")
        for item in session.active_skills
        if isinstance(item, dict) and item.get("identifier")
    )


# 顺序即模型看到的顺序 (检查 → 截图 → 导航 → 预览/修改 → 渲染 → 文件摘要 → 关联场景);
# 末尾是 Skill 门控的专业工具, 只在对应 Skill 激活后披露。
ALL_SPECS: tuple[ToolSpec, ...] = (
    *inspect_tools.SPECS,
    *semantic_tools.SPECS,
    *verification_tools.SPECS,
    *capture_tools.SPECS,
    *image_review_tools.SPECS,
    *navigate_tools.SPECS,
    *action_tools.SPECS,
    *render_tools.SPECS,
    *blendfile_tools.SPECS,
    *refinement_tools.SPECS,
    *scene_settings_tools.SPECS,
    *data_tools.SPECS,
    *node_tools.SPECS,
    *animation_tools.SPECS,
    *mesh_tools.SPECS,
)


class BlenderSceneTools:
    """把 ToolSpec 表暴露为 router 可分发的工具 Provider。"""

    def __init__(
        self,
        workspace_for: Callable[[object], WorkspaceLike | None],
        approval: ApprovalCallable | None = None,
        dispatcher: Dispatcher | None = None,
        specs: Sequence[ToolSpec] | None = None,
        disclose_gated_tools: bool = False,
    ) -> None:
        """构造 Provider。

        workspace_for: 会话 -> WorkspaceLike 的解析器; 只有渲染类工具用它
            判定绝对输出路径是否在已绑定工作区内, 其余工具不依赖工作区。
        approval: 审批回调 (CodingApprovalManager.approve), None 表示直接放行。
        dispatcher: 主线程派发注入点; None 时使用 Timer 队列。测试注入同步 dispatcher。
        specs: 覆盖默认工具表 (测试用)。
        disclose_gated_tools: 无视 Skill 门控, 把全部工具都列给调用方。内置 MCP
            服务端用它: 外部客户端没有 Skill 概念, 也没法调用 skill_load。
        """
        self._workspace_for = workspace_for
        self._approval = approval
        self._runner = MainThreadRunner(dispatcher)
        self._disclose_gated_tools = disclose_gated_tools
        table = tuple(specs) if specs is not None else ALL_SPECS
        self._specs: dict[str, ToolSpec] = {spec.name: spec for spec in table}

    # ------------------------------------------------------------------ Provider 协议

    def handles(self, tool_name: str) -> bool:
        return tool_name in self._specs

    def get_openai_tools(self, session: object) -> list[dict]:
        """全部常驻工具, 加上会话已激活 Skill 解锁的门控工具。"""
        if self._disclose_gated_tools:
            return [spec.openai_schema() for spec in self._specs.values()]
        active = active_skill_identifiers(session)
        return [
            spec.openai_schema()
            for spec in self._specs.values()
            if not spec.skill or spec.skill in active
        ]

    def tools_disclosed_by(self, skill: str) -> tuple[str, ...]:
        """由某个 Skill 解锁的工具名 (声明顺序)。"""
        return tuple(spec.name for spec in self._specs.values() if spec.skill == skill)

    def call(
        self,
        session: object,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        spec = self._specs.get(tool_name)
        if spec is None:
            return MCPToolResult(f"Unknown internal tool: {tool_name}", is_error=True)
        try:
            arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError as exc:
            return MCPToolResult(f"Invalid tool arguments (not JSON): {exc}", is_error=True)
        if not isinstance(arguments, dict):
            return MCPToolResult("Invalid tool arguments: expected a JSON object", is_error=True)

        validated = validate_arguments(spec, arguments)
        if isinstance(validated, str):
            return MCPToolResult(validated, is_error=True)

        values = validated.values
        session_id = (str(session.root_session_id or session.id or "")
                      if isinstance(session, _SessionIdentity) else "")
        # The task journal names who changed the scene: the hero whose message holds the call.
        speaker = call_speaker(session, current_tool_call()) if spec.name in journal_hooks.EDIT_TOOLS else {}
        actor = speaker_actor(speaker)
        if actor and session_id:
            # Heroes building at once each change only their own objects.
            intrusion = CREW.intrusion(session_id, actor, _strings(dict(values), limit=_MAX_CHECKED_NAMES))
            if intrusion is not None:
                name, owner = intrusion
                member = CREW.member(session_id, actor)
                return MCPToolResult(_intrusion_text(name, owner.name, owner.label,
                                                     member.parts if member is not None else ()), is_error=True)

        denied = self._request_approval(spec, validated, cancel, timeout)
        if denied is not None:
            return denied

        workspace_root = self._workspace_root(session)
        marker = call_start_marker()
        # A deferred job's reading waits for its result.
        readings: list[journal_hooks.ToolReading] = []

        def start() -> ToolOutcome | DeferredJob[ToolOutcome]:
            # A whole-task replay shows a temporary scene; the tool works on the user's scene.
            REPLAY_GUARD.release()
            # 窗口预检只在主线程做一次; 解析到的窗口经 ToolContext 交给 handler。
            window = None
            if spec.requires_window:
                resolved = runtime.resolve_required_window(spec.name)
                if isinstance(resolved, str):
                    return ToolOutcome.error(resolved)
                window = resolved
            # A call that may change the scene records its start first; without it, it does not run.
            if marker is not None and not marker():
                return ToolOutcome.error(NOT_RECORDED)
            # The viewport shows what the Agent looks at, reads, edits or frames.
            mark = presence_hooks.begin(session_id, spec.name, values, window)
            # The task journal keeps what a change touches, before and after (Demo on or off).
            reading = journal_hooks.before_tool(session_id, spec.name, values, actor=actor, speaker=speaker,
                                                arguments=arguments_json)
            outcome: ToolOutcome | DeferredJob[ToolOutcome] | None = None
            try:
                outcome = spec.handler(values, ToolContext(workspace_root=workspace_root, window=window))
                return outcome
            finally:
                presence_hooks.end(mark, spec.name, outcome if isinstance(outcome, ToolOutcome) else None)
                if isinstance(outcome, ToolOutcome):
                    journal_hooks.after_tool(reading, outcome)
                elif reading is not None and outcome is not None:
                    readings.append(reading)

        # Demo on: a change to the scene goes on stage first, where its hero's pointer shows it and it takes its
        # turn with the other heroes' changes. A call from the main thread (a smoke, a card) runs as it is.
        staged = None
        if (spec.name in journal_hooks.EDIT_TOOLS and session_id and demo_mode_on(session)
                and threading.current_thread() is not threading.main_thread()):
            staged, answer = stage_tool(session, session_id, spec.name, arguments_json, _strings(dict(values)), cancel)
            if answer == "stopped":
                return MCPToolResult(STAGE_STOPPED, is_error=True)

        receiver = late_result_receiver()

        def late(status: str, payload: ToolOutcome | str | None) -> None:
            # Main thread, after this call already returned "still running".
            if readings and status == STATUS_DONE and isinstance(payload, ToolOutcome):
                journal_hooks.after_tool(readings.pop(), payload)
            if receiver is None:
                return
            if status == STATUS_DONE and isinstance(payload, ToolOutcome):
                rendered = _render_outcome(payload, validated.notes)
                receiver(rendered.text, rendered.is_error)
            elif status == STATUS_JOB_RUNNING:
                receiver(_job_running_text(spec), True)
            else:
                receiver(f"Internal error while running {spec.name} on the main thread:\n{payload}", True)

        status, payload = self._runner.run_deferred(start, cancel, spec.timeout_seconds, on_late=late)
        if staged is not None:
            ran = status in {STATUS_STILL_RUNNING, STATUS_JOB_RUNNING} or (
                status == STATUS_DONE and isinstance(payload, ToolOutcome) and not payload.is_error)
            DEMO.report(staged.id, staged.run, StepResult(ran, spec.name))
        if status == STATUS_CANCELLED:
            return MCPToolResult(
                f"Cancelled before {spec.name} reached the Blender main thread; it did not run.",
                is_error=True,
            )
        if status == STATUS_TIMEOUT:
            return MCPToolResult(
                f"Timed out after {spec.timeout_seconds:.0f} s waiting for the busy Blender main "
                f"thread; {spec.name} did not run and will not run later.",
                is_error=True,
            )
        if status == STATUS_STILL_RUNNING:
            report_still_running()
            return MCPToolResult(
                f"{spec.name} is still running on the Blender main thread after "
                f"{spec.timeout_seconds:.0f} s; its result is unknown. Do not call it again: "
                "its result will be added to this conversation when it finishes."
            )
        if status == STATUS_JOB_RUNNING:
            return MCPToolResult(_job_running_text(spec), is_error=True)
        if status == STATUS_ERROR:
            return MCPToolResult(
                f"Internal error while running {spec.name} on the main thread:\n{payload}",
                is_error=True,
            )
        if status != STATUS_DONE:
            return MCPToolResult(
                f"Internal error: unexpected main-thread status {status!r} while running {spec.name}",
                is_error=True,
            )
        if not isinstance(payload, ToolOutcome):
            return MCPToolResult(
                f"Internal error: {spec.name} returned {type(payload).__name__} instead of ToolOutcome",
                is_error=True,
            )
        return _render_outcome(payload, validated.notes)

    # ------------------------------------------------------------------ 内部

    def _workspace_root(self, session: object) -> Path | None:
        try:
            workspace = self._workspace_for(session)
        except Exception:
            return None
        if workspace is None:
            return None
        return workspace.root

    def _request_approval(
        self,
        spec: ToolSpec,
        validated: ValidatedArguments,
        cancel: threading.Event,
        timeout: float | None,
    ) -> MCPToolResult | None:
        """返回 None 表示放行; 拒绝/超时返回 is_error 结果。"""
        if self._approval is None:
            return None
        approval_timeout = _APPROVAL_TIMEOUT_SECONDS
        if timeout is not None:
            approval_timeout = min(approval_timeout, max(0.0, float(timeout)))
        detail = json.dumps(validated.values, ensure_ascii=False)
        request = {
            "action": spec.action,
            "title": spec.approval_title or f"Blender: {spec.name}",
            "detail": detail[: runtime.APPROVAL_DETAIL_CHARS],
            "diff": None,
            "resource": f"blender:{spec.name}",
        }
        if spec.name == action_tools.APPLY_SCENE_CHANGES and not validated.values.get("expected_fingerprint"):
            # A change the user approves is previewed first, so they decide on its exact effect.
            request["preview_before_asking"] = True
        try:
            self._approval(request, cancel, approval_timeout)
        except RuntimeError as exc:
            return MCPToolResult(str(exc), is_error=True)
        return None


def _job_running_text(spec: ToolSpec) -> str:
    return (f"{spec.name} started a Blender background job that was still running when this call "
            "stopped waiting; its result is not tracked. Check the job's output before starting it again.")


def _render_outcome(outcome: ToolOutcome, notes: Sequence[str]) -> MCPToolResult:
    sections: list[str] = []
    if notes:
        sections.append("\n".join(f"[note] {note}" for note in notes))
    if outcome.text:
        sections.append(outcome.text.rstrip("\n"))
    if outcome.data is not None:
        sections.append(runtime.dumps(outcome.data))
    text = "\n".join(sections)
    if not text:
        text = "(image result)" if outcome.images else "(no output)"
    return MCPToolResult(
        runtime.cap_text(text),
        is_error=outcome.is_error,
        images=list(outcome.images),
    )


__all__ = [
    "ACTIONS",
    "ALL_SPECS",
    "BlenderSceneTools",
    "ToolContext",
    "ToolOutcome",
    "ToolSpec",
    "active_skill_identifiers",
]
