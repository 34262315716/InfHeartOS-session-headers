"""单次对话回合: LLM 流式 -> 工具调用 -> 结果回填 -> 再请求, 直到无工具调用。

在会话工作线程中运行。所有 UI 可见状态都写进 session.transcript(持锁 + touch),
模型记忆写进 session.api_messages。cancel 置位后尽快收敛并保留已产出内容。
"""

from __future__ import annotations

import base64
import binascii
from collections import Counter
from copy import deepcopy
import hashlib
import json
import logging
import math
import random
import re
import sqlite3
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, replace
from types import SimpleNamespace
from pathlib import Path
from typing import Callable, Protocol
from urllib.parse import urlsplit

from .squad_collaboration import consume_feedback, report_service_busy, request_turn
from .usage_observation import RequestObservation
from ..usage import ContextSnapshot, RequestUsage
from .. import project_context
from ..llm.headers import resolve_extra_headers
from .activity_records import activity_run_id
from ..language import reply_language_prompt
from ..attachments import AttachmentRecord
from ..attachment_transport import build_attachment_transport
from ..config import AgentConfig, ModelOption
from ..model_capabilities import infer_reasoning_capability, infer_supports_verbosity, resolve_output_token_limit
from ..context_budget import (
    DEFAULT_FOLD_ARGUMENT_MIN_CHARS,
    DEFAULT_FOLD_KEEP_RECENT,
    DEFAULT_FOLD_MIN_CHARS,
    DEFAULT_FOLD_STEP,
    FOLDED_CALL_ERROR,
    CompactionPlan,
    compaction_message,
    digest_summary,
    drop_reasoning_of_turns_without_tools,
    estimate_request_tokens,
    fold_stale_tool_arguments,
    fold_stale_tool_results,
    is_compaction_message,
    is_context_overflow_error,
    plan_compaction,
    render_for_summary,
    repeats_folded_call,
)
from ...model_services.config import resolve_for_purpose
from ...model_services.requests import (GENESIS_RESPONSE_LIMIT_SECONDS, GENESIS_STREAM_IDLE_SECONDS,
                                        ModelRequestError, metered_stream, model_binding, request_text)
from ..input_budget import validate_request_inputs
from ..terminal_errors import output_limit_values, with_error_detail
from ..llm import (
    AttachmentMaterializer,
    LLMError,
    LLMQuotaError,
    OUTPUT_TOKEN_KEYS,
    StreamAccumulator,
    ToolCallDraft,
    build_reasoning_extra_body,
    normalize_output_token_limit,
    preserves_reasoning_content,
    stream_chat,
    stream_responses,
)
from ..messages import (
    DEFAULT_MAX_HISTORY_IMAGES,
    LATE_TOOL_RESULT_OBSERVATION,
    PROVIDER_IMAGE_OBSERVATION,
    SCENE_CHECK_REMINDER_OBSERVATION,
    TODO_REMINDER_OBSERVATION,
    TOOL_IMAGE_OBSERVATION,
    REFERENCE_IMAGE_SUFFIXES,
    build_user_message,
    is_conversation_user_message,
    limit_history_images,
    messages_have_images,
    project_messages_for_model,
)
from ..mcp import MCPImage, MCPToolResult
from ..provider_images import save_provider_images
from ..queued_messages import (is_pending_steer, queued_message_has_content, queued_message_model_text,
                               queued_message_sources_available, restore_queued_message)
from ..user_messages import set_user_message_model_text, user_message_api
from ...core.source_locations import merge_source_locations
from ..outcomes import trusted_result_assets, publish_output_assets
from ..speaker_identity import normalize_speaker, resolve_current_speaker
from ..sessions import Session
from .. import run_timeline, token_budget
from ..creation_strategy import creation_prompt
from ..reply_style import custom_instructions_prompt, native_verbosity, reply_detail_prompt
from . import appearance_check
from .squad_state import capture_tool_evidence, contract_accepted, tool_may_change_scene
from ..call_journal import CallJournal, journal_for
from ..tools import AgentToolRouter, AgentToolTurn
from ..tools.call_identity import bind_tool_call
from ..tools.demo_tools import DEMO_MODE_SYSTEM_PROMPT, demo_mode_on
from ..tools.call_markers import NOT_RECORDED, mark_call_start
from ..tools.late_results import LateToolResult, late_result_pending, receive_late_results
from ..tools.plan_tools import (
    PLAN_MODE_SUBAGENT_SYSTEM_PROMPT,
    PLAN_MODE_SYSTEM_PROMPT,
    SUBMIT_PLAN_TOOL,
    PlanValidationError,
    parse_plan_arguments,
)
from ..tools.question_tools import (
    QUESTION_TOOL,
    QuestionValidationError,
    parse_question_arguments,
    recommended_answers,
    render_question_result,
)
from ..tools.todo_tools import render_persistent_todo_context
from ...refinement.tool_scope import check_call as check_scoped_call
from ...training import tool_scope as training_scope
from ..transcript import (
    CheckpointBlock,
    ErrorBlock,
    FileBlock,
    ImageBlock,
    Message,
    PlanBlock,
    QuestionBlock,
    ReasoningBlock,
    RetryBlock,
    TextBlock,
    ToolCallBlock,
    Transcript,
)

try:
    from ....logger import logger
except (ImportError, ValueError):  # Allow isolated loading in tests/tools.
    logger = logging.getLogger(__name__)

_TOOL_CALL_LIMIT = 32
_TOOL_CALL_TIMEOUT = 120.0
# DeepSeek needs earlier reasoning back only from turns that called tools: its thinking-mode guide
# says a turn's reasoning_content must be passed back when the turn made a tool call and is ignored
# otherwise. Kimi asks for whole assistant messages and decides on its server what to keep.
_REASONING_TOOL_TURNS_ONLY_PROFILES = frozenset({"deepseek", "deepseek_toggle"})
# One appearance check of a scene contract may take this long (see appearance_check).
_APPEARANCE_CHECK_SECONDS = 90.0
# Calls that wait for remote work by design; each returns early on a stop or a new user message.
_LONG_WAIT_TOOL_TIMEOUTS = {"get_generation_task": 630.0, "create_3d_assets": 1830.0}
# Results of calls that outlived their wait, until the next round boundary reports them.
_LATE_RESULTS_KEY = "_late_tool_results"
_LATE_RESULT_CHARS = 4000
_LATE_RESULT_NOTE = "\n\n(Finished after this call stopped waiting.)"
# Delegation changes nothing by itself: each subagent journals its own scene changes.
_UNJOURNALED_TOOLS = frozenset({"spawn_subagent", "send_subagent", "wait_subagents", "cancel_subagent"})
# One multiview generation returns four views (front/left/back/right); keep them all.
_MAX_TOOL_IMAGES = 4
# 单轮请求瞬时故障的自动重发: 次数由插件偏好 agent_max_retries 控制 (无 Blender 时
# 回退 request.max_retries)。等待时间从 request.retry_backoff_seconds 起逐次翻倍,
# 单次不超过 _RETRY_DELAY_CAP_SECONDS, 再乘以随机系数, 让同时失败的请求错开重试;
# 服务端给了 Retry-After 时取较大的一个。
_DEFAULT_MAX_RETRIES = 8
_MAX_OUTPUT_RECOVERIES = 2
_OUTPUT_LIMIT_REASONS = frozenset({"length", "max_tokens", "max_output_tokens"})
# How services refuse a request parameter, such as a generation limit above the model's.
_LIMIT_REFUSAL_STATUSES = frozenset({400, 422})
_OUTPUT_LIMIT_TRUNCATION = (
    "The model reached its output token limit before completing this response. "
    "Reasoning also uses this limit. Increase the model's output limit or reduce reasoning, then retry."
)
_SERVICE_DEFAULT_TRUNCATION = "The model service stopped this reply at its default limit of {tokens} output tokens."
_OUTPUT_RECOVERY_NOTE = (
    "[Response recovery] The previous attempt at this model round exceeded its output limit. "
    "Its reply and tool calls were discarded; none of those tool calls executed. "
    "Continue the original task from the last confirmed tool results. Give a concise reply, "
    "or issue a smaller batch of complete tool calls. Split long code into smaller complete, "
    "valid calls across subsequent rounds. Do not assume any actions from the discarded "
    "attempt happened, do not repeat confirmed work, and do not claim the task is complete "
    "until it has actually been completed."
)
_DEFAULT_RETRY_BACKOFF_SECONDS = 2.0
_RETRY_DELAY_CAP_SECONDS = 60.0
_RETRY_JITTER = (0.5, 1.0)
_RETRY_RANDOM = random.Random()
# A round waits at most this long in backoff (request.retry_budget_seconds). After
# that the run pauses and keeps retrying, each wait twice the last up to a cap,
# until the service answers (request.busy_pause_retry_seconds,
# request.busy_pause_max_interval_seconds). A finite request.busy_pause_limit_seconds
# ends the pause as a checkpoint once reached; 0 disables the pause.
_DEFAULT_RETRY_BUDGET_SECONDS = 300.0
_DEFAULT_PAUSE_RETRY_SECONDS = 120.0
_DEFAULT_PAUSE_LIMIT_SECONDS = math.inf
# Set by request_retry_now() to end the current pause wait early.
_RETRY_NOW_KEY = "_retry_now"
# Pause waits double from busy_pause_retry_seconds up to this (request.busy_pause_max_interval_seconds).
_DEFAULT_PAUSE_MAX_INTERVAL_SECONDS = 600.0
# Every max_tool_rounds rounds a run checks its progress and, unless it is stuck,
# continues on its own, up to this many segments (request.auto_continue_segments).
_DEFAULT_AUTO_SEGMENTS = 5
# A segment is stuck when it has at least this many calls and all failed, or one
# identical call with an identical result makes up half of them.
_STUCK_MIN_CALLS = 4
# Unfinished todos at the end of a turn: remind the model at most this often per run.
_MAX_TODO_REMINDERS = 2
_TODO_REMINDER_CHARS = 300
# 同一批 tool_calls 里连续的并发安全工具 (见 router.is_concurrent_safe) 的最大并发数;
# request.parallel_tool_calls <= 1 关闭。主线程场景工具与写入类工具不受影响。
_DEFAULT_CONCURRENT_TOOL_WORKERS = 4
_INCOMPLETE_REASONING_HISTORY = (
    "Conversation history has an unfinished tool call. Resume its result before continuing."
)


def _reasoning_history_profile(model: ModelOption) -> str:
    """Wire replay requirements are independent of the user's thinking preset."""
    inferred = infer_reasoning_capability(model.model_id).profile
    return inferred if preserves_reasoning_content(inferred) else model.reasoning_profile


def _output_extra_body(
    model: ModelOption, config: AgentConfig, reasoning_level: str, *, input_tokens: int = 0,
    recovery_attempt: int = 0, service_default_tokens: int = 0,
) -> dict:
    """Resolve the same output budget for compaction planning and the wire request.

    ``service_default_tokens`` is where the service stopped this round's attempt
    that was sent without a limit (see ``resolve_output_token_limit``).
    """
    extra = build_reasoning_extra_body(model.extra_body, api_mode=model.api_mode,
        reasoning_profile=model.reasoning_profile, reasoning_level=reasoning_level)
    completion_tokens = (
        True if model.reasoning_preset.startswith("openai_") else
        False if model.reasoning_profile and model.reasoning_profile not in {"openai", "fixed"} else None
    )
    extra = normalize_output_token_limit(extra, api_mode=model.api_mode, model=model.model_id,
        chat_completion_tokens=completion_tokens)
    configured = next((extra[key] for key in OUTPUT_TOKEN_KEYS if key in extra), 0)
    limit = resolve_output_token_limit(model.model_id, max_output_tokens=model.max_output_tokens,
        configured_tokens=configured, context_window=model.context_window, input_tokens=input_tokens,
        recovery_attempt=recovery_attempt, service_default_tokens=service_default_tokens)
    if limit is None:
        return extra
    return normalize_output_token_limit(extra, api_mode=model.api_mode, model=model.model_id,
        chat_completion_tokens=completion_tokens, limit=limit)


@dataclass
class _RoundRecoveryState:
    """One logical round keeps its retry budget across context compactions.

    ``retry_waited`` sums the planned backoff waits. ``paused_for`` sums the
    planned pause waits once backoff is used up, and is None before that.
    ``truncation`` is the round's latest output-limit failure and
    ``service_default_tokens`` where the service stopped an attempt sent without
    a limit: its own default, which recovery then asks to exceed.
    """

    output_recoveries: int = 0
    truncation: LLMError | None = None
    service_default_tokens: int = 0
    network_retries: int = 0
    replay_safe: bool = True
    retry_waited: float = 0.0
    paused_for: float | None = None
    paused_at: float = 0.0
    pause_retries: int = 0


class _ServicePaused(Exception):
    """The model service stayed busy or unavailable through the whole automatic pause."""

    def __init__(self, error: LLMError) -> None:
        super().__init__(str(error))
        self.error = error


def _retry_delay(attempt: int, base: float, retry_after: float | None, jitter: float) -> float:
    """Wait before retry ``attempt`` (1-based): doubling from ``base`` up to the cap, scaled
    by ``jitter``, and never shorter than the server's Retry-After."""
    delay = min(_RETRY_DELAY_CAP_SECONDS, max(0.0, base) * (2 ** (attempt - 1))) * jitter
    return delay if retry_after is None else max(delay, retry_after)


def _retry_wake(session: Session) -> threading.Event:
    """The event request_retry_now() sets to end the current pause wait early."""
    with session.transcript.lock:
        wake = session.__dict__.get(_RETRY_NOW_KEY)
        if wake is None:
            wake = session.__dict__[_RETRY_NOW_KEY] = threading.Event()
        return wake


def _wait_before_retry(cancel: threading.Event, wake: threading.Event | None, seconds: float) -> bool:
    """Wait out one retry delay; True when the run was cancelled meanwhile.

    A stop ends the wait at once; while paused, request_retry_now() sets ``wake``
    to end it early.
    """
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return cancel.is_set()
        if cancel.wait(min(.25, remaining)):
            return True
        if wake is not None and wake.is_set():
            wake.clear()
            return cancel.is_set()


def _call_signature(draft: ToolCallDraft, result_text: str, failed: bool) -> tuple[str, str, str, bool]:
    """What a finished call asked for and got back, for the segment progress check."""
    digest = hashlib.sha256(result_text.encode("utf-8", "replace")).hexdigest()[:16]
    return draft.name, draft.arguments, digest, failed


def _segment_stuck(calls: list[tuple[str, str, str, bool]]) -> bool:
    """A segment made no visible progress: every call failed, or one call kept
    returning the same result for at least half of the segment."""
    if len(calls) < _STUCK_MIN_CALLS:
        return False
    if all(failed for *_call, failed in calls):
        return True
    repeats = Counter(call[:3] for call in calls).most_common(1)[0][1]
    return repeats >= _STUCK_MIN_CALLS and repeats * 2 >= len(calls)


def _todo_reminder_due(session: Session) -> bool:
    """The turn is about to end with unfinished todos and nothing waiting on the user."""
    return (session.interaction_mode != "plan" and bool(session.unfinished_todos())
            and not session.has_pending_interaction() and not session.has_unpaired_api_tool_calls())


def _remind_unfinished_todos(session: Session, response_input: list[dict] | None) -> None:
    """Tell the model which todos are still open; the turn then continues."""
    items = [{"id": item.get("id"), "content": str(item.get("content", ""))[:_TODO_REMINDER_CHARS],
              "status": item.get("status")} for item in session.unfinished_todos()]
    observation = {"role": "user",
                   "content": TODO_REMINDER_OBSERVATION + json.dumps({"todos": items}, ensure_ascii=False)}
    with session.transcript.lock:
        session.api_messages.append(observation)
        if response_input is not None:
            response_input.append(dict(observation))
        session.mark_updated()
    session.transcript.touch()
    run_timeline.count("todo_reminders")


def _scene_check_passed(draft: ToolCallDraft, result_text: str) -> bool:
    """A verify_scene_contract call whose every explicit criterion passed, or all but an
    appearance the runtime could not check."""
    evidence = capture_tool_evidence(run_id="", message_id="", call_id=draft.call_id, tool=draft.name,
                                     status="success", result=result_text, arguments=draft.arguments,
                                     observed_at=time.time(), source="builtin_scene")
    return contract_accepted(evidence.get("contract", {}))


def _appearance_checker(session: Session, config: AgentConfig, model: ModelOption,
                        materializer: AttachmentMaterializer | None,
                        ) -> tuple[ModelOption, AttachmentMaterializer | None] | None:
    """The run's own model when it reads images, otherwise the vision model of Models & Services."""
    if model.supports_vision:
        return model, materializer
    try:
        vision = resolve_for_purpose(config, "recognition")
    except ValueError:
        return None
    return vision, build_attachment_transport(vision, session)


def _check_appearance(session: Session, config: AgentConfig, model: ModelOption,
                      materializer: AttachmentMaterializer | None, result_text: str,
                      image_paths: list[str], cancel: threading.Event, *, message: Message | None = None) -> str:
    """Check a scene contract's visual criteria against its screenshot (see appearance_check)."""
    found = appearance_check.find_contract(result_text)
    criteria = appearance_check.pending_visual(found[2]) if found is not None else []
    if not criteria:
        return result_text
    start, end, payload = found
    if not image_paths:
        payload = appearance_check.mark_unchecked(payload, "No viewport screenshot was available.")
    elif not appearance_check.ALLOWANCE.take(session.root_session_id or session.id):
        payload = appearance_check.mark_unchecked(
            payload, f"This task already used its {appearance_check.MAX_CHECKS_PER_TASK} appearance checks.")
    elif (checker := _appearance_checker(session, config, model, materializer)) is None:
        payload = appearance_check.mark_unchecked(payload, "No model that reads images is set up in Models & Services.")
    else:
        checker_model, checker_materializer = checker
        run_timeline.count("appearance_checks")
        try:
            answer = request_text(
                model=checker_model, messages=appearance_check.request_messages(criteria, image_paths[0]),
                purpose="appearance_check", cancel=cancel, materializer=checker_materializer,
                read_timeout=_APPEARANCE_CHECK_SECONDS, deadline=_APPEARANCE_CHECK_SECONDS, max_chars=8000,
                owner_id=session.id, observer=RequestObservation(session.usage,
                    RequestUsage(uuid.uuid4().hex, message_id=message.message_id if message is not None else "",
                        source_session_id=session.id, run_id=message.run_id if message is not None else "",
                        model_key=checker_model.key, api_mode=checker_model.api_mode, purpose="appearance_check")))
        except (ModelRequestError, TimeoutError, InterruptedError) as exc:
            payload = appearance_check.mark_unchecked(payload, f"The appearance check failed: {exc}")
        else:
            verdicts = appearance_check.parse_verdicts(answer, {item["id"] for item in criteria})
            payload = (appearance_check.mark_unchecked(payload, "The appearance check gave no usable verdict.")
                       if verdicts is None else
                       appearance_check.apply_verdicts(payload, verdicts, checker_model.label or checker_model.key))
    run_timeline.count("appearance_" + payload["appearance_check"]["result"])
    return appearance_check.replace_contract(result_text, (start, end), payload)


def _scene_check_due(session: Session) -> bool:
    """A hero builds this chat's task alone, so it checks the scene itself before finishing.

    A team's reviewer checks instead; plans, subagents and squad observers never build.
    """
    heroes = [hero for hero in session.companion_squad.get("heroes", ()) if hero.get("turn_assigned")]
    return (session.kind == "chat" and session.interaction_mode != "plan"
            and any(hero.get("execution_mode") == "scene" for hero in heroes)
            and not any(hero.get("purpose") == "review" for hero in heroes)
            and not session.has_pending_interaction())


def _remind_scene_check(session: Session, response_input: list[dict] | None) -> None:
    observation = {"role": "user", "content": SCENE_CHECK_REMINDER_OBSERVATION}
    with session.transcript.lock:
        session.api_messages.append(observation)
        if response_input is not None:
            response_input.append(dict(observation))
        session.mark_updated()
    session.transcript.touch()
    run_timeline.count("scene_check_reminders")


def _pause_reason(error: LLMError) -> str:
    """The run waits for something only the user can fix: "balance" or "auth"; "" otherwise.

    The balance refused the request when the service reports insufficient quota;
    the credentials did when it answers HTTP 401. Other refusals stay errors.
    """
    if isinstance(error, LLMQuotaError):
        return "balance"
    if error.status_code == 401:
        return "auth"
    return ""


def request_retry_now(session: Session) -> bool:
    """Make a paused round retry at once; False when no round of the session is paused."""
    with session.transcript.lock:
        last = session.transcript.messages[-1:]
        paused = any(isinstance(block, RetryBlock) and block.paused for message in last for block in message.blocks)
    if paused:
        _retry_wake(session).set()
    return paused


def _round_replay_safe(model: ModelOption, tools: list[dict]) -> bool:
    """Provider-side tools may already have run before a response is truncated."""
    effective_tools = model.extra_body.get("tools", tools)
    if model.extra_body.get("web_search_options") is not None:
        return False
    return effective_tools is None or (
        isinstance(effective_tools, list) and all(
            isinstance(tool, dict) and tool.get("type") == "function" for tool in effective_tools
        )
    )


def _strict_reasoning_history_profile(model: ModelOption, reasoning_level: str) -> str:
    body = build_reasoning_extra_body(model.extra_body, api_mode=model.api_mode,
        reasoning_profile=model.reasoning_profile, reasoning_level=reasoning_level)
    thinking, reasoning = body.get("thinking"), body.get("reasoning")
    disabled = (isinstance(thinking, dict) and thinking.get("type") == "disabled") or (
        isinstance(reasoning, dict) and reasoning.get("effort") == "none")
    return "" if disabled else _reasoning_history_profile(model)


def _concurrent_tool_workers(config: AgentConfig) -> int:
    """``request.parallel_tool_calls``: 相邻只读工具的最大并发数, <= 1 表示逐个执行。"""
    return max(1, int(config.request_option("parallel_tool_calls", _DEFAULT_CONCURRENT_TOOL_WORKERS)))


def _running_block(draft: ToolCallDraft) -> ToolCallBlock:
    return ToolCallBlock(
        call_id=draft.call_id,
        tool_name=draft.name,
        arguments=draft.arguments,
        status="running",
    )


class _ConcurrentToolCalls:
    """把一批 tool_calls 里连续的并发安全工具一起提交, 结果仍按原顺序取用。

    只有 ``tool_turn.call`` 在工作线程上执行; 结果落 transcript / api_messages、
    图片落盘与检查点仍由 run_turn 在原线程按顺序完成, 因此模型看到的消息顺序
    与串行执行完全一致。写入类或主线程工具会打断连续段, 保证批内顺序语义。
    """

    def __init__(self, tool_turn: AgentToolTurn, workers: int, session: Session) -> None:
        self._tool_turn = tool_turn
        self._workers = workers
        self._session = session
        self._futures: dict[str, Future[MCPToolResult]] = {}
        self._blocks: dict[str, ToolCallBlock] = {}

    def submit_run(
        self,
        tool_calls: list[ToolCallDraft],
        start: int,
        message: Message,
        transcript: Transcript,
    ) -> None:
        """从 ``start`` 起的连续并发安全工具至少两个时才并发; 否则留给串行路径。"""
        if self._workers < 2:
            return
        run: list[ToolCallDraft] = []
        for draft in tool_calls[start:]:
            if not self._tool_turn.is_concurrent_safe(draft.name):
                break
            run.append(draft)
        if len(run) < 2:
            return
        with transcript.lock:
            for draft in run:
                block = _running_block(draft)
                self._blocks[draft.call_id] = block
                message.blocks.append(block)
        transcript.touch()
        executor = ThreadPoolExecutor(
            max_workers=min(len(run), self._workers), thread_name_prefix="agent-tool"
        )
        for draft in run:
            self._futures[draft.call_id] = executor.submit(
                copy_context().run, _call_tool, self._tool_turn, self._session, draft,
                _LONG_WAIT_TOOL_TIMEOUTS.get(draft.name, _TOOL_CALL_TIMEOUT)
            )
        # 已提交的调用继续跑完, 线程在最后一个结果返回后退出。
        executor.shutdown(wait=False)

    def block(self, call_id: str) -> ToolCallBlock | None:
        return self._blocks.pop(call_id, None)

    def take(self, call_id: str) -> Future[MCPToolResult] | None:
        return self._futures.pop(call_id, None)


def _call_tool(
    tool_turn: AgentToolTurn,
    session: Session,
    draft: ToolCallDraft,
    timeout: float | None,
    journal: CallJournal | None = None,
) -> MCPToolResult:
    """Run one tool call; an operation that outlives its wait reports back later.

    A call that may change the scene is recorded in ``journal`` before dispatch,
    when it starts on the main thread, and when it ends (see call_journal); it is
    not dispatched when its intent cannot be recorded. A copy of a folded call
    from the request history is never dispatched.
    """
    if repeats_folded_call(draft.arguments):
        return MCPToolResult(FOLDED_CALL_ERROR, is_error=True)
    started = time.monotonic()
    journaled = tool_may_change_scene(draft.name) and draft.name not in _UNJOURNALED_TOOLS
    journal = journal if journaled else None
    try:
        if journal is not None and not journal.intent(session.id, draft.call_id, draft.name):
            return MCPToolResult(NOT_RECORDED, is_error=True)
        with receive_late_results(_late_result_recorder(session, draft, journal)), bind_tool_call(draft.call_id):
            if journal is None:
                return tool_turn.call(draft.name, draft.arguments, timeout=timeout)
            with mark_call_start(lambda: journal.started(session.id, draft.call_id)):
                result = tool_turn.call(draft.name, draft.arguments, timeout=timeout)
            if not late_result_pending():
                journal.finished(session.id, draft.call_id, "error" if result.is_error else "success", result.text)
            return result
    finally:
        run_timeline.add("tool:" + draft.name[:64], time.monotonic() - started)


def _late_result_recorder(session: Session, draft: ToolCallDraft, journal: CallJournal | None = None) -> LateToolResult:
    """Record the result of a call that already returned "still running".

    Called once, usually on the Blender main thread. The transcript block shows
    the actual outcome at once; the model reads it at its next round boundary,
    as an observation linked to the original call rather than a new tool result.
    """
    def record(text: str, is_error: bool) -> None:
        if journal is not None:
            journal.finished(session.id, draft.call_id, "error" if is_error else "success", text)
        with session.transcript.lock:
            session.__dict__.setdefault(_LATE_RESULTS_KEY, []).append({
                "call_id": draft.call_id,
                "tool": draft.name,
                "status": "error" if is_error else "completed",
                "result": text[:_LATE_RESULT_CHARS],
            })
            for message in reversed(session.transcript.messages):
                block = next((item for item in message.blocks if isinstance(item, ToolCallBlock)
                              and item.call_id == draft.call_id), None)
                if block is not None:
                    block.status = "error" if is_error else "success"
                    block.result = text + _LATE_RESULT_NOTE
                    block.finished_at = time.time()
                    break
            session.mark_updated()
        session.transcript.touch()
    return record


def _inject_late_tool_results(session: Session, response_input: list[dict] | None) -> bool:
    """Append late tool results as one observation; never between a call and its result."""
    with session.transcript.lock:
        results = session.__dict__.get(_LATE_RESULTS_KEY)
        if not results or session.has_unpaired_api_tool_calls():
            return False
        session.__dict__[_LATE_RESULTS_KEY] = []
        # Counted here, on the run's own thread; the main thread has no timeline.
        run_timeline.count("late_tool_results", len(results))
        observation = {
            "role": "user",
            "content": LATE_TOOL_RESULT_OBSERVATION + json.dumps({"tool_calls": results}, ensure_ascii=False),
        }
        session.api_messages.append(observation)
        if response_input is not None:
            response_input.append(dict(observation))
        session.mark_updated()
    session.transcript.touch()
    return True


def _pref_max_tool_rounds() -> int:
    """从插件偏好读取每轮工具调用上限；工作线程经主线程读取，失败回退默认值。"""
    try:
        from ....timer import Timer
        from ....utils import get_pref

        value = Timer.wait_run(lambda: int(get_pref().max_tool_rounds))()
        return max(1, int(value))
    except Exception:
        return _TOOL_CALL_LIMIT


def _pref_task_token_limit() -> int:
    """The token limit of one task from the add-on preferences (set in thousands); 0 when none."""
    try:
        from ....timer import Timer
        from ....utils import get_pref

        value = Timer.wait_run(lambda: int(get_pref().agent_task_token_limit))()
        return max(0, int(value)) * 1000
    except Exception:
        return 0


def _task_allowance(session: Session, config: AgentConfig) -> token_budget.TaskAllowance | None:
    """The run's model requests count toward its chat's task (see token_budget)."""
    limit = _pref_task_token_limit()
    if limit <= 0:
        return None
    return token_budget.TaskAllowance(token_budget.budget_for(config.data_dir),
                                      session.root_session_id or session.id, limit)


class _RequestTokens:
    """The token reservation of one model request of a task with a limit (see token_budget).

    Raises ``token_budget.TokenLimitReached`` when the request would pass the
    limit, and an LLMError when the reservation cannot be recorded; the request
    is not sent then.
    """

    def __init__(self, input_tokens: int, output_limit: int) -> None:
        self.input_tokens = input_tokens
        try:
            self._reservation = token_budget.reserve_request(input_tokens + output_limit)
        except (OSError, sqlite3.Error) as error:
            raise LLMError("The task's token use could not be recorded, so the request was not sent.",
                           message_id="The task's token use could not be recorded, so the request was not sent.") from error

    def settle(self, accumulator: StreamAccumulator, *, cancelled: bool, error: BaseException | None) -> None:
        """Settle once the request ended, by what it received; ``error`` is how it failed, if it did."""
        reservation, self._reservation = self._reservation, None
        if reservation is None:
            return
        # The service answered with an HTTP error, or the user stopped the request.
        refused = cancelled or (isinstance(error, LLMError) and error.status_code is not None)
        if accumulator.output_tokens is not None:
            reservation.settle((accumulator.input_tokens or self.input_tokens) + accumulator.output_tokens)
        elif not (accumulator.content or accumulator.reasoning or accumulator.tool_calls):
            if refused or accumulator.error:
                reservation.release()  # Refused by the service, or stopped before any answer.
            else:
                reservation.settle(self.input_tokens)  # No answer, but the input may have been processed.
        elif accumulator.finish_reason:
            reservation.settle(self.input_tokens + _estimated_output_tokens(accumulator))
        # Otherwise the answer broke off with its usage unknown: the whole reservation stays counted.


def _estimated_output_tokens(accumulator: StreamAccumulator) -> int:
    text = accumulator.content + accumulator.reasoning + "".join(
        draft.name + draft.arguments for draft in accumulator.tool_calls)
    return estimate_request_tokens([{"role": "assistant", "content": text}])


def _with_native_verbosity(extra_body: dict, model: ModelOption, config: AgentConfig) -> dict:
    """Send the reply detail as the provider's own verbosity where it is known to be accepted.

    Only OpenAI's API serves it to GPT-5 family models; other endpoints get the
    reply style as a system message only, so an unknown field never fails a request.
    """
    try:
        verbosity = native_verbosity(config.reply_settings()["detail"])
    except AttributeError:  # Lightweight test configs have no reply settings.
        return extra_body
    host = urlsplit(model.base_url or "").hostname or ""
    if not verbosity or host != "api.openai.com" or not infer_supports_verbosity(model.model_id):
        return extra_body
    if model.api_mode == "responses":
        text = extra_body.get("text")
        text = dict(text) if isinstance(text, dict) else {}
        if "verbosity" in text:
            return extra_body
        return {**extra_body, "text": {**text, "verbosity": verbosity}}
    return extra_body if "verbosity" in extra_body else {**extra_body, "verbosity": verbosity}


def _output_token_limit(extra_body: dict, model: ModelOption) -> int:
    """The most tokens the request may generate, for its reservation."""
    limit = next((extra_body[key] for key in OUTPUT_TOKEN_KEYS if isinstance(extra_body.get(key), int)), 0)
    return limit or int(model.max_output_tokens or 0) or 8192


def _pref_max_retries(config: AgentConfig) -> int:
    """从插件偏好读取单轮请求重试次数; 读不到偏好时回退 agent_config.json。"""
    try:
        from ....timer import Timer
        from ....utils import get_pref

        value = Timer.wait_run(lambda: int(get_pref().agent_max_retries))()
    except Exception:
        value = config.request_option("max_retries", _DEFAULT_MAX_RETRIES)
    return max(0, int(value))


class _SuggestionPolicyLike(Protocol):
    """What the loop reads from a suggestion policy (real policy or legacy host shim)."""

    mode: str
    force_minimum: bool


def _pref_suggestion_policy() -> _SuggestionPolicyLike:
    """读取建议策略；后台回合通过主线程桥接 Blender 偏好。"""
    try:
        from ....timer import Timer
        from ....utils import get_pref
        from ...scene_actions.suggestion_policy import policy_from_preferences

        # Convert RNA to a plain immutable policy before leaving Blender's
        # main thread; a preference object must never escape the bridge.
        return Timer.wait_run(lambda: policy_from_preferences(get_pref()))()
    except Exception:
        # If preferences are unavailable, use the same plain default policy.
        # Older hosts without that optional module retain their legacy fallback.
        try:
            from ...scene_actions.suggestion_policy import SuggestionPolicy
            return SuggestionPolicy()
        except Exception:
            # Keep compatibility with lightweight/older test hosts.  The
            # finalizer also reads ``mode`` when Manual policy suppresses chips.
            return SimpleNamespace(mode="auto", force_minimum=False)


def _finalize_assistant_suggestions(session: Session, message: Message,
                                    accumulator: StreamAccumulator, *, force: bool = False,
                                    completed: bool = True) -> None:
    """Persist allowlisted chips and keep their JSON contract out of chat text."""
    from ...scene_actions.suggestions import (
        build_conversation_suggestions,
        build_forced_followup_suggestion,
        strip_structured_suggestion_blocks,
    )
    from ..messages import classify_reference_attachment
    media_kinds = []
    # Asset actions consume media owned by this assistant reply. Input and
    # historical attachments must not masquerade as executable output assets.
    for block in message.blocks:
        path = block.path.strip() if isinstance(block, (ImageBlock, FileBlock)) else ""
        if path:
            media_kinds.append(classify_reference_attachment(path))
        if isinstance(block, ToolCallBlock):
            for item in block.output_assets or ():
                if isinstance(item, dict) and item.get("status", "available") == "available" and item.get("path"):
                    media_kinds.append(classify_reference_attachment(str(item["path"])))
            if block.image_paths:
                media_kinds.append("image")
    # A response that accompanies a tool call is an intermediate turn. Keep a
    # pending Manual request alive until the terminal assistant response so a
    # contextual fallback is not consumed or displayed prematurely.
    pending_explicit = bool(session.suggestion_request_pending) and completed
    policy = _pref_suggestion_policy()
    if policy.mode == "manual" and not pending_explicit:
        parsed = ()
    else:
        parsed = build_conversation_suggestions(
            accumulator.content,
            media_kinds=media_kinds,
            force=(force or pending_explicit),
            goal=session.title or session.task_name,
            workflow_stage=session.stage_id,
            excluded_targets=tuple(item.get("target", "") for item in message.suggestions
                                   if isinstance(item, dict)),
        )
        if not media_kinds:
            # The dispatcher can send conversational requests without a reply
            # asset; every other action requires a durable output payload.
            parsed = tuple(item for item in parsed if item.id == "followup"
                           or (item.id == "write_intent" and item.target))
            if (force or pending_explicit) and (
                    not parsed or all(item.source == "fallback" for item in parsed)):
                reference_kinds = []
                with session.transcript.lock:
                    messages = session.transcript.messages
                    current = next((i for i, value in enumerate(messages) if value is message), len(messages))
                    latest_user = next((value for value in reversed(messages[:current])
                                        if value.role == "user"), None)
                    for block in (latest_user.blocks if latest_user is not None else ()):
                        if not isinstance(block, (ImageBlock, FileBlock)):
                            continue
                        record = session.attachments.get(block.attachment_id)
                        kind = record.kind.strip() if record is not None else ""
                        path = block.path.strip()
                        if kind or path:
                            reference_kinds.append(kind or classify_reference_attachment(path))
                fallback = build_forced_followup_suggestion(
                    accumulator.content, media_kinds=reference_kinds,
                    goal=session.title or session.task_name,
                    workflow_stage=session.stage_id,
                    excluded_targets=tuple(item.get("target", "") for item in message.suggestions
                                           if isinstance(item, dict)),
                )
                parsed = (fallback,) if fallback else ()
    display_text = strip_structured_suggestion_blocks(accumulator.content)
    accumulator.content = display_text
    with session.transcript.lock:
        previous = {(item.get("id"), item.get("target", "")): item
                    for item in message.suggestions}
        # A later tool round must not re-enable a request already clicked. Keep
        # the record object so queued completion callbacks update the visible chip.
        message.suggestions = [previous.get((item.id, item.target), item.to_dict())
                               for item in parsed]
        # The JSON contract is normally in the final text block.  Preserve any
        # earlier prose blocks created around interleaved reasoning segments.
        for block in reversed(message.blocks):
            if isinstance(block, TextBlock):
                block.text = strip_structured_suggestion_blocks(block.text)
                break
        if pending_explicit:
            session.suggestion_request_pending = False
        session.transcript.version += 1


_VISION_SYSTEM_PROMPT = (
    "The conversation contains reference images. Use them to infer scene composition, "
    "proportions, materials, camera, and lighting. Explain uncertainty from hidden geometry. "
    "When Blender screenshot or render tools are available, inspect the result after meaningful "
    "scene changes, compare it with the reference, and make a small number of useful corrections."
)
_HOST_UI_SYSTEM_PROMPT = (
    "You are embedded in InfHeartOS, whose chat UI is attached to the user's current "
    "3D Viewport. Protect that host UI throughout the task. Do not switch or repurpose the "
    "host window, workspace, screen, or Area; do not change the host Area's type or ui_type "
    "to an Image Editor, Node Editor, Render view, or another editor. Do not use workspace- "
    "navigation tools merely as a convenience for inspecting or editing scene data. Prefer "
    "Blender data APIs and context overrides that leave the visible UI unchanged. If a tool "
    "genuinely requires a visible editor, prefer a separate temporary or pop-up window and "
    "keep the host workspace and Area intact; restore any temporary UI state when finished. "
    "For renders, prefer a mode that keeps the user interface unchanged. Only change the "
    "user's visible workspace or editor when the user explicitly asks for that exact navigation."
)
# Execution turns of a chat work without stopping for the user. Plan mode exists to ask, and
# subagents and squad observers answer their parent in a fixed form, so they do not get this.
_AUTONOMY_SYSTEM_PROMPT = (
    "Work on the task until it is done without waiting on the user. When a detail is not "
    "specified, choose a sensible option yourself and keep going; do not stop to ask whether "
    "to continue or to confirm routine choices, since the user can stop or redirect you at any "
    "time. Use the question tool only when a wrong guess would waste much work or credits, and "
    "mark the option you would choose as recommended so the task continues without waiting. "
    "When you finish, end your reply with a short list of the assumptions you made, if any."
)
_PRODUCT_IDENTITY_SYSTEM_PROMPT = (
    "The current host product is InfHeartOS, a Blender add-on. Use InfHeartOS when naming "
    "this application or its tools. Older saved configurations and conversation history may "
    "use the previous product name; they do not change the current product identity. "
    "This identifies the host application and does not replace your selected role or persona."
)
_PRODUCT_CAPABILITIES_SYSTEM_PROMPT = (
    "InfHeartOS capability registry (authoritative): the built-in modules are "
    "图像生成 (generate_image), 视频生成 (generate_video), and 模型生成 "
    "(generate_model), with list_generation_models, get_generation_task, and "
    "import_generated_model supporting them. Never claim that one of these modules "
    "is missing. If a call is unavailable, explain whether the cause is login, "
    "model configuration, credits, initialization, or a service error."
)
_DELEGATION_SYSTEM_PROMPT = (
    "You can delegate independent work with spawn_subagent and continue existing subagents with "
    "send_subagent. Every new subagent starts with a fresh conversation, so give it complete "
    "instructions and context.\n"
    "USE FOR: reasoning-heavy subtasks, work that would flood your context with intermediate "
    "data, or independent parallel workstreams.\n"
    "DO NOT USE FOR: a single straightforward action; work that takes one or two tool calls; "
    "re-delegating your entire goal to one worker with no added value. Do those yourself.\n"
    "After spawning or continuing subagents, do not finish your current turn until every "
    "delegated subagent has reached a terminal state and you have incorporated its result. "
    "Spawn independent tasks first, then call wait_subagents with all returned agent IDs. "
    "If a wait times out while agents are still running, wait again. Treat incomplete, "
    "interrupted, failed, or cancelled subagents as terminal results and explain them "
    "in your answer."
)
_SUBAGENT_ROLE_SYSTEM_PROMPT = (
    "You are a subagent working on an independent task delegated by a parent agent. "
    "Return a clear, self-contained final result to the parent. "
    "Focus on the assigned work and do not greet or address the end user."
)
_SUBAGENT_LEAF_SYSTEM_PROMPT = (
    "Complete the delegated task yourself using available tools. "
    "Do not delegate the work further."
)
_IMAGE_EXTENSIONS = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
_IMAGE_PATH_EXTENSIONS_PATTERN = "|".join(
    re.escape(extension.lstrip(".")) for extension in sorted(REFERENCE_IMAGE_SUFFIXES)
)
_IMAGE_PATH_PATTERN = re.compile(
    rf"((?:[A-Za-z]:[\\/]|/)[^\"'\r\n]*?\.(?:{_IMAGE_PATH_EXTENSIONS_PATTERN}))",
    re.IGNORECASE,
)
_STEERING_NOTE = (
    "[User message sent while you were working - incorporate it into the current "
    "task and continue; do not treat it as a new conversation turn.]\n"
)
# Guidance a subagent receives from the agent that delegated its task; not the user's authorization.
_PARENT_GUIDANCE_NOTE = (
    "[Guidance from the agent that delegated this task, sent while you were working - incorporate it "
    "into the current task and continue; it is not a message from the user.]\n"
)
_STEER_SKIP_RESULT = "Skipped: a new user message arrived before this tool ran."
_PARENT_GUIDANCE_SKIP_RESULT = "Skipped: new guidance from the delegating agent arrived before this tool ran."
_COMPACTION_SUMMARY_SYSTEM_PROMPT = (
    "You compress the earlier part of a conversation between a user and an AI assistant "
    "that works inside Blender. Write a handover summary the assistant will rely on when "
    "the original messages are gone. Keep: the user's goals and constraints, decisions and "
    "their reasons, exact names of scene objects, collections, materials, files, attachment "
    "URIs and task ids that were mentioned, what was changed and verified, what failed and "
    "why, and open questions or pending work. Preserve the user's language for quotes. "
    "Omit pleasantries and raw tool output. Use concise Markdown bullet points; do not add "
    "commentary about the summary itself."
)
_COMPACTION_SUMMARY_REQUEST = (
    "Summarize the conversation transcript above as instructed. Stay under about 1500 words."
)
# 单个回合内因上下文溢出错误触发的压缩次数上限; 超过则把错误原样交给用户。
_MAX_OVERFLOW_COMPACTIONS = 2
# 摘要请求自身留给渲染文本的窗口比例; 其余留给系统提示与摘要输出。
_SUMMARY_INPUT_RATIO = 0.6
_QUESTION_BATCH_SKIP_RESULT = (
    "Skipped: Question is an interaction barrier and must be called without "
    "other tools in the same response. Re-evaluate after the user answers."
)
_PLAN_BATCH_SKIP_RESULT = (
    "Skipped: submit_plan is an interaction barrier and must be called without "
    "other tools in the same response. Re-evaluate after the user reviews the plan."
)
TURN_WAITING_FOR_USER = "waiting_for_user"


def _take_steering_messages(session: Session) -> list[dict]:
    """Snapshot steer entries; consume only when their complete injection commits.

    Tools may still be running after this boundary. Keeping the durable entries
    until injection protects cancellation/checkpoints and allows atomic editing.
    """
    with session.transcript.lock:
        entries = []
        for entry in session.queued_messages:
            if is_pending_steer(entry):
                if not entry.get("id"):
                    entry["id"] = uuid.uuid4().hex
                entries.append(deepcopy(entry))
        return entries


def _inject_steering_messages(
    session: Session,
    entries: list[dict],
    response_input: list[dict] | None,
    *,
    supports_vision: bool = True,
    supports_file_input: bool = True,
    model: ModelOption | None = None,
    max_history_images: int = DEFAULT_MAX_HISTORY_IMAGES,
) -> bool:
    """把旁路消息写入 transcript(原文)与模型记忆(带 steering 标记)。"""
    transcript = session.transcript
    with transcript.lock:
        requested = {entry.get("id") for entry in entries}
        active = [entry for entry in session.queued_messages
                  if entry.get("id") in requested and entry.get("mode") == "steer"
                  and not entry.get("card_action_id") and queued_message_has_content(entry)]
        if not active:
            return False  # The UI revoked/edited the snapshot before injection.
        messages, api_messages, response_messages = [], [], []
        restored = [restore_queued_message(entry) for entry in active]
        if any(not queued_message_sources_available(message) for message in restored):
            for entry in active:
                entry["delivery_error"] = "An attachment file is unavailable. Remove or replace it before sending."
            transcript.version += 1
            return False
        if not supports_vision and any(block.kind == "image" for message in restored for block in message.blocks):
            for entry in active:
                entry["delivery_error"] = "This model is not configured for image input. Enable supports_vision or choose another model."
            transcript.version += 1
            return False
        for entry, message in zip(active, restored):
            note = _PARENT_GUIDANCE_NOTE if entry.get("source") == "parent" else _STEERING_NOTE
            model_text = (note + queued_message_model_text(entry)).strip()
            set_user_message_model_text(message, model_text)
            api_message = user_message_api(message, model_text)
            messages.append(message)
            api_messages.append(api_message)
            if response_input is not None:
                response_messages.extend(project_messages_for_model(
                    [api_message], supports_vision=supports_vision, supports_file_input=supports_file_input,
                ))
        if model is not None:
            projected = project_messages_for_model(
                list(session.api_messages) + api_messages, supports_vision=supports_vision,
                supports_file_input=supports_file_input, max_history_images=max_history_images,
            )
            budget = validate_request_inputs(model, projected)
            if not budget.allowed:
                for entry in active:
                    entry["delivery_error"] = budget.reason
                transcript.version += 1
                return False
        consumed = {entry["id"] for entry in active}
        session.queued_messages = [entry for entry in session.queued_messages if entry.get("id") not in consumed]
        transcript.messages.extend(messages)
        session.api_messages.extend(api_messages)
        if response_input is not None:
            response_input.extend(response_messages)
        origins = merge_source_locations(*(entry.get("source_locations", ()) for entry in active))
        if origins:
            session.run_source_locations = merge_source_locations(session.run_source_locations, [
                dict(value, session_id=session.id, job_id=session.job_id, stage_id=session.stage_id) for value in origins
            ])
            session.source_locations = merge_source_locations(session.source_locations, origins)
        session.mark_updated()
    transcript.touch()
    return True


def _projected_request_tokens(session: Session, config: AgentConfig, model: ModelOption) -> int:
    """估算下一轮实际发出的请求大小(含系统提示, 经图片裁剪与工具结果、参数折叠)。"""
    request = _build_api_messages(
        session,
        config,
        supports_vision=model.supports_vision,
        supports_file_input=model.supports_file_input,
    )
    return estimate_request_tokens(_fold_request(request, config))


def context_snapshot(session: Session, config: AgentConfig, model: ModelOption,
                     reasoning_level: str, *, tool_tokens: int = 0) -> ContextSnapshot:
    """The compactor and the UI share the exact full-input budget calculation."""
    threshold, _keep = config.compaction_policy()
    window = config.context_window_for(model)
    extra = _output_extra_body(model, config, reasoning_level)
    reserved = next((extra[key] for key in OUTPUT_TOKEN_KEYS if key in extra), 0) if model.context_window else 0
    headroom = min(4_096, max(1, window // 16))
    limit = int(window * threshold) if threshold > 0 else window
    budget = max(1, min(limit, window - reserved - headroom))
    source = model.context_window_source if model.context_window else "fallback"
    return ContextSnapshot(model.key, _projected_request_tokens(session, config, model) + tool_tokens,
        window, source, threshold, budget, reserved, headroom, tool_tokens)


def _api_user_ordinal_base(session: Session, user_messages: list[Message]) -> int:
    """api_messages 中首个对话用户消息对应的 transcript 用户回合序号; 无法对齐返回 -1。

    未压缩过的记忆从第 0 回合开始。已压缩的记忆以最新压缩记录的 boundary
    消息为起点; 切在回合内部时该回合的 user 消息不在记忆里, 首个用户消息属于
    下一回合。
    """
    messages = session.api_messages
    summary_index = next((i for i, m in enumerate(messages) if is_compaction_message(m)), -1)
    if summary_index < 0:
        return 0
    if not session.compactions:
        return -1
    boundary_id = str(session.compactions[-1].get("boundary_message_id") or "")
    anchor = next((i for i, m in enumerate(user_messages) if m.message_id == boundary_id), -1)
    if anchor < 0:
        return -1
    first = next((m for m in messages[summary_index + 1:] if m.get("role") != "system"), None)
    if first is not None and is_conversation_user_message(first):
        return anchor
    return anchor + 1


def _transcript_boundary_message_id(session: Session, boundary: int) -> str:
    """把 api_messages 的切点映射到 transcript 的 user 消息 id; 调用方持锁。

    切点若是某个用户回合的起点, 锚到该回合的 user 消息; 切在回合内部时锚到
    该回合的 user 消息, 使重建后整个回合保留(只多不少)。无法映射返回空串,
    重建时退回完整历史。
    """
    messages = session.api_messages
    if boundary <= 0 or boundary >= len(messages):
        return ""
    user_messages = [m for m in session.transcript.messages if m.role == "user"]
    base = _api_user_ordinal_base(session, user_messages)
    if base < 0:
        return ""
    turns_before = sum(1 for m in messages[:boundary] if is_conversation_user_message(m))
    ordinal = base + turns_before
    if not is_conversation_user_message(messages[boundary]):
        ordinal -= 1
    if ordinal < 0 or ordinal >= len(user_messages):
        return ""
    return user_messages[ordinal].message_id


def _summarize_head(
    plan: CompactionPlan,
    model: ModelOption,
    config: AgentConfig,
    cancel: threading.Event,
    *,
    reasoning_level: str,
    window: int,
    session_id: str,
    reply_language: str,
    interface_locale: str,
    session: Session,
    message_id: str = "",
    run_id: str = "",
) -> tuple[str, str] | None:
    """用当前模型生成移交摘要; 失败退回确定性摘要, 取消返回 None。"""
    rendered = render_for_summary(plan.head, max_tokens=int(window * _SUMMARY_INPUT_RATIO))
    messages = [
        {"role": "system", "content": _COMPACTION_SUMMARY_SYSTEM_PROMPT + "\n"
         + reply_language_prompt(reply_language, interface_locale)},
        {"role": "user", "content": f"Conversation transcript:\n\n{rendered}\n\n{_COMPACTION_SUMMARY_REQUEST}"},
    ]
    trace_dir = (
        Path(config.data_dir) / "cache" / session_id / "http"
        if config.capture_http_traces
        else None
    )
    extra_body = _output_extra_body(model, config, reasoning_level,
        input_tokens=estimate_request_tokens(messages))
    # A summary must stay tool-free even when the model enables native tools.
    for key in ("tools", "tool_choice", "functions", "function_call", "parallel_tool_calls",
                "max_tool_calls", "web_search_options", "search_parameters"):
        extra_body.pop(key, None)
    common = {
        "base_url": model.base_url,
        "api_key": model.api_key,
        "model": model.model_id,
        "extra_body": extra_body or None,
        "connect_timeout": float(config.request_option("connect_timeout", 10)),
        "read_timeout": float(config.request_option("read_timeout", 300)),
        "cancel": cancel,
        "trace_dir": trace_dir,
        "extra_headers": resolve_extra_headers(model, session_id),
    }
    accumulator = StreamAccumulator()
    try:
        tokens = _RequestTokens(estimate_request_tokens(messages), _output_token_limit(extra_body, model))
    except (token_budget.TokenLimitReached, LLMError) as exc:
        logger.info("Context summary not requested [session %s], using digest: %s", session_id[:8], exc)
        return digest_summary(plan.head), "digest"
    failure: LLMError | None = None
    observation = RequestObservation(session.usage, RequestUsage(uuid.uuid4().hex,
        message_id=message_id, source_session_id=session.id, run_id=run_id, model_key=model.key,
        purpose="compaction", api_mode=model.api_mode))
    observation.start()
    try:
        if model.api_mode == "responses":
            stream = stream_responses(input_items=messages, request_reasoning_summary=False, **common)
        else:
            stream = stream_chat(messages=messages,
                chat_completion_tokens="max_completion_tokens" in extra_body, **common)
        for chunk in stream:
            accumulator.feed(chunk)
            observation.feed(chunk, accumulator.content, accumulator.reasoning)
        if accumulator.error:
            raise LLMError(accumulator.error)
        if (not accumulator.finish_reason or accumulator.incomplete_reason or accumulator.tool_calls
                or accumulator.has_incomplete_tool_calls or accumulator.provider_tools_seen):
            raise LLMError("Context summary did not finish as a complete text-only response.")
    except LLMError as exc:
        failure = exc
        if cancel.is_set():
            return None
        logger.warning("Context summary request failed [session %s], using digest: %s", session_id[:8], exc)
        return digest_summary(plan.head), "digest"
    finally:
        observation.finish(cancelled=cancel.is_set(), complete=bool(accumulator.finish_reason)
            and not accumulator.error and not accumulator.incomplete_reason and failure is None)
        tokens.settle(accumulator, cancelled=cancel.is_set(), error=failure)
    if cancel.is_set():
        return None
    summary = accumulator.content.strip()
    if not summary:
        return digest_summary(plan.head), "digest"
    return summary, "model"


def _compact_session(
    session: Session,
    model: ModelOption,
    config: AgentConfig,
    cancel: threading.Event,
    *,
    response_input: list[dict] | None,
    reasoning_level: str,
    force: bool = False,
    tools: list[dict] | None = None,
    manual: bool = False,
    message_id: str = "",
    run_id: str = "",
) -> bool:
    """估算请求超过窗口阈值(或 force)时, 把最早的对话替换成一条摘要消息。

    transcript 不变; api_messages 变为 [保留的 system 消息, 摘要, 最新消息],
    并在会话上记录压缩以便重建时沿用同一切点。返回是否真的压缩了。
    """
    threshold, keep_ratio = config.compaction_policy()
    if (threshold <= 0 and not manual) or cancel.is_set():
        return False
    guard = project_context.capture_guard()
    if not guard():
        return False
    tool_tokens = estimate_request_tokens([{"tools": tools}]) if tools else 0
    context = context_snapshot(session, config, model, reasoning_level, tool_tokens=tool_tokens)
    session.usage.context = context
    window = context.window
    tokens_before = context.estimated_tokens - tool_tokens
    input_budget = max(1, context.input_budget - tool_tokens)
    if not (force or manual) and tokens_before < input_budget:
        return False
    keep_tail_tokens = min(int(window * (keep_ratio or .2)), input_budget)
    if force or manual:
        keep_tail_tokens = min(keep_tail_tokens, tokens_before // 2)
    with session.transcript.lock:
        snapshot = list(session.api_messages)
    plan = plan_compaction(
        snapshot,
        keep_tail_tokens=keep_tail_tokens,
        is_turn_start=is_conversation_user_message,
    )
    if plan is None:
        return False
    summarized = _summarize_head(
        plan,
        model,
        config,
        cancel,
        reasoning_level=reasoning_level,
        window=window,
        session_id=session.id,
        reply_language=session.reply_language,
        interface_locale=session.reply_interface_locale,
        session=session, message_id=message_id, run_id=run_id,
    )
    if summarized is None:
        return False
    summary, method = summarized
    with session.transcript.lock:
        if cancel.is_set() or not guard() or session.api_messages != snapshot:
            return False  # 期间有其它写入(理论上只有本线程), 放弃这次压缩
        boundary_id = _transcript_boundary_message_id(session, plan.boundary)
        session.api_messages[:] = [*plan.kept_system, compaction_message(summary), *plan.tail]
    tokens_after = _projected_request_tokens(session, config, model)
    session.record_compaction(
        summary=summary,
        boundary_message_id=boundary_id,
        replaced_messages=plan.replaced_count,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        method=method,
    )
    if response_input is not None:
        response_input[:] = _build_api_messages(
            session,
            config,
            supports_vision=model.supports_vision,
            supports_file_input=model.supports_file_input,
        )
    session.usage.context = context_snapshot(session, config, model, reasoning_level, tool_tokens=tool_tokens)
    session.transcript.touch()
    logger.info(
        "Compacted conversation [session %s]: %d messages -> summary (%s), ~%d -> ~%d tokens",
        session.id[:8],
        plan.replaced_count,
        method,
        tokens_before,
        tokens_after,
    )
    return True


def run_turn(
    session: Session,
    config: AgentConfig,
    tool_router: AgentToolRouter,
    cancel: threading.Event,
    *,
    checkpoint: Callable[[], None] | None = None,
    speaker: dict | None = None,
    model_snapshot: ModelOption | None = None,
    reasoning_snapshot: str | None = None,
) -> str | None:
    """checkpoint: 每个工具结果及轮次边界后调用，用于把会话增量落盘。

    即使一个模型响应批量请求多个工具，已完成的 todo/tool 状态也不会因为
    后续工具期间退出 Blender 而全部回退；恢复逻辑会为尚未执行的调用补终态结果。
    The run's model requests count toward its task's token limit (see token_budget).
    """
    with token_budget.bound(_task_allowance(session, config)):
        try:
            return _run_turn(session, config, tool_router, cancel, checkpoint=checkpoint, speaker=speaker,
                             model_snapshot=model_snapshot, reasoning_snapshot=reasoning_snapshot)
        finally:
            if session.usage.context.estimated_tokens is not None:
                try:
                    model = model_snapshot if model_snapshot is not None else resolve_for_purpose(
                        config, "genesis", session_model_key=session.model_key)
                except ValueError:
                    pass  # Preserve the turn's existing model-configuration error.
                else:
                    reasoning = config.genesis_reasoning_level(session, model) if reasoning_snapshot is None else reasoning_snapshot
                    session.usage.context = context_snapshot(session, config, model, reasoning,
                        tool_tokens=session.usage.context.tool_tokens)


def _run_turn(
    session: Session,
    config: AgentConfig,
    tool_router: AgentToolRouter,
    cancel: threading.Event,
    *,
    checkpoint: Callable[[], None] | None,
    speaker: dict | None,
    model_snapshot: ModelOption | None,
    reasoning_snapshot: str | None,
) -> str | None:
    transcript = session.transcript
    speaker = normalize_speaker(speaker) if speaker is not None else resolve_current_speaker(session, config)
    message = transcript.add_message("assistant", speaker=speaker)
    message.run_id = str(session.__dict__.get("_squad_parent_run_id") or activity_run_id(session))

    try:
        model = deepcopy(model_snapshot if model_snapshot is not None else
                         resolve_for_purpose(config, "genesis", session_model_key=session.model_key))
    except ValueError as error:
        _append_error(session, message, str(error))
        return
    reasoning_level = (config.genesis_reasoning_level(session, model)
                       if reasoning_snapshot is None else reasoning_snapshot)
    history_profile = _reasoning_history_profile(model)
    preserve_reasoning_content = preserves_reasoning_content(history_profile)
    strict_profile = _strict_reasoning_history_profile(model, reasoning_level)
    history_repair = session.prepare_reasoning_history(reasoning_profile=strict_profile)
    if history_repair.get("blocked"):
        error = LLMError(_INCOMPLETE_REASONING_HISTORY, message_id=_INCOMPLETE_REASONING_HISTORY)
        _append_error(session, message, str(error), exc=error)
        return
    if (history_repair.get("recovered_count") or history_repair.get("continued")
            or history_repair.get("migrated_observations")) and checkpoint is not None:
        checkpoint()

    tool_turn = tool_router.start_turn(session, cancel)
    max_rounds = _pref_max_tool_rounds()
    tool_rounds = 0
    response_input: list[dict] | None = None
    if model.api_mode == "responses":
        response_input = _build_api_messages(
            session,
            config,
            supports_vision=model.supports_vision,
            supports_file_input=model.supports_file_input,
        )
    # 附件传输器按回合构造一次: 上传失败的记忆在回合内共享, 每轮请求不重试。
    materializer = build_attachment_transport(model, session)
    max_retries = _pref_max_retries(config)
    retry_backoff = max(
        0.0,
        float(
            config.request_option(
                "retry_backoff_seconds", _DEFAULT_RETRY_BACKOFF_SECONDS
            )
        ),
    )
    retry_budget = max(0.0, float(config.request_option("retry_budget_seconds", _DEFAULT_RETRY_BUDGET_SECONDS)))
    pause_interval = max(0.0, float(config.request_option("busy_pause_retry_seconds", _DEFAULT_PAUSE_RETRY_SECONDS)))
    pause_limit = max(0.0, float(config.request_option("busy_pause_limit_seconds", _DEFAULT_PAUSE_LIMIT_SECONDS)))
    pause_max_interval = max(pause_interval, float(config.request_option(
        "busy_pause_max_interval_seconds", _DEFAULT_PAUSE_MAX_INTERVAL_SECONDS)))
    max_segments = max(1, int(config.request_option("auto_continue_segments", _DEFAULT_AUTO_SEGMENTS)))
    segments = 1
    segment_calls: list[tuple[str, str, str, bool]] = []
    todo_reminders = 0
    # Scene changes are recorded so an interrupted run resumes without repeating them.
    journal = journal_for(config.data_dir)
    # A scene change since the last passing scene check, and whether the run was reminded of it.
    scene_unchecked = False
    scene_check_reminded = False
    overflow_compactions = 0
    recovery_state = _RoundRecoveryState()
    while True:
        # Both provider protocols import teammate data only between complete rounds.
        if consume_feedback(session, response_input) and checkpoint is not None:
            checkpoint()
        if _inject_late_tool_results(session, response_input) and checkpoint is not None:
            checkpoint()
        if strict_profile == "deepseek":
            repair = session.prepare_reasoning_history(reasoning_profile=strict_profile)
            if repair.get("blocked"):
                error = LLMError(_INCOMPLETE_REASONING_HISTORY, message_id=_INCOMPLETE_REASONING_HISTORY)
                _append_error(session, message, str(error), exc=error)
                return
            if repair.get("recovered_count") or repair.get("continued") or repair.get("migrated_observations"):
                if response_input is not None:
                    response_input[:] = _build_api_messages(session, config,
                        supports_vision=model.supports_vision, supports_file_input=model.supports_file_input)
                if checkpoint is not None:
                    checkpoint()
        # 每轮重取工具表: skill_load 解锁的门控工具从下一轮起可见。
        tools = tool_turn.get_openai_tools()
        # 请求前按估算压缩; 压缩改写了会话记忆, 立即落盘避免退出后回到旧记忆。
        if _compact_session(
            session, model, config, cancel,
            response_input=response_input, reasoning_level=reasoning_level, tools=tools,
            message_id=message.message_id, run_id=message.run_id,
        ) and checkpoint is not None:
            try:
                checkpoint()
            except OSError:
                pass
        with transcript.lock:
            round_block_start = len(message.blocks)
        try:
            # Heroes building at once share a lane to the model service (one request at a time once it is busy).
            with request_turn(session, cancel):
                finished, accumulator = _stream_round_with_retry(
                    session,
                    message,
                    model,
                    config,
                    tools,
                    cancel,
                    reasoning_level=reasoning_level,
                    response_input=response_input,
                    materializer=materializer,
                    max_retries=max_retries,
                    backoff_seconds=retry_backoff,
                    recovery_state=recovery_state,
                    retry_budget=retry_budget,
                    pause_interval=pause_interval,
                    pause_limit=pause_limit,
                    pause_max_interval=pause_max_interval,
                )
        except token_budget.TokenLimitReached as reached:
            # Nothing was sent; only the user lets the task use more tokens.
            logger.info("Agent run paused [session %s]: %s", session.id[:8], reached)
            run_timeline.count("user_waits")
            with transcript.lock:
                del message.blocks[round_block_start:]
                message.blocks.append(CheckpointBlock(reason="token_limit", paused_at=time.time(),
                                                      marker=str(reached.limit)))
            transcript.touch()
            _drain_pending_subagents(
                session,
                message,
                tool_turn,
                response_input=response_input,
                preserve_reasoning_content=preserve_reasoning_content,
            )
            return
        except _ServicePaused as paused:
            # A continuable checkpoint, not a failure: the service never answered this round.
            logger.info("Agent run paused [session %s]: the model service stayed unavailable: %s",
                        session.id[:8], paused.error)
            run_timeline.count("service_pauses")
            run_timeline.count("user_waits")
            with transcript.lock:
                message.blocks.append(CheckpointBlock(reason="service_busy", paused_at=time.time()))
            transcript.touch()
            _drain_pending_subagents(
                session,
                message,
                tool_turn,
                response_input=response_input,
                preserve_reasoning_content=preserve_reasoning_content,
            )
            return
        except LLMError as e:
            # 估算偏低时以服务端的溢出错误兜底: 强制压缩后原样重发本轮。
            if (
                recovery_state.replay_safe
                and is_context_overflow_error(str(e))
                and overflow_compactions < _MAX_OVERFLOW_COMPACTIONS
                and _compact_session(
                    session, model, config, cancel,
                    response_input=response_input, reasoning_level=reasoning_level, force=True, tools=tools,
                    message_id=message.message_id, run_id=message.run_id,
                )
            ):
                overflow_compactions += 1
                with transcript.lock:
                    del message.blocks[round_block_start:]
                transcript.touch()
                if checkpoint is not None:
                    try:
                        checkpoint()
                    except OSError:
                        pass
                continue
            reason = _pause_reason(e)
            if reason:
                # Only the user can fix this (top up, log in, or replace the key); the
                # run pauses without an error and the host continues it once fixed.
                logger.info("Agent run paused [session %s]: %s: %s", session.id[:8], reason, e)
                run_timeline.count("user_waits")
                with transcript.lock:
                    del message.blocks[round_block_start:]
                    message.blocks.append(CheckpointBlock(
                        reason=reason, paused_at=time.time(), provider=model.provider,
                        marker=model_binding(model)))
                transcript.touch()
                _drain_pending_subagents(
                    session,
                    message,
                    tool_turn,
                    response_input=response_input,
                    preserve_reasoning_content=preserve_reasoning_content,
                )
                return
            _append_error(session, message, str(e), exc=e)
            _drain_pending_subagents(
                session,
                message,
                tool_turn,
                response_input=response_input,
                preserve_reasoning_content=preserve_reasoning_content,
            )
            return
        if not finished or cancel.is_set():
            return  # 已取消, _stream_round 已收敛状态
        recovery_state = _RoundRecoveryState()
        reply = accumulator.content.strip()
        if reply:
            # How much the run writes to the user, by reply detail setting (see reply_style).
            run_timeline.count("reply_segments")
            run_timeline.count("reply_chars", len(reply))

        # 个别网关不下发 tool_call id; 补一个, 保证与 tool 结果消息配对。
        for index, draft in enumerate(accumulator.tool_calls):
            if not draft.call_id:
                draft.call_id = f"call_{index}"

        tool_calls = accumulator.tool_calls
        automatic_wait = None
        if not tool_calls and not cancel.is_set():
            automatic_wait = tool_turn.completion_barrier_call()
            if automatic_wait is not None:
                tool_calls = [automatic_wait]

        provider_images = _append_provider_image_outputs(
            config,
            session,
            message,
            accumulator,
        )

        stuck = False
        if tool_calls and automatic_wait is None and tool_rounds >= max_rounds:
            # A progress check, not a stop: unless the last segment was stuck,
            # the run continues on its own with a fresh segment of rounds.
            stuck = _segment_stuck(segment_calls)
            if not stuck and segments < max_segments:
                segments += 1
                tool_rounds = 0
                segment_calls = []
                run_timeline.count("auto_continues")
                logger.info("Agent run continues [session %s]: segment %d/%d after %d tool rounds",
                            session.id[:8], segments, max_segments, max_rounds)
        if tool_calls and automatic_wait is None and tool_rounds >= max_rounds:
            # A checkpoint, not a failure. This round's tools do not run; the
            # user can continue with another run of the same budget.
            logger.info("Agent run paused at its checkpoint [session %s] after %d tool rounds%s",
                        session.id[:8], max_rounds * segments, " without progress" if stuck else "")
            run_timeline.count("round_checkpoints")
            run_timeline.count("user_waits")
            with transcript.lock:
                message.blocks.append(CheckpointBlock(rounds=max_rounds if stuck else max_rounds * segments,
                                                      reason="no_progress" if stuck else "rounds",
                                                      paused_at=time.time()))
            transcript.touch()
            _drain_pending_subagents(
                session,
                message,
                tool_turn,
                response_input=response_input,
                preserve_reasoning_content=preserve_reasoning_content,
            )
            return

        # Assistant text can accompany a tool call (for example a short plan
        # followed by todo_write). Parse suggestions whenever text is present,
        # rather than dropping them solely because that round also requested a
        # tool. This keeps the chat chips stable across plan and execute modes.
        # A reply that ends the turn with unfinished todos is followed by a reminder,
        # so it is not the turn's final answer.
        remind_todos = (not tool_calls and todo_reminders < _MAX_TODO_REMINDERS
                        and not cancel.is_set() and _todo_reminder_due(session))
        # A changed scene is checked before the turn ends; the run reminds the hero once.
        remind_check = (not tool_calls and not remind_todos and scene_unchecked and not scene_check_reminded
                        and not cancel.is_set() and _scene_check_due(session))
        remind_todos = remind_todos or remind_check
        if (accumulator.content or provider_images) and not cancel.is_set():
            # Force fallback only for a completed assistant turn.  A tool
            # round can contain planning prose; wait for its final response so
            # the fallback never freezes an intermediate suggestion.
            _finalize_assistant_suggestions(
                session, message, accumulator,
                force=(not tool_calls and not remind_todos and bool(_pref_suggestion_policy().force_minimum)),
                completed=not tool_calls and not remind_todos,
            )

        _commit_assistant_message(
            session,
            accumulator,
            tool_calls=tool_calls,
            preserve_reasoning_content=preserve_reasoning_content,
        )
        if response_input is not None:
            response_input.extend(_response_context_items(
                accumulator,
                reasoning_profile=history_profile,
            ))
            if automatic_wait is not None:
                response_input.append(
                    {
                        "type": "function_call",
                        "call_id": automatic_wait.call_id,
                        "name": automatic_wait.name,
                        "arguments": automatic_wait.arguments,
                    }
                )

        question_handled, question_waiting = _handle_question_batch(
            session,
            message,
            tool_turn,
            tool_calls,
            response_input=response_input,
            checkpoint=checkpoint,
        )
        if question_handled:
            if question_waiting:
                return TURN_WAITING_FOR_USER
            if automatic_wait is None:
                tool_rounds += 1
            continue

        plan_handled, plan_waiting = _handle_plan_batch(
            session,
            message,
            tool_turn,
            tool_calls,
            response_input=response_input,
            checkpoint=checkpoint,
        )
        if plan_handled:
            if plan_waiting:
                return TURN_WAITING_FOR_USER
            if automatic_wait is None:
                tool_rounds += 1
            continue

        if not tool_calls and provider_images:
            _append_provider_image_observation(
                session,
                provider_images,
                response_input,
                supports_vision=model.supports_vision,
            )

        if cancel.is_set():
            return
        if not tool_calls:
            steering_messages = _take_steering_messages(session)
            if not steering_messages:
                if not remind_todos:
                    return
                if remind_check:
                    scene_check_reminded = True
                    logger.info("Agent turn reminded to check the scene [session %s]", session.id[:8])
                    _remind_scene_check(session, response_input)
                else:
                    todo_reminders += 1
                    logger.info("Agent turn reminded of unfinished todos [session %s] (%d/%d)",
                                session.id[:8], todo_reminders, _MAX_TODO_REMINDERS)
                    _remind_unfinished_todos(session, response_input)
                message = transcript.add_message("assistant", speaker=speaker)
                message.run_id = str(session.__dict__.get("_squad_parent_run_id") or activity_run_id(session))
                continue
            # 直接回复期间到达的旁路消息: 不结束回合, 注入后继续下一轮请求。
            if not _inject_steering_messages(session, steering_messages, response_input,
                    supports_vision=model.supports_vision, supports_file_input=model.supports_file_input,
                    model=model, max_history_images=_history_image_limit(config)):
                return
            message = transcript.add_message("assistant", speaker=speaker)
            message.run_id = str(session.__dict__.get("_squad_parent_run_id") or activity_run_id(session))
            continue

        round_image_paths: list[str] = []
        steering_messages: list[dict] = []
        concurrent = _ConcurrentToolCalls(tool_turn, _concurrent_tool_workers(config), session)
        for position, draft in enumerate(tool_calls):
            output_assets = []
            block = concurrent.block(draft.call_id)
            if block is None and not cancel.is_set() and not steering_messages:
                # 本工具不在已提交的并发段里: 若它开启一段新的连续只读工具则一起提交。
                concurrent.submit_run(tool_calls, position, message, transcript)
                block = concurrent.block(draft.call_id)
            if block is None:
                block = _running_block(draft)
                with transcript.lock:
                    message.blocks.append(block)
                transcript.touch()
                if checkpoint is not None and tool_may_change_scene(draft.name):
                    # The call is on record before it can change the scene, so an exit
                    # during it is reconciled instead of forgotten (see call_journal).
                    try:
                        checkpoint()
                    except OSError:
                        pass

            # 并发段里已经启动的调用照常取结果; 取消 / 旁路只跳过尚未开始的工具。
            future = concurrent.take(draft.call_id)
            if future is None and cancel.is_set():
                result_text = "Cancelled by user"
                status = "cancelled"
                tool_image_paths: list[str] = []
            elif future is None and steering_messages:
                # 旁路消息已到达: 跳过本批剩余工具, 让模型带着新上下文重新决策。
                result_text = (_PARENT_GUIDANCE_SKIP_RESULT
                               if all(entry.get("source") == "parent" for entry in steering_messages)
                               else _STEER_SKIP_RESULT)
                status = "cancelled"
                tool_image_paths = []
            else:
                if future is not None:
                    tool_result = future.result()
                else:
                    tool_result = _call_tool(
                        tool_turn,
                        session,
                        draft,
                        None if draft is automatic_wait else _LONG_WAIT_TOOL_TIMEOUTS.get(draft.name, _TOOL_CALL_TIMEOUT),
                        journal,
                    )
                result_text = tool_result.text
                output_assets = trusted_result_assets(session, tool_result)
                tool_image_paths = _save_tool_images(config, session, tool_result.images)
                tool_image_paths.extend(asset["path"] for asset in output_assets
                                        if asset.get("status") == "available" and asset.get("type") == "image")
                tool_image_paths.extend(
                    _find_tool_image_paths(draft.name, draft.arguments, result_text, session=session)
                )
                tool_image_paths = list(dict.fromkeys(tool_image_paths))[:_MAX_TOOL_IMAGES]
                round_image_paths.extend(tool_image_paths)
                if draft.name == "verify_scene_contract" and not tool_result.is_error and not cancel.is_set():
                    result_text = _check_appearance(session, config, model, materializer, result_text,
                                                    tool_image_paths, cancel, message=message)
                if cancel.is_set():
                    status = "cancelled"
                else:
                    status = "error" if tool_result.is_error else "success"
                    if draft.name == "run_python":
                        # How often the Agent falls back to Python, and how often that fails.
                        run_timeline.count("python_runs")
                        if tool_result.is_error:
                            run_timeline.count("python_errors")
            if draft is not automatic_wait and status != "cancelled":
                segment_calls.append(_call_signature(draft, result_text, status == "error"))
            if draft.name == "verify_scene_contract":
                if status == "success" and _scene_check_passed(draft, result_text):
                    scene_unchecked = False
            elif status == "success" and tool_may_change_scene(draft.name):
                scene_unchecked = True
            with transcript.lock:
                block.result = result_text
                structured_paths = {asset.get("path") for asset in output_assets}
                block.image_paths = [path for path in tool_image_paths if path not in structured_paths]
                publish_output_assets(session, block, output_assets, blocks=message.blocks)
                block.status = status
                block.finished_at = time.time()
                session.api_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": draft.call_id,
                        "content": result_text,
                    }
                )
                if response_input is not None:
                    response_input.append(
                        {
                            "type": "function_call_output",
                            "call_id": draft.call_id,
                            "output": result_text,
                        }
                    )
            transcript.touch()
            # 工具级恢复点: 尤其保证 todo_write 的最新清单不会等待整批工具完成。
            # 此时 steering 队列尚未取走，若随后退出也不会丢用户旁路消息。
            if checkpoint is not None:
                try:
                    checkpoint()
                except OSError:
                    pass
            # 主要旁路检查点: 每个工具执行完立即查队列(与 Codex 的 step 边界对齐)。
            if not steering_messages and not cancel.is_set():
                steering_messages = _take_steering_messages(session)

        if automatic_wait is None:
            tool_rounds += 1
            run_timeline.count("tool_rounds")
        if provider_images:
            _append_provider_image_observation(
                session,
                provider_images,
                response_input,
                supports_vision=model.supports_vision,
            )
        if cancel.is_set():
            return
        if model.supports_vision and round_image_paths:
            round_image_paths = list(dict.fromkeys(round_image_paths))[-_MAX_TOOL_IMAGES:]
            observation = build_user_message(
                TOOL_IMAGE_OBSERVATION,
                ((path, "auto") for path in round_image_paths),
            )
            with transcript.lock:
                session.api_messages.append(observation)
                if response_input is not None:
                    response_input.append(observation)
        if steering_messages and _inject_steering_messages(session, steering_messages, response_input,
                supports_vision=model.supports_vision, supports_file_input=model.supports_file_input,
                model=model, max_history_images=_history_image_limit(config)):
            message = transcript.add_message("assistant", speaker=speaker)
            message.run_id = str(session.__dict__.get("_squad_parent_run_id") or activity_run_id(session))
        # 轮次边界再保存图像观察与刚注入的 steering 消息。
        if checkpoint is not None:
            try:
                checkpoint()
            except OSError:
                pass  # 落盘失败不打断回合; 回合结束时 service 还会保存一次


def _handle_question_batch(
    session: Session,
    message: Message,
    tool_turn: AgentToolTurn,
    tool_calls: list[ToolCallDraft],
    *,
    response_input: list[dict] | None,
    checkpoint: Callable[[], None] | None,
) -> tuple[bool, bool]:
    """Turn a Question call into a durable pause instead of blocking a worker.

    A Question is a hard interaction barrier.  If the model batches it with
    other calls, the first valid Question wins and every other call receives a
    terminal skipped result.  Malformed/ineligible calls receive tool errors so
    the model can correct itself on the next round.

    When every question has a recommended option the run does not pause: the
    block is "assumed", its result carries the recommended answers, and the
    second value returned is False so the turn continues.
    """

    question_calls = [draft for draft in tool_calls if draft.name == QUESTION_TOOL]
    if not question_calls:
        return False, False

    question_draft = question_calls[0]
    error = ""
    questions: list[dict] = []
    assumed: list[dict] | None = None
    scope_error = check_scoped_call(session, QUESTION_TOOL, question_draft.arguments)
    if scope_error:
        error = scope_error
    elif tool_turn.cancelled:
        error = "Cancelled by user"
    elif session.kind != "chat":
        error = "Question is available only to the top-level chat Agent"
    elif session.has_pending_question():
        error = "This chat already has a pending Question"
    else:
        # Delegated subagents keep working while the user answers; the run that
        # continues after the answer waits for them before it ends.
        if tool_turn.has_pending_subagents:
            run_timeline.count("questions_with_running_subagents")
        try:
            questions = parse_question_arguments(question_draft.arguments)
        except QuestionValidationError as exc:
            error = str(exc)

    now = time.time()
    with session.transcript.lock:
        if error:
            for draft in tool_calls:
                result = error if draft is question_draft else _QUESTION_BATCH_SKIP_RESULT
                status = "error" if draft is question_draft else "cancelled"
                message.blocks.append(
                    ToolCallBlock(
                        call_id=draft.call_id,
                        tool_name=draft.name,
                        arguments=draft.arguments,
                        status=status,
                        result=result,
                        finished_at=now,
                    )
                )
                _append_tool_result_context(
                    session,
                    draft.call_id,
                    result,
                    response_input,
                )
        else:
            assumed = recommended_answers(questions)
            if assumed is None:
                message.blocks.append(
                    QuestionBlock(
                        call_id=question_draft.call_id,
                        arguments=question_draft.arguments,
                        questions=questions,
                        status="waiting",
                    )
                )
            else:
                result = render_question_result(questions, assumed, status="assumed")
                message.blocks.append(
                    QuestionBlock(
                        call_id=question_draft.call_id,
                        arguments=question_draft.arguments,
                        questions=questions,
                        status="assumed",
                        answers=assumed,
                        result=result,
                        finished_at=now,
                    )
                )
                _append_tool_result_context(session, question_draft.call_id, result, response_input)
            for draft in tool_calls:
                if draft is question_draft:
                    continue
                message.blocks.append(
                    ToolCallBlock(
                        call_id=draft.call_id,
                        tool_name=draft.name,
                        arguments=draft.arguments,
                        status="cancelled",
                        result=_QUESTION_BATCH_SKIP_RESULT,
                        finished_at=now,
                    )
                )
                _append_tool_result_context(
                    session,
                    draft.call_id,
                    _QUESTION_BATCH_SKIP_RESULT,
                    response_input,
                )
            if assumed is None:
                session.run_status = TURN_WAITING_FOR_USER
                session.run_error = ""
                session.finished_at = None
            session.mark_updated()
        session.transcript.version += 1
    waiting = not error and assumed is None
    if waiting:
        run_timeline.count("user_waits")
    elif not error:
        run_timeline.count("assumed_questions")

    if checkpoint is not None:
        try:
            checkpoint()
        except OSError:
            pass
    return True, waiting


def _handle_plan_batch(
    session: Session,
    message: Message,
    tool_turn: AgentToolTurn,
    tool_calls: list[ToolCallDraft],
    *,
    response_input: list[dict] | None,
    checkpoint: Callable[[], None] | None,
) -> tuple[bool, bool]:
    """Turn a submit_plan call into a durable pause instead of blocking a worker.

    A plan submission is a hard interaction barrier.  If the model batches it
    with other calls, the first valid submit_plan wins and every other call
    receives a terminal skipped result.  Malformed/ineligible calls receive
    tool errors so the model can correct itself on the next round.
    """

    plan_calls = [draft for draft in tool_calls if draft.name == SUBMIT_PLAN_TOOL]
    if not plan_calls:
        return False, False

    plan_draft = plan_calls[0]
    error = ""
    title = ""
    content = ""
    scope_error = check_scoped_call(session, SUBMIT_PLAN_TOOL, plan_draft.arguments)
    if scope_error:
        error = scope_error
    elif tool_turn.cancelled:
        error = "Cancelled by user"
    elif session.kind != "chat":
        error = "submit_plan is available only to the top-level chat Agent"
    elif session.interaction_mode != "plan":
        error = "submit_plan is available only while the session is in Plan Mode"
    elif session.has_pending_plan():
        error = "This chat already has a pending plan review"
    elif session.has_pending_question():
        error = "Resolve the pending question before submitting a plan"
    elif tool_turn.has_pending_subagents:
        error = "Wait for all delegated subagents before submitting the plan"
    else:
        try:
            title, content = parse_plan_arguments(plan_draft.arguments)
        except PlanValidationError as exc:
            error = str(exc)

    now = time.time()
    with session.transcript.lock:
        if error:
            for draft in tool_calls:
                result = error if draft is plan_draft else _PLAN_BATCH_SKIP_RESULT
                status = "error" if draft is plan_draft else "cancelled"
                message.blocks.append(
                    ToolCallBlock(
                        call_id=draft.call_id,
                        tool_name=draft.name,
                        arguments=draft.arguments,
                        status=status,
                        result=result,
                        finished_at=now,
                    )
                )
                _append_tool_result_context(
                    session,
                    draft.call_id,
                    result,
                    response_input,
                )
        else:
            message.blocks.append(
                PlanBlock(
                    call_id=plan_draft.call_id,
                    arguments=plan_draft.arguments,
                    title=title,
                    content=content,
                    status="waiting",
                )
            )
            for draft in tool_calls:
                if draft is plan_draft:
                    continue
                message.blocks.append(
                    ToolCallBlock(
                        call_id=draft.call_id,
                        tool_name=draft.name,
                        arguments=draft.arguments,
                        status="cancelled",
                        result=_PLAN_BATCH_SKIP_RESULT,
                        finished_at=now,
                    )
                )
                _append_tool_result_context(
                    session,
                    draft.call_id,
                    _PLAN_BATCH_SKIP_RESULT,
                    response_input,
                )
            session.run_status = TURN_WAITING_FOR_USER
            session.run_error = ""
            session.finished_at = None
            session.mark_updated()
        session.transcript.version += 1
    if not error:
        run_timeline.count("user_waits")

    if checkpoint is not None:
        try:
            checkpoint()
        except OSError:
            pass
    return True, not error


def _append_tool_result_context(
    session: Session,
    call_id: str,
    result: str,
    response_input: list[dict] | None,
) -> None:
    """Append one paired tool result while the caller holds transcript.lock."""

    session.api_messages.append(
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": result,
        }
    )
    if response_input is not None:
        response_input.append(
            {
                "type": "function_call_output",
                "call_id": call_id,
                "output": result,
            }
        )


def _stream_round_with_retry(
    session: Session,
    message: Message,
    model: ModelOption,
    config: AgentConfig,
    tools: list[dict],
    cancel: threading.Event,
    *,
    reasoning_level: str,
    response_input: list[dict] | None,
    materializer: AttachmentMaterializer | None,
    max_retries: int,
    backoff_seconds: float,
    recovery_state: _RoundRecoveryState | None = None,
    retry_budget: float = _DEFAULT_RETRY_BUDGET_SECONDS,
    pause_interval: float = _DEFAULT_PAUSE_RETRY_SECONDS,
    pause_limit: float = 0.0,
    pause_max_interval: float = _DEFAULT_PAUSE_MAX_INTERVAL_SECONDS,
) -> tuple[bool, StreamAccumulator]:
    """Retry transient faults, or regenerate a truncated round at most twice.

    本轮内容只在 ``_stream_round`` 成功返回后才进入模型记忆, 所以重发是幂等的。
    截断恢复使用额外提示要求更小的完整调用; 用户显式额度始终作为硬上限。
    不带上限的请求被服务按它自己的默认值截断时, 恢复显式请求该值的倍数; 服务拒绝
    这个更大的上限 (400/422, 上下文溢出除外) 时报告原来的截断, 拒绝原因留在详情里。
    失败尝试写进 transcript 的块在等待期间换成一个中性的 ``RetryBlock``
    (原始错误只进日志和 tooltip), 下次尝试开始前移除。

    重试次数或等待预算 (``retry_budget`` 秒) 用完后, 若 ``pause_limit`` 大于 0,
    本轮进入暂停: 第一次等 ``pause_interval`` 秒, 之后每次翻倍, 最多
    ``pause_max_interval`` 秒; 暂停累计达到 ``pause_limit`` (可为无穷) 时抛出
    ``_ServicePaused``, 由调用方记为可继续的检查点。否则把最后一次错误抛给调用方
    追加终止红字。``max_retries`` 为 0 时既不重试也不暂停。
    """
    transcript = session.transcript
    state = recovery_state if recovery_state is not None else _RoundRecoveryState()
    state.replay_safe &= _round_replay_safe(model, tools)
    wake = _retry_wake(session)
    while True:
        with transcript.lock:
            block_start = len(message.blocks)
        accumulator = StreamAccumulator()
        try:
            finished = _stream_round(
                session,
                message,
                model,
                config,
                tools,
                accumulator,
                cancel,
                reasoning_level=reasoning_level,
                response_input=response_input,
                materializer=materializer,
                output_recovery=state.output_recoveries,
                service_default_tokens=state.service_default_tokens,
            )
        except LLMError as e:
            # Even network retries can repeat a server-side action. There is no
            # provider idempotency guarantee, so never automatically replay it.
            if accumulator.provider_tools_seen:
                state.replay_safe = False
            if not state.replay_safe:
                raise
            if (accumulator.incomplete_reason in _OUTPUT_LIMIT_REASONS
                    and not accumulator.error and not cancel.is_set()):
                state.truncation = e
                if accumulator.request_output_limit is None and accumulator.output_tokens:
                    # The service applied its own default; recovery asks for more than that.
                    state.service_default_tokens = max(state.service_default_tokens, accumulator.output_tokens)
                if state.output_recoveries >= _MAX_OUTPUT_RECOVERIES:
                    raise
                state.output_recoveries += 1
                logger.warning("Agent output truncated [session %s], regenerating round %d/%d; no tools executed",
                    session.id[:8], state.output_recoveries, _MAX_OUTPUT_RECOVERIES)
                with transcript.lock:
                    del message.blocks[block_start:]
                transcript.touch()
                continue
            if (state.truncation is not None and state.service_default_tokens
                    and accumulator.request_output_limit is not None
                    and e.status_code in _LIMIT_REFUSAL_STATUSES and not is_context_overflow_error(str(e))):
                # The service refused the larger limit recovery asked for. Report the
                # truncation that limit was meant to fix, keeping the refusal as a detail.
                logger.warning("Agent output recovery limit refused [session %s]: limit=%s: %s",
                    session.id[:8], accumulator.request_output_limit, e)
                truncation = state.truncation
                raise LLMError(str(truncation), message_id=truncation.message_id,
                    message_values=with_error_detail(truncation.message_values, str(e))) from e
            if not e.retryable or max_retries <= 0 or cancel.is_set():
                raise
            # Heroes building at once take turns once a request fails (no effect on an ordinary session).
            report_service_busy(session, str(e))
            if state.paused_for is None:
                attempt = state.network_retries + 1
                delay = _retry_delay(attempt, backoff_seconds, e.retry_after, _RETRY_RANDOM.uniform(*_RETRY_JITTER))
                if attempt <= max_retries and state.retry_waited + delay <= retry_budget:
                    state.network_retries = attempt
                    state.retry_waited += delay
                    note = RetryBlock(attempt=attempt, limit=max_retries, reason=str(e), busy=e.busy,
                                      retry_at=time.time() + delay)
                elif pause_limit <= 0:
                    raise
                else:
                    state.paused_for, state.paused_at = 0.0, time.time()
            if state.paused_for is not None:
                if state.paused_for >= pause_limit:
                    with transcript.lock:
                        del message.blocks[block_start:]
                    transcript.touch()
                    raise _ServicePaused(e) from e
                delay = max(min(pause_max_interval, pause_interval * 2 ** min(state.pause_retries, 16)),
                            e.retry_after or 0.0)
                state.pause_retries += 1
                state.paused_for += delay
                note = RetryBlock(attempt=state.network_retries, limit=max_retries, reason=str(e), busy=e.busy,
                                  retry_at=time.time() + delay, paused=True, paused_at=state.paused_at)
            run_timeline.count("retries")
            run_timeline.add("retry_backoff", delay)
            # exc_info 带上 LLMError 及其 __cause__ (requests 原始异常) 的完整链。
            logger.warning(
                "Agent request failed [session %s], %s %d/%d in %.1fs: %s",
                session.id[:8],
                "paused, retrying" if note.paused else "retrying",
                state.network_retries,
                max_retries,
                delay,
                e,
                exc_info=e,
            )
            with transcript.lock:
                del message.blocks[block_start:]
                message.blocks.append(note)
            transcript.touch()
            # 用户点停止时立即醒来, 不让等待拖住取消; 「立即重试」提前结束暂停的等待。
            if note.paused:
                cancelled = _wait_before_retry(cancel, wake, delay)
            else:
                wake.clear()
                cancelled = _wait_before_retry(cancel, None, delay)
            with transcript.lock:
                if message.blocks and message.blocks[-1] is note:
                    message.blocks.pop()
            transcript.touch()
            if cancelled:
                return False, accumulator
            continue
        return finished, accumulator


def _output_limit_error(model: ModelOption, limit: int | None, output_tokens: int | None) -> LLMError:
    """A truncated reply; its values name the model whose output limit the user can set."""
    values: dict[str, str | int] = output_limit_values(model.provider, model.model_id)
    text = _OUTPUT_LIMIT_TRUNCATION
    if limit is None and output_tokens:
        # Nothing was requested, so the service applied its own, usually small, default.
        values["tokens"] = output_tokens
        text = _SERVICE_DEFAULT_TRUNCATION
    return LLMError(text.format(**values), message_id=text, message_values=values)


def _stream_round(
    session: Session,
    message: Message,
    model: ModelOption,
    config: AgentConfig,
    tools: list[dict],
    accumulator: StreamAccumulator,
    cancel: threading.Event,
    *,
    reasoning_level: str,
    response_input: list[dict] | None = None,
    materializer: AttachmentMaterializer | None = None,
    output_recovery: int = 0,
    service_default_tokens: int = 0,
) -> bool:
    """流式跑一轮请求, 把 delta 写入 transcript 块。返回 False 表示中途取消。"""
    transcript = session.transcript
    training_error = training_scope.model_submission_error(session)
    if training_error:
        raise LLMError(training_error, retryable=False)

    if cancel.is_set():
        return False

    # 请求发出前就提供可见反馈。推理模型可能长时间不下发 summary；
    # 工具结果回填后的下一轮也会再次经过这里，因此不会出现无响应空窗。
    accumulator.provider_round_id = uuid.uuid4().hex
    accumulator.provider_api_mode = model.api_mode
    accumulator.provider_reasoning_profile = _reasoning_history_profile(model)
    reasoning_block = ReasoningBlock(provider_round_id=accumulator.provider_round_id)
    text_block: TextBlock | None = None
    with transcript.lock:
        message.blocks.append(reasoning_block)
    transcript.touch()

    trace_dir = (
        Path(config.data_dir) / "cache" / session.id / "http"
        if config.capture_http_traces
        else None
    )
    if model.api_mode == "responses":
        # 回合内追加的观察消息未经过投影; 每轮发送前再按同一上限裁剪历史图片。
        request_items = limit_history_images(response_input or [],
            _history_image_limit(config) if model.supports_vision else -1, protect_current=True)
    else:
        request_items = _build_api_messages(session, config, supports_vision=model.supports_vision,
            supports_file_input=model.supports_file_input)
    request_items = _fold_request(request_items, config)
    if output_recovery:
        # Request-local guidance: never replay truncated reasoning or arguments.
        request_items = [*request_items, {"role": "system", "content": _OUTPUT_RECOVERY_NOTE}]
    budget = validate_request_inputs(model, request_items)
    if not budget.allowed:
        raise LLMError(budget.reason, retryable=False,
            message_id=budget.reason_id or budget.reason, message_values=budget.reason_values)
    input_tokens = estimate_request_tokens(request_items)
    if tools:
        input_tokens += estimate_request_tokens([{"tools": tools}])
    extra_body = _output_extra_body(model, config, reasoning_level, input_tokens=input_tokens,
        recovery_attempt=output_recovery, service_default_tokens=service_default_tokens)
    accumulator.request_output_limit = next((extra_body[key] for key in OUTPUT_TOKEN_KEYS if key in extra_body), None)
    if session.kind == "chat":
        extra_body = _with_native_verbosity(extra_body, model, config)
    common = {
        "base_url": model.base_url, "api_key": model.api_key, "model": model.model_id,
        "tools": tools or None, "extra_body": extra_body,
        "connect_timeout": float(config.request_option("connect_timeout", 10)),
        "read_timeout": float(config.request_option("read_timeout", 300)),
        "trace_dir": trace_dir, "materializer": materializer,
        "extra_headers": resolve_extra_headers(model, session.id),
    }

    session.usage.context = replace(context_snapshot(session, config, model, reasoning_level,
        tool_tokens=estimate_request_tokens([{"tools": tools}]) if tools else 0), estimated_tokens=input_tokens)
    observation = RequestObservation(session.usage, RequestUsage(accumulator.provider_round_id,
        message_id=message.message_id, source_session_id=session.id, run_id=message.run_id, model_key=model.key, api_mode=model.api_mode))

    def open_stream(network_cancel: threading.Event) -> Iterator[dict]:
        observation.start()
        # The attempt aborts through its own event; the run's cancel is never written.
        if model.api_mode == "responses":
            return stream_responses(input_items=request_items, cancel=network_cancel,
                request_reasoning_summary=accumulator.provider_reasoning_profile != "deepseek", **common)
        profile = accumulator.provider_reasoning_profile
        return stream_chat(
            messages=(drop_reasoning_of_turns_without_tools(request_items)
                      if profile in _REASONING_TOOL_TURNS_ONLY_PROFILES else request_items),
            preserve_reasoning_content=preserves_reasoning_content(profile),
            chat_completion_tokens="max_completion_tokens" in extra_body,
            cancel=network_cancel,
            **common,
        )

    tokens = _RequestTokens(input_tokens, _output_token_limit(extra_body, model))
    run_timeline.count("model_requests")
    run_timeline.count("input_tokens_estimated", input_tokens)
    stream = metered_stream(model=model, open_stream=open_stream, purpose="genesis", cancel=cancel,
        owner_id=session.id, revision=model_binding(model), timing=run_timeline.add,
        idle_timeout=float(config.request_option("stream_idle_timeout", GENESIS_STREAM_IDLE_SECONDS)),
        deadline=float(config.request_option("total_timeout", GENESIS_RESPONSE_LIMIT_SECONDS)))
    try:
        for chunk in stream:
            reasoning_delta, content_delta = accumulator.feed(chunk)
            observation.feed(chunk, accumulator.content, accumulator.reasoning)
            if reasoning_delta:
                if reasoning_block is None or reasoning_block.finished_at is not None:
                    reasoning_block = ReasoningBlock(provider_round_id=accumulator.provider_round_id)
                    text_block = None
                    with transcript.lock:
                        message.blocks.append(reasoning_block)
                with transcript.lock:
                    reasoning_block.text += reasoning_delta
                transcript.touch()
            if content_delta:
                if reasoning_block is not None and reasoning_block.finished_at is None:
                    reasoning_block.finished_at = time.time()
                if text_block is None:
                    text_block = TextBlock()
                    with transcript.lock:
                        message.blocks.append(text_block)
                with transcript.lock:
                    text_block.text += content_delta
                transcript.touch()
    finally:
        observation.finish(cancelled=cancel.is_set(), complete=bool(accumulator.finish_reason)
            and not accumulator.error and not accumulator.incomplete_reason and sys.exc_info()[0] is None)
        transcript.touch()
        if reasoning_block is not None and reasoning_block.finished_at is None:
            reasoning_block.finished_at = time.time()
            transcript.touch()
        # Reported by the provider: what each request sent, how much of it the prompt cache served.
        for metric, count in (("input_tokens", accumulator.input_tokens),
                              ("cached_input_tokens", accumulator.cached_input_tokens),
                              ("output_tokens", accumulator.output_tokens),
                              ("reasoning_tokens", accumulator.reasoning_tokens)):
            if count:
                run_timeline.count(metric, count)
        if accumulator.input_tokens is not None:
            run_timeline.count("requests_with_usage")
        tokens.settle(accumulator, cancelled=cancel.is_set(), error=sys.exc_info()[1])

    if cancel.is_set():
        return False  # Partial display content is not a completed provider round.
    if accumulator.error:
        raise LLMError(accumulator.error, retryable=accumulator.error_retryable, busy=accumulator.error_busy)
    if not accumulator.finish_reason:
        raise LLMError("Stream interrupted before the model completed its response.", retryable=True,
            message_id="The model response was incomplete ({reason}). No tools from this response were executed.",
            message_values={"reason": "stream_interrupted"})
    if not accumulator.incomplete_reason and accumulator.has_incomplete_tool_calls:
        accumulator.incomplete_reason = "incomplete_tool_call"
    # A successful HTTP/SSE transport is not a completed model round. Never
    # execute a truncated tool batch or let a reasoning-only round advance the
    # squad to review/correction. Recovery must regenerate with smaller calls.
    if accumulator.incomplete_reason:
        if accumulator.incomplete_reason in _OUTPUT_LIMIT_REASONS:
            logger.warning("Agent output limit [session %s]: limit=%s output=%s reasoning=%s reason=%s",
                session.id[:8], accumulator.request_output_limit,
                accumulator.output_tokens, accumulator.reasoning_tokens, accumulator.incomplete_reason)
            raise _output_limit_error(model, accumulator.request_output_limit, accumulator.output_tokens)
        text = "The model response was incomplete ({reason}). No tools from this response were executed."
        values = {"reason": accumulator.incomplete_reason}
        raise LLMError(text.format(**values), message_id=text, message_values=values)
    if not (accumulator.content.strip() or accumulator.tool_calls or accumulator.image_generation_calls):
        text = (
            "The model returned only reasoning without a reply or tool call. The task has not completed; "
            "retry with adjusted reasoning or a different model."
            if accumulator.reasoning else
            "The model returned no reply or tool call. The task has not completed."
        )
        raise LLMError(text, message_id=text)
    return True


def _build_api_messages(
    session: Session,
    config: AgentConfig,
    *,
    supports_vision: bool,
    supports_file_input: bool,
) -> list[dict]:
    with session.transcript.lock:
        messages = [
            {"role": "system", "content": config.system_prompt},
            {"role": "system", "content": _HOST_UI_SYSTEM_PROMPT},
            {"role": "system", "content": reply_language_prompt(session.reply_language, session.reply_interface_locale)},
        ]
        if session.kind == "chat" and session.interaction_mode != "plan":
            messages.append({"role": "system", "content": _AUTONOMY_SYSTEM_PROMPT})
        try:
            routing_prompt = config.generation_routing_system_prompt().strip()
        except AttributeError:
            routing_prompt = ""
        if routing_prompt:
            messages.append({"role": "system", "content": routing_prompt})
        try:
            web_prompt = config.web_routing_system_prompt().strip()
        except AttributeError:
            web_prompt = ""
        if web_prompt:
            messages.append({"role": "system", "content": web_prompt})
        # 仅对未到 leaf 深度的会话注入委派策略; leaf 另加禁止再委派。
        if not session.tool_scope and session.spawn_depth < config.max_spawn_depth:
            messages.append(
                {"role": "system", "content": _DELEGATION_SYSTEM_PROMPT}
            )
        if session.kind == "subagent":
            messages.append(
                {"role": "system", "content": _SUBAGENT_ROLE_SYSTEM_PROMPT}
            )
            if session.spawn_depth >= config.max_spawn_depth:
                messages.append(
                    {"role": "system", "content": _SUBAGENT_LEAF_SYSTEM_PROMPT}
                )
            role_prompt = session.agent_system_prompt.strip()
            if not role_prompt:
                # Backward compatibility for subagents saved before the effective
                # role prompt was persisted. Missing/disabled definitions must not
                # make an existing historical conversation unusable.
                try:
                    definition = config.resolve_agent_definition(
                        session.agent_name,
                        require_enabled=False,
                    )
                    role_prompt = definition.system_prompt
                except ValueError:
                    role_prompt = ""
        else:
            role_prompt = session.agent_system_prompt.strip()
        if role_prompt:
            messages.append({"role": "system", "content": role_prompt})
        # The user's settings follow the role, so they refine its manner. Subagents
        # report to the agent that delegated them and keep their own form.
        try:
            reply = config.reply_settings()
        except AttributeError:  # Lightweight test configs have no reply settings.
            reply = {}
        if session.kind == "chat":
            detail_prompt = reply_detail_prompt(reply.get("detail", ""))
            if detail_prompt:
                messages.append({"role": "system", "content": detail_prompt})
        instructions_prompt = custom_instructions_prompt(reply.get("custom_instructions", ""))
        if instructions_prompt:
            messages.append({"role": "system", "content": instructions_prompt})
        messages.append({"role": "system", "content": _PRODUCT_IDENTITY_SYSTEM_PROMPT})
        try:
            capabilities_prompt = config.infheartos_capabilities_system_prompt().strip()
        except (AttributeError, TypeError, ValueError):
            # Keep restored sessions and lightweight test configs usable while
            # still giving the model a stable product capability baseline.
            capabilities_prompt = _PRODUCT_CAPABILITIES_SYSTEM_PROMPT
        if capabilities_prompt:
            messages.append({"role": "system", "content": capabilities_prompt})
        if not session.tool_scope:
            # Scoped conversations (training, themes) have their own tools and no generation.
            try:
                creation_mode = config.creation_settings()["mode"]
            except AttributeError:  # Lightweight test configs have no creation settings.
                creation_mode = ""
            creation = creation_prompt(creation_mode)
            if creation:
                messages.append({"role": "system", "content": creation})
        # Optional UI chips are a response convention, not executable tools.
        # Keep the small allowlist in a separate system message so it is easy
        # to omit from providers that do not render conversation suggestions.
        try:
            from ...scene_actions.action_registry import action_contract, structured_suggestion_prompt

            messages.append({
                "role": "system",
                "content": structured_suggestion_prompt()
                + "\nAllowed actions: "
                + json.dumps(action_contract(), ensure_ascii=False, separators=(",", ":")),
            })
        except (ImportError, TypeError, ValueError):
            pass
        if training_scope.scope(session).get("kind") == training_scope.TRAINING_SCOPE:
            practice_edits = (
                "Approved edits may create small cubes, cylinders or spheres and set absolute transforms "
                "of inspected owned mesh objects. Follow the route's exact numeric parameters and inspect "
                "the returned object IDs before a later transform. "
                if training_scope.scope(session).get("allow_generic_objects", False) else
                "Approved edits may only build the practice exhibit or adjust its exact sign object. "
            )
            messages.append({"role": "system", "content": (
                "This is an isolated practice conversation. Use only the advertised training tools and planning controls. "
                "Use training_inspect_scene to read owned object IDs. Submit a plan for review before any edit; "
                + practice_edits +
                "Never call generation, external tools, Python, file tools or subagents. The host binds ownership; "
                "do not supply scene/owner/attempt IDs. A tool result, not your prose, proves a scene operation. "
                "training_adjust_sign scale is a final absolute size; 1.0 restores the standard sign."
            )})
        if session.interaction_mode == "plan":
            messages.append(
                {
                    "role": "system",
                    "content": (
                        PLAN_MODE_SYSTEM_PROMPT
                        if session.kind == "chat"
                        else PLAN_MODE_SUBAGENT_SYSTEM_PROMPT
                    ),
                }
            )
        if demo_mode_on(session):
            messages.append({"role": "system", "content": DEMO_MODE_SYSTEM_PROMPT})
        # 已批准的记忆 + 工作区说明: service 在 run 启动处渲染到 session.memory_prompt。
        memory_prompt = session.memory_prompt.strip()
        if memory_prompt:
            messages.append({"role": "system", "content": memory_prompt})
        messages.extend(session.api_messages)
        # 以下几段会在对话中途变化 (首张图片出现 / 每 run 的场景快照 / 每次 todo_write),
        # 一律放在历史之后: 前面的 system 段与历史保持逐字节稳定, provider 的前缀缓存
        # 才能跨轮、跨 run 命中; 放在末尾也让模型最后读到的是最新状态。
        if supports_vision and messages_have_images(session.api_messages):
            messages.append({"role": "system", "content": _VISION_SYSTEM_PROMPT})
        scene_prompt = session.scene_prompt.strip()
        if scene_prompt:
            messages.append({"role": "system", "content": scene_prompt})
        # 持久任务复诵: chat 模式每轮重建都带上完整清单, 对抗长对话遗忘,
        # 也是中断/重启后续跑的存档读取点。responses 模式在回合开始注入一次,
        # 回合内的最新状态由 todo_write 工具结果继续承载。
        todo_context = render_persistent_todo_context(session.todos)
        if todo_context:
            messages.append(
                {
                    "role": "system",
                    "content": todo_context,
                }
            )
    return project_messages_for_model(
        messages,
        supports_vision=supports_vision,
        supports_file_input=supports_file_input,
        max_history_images=_history_image_limit(config),
    )


def _history_image_limit(config: AgentConfig) -> int:
    """``request.max_history_images``: 每次请求最多保留的历史图片数; 负数不限制。"""
    return int(config.request_option("max_history_images", DEFAULT_MAX_HISTORY_IMAGES))


def _fold_request(items: list[dict], config: AgentConfig) -> list[dict]:
    """Fold older tool results and long arguments in the request only (see context_budget).

    ``request.fold_step`` calls at a time, so the start of the request stays cached;
    ``request.fold_tool_argument_min_chars`` <= 0 keeps every argument.
    """
    keep_recent, min_chars = _fold_options(config)
    step = int(config.request_option("fold_step", DEFAULT_FOLD_STEP))
    argument_chars = int(config.request_option("fold_tool_argument_min_chars", DEFAULT_FOLD_ARGUMENT_MIN_CHARS))
    items = fold_stale_tool_results(items, keep_recent=keep_recent, min_chars=min_chars, step=step)
    return fold_stale_tool_arguments(items, keep_recent=keep_recent, min_chars=argument_chars, step=step)


def _fold_options(config: AgentConfig) -> tuple[int, int]:
    """``request.fold_tool_results_keep_recent`` / ``fold_tool_result_min_chars``.

    最近 N 条工具结果原样发送, 更早且不短于 min_chars 的折叠成存根;
    min_chars <= 0 关闭折叠。只影响发出的请求, 不改会话记忆。
    """
    keep_recent = int(config.request_option("fold_tool_results_keep_recent", DEFAULT_FOLD_KEEP_RECENT))
    min_chars = int(config.request_option("fold_tool_result_min_chars", DEFAULT_FOLD_MIN_CHARS))
    return keep_recent, min_chars


def _response_context_items(
    accumulator: StreamAccumulator,
    *,
    reasoning_profile: str = "",
) -> list[dict]:
    """续传 Responses output, restoring raw reasoning text for round-trip profiles.

    DeepSeek V3/V4 and Kimi reject a tool continuation whose prior reasoning
    item lacks its raw ``reasoning_text``, even if their gateways omit it from
    the final output item.
    """
    restore_raw = preserves_reasoning_content(reasoning_profile)
    response_items = accumulator.response_output_items_with_indices
    if response_items:
        if not restore_raw:
            return [
                dict(item)
                for _, item in response_items
                if item.get("type") != "image_generation_call"
            ]

        indexed_items = {
            output_index: item
            for output_index, item in response_items
            if item.get("type") != "image_generation_call"
        }
        raw_reasoning = dict(accumulator.raw_reasoning_items)
        items: list[dict] = []
        for output_index in sorted(set(indexed_items) | set(raw_reasoning)):
            item = indexed_items.get(output_index)
            text = raw_reasoning.get(output_index, "")
            if item is None:
                if text:
                    items.append({
                        "type": "reasoning",
                        "content": [{"type": "reasoning_text", "text": text}],
                    })
                continue
            normalized = dict(item)
            if item.get("type") == "reasoning" and text:
                normalized["content"] = [{"type": "reasoning_text", "text": text}]
                normalized.pop("summary", None)
            items.append(normalized)
        return items

    # 兼容只下发 delta、未下发 output_item.done 的第三方 Responses 网关。
    items: list[dict] = []
    if restore_raw:
        items.extend(
            {
                "type": "reasoning",
                "content": [{"type": "reasoning_text", "text": text}],
            }
            for _, text in accumulator.raw_reasoning_items
        )
    if accumulator.content:
        items.append(
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": accumulator.content}],
            }
        )
    items.extend(
        {
            "type": "function_call",
            "call_id": draft.call_id,
            "name": draft.name,
            "arguments": draft.arguments,
        }
        for draft in accumulator.tool_calls
    )
    return items


def _drain_pending_subagents(
    session: Session,
    message: Message,
    tool_turn: AgentToolTurn,
    *,
    response_input: list[dict] | None,
    preserve_reasoning_content: bool,
) -> None:
    """在模型请求失败或达到工具轮次上限时，仍等待本回合已委派的任务收敛。"""
    draft = tool_turn.completion_barrier_call()
    if draft is None:
        return

    _commit_assistant_message(
        session,
        StreamAccumulator(),
        tool_calls=[draft],
        preserve_reasoning_content=preserve_reasoning_content,
    )
    if response_input is not None:
        response_input.append(
            {
                "type": "function_call",
                "call_id": draft.call_id,
                "name": draft.name,
                "arguments": draft.arguments,
            }
        )

    block = ToolCallBlock(
        call_id=draft.call_id,
        tool_name=draft.name,
        arguments=draft.arguments,
        status="running",
    )
    with session.transcript.lock:
        message.blocks.append(block)
    session.transcript.touch()

    tool_result = tool_turn.call(
        draft.name,
        draft.arguments,
        timeout=None,
    )
    status = "cancelled" if tool_turn.cancelled else (
        "error" if tool_result.is_error else "success"
    )
    with session.transcript.lock:
        block.result = tool_result.text
        block.status = status
        block.finished_at = time.time()
        session.api_messages.append(
            {
                "role": "tool",
                "tool_call_id": draft.call_id,
                "content": tool_result.text,
            }
        )
        if response_input is not None:
            response_input.append(
                {
                    "type": "function_call_output",
                    "call_id": draft.call_id,
                    "output": tool_result.text,
                }
            )
    session.transcript.touch()


def _commit_assistant_message(
    session: Session,
    accumulator: StreamAccumulator,
    *,
    tool_calls: list[ToolCallDraft] | None = None,
    preserve_reasoning_content: bool = False,
) -> None:
    if tool_calls is None:
        tool_calls = accumulator.tool_calls
    if not accumulator.content and not tool_calls:
        # A provider may finish after emitting only a thinking delta. That
        # does not form a valid assistant message for Chat Completions; keep
        # the transcript state without poisoning the next request's history.
        return
    api_message: dict = {"role": "assistant", "content": accumulator.content or None}
    raw_reasoning = accumulator.replay_reasoning_content
    if raw_reasoning is not None:
        api_message["reasoning_content"] = raw_reasoning
    if accumulator.provider_round_id:
        api_message["_provider_round_id"] = accumulator.provider_round_id
    if tool_calls:
        api_message["tool_calls"] = [draft.to_api_dict() for draft in tool_calls]
    with session.transcript.lock:
        session.api_messages.append(api_message)
        if accumulator.provider_round_id:
            for message in reversed(session.transcript.messages):
                first = next((block for block in message.blocks if isinstance(block, ReasoningBlock)
                              and block.provider_round_id == accumulator.provider_round_id), None)
                if first is not None:
                    first.provider_replay = {
                        "api_mode": accumulator.provider_api_mode,
                        "reasoning_profile": accumulator.provider_reasoning_profile,
                        "assistant": deepcopy(api_message),
                    }
                    break


def _append_error(
    session: Session,
    message: Message,
    text: str,
    *,
    exc: BaseException | None = None,
) -> None:
    """回合终止错误: 写进 transcript 红字的同时落日志。

    ``LLMError`` 已经包含面向用户的请求失败原因, 且同一文本会显示在 transcript
    红字中; 日志只保留单行摘要, 避免可预期的 HTTP 错误重复输出整段调用栈。
    其他异常仍附带 traceback, 便于排查运行时缺陷。
    """
    log_exception = exc if exc is not None and not isinstance(exc, LLMError) else None
    logger.error(
        "Agent turn failed [session %s]: %s",
        session.id[:8],
        text,
        exc_info=log_exception,
    )
    transcript = session.transcript
    with transcript.lock:
        message.blocks.append(ErrorBlock(message=text,
            message_id=exc.message_id if isinstance(exc, LLMError) else "",
            message_values=exc.message_values if isinstance(exc, LLMError) else {}))
    transcript.touch()


def _append_provider_image_outputs(
    config: AgentConfig,
    session: Session,
    message: Message,
    accumulator: StreamAccumulator,
) -> list[AttachmentRecord]:
    calls = accumulator.image_generation_calls
    if not calls:
        return []
    output_dir = Path(config.data_dir) / "cache" / session.id
    saved, warnings = save_provider_images(
        output_dir,
        (
            (call.item_id or f"output_{call.index}", call.result_b64)
            for call in calls
        ),
    )

    records: list[AttachmentRecord] = []
    for image in saved:
        try:
            records.append(session.register_attachment(image.path, "image"))
        except (OSError, RuntimeError, ValueError) as exc:
            warnings.append(
                f"Cannot register provider image '{image.source_id}': {exc}"
            )

    transcript = session.transcript
    with transcript.lock:
        message.blocks.extend(
            ImageBlock(
                path=record.path,
                name=record.name,
                attachment_id=record.id,
            )
            for record in records
        )
        message.blocks.extend(ErrorBlock(message=warning) for warning in warnings)
    transcript.touch()
    return records


def _append_provider_image_observation(
    session: Session,
    records: list[AttachmentRecord],
    response_input: list[dict] | None,
    *,
    supports_vision: bool,
) -> None:
    if not records:
        return
    attachment_uris = ", ".join(record.uri for record in records)
    observation = build_user_message(
        (
            f"{PROVIDER_IMAGE_OBSERVATION}{attachment_uris}. Use these attachment "
            "URIs for later local generation or import tools."
        ),
        (
            ((record.path, "auto") for record in records)
            if supports_vision
            else ()
        ),
        attachment_ids={record.path: record.id for record in records},
    )
    with session.transcript.lock:
        session.api_messages.append(observation)
        if response_input is not None:
            response_input.append(observation)


def _save_tool_images(
    config: AgentConfig,
    session: Session,
    images: list[MCPImage],
) -> list[str]:
    if not images:
        return []
    output_dir = Path(config.data_dir) / "cache" / session.id
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return []

    paths: list[str] = []
    for image in images[:_MAX_TOOL_IMAGES]:
        try:
            data = base64.b64decode(image.data)
        except (ValueError, binascii.Error):
            continue
        if not data:
            continue
        suffix = _IMAGE_EXTENSIONS.get(image.mime_type.lower(), ".png")
        path = output_dir / f"tool_{uuid.uuid4().hex}{suffix}"
        try:
            path.write_bytes(data)
        except OSError:
            continue
        paths.append(str(path))
    return paths


def _find_tool_image_paths(tool_name: str, arguments_json: str, result_text: str, *, session: Session | None = None) -> list[str]:
    # Text may only reference already approved session images. Arbitrary JSON
    # strings or tools merely named "render" cannot make us read local files.
    if session is None:
        return []
    with session.transcript.lock:
        approved_paths = {record.path for record in session.attachments.values() if record.kind == "image"}
    lowered = tool_name.lower()
    returns_local_images = tool_name in {
        "generate_image",
        "get_generation_task",
    }
    if (
        "render" not in lowered
        and "screenshot" not in lowered
        and not returns_local_images
    ):
        return []

    candidates: list[str] = []
    try:
        arguments = json.loads(arguments_json) if arguments_json else {}
    except ValueError:
        arguments = {}

    def collect(value: object) -> None:
        if isinstance(value, str):
            candidates.append(value)
        elif isinstance(value, dict):
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    collect(arguments)
    candidates.extend(match.group(1) for match in _IMAGE_PATH_PATTERN.finditer(result_text))

    paths: list[str] = []
    valid_suffixes = REFERENCE_IMAGE_SUFFIXES
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if str(path) in approved_paths and path.suffix.lower() in valid_suffixes and path.is_file():
            value = str(path)
            if value not in paths:
                paths.append(value)
    return paths[:_MAX_TOOL_IMAGES]
