"""会话模型。

transcript 是 UI 视图(块列表); api_messages 是模型记忆(OpenAI 消息格式,
含 assistant 的 tool_calls 与 tool 结果), 二者一起持久化。
api_messages 的读写同样由 transcript.lock 保护(同一工作线程写入, UI 不读它)。
"""

from __future__ import annotations

import time
import uuid
import math
from copy import deepcopy
from pathlib import Path
from dataclasses import replace
from typing import TYPE_CHECKING
from ...core.source_locations import normalize_source_locations, merge_source_locations, normalize_source_runs
from ...local_references.models import normalize_local_reference

from ..language import normalize_reply_language
from ..usage import UsageLedger
from ..attachments import AttachmentRecord, attachment_id_from_uri, create_attachment
from ..companion_roster import merge_companion_roster, restored_companion_roster
from ..context_budget import MAX_SUMMARY_CHARS, compaction_message
from ..messages import (
    TOOL_IMAGE_OBSERVATION,
    attachment_source_context,
    build_user_message,
    classify_reference_attachment,
)
from ..queued_messages import queued_message_has_content
from ..teammate_observations import restore_feedback_message
from ..visibility.demo import DEFAULT_CREW as DEMO_DEFAULT_CREW, MAX_HEROES as MAX_DEMO_HEROES, SPEEDS as DEMO_SPEEDS
from .reasoning_history import (
    AssistantRound, continue_without_missing_reasoning, recover_reasoning, replay_rounds,
)
from ..transcript import (
    Block,
    CheckpointBlock,
    PlanBlock,
    QuestionBlock,
    ReasoningBlock,
    RetryBlock,
    ToolCallBlock,
    Transcript,
)

if TYPE_CHECKING:
    from ..web.official_search import FrozenSearchAccount

_TITLE_MAX_CHARS = 24
MAX_ACTIVE_SKILL_BYTES = 128 * 1024
MAX_ACTIVE_SKILLS_TOTAL_BYTES = 512 * 1024
MAX_REASONING_MODEL_PREFERENCES = 128
# 已上传附件的 sha256 -> 公网 URL 缓存上限; 超出后淘汰最早记录。
MAX_REMOTE_MEDIA_ENTRIES = 256
# 保留的上下文压缩记录条数; 只有最新一条决定 rebuild_api_messages 的起点。
MAX_COMPACTION_RECORDS = 32
_SHA256_HEX_LENGTH = 64
# 会话权限档位(与 studio.permissions.PERMISSION_MODES 一致; 此处不引入依赖,
# 会话模型保持只依赖 transcript/attachments)。
PERMISSION_MODES = ("ask", "auto", "full")
DEFAULT_PERMISSION_MODE = "ask"


# Hero switch notes kept per chat; older ones are dropped.
HERO_SWITCH_LIMIT = 50
# What the user did with the guides shown to them, kept per chat; older ones are dropped.
GUIDE_OUTCOME_LIMIT = 32


def _restored_companion_squad(value: dict, session_id: str) -> dict:
    """Reject partial or foreign runtime records before they can own a resume."""
    heroes = value.get("heroes")
    stage = value.get("stage_index")
    if (value.get("session_id") != session_id or not isinstance(heroes, list)
            or not 1 <= len(heroes) <= 32 or type(stage) is not int or not 0 <= stage <= len(heroes)
            or not isinstance(value.get("original_role"), dict)
            or not isinstance(value.get("seen_tools"), list)
            or type(value.get("event_count")) is not int or not isinstance(value.get("outputs"), list)
            or any(not isinstance(value.get(key), str) for key in ("id", "run_id", "status", "goal"))):
        return {}
    required = ("role_id", "state_id", "name", "title", "avatar", "status", "assignment", "base_prompt", "runtime_profile")
    if any(not isinstance(hero, dict) or not isinstance(hero.get("speaker"), dict)
           or any(not isinstance(hero.get(key), str) for key in required) for hero in heroes):
        return {}
    restored = deepcopy(value)
    created_at = restored.get("created_at", 0.0)
    if not isinstance(created_at, (int, float)) or not math.isfinite(created_at) or created_at < 0:
        restored["created_at"] = 0.0
    else:
        restored["created_at"] = float(created_at)
    return restored


def _skill_path_identity(value) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    return str(Path(raw).expanduser().resolve(strict=False))


def _skill_identity(path, identifier) -> str:
    stable_path = _skill_path_identity(path)
    if stable_path:
        return f"path:{stable_path}"
    return f"identifier:{str(identifier or '').strip()}"


def _content_size(content: str) -> int:
    return len(content.encode("utf-8"))


class Session:
    def __init__(
        self,
        session_id: str | None = None,
        title: str = "",
        model_key: str = "",
        *,
        kind: str = "chat",
        parent_session_id: str = "",
        root_session_id: str = "",
        agent_name: str = "default",
        agent_system_prompt: str = "",
        role_id: str = "",
        role_state_id: str = "",
        job_id: str = "",
        stage_id: str = "",
        task_name: str = "",
        spawn_depth: int | None = None,
        interaction_mode: str = "agent",
        permission_mode: str = DEFAULT_PERMISSION_MODE,
        reply_language: str = "auto",
    ):
        self.id = session_id or uuid.uuid4().hex
        self.title = title
        self.model_key = model_key
        # Explicit per-model overrides only. Missing entries follow the saved
        # Genesis default; an explicit "auto" keeps provider automatic behavior.
        self.reasoning_by_model: dict[str, str] = {}
        self.reply_language = normalize_reply_language(reply_language)
        # Refreshed by the main-thread run host; never access Blender from a worker.
        self.reply_interface_locale = "en_US"
        self.kind = kind if kind in {"chat", "subagent"} else "chat"
        # Captured by the run host; credentials never enter persisted session data.
        self.search_account: FrozenSearchAccount | None = None
        self.parent_session_id = parent_session_id
        self.root_session_id = root_session_id or (self.id if self.kind == "chat" else "")
        self.agent_name = agent_name or "default"
        self.agent_system_prompt = agent_system_prompt
        # Role-centered execution references.  They are optional for ordinary
        # chat sessions and let mounted jobs retain an auditable link.
        self.role_id = str(role_id or "")
        self.role_state_id = str(role_state_id or "")
        self.job_id = str(job_id or "")
        self.stage_id = str(stage_id or "")
        self.task_name = task_name
        # chat=0; 直接子 agent=1。缺失旧会话按 kind 回填, 避免历史子 agent 继续套娃。
        if spawn_depth is None:
            self.spawn_depth = 0 if self.kind == "chat" else 1
        else:
            self.spawn_depth = max(0, int(spawn_depth))
        self.interaction_mode = (
            interaction_mode if interaction_mode in {"agent", "plan"} else "agent"
        )
        # 权限档位: ask(请求批准) / auto(帮我批准) / full(完全访问)。子 agent
        # 从父会话继承; 非法值回落到最严的 ask。
        self.permission_mode = (
            permission_mode
            if permission_mode in PERMISSION_MODES
            else DEFAULT_PERMISSION_MODE
        )
        self.run_status = "idle"
        self.final_result = ""
        self.run_error = ""
        # One-shot flag consumed by the runtime after an explicit "next step"
        # request in Manual suggestion mode. It is intentionally transient:
        # reopening a file must not replay an old request.
        self.suggestion_request_pending = False
        self.started_at: float | None = None
        self.finished_at: float | None = None
        # Runs the host started by itself since the user's last message (see
        # auto_continue_reason); bounds automatic continuation of a blocked task.
        self.auto_continues = 0
        # Whether the next run is such an automatic continuation; consumed when it starts.
        self._next_run_automatic = False
        # When the user asked to stop the current run; an exit after that is a stop, not an interruption.
        self.stop_requested_at = 0.0
        # Set while the run stops because another file is opening; not saved.
        self.paused_for_file_switch = False
        # Scene changes an exit left missing ("lost") or uncertain ("unknown"), as
        # "tool(arguments)" labels; told to the model when the task continues.
        self.recovery_findings: dict[str, list[str]] = {}
        self.pending_subagent_events: list[dict] = []
        # 运行中排队的用户消息(消息旁路)。mode: steer=回合内下个轮次边界注入,
        # followup=回合结束后作为新回合投递。读写持 transcript.lock。
        self.queued_messages: list[dict] = []
        # Card return routes are local execution metadata, never model input.
        # The prepared draft's next ID is consumed once at the run boundary;
        # queued cards carry their own ID and cannot share an assistant result.
        self._next_card_action_id = ""
        self._card_action_run_id = ""
        self._card_action_message_start = 0
        self.card_action_results: dict[str, dict] = {}
        # Owned by ordinary-chat runtime; lifecycle speech never becomes model memory.
        self.companion_squad: dict = {}
        # Conversation membership survives task and provider-turn boundaries.
        # This snapshot holds identities only; it cannot resume any work.
        self.companion_roster: dict = {}
        # The composer's Team toggle: creation goals are split among several heroes
        # instead of one hero planning, building and checking (see squad_plan).
        self.team_mode = False
        # The composer's Demo switch: interface work is played in front of the user at a
        # person's pace with demonstrate (see tools/demo_tools.py); nothing is locked. It works
        # with Team (each hero demonstrates on a track of its own) and can change mid-turn.
        self.demo_mode = False
        # The demo's speed (one of visibility.demo.SPEEDS) and whether every change to the scene
        # waits for the user's go-ahead (step by step), chosen before or while it plays.
        self.demo_speed = 1.0
        self.demo_step = False
        # How many heroes the demo puts on stage: 0 lets the task decide, 1–8 is exactly that many
        # (each with a pointer of its own; see squad_plan.crew_plan).
        self.demo_heroes = 0
        # The number the menu's − and + set, kept while Auto is on (Auto does not change it).
        self.demo_crew = DEMO_DEFAULT_CREW
        # With this on, a 3D generation puts a box in the scene where its model will land while it
        # generates (see core/generation_placeholders.py).
        self.generation_placeholder = True
        # What the user did with the guides shown to them, by the call that showed them; each
        # is reported to the model once, before the next message ("reported").
        self.guide_outcomes: dict[str, dict] = {}
        # One-line notes under a user message when another hero took the task
        # (user message id -> note); local only, never model input.
        self.hero_switches: dict[str, dict] = {}
        # 模型经 todo_write 维护的任务清单(当前状态, 非历史; 读写持 transcript.lock)
        self.todos: list[dict] = []
        # 编码工具的工作区根目录(空串 = 未绑定)。加载时由 service 校验并
        # 恢复到 tools.workspace 注册表; 目录失效则静默置空。
        self.workspace_root: str = ""
        # Explicit UI workflows can constrain tools independently of permission
        # mode. Persist the capability so restarting cannot remove its boundary.
        self.tool_scope: dict = {}
        self.training_scope_required: bool = False
        # 当前回合的来源标签(如定时任务名), 仅内存不持久化;
        # send() 每回合覆写, _finish_chat_run 读取后清空, 用于完成通知标题。
        self.origin_label: str = ""
        # 本 run 注入的记忆系统消息 (已批准的用户/项目记忆 + 工作区 AGENTS.md),
        # 仅内存不持久化; AgentService 在每次 run 启动处刷新, 空串表示不注入。
        self.memory_prompt: str = ""
        # 本 run 的场景状态头 (Blender / 文件 / 场景 / 活动对象快照, 见 scene_context.py),
        # 同样仅内存不持久化, run 启动处在主线程采集; 空串表示不注入。
        self.scene_prompt: str = ""
        self.source_locations = []
        # Recoverable local evidence send intent. Never replayed automatically.
        self.local_reference_draft: dict = {}
        self.local_capture_draft: dict = {}
        self.composer_draft: dict = {}
        self.project_id: str = ""
        self.project_path: str = ""
        self.continuation_source_session_id: str = ""
        self.continuation_source_project_id: str = ""
        self.continuation_source_project_path: str = ""
        self.continuation_warnings: list[str] = []
        self.archived: bool = False
        self.pinned: bool = False
        self.run_source_locations = []
        self.source_runs = []
        # Activated Skill versions. Content is snapshotted so a running conversation
        # does not silently switch instructions when the source file changes.
        self.active_skills: list[dict] = []
        # content hash -> identifier of Skills the user turned off in this chat.
        self.stopped_skills: dict[str, str] = {}
        self.created_at = time.time()
        self.updated_at = self.created_at
        self.transcript = Transcript()
        self.usage = UsageLedger()
        self.api_messages: list[dict] = []
        # Replay only rounds already migrated, without imposing one provider's
        # thinking rules on future replies after a model switch.
        self.reasoning_history_rounds: set[str] = set()
        # 上下文压缩记录(最新在末尾)。transcript 保留全文; 只有 api_messages 被
        # 摘要替换, rebuild_api_messages 从最新记录的 boundary 消息起重放。
        self.compactions: list[dict] = []
        self.attachments: dict[str, AttachmentRecord] = {}
        # 附件内容哈希 -> {url, path, uploaded_at}: 只存引用不存字节, 切模型/重启后
        # 历史附件不必重传 (见 attachment_transport.RemoteAttachmentTransport)。
        self.remote_media: dict[str, dict] = {}

    def begin_source_run(self):
        with self.transcript.lock:
            locations = normalize_source_locations(self.run_source_locations)
            if locations:
                self.source_runs.append(dict(id=str(uuid.uuid4()), source_locations=locations,
                    status="running", created_at=float(self.started_at or time.time()), finished_at=0.0))

    def finish_source_run(self):
        with self.transcript.lock:
            if self.source_runs:
                self.source_runs[-1]["status"] = self.run_status
                self.source_runs[-1]["finished_at"] = float(self.finished_at or 0)

    @property
    def display_title(self) -> str:
        return self.title or "New Goal"

    def ensure_title_from(self, text: str) -> None:
        if self.title:
            return
        compact = " ".join(text.split())
        self.title = compact[:_TITLE_MAX_CHARS] + ("…" if len(compact) > _TITLE_MAX_CHARS else "")

    def mark_updated(self) -> None:
        self.updated_at = time.time()

    def reasoning_level_for(
        self,
        model_key: str,
        levels: tuple[str, ...],
        default: str = "auto",
    ) -> str:
        configured = str(default or "auto").strip().lower() or "auto"
        if configured != "auto" and configured not in levels:
            configured = "auto"
        with self.transcript.lock:
            if model_key not in self.reasoning_by_model:
                return configured
            selected = str(self.reasoning_by_model[model_key]).strip().lower()
        return selected if selected == "auto" or selected in levels else "auto"

    def has_reasoning_override(self, model_key: str) -> bool:
        with self.transcript.lock:
            return model_key in self.reasoning_by_model

    def reset_reasoning_level(self, model_key: str) -> bool:
        """Follow the saved default again, preserving other models' overrides."""
        with self.transcript.lock:
            if model_key not in self.reasoning_by_model:
                return False
            self.reasoning_by_model.pop(model_key)
            self.mark_updated()
            self.transcript.version += 1
        return True

    def set_reasoning_level(
        self,
        model_key: str,
        level: str,
        levels: tuple[str, ...],
    ) -> bool:
        selected = str(level or "auto").strip().lower() or "auto"
        if selected != "auto" and selected not in levels:
            raise ValueError(
                f"Reasoning level '{selected}' is not supported by model '{model_key}'"
            )
        with self.transcript.lock:
            if self.reasoning_by_model.get(model_key) == selected:
                return False
            if (
                model_key not in self.reasoning_by_model
                and len(self.reasoning_by_model) >= MAX_REASONING_MODEL_PREFERENCES
            ):
                oldest_key = next(iter(self.reasoning_by_model))
                self.reasoning_by_model.pop(oldest_key, None)
            self.reasoning_by_model[model_key] = selected
            self.mark_updated()
            self.transcript.version += 1
        return True

    def unfinished_todos(self) -> list[dict]:
        """Return a stable snapshot of work that still belongs to this session."""

        with self.transcript.lock:
            return [
                dict(item)
                for item in self.todos
                if item.get("status") in {"pending", "in_progress"}
            ]

    def has_open_blocks(self) -> bool:
        """Whether persisted UI output still claims that work is executing."""

        with self.transcript.lock:
            return any(
                (
                    isinstance(block, ReasoningBlock)
                    and block.finished_at is None
                )
                or (
                    isinstance(block, ToolCallBlock)
                    and block.status in {"pending", "running"}
                )
                or (
                    isinstance(block, (QuestionBlock, PlanBlock))
                    and block.status == "waiting"
                )
                or isinstance(block, RetryBlock)
                for message in self.transcript.messages
                for block in message.blocks
            )

    def pending_question(self) -> Block | None:
        """Return the sole persisted Question pause, if one is waiting."""

        with self.transcript.lock:
            for message in reversed(self.transcript.messages):
                for block in reversed(message.blocks):
                    if isinstance(block, QuestionBlock) and block.status == "waiting":
                        return block
        return None

    def has_pending_question(self) -> bool:
        return self.pending_question() is not None

    def pending_plan(self) -> Block | None:
        """Return the sole persisted Plan pause, if one is waiting."""

        with self.transcript.lock:
            for message in reversed(self.transcript.messages):
                for block in reversed(message.blocks):
                    if isinstance(block, PlanBlock) and block.status == "waiting":
                        return block
        return None

    def has_pending_plan(self) -> bool:
        return self.pending_plan() is not None

    def has_pending_interaction(self) -> bool:
        """Whether a Question or Plan durable pause is waiting for the user."""

        with self.transcript.lock:
            for message in reversed(self.transcript.messages):
                for block in reversed(message.blocks):
                    if (
                        isinstance(block, (QuestionBlock, PlanBlock))
                        and block.status == "waiting"
                    ):
                        return True
        return False

    def auto_continue_reason(self) -> str:
        """What a stopped chat is waiting for before the host may continue it by itself.

        "interrupted" when Blender or the add-on exited during the run;
        "file_switch" when another file was opened during it; the reason of the
        current pause when only the user could fix it ("balance", "auth") or the
        service stayed busy ("service_busy"); "" otherwise.
        """
        if self.kind != "chat":
            return ""
        if self.run_status == "interrupted":
            # Changes the exit left missing or uncertain are checked with the user first.
            checkpoint = self.paused_round_checkpoint()
            if checkpoint is None:
                return "interrupted"
            return {"recovery": "", "file_switch": "file_switch"}.get(checkpoint.reason, "interrupted")
        checkpoint = self.paused_round_checkpoint()
        if checkpoint is not None and checkpoint.reason in {"balance", "auth", "service_busy"}:
            return checkpoint.reason
        return ""

    def paused_round_checkpoint(self) -> CheckpointBlock | None:
        """The checkpoint where the current run paused, if it stopped there.

        Only the run since the latest user message counts. Host-only teammate
        records written after the pause do not hide it.
        """

        with self.transcript.lock:
            for message in reversed(self.transcript.messages):
                if message.role == "user":
                    return None
                if message.role != "assistant" or message.host_only:
                    continue
                return next((block for block in message.blocks if isinstance(block, CheckpointBlock)), None)
        return None

    def has_unpaired_api_tool_calls(self) -> bool:
        """Whether model history contains an assistant call without its result."""

        with self.transcript.lock:
            index = 0
            while index < len(self.api_messages):
                message = self.api_messages[index]
                if (
                    not isinstance(message, dict)
                    or message.get("role") != "assistant"
                    or not isinstance(message.get("tool_calls"), list)
                ):
                    index += 1
                    continue
                call_ids = {
                    str(call.get("id") or "")
                    for call in message["tool_calls"]
                    if isinstance(call, dict) and call.get("id")
                }
                result_ids: set[str] = set()
                index += 1
                while (
                    index < len(self.api_messages)
                    and isinstance(self.api_messages[index], dict)
                    and self.api_messages[index].get("role") == "tool"
                ):
                    result_ids.add(
                        str(self.api_messages[index].get("tool_call_id") or "")
                    )
                    index += 1
                if not call_ids.issubset(result_ids):
                    return True
            return False

    def finalize_open_blocks(self, status: str, result: str = "") -> bool:
        """Close reasoning/tool blocks left open at a terminal run boundary.

        A process exit can leave serialized blocks in ``running`` state.  Those
        blocks are historical UI records, not resumable Python calls, so keeping
        them open would make their spinners run forever after reload.
        """

        tool_status = status if status in {"error", "cancelled"} else "error"
        changed = False
        now = time.time()
        with self.transcript.lock:
            for message in self.transcript.messages:
                # A retry indicator is only meaningful while its worker is alive.
                kept = [b for b in message.blocks if not isinstance(b, RetryBlock)]
                if len(kept) != len(message.blocks):
                    message.blocks[:] = kept
                    changed = True
                for block in message.blocks:
                    if (
                        isinstance(block, ReasoningBlock)
                        and block.finished_at is None
                    ):
                        block.finished_at = now
                        changed = True
                    elif (
                        isinstance(block, ToolCallBlock)
                        and block.status in {"pending", "running"}
                    ):
                        block.status = tool_status
                        block.finished_at = now
                        if result and not getattr(block, "result", ""):
                            block.result = result
                        changed = True
                    elif (
                        isinstance(block, (QuestionBlock, PlanBlock))
                        and block.status == "waiting"
                    ):
                        block.status = "cancelled"
                        block.finished_at = now
                        if result and not getattr(block, "result", ""):
                            block.result = result
                        changed = True
            if self._repair_api_tool_results_locked(result):
                changed = True
            if changed:
                self.mark_updated()
                self.transcript.version += 1
        return changed

    def _repair_api_tool_results_locked(self, fallback_result: str = "") -> bool:
        """Repair incomplete chat-format history; caller holds ``transcript.lock``."""

        terminal_results = {
            block.call_id: self._rebuilt_tool_result(block)
            for message in self.transcript.messages
            for block in message.blocks
            if isinstance(block, (ToolCallBlock, QuestionBlock, PlanBlock))
            and block.call_id
            and block.status
            in {
                "success",
                "answered",
                "assumed",
                "skipped",
                "approved",
                "rejected",
                "error",
                "cancelled",
            }
        }
        if not terminal_results and not fallback_result:
            return False

        changed = False
        index = 0
        while index < len(self.api_messages):
            message = self.api_messages[index]
            if not isinstance(message, dict) or message.get("role") != "assistant":
                index += 1
                continue
            raw_calls = message.get("tool_calls")
            if not isinstance(raw_calls, list):
                index += 1
                continue
            call_ids = [
                str(call.get("id") or "")
                for call in raw_calls
                if isinstance(call, dict) and call.get("id")
            ]
            insert_at = index + 1
            while (
                insert_at < len(self.api_messages)
                and isinstance(self.api_messages[insert_at], dict)
                and self.api_messages[insert_at].get("role") == "tool"
            ):
                insert_at += 1
            paired_ids = {
                str(entry.get("tool_call_id") or "")
                for entry in self.api_messages[index + 1 : insert_at]
            }
            missing = [
                call_id
                for call_id in call_ids
                if call_id not in paired_ids
                and (call_id in terminal_results or fallback_result)
            ]
            if not missing:
                index = insert_at
                continue
            # A call's own recorded result (e.g. what recovery learned) beats the generic text.
            additions = [
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": terminal_results.get(call_id) or fallback_result,
                }
                for call_id in missing
            ]
            self.api_messages[insert_at:insert_at] = additions
            changed = True
            index = insert_at + len(additions)
        return changed

    def register_attachment(self, path: str, kind: str) -> AttachmentRecord:
        return self.register_attachments(((path, kind),))[0]

    def register_attachments(self, paths_and_kinds) -> list[AttachmentRecord]:
        """Commit a complete logical batch only after every source can be read."""
        with self.transcript.lock:
            known = {(record.path, record.kind): record for record in self.attachments.values()}
            records, created = [], {}
            for path, kind in paths_and_kinds:
                candidate = str(Path(path).expanduser().resolve(strict=True))
                key = candidate, kind
                record = known.get(key)
                current = create_attachment(candidate, kind)
                if record is None or (
                    record.size_bytes, record.sha256, record.mime_type
                ) != (current.size_bytes, current.sha256, current.mime_type):
                    record = current
                    known[key] = record
                    created[record.id] = record
                records.append(record)
            self.attachments.update(created)
            return records

    def resolve_attachment(self, value: str) -> AttachmentRecord | None:
        attachment_id = attachment_id_from_uri(value)
        if not attachment_id:
            return None
        with self.transcript.lock:
            return self.attachments.get(attachment_id)

    def set_attachment_sources(self, attachment_id, locations):
        with self.transcript.lock:
            record = self.attachments.get(attachment_id)
            if record is not None:
                self.attachments[attachment_id] = replace(record, source_locations=merge_source_locations(
                    record.source_locations, locations))

    def set_attachment_local_reference(self, attachment_id: str, reference: dict) -> None:
        with self.transcript.lock:
            record = self.attachments.get(attachment_id)
            if record is not None:
                self.attachments[attachment_id] = replace(record, local_reference=normalize_local_reference(reference))

    # ------------------------------------------------------------------
    # Remote media cache (attachment_transport.RemoteMediaCache)
    def remote_media_url(self, digest: str) -> str:
        with self.transcript.lock:
            entry = self.remote_media.get(str(digest))
            return str(entry.get("url") or "") if isinstance(entry, dict) else ""

    def remember_remote_media(self, digest: str, url: str, path: str) -> None:
        key = str(digest)
        if not key or not url:
            return
        with self.transcript.lock:
            self.remote_media.pop(key, None)  # 重新插入到末尾, 淘汰按插入顺序
            self.remote_media[key] = {
                "url": str(url),
                "path": str(path),
                "uploaded_at": time.time(),
            }
            while len(self.remote_media) > MAX_REMOTE_MEDIA_ENTRIES:
                self.remote_media.pop(next(iter(self.remote_media)))

    def activate_skill(self, definition, content: str, activation: str) -> bool:
        """Snapshot one Skill identity once, bounded by a session context budget."""

        content_hash = str(getattr(definition, "content_hash", "")).strip()
        if not content_hash or not isinstance(content, str) or not content:
            raise ValueError("Cannot activate a Skill without content and a content hash")
        content_size = _content_size(content)
        if content_size > MAX_ACTIVE_SKILL_BYTES:
            raise ValueError(
                f"Skill instructions exceed the {MAX_ACTIVE_SKILL_BYTES}-byte "
                "activation limit"
            )
        identity = _skill_identity(
            getattr(definition, "root", ""),
            getattr(definition, "identifier", ""),
        )
        activation = activation if activation in {"explicit", "implicit"} else "implicit"
        with self.transcript.lock:
            if any(
                _skill_identity(item.get("path"), item.get("identifier")) == identity
                for item in self.active_skills
            ):
                return False
            if len(self.active_skills) >= 64:
                raise ValueError("A session cannot activate more than 64 Skills")
            active_bytes = sum(
                _content_size(str(item.get("content", "")))
                for item in self.active_skills
                if isinstance(item.get("content"), str)
            )
            if active_bytes + content_size > MAX_ACTIVE_SKILLS_TOTAL_BYTES:
                raise ValueError(
                    "Active Skill instructions exceed the session context budget "
                    f"of {MAX_ACTIVE_SKILLS_TOTAL_BYTES} bytes"
                )
            # Turned on again after the user stopped it: its old results are instructions again.
            self.stopped_skills.pop(content_hash, None)
            self.active_skills.append(
                {
                    "name": str(getattr(definition, "name", "")),
                    "identifier": str(getattr(definition, "identifier", "")),
                    "source": str(getattr(definition, "source", "")),
                    "path": str(getattr(definition, "root", "")),
                    "content_hash": content_hash,
                    "activated_at": time.time(),
                    "activation": activation,
                    "content": content,
                }
            )
            self.mark_updated()
            self.transcript.version += 1
        return True

    def deactivate_skill(self, identifier: str) -> bool:
        """Stop sending a loaded Skill's instructions from the next request on.

        The model's memory is rebuilt without the Skill's system snapshot; a
        ``skill_load`` result that carried its instructions now says it was
        turned off, so the instructions leave the history as well.
        """

        with self.transcript.lock:
            removed = [item for item in self.active_skills
                       if str(item.get("identifier") or item.get("name")) == identifier]
            if not removed:
                return False
            self.active_skills = [item for item in self.active_skills if item not in removed]
            self.stopped_skills = {
                **getattr(self, "stopped_skills", {}),
                **{str(item.get("content_hash", "")): identifier for item in removed if item.get("content_hash")},
            }
            self.rebuild_api_messages()
            self.mark_updated()
            self.transcript.version += 1
        return True

    def active_skill_for(self, definition) -> dict | None:
        """Return the snapshotted activation for one resolved Skill identity."""

        identity = _skill_identity(
            getattr(definition, "root", ""),
            getattr(definition, "identifier", ""),
        )
        with self.transcript.lock:
            for item in self.active_skills:
                if _skill_identity(item.get("path"), item.get("identifier")) == identity:
                    return dict(item)
        return None

    def is_skill_active(self, content_hash: str) -> bool:
        value = str(content_hash).strip()
        with self.transcript.lock:
            return bool(value) and any(
                str(item.get("content_hash", "")) == value
                for item in self.active_skills
            )

    def _rebuilt_tool_result(self, block: Block) -> str:
        """Avoid duplicating a loaded Skill body when active Skills are re-injected."""

        if block.tool_name != "skill_load":
            return block.result
        for item in self.active_skills:
            content_hash = str(item.get("content_hash", ""))
            identifier = str(item.get("identifier") or item.get("name") or "Skill")
            if (
                content_hash
                and content_hash in block.result
                and f'name="{identifier}"' in block.result
            ):
                return (
                    f"Skill '{identifier}' remains active; its snapshotted instructions "
                    "were restored in system context."
                )
        for content_hash, identifier in getattr(self, "stopped_skills", {}).items():
            if content_hash in block.result and f'name="{identifier}"' in block.result:
                return f"Skill '{identifier}' was turned off by the user; do not follow its instructions."
        return block.result

    def record_compaction(
        self,
        *,
        summary: str,
        boundary_message_id: str,
        replaced_messages: int,
        tokens_before: int,
        tokens_after: int,
        method: str,
    ) -> dict:
        """Remember one compaction; caller already replaced ``api_messages``.

        ``boundary_message_id`` anchors the first retained transcript message so
        a later rebuild keeps the same cut; an empty anchor means the rebuild
        restores the full history instead.
        """
        record = {
            "id": uuid.uuid4().hex,
            "created_at": time.time(),
            "summary": str(summary)[:MAX_SUMMARY_CHARS],
            "boundary_message_id": str(boundary_message_id or "")[:256],
            "replaced_messages": max(0, int(replaced_messages)),
            "tokens_before": max(0, int(tokens_before)),
            "tokens_after": max(0, int(tokens_after)),
            "method": method if method in {"model", "digest"} else "digest",
        }
        with self.transcript.lock:
            self.compactions.append(record)
            del self.compactions[:-MAX_COMPACTION_RECORDS]
            self.mark_updated()
            self.transcript.version += 1
        return dict(record)

    def _compaction_replay_start(self) -> tuple[int, dict | None]:
        """First transcript index to replay and the summary message to lead with."""
        if not self.compactions:
            return 0, None
        latest = self.compactions[-1]
        boundary_id = str(latest.get("boundary_message_id") or "")
        if not boundary_id:
            return 0, None
        for index, message in enumerate(self.transcript.messages):
            if message.message_id == boundary_id and index > 0:
                return index, compaction_message(str(latest.get("summary") or ""))
        return 0, None

    def rebuild_api_messages(self) -> None:
        """从 transcript 重建模型记忆(删除消息后调用, 调用方需持有 transcript.lock)。

        重放规则与 agent_loop 的写入结构一致:
        user 文本/参考图/参考文件 -> user 消息; assistant 的 text/tool_call/question
        块按轮次还原为
        assistant(content, tool_calls) + tool 结果消息; 工具图片作为内部观察消息，
        每个已提交 provider 轮次的真实 reasoning 原样保留；UI summary 不充当
        raw reasoning，未提交输出与 error 不进记忆。
        最新一次上下文压缩的 boundary 消息仍在时, 其之前的消息由摘要代替。
        """
        api: list[dict] = [
            {"role": "system", "content": str(item["content"])}
            for item in self.active_skills
            if isinstance(item.get("content"), str) and item["content"]
        ]
        replay_start, summary_message = self._compaction_replay_start()
        if summary_message is not None:
            api.append(summary_message)
        replay_messages = self.transcript.messages[replay_start:]
        rounds_by_message: dict[str, list[AssistantRound]] = {}
        for round_ in replay_rounds(replay_messages, self.api_messages):
            rounds_by_message.setdefault(round_.message_id, []).append(round_)
        for message in replay_messages:
            if message.host_only:
                # Teammate observations are saved as host-only messages so their
                # inspected tool blocks never become invented provider calls.
                # Their data provenance survives conversation memory rebuilds.
                if (message.role == "assistant" and message.speaker.get("collaboration_phase")
                        in {"plan", "baseline", "progress", "review", "verify", "build"}):
                    for block in message.blocks:
                        if (block.kind == "text" and isinstance(block.model_text, str)
                                and block.model_text.startswith("[Teammate observation from ")):
                            feedback = restore_feedback_message(block.model_text, run_id=message.run_id)
                            if feedback is not None:
                                api.append(feedback)
                continue
            if message.role == "companion":
                continue
            if message.role == "user":
                text = "\n".join(
                    b.model_text if b.model_text is not None else b.text
                    for b in message.blocks
                    if b.kind == "text"
                ).strip()
                images = [
                    (b.path, b.detail)
                    for b in message.blocks
                    if b.kind == "image" and b.path
                ]
                files = [b.path for b in message.blocks if b.kind == "file" and b.path]
                attachment_ids = {
                    b.path: b.attachment_id
                    for b in message.blocks
                    if b.kind in {"image", "file"}
                    and b.path
                    and b.attachment_id
                }
                attachment_kinds = {
                    b.path: (
                        self.attachments[b.attachment_id].kind
                        if b.attachment_id in self.attachments
                        else classify_reference_attachment(b.path)
                    )
                    for b in message.blocks
                    if b.kind in {"image", "file"} and b.path
                }
                if text or images or files:
                    api.append(
                        build_user_message(
                            text,
                            images,
                            files,
                            attachment_ids=attachment_ids,
                            attachment_kinds=attachment_kinds,
                            file_previews={b.path: b.preview_path for b in message.blocks
                                           if b.kind == "file" and b.preview_path},
                            file_sources={b.path: attachment_source_context(b.source_object, b.source_asset_id)
                                          for b in message.blocks if b.kind == "file" and (b.source_object or b.source_asset_id)},
                            file_video_positions={b.path: {"video_frame": b.video_frame, "video_time": b.video_time}
                                                  for b in message.blocks if b.kind == "file" and (b.video_frame >= 0 or b.video_time >= 0.0)},
                            local_references={b.path: b.local_reference for b in message.blocks
                                              if b.kind in {"image", "file"} and b.local_reference},
                        )
                    )
                continue

            for round_ in rounds_by_message.get(message.message_id, []):
                api.append(round_.entry)
                for block in round_.tools:
                    if isinstance(block, (QuestionBlock, PlanBlock)) and block.status == "waiting":
                        continue
                    api.append({"role": "tool", "tool_call_id": block.call_id,
                                "content": self._rebuilt_tool_result(block)})
                tool_images = list(dict.fromkeys(
                    path for block in round_.tools if isinstance(block, ToolCallBlock)
                    for path in block.image_paths if path))[-3:]
                if tool_images:
                    api.append(build_user_message(TOOL_IMAGE_OBSERVATION,
                                                  ((path, "auto") for path in tool_images)))
        self.api_messages = api
        if self.reasoning_history_rounds:
            rounds = [round_ for values in rounds_by_message.values() for round_ in values]
            projected, blocked = continue_without_missing_reasoning(
                api, rounds, only_round_keys=self.reasoning_history_rounds)
            if not blocked:
                self.api_messages = projected

    def prepare_reasoning_history(self, *, reasoning_profile: str) -> dict:
        """Recover authentic replay or continue closed legacy rounds as evidence.

        Only strict DeepSeek history needs a fresh data continuation for missing
        raw reasoning. Other model families retain their existing wire rules.
        This never runs a tool, changes the transcript, or restores removed
        history from before a compaction boundary.
        """
        with self.transcript.lock:
            replay_start, _ = self._compaction_replay_start()
            rounds = replay_rounds(self.transcript.messages[replay_start:], self.api_messages)
            prepared, recovered, observations = recover_reasoning(self.api_messages, rounds)
            continued = False
            blocked_reason = ""
            if reasoning_profile == "deepseek":
                projected, blocked_reason = continue_without_missing_reasoning(prepared, rounds)
                continued = not blocked_reason and projected != prepared
                prepared = projected
            if continued:
                self.reasoning_history_rounds.update(
                    str(entry["source"]["round_key"]) for entry in prepared
                    if isinstance(entry, dict) and isinstance(entry.get("source"), dict)
                    and entry["source"].get("kind") == "reasoning_history"
                    and entry["source"].get("round_key"))
            if prepared != self.api_messages:
                self.api_messages = prepared
                self.mark_updated()
                self.transcript.version += 1
            return {"recovered_count": recovered, "continued": continued,
                    "blocked": bool(blocked_reason), "reason": blocked_reason,
                    "migrated_observations": observations}

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        with self.transcript.lock:
            return {
                "id": self.id,
                "title": self.title,
                "model_key": self.model_key,
                "reasoning_by_model": dict(self.reasoning_by_model),
                "reply_language": self.reply_language,
                "kind": self.kind,
                "parent_session_id": self.parent_session_id,
                "root_session_id": self.root_session_id,
                "agent_name": self.agent_name,
                "agent_system_prompt": self.agent_system_prompt,
                "role_id": self.role_id,
                "role_state_id": self.role_state_id,
                "job_id": self.job_id,
                "stage_id": self.stage_id,
                "task_name": self.task_name,
                "spawn_depth": self.spawn_depth,
                "interaction_mode": self.interaction_mode,
                "permission_mode": self.permission_mode,
                "run_status": self.run_status,
                "final_result": self.final_result,
                "run_error": self.run_error,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "auto_continues": self.auto_continues,
                "stop_requested_at": self.stop_requested_at,
                "recovery_findings": deepcopy(self.recovery_findings),
                "pending_subagent_events": [
                    dict(event) for event in self.pending_subagent_events
                ],
                "queued_messages": deepcopy(self.queued_messages),
                "next_card_action_id": self._next_card_action_id,
                "card_action_run_id": self._card_action_run_id,
                "card_activity_run_id": str(getattr(self, "_activity_run_id", "") or "") if self._card_action_run_id else "",
                "card_message_start": self._card_action_message_start,
                "card_action_results": {key: dict(value) for key, value in self.card_action_results.items()},
                "companion_squad": deepcopy(self.companion_squad),
                "companion_roster": deepcopy(self.companion_roster),
                "team_mode": self.team_mode,
                "demo_mode": self.demo_mode,
                "demo_speed": self.demo_speed,
                "demo_step": self.demo_step,
                "demo_heroes": self.demo_heroes,
                "demo_crew": self.demo_crew,
                "generation_placeholder": self.generation_placeholder,
                "guide_outcomes": deepcopy(self.guide_outcomes),
                "hero_switches": deepcopy(self.hero_switches),
                "todos": [dict(item) for item in self.todos],
                "workspace_root": self.workspace_root,
                "tool_scope": dict(self.tool_scope),
                "training_scope_required": self.training_scope_required,
                "source_locations": normalize_source_locations(self.source_locations),
                "local_reference_draft": dict(self.local_reference_draft),
                "local_capture_draft": dict(self.local_capture_draft),
                "composer_draft": dict(self.composer_draft),
                "project_id": self.project_id,
                "project_path": self.project_path,
                "continuation_source_session_id": self.continuation_source_session_id,
                "continuation_source_project_id": self.continuation_source_project_id,
                "continuation_source_project_path": self.continuation_source_project_path,
                "continuation_warnings": list(self.continuation_warnings),
                "archived": self.archived,
                "pinned": self.pinned,
                "run_source_locations": normalize_source_locations(self.run_source_locations),
                "source_runs": normalize_source_runs(self.source_runs),
                "active_skills": [dict(item) for item in self.active_skills],
                "stopped_skills": dict(self.stopped_skills),
                "attachments": {
                    attachment_id: record.to_dict()
                    for attachment_id, record in self.attachments.items()
                },
                "remote_media": {
                    digest: dict(entry) for digest, entry in self.remote_media.items()
                },
                "created_at": self.created_at,
                "updated_at": self.updated_at,
                "transcript": self.transcript.to_dict(),
                "api_messages": deepcopy(self.api_messages),
                "reasoning_history_rounds": sorted(self.reasoning_history_rounds),
                "compactions": [dict(record) for record in self.compactions],
                "usage": self.usage.to_dict(),
            }

    @classmethod
    def from_dict(cls, data: dict) -> "Session":
        raw_depth = data.get("spawn_depth")
        spawn_depth = (
            int(raw_depth)
            if isinstance(raw_depth, (int, float)) and not isinstance(raw_depth, bool)
            else None
        )
        session = cls(
            session_id=str(data.get("id") or "") or None,
            title=str(data.get("title", "")),
            model_key=str(data.get("model_key", "")),
            reply_language=str(data.get("reply_language") or "auto"),
            kind=str(data.get("kind", "chat")),
            parent_session_id=str(data.get("parent_session_id") or ""),
            root_session_id=str(data.get("root_session_id") or ""),
            agent_name=str(data.get("agent_name") or "default"),
            agent_system_prompt=str(data.get("agent_system_prompt") or ""),
            role_id=str(data.get("role_id") or ""),
            role_state_id=str(data.get("role_state_id") or ""),
            job_id=str(data.get("job_id") or ""),
            stage_id=str(data.get("stage_id") or ""),
            task_name=str(data.get("task_name") or ""),
            spawn_depth=spawn_depth,
            interaction_mode=str(data.get("interaction_mode") or "agent"),
            permission_mode=str(
                data.get("permission_mode") or DEFAULT_PERMISSION_MODE
            ),
        )
        session.run_status = str(data.get("run_status") or "idle")
        squad = data.get("companion_squad")
        if isinstance(squad, dict):
            session.companion_squad = _restored_companion_squad(squad, session.id)
        session.companion_roster = restored_companion_roster(data.get("companion_roster", {}), session.id)
        if not session.companion_roster and session.companion_squad:
            previous = session.companion_squad
            session.companion_roster = merge_companion_roster(
                {}, previous["heroes"], session_id=session.id, source_id=previous["id"],
                source_created_at=previous.get("created_at", 0.0),
                primary_state_id=previous.get("primary_state_id", ""))
        team_mode = data.get("team_mode")
        # A chat saved before the toggle keeps working as a team when it had one.
        session.team_mode = (team_mode if isinstance(team_mode, bool) else
                             sum(1 for hero in session.companion_squad.get("heroes", ())
                                 if hero.get("turn_assigned")) > 1)
        session.demo_mode = data.get("demo_mode") is True
        speed = data.get("demo_speed")
        session.demo_speed = (float(speed) if isinstance(speed, (int, float)) and not isinstance(speed, bool)
                              and float(speed) in DEMO_SPEEDS else 1.0)
        session.demo_step = data.get("demo_step") is True
        heroes = data.get("demo_heroes")
        session.demo_heroes = (heroes if type(heroes) is int and 0 <= heroes <= MAX_DEMO_HEROES else 0)
        crew = data.get("demo_crew")
        session.demo_crew = (crew if type(crew) is int and 1 <= crew <= MAX_DEMO_HEROES else
                             session.demo_heroes or DEMO_DEFAULT_CREW)
        session.generation_placeholder = data.get("generation_placeholder") is not False
        outcomes = data.get("guide_outcomes")
        session.guide_outcomes = ({str(key)[:128]: dict(value) for key, value in list(outcomes.items())[-GUIDE_OUTCOME_LIMIT:]
                                   if isinstance(value, dict)} if isinstance(outcomes, dict) else {})
        switches = data.get("hero_switches")
        session.hero_switches = ({str(key)[:256]: dict(value) for key, value in list(switches.items())[-HERO_SWITCH_LIMIT:]
                                  if isinstance(value, dict)} if isinstance(switches, dict) else {})
        local_draft = data.get("local_reference_draft")
        session.local_reference_draft = dict(local_draft) if isinstance(local_draft, dict) else {}
        capture_draft = data.get("local_capture_draft")
        session.local_capture_draft = dict(capture_draft) if isinstance(capture_draft, dict) else {}
        composer = data.get("composer_draft")
        session.composer_draft = dict(composer) if isinstance(composer, dict) else {}
        session.project_id = str(data.get("project_id") or "")
        session.project_path = str(data.get("project_path") or "")
        session.continuation_source_session_id = str(data.get("continuation_source_session_id") or "")
        session.continuation_source_project_id = str(data.get("continuation_source_project_id") or "")
        session.continuation_source_project_path = str(data.get("continuation_source_project_path") or "")
        warnings = data.get("continuation_warnings")
        session.continuation_warnings = [str(value) for value in warnings if isinstance(value, str)] if isinstance(warnings, list) else []
        session.archived = data.get("archived") is True
        session.pinned = data.get("pinned") is True
        session.final_result = str(data.get("final_result") or "")
        session.run_error = str(data.get("run_error") or "")
        started_at = data.get("started_at")
        finished_at = data.get("finished_at")
        session.started_at = float(started_at) if isinstance(started_at, (int, float)) else None
        session.finished_at = float(finished_at) if isinstance(finished_at, (int, float)) else None
        auto_continues = data.get("auto_continues")
        session.auto_continues = (auto_continues if isinstance(auto_continues, int)
                                  and not isinstance(auto_continues, bool) and auto_continues > 0 else 0)
        stop_requested_at = data.get("stop_requested_at")
        session.stop_requested_at = (float(stop_requested_at) if isinstance(stop_requested_at, (int, float))
                                     and not isinstance(stop_requested_at, bool) else 0.0)
        findings = data.get("recovery_findings")
        session.recovery_findings = ({key: [str(item)[:400] for item in value][:32]
                                      for key, value in findings.items() if key in {"lost", "unknown"}
                                      and isinstance(value, list)} if isinstance(findings, dict) else {})
        pending_events = data.get("pending_subagent_events", [])
        session.pending_subagent_events = (
            [
                dict(event)
                for event in pending_events
                if isinstance(event, dict) and event.get("agent_id")
            ]
            if isinstance(pending_events, list)
            else []
        )
        queued = data.get("queued_messages", [])
        session.queued_messages = (
            [
                deepcopy(entry)
                for entry in queued
                if isinstance(entry, dict) and queued_message_has_content(entry)
            ]
            if isinstance(queued, list)
            else []
        )
        session._next_card_action_id = str(data.get("next_card_action_id") or "")[:256]
        session._card_action_run_id = str(data.get("card_action_run_id") or "")[:256]
        start = data.get("card_message_start", 0)
        session._card_action_message_start = max(0, start) if type(start) is int else 0
        if session.companion_squad.get("run_id"):
            session._activity_run_id = str(session.companion_squad["run_id"])[:256]
            session._activity_run_started_at = session.started_at
        if session._card_action_run_id and data.get("card_activity_run_id"):
            session._activity_run_id = str(data["card_activity_run_id"])[:256]
            session._activity_run_started_at = session.started_at
        stored_card_results = data.get("card_action_results")
        if isinstance(stored_card_results, dict):
            session.card_action_results = {
                str(key)[:256]: dict(value) for key, value in stored_card_results.items()
                if isinstance(value, dict) and str(value.get("card_action_id", "")) == str(key)
                and str(value.get("session_id", "")) == session.id
            }
        todos = data.get("todos", [])
        session.todos = (
            [dict(item) for item in todos if isinstance(item, dict) and item.get("id")]
            if isinstance(todos, list)
            else []
        )
        session.source_locations = normalize_source_locations(data.get("source_locations"))
        session.run_source_locations = normalize_source_locations(data.get("run_source_locations")) or normalize_source_locations(session.source_locations)
        session.source_runs = normalize_source_runs(data.get("source_runs"))
        workspace_root = data.get("workspace_root", "")
        session.workspace_root = (
            workspace_root if isinstance(workspace_root, str) else ""
        )
        raw_scope = data.get("tool_scope")
        session.training_scope_required = (data.get("training_scope_required") is True
            or (isinstance(raw_scope, dict) and raw_scope.get("kind") == "training"))
        session.tool_scope = (dict(raw_scope) if isinstance(raw_scope, dict)
                              else {} if raw_scope is None else {"kind": "invalid"})
        raw_reasoning = data.get("reasoning_by_model", {})
        if isinstance(raw_reasoning, dict):
            for raw_key, raw_level in list(raw_reasoning.items())[
                :MAX_REASONING_MODEL_PREFERENCES
            ]:
                key = str(raw_key).strip()
                level = str(raw_level).strip().lower()
                if key and level:
                    session.reasoning_by_model[key] = level
        session.created_at = float(data.get("created_at", time.time()))
        session.updated_at = float(data.get("updated_at", session.created_at))
        active_skills = data.get("active_skills", [])
        session.active_skills = []
        if isinstance(active_skills, list):
            seen_identities: set[str] = set()
            active_bytes = 0
            for item in active_skills[:64]:
                if not isinstance(item, dict):
                    continue
                content_hash = str(item.get("content_hash", "")).strip()
                content = item.get("content")
                identifier = str(item.get("identifier") or item.get("name") or "")
                identity = _skill_identity(item.get("path"), identifier)
                try:
                    content_size = _content_size(content) if isinstance(content, str) else 0
                except UnicodeEncodeError:
                    content_size = 0
                if (
                    not content_hash
                    or identity in seen_identities
                    or not isinstance(content, str)
                    or not content
                    or content_size > MAX_ACTIVE_SKILL_BYTES
                    or active_bytes + content_size > MAX_ACTIVE_SKILLS_TOTAL_BYTES
                ):
                    continue
                seen_identities.add(identity)
                active_bytes += content_size
                activated_at = item.get("activated_at")
                session.active_skills.append(
                    {
                        "name": str(item.get("name", "")),
                        "identifier": identifier,
                        "source": str(item.get("source", "")),
                        "path": str(item.get("path", "")),
                        "content_hash": content_hash,
                        "activated_at": (
                            float(activated_at)
                            if isinstance(activated_at, (int, float))
                            else session.created_at
                        ),
                        "activation": (
                            item.get("activation")
                            if item.get("activation") in {"explicit", "implicit"}
                            else "implicit"
                        ),
                        "content": content,
                    }
                )
        raw_stopped = data.get("stopped_skills", {})
        session.stopped_skills = {
            str(key)[:128]: str(value)[:256] for key, value in list(raw_stopped.items())[:64]
        } if isinstance(raw_stopped, dict) else {}
        session.transcript = Transcript.from_dict(data.get("transcript", {}))
        raw_usage = data.get("usage")
        session.usage = UsageLedger.from_dict(raw_usage if isinstance(raw_usage, dict) else None)
        raw_attachments = data.get("attachments", {})
        if isinstance(raw_attachments, dict):
            for item in raw_attachments.values():
                if not isinstance(item, dict):
                    continue
                record = AttachmentRecord.from_dict(item)
                if record is not None:
                    session.attachments[record.id] = record
        raw_remote_media = data.get("remote_media", {})
        if isinstance(raw_remote_media, dict):
            valid_remote_media: dict[str, dict] = {}
            for digest, entry in raw_remote_media.items():
                if (
                    not isinstance(digest, str)
                    or len(digest) != _SHA256_HEX_LENGTH
                    or not isinstance(entry, dict)
                    or not str(entry.get("url") or "").startswith(("https://", "http://"))
                ):
                    continue
                uploaded_at = entry.get("uploaded_at", 0.0)
                valid_remote_media[digest] = {
                    "url": str(entry["url"]),
                    "path": str(entry.get("path") or ""),
                    "uploaded_at": (
                        float(uploaded_at)
                        if isinstance(uploaded_at, (int, float)) and not isinstance(uploaded_at, bool)
                        else 0.0
                    ),
                }
            session.remote_media = dict(list(valid_remote_media.items())[-MAX_REMOTE_MEDIA_ENTRIES:])
        for message in session.transcript.messages:
            for block in message.blocks:
                if block.kind not in {"image", "file"} or not block.path:
                    continue
                record = session.attachments.get(block.attachment_id)
                if record is not None:
                    if block.kind == "file":
                        block.display_classification = (record.path, record.kind)
                    continue
                try:
                    record = session.register_attachment(
                        block.path,
                        (
                            "image"
                            if block.kind == "image"
                            else classify_reference_attachment(block.path)
                        ),
                    )
                except (OSError, ValueError):
                    continue
                block.attachment_id = record.id
                if block.kind == "file":
                    block.display_classification = (record.path, record.kind)
        api_messages = data.get("api_messages", [])
        session.api_messages = deepcopy(api_messages) if isinstance(api_messages, list) else []
        round_keys = data.get("reasoning_history_rounds")
        if isinstance(round_keys, list):
            session.reasoning_history_rounds = {
                key for key in round_keys if isinstance(key, str)
                and key.startswith(("provider:", "legacy:")) and len(key) <= 320}
        raw_compactions = data.get("compactions", [])
        if isinstance(raw_compactions, list):
            session.compactions = [
                {
                    "id": str(record.get("id") or uuid.uuid4().hex)[:64],
                    "created_at": float(record["created_at"])
                    if isinstance(record.get("created_at"), (int, float)) else session.created_at,
                    "summary": str(record.get("summary") or "")[:MAX_SUMMARY_CHARS],
                    "boundary_message_id": str(record.get("boundary_message_id") or "")[:256],
                    "replaced_messages": int(record["replaced_messages"])
                    if type(record.get("replaced_messages")) is int else 0,
                    "tokens_before": int(record["tokens_before"]) if type(record.get("tokens_before")) is int else 0,
                    "tokens_after": int(record["tokens_after"]) if type(record.get("tokens_after")) is int else 0,
                    "method": record.get("method") if record.get("method") in {"model", "digest"} else "digest",
                }
                for record in raw_compactions[-MAX_COMPACTION_RECORDS:]
                if isinstance(record, dict) and str(record.get("summary") or "").strip()
            ]
        attachments_by_path = {
            record.path: record.id
            for record in session.attachments.values()
        }
        for message in session.api_messages:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if (
                    not isinstance(part, dict)
                    or part.get("type") not in {"local_image", "local_file"}
                    or part.get("attachment_id")
                ):
                    continue
                attachment_id = attachments_by_path.get(str(part.get("path") or ""))
                if attachment_id:
                    part["attachment_id"] = attachment_id
        return session
