"""类型化消息块与线程安全的会话记录。

一条 assistant 消息 = 有序块列表(参考主流 agent 客户端的 block 模型):
  TextBlock      正文(流式增长)
  ImageBlock     用户参考图
  FileBlock      用户参考文件(PDF / 文档 / 代码等)
  ReasoningBlock 思考(可折叠, 记录起止时间)
  ToolCallBlock  工具调用(pending/running/success/error 生命周期)
  QuestionBlock  Agent 提问(waiting/assumed/answered/skipped/cancelled 生命周期)
  PlanBlock      Agent 计划评审(waiting/approved/rejected/cancelled 生命周期)
  SubagentBlock  子 Agent 任务卡片(真实状态由对应 Session 提供)
  ErrorBlock     错误提示

写入方(工作线程)持锁改块后调用 ``touch()``;
读取方(UI 每帧)持锁遍历渲染, 并用 ``version`` 判断是否需要落盘/跟随滚动。
"""

from __future__ import annotations

import itertools
import threading
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass, field

from .speaker_identity import normalize_speaker
from ..local_references.models import normalize_local_reference

_uid_counter = itertools.count(1)


def _next_uid() -> int:
    return next(_uid_counter)


@dataclass
class TextBlock:
    text: str = ""
    # Optional model-facing text. The UI continues to show ``text``; this lets the
    # host preserve an explicit /skill marker while sending its consumed form.
    model_text: str | None = None
    reference_text: str | None = None
    uid: int = field(default_factory=_next_uid)
    kind: str = "text"


@dataclass
class ImageBlock:
    path: str = ""
    name: str = ""
    detail: str = "auto"
    attachment_id: str = ""
    uid: int = field(default_factory=_next_uid)
    kind: str = "image"
    source_locations: list[dict] = field(default_factory=list)
    local_reference: dict = field(default_factory=dict)


@dataclass
class FileBlock:
    path: str = ""
    name: str = ""
    attachment_id: str = ""
    preview_path: str = ""
    source_object: str = ""
    source_asset_id: str = ""
    video_frame: int = -1
    video_time: float = -1.0
    model_structure: str = ""
    uid: int = field(default_factory=_next_uid)
    kind: str = "file"
    display_classification: tuple[str, str] = ("", "")
    source_locations: list[dict] = field(default_factory=list)
    local_reference: dict = field(default_factory=dict)


@dataclass
class ReasoningBlock:
    text: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    uid: int = field(default_factory=_next_uid)
    kind: str = "reasoning"
    # All display blocks from one provider response share this identity.  Only
    # its first block stores a committed replay record; display ``text`` can be
    # a summary and must never be mistaken for the provider's raw reasoning.
    provider_round_id: str = ""
    provider_replay: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.time()
        return max(0.0, end - self.started_at)

    @property
    def running(self) -> bool:
        return self.finished_at is None


@dataclass
class ToolCallBlock:
    call_id: str = ""
    tool_name: str = ""
    arguments: str = ""
    status: str = "pending"  # pending / running / success / error / cancelled
    result: str = ""
    image_paths: list[str] = field(default_factory=list)
    output_assets: list[dict] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    uid: int = field(default_factory=_next_uid)
    kind: str = "tool_call"


@dataclass
class QuestionBlock:
    call_id: str = ""
    tool_name: str = "question"
    arguments: str = ""
    questions: list[dict] = field(default_factory=list)
    # waiting / assumed (continued with the recommended answers) / answered / skipped / cancelled / error
    status: str = "waiting"
    answers: list[dict] = field(default_factory=list)
    result: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    uid: int = field(default_factory=_next_uid)
    kind: str = "question"


@dataclass
class PlanBlock:
    call_id: str = ""
    tool_name: str = "submit_plan"
    arguments: str = ""
    title: str = ""
    content: str = ""      # plan body, markdown
    status: str = "waiting"  # waiting / approved / rejected / cancelled / error
    feedback: str = ""     # user's revision feedback when rejected
    result: str = ""       # paired tool result text
    saved_path: str = ""   # markdown export path, "" = not saved
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    uid: int = field(default_factory=_next_uid)
    kind: str = "plan"


@dataclass
class SubagentBlock:
    agent_id: str = ""
    task_name: str = ""
    agent_name: str = "default"
    status: str = "running"
    result_preview: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    uid: int = field(default_factory=_next_uid)
    kind: str = "subagent"


@dataclass
class ErrorBlock:
    message: str = ""
    uid: int = field(default_factory=_next_uid)
    kind: str = "error"
    message_id: str = ""
    message_values: dict[str, str | int] = field(default_factory=dict)


@dataclass
class CheckpointBlock:
    """The run paused without failing and can be continued.

    ``reason`` says why; in every case the last request or round did not run:

    - "rounds": the run used all its tool rounds. Continuing starts another run
      with the same budget, which never grows.
    - "no_progress": the last ``rounds`` tool rounds repeated failures or the
      same call; the user may add guidance before continuing.
    - "service_busy": the model service stayed busy through a limited pause.
    - "balance": the account balance ran out.
    - "auth": the model service rejected the credentials (login or API key).
    - "file_switch": another file was opened during the run; it continues
      when its file is open again.
    - "token_limit": the task used the user's token limit; ``marker`` is the
      limit in tokens. Only the user continues it.
    - "recovery": Blender exited or another file was opened during the run, and
      some of its scene changes are probably missing or uncertain; the user
      continues after a check. ``marker`` is "<missing>:<uncertain>".

    ``paused_at`` is the wall-clock time of the pause, ``provider`` the model
    service that refused ("official" or a personal provider) and ``marker`` the
    model binding that was refused ("balance", "auth"), so the host can continue
    on its own once the blocker is gone.
    """

    rounds: int = 0
    reason: str = "rounds"
    paused_at: float = 0.0
    provider: str = ""
    marker: str = ""
    uid: int = field(default_factory=_next_uid)
    kind: str = "checkpoint"


@dataclass
class RetryBlock:
    """Transient "retrying (N/M)" indicator while a failed model request is re-sent.

    The agent loop removes it before the next attempt starts; ``reason`` keeps the
    underlying error for a tooltip without painting it as a terminal failure.
    ``busy`` marks an overloaded upstream and ``retry_at`` is the wall-clock time
    of the next attempt. ``paused`` means the round used up its retries and the
    run now retries at a slow interval; ``paused_at`` is when that pause began.
    """

    attempt: int = 0
    limit: int = 0
    reason: str = ""
    busy: bool = False
    retry_at: float = 0.0
    paused: bool = False
    paused_at: float = 0.0
    uid: int = field(default_factory=_next_uid)
    kind: str = "retry"


Block = (
    TextBlock
    | ImageBlock
    | FileBlock
    | ReasoningBlock
    | ToolCallBlock
    | QuestionBlock
    | PlanBlock
    | SubagentBlock
    | ErrorBlock
    | CheckpointBlock
    | RetryBlock
)

_BLOCK_TYPES = {
    "text": TextBlock,
    "image": ImageBlock,
    "file": FileBlock,
    "reasoning": ReasoningBlock,
    "tool_call": ToolCallBlock,
    "question": QuestionBlock,
    "plan": PlanBlock,
    "subagent": SubagentBlock,
    "error": ErrorBlock,
    "checkpoint": CheckpointBlock,
    "retry": RetryBlock,
}

# 序列化时排除的字段(uid 运行期生成, kind 由类型决定)。
_SKIP_FIELDS = {"uid", "kind"}


def _normalize_suggestions(raw) -> list[dict]:
    """Keep persisted suggestion chips bounded and backward-compatible."""
    if not isinstance(raw, (list, tuple)):
        return []
    result = []
    for item in raw[:12]:
        if not isinstance(item, dict):
            continue
        action_id = item.get("id", item.get("action_id", item.get("action")))
        label = item.get("label") or item.get("title")
        if (not isinstance(action_id, str) or not action_id.strip()
                or not isinstance(label, str) or not label.strip()):
            continue
        value = {
            "id": action_id.strip()[:80],
            "label": " ".join(label.split())[:80],
            "reason": " ".join(str(item.get("reason", "")).split())[:320],
            "enabled": bool(item.get("enabled", True)),
            "disabled_reason": str(item.get("disabled_reason", ""))[:320],
            "status": str(item.get("status", "ready"))[:24],
            "status_reason": str(item.get("status_reason", ""))[:320],
        }
        for key in ("icon", "category", "execution_mode", "source"):
            if isinstance(item.get(key), str):
                value[key] = item[key][:160]
        # Follow-up targets are complete user prompts, not short object ids.
        # Keep the runtime parser's 2048-character limit through save/reopen.
        if isinstance(item.get("target"), str):
            value["target"] = item["target"].strip()[:2048]
        value["requires_confirmation"] = bool(item.get("requires_confirmation", False))
        try:
            value["confidence"] = max(0.0, min(1.0, float(item.get("confidence", 0.5))))
        except (TypeError, ValueError):
            value["confidence"] = 0.5
        result.append(value)
    return result


def _block_to_dict(block: Block) -> dict:
    data = {k: v for k, v in vars(block).items() if k not in _SKIP_FIELDS}
    data["kind"] = block.kind
    if block.kind in {"image", "file"}:
        data["local_reference"] = normalize_local_reference(block.local_reference)
    if isinstance(block, ReasoningBlock):
        data["provider_replay"] = deepcopy(block.provider_replay)
    return data


def _block_from_dict(data: dict) -> Block | None:
    cls = _BLOCK_TYPES.get(data.get("kind", ""))
    if cls is None:
        return None
    kwargs = {k: v for k, v in data.items() if k != "kind"}
    if cls in {ImageBlock, FileBlock}:
        kwargs["local_reference"] = normalize_local_reference(kwargs.get("local_reference"))
    if cls is ReasoningBlock:
        kwargs["provider_round_id"] = str(kwargs.get("provider_round_id") or "")[:256]
        replay = kwargs.get("provider_replay")
        kwargs["provider_replay"] = deepcopy(replay) if isinstance(replay, dict) else {}
    try:
        return cls(**kwargs)
    except TypeError:
        return None


@dataclass
class Message:
    role: str  # "user" / "assistant" / local-only "companion"
    blocks: list[Block] = field(default_factory=list)
    speaker: dict = field(default_factory=dict)
    suggestions: list[dict] = field(default_factory=list)
    # Stable local anchors; provider serialization continues to use blocks only.
    message_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    run_id: str = ""
    card_action_id: str = ""
    host_only: bool = False

    def __post_init__(self) -> None:
        self.speaker = normalize_speaker(self.speaker)
        self.suggestions = _normalize_suggestions(self.suggestions)

    def to_dict(self) -> dict:
        return {"role": self.role, "blocks": [_block_to_dict(b) for b in self.blocks],
                "speaker": normalize_speaker(self.speaker),
                "suggestions": _normalize_suggestions(self.suggestions),
                "message_id": self.message_id, "run_id": self.run_id, "card_action_id": self.card_action_id, "host_only": self.host_only}

    @classmethod
    def from_dict(cls, data: dict) -> "Message":
        blocks = [b for b in (_block_from_dict(d) for d in data.get("blocks", ())) if b]
        suggestions = _normalize_suggestions(data.get("suggestions", ()))
        if any(item["id"] == "write_intent" for item in suggestions):
            from ..scene_actions.suggestions import upgrade_legacy_conversation_suggestions
            text = "\n".join(block.text for block in blocks if isinstance(block, TextBlock))
            suggestions = upgrade_legacy_conversation_suggestions(text, suggestions)
        return cls(role=data.get("role", "assistant"), blocks=blocks,
                   speaker=normalize_speaker(data.get("speaker")),
                   suggestions=suggestions,
                   message_id=str(data.get("message_id") or uuid.uuid4().hex)[:256],
                   run_id=str(data.get("run_id") or "")[:256],
                   card_action_id=str(data.get("card_action_id") or "")[:256],
                   host_only=data.get("host_only") is True)


# These values identify messages emitted by the host's execution lifecycle.
# They are deliberately kept separate from ``role == companion``: card dialogue
# and a model-authored companion answer use that same local role.
_RUNTIME_SPEECH_KINDS = frozenset({
    "joined", "handoff", "tool_result", "tool_error", "completed", "waiting_for_user",
    "error", "cancelled", "interrupted", "incomplete",
})


def message_speech_origin(message: Message) -> str:
    """Return a frozen local speech source, tolerating pre-origin histories."""
    value = message.speaker.get("speech_origin") if isinstance(message.speaker, dict) else ""
    return str(value or "").strip().casefold()


def is_runtime_speech(message: Message) -> bool:
    """Whether a companion row is host execution commentary, not hero dialogue."""
    if message.role != "companion" or any(not isinstance(block, TextBlock) for block in message.blocks):
        return False
    origin = message_speech_origin(message)
    if origin:
        return origin in {"runtime", "host", "host_status", "system"}
    # Older ordinary squad rows have no origin field. For card history, only
    # stable lifecycle event IDs identify local text. An untagged reply can be
    # a real model answer, so never infer its source from wording or host_only.
    kind = str(message.speaker.get("speech_kind", "") or "").strip().casefold()
    if not message.host_only and kind in _RUNTIME_SPEECH_KINDS:
        return True
    if message.host_only and message.message_id.startswith("companion:"):
        parts = message.message_id.split(":", 2)
        event = parts[2] if len(parts) == 3 else ""
        return event == "complete" or event.startswith(("greeting:", "step:", "error:"))
    return False


def latest_dialogue_reply_index(messages: list[Message] | tuple[Message, ...], *, kind: str = "chat") -> int | None:
    """Find the latest real reply without letting local status replace its tail."""
    if kind != "chat":
        return None
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if is_runtime_speech(message):
            continue
        if message.role == "assistant" and any(
                isinstance(block, ErrorBlock) or
                isinstance(block, (QuestionBlock, PlanBlock)) and block.status in {"waiting", "running", "pending"}
                for block in message.blocks):
            # A visible error/question/plan is a live blocker. Do not place a
            # suggestion action under an older answer while it still needs the
            # user's attention. Tool evidence remains available in the row.
            return None
        if (message.role == "assistant" or
                message.role == "companion" and message_speech_origin(message) == "model"):
            return index
        # Any newer human or other dialogue retires an older suggestion entry.
        return None
    return None


class Transcript:
    """会话消息记录。锁保护 messages 结构与块内容, version 单调递增。"""

    def __init__(self):
        self.lock = threading.RLock()
        self.messages: list[Message] = []
        self.version = 0

    def touch(self) -> None:
        with self.lock:
            self.version += 1

    def add_message(self, role: str, *, speaker: dict | None = None) -> Message:
        msg = Message(role=role, speaker=normalize_speaker(speaker))
        with self.lock:
            self.messages.append(msg)
            self.version += 1
        return msg

    def to_dict(self) -> dict:
        with self.lock:
            return {"messages": [m.to_dict() for m in self.messages]}

    @classmethod
    def from_dict(cls, data: dict) -> "Transcript":
        transcript = cls()
        transcript.messages = [Message.from_dict(d) for d in data.get("messages", ())]
        return transcript
