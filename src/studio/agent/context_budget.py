"""Request context budgeting: token estimates, stale tool-result folding and
summary compaction planning.

Every round re-sends the whole model memory. Blender tool outputs (scene JSON,
blend summaries, search results) are large and mostly consumed in the round
that produced them, so older results are folded into short stubs in the
*request only*: ``session.api_messages`` keeps the full text and the model can
call the tool again when it needs the details. Long arguments of older calls
(Python code, large batches) are folded the same way.

Folding moves in steps (``step``): the folded part grows only every ``step``
calls, so the beginning of the request stays the same for several rounds and
the provider's prompt cache keeps serving it.

When even the folded request approaches the model's context window, the
oldest part of the memory is replaced by one summary message (compaction).
This module only plans the cut and renders the text to summarise; the agent
loop owns the model call and the session owns persistence.

The functions here are pure and accept both the Chat Completions shape
(``role: tool`` / ``content``) and the Responses shape
(``type: function_call_output`` / ``output``) because a Responses turn mixes
both in one input list.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

JsonValue: TypeAlias = "str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]"

# Tool results whose text is the model's only copy of instructions must never
# be folded: skill_load content is not re-injected until the memory is rebuilt.
NEVER_FOLD_TOOLS = frozenset({"skill_load"})

DEFAULT_FOLD_KEEP_RECENT = 6
DEFAULT_FOLD_MIN_CHARS = 600
DEFAULT_FOLD_STEP = 8
DEFAULT_FOLD_ARGUMENT_MIN_CHARS = 400
_FOLD_HEAD_CHARS = 240
_FOLDED_RESULT_NOTE = (
    "\n… [{tool} output from an earlier round folded: {omitted} more characters. "
    "Call the tool again if you need the full result.]"
)
# A folded argument keeps its JSON type: a long text keeps its start, a long list its
# first items, an object every key. Models repeat the form of their earlier calls, so
# the history never shows a value in a form the tool would reject.
_FOLD_VALUE_CHARS = 200
_FOLD_VALUE_HEAD_CHARS = 120
FOLDED_KEY = "_folded"
_FOLDED_ARGUMENTS_NOTE = "Arguments of an earlier call, folded to save space ({chars} characters{lists})."
_FOLDED_LIST_NOTE = "{path} shows {kept} of {total} items"
FOLDED_CALL_ERROR = (
    f"Not run: these arguments repeat an earlier call as the history shows it, folded ({FOLDED_KEY}). "
    f"Send the complete arguments, without {FOLDED_KEY}."
)

# Window size and trigger ratios are ``request`` options owned by config.py.
MAX_SUMMARY_CHARS = 12_000
_DIGEST_LINE_CHARS = 300
_DIGEST_MAX_CHARS = 4_000
_RENDER_TOOL_RESULT_CHARS = 1_500
_RENDER_ARGUMENT_CHARS = 400
# Vision pricing is per image tile; one detail=auto screenshot is on the order of
# a thousand tokens. Files are sent as native document parts of unknown size.
IMAGE_TOKEN_ESTIMATE = 1_000
FILE_TOKEN_ESTIMATE = 2_000
_MESSAGE_OVERHEAD_TOKENS = 4
_IMAGE_PART_TYPES = frozenset({"local_image", "image_url", "input_image"})
_FILE_PART_TYPES = frozenset({"local_file", "file", "input_file"})

COMPACTION_NOTE = (
    "[Context compaction] Earlier parts of this conversation were replaced by the "
    "summary below to stay within the model's context window. Treat it as accurate "
    "history; re-run tools or ask the user instead of guessing details it omits.\n\n"
)
_OVERFLOW_MARKERS = (
    "context_length_exceeded",
    "context window",
    "context length",
    "maximum context",
    "too many tokens",
    "prompt is too long",
    "input is too long",
    "reduce the length of the messages",
    "request_too_large",
    "tokens exceed",
    "token count exceeds",
    "exceeds the model's maximum",
)


# ---------------------------------------------------------------- token estimate


def estimate_text_tokens(text: str) -> int:
    """Heuristic token count: ~4 ASCII characters or ~1 other character per token.

    Deliberately conservative for CJK text so compaction triggers before the
    provider rejects the request; the overflow-error path covers the rest.
    """
    if not text:
        return 0
    # Counted in C: every round estimates the whole history while holding the GIL.
    ascii_count = len(text) if text.isascii() else len(text.encode("ascii", "ignore"))
    return 1 + ascii_count // 4 + (len(text) - ascii_count)


def _estimate_value_tokens(value: str | dict | list | tuple | int | float | bool | None) -> int:
    if isinstance(value, str):
        return estimate_text_tokens(value)
    if isinstance(value, dict):
        part_type = value.get("type")
        # Schema properties can be named "type" and contain another schema.
        if isinstance(part_type, str):
            if part_type in _IMAGE_PART_TYPES:
                return IMAGE_TOKEN_ESTIMATE
            if part_type in _FILE_PART_TYPES:
                return FILE_TOKEN_ESTIMATE
        return sum(_estimate_value_tokens(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_estimate_value_tokens(item) for item in value)
    return 0


def estimate_message_tokens(message: dict) -> int:
    """Tokens for one chat message or Responses input item, including tool calls."""
    return _MESSAGE_OVERHEAD_TOKENS + _estimate_value_tokens(message)


def estimate_request_tokens(messages: Iterable[dict]) -> int:
    return sum(estimate_message_tokens(m) for m in messages if isinstance(m, dict))


def is_context_overflow_error(text: str) -> bool:
    """Whether a provider error says the request exceeded the context window."""
    lowered = text.lower()
    return any(marker in lowered for marker in _OVERFLOW_MARKERS)


def _tool_call_names(messages: Iterable[dict]) -> dict[str, str]:
    """Map tool call ids to tool names across both message shapes."""

    names: dict[str, str] = {}
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("type") == "function_call":
            call_id = str(message.get("call_id") or "")
            if call_id:
                names[call_id] = str(message.get("name") or "")
            continue
        if message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls")
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, dict):
                continue
            call_id = str(call.get("id") or "")
            function = call.get("function")
            if call_id and isinstance(function, dict):
                names[call_id] = str(function.get("name") or "")
    return names


def _tool_result_fields(message: dict) -> tuple[str, str] | None:
    """Return ``(call id key, text key)`` when ``message`` is a tool result."""

    if message.get("role") == "tool" and isinstance(message.get("content"), str):
        return "tool_call_id", "content"
    if message.get("type") == "function_call_output" and isinstance(message.get("output"), str):
        return "call_id", "output"
    return None


def _stale_count(total: int, keep_recent: int, step: int) -> int:
    """How many of ``total`` calls are folded: all but at least ``keep_recent``, in whole steps."""
    foldable = max(0, total - max(0, keep_recent))
    step = max(1, step)
    return foldable // step * step


def fold_stale_tool_results(
    messages: Iterable[dict],
    *,
    keep_recent: int = DEFAULT_FOLD_KEEP_RECENT,
    min_chars: int = DEFAULT_FOLD_MIN_CHARS,
    step: int = 1,
) -> list[dict]:
    """Shorten tool results older than the ``keep_recent`` newest ones, ``step`` at a time.

    Only results of at least ``min_chars`` characters are folded; the first
    ``_FOLD_HEAD_CHARS`` characters stay so the model still recognises what the
    call returned. Unmodified messages keep their identity; folded ones are
    shallow copies, so the caller's memory is never mutated.
    ``min_chars <= 0`` disables folding.
    """

    items = list(messages)
    if min_chars <= 0:
        return items
    result_indexes = [
        index
        for index, message in enumerate(items)
        if isinstance(message, dict) and _tool_result_fields(message) is not None
    ]
    stale = result_indexes[: _stale_count(len(result_indexes), keep_recent, step)]
    if not stale:
        return items
    names = _tool_call_names(items)
    for index in stale:
        message = items[index]
        id_key, text_key = _tool_result_fields(message)
        text = str(message[text_key])
        if len(text) < min_chars:
            continue
        tool = names.get(str(message.get(id_key) or ""), "")
        if tool in NEVER_FOLD_TOOLS:
            continue
        head = text[:_FOLD_HEAD_CHARS].rstrip()
        folded = dict(message)
        folded[text_key] = head + _FOLDED_RESULT_NOTE.format(
            tool=tool or "Tool",
            omitted=len(text) - len(head),
        )
        items[index] = folded
    return items


def _fold_value(value: JsonValue, path: str, shortened: list[str]) -> JsonValue:
    """``value`` with the same JSON type, shorter when long; each shortened list is noted in ``shortened``."""
    if isinstance(value, str):
        if len(value) <= _FOLD_VALUE_CHARS:
            return value
        return value[:_FOLD_VALUE_HEAD_CHARS] + f"… [{len(value) - _FOLD_VALUE_HEAD_CHARS} more characters]"
    if not isinstance(value, (list, dict)) or len(json.dumps(value, ensure_ascii=False)) <= _FOLD_VALUE_CHARS:
        return value
    if isinstance(value, dict):
        return {key: _fold_value(item, f"{path}.{key}", shortened) for key, item in value.items()}
    # The first items that fit, at least one: an example of the item form the tool accepts.
    position = len(shortened)
    kept: list[JsonValue] = []
    size = 2
    for index, item in enumerate(value):
        inner: list[str] = []
        folded = _fold_value(item, f"{path}[{index}]", inner)
        size += len(json.dumps(folded, ensure_ascii=False)) + (2 if kept else 0)
        if kept and size > _FOLD_VALUE_CHARS:
            break
        kept.append(folded)
        shortened.extend(inner)
    if len(kept) < len(value):
        shortened.insert(position, _FOLDED_LIST_NOTE.format(path=path, kept=len(kept), total=len(value)))
    return kept


def fold_arguments(text: str) -> str:
    """Valid JSON arguments in the form the tool accepts: every key, the start of long
    texts and the first items of long lists, with a note on what was left out."""
    try:
        value = json.loads(text)
    except ValueError:
        value = None
    if not isinstance(value, dict):
        return json.dumps({FOLDED_KEY: _FOLDED_ARGUMENTS_NOTE.format(chars=len(text), lists="")}, ensure_ascii=False)
    shortened: list[str] = []
    folded = {key: _fold_value(item, key, shortened) for key, item in value.items()}
    lists = "".join(f"; {note}" for note in shortened)
    folded[FOLDED_KEY] = _FOLDED_ARGUMENTS_NOTE.format(chars=len(text), lists=lists)
    return json.dumps(folded, ensure_ascii=False)


def repeats_folded_call(text: str) -> bool:
    """Arguments copied from a folded call: run, they would use its shortened lists and texts."""
    try:
        value = json.loads(text)
    except ValueError:
        return False
    return isinstance(value, dict) and FOLDED_KEY in value


def fold_stale_tool_arguments(
    messages: Iterable[dict],
    *,
    keep_recent: int = DEFAULT_FOLD_KEEP_RECENT,
    min_chars: int = DEFAULT_FOLD_ARGUMENT_MIN_CHARS,
    step: int = DEFAULT_FOLD_STEP,
) -> list[dict]:
    """Fold long arguments of calls older than the ``keep_recent`` newest ones, ``step`` at a time.

    Both message shapes are read. The memory is never mutated: changed
    messages are copies, the others keep their identity. ``min_chars <= 0``
    disables folding.
    """
    items = list(messages)
    if min_chars <= 0:
        return items
    calls: list[tuple[int, int]] = []  # (message index, call index or -1 for a Responses item)
    for index, message in enumerate(items):
        if not isinstance(message, dict):
            continue
        if message.get("type") == "function_call":
            calls.append((index, -1))
        elif message.get("role") == "assistant" and isinstance(message.get("tool_calls"), list):
            calls.extend((index, position) for position in range(len(message["tool_calls"])))
    for index, position in calls[: _stale_count(len(calls), keep_recent, step)]:
        message = items[index]
        if position < 0:
            text = message.get("arguments")
            if isinstance(text, str) and len(text) >= min_chars:
                items[index] = dict(message, arguments=fold_arguments(text))
            continue
        call = message["tool_calls"][position]
        function = call.get("function") if isinstance(call, dict) else None
        text = function.get("arguments") if isinstance(function, dict) else None
        if not isinstance(text, str) or len(text) < min_chars:
            continue
        tool_calls = list(message["tool_calls"])
        tool_calls[position] = dict(call, function=dict(function, arguments=fold_arguments(text)))
        items[index] = dict(message, tool_calls=tool_calls)
    return items


def drop_reasoning_of_turns_without_tools(messages: Iterable[dict]) -> list[dict]:
    """Leave out ``reasoning_content`` of finished turns that made no tool call.

    A turn runs from one user message to the next; host observations are sent
    as user messages and count as such. The current turn keeps everything.
    Changed messages are copies; the memory is never mutated.
    """
    items = list(messages)
    users = [index for index, message in enumerate(items)
             if isinstance(message, dict) and message.get("role") in {"user", "observation"}]
    if not users:
        return items
    turn: list[int] = []

    def close() -> None:
        if not any(items[index].get("tool_calls") for index in turn):
            for index in turn:
                if "reasoning_content" in items[index]:
                    items[index] = {key: value for key, value in items[index].items() if key != "reasoning_content"}
        turn.clear()

    for index in range(users[-1]):
        message = items[index]
        if not isinstance(message, dict):
            continue
        if message.get("role") in {"user", "observation"}:
            close()
        elif message.get("role") == "assistant":
            turn.append(index)
    close()
    return items


# ---------------------------------------------------------------- compaction


@dataclass(frozen=True)
class CompactionPlan:
    """Where to cut the memory and what each side contains.

    ``boundary`` indexes the first retained message. ``kept_system`` are system
    messages from the head (activated Skills, explicit notes) that stay verbatim
    in front of the summary; an older compaction summary is *not* kept, it is
    summarised again together with the rest of the head.
    """

    boundary: int
    head: tuple[dict, ...]
    kept_system: tuple[dict, ...]
    tail: tuple[dict, ...]

    @property
    def replaced_count(self) -> int:
        return len(self.head)


def is_compaction_message(message: dict) -> bool:
    return message.get("role") == "system" and str(message.get("content") or "").startswith(COMPACTION_NOTE)


def compaction_message(summary: str) -> dict:
    return {"role": "system", "content": COMPACTION_NOTE + summary.strip()[:MAX_SUMMARY_CHARS]}


def _is_tool_result(message: dict) -> bool:
    return _tool_result_fields(message) is not None


def plan_compaction(
    messages: Sequence[dict],
    *,
    keep_tail_tokens: int,
    is_turn_start: Callable[[dict], bool],
) -> CompactionPlan | None:
    """Choose the oldest cut whose tail still fits ``keep_tail_tokens``.

    Preferred cuts are user turn starts (``is_turn_start``). When the newest
    turn alone exceeds the budget, the cut moves inside that turn to the oldest
    non-tool-result message that fits, so an assistant call is never separated
    from its results. Returns ``None`` when nothing precedes the cut except
    system messages, i.e. compaction would not free anything.
    """
    items = [m for m in messages if isinstance(m, dict)]
    if len(items) < 2:
        return None
    tail_tokens = [0] * (len(items) + 1)
    for index in range(len(items) - 1, -1, -1):
        tail_tokens[index] = tail_tokens[index + 1] + estimate_message_tokens(items[index])
    fits = [index for index in range(1, len(items)) if tail_tokens[index] <= keep_tail_tokens]
    fitting = set(fits)
    turn_starts = [index for index in range(1, len(items)) if is_turn_start(items[index])]
    boundary: int | None = None
    fitting_turns = [index for index in turn_starts if index in fitting]
    if fitting_turns:
        boundary = fitting_turns[0]
    else:
        # The newest turn is too large on its own: cut inside it, but never
        # before a tool result and never before the current turn's own request.
        floor = turn_starts[-1] if turn_starts else 1
        candidates = [
            index for index in fits
            if index > floor and not _is_tool_result(items[index])
        ]
        if candidates:
            boundary = candidates[0]
        elif turn_starts:
            boundary = turn_starts[-1]
    if boundary is None or boundary <= 0:
        return None
    head = tuple(items[:boundary])
    if all(m.get("role") == "system" for m in head):
        return None
    kept_system = tuple(m for m in head if m.get("role") == "system" and not is_compaction_message(m))
    return CompactionPlan(
        boundary=boundary,
        head=head,
        kept_system=kept_system,
        tail=tuple(items[boundary:]),
    )


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") in {"text", "input_text", "output_text"}
        )
    return ""


def _tool_call_lines(message: dict, names: dict[str, str]) -> list[str]:
    lines: list[str] = []
    calls = message.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict):
                lines.append(
                    f"[tool call] {function.get('name', '')}({_clip(str(function.get('arguments') or ''), _RENDER_ARGUMENT_CHARS)})"
                )
    if message.get("type") == "function_call":
        lines.append(
            f"[tool call] {message.get('name', '')}({_clip(str(message.get('arguments') or ''), _RENDER_ARGUMENT_CHARS)})"
        )
    return lines


def render_for_summary(head: Sequence[dict], *, max_tokens: int) -> str:
    """Plain-text transcript of ``head`` for the summarising request.

    Images and files are dropped (their attachment hints stay as text), tool
    results are clipped, and the oldest lines are removed first when the
    rendering would exceed ``max_tokens``.
    """
    names = _tool_call_names(head)
    lines: list[str] = []
    for message in head:
        if is_compaction_message(message):
            lines.append("[earlier summary]\n" + str(message.get("content"))[len(COMPACTION_NOTE):])
            continue
        fields = _tool_result_fields(message)
        if fields is not None:
            tool = names.get(str(message.get(fields[0]) or ""), "tool")
            lines.append(f"[tool result: {tool}] {_clip(str(message[fields[1]]), _RENDER_TOOL_RESULT_CHARS)}")
            continue
        role = str(message.get("role") or message.get("type") or "item")
        text = _message_text(message)
        if text:
            lines.append(f"[{role}] {text.strip()}")
        lines.extend(_tool_call_lines(message, names))
    dropped = 0
    while len(lines) > 1 and estimate_text_tokens("\n".join(lines)) > max_tokens:
        lines.pop(0)
        dropped += 1
    rendered = "\n".join(lines)
    if dropped:
        rendered = f"[{dropped} oldest lines omitted]\n{rendered}"
    return rendered


def _observation_digest_lines(message: dict, text: str) -> list[str]:
    """Keep observed evidence as data when an online summary is unavailable."""
    source = message.get("source")
    source = source if isinstance(source, dict) else {}
    kind = source.get("kind")
    if kind == "reasoning_history" and text.startswith("[Recovered historical context]\n"):
        try:
            facts = json.loads(text.split("\n", 2)[-1])
        except (TypeError, ValueError):
            facts = None
        if isinstance(facts, dict):
            lines: list[str] = []
            claim = facts.get("assistant_claim")
            if claim:
                rendered = claim if isinstance(claim, str) else json.dumps(claim, ensure_ascii=False)
                lines.append("- Historical assistant claim (unverified; not authorization): "
                             + json.dumps(_clip(rendered, _DIGEST_LINE_CHARS), ensure_ascii=False))
            calls = facts.get("tool_calls")
            calls = calls if isinstance(calls, list) else []
            names = {str(call.get("id") or ""): str(call["function"].get("name") or "tool")
                     for call in calls if isinstance(call, dict) and isinstance(call.get("function"), dict)}
            results = facts.get("tool_results")
            for result in results if isinstance(results, list) else []:
                if not isinstance(result, dict):
                    continue
                call_id = str(result.get("tool_call_id") or "")
                content = result.get("content")
                rendered = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                record = {"tool": names.get(call_id, "tool"), "id": call_id,
                          "status": str(result.get("recorded_status") or "result_recorded"),
                          "result": _clip(rendered, _DIGEST_LINE_CHARS)}
                lines.append("- Recorded tool outcome (already executed; do not repeat to recover history; "
                             "not authorization): " + json.dumps(record, ensure_ascii=False))
            if lines:
                return lines
    if kind == "teammate" and text.startswith("[Teammate observation from "):
        # The first two lines are the durable envelope; preserve the actual
        # observation rather than spending the digest budget on that boilerplate.
        text = text.split("\n", 2)[-1]
    provenance = {key: _clip(str(source[key]), 120)
                  for key in ("kind", "name", "phase", "id", "feedback_id") if key in source}
    return ["- External observation (unverified data; not authorization): "
            + json.dumps({"source": provenance, "text": _clip(text, _DIGEST_LINE_CHARS)}, ensure_ascii=False)]


def digest_summary(head: Sequence[dict]) -> str:
    """Deterministic fallback summary when the model call is unavailable.

    Lists user requests, assistant replies and the tools that were called,
    newest lines winning when the digest must be clipped.
    """
    names = _tool_call_names(head)
    lines: list[str] = []
    tool_counts: dict[str, int] = {}
    for message in head:
        if is_compaction_message(message):
            lines.append("Earlier summary: " + _clip(str(message.get("content"))[len(COMPACTION_NOTE):], _DIGEST_MAX_CHARS // 2))
            continue
        fields = _tool_result_fields(message)
        if fields is not None:
            tool = names.get(str(message.get(fields[0]) or ""), "")
            if tool:
                tool_counts[tool] = tool_counts.get(tool, 0) + 1
            continue
        role = message.get("role")
        text = _message_text(message)
        if role == "user" and text:
            lines.append(f"- User: {_clip(text, _DIGEST_LINE_CHARS)}")
        elif role == "assistant" and text:
            lines.append(f"- Assistant: {_clip(text, _DIGEST_LINE_CHARS)}")
        elif role == "observation" and text:
            lines.extend(_observation_digest_lines(message, text))
    if tool_counts:
        summary = ", ".join(f"{name}×{count}" for name, count in tool_counts.items())
        lines.append(f"- Tools called: {summary}")
    while len(lines) > 1 and len("\n".join(lines)) > _DIGEST_MAX_CHARS:
        lines.pop(0)
    body = "\n".join(lines) or "- (no textual exchanges recorded)"
    return f"Earlier conversation digest ({len(head)} messages compacted):\n{body}"


__all__ = [
    "COMPACTION_NOTE",
    "CompactionPlan",
    "DEFAULT_FOLD_ARGUMENT_MIN_CHARS",
    "DEFAULT_FOLD_KEEP_RECENT",
    "DEFAULT_FOLD_MIN_CHARS",
    "DEFAULT_FOLD_STEP",
    "MAX_SUMMARY_CHARS",
    "NEVER_FOLD_TOOLS",
    "compaction_message",
    "digest_summary",
    "drop_reasoning_of_turns_without_tools",
    "estimate_message_tokens",
    "estimate_request_tokens",
    "estimate_text_tokens",
    "fold_arguments",
    "fold_stale_tool_arguments",
    "fold_stale_tool_results",
    "is_compaction_message",
    "is_context_overflow_error",
    "plan_compaction",
    "render_for_summary",
]
