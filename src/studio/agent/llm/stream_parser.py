"""Chat Completions / Responses 流式增量聚合。

OpenAI 协议的 tool_calls 以 ``{index, id?, function:{name?, arguments片段}}`` 形式
分片下发, 需按 index 累积; 思考通道兼容 ``reasoning_content``(DeepSeek 等) 与
``reasoning``(部分网关)，以及 Responses 的 reasoning summary typed events。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..usage import TokenUsage, normalize_usage

# 网关把上游瞬时故障包成 SSE error 事件时常见的 code/type 片段; 数字状态码另判。
_RETRYABLE_ERROR_TOKENS = (
    "server_error",
    "rate_limit",
    "overloaded",
    "timeout",
    "unavailable",
    "upstream",
)
_RETRYABLE_ERROR_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})
# 其中表示上游过载的部分: 稍后可以成功, 同一模型的其它请求也应退避。余额不足除外。
_BUSY_ERROR_TOKENS = ("rate_limit", "overloaded", "too_many_requests")
_BUSY_ERROR_STATUSES = frozenset({429, 529})
_QUOTA_ERROR_MARKER = "insufficient_quota"


def _error_is_retryable(error: dict) -> bool:
    """按 code/type/status 判定 SSE 错误事件是否为瞬时故障; 未知一律不重试。"""
    for key in ("code", "type", "status"):
        value = error.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            if value in _RETRYABLE_ERROR_STATUSES:
                return True
            continue
        text = str(value or "").strip().lower()
        if not text:
            continue
        if text.isdigit() and int(text) in _RETRYABLE_ERROR_STATUSES:
            return True
        if any(token in text for token in _RETRYABLE_ERROR_TOKENS):
            return True
    return False


def _error_is_busy(error: dict) -> bool:
    """SSE 错误事件是否表示上游过载 (429/529、rate_limit、overloaded); 余额不足不算。"""
    values = [error.get(key) for key in ("code", "type", "status")]
    if any(str(value or "").strip().lower() == _QUOTA_ERROR_MARKER for value in values):
        return False
    for value in values:
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            if value in _BUSY_ERROR_STATUSES:
                return True
            continue
        text = str(value or "").strip().lower()
        if text.isdigit() and int(text) in _BUSY_ERROR_STATUSES:
            return True
        if any(token in text for token in _BUSY_ERROR_TOKENS):
            return True
    return False


def stream_error_busy(event: dict) -> bool:
    """Responses 的 ``error`` / ``response.failed`` 事件是否表示上游过载 (可重试且忙)。"""
    kind = event.get("type")
    if kind == "response.failed":
        response = event.get("response") or {}
        error = response.get("error") or event.get("error") or {}
    elif kind == "error":
        error = event.get("error") or event
    else:
        return False
    return isinstance(error, dict) and _error_is_retryable(error) and _error_is_busy(error)


@dataclass
class ToolCallDraft:
    index: int
    call_id: str = ""
    name: str = ""
    arguments: str = ""

    def to_api_dict(self) -> dict:
        return {
            "id": self.call_id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class ImageGenerationCall:
    index: int
    item_id: str = ""
    status: str = ""
    result_b64: str = ""
    is_partial: bool = False


@dataclass
class StreamAccumulator:
    content: str = ""
    reasoning: str = ""
    finish_reason: str = ""
    incomplete_reason: str = ""
    input_tokens: int | None = None
    # Input tokens the provider served from its prompt cache, when it reports them.
    cached_input_tokens: int | None = None
    cache_write_tokens: int | None = None
    total_tokens: int | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    raw_usage: dict = field(default_factory=dict)
    response_id: str = ""
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    error: str = ""
    error_retryable: bool = False
    error_busy: bool = False
    provider_tools_seen: bool = False
    provider_round_id: str = ""
    provider_api_mode: str = ""
    provider_reasoning_profile: str = ""
    # The generation limit the request sent; None when the service chose its own default.
    request_output_limit: int | None = None
    _chat_reasoning_content: str | None = None
    _is_responses: bool = False
    _tool_calls: dict[int, ToolCallDraft] = field(default_factory=dict)
    _completed_tool_indexes: set[int] = field(default_factory=set)
    _response_output_items: dict[int, dict] = field(default_factory=dict)
    _image_generation_calls: dict[int, ImageGenerationCall] = field(
        default_factory=dict
    )
    _reasoning_text_by_index: dict[int, str] = field(default_factory=dict)
    _raw_reasoning_text_by_index: dict[int, str] = field(default_factory=dict)
    _raw_reasoning_parts: dict[tuple[int, int], str] = field(default_factory=dict)
    _reasoning_kind_by_index: dict[int, str] = field(default_factory=dict)
    _reasoning_text_indexes: set[int] = field(default_factory=set)
    _content_text_indexes: set[int] = field(default_factory=set)

    @property
    def tool_calls(self) -> list[ToolCallDraft]:
        return [self._tool_calls[i] for i in sorted(self._tool_calls)]

    @property
    def has_incomplete_tool_calls(self) -> bool:
        return self._is_responses and any(index not in self._completed_tool_indexes for index in self._tool_calls)

    @property
    def response_output_items(self) -> list[dict]:
        return [self._response_output_items[i] for i in sorted(self._response_output_items)]

    @property
    def response_output_items_with_indices(self) -> list[tuple[int, dict]]:
        """Return Responses output items without losing provider output indexes."""

        return [
            (index, self._response_output_items[index])
            for index in sorted(self._response_output_items)
        ]

    @property
    def image_generation_calls(self) -> list[ImageGenerationCall]:
        return [
            self._image_generation_calls[i]
            for i in sorted(self._image_generation_calls)
            if self._image_generation_calls[i].result_b64
        ]

    def reasoning_text_for(self, output_index: int) -> str:
        """Return the complete reasoning text captured for one Responses item."""

        return self._reasoning_text_by_index.get(output_index, "")

    def raw_reasoning_text_for(self, output_index: int) -> str:
        """Return raw ``reasoning_text`` content, excluding summary text."""

        return self._raw_reasoning_text_by_index.get(output_index, "")

    @property
    def raw_reasoning_items(self) -> list[tuple[int, str]]:
        """Return raw reasoning items that can be replayed to Responses."""

        return [
            (index, text)
            for index, text in sorted(self._raw_reasoning_text_by_index.items())
            if text
        ]

    @property
    def replay_reasoning_content(self) -> str | None:
        """Actual provider reasoning, never the visible Responses summary.

        ``None`` means the provider did not supply replayable text. An explicit
        empty Chat field stays empty; callers must not invent missing reasoning.
        """
        if self._is_responses:
            items = self.raw_reasoning_items
            return "".join(text for _, text in items) if items else None
        return self._chat_reasoning_content

    def feed(self, chunk: dict) -> tuple[str, str]:
        """消费一个 chunk, 返回 (reasoning_delta, content_delta)。"""
        usage = chunk.get("usage")
        if not isinstance(usage, dict) and isinstance(chunk.get("response"), dict):
            usage = chunk["response"].get("usage")
        if isinstance(usage, dict):
            self.usage = self.usage.merge(normalize_usage(usage))
            for key, value in usage.items():
                if isinstance(value, dict) and isinstance(self.raw_usage.get(key), dict):
                    self.raw_usage[key] = {**self.raw_usage[key], **value}
                elif value is not None:
                    self.raw_usage[key] = value
            self.input_tokens = self.usage.input
            self.output_tokens = self.usage.output
            self.cached_input_tokens = self.usage.cache_read
            self.cache_write_tokens = self.usage.cache_write
            self.total_tokens = self.usage.total
            self.reasoning_tokens = self.usage.reasoning
        response = chunk.get("response")
        identifier = response.get("id") if isinstance(response, dict) else chunk.get("id")
        if isinstance(identifier, str):
            self.response_id = identifier
        chunk_type = str(chunk.get("type") or "")
        if chunk_type.startswith("response.") or chunk_type == "error":
            self._is_responses = True
            return self._feed_response_event(chunk)
        return self._feed_chat_chunk(chunk)

    def _feed_chat_chunk(self, chunk: dict) -> tuple[str, str]:
        choices = chunk.get("choices") or ()
        if not choices:
            return "", ""
        choice = choices[0] or {}
        if choice.get("finish_reason"):
            self.finish_reason = str(choice["finish_reason"])
            if self.finish_reason not in {"stop", "tool_calls", "function_call"}:
                self.incomplete_reason = self.finish_reason
        delta = choice.get("delta") or {}

        reasoning_delta = delta.get("reasoning_content") or delta.get("reasoning") or ""
        raw_parts = [delta[key] for key in ("reasoning_content", "reasoning") if isinstance(delta.get(key), str)]
        if raw_parts:
            raw = next((part for part in raw_parts if part), "")
            self._chat_reasoning_content = (self._chat_reasoning_content or "") + raw
        if reasoning_delta:
            self.reasoning += reasoning_delta

        content_delta = delta.get("content") or ""
        if content_delta:
            self.content += content_delta

        for entry in delta.get("tool_calls") or ():
            index = int(entry.get("index", 0))
            draft = self._tool_calls.setdefault(index, ToolCallDraft(index=index))
            if entry.get("id"):
                draft.call_id = str(entry["id"])
            function = entry.get("function") or {}
            if function.get("name"):
                draft.name += str(function["name"])
            if function.get("arguments"):
                draft.arguments += str(function["arguments"])

        return str(reasoning_delta), str(content_delta)

    def _feed_response_event(self, event: dict) -> tuple[str, str]:
        event_type = str(event.get("type") or "")
        event_namespace = event_type.split(".", 2)
        if (len(event_namespace) >= 2 and event_namespace[0] == "response"
                and event_namespace[1].endswith("_call")
                and event_namespace[1] != "function_call"):
            # A native tool may already have run before its output item arrives.
            self.provider_tools_seen = True
        response = event.get("response")
        if isinstance(response, dict):
            # Gateways may send only a terminal event with the whole response.
            # Observe native actions even when this response failed or truncated,
            # without consuming its unfinished client-side calls or display text.
            for item in response.get("output") or ():
                if isinstance(item, dict) and item.get("type") not in {"message", "reasoning", "function_call"}:
                    self.provider_tools_seen = True
        reasoning_delta = ""
        content_delta = ""

        if event_type in {
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
        }:
            index = int(event.get("output_index", 0))
            self._reasoning_text_indexes.add(index)
            reasoning_delta = str(event.get("delta") or "")
            kind = "text" if event_type == "response.reasoning_text.delta" else "summary"
            if kind == "text":
                self._record_raw_reasoning(index, int(event.get("content_index", 0)), reasoning_delta, append=True)
            self._append_reasoning_text(index, reasoning_delta, kind=kind)
        elif event_type == "response.reasoning_text.done":
            index = int(event.get("output_index", 0))
            text = str(event.get("text") or event.get("delta") or "")
            if text:
                content_index = event.get("content_index")
                if isinstance(content_index, int):
                    self._record_raw_reasoning(index, content_index, text, append=False)
                else:
                    current = self.raw_reasoning_text_for(index)
                    if current != text:
                        self._raw_reasoning_parts = {
                            key: part for key, part in self._raw_reasoning_parts.items()
                            if key[0] != index
                        }
                        self._record_raw_reasoning(index, 0, text, append=False)
                self._replace_reasoning_text(index, self.raw_reasoning_text_for(index), kind="text")
                self._reasoning_text_indexes.add(index)
        elif event_type == "response.output_text.delta":
            index = int(event.get("output_index", 0))
            self._content_text_indexes.add(index)
            content_delta = str(event.get("delta") or "")
            self.content += content_delta
        elif event_type == "response.function_call_arguments.delta":
            index = int(event.get("output_index", 0))
            draft = self._tool_calls.setdefault(index, ToolCallDraft(index=index))
            draft.arguments += str(event.get("delta") or "")
        elif event_type == "response.image_generation_call.partial_image":
            self.provider_tools_seen = True
            encoded = event.get("partial_image_b64")
            if isinstance(encoded, str) and encoded:
                self._record_image_generation_call(
                    int(event.get("output_index", 0)),
                    item_id=str(event.get("item_id") or ""),
                    status="partial",
                    result_b64=encoded,
                    is_partial=True,
                )
        elif event_type in {"response.output_item.added", "response.output_item.done"}:
            item = event.get("item")
            if isinstance(item, dict):
                if item.get("type") not in {"message", "reasoning", "function_call"}:
                    self.provider_tools_seen = True
                index = int(event.get("output_index", len(self._response_output_items)))
                if event_type == "response.output_item.done":
                    self._response_output_items[index] = dict(item)
                    self._capture_final_raw_reasoning(index, item)
                    self._complete_response_tool(index, item)
                item_reasoning, item_content = self._consume_response_item(index, item)
                if event_type == "response.output_item.done":
                    if index not in self._reasoning_text_indexes and item_reasoning:
                        self._reasoning_text_indexes.add(index)
                        reasoning_delta = item_reasoning
                        self._replace_reasoning_text(
                            index,
                            item_reasoning,
                            kind=self._reasoning_item_kind(item),
                        )
                    if index not in self._content_text_indexes and item_content:
                        self._content_text_indexes.add(index)
                        content_delta = item_content
                        self.content += item_content
        elif event_type == "response.completed":
            self.finish_reason = "stop"
            response = event.get("response") or {}
            if response.get("status", "completed") != "completed":
                details = response.get("incomplete_details") or {}
                self.incomplete_reason = str(details.get("reason") or response.get("status") or "incomplete")
                self.finish_reason = self.incomplete_reason
            output = response.get("output") or ()
            for index, item in enumerate(output):
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "function_call" and item.get("call_id"):
                    index = next((i for i, draft in self._tool_calls.items() if draft.call_id == item["call_id"]), index)
                self._response_output_items[index] = dict(item)
                self._capture_final_raw_reasoning(index, item)
                self._complete_response_tool(index, item)
                item_reasoning, item_content = self._consume_response_item(index, item)
                if index not in self._reasoning_text_indexes and item_reasoning:
                    self._reasoning_text_indexes.add(index)
                    reasoning_delta += item_reasoning
                    self._replace_reasoning_text(
                        index,
                        item_reasoning,
                        kind=self._reasoning_item_kind(item),
                    )
                if index not in self._content_text_indexes and item_content:
                    self._content_text_indexes.add(index)
                    content_delta += item_content
                    self.content += item_content
        elif event_type == "response.incomplete":
            response = event.get("response") or {}
            details = response.get("incomplete_details") or {}
            self.finish_reason = str(details.get("reason") or "incomplete")
            self.incomplete_reason = self.finish_reason
        elif event_type == "response.failed":
            self.finish_reason = "failed"
            response = event.get("response") or {}
            self._set_error(response.get("error") or event.get("error") or {})
        elif event_type == "error":
            self._set_error(event.get("error") or event)

        return reasoning_delta, content_delta

    def _complete_response_tool(self, index: int, item: dict) -> None:
        if item.get("type") != "function_call":
            return
        if item.get("status") in {"incomplete", "in_progress"}:
            self._completed_tool_indexes.discard(index)
        else:
            self._completed_tool_indexes.add(index)

    def _append_reasoning_text(self, output_index: int, text: str, *, kind: str) -> None:
        if not text:
            return
        self._reasoning_text_by_index[output_index] = (
            self._reasoning_text_by_index.get(output_index, "") + text
        )
        self._reasoning_kind_by_index[output_index] = kind
        self.reasoning = "".join(
            self._reasoning_text_by_index[index]
            for index in sorted(self._reasoning_text_by_index)
        )

    def _replace_reasoning_text(self, output_index: int, text: str, *, kind: str) -> None:
        self._reasoning_text_by_index[output_index] = text
        self._reasoning_kind_by_index[output_index] = kind
        self.reasoning = "".join(
            self._reasoning_text_by_index[index]
            for index in sorted(self._reasoning_text_by_index)
        )

    def _record_raw_reasoning(self, output_index: int, content_index: int, text: str, *, append: bool) -> None:
        key = (output_index, content_index)
        self._raw_reasoning_parts[key] = self._raw_reasoning_parts.get(key, "") + text if append else text
        self._raw_reasoning_text_by_index[output_index] = "".join(
            part for (index, _), part in sorted(self._raw_reasoning_parts.items()) if index == output_index
        )

    def _capture_final_raw_reasoning(self, output_index: int, item: dict) -> None:
        """Completion payloads may carry raw text absent from summary deltas."""
        if item.get("type") != "reasoning":
            return
        parts = {index: str(part.get("text") or "") for index, part in enumerate(item.get("content") or ())
                 if isinstance(part, dict) and part.get("type") == "reasoning_text"}
        if any(parts.values()):
            self._raw_reasoning_parts = {key: text for key, text in self._raw_reasoning_parts.items()
                                         if key[0] != output_index}
            for content_index, text in parts.items():
                self._record_raw_reasoning(output_index, content_index, text, append=False)

    def _set_error(self, error: dict | str) -> None:
        if isinstance(error, dict):
            self.error = str(error.get("message") or error.get("code") or "Response failed")
            self.error_retryable = _error_is_retryable(error)
            self.error_busy = self.error_retryable and _error_is_busy(error)
        else:
            self.error = str(error or "Response failed")
            self.error_retryable = False
            self.error_busy = False

    def _consume_response_item(self, index: int, item: dict) -> tuple[str, str]:
        item_type = str(item.get("type") or "")
        if item_type == "image_generation_call":
            result = item.get("result")
            self._record_image_generation_call(
                index,
                item_id=str(item.get("id") or ""),
                status=str(item.get("status") or ""),
                result_b64=result if isinstance(result, str) else "",
                is_partial=False,
            )
            return "", ""
        if item_type == "function_call":
            draft = self._tool_calls.setdefault(index, ToolCallDraft(index=index))
            if item.get("call_id"):
                draft.call_id = str(item["call_id"])
            if item.get("name"):
                draft.name = str(item["name"])
            if item.get("arguments") is not None:
                # done/completed item 带完整参数，替换已累计 delta，避免重复。
                full_arguments = str(item.get("arguments") or "")
                if full_arguments:
                    draft.arguments = full_arguments
            return "", ""
        if item_type == "reasoning":
            text = "".join(
                str(part.get("text") or "")
                for part in item.get("content") or ()
                if isinstance(part, dict) and part.get("type") == "reasoning_text"
            )
            if not text:
                text = "".join(
                    str(part.get("text") or "")
                    for part in item.get("summary") or ()
                    if isinstance(part, dict) and part.get("type") == "summary_text"
                )
            return text, ""
        if item_type == "message":
            text = "".join(
                str(part.get("text") or "")
                for part in item.get("content") or ()
                if isinstance(part, dict) and part.get("type") == "output_text"
            )
            return "", text
        return "", ""

    @staticmethod
    def _reasoning_item_kind(item: dict) -> str:
        if any(
            isinstance(part, dict) and part.get("type") == "reasoning_text" and part.get("text")
            for part in item.get("content") or ()
        ):
            return "text"
        return "summary"

    def _record_image_generation_call(
        self,
        index: int,
        *,
        item_id: str,
        status: str,
        result_b64: str,
        is_partial: bool,
    ) -> None:
        current = self._image_generation_calls.get(index)
        if current is not None:
            incoming_has_result = bool(result_b64)
            if current.result_b64 and not incoming_has_result:
                result_b64 = current.result_b64
                is_partial = current.is_partial
            if current.item_id and not item_id:
                item_id = current.item_id
            if current.result_b64 and not current.is_partial and is_partial:
                return
        self._image_generation_calls[index] = ImageGenerationCall(
            index=index,
            item_id=item_id,
            status=status,
            result_b64=result_b64,
            is_partial=is_partial,
        )
