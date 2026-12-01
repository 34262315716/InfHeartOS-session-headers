"""Bounded, explicitly scoped inference over the shared model registry.

Callers freeze their domain ownership before dispatch and validate it again when
applying a result. This module never resolves a replacement model or retries a
request. Its bounded in-memory ledger contains no prompts, credentials or URLs.

Each model has its own concurrency limit, eight requests at first, which
halves when the upstream reports it is busy and grows back after successes;
within a model, interactive requests go first and background requests leave
them a slot. Sixteen requests in flight across the add-on is a safety valve
against runaway fan-out that ordinary use does not reach.
"""
from __future__ import annotations

import base64
import binascii
from collections import deque
from collections.abc import Callable, Generator, Iterator
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import logging
from pathlib import Path
import sys
import threading
import time
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

from ..agent import llm
from ..agent.llm import openai_client
from ..agent.llm.headers import resolve_extra_headers
from ..agent.llm.stream_parser import stream_error_busy

if TYPE_CHECKING:
    from ..agent.config import ModelOption
    from ..agent.llm import AttachmentMaterializer

try:
    from ...logger import logger
except (ImportError, ValueError):  # Allow isolated loading in tests/tools.
    logger = logging.getLogger(__name__)

_SAFE_EXTRA = frozenset({"temperature", "top_p", "frequency_penalty", "presence_penalty", "seed",
    "reasoning_effort", "reasoning", "thinking", "enable_thinking", "thinking_budget", "output_config",
    "verbosity", "service_tier", "response_format", "text"})
_TOKEN_KEYS = ("max_output_tokens", "max_completion_tokens", "max_tokens")
_WATCHDOG_THREAD = threading.Thread
# Requests in flight across the add-on. Per-model limits (see _ModelLanes) govern
# ordinary use; this only stops runaway fan-out, so reaching it is logged.
_GLOBAL_REQUEST_LIMIT = 16
_SLOTS = threading.BoundedSemaphore(_GLOBAL_REQUEST_LIMIT)
# Request priorities within one model's limit (see _ModelLanes).
INTERACTIVE = "interactive"
BACKGROUND = "background"
_LEDGER_LOCK = threading.Lock()
_LEDGER: deque[UsageRecord] = deque(maxlen=256)
_OFFICIAL_PROVIDER = "official"
OFFICIAL_BILLING_SOURCE = "official_credits"  # settled in genesis_cp by the addon backend
PERSONAL_BILLING_SOURCE = "personal_api"
# The official backend answers HTTP 429 insufficient_quota while the genesis_cp balance is too low.
OFFICIAL_QUOTA_MESSAGE = ("Not enough Genesis CP for the official model. "
                          "Exchange Tripo credits for Genesis CP in the Account Center, then retry.")
# Told about every record as it enters the ledger (worker thread); the host uses it to refresh balances.
_USAGE_LISTENER: Callable[[UsageRecord], None] | None = None
# Reads the official account balance on the main thread; the host installs it. Runs
# paused on an exhausted balance continue once it rises.
_BALANCE_PROBE: Callable[[], Decimal | None] | None = None
# Default limits of one streamed Genesis response. The idle limit sits above the
# transport read timeout so heartbeats during long silent reasoning still pass.
GENESIS_STREAM_IDLE_SECONDS = 600.0
GENESIS_RESPONSE_LIMIT_SECONDS = 3600.0
# Genesis renders these ``LLMError.message_id`` values translated.
STREAM_IDLE_MESSAGE = "The model stopped sending data for {seconds} seconds. Retry, or check the model service."
RESPONSE_LIMIT_MESSAGE = "The model response ran longer than {minutes} minutes and was stopped. No retry was sent."


@dataclass(frozen=True)
class UsageRecord:
    request_id: str
    purpose: str
    model_key: str
    provider: str
    billing_source: str
    owner_digest: str
    revision_digest: str
    status: str
    elapsed_seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    # Tokens are reported by the provider. A token count is not a price.
    cost: float | None = None


@dataclass(frozen=True)
class ImageResult:
    data: bytes
    mime_type: str


class ModelRequestError(ValueError):
    """Host-authored, secret-free request failure safe for UI presentation."""


class ModelServiceBusyError(ModelRequestError):
    """The upstream model service is busy; the same request can succeed later.

    ``retry_after`` is the service's suggested wait in seconds, when it sent one.
    """

    def __init__(self, retry_after: float | None = None) -> None:
        super().__init__("The model service is busy. Try again in a moment.")
        self.retry_after = retry_after


@dataclass
class _Lane:
    limit: int
    in_use: int = 0
    successes: int = 0
    waiting_interactive: int = 0


class _ModelLanes:
    """Per-model concurrency that backs off when the upstream says it is busy.

    A busy outcome (HTTP 429 other than insufficient quota, 529, or an overload
    stream error) halves the model's limit, at least one request; every
    ``regrow_after`` successes in a row add one back, up to ``full``.
    Interactive requests may use the whole limit. Background requests wait
    while an interactive request waits and leave one slot free unless the limit
    is one.
    """

    def __init__(self, full: int = 8, regrow_after: int = 3) -> None:
        self._full, self._regrow_after = full, regrow_after
        self._condition = threading.Condition()
        self._lanes: dict[str, _Lane] = {}

    def limit(self, key: str) -> int:
        with self._condition:
            lane = self._lanes.get(key)
            return self._full if lane is None else lane.limit

    def enter(self, key: str, priority: str, give_up: Callable[[], bool]) -> bool:
        """Take one of the model's slots; False once ``give_up`` turns true first."""
        if priority not in {INTERACTIVE, BACKGROUND}:
            raise ValueError(f"Unknown request priority: {priority}")
        with self._condition:
            lane = self._lanes.setdefault(key, _Lane(self._full))
            interactive = priority == INTERACTIVE
            lane.waiting_interactive += 1 if interactive else 0
            try:
                while True:
                    if (lane.in_use < lane.limit if interactive else
                            lane.waiting_interactive == 0 and lane.in_use < max(1, lane.limit - 1)):
                        lane.in_use += 1
                        return True
                    if give_up():
                        return False
                    self._condition.wait(.05)
            finally:
                lane.waiting_interactive -= 1 if interactive else 0

    def leave(self, key: str, *, busy: bool, succeeded: bool) -> None:
        with self._condition:
            lane = self._lanes[key]
            lane.in_use -= 1
            if busy:
                lane.limit, lane.successes = max(1, lane.limit // 2), 0
            elif succeeded:
                lane.successes += 1
                if lane.limit < self._full and lane.successes >= self._regrow_after:
                    lane.limit, lane.successes = lane.limit + 1, 0
            self._condition.notify_all()


_LANES = _ModelLanes()


def _take_slot_or_report_full() -> bool:
    """Take a global slot if one is free; otherwise log that the safety valve is full."""
    if _SLOTS.acquire(blocking=False):
        return True
    logger.warning("All %d model request slots are in use; a request is waiting for one", _GLOBAL_REQUEST_LIMIT)
    return False


def usage_records() -> tuple[UsageRecord, ...]:
    with _LEDGER_LOCK:
        return tuple(_LEDGER)


def set_usage_listener(listener: Callable[[UsageRecord], None] | None) -> None:
    """Register (or with ``None`` remove) the single observer of new usage records."""
    global _USAGE_LISTENER
    _USAGE_LISTENER = listener


def set_balance_probe(probe: Callable[[], Decimal | None] | None) -> None:
    """Register (or with ``None`` remove) the reader of the official account balance."""
    global _BALANCE_PROBE
    _BALANCE_PROBE = probe


def official_balance() -> Decimal | None:
    """The official account balance, or None when unknown or no reader is installed."""
    probe = _BALANCE_PROBE
    if probe is None:
        return None
    try:
        return probe()
    except Exception:
        logger.exception("Cannot read the official account balance")
        return None


def _billing_source(model: ModelOption) -> str:
    return OFFICIAL_BILLING_SOURCE if model.provider == _OFFICIAL_PROVIDER else PERSONAL_BILLING_SOURCE


def _official_quota_exhausted(model: ModelOption, error: BaseException) -> bool:
    """The official backend refused the request because the genesis_cp balance is too low."""
    return model.provider == _OFFICIAL_PROVIDER and isinstance(error, openai_client.LLMQuotaError)


def _record(record: UsageRecord) -> None:
    """Keep the record and tell the listener; a listener fault never becomes a request failure."""
    with _LEDGER_LOCK:
        _LEDGER.append(record)
    listener = _USAGE_LISTENER
    if listener is None:
        return
    try:
        listener(record)
    except Exception:
        pass


def model_binding(model: ModelOption) -> str:
    """Opaque request identity, including credentials and inference configuration."""
    values = dict(vars(model))
    # Runtime upload ownership is not model configuration; preserve the same
    # fingerprint as the persisted option whose uploader is unset.
    if "attachment_uploader" in values:
        values["attachment_uploader"] = None
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass
class _StreamMarks:
    """Clock marks shared with the stream watcher; ``opened`` is None while queued."""

    opened: float | None = None
    activity: float = 0.0
    expired: str = ""


def metered_stream(*, model: ModelOption, open_stream: Callable[[threading.Event], Iterator[dict]],
                   purpose: str, cancel: threading.Event,
                   idle_timeout: float = GENESIS_STREAM_IDLE_SECONDS,
                   deadline: float = GENESIS_RESPONSE_LIMIT_SECONDS,
                   owner_id: str = "", revision: str = "",
                   clock: Callable[[], float] = time.monotonic,
                   timing: Callable[[str, float], None] | None = None) -> Iterator[dict]:
    """Share capacity/usage with Genesis while preserving its full tool protocol.

    The caller owns Agent retries and response semantics. Each attempt gets a
    separate record; the adapter neither strips tools nor retries an attempt.

    ``cancel`` is the caller's stop request and is only read here. The attempt
    opens its stream with its own network cancel, so a timeout ends just this
    attempt with an ``LLMError`` instead of impersonating a user stop. Waiting
    for shared capacity is queueing and counts toward neither limit:
    ``idle_timeout`` restarts with every provider event, and ``deadline``
    bounds the response once capacity is held.

    ``timing`` optionally receives ``model_queue``, ``model_first_event`` and
    ``model_stream`` seconds for this attempt; it never affects the request.
    """
    started = clock()
    idle_limit = max(.001, float(idle_timeout))
    response_limit = max(.001, float(deadline))
    network_cancel = threading.Event()
    finished = threading.Event()
    marks = _StreamMarks()
    acquired, completed, entered, busy = False, False, False, False
    usage: dict[str, int] = {}
    failed = False
    chunks: Iterator[dict] | None = None

    def expired(now: float) -> bool:
        # Both threads evaluate the limits; the first recorded reason wins.
        if marks.opened is not None and not marks.expired:
            if now - marks.activity >= idle_limit:
                marks.expired = "idle"
            elif now - marks.opened >= response_limit:
                marks.expired = "limit"
        return bool(marks.expired)

    def abort() -> None:
        network_cancel.set()
        llm.cancel_active_stream(network_cancel)

    def watch() -> None:
        while not finished.wait(.05):
            if cancel.is_set() or expired(clock()):
                abort()
                return

    def raise_if_expired() -> None:
        if marks.expired == "idle":
            seconds = round(idle_limit)
            raise llm.LLMError(STREAM_IDLE_MESSAGE.format(seconds=seconds), retryable=True,
                               message_id=STREAM_IDLE_MESSAGE, message_values={"seconds": seconds})
        if marks.expired == "limit":
            minutes = max(1, round(response_limit / 60))
            raise llm.LLMError(RESPONSE_LIMIT_MESSAGE.format(minutes=minutes), retryable=False,
                               message_id=RESPONSE_LIMIT_MESSAGE, message_values={"minutes": minutes})

    watcher = _WATCHDOG_THREAD(target=watch, name="InfHeartOSModelStreamDeadline", daemon=True)
    watcher.start()
    try:
        entered = _LANES.enter(model.key, INTERACTIVE, cancel.is_set)
        if not entered:
            return
        acquired = _take_slot_or_report_full()
        while not acquired:
            if cancel.is_set():
                return
            acquired = _SLOTS.acquire(timeout=.05)
        if cancel.is_set():
            return
        marks.activity = marks.opened = clock()
        first_event = True
        if timing is not None:
            timing("model_queue", marks.opened - started)
        chunks = open_stream(network_cancel)
        try:
            for chunk in chunks:
                marks.activity = clock()
                if first_event and timing is not None:
                    timing("model_first_event", marks.activity - marks.opened)
                first_event = False
                if expired(marks.activity) or cancel.is_set():
                    abort()
                    break
                usage.update(_usage(chunk))
                failed |= chunk.get("type") in {"error", "response.failed", "response.incomplete"}
                busy |= stream_error_busy(chunk)
                yield chunk
        except llm.LLMError as error:
            busy |= isinstance(error, openai_client.LLMError) and error.busy
            # A transport failure caused by this attempt's own abort is the timeout.
            if not marks.expired:
                if _official_quota_exhausted(model, error):
                    # Genesis renders ``message_id`` translated in place of the raw backend text.
                    error.message_id = OFFICIAL_QUOTA_MESSAGE
                raise
        raise_if_expired()
        if cancel.is_set():
            return
        completed = True
    finally:
        active_error = sys.exc_info()[0] is not None
        finished.set()
        cleanup_failed = False
        try:
            if isinstance(chunks, Generator):
                chunks.close()
        except Exception:
            cleanup_failed = True
        finally:
            if acquired:
                _SLOTS.release()
            if entered:
                _LANES.leave(model.key, busy=busy, succeeded=completed and not failed and not cleanup_failed)
            watcher.join(timeout=.2)
            if timing is not None and marks.opened is not None:
                timing("model_stream", clock() - marks.opened)
            record = UsageRecord(uuid4().hex, purpose[:80], model.key, model.provider,
                _billing_source(model),
                hashlib.sha256(owner_id.encode()).hexdigest() if owner_id else "",
                hashlib.sha256(revision.encode()).hexdigest() if revision else "",
                "timed_out" if marks.expired else "cancelled" if cancel.is_set() else
                "completed" if completed and not failed and not cleanup_failed else "failed",
                round(clock() - started, 3), **usage)
            _record(record)
        if cleanup_failed and not active_error:
            raise llm.LLMError("The model request could not finish cleanly. Retry explicitly.", retryable=False) from None


def shape_extra_body(model: ModelOption, extra_body: dict | None = None, *,
                     reasoning_level: str | None = None, max_tokens: int = 4096,
                     default_tokens: int | None = None) -> dict:
    """Keep inference tuning only and adapt JSON/output limits to the protocol."""
    raw = deepcopy(model.extra_body) if isinstance(model.extra_body, dict) else {}
    if isinstance(extra_body, dict):
        raw.update(deepcopy(extra_body))
    extra = llm.build_reasoning_extra_body({key: value for key, value in raw.items() if key in _SAFE_EXTRA},
        api_mode=model.api_mode, reasoning_profile=model.reasoning_profile,
        reasoning_level=model.reasoning_default if reasoning_level is None else reasoning_level)
    caller = extra_body if isinstance(extra_body, dict) else {}
    token_key = ("max_output_tokens" if model.api_mode == "responses" else "max_tokens"
                 if model.reasoning_profile in {"deepseek", "deepseek_toggle", "thinking_toggle", "thinking_effort",
                     "qwen", "kimi", "kimi_effort", "kimi_fixed", "claude_legacy", "claude_adaptive", "fixed"}
                 or ("max_tokens" in caller and "max_completion_tokens" not in caller)
                 or ("max_completion_tokens" not in caller and
                     ("max_tokens" in raw or not model.reasoning_levels))
                 else "max_completion_tokens")
    configured = next((caller[key] for key in (token_key, *_TOKEN_KEYS) if key in caller),
        next((raw[key] for key in (token_key, *_TOKEN_KEYS) if key in raw),
             max_tokens if default_tokens is None else default_tokens))
    try:
        extra[token_key] = min(max_tokens, max(1, int(configured)))
    except (ValueError, TypeError, OverflowError):
        extra[token_key] = max_tokens
    if model.api_mode == "responses":
        response_format = extra.pop("response_format", None)
        if isinstance(response_format, dict):
            kind = response_format.get("type")
            if kind == "json_schema" and isinstance(response_format.get("json_schema"), dict):
                response_format = {"type": kind, **response_format["json_schema"]}
            extra["text"] = {"format": response_format}
        if "verbosity" in extra:
            extra.setdefault("text", {})["verbosity"] = extra.pop("verbosity")
    else:
        extra.pop("text", None)
    return extra


def _native_action(chunk: dict, *, allow_image: bool = False) -> bool:
    allowed = {None, "message", "reasoning"}
    if allow_image:
        allowed.add("image_generation_call")
    item = chunk.get("item")
    if isinstance(item, dict) and item.get("type") not in allowed:
        return True
    response = chunk.get("response")
    return isinstance(response, dict) and isinstance(response.get("output"), list) and any(
        isinstance(item, dict) and item.get("type") not in allowed
        for item in response["output"])


def _usage(chunk: dict) -> dict[str, int]:
    source = chunk.get("usage")
    if not isinstance(source, dict) and isinstance(chunk.get("response"), dict):
        source = chunk["response"].get("usage")
    if not isinstance(source, dict):
        return {}
    values = {}
    for target, aliases in (("input_tokens", ("input_tokens", "prompt_tokens")),
                            ("output_tokens", ("output_tokens", "completion_tokens")),
                            ("total_tokens", ("total_tokens",))):
        for key in aliases:
            value = source.get(key)
            if type(value) is int and value >= 0:
                values[target] = value
                break
    return values


def _single_attempt_transport(**arguments: dict) -> Iterator[dict]:
    yield from openai_client._post_stream(**arguments, disable_retries=True)


def _validate_request_input(model: ModelOption, messages: list[dict]) -> None:
    if model.api_mode not in {"chat_completions", "responses"}:
        raise ModelRequestError("This model protocol is unavailable. Choose a model in Models & Services.")
    if not model.base_url or not model.api_key:
        raise ModelRequestError("The model needs a connection and credentials. Review Models & Services.")
    allowed_parts = {"text", "input_text", "image_url", "input_image", "local_image", "local_file", "file", "input_file"}
    images, files = 0, 0
    local_paths: list[str] = []
    for message in messages:
        if message.get("role") not in {"system", "user", "assistant"} or any(
                key in message for key in ("tool_calls", "function_call", "tool_call_id", "type")):
            raise ModelRequestError("An auxiliary request cannot contain executable actions or continuations.")
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict) or part.get("type") not in allowed_parts:
                    raise ModelRequestError("The auxiliary request contains an unsupported input.")
                images += part.get("type") in {"image_url", "input_image", "local_image"}
                files += part.get("type") in {"file", "input_file", "local_file"}
                if part.get("type") in {"local_image", "local_file"}:
                    local_paths.append(str(part.get("path", "")))
        elif not isinstance(content, str):
            raise ModelRequestError("The auxiliary request contains an unsupported input.")
    if images and not model.supports_vision:
        raise ModelRequestError("The selected model does not support image input. Choose a vision model in Models & Services.")
    if files and not model.supports_file_input:
        raise ModelRequestError("The selected model does not support file input. Choose another model in Models & Services.")
    limits = model.input_limits
    for kind, count in (("max_images", images), ("max_files", files)):
        if kind in limits and count > limits[kind]:
            raise ModelRequestError("The model input limit was exceeded. Remove an attachment or choose another model.")
    if local_paths and any(key in limits for key in ("max_file_bytes", "max_total_bytes")):
        try:
            sizes = [Path(path).stat().st_size for path in local_paths]
        except OSError:
            raise ModelRequestError("The model input file is unavailable. Select the attachment again.") from None
        if (("max_file_bytes" in limits and any(size > limits["max_file_bytes"] for size in sizes))
                or ("max_total_bytes" in limits and sum(sizes) > limits["max_total_bytes"])):
            raise ModelRequestError("The model input size limit was exceeded. Use a smaller attachment or another model.")


class RequestObserver(Protocol):
    """Optional domain-owned observation of one actual auxiliary model request."""

    def start(self) -> None: ...
    def feed(self, chunk: dict, content: str, reasoning: str) -> None: ...
    def finish(self, *, cancelled: bool, complete: bool) -> None: ...


def request_text(*, model: ModelOption, messages: list[dict], purpose: str,
                 cancel: threading.Event | None = None, extra_body: dict | None = None,
                 connect_timeout: float = 10, read_timeout: float = 90, deadline: float = 120,
                 max_chars: int = 64000, transport: Callable | None = None,
                 materializer: AttachmentMaterializer | None = None, owner_id: str = "", revision: str = "",
                 on_text: Callable[[str], None] | None = None, priority: str = INTERACTIVE,
                 observer: RequestObserver | None = None) -> str:
    """Execute exactly one frozen request; deadline includes concurrency waiting.

    ``priority`` places the request within its model's limit; a busy upstream
    raises ``ModelServiceBusyError``.
    """
    model, messages = deepcopy(model), deepcopy(messages)
    _validate_request_input(model, messages)
    cancel = cancel if cancel is not None else threading.Event()
    network_cancel = threading.Event()
    started = time.monotonic()
    expires = started + max(.001, min(600., float(deadline)))
    finished, timed_out = threading.Event(), threading.Event()
    acquired, entered, busy = False, False, False
    status = "failed"
    usage: dict[str, int] = {}
    stream = None

    def check() -> None:
        if timed_out.is_set() or time.monotonic() >= expires:
            timed_out.set()
            raise TimeoutError("The model request reached its time limit. No retry was sent.")
        if cancel.is_set():
            raise InterruptedError("Model request cancelled")

    def watch() -> None:
        while not finished.wait(min(.05, max(.001, expires - time.monotonic()))):
            if cancel.is_set() or time.monotonic() >= expires:
                if time.monotonic() >= expires:
                    timed_out.set()
                network_cancel.set()
                llm.cancel_active_stream(network_cancel)
                return

    watcher = _WATCHDOG_THREAD(target=watch, name="InfHeartOSModelDeadline", daemon=True)
    watcher.start()
    try:
        check()
        entered = _LANES.enter(model.key, priority, lambda: cancel.is_set() or time.monotonic() >= expires)
        check()
        acquired = _take_slot_or_report_full()
        while not acquired:
            acquired = _SLOTS.acquire(timeout=min(.05, max(.001, expires - time.monotonic())))
            check()
        remaining = max(.001, expires - time.monotonic())
        options = dict(base_url=model.base_url, api_key=model.api_key, model=model.model_id,
            tools=None, extra_body=shape_extra_body(model, extra_body, max_tokens=16384, default_tokens=8192,
                reasoning_level="auto" if extra_body and any(key in extra_body for key in ("reasoning", "thinking", "reasoning_effort")) else None), cancel=network_cancel,
            trace_dir=None, connect_timeout=min(30., max(.001, connect_timeout), remaining),
            read_timeout=min(300., max(.001, read_timeout), remaining), materializer=materializer,
            transport=transport or _single_attempt_transport,
            extra_headers=resolve_extra_headers(model, owner_id,
                fallback_session_id="aux:" + str(purpose or "request")))
        if observer is not None:
            observer.start()
        stream = (llm.stream_responses(input_items=messages, request_reasoning_summary=False, **options)
                  if model.api_mode == "responses" else llm.stream_chat(messages=messages,
                      preserve_reasoning_content=openai_client.preserves_reasoning_content(model.reasoning_profile), **options))
        accumulator = llm.StreamAccumulator()
        for chunk in stream:
            usage.update(_usage(chunk))
            _reasoning, delta = accumulator.feed(chunk)
            if observer is not None:
                observer.feed(chunk, accumulator.content, accumulator.reasoning)
            check()
            if _native_action(chunk):
                raise ModelRequestError("The model returned an unsupported executable action.")
            if accumulator.tool_calls or accumulator.image_generation_calls:
                raise ModelRequestError("The model returned an unsupported executable action.")
            if len(accumulator.content) > max_chars or len(accumulator.reasoning) > max(16000, max_chars):
                raise ModelRequestError("The model response exceeded the output limit.")
            if delta and on_text is not None:
                on_text(delta)
        check()
        if accumulator.error:
            if accumulator.error_busy:
                busy = True
                raise ModelServiceBusyError()
            raise ModelRequestError("The model provider reported an error. Review Models & Services and retry explicitly.")
        if accumulator.finish_reason in {"length", "max_output_tokens", "incomplete", "content_filter", "failed"}:
            raise ModelRequestError("The model response was incomplete. Shorten the request or retry explicitly.")
        if not accumulator.content.strip():
            raise ModelRequestError("The model provider returned no usable text.")
        status = "completed"
        return accumulator.content
    except InterruptedError:
        status = "cancelled"
        raise InterruptedError("Model request cancelled") from None
    except TimeoutError:
        status = "timed_out"
        raise TimeoutError("The model request reached its time limit. No retry was sent.") from None
    except Exception as error:
        check()
        # Transport exception strings and upstream bodies may contain secrets.
        if isinstance(error, ModelRequestError):
            raise
        if _official_quota_exhausted(model, error):
            raise ModelRequestError(OFFICIAL_QUOTA_MESSAGE) from None
        if isinstance(error, openai_client.LLMError) and error.busy:
            busy = True
            raise ModelServiceBusyError(error.retry_after) from None
        raise ModelRequestError("The model request failed. Check the connection in Models & Services and retry explicitly.") from None
    finally:
        finished.set()
        cleanup_failed = False
        try:
            if isinstance(stream, Generator):
                stream.close()
        except Exception:
            cleanup_failed = True
        finally:
            if acquired:
                _SLOTS.release()
            if entered:
                _LANES.leave(model.key, busy=busy, succeeded=status == "completed" and not cleanup_failed)
            watcher.join(timeout=.2)
            record = UsageRecord(uuid4().hex, purpose[:80], model.key, model.provider,
                _billing_source(model),
                hashlib.sha256(owner_id.encode()).hexdigest() if owner_id else "",
                hashlib.sha256(revision.encode()).hexdigest() if revision else "",
                "timed_out" if timed_out.is_set() else "cancelled" if cancel.is_set() else
                "failed" if cleanup_failed else status,
                round(time.monotonic() - started, 3), **usage)
            _record(record)
            if observer is not None:
                observer.finish(cancelled=cancel.is_set(), complete=status == "completed" and not cleanup_failed)
        if cleanup_failed and status == "completed":
            raise ModelRequestError("The model request could not finish cleanly. Retry explicitly.") from None


def _decode_image(encoded: str, max_bytes: int) -> ImageResult:
    if len(encoded) > 4 * ((max_bytes + 2) // 3):
        raise ModelRequestError("The generated image exceeded the output size limit.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise ModelRequestError("The model provider returned invalid image data.") from None
    if len(data) > max_bytes:
        raise ModelRequestError("The generated image exceeded the output size limit.")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime_type = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime_type = "image/jpeg"
    elif len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        mime_type = "image/webp"
    else:
        raise ModelRequestError("The model provider returned an unsupported image format.")
    return ImageResult(data, mime_type)


def request_image(*, model: ModelOption, messages: list[dict], purpose: str,
                  cancel: threading.Event | None = None, extra_body: dict | None = None,
                  image_tool: dict[str, str] | None = None,
                  connect_timeout: float = 10, read_timeout: float = 90, deadline: float = 120,
                  max_image_bytes: int = 12 * 1024 * 1024, transport: Callable | None = None,
                  materializer: AttachmentMaterializer | None = None,
                  owner_id: str = "", revision: str = "") -> ImageResult:
    """Run one explicitly authorized Responses image-generation call without retries."""
    model, messages = deepcopy(model), deepcopy(messages)
    _validate_request_input(model, messages)
    if model.api_mode != "responses":
        raise ModelRequestError("Image output requires a Responses model in Models & Services.")
    if not model.supports_image_output:
        raise ModelRequestError("The selected model does not declare image output. Review Models & Services.")
    tool = {"type": "image_generation"}
    allowed_options = {"action": {"auto", "edit", "generate"},
                       "background": {"auto", "transparent", "opaque"},
                       "output_format": {"png", "jpeg", "webp"}}
    for key, value in (image_tool or {}).items():
        if key not in allowed_options or value not in allowed_options[key]:
            raise ValueError("Unsupported image-generation tool option")
        tool[key] = value
    if type(max_image_bytes) is not int or not 1 <= max_image_bytes <= 16 * 1024 * 1024:
        raise ValueError("max_image_bytes must be between 1 and 16777216")
    cancel = cancel if cancel is not None else threading.Event()
    network_cancel = threading.Event()
    started = time.monotonic()
    expires = started + max(.001, min(600., float(deadline)))
    finished, timed_out = threading.Event(), threading.Event()
    acquired, entered, busy = False, False, False
    status = "failed"
    usage: dict[str, int] = {}
    stream = None

    def check() -> None:
        if timed_out.is_set() or time.monotonic() >= expires:
            timed_out.set()
            raise TimeoutError("The model request reached its time limit. No retry was sent.")
        if cancel.is_set():
            raise InterruptedError("Model request cancelled")

    def watch() -> None:
        while not finished.wait(min(.05, max(.001, expires - time.monotonic()))):
            if cancel.is_set() or time.monotonic() >= expires:
                if time.monotonic() >= expires:
                    timed_out.set()
                network_cancel.set()
                llm.cancel_active_stream(network_cancel)
                return

    watcher = _WATCHDOG_THREAD(target=watch, name="InfHeartOSImageDeadline", daemon=True)
    watcher.start()
    try:
        check()
        entered = _LANES.enter(model.key, INTERACTIVE, lambda: cancel.is_set() or time.monotonic() >= expires)
        check()
        acquired = _take_slot_or_report_full()
        while not acquired:
            acquired = _SLOTS.acquire(timeout=min(.05, max(.001, expires - time.monotonic())))
            check()
        remaining = max(.001, expires - time.monotonic())
        options = dict(base_url=model.base_url, api_key=model.api_key, model=model.model_id,
            input_items=messages, tools=[tool],
            extra_body=shape_extra_body(model, extra_body, max_tokens=16384, default_tokens=8192,
                reasoning_level="auto" if extra_body and any(key in extra_body for key in
                    ("reasoning", "thinking", "reasoning_effort")) else None),
            request_reasoning_summary=False, cancel=network_cancel, trace_dir=None,
            connect_timeout=min(30., max(.001, connect_timeout), remaining),
            read_timeout=min(300., max(.001, read_timeout), remaining),
            materializer=materializer, transport=transport or _single_attempt_transport)
        stream = llm.stream_responses(**options)
        images: dict[int, ImageResult] = {}
        completed = False
        for chunk in stream:
            check()
            usage.update(_usage(chunk))
            kind = str(chunk.get("type") or "")
            if (_native_action(chunk, allow_image=True) or chunk.get("choices")
                    or ("call" in kind and not kind.startswith("response.image_generation_call."))):
                raise ModelRequestError("The model returned an unsupported executable action.")
            if kind == "response.image_generation_call.partial_image":
                partial = chunk.get("partial_image_b64")
                if isinstance(partial, str) and len(partial) > 4 * ((max_image_bytes + 2) // 3):
                    raise ModelRequestError("The generated image exceeded the output size limit.")
            if kind in {"error", "response.failed"}:
                raise ModelRequestError("The model provider reported an error. Review Models & Services and retry explicitly.")
            if kind == "response.incomplete":
                raise ModelRequestError("The model response was incomplete. Shorten the request or retry explicitly.")
            if kind == "response.completed":
                response = chunk.get("response")
                if not isinstance(response, dict) or response.get("status", "completed") != "completed":
                    raise ModelRequestError("The model response was incomplete. Shorten the request or retry explicitly.")
                completed = True
            items = []
            if kind == "response.output_item.done":
                items.append((chunk.get("output_index", 0), chunk.get("item")))
            if kind == "response.completed":
                items.extend(enumerate(chunk["response"].get("output") or ()))
            for index, item in items:
                if not isinstance(item, dict) or item.get("type") != "image_generation_call":
                    continue
                encoded = item.get("result")
                if not isinstance(encoded, str) or not encoded:
                    continue
                if type(index) is not int or index < 0 or index > 64:
                    raise ModelRequestError("The model returned an unsupported image output.")
                if index not in images and images:
                    raise ModelRequestError("The model returned too many images.")
                images[index] = _decode_image(encoded, max_image_bytes)
        check()
        if not completed or len(images) != 1:
            raise ModelRequestError("The model provider returned no usable image.")
        status = "completed"
        return next(iter(images.values()))
    except InterruptedError:
        status = "cancelled"
        raise InterruptedError("Model request cancelled") from None
    except TimeoutError:
        status = "timed_out"
        raise TimeoutError("The model request reached its time limit. No retry was sent.") from None
    except Exception as error:
        check()
        if isinstance(error, ModelRequestError):
            raise
        if _official_quota_exhausted(model, error):
            raise ModelRequestError(OFFICIAL_QUOTA_MESSAGE) from None
        if isinstance(error, openai_client.LLMError) and error.busy:
            busy = True
            raise ModelServiceBusyError(error.retry_after) from None
        raise ModelRequestError("The model request failed. Check the connection in Models & Services and retry explicitly.") from None
    finally:
        finished.set()
        cleanup_failed = False
        try:
            if isinstance(stream, Generator):
                stream.close()
        except Exception:
            cleanup_failed = True
        finally:
            if acquired:
                _SLOTS.release()
            if entered:
                _LANES.leave(model.key, busy=busy, succeeded=status == "completed" and not cleanup_failed)
            watcher.join(timeout=.2)
            record = UsageRecord(uuid4().hex, purpose[:80], model.key, model.provider,
                _billing_source(model),
                hashlib.sha256(owner_id.encode()).hexdigest() if owner_id else "",
                hashlib.sha256(revision.encode()).hexdigest() if revision else "",
                "timed_out" if timed_out.is_set() else "cancelled" if cancel.is_set() else
                "failed" if cleanup_failed else status,
                round(time.monotonic() - started, 3), **usage)
            _record(record)
        if cleanup_failed and status == "completed":
            raise ModelRequestError("The model request could not finish cleanly. Retry explicitly.") from None
