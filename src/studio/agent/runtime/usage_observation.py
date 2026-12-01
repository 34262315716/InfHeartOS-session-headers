"""Throttled request observation; timing begins after the shared capacity queue."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import time
from typing import Callable

from ..context_budget import estimate_text_tokens
from ..usage import RequestUsage, TokenUsage, UsageLedger, normalize_usage


class RequestObservation:
    def __init__(self, ledger: UsageLedger, record: RequestUsage,
                 *, clock: Callable[[], float] = time.monotonic) -> None:
        self.ledger = ledger
        self.record = record
        self.clock = clock
        self.started: float | None = None
        self._published = float("-inf")
        self._first: float | None = None
        self._samples: deque[tuple[float, int]] = deque()
        self._text = ""
        self._usage = TokenUsage()
        self._raw: dict = {}
        self._response_id = ""
        self._terminal = False
        self._final_usage = False

    def start(self) -> None:
        self.started = self.clock()
        self.ledger.put(self.record)

    def feed(self, chunk: dict, content: str, reasoning: str) -> None:
        if self.started is None:
            return
        now = self.clock()
        self._text = content + reasoning
        if self._text and self._first is None:
            self._first = now - self.started
        response = chunk.get("response")
        source = response if isinstance(response, dict) else chunk
        identifier = source.get("id")
        if isinstance(identifier, str):
            self._response_id = identifier
        choices = chunk.get("choices") or ()
        terminal_event = chunk.get("type") in {"response.completed", "response.failed", "response.incomplete"}
        self._terminal |= terminal_event or any(bool(choice.get("finish_reason")) for choice in choices if isinstance(choice, dict))
        raw = source.get("usage")
        if isinstance(raw, dict):
            self._final_usage |= self._terminal
            self._usage = self._usage.merge(normalize_usage(raw))
            for key, value in raw.items():
                if isinstance(value, dict) and isinstance(self._raw.get(key), dict):
                    self._raw[key] = {**self._raw[key], **value}
                elif value is not None:
                    self._raw[key] = value
        if now - self._published >= .25:
            self._publish(now, "streaming")

    def finish(self, *, cancelled: bool, complete: bool) -> None:
        if self.started is not None:
            self._publish(self.clock(), "cancelled" if cancelled else "completed" if complete else "failed")

    def _publish(self, now: float, status: str) -> None:
        estimated = estimate_text_tokens(self._text)
        self._samples.append((now, estimated))
        while len(self._samples) > 2 and now - self._samples[0][0] > 2.0:
            self._samples.popleft()
        first_time, first_count = self._samples[0]
        elapsed = now - first_time
        speed = (estimated - first_count) / elapsed if elapsed >= .25 and status == "streaming" else None
        self.ledger.put(replace(self.record, status=status, final_usage=self._final_usage, usage=self._usage,
            seconds=max(0.0, now - self.started), first_output_seconds=self._first, observed_at=now,
            estimated_output=estimated, live_tokens_per_second=speed,
            raw_usage=dict(self._raw), response_id=self._response_id))
        self._published = now
