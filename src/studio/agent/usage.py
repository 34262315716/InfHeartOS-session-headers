"""Provider request usage, immutable message projections and durable session accounting.

Counters are reported cumulative snapshots, never delta counts. Missing fields
stay unknown; a lower-bound sum carries its own coverage. Context estimates are
separate from the lifetime request ledger.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import math
from threading import RLock
from typing import Literal

Metric = Literal["input", "output", "total", "cache_read", "cache_write", "reasoning"]
METRICS: tuple[Metric, ...] = ("input", "output", "total", "cache_read", "cache_write", "reasoning")


def _count(data: dict, key: str) -> int | None:
    value = data.get(key)
    return value if type(value) is int and value >= 0 else None


@dataclass(frozen=True)
class TokenUsage:
    input: int | None = None
    output: int | None = None
    total: int | None = None
    cache_read: int | None = None
    cache_write: int | None = None
    reasoning: int | None = None

    def values(self) -> tuple[int | None, ...]:
        return self.input, self.output, self.total, self.cache_read, self.cache_write, self.reasoning

    def merge(self, newer: TokenUsage) -> TokenUsage:
        return TokenUsage(*(new if new is not None else old for old, new in zip(self.values(), newer.values())))

    @classmethod
    def from_dict(cls, data: dict) -> TokenUsage:
        return cls(*(_count(data, key) for key in METRICS))


def normalize_usage(raw: dict) -> TokenUsage:
    """Normalize the two supported wire protocols, independent of model branding.

    Cache miss is not a cache write. Read/write and reasoning are subsets, not
    additions. Explicit zero wins over aliases. Native Anthropic/Gemini are not
    transports supported by this adapter.
    """
    responses = "input_tokens" in raw or "output_tokens" in raw or "input_tokens_details" in raw
    incoming = raw.get("input_tokens_details" if responses else "prompt_tokens_details")
    outgoing = raw.get("output_tokens_details" if responses else "completion_tokens_details")
    incoming = incoming if isinstance(incoming, dict) else {}
    outgoing = outgoing if isinstance(outgoing, dict) else {}
    read = _count(incoming, "cached_tokens")
    for alias in ("prompt_cache_hit_tokens", "cache_read_input_tokens", "cached_tokens"):
        if read is None:
            read = _count(raw, alias)
    return TokenUsage(
        _count(raw, "input_tokens" if responses else "prompt_tokens"),
        _count(raw, "output_tokens" if responses else "completion_tokens"),
        _count(raw, "total_tokens"), read, _count(incoming, "cache_write_tokens"),
        _count(outgoing, "reasoning_tokens"),
    )


@dataclass(frozen=True)
class RequestUsage:
    request_id: str
    message_id: str = ""
    source_session_id: str = ""
    run_id: str = ""
    model_key: str = ""
    purpose: str = "reply"
    status: str = "streaming"
    final_usage: bool = False
    usage: TokenUsage = field(default_factory=TokenUsage)
    seconds: float = 0.0
    first_output_seconds: float | None = None
    estimated_output: int = 0
    live_tokens_per_second: float | None = None
    observed_at: float = 0.0
    response_id: str = ""
    api_mode: str = ""
    raw_usage: dict = field(default_factory=dict)

    @property
    def settled(self) -> bool:
        return self.status != "streaming"

    @classmethod
    def from_dict(cls, data: dict) -> RequestUsage | None:
        identifier = data.get("request_id")
        if not isinstance(identifier, str) or not identifier:
            return None
        usage = data.get("usage")
        seconds = data.get("seconds")
        first = data.get("first_output_seconds")
        return cls(identifier[:256],
            **{key: str(data.get(key) or "")[:256] for key in
               ("message_id", "source_session_id", "run_id", "model_key", "purpose", "response_id", "api_mode")},
            status="interrupted" if data.get("status") == "streaming" else str(data.get("status") or "unknown"),
            final_usage=data.get("final_usage") is True,
            usage=TokenUsage.from_dict(usage) if isinstance(usage, dict) else TokenUsage(),
            seconds=max(0.0, float(seconds)) if type(seconds) in (int, float) and math.isfinite(seconds) else 0.0,
            first_output_seconds=max(0.0, float(first)) if type(first) in (int, float) and math.isfinite(first) else None,
            estimated_output=_count(data, "estimated_output") or 0,
            raw_usage=dict(data["raw_usage"]) if isinstance(data.get("raw_usage"), dict) else {})


@dataclass(frozen=True)
class UsageTotal:
    value: int | None = None
    known: int = 0
    requests: int = 0

    @property
    def complete(self) -> bool:
        return self.requests > 0 and self.known == self.requests


@dataclass(frozen=True)
class UsageSummary:
    requests: int = 0
    settled: int = 0
    reported: int = 0
    totals: tuple[UsageTotal, ...] = (UsageTotal(),) * 6
    seconds: float = 0.0
    average_tokens_per_second: float | None = None
    estimated_output: int = 0
    estimated_tokens_per_second: float | None = None
    cache_ratio: float | None = None
    cache_pairs: int = 0
    maintenance_requests: int = 0
    auxiliary_requests: int = 0
    subagent_requests: int = 0
    derived_totals: int = 0
    legacy_unknown: bool = False
    live: RequestUsage | None = None

    def metric(self, name: Metric) -> UsageTotal:
        return self.totals[METRICS.index(name)]


def summarize(records: tuple[RequestUsage, ...], *, legacy_unknown: bool = False) -> UsageSummary:
    values = tuple((usage.input, usage.output,
                    usage.total if usage.total is not None else usage.input + usage.output
                    if usage.input is not None and usage.output is not None else None,
                    usage.cache_read, usage.cache_write, usage.reasoning)
                   for record in records for usage in (record.usage,))
    totals = tuple(UsageTotal(sum(known) if known else None,
                   sum(row[index] is not None and record.final_usage for row, record in zip(values, records)), len(records))
                   for index in range(6)
                   for known in ([row[index] for row in values if row[index] is not None],))
    seconds = sum(record.seconds for record in records)
    complete_output = bool(records) and all(record.settled and record.final_usage and record.usage.output is not None and record.seconds > 0
                                           for record in records)
    pairs = tuple(record.usage for record in records if record.final_usage and record.usage.input is not None
                  and record.usage.cache_read is not None and 0 <= record.usage.cache_read <= record.usage.input)
    denominator = sum(usage.input for usage in pairs)
    return UsageSummary(requests=len(records), settled=sum(record.settled for record in records),
        reported=sum(record.final_usage and record.usage.input is not None and record.usage.output is not None for record in records),
        totals=totals, seconds=seconds,
        average_tokens_per_second=sum(record.usage.output for record in records) / seconds if complete_output else None,
        estimated_output=sum(record.estimated_output for record in records),
        estimated_tokens_per_second=(sum(record.estimated_output for record in records) / seconds
            if records and seconds > 0 and any(record.estimated_output for record in records) else None),
        cache_ratio=sum(usage.cache_read for usage in pairs) / denominator if denominator else None,
        cache_pairs=len(pairs), maintenance_requests=sum(record.purpose.split(":")[-1] == "compaction" for record in records),
        auxiliary_requests=sum(record.purpose not in {"reply", "compaction"} and not record.purpose.startswith("subagent:") for record in records),
        subagent_requests=sum(record.purpose.startswith("subagent:") for record in records),
        derived_totals=sum(record.usage.total is None and record.usage.input is not None and record.usage.output is not None
                           for record in records), legacy_unknown=legacy_unknown,
        live=next((record for record in reversed(records) if not record.settled and record.purpose in {"reply", "compaction"}), None))


@dataclass(frozen=True)
class ContextSnapshot:
    model_key: str = ""
    estimated_tokens: int | None = None
    window: int = 0
    window_source: str = "fallback"
    threshold: float = 0.0
    input_budget: int = 0
    reserved_output: int = 0
    headroom: int = 0
    tool_tokens: int = 0


_UNKNOWN_SUMMARY = UsageSummary(legacy_unknown=True)


class UsageLedger:
    """One Session owns one ledger. Draw reads cached immutable projections only."""

    def __init__(self, *, legacy_unknown: bool = False) -> None:
        self._lock = RLock()
        self._records: dict[str, RequestUsage] = {}
        self._messages: dict[str, tuple[str, ...]] = {}
        self._summaries: dict[str, UsageSummary] = {}
        self.legacy_unknown = legacy_unknown
        self._summary = UsageSummary(legacy_unknown=legacy_unknown)
        self.context = ContextSnapshot()
        self.maintenance_status = ""
        self.maintenance_error = ""
        self.version = 0
        self._parent: UsageLedger | None = None
        self._source_session_id = ""

    def put(self, record: RequestUsage) -> None:
        with self._lock:
            previous = self._records.get(record.request_id)
            if previous is not None:
                if previous.message_id != record.message_id or (previous.settled and not record.settled):
                    return
                record = replace(record, usage=previous.usage.merge(record.usage), final_usage=previous.final_usage or record.final_usage)
            else:
                self._messages[record.message_id] = (*self._messages.get(record.message_id, ()), record.request_id)
            self._records[record.request_id] = record
            owned = tuple(self._records[key] for key in self._messages[record.message_id])
            self._summaries[record.message_id] = summarize(owned)
            self._summary = summarize(tuple(self._records.values()), legacy_unknown=self.legacy_unknown)
            self.version += 1
            parent = self._parent
        if parent is not None:
            parent.put(self._mirrored(record))

    def _mirrored(self, record: RequestUsage) -> RequestUsage:
        return replace(record, message_id="", source_session_id=record.source_session_id or self._source_session_id,
                       purpose="subagent:" + record.purpose.split(":")[-1])

    def mirror_to(self, parent: UsageLedger, source_session_id: str) -> None:
        """Project descendant requests once; preserve the child's own reply ownership."""
        ancestor: UsageLedger | None = parent
        while ancestor is not None:
            if ancestor is self:
                raise ValueError("Usage ledgers cannot mirror in a cycle")
            ancestor = ancestor._parent
        with self._lock:
            self._parent, self._source_session_id = parent, source_session_id
            records = tuple(self._records.values())
        if self.legacy_unknown:
            parent.mark_unknown_history()
        for record in records:
            parent.put(self._mirrored(record))

    def mark_unknown_history(self) -> None:
        with self._lock:
            if self.legacy_unknown:
                return
            self.legacy_unknown = True
            self._summary = summarize(tuple(self._records.values()), legacy_unknown=True)
            self.version += 1
            parent = self._parent
        if parent is not None:
            parent.mark_unknown_history()

    def summary(self, message_id: str | None = None) -> UsageSummary:
        with self._lock:
            return self._summary if message_id is None else self._summaries.get(message_id, _UNKNOWN_SUMMARY)

    def records(self, message_id: str | None = None) -> tuple[RequestUsage, ...]:
        with self._lock:
            return tuple(self._records.values()) if message_id is None else tuple(
                self._records[key] for key in self._messages.get(message_id, ()))

    def to_dict(self) -> dict:
        with self._lock:
            return {"legacy_unknown": self.legacy_unknown,
                    "requests": [asdict(record) for record in self._records.values()],
                    "context": asdict(self.context)}

    @classmethod
    def from_dict(cls, data: dict | None) -> UsageLedger:
        ledger = cls(legacy_unknown=data is None or data.get("legacy_unknown") is True)
        if data is None:
            return ledger
        records = data.get("requests")
        if not isinstance(records, list):
            ledger.legacy_unknown = True
            records = []
        for raw in records:
            record = RequestUsage.from_dict(raw) if isinstance(raw, dict) else None
            if record is not None:
                ledger.put(record)
            else:
                ledger.legacy_unknown = True
        ledger._summary = summarize(tuple(ledger._records.values()), legacy_unknown=ledger.legacy_unknown)
        # A restored estimate refers to the saved working set; never fabricate
        # a fresh measurement while rendering an old conversation.
        raw_context = data.get("context")
        if isinstance(raw_context, dict):
            threshold = raw_context.get("threshold")
            ledger.context = ContextSnapshot(
                model_key=str(raw_context.get("model_key") or "")[:256],
                estimated_tokens=_count(raw_context, "estimated_tokens"),
                window_source=str(raw_context.get("window_source") or "fallback")[:32],
                threshold=float(threshold) if type(threshold) in (int, float) and math.isfinite(threshold)
                          and 0 <= threshold <= 1 else 0.0,
                **{key: _count(raw_context, key) or 0 for key in
                   ("window", "input_budget", "reserved_output", "headroom", "tool_tokens")})
        return ledger
