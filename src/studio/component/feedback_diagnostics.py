"""Small, fact-only snapshots for the feedback composer.

The feedback form already receives the product and machine environment from
the account/report pipeline.  This module intentionally captures a smaller
set of live facts that explain *what was happening* at the time of a report:
the current task, its status, a runtime error, and bounded network/cache
checks.  It does not infer a cause and it does not copy environment or
hardware fields.

The collector accepts a plain mapping so a Blender main-thread owner can pass
its current state without coupling this module to ``bpy``.  The returned
snapshot is frozen and can be safely handed to a worker or serialized after
the user confirms the feedback.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, TypeAlias
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

SCHEMA_VERSION = 1
MAX_VALUE_CHARS = 240
MAX_FACTS = 7

DiagnosticKey: TypeAlias = Literal[
    "task",
    "status",
    "error",
    "network",
    "cache",
    "stage",
    "retry_count",
]
DiagnosticState: TypeAlias = Literal["captured", "empty"]
DiagnosticScalar: TypeAlias = str | int | float | bool | None
DiagnosticValue: TypeAlias = DiagnosticScalar | Mapping[str, "DiagnosticValue"] | tuple["DiagnosticValue", ...]
DiagnosticInput: TypeAlias = Mapping[str, DiagnosticValue]

_FACT_ORDER: tuple[DiagnosticKey, ...] = (
    "task",
    "status",
    "error",
    "network",
    "cache",
    "stage",
    "retry_count",
)

# Aliases are kept deliberately narrow.  A caller can pass either the
# canonical field or the name commonly exposed by a task/network controller.
_ALIASES: dict[DiagnosticKey, tuple[str, ...]] = {
    "task": ("task", "current_task", "task_name", "operation", "operation_name", "action"),
    "status": ("status", "state", "result", "outcome"),
    "error": ("error", "error_message", "message", "failure_message"),
    "network": ("network", "network_status", "network_state", "connection"),
    "cache": ("cache", "cache_status", "cache_state", "output_cache"),
    "stage": ("stage", "task_stage", "phase"),
    "retry_count": ("retry_count", "retries", "retry_attempts", "attempts"),
}

_NESTED_VALUE_ALIASES: dict[DiagnosticKey, tuple[str, ...]] = {
    "task": ("name", "label", "title", "operation", "task", "value"),
    "status": ("status", "state", "result", "outcome", "value"),
    "error": ("message", "error", "error_message", "text", "value"),
    "network": ("status", "state", "result", "message", "reachable", "available", "healthy", "value"),
    "cache": ("status", "state", "result", "message", "writable", "available", "healthy", "value"),
    "stage": ("stage", "name", "label", "phase", "value"),
    "retry_count": ("retry_count", "retries", "attempts", "count", "value"),
}

# These fields are owned by the normal environment card or are conclusions
# rather than observations.  They are rejected wherever they appear in the
# supplied mapping, including nested controller snapshots.
_EXCLUDED_KEYS = frozenset(
    {
        "cause",
        "root_cause",
        "probable_cause",
        "diagnosis",
        "diagnostic",
        "recommendation",
        "recommendations",
        "environment",
        "hardware",
        "blender",
        "blender_version",
        "plugin",
        "plugin_version",
        "addon_version",
        "version",
        "os",
        "operating_system",
        "system",
        "cpu",
        "gpu",
        "memory",
        "ram",
        "device",
        "machine",
        "path",
        "filepath",
        "file_path",
        "file",
        "url",
        "endpoint",
        "token",
        "access_token",
        "refresh_token",
        "api_key",
        "authorization",
        "credential",
        "secret",
    }
)

_SECRET_ASSIGNMENT = re.compile(
    r'''(?ix)(\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|authorization|
    x-auth-t|secret|password|passwd|credential)\b[\s"']*[:=]\s*)
    (?:"[^"\n]*"|'[^'\n]*'|[^\s,;}]+)'''
)
_BEARER = re.compile(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+")
_KNOWN_KEY = re.compile(
    r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{20,}|"
    r"gh[pousr]_[A-Za-z0-9]{15,}|github_pat_[A-Za-z0-9_]{15,}|AKIA[A-Z0-9]{16})\b"
)
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")
_URL = re.compile(r'''https?://[^\s<>"']+''')
_USER_PATH = re.compile(
    r"(?i)(?:[A-Z]:[\\/]+(?:Users|home|Documents and Settings)[\\/]+[^\\/\s\"']+|/(?:Users|home|private)/[^/\s\"']+)"
)


def _normalise_key(value: DiagnosticScalar) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"[^a-z0-9_]+", "_", value.strip().lower()).strip("_")


def _is_excluded_key(key: str) -> bool:
    if key in _EXCLUDED_KEYS:
        return True
    return key.endswith("_cause") or key.startswith(("environment_", "hardware_", "diagnosis_"))


def _redact_url(match: re.Match[str]) -> str:
    try:
        parsed = urlsplit(match.group(0))
        host = parsed.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        if parsed.port is not None:
            host += f":{parsed.port}"
        query = urlencode([(key, "[REDACTED]") for key, _ in parse_qsl(parsed.query, keep_blank_values=True)])
        return urlunsplit((parsed.scheme, host, parsed.path, query, "[REDACTED]" if parsed.fragment else ""))
    except ValueError:
        return "[REDACTED URL]"


def _redact_text(value: str) -> str:
    """Redact credentials, signed URLs, and user paths from one fact."""
    text = _URL.sub(_redact_url, value)
    text = _BEARER.sub(lambda match: match.group(0).split()[0] + " [REDACTED]", text)
    text = _SECRET_ASSIGNMENT.sub(lambda match: match.group(1) + "[REDACTED]", text)
    text = _KNOWN_KEY.sub("[REDACTED]", text)
    text = _JWT.sub("[REDACTED]", text)
    return _USER_PATH.sub("[USER]", text)


def _truncate(value: str, limit: int = MAX_VALUE_CHARS) -> str:
    if len(value) <= limit:
        return value
    if limit <= 3:
        return value[:limit]
    return value[: limit - 3].rstrip() + "..."


def _scalar(value: DiagnosticValue) -> str | None:
    """Convert only bounded scalar values; arbitrary payloads are ignored."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return str(value)
    if isinstance(value, str):
        # Collapse control/newline whitespace so a diagnostic cannot alter the
        # surrounding feedback envelope or grow through repeated blank lines.
        text = " ".join(value.split())
        return text or None
    return None


def _lookup(mapping: DiagnosticInput, names: tuple[str, ...]) -> DiagnosticValue | None:
    wanted = set(names)
    for raw_key, value in mapping.items():
        key = _normalise_key(raw_key)
        if not key or _is_excluded_key(key):
            continue
        if key in wanted:
            return value
    return None


def _extract(value: DiagnosticValue, key: DiagnosticKey) -> str | None:
    direct = _scalar(value)
    if direct is not None:
        return direct
    if not isinstance(value, Mapping):
        return None
    nested = _lookup(value, _NESTED_VALUE_ALIASES[key])
    if nested is value:
        return None
    return _scalar(nested)


def _find_top_level(snapshot: DiagnosticInput, key: DiagnosticKey) -> DiagnosticValue | None:
    value = _lookup(snapshot, _ALIASES[key])
    if value is not None:
        return value
    # Controllers sometimes group their values under one ``current`` object;
    # only inspect these explicitly named containers, never arbitrary maps.
    for section_name in ("current", "current_task", "task_context", "runtime", "diagnostics"):
        section = _lookup(snapshot, (section_name,))
        if isinstance(section, Mapping):
            # The canonical field (for example ``network``) may itself be a
            # mapping with a nested ``status``.  Do not use generic nested
            # words such as ``status`` as a network/cache value: a runtime
            # task's status is not proof of a network or cache condition.
            nested = _lookup(section, _ALIASES[key])
            if nested is not None:
                return nested
    return None


@dataclass(frozen=True)
class DiagnosticFact:
    """One observed, whitelisted fact attached to a feedback snapshot."""

    key: DiagnosticKey
    value: str

    def __post_init__(self) -> None:
        if self.key not in _FACT_ORDER:
            raise ValueError("Unsupported feedback diagnostic key")
        if not isinstance(self.value, str) or not self.value:
            raise ValueError("Feedback diagnostic values must be non-empty text")
        object.__setattr__(self, "value", _truncate(_redact_text(" ".join(self.value.split()))))


@dataclass(frozen=True)
class FeedbackDiagnostics:
    """Frozen diagnostics suitable for a user-confirmed feedback payload."""

    schema: int = SCHEMA_VERSION
    state: DiagnosticState = "empty"
    facts: tuple[DiagnosticFact, ...] = ()

    def __post_init__(self) -> None:
        if self.schema != SCHEMA_VERSION:
            raise ValueError("Unsupported feedback diagnostics schema")
        if self.state not in ("captured", "empty"):
            raise ValueError("Invalid feedback diagnostics state")
        facts = tuple(self.facts)
        if len(facts) > MAX_FACTS:
            raise ValueError("Too many feedback diagnostic facts")
        if self.state == "empty" and facts:
            raise ValueError("Empty feedback diagnostics cannot contain facts")
        if self.state == "captured" and not facts:
            raise ValueError("Captured feedback diagnostics require facts")
        keys = tuple(fact.key for fact in facts)
        if len(set(keys)) != len(keys) or keys != tuple(key for key in _FACT_ORDER if key in keys):
            raise ValueError("Feedback diagnostic facts must be unique and ordered")
        object.__setattr__(self, "facts", facts)

    @property
    def available(self) -> bool:
        return self.state == "captured"

    @property
    def empty(self) -> bool:
        return not self.available

    @property
    def values(self) -> Mapping[str, str]:
        return MappingProxyType({fact.key: fact.value for fact in self.facts})

    @property
    def payload(self) -> Mapping[str, DiagnosticValue]:
        """Immutable wire-shaped view; use :meth:`to_dict` for JSON encoding."""
        return MappingProxyType(
            {
                "schema": self.schema,
                "state": self.state,
                "facts": self.values,
            }
        )

    def to_dict(self) -> dict[str, DiagnosticValue]:
        """Return a JSON-compatible copy for the final, user-confirmed request."""
        return {"schema": self.schema, "state": self.state, "facts": dict(self.values)}


def collect_feedback_diagnostics(snapshot: DiagnosticInput | None) -> FeedbackDiagnostics:
    """Collect only verifiable, whitelisted facts from a plain mapping.

    ``None``, an empty mapping, an unsupported value, or a mapping containing
    only environment/cause fields returns an explicit ``state="empty"``
    snapshot.  No Blender, account, network, or hardware APIs are touched.
    """
    if not isinstance(snapshot, Mapping):
        return FeedbackDiagnostics()

    facts: list[DiagnosticFact] = []
    for key in _FACT_ORDER:
        raw = _find_top_level(snapshot, key)
        value = _extract(raw, key)
        if value is None:
            continue
        try:
            facts.append(DiagnosticFact(key, value))
        except ValueError:
            continue
    if not facts:
        return FeedbackDiagnostics()
    return FeedbackDiagnostics(state="captured", facts=tuple(facts))


def build_feedback_diagnostics(snapshot: DiagnosticInput | None) -> FeedbackDiagnostics:
    """Compatibility alias for callers that name the operation ``build``."""
    return collect_feedback_diagnostics(snapshot)


_FACT_LABELS: dict[DiagnosticKey, str] = {
    "task": "task",
    "status": "status",
    "error": "error",
    "network": "network",
    "cache": "cache",
    "stage": "stage",
    "retry_count": "retry_count",
}


def format_diagnostics_block(diagnostics: FeedbackDiagnostics, *, max_chars: int = 1400) -> str:
    """Return a bounded, stable text block for the legacy feedback endpoint."""
    if not diagnostics.available:
        return ""
    if max_chars <= 0:
        return ""
    header = "[InfHeartOS runtime summary]"
    footer = "[/InfHeartOS runtime summary]"
    body = "\n".join(f"{_FACT_LABELS[fact.key]}={fact.value}" for fact in diagnostics.facts)
    block = f"{header}\n{body}\n{footer}"
    if len(block) <= max_chars:
        return block
    # Keep the closing marker whenever the requested bound can hold both
    # markers. This prevents a truncated payload from looking unfinished.
    marker_length = len(header) + len(footer) + 2
    if max_chars < marker_length:
        return block[:max_chars]
    body_budget = max_chars - marker_length
    if body_budget == 0:
        return f"{header}\n\n{footer}"
    if len(body) > body_budget:
        body = (body[: max(0, body_budget - 3)].rstrip() + "...") if body_budget >= 3 else body[:body_budget]
    return f"{header}\n{body}\n{footer}"


__all__ = [
    "MAX_FACTS",
    "MAX_VALUE_CHARS",
    "SCHEMA_VERSION",
    "DiagnosticFact",
    "DiagnosticInput",
    "DiagnosticKey",
    "DiagnosticState",
    "DiagnosticValue",
    "FeedbackDiagnostics",
    "build_feedback_diagnostics",
    "collect_feedback_diagnostics",
    "format_diagnostics_block",
]
