"""Policy model for when conversational suggestions are offered.

The policy is deliberately independent from Blender and providers so it can be
used by the runtime, UI and tests without touching the draw path.  ``auto``
keeps the existing opt-in behaviour, ``always`` asks the finalizer to provide
at least one safe next step, and ``manual`` only offers suggestions after an
explicit user request.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from typing import Any


AUTO = "auto"
ALWAYS = "always"
MANUAL = "manual"
POLICY_MODES = (AUTO, ALWAYS, MANUAL)
DEFAULT_POLICY = ALWAYS
SCHEMA_VERSION = 1
# Verbose aliases make call sites self-documenting while keeping the compact
# persisted values stable.
POLICY_AUTO = AUTO
POLICY_ALWAYS = ALWAYS
POLICY_MANUAL = MANUAL

_ALIASES = {
    "auto": AUTO,
    "automatic": AUTO,
    "default": DEFAULT_POLICY,
    "智能": AUTO,
    "自动": AUTO,
    "always": ALWAYS,
    "force": ALWAYS,
    "forced": ALWAYS,
    "always_show": ALWAYS,
    "始终": ALWAYS,
    "始终显示": ALWAYS,
    "始终显示下一步": ALWAYS,
    "强制": ALWAYS,
    "manual": MANUAL,
    "on_request": MANUAL,
    "request": MANUAL,
    "手动": MANUAL,
    "手动请求": MANUAL,
}


def normalize_policy(value: Any, default: str = DEFAULT_POLICY) -> str:
    """Return one of :data:`POLICY_MODES` for untrusted persisted/UI input."""

    fallback = _ALIASES.get(str(default or DEFAULT_POLICY).strip().casefold(), DEFAULT_POLICY)
    if fallback not in POLICY_MODES:
        fallback = DEFAULT_POLICY
    if isinstance(value, str):
        key = value.strip().casefold()
        return _ALIASES.get(key, fallback)
    return fallback


normalize_suggestion_policy = normalize_policy


@dataclass(frozen=True)
class SuggestionPolicy:
    """Immutable, serialisable policy settings.

    ``max_items`` is capped here so a provider or stale preference cannot
    cause an unbounded chip list.  ``cooldown_turns`` is consumed by callers
    that suppress recently dismissed suggestions and is kept in this model so
    session overrides remain consistent.
    """

    mode: str = DEFAULT_POLICY
    max_items: int = 3
    cooldown_turns: int = 2

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", normalize_policy(self.mode))
        try:
            max_items = int(self.max_items)
        except (TypeError, ValueError, OverflowError):
            max_items = 3
        try:
            cooldown_turns = int(self.cooldown_turns)
        except (TypeError, ValueError, OverflowError):
            cooldown_turns = 2
        object.__setattr__(self, "max_items", max(1, min(3, max_items)))
        object.__setattr__(self, "cooldown_turns", max(0, min(20, cooldown_turns)))

    @property
    def automatic(self) -> bool:
        return self.mode != MANUAL

    @property
    def force_minimum(self) -> bool:
        return self.mode == ALWAYS

    def with_mode(self, mode: Any) -> "SuggestionPolicy":
        return replace(self, mode=normalize_policy(mode))

    def to_dict(self) -> dict[str, Any]:
        return {"version": SCHEMA_VERSION, "mode": self.mode,
                "max_items": self.max_items, "cooldown_turns": self.cooldown_turns}


def policy_from_value(value: Any, *, default: str = DEFAULT_POLICY) -> SuggestionPolicy:
    """Decode an enum value or persisted JSON into a safe policy object."""

    if isinstance(value, SuggestionPolicy):
        return value
    data = value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError, RecursionError):
            return SuggestionPolicy(mode=normalize_policy(value, default))
        data = decoded
    if isinstance(data, dict):
        if data.get("version", SCHEMA_VERSION) != SCHEMA_VERSION:
            return SuggestionPolicy(mode=normalize_policy(default))
        try:
            return SuggestionPolicy(mode=normalize_policy(data.get("mode"), default),
                                    max_items=data.get("max_items", 3),
                                    cooldown_turns=data.get("cooldown_turns", 2))
        except (TypeError, ValueError, OverflowError):
            return SuggestionPolicy(mode=normalize_policy(default))
    return SuggestionPolicy(mode=normalize_policy(data, default))


def policy_from_preferences(preferences: Any, *, default: str = DEFAULT_POLICY) -> SuggestionPolicy:
    """Read the Blender preference enum without depending on ``bpy``.

    Test hosts and older installations may not expose the property yet; those
    callers safely receive the default policy.  A session override can be
    passed directly to :func:`policy_from_value` and therefore takes priority.
    """

    value = getattr(preferences, "suggestion_policy", None)
    if value is None:
        value = getattr(preferences, "suggestion_policy_mode", None)
    return SuggestionPolicy(mode=normalize_policy(value, default))


def resolve_policy(global_value: Any = None, session_override: Any = None) -> SuggestionPolicy:
    """Resolve a session override over the persisted global preference.

    ``None`` means no override.  An empty string is also treated as no
    override so a cleared session control returns to the global setting.
    """

    base = policy_from_value(global_value)
    if session_override is None or (isinstance(session_override, str) and not session_override.strip()):
        return base
    return policy_from_value(session_override, default=base.mode)


def serialize_policy(value: Any = None, *, mode: Any = None, max_items: int = 3,
                     cooldown_turns: int = 2) -> str:
    """Encode settings into stable JSON suitable for a hidden RNA string."""

    policy = policy_from_value(value) if value is not None else SuggestionPolicy(
        mode=normalize_policy(mode), max_items=max_items, cooldown_turns=cooldown_turns)
    return json.dumps(policy.to_dict(), ensure_ascii=False, separators=(",", ":"))


def should_offer(policy: Any, *, explicit_request: bool = False,
                 has_model_suggestions: bool = False) -> bool:
    """Whether the current turn should materialise suggestion chips.

    ``always`` does not execute anything by itself: it only asks the caller to
    generate a minimum fallback when the model omitted structured suggestions.
    """

    value = policy_from_value(policy)
    if explicit_request:
        return True
    if value.mode == MANUAL:
        return False
    return value.mode == ALWAYS or bool(has_model_suggestions)


def mode_label(mode: Any) -> str:
    """Stable translation keys for UI labels."""

    return {
        AUTO: "Suggestion policy: Automatic",
        ALWAYS: "Suggestion policy: Always show next step",
        MANUAL: "Suggestion policy: On request",
    }[normalize_policy(mode)]


__all__ = ["AUTO", "ALWAYS", "MANUAL", "POLICY_AUTO", "POLICY_ALWAYS", "POLICY_MANUAL",
           "POLICY_MODES", "DEFAULT_POLICY",
           "SuggestionPolicy", "normalize_policy", "normalize_suggestion_policy", "policy_from_value",
           "policy_from_preferences", "resolve_policy",
           "serialize_policy", "should_offer", "mode_label"]
