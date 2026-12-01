"""Role-centered data contracts for persistent Agent work.

The public concept is always a role.  A role definition describes the reusable
job, while a role state records one persistent copy's memories and verified
experience.  Runtime code deliberately keeps those concerns separate so a
definition can be reused without sharing private history.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping

from .localization import normalize_translations, localized_text
from ...core.source_locations import normalize_source_locations


class RoleDataError(ValueError):
    """Raised when a role or task payload is malformed."""


def _id(value: object, field_name: str = "id") -> str:
    result = str(value or "").strip()
    if not result:
        raise RoleDataError(f"{field_name} cannot be empty")
    return result


def _text(value: object) -> str:
    return str(value or "").strip()


def _items(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (_text(value),) if _text(value) else ()
    if not isinstance(value, (list, tuple, set)):
        raise RoleDataError("expected a list of strings")
    result: list[str] = []
    for item in value:
        text = _text(item)
        if text and text not in result:
            result.append(text)
    return tuple(result)


def _number(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(0.0, min(1.0, number))


def _now() -> float:
    return time.time()


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


@dataclass(frozen=True)
class BehaviorPolicy:
    """Structured behavior preferences compiled into the runtime prompt."""

    initiative: float = 0.5
    planning: float = 0.5
    creativity: float = 0.5
    risk_tolerance: float = 0.25
    verification: float = 0.75
    communication: float = 0.5
    mission: str = ""
    priorities: tuple[str, ...] = ()
    ask_before: tuple[str, ...] = ()
    stop_conditions: tuple[str, ...] = ()
    plan_before_action: bool = True
    verify_after_action: bool = True
    translations: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "initiative",
            "planning",
            "creativity",
            "risk_tolerance",
            "verification",
            "communication",
        ):
            object.__setattr__(self, name, _number(getattr(self, name)))
        object.__setattr__(self, "mission", _text(self.mission))
        object.__setattr__(self, "priorities", _items(self.priorities))
        object.__setattr__(self, "ask_before", _items(self.ask_before))
        object.__setattr__(self, "stop_conditions", _items(self.stop_conditions))
        object.__setattr__(self, "plan_before_action", bool(self.plan_before_action))
        object.__setattr__(self, "verify_after_action", bool(self.verify_after_action))
        object.__setattr__(self, "translations", normalize_translations(self.translations))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any] | None) -> "BehaviorPolicy":
        raw = value if isinstance(value, Mapping) else {}
        return cls(
            initiative=raw.get("initiative", 0.5),
            planning=raw.get("planning", 0.5),
            creativity=raw.get("creativity", 0.5),
            risk_tolerance=raw.get("risk_tolerance", 0.25),
            verification=raw.get("verification", 0.75),
            communication=raw.get("communication", 0.5),
            mission=raw.get("mission", ""),
            priorities=_items(raw.get("priorities")),
            ask_before=_items(raw.get("ask_before")),
            stop_conditions=_items(raw.get("stop_conditions")),
            plan_before_action=raw.get("plan_before_action", True),
            verify_after_action=raw.get("verify_after_action", True),
            translations=raw.get("translations", raw.get("i18n", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "initiative": self.initiative,
            "planning": self.planning,
            "creativity": self.creativity,
            "risk_tolerance": self.risk_tolerance,
            "verification": self.verification,
            "communication": self.communication,
            "mission": self.mission,
            "priorities": list(self.priorities),
            "ask_before": list(self.ask_before),
            "stop_conditions": list(self.stop_conditions),
            "plan_before_action": self.plan_before_action,
            "verify_after_action": self.verify_after_action,
            "translations": self.translations,
        }


@dataclass(frozen=True)
class Command:
    """One executable command shown in the persistent viewport bar."""

    id: str
    name: str
    prompt: str = ""
    description: str = ""
    icon: str = ""
    mode: str = "insert"
    skill_ref: str = ""
    translations: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _id(self.id, "command id"))
        object.__setattr__(self, "name", _id(self.name, "command name"))
        object.__setattr__(self, "prompt", _text(self.prompt))
        object.__setattr__(self, "description", _text(self.description))
        object.__setattr__(self, "icon", _text(self.icon))
        mode = _text(self.mode).lower() or "insert"
        if mode not in {"insert", "send"}:
            raise RoleDataError("command mode must be insert or send")
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "skill_ref", _text(self.skill_ref))
        object.__setattr__(self, "translations", normalize_translations(self.translations))

    def compose_text(self, locale: object | None = None) -> str:
        prompt = localized_text(self.prompt, self.translations, "prompt", locale)
        if self.skill_ref and prompt:
            return f"/{self.skill_ref} {prompt}"
        if self.skill_ref:
            return f"/{self.skill_ref}"
        return prompt

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "prompt": self.prompt,
            "description": self.description,
            "icon": self.icon,
            "mode": self.mode,
            "skill_ref": self.skill_ref,
            "translations": self.translations,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Command":
        return cls(
            id=value.get("id", ""),
            name=value.get("name", ""),
            prompt=value.get("prompt", ""),
            description=value.get("description", ""),
            icon=value.get("icon", ""),
            mode=value.get("mode", "insert"),
            skill_ref=value.get("skill_ref", ""),
            translations=value.get("translations", value.get("i18n", {})),
        )


@dataclass(frozen=True)
class CommandSet:
    """Reusable set of commands referenced by roles and workflows."""

    id: str
    name: str
    commands: tuple[Command, ...] = ()
    description: str = ""
    icon: str = ""
    translations: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _id(self.id, "command set id"))
        object.__setattr__(self, "name", _id(self.name, "command set name"))
        object.__setattr__(self, "commands", tuple(self.commands))
        object.__setattr__(self, "description", _text(self.description))
        object.__setattr__(self, "icon", _text(self.icon))
        object.__setattr__(self, "translations", normalize_translations(self.translations))

    def qualified_id(self, command: Command) -> str:
        return f"{self.id}/{command.id}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "kind": "command_set",
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "icon": self.icon,
            "translations": self.translations,
            "commands": [command.to_dict() for command in self.commands],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CommandSet":
        raw_commands = value.get("commands")
        if not isinstance(raw_commands, list):
            raise RoleDataError("command set commands must be a list")
        return cls(
            id=value.get("id", ""),
            name=value.get("name", ""),
            description=value.get("description", ""),
            icon=value.get("icon", ""),
            translations=value.get("translations", value.get("i18n", {})),
            commands=tuple(Command.from_dict(item) for item in raw_commands),
        )


@dataclass(frozen=True)
class RoleDefinition:
    """Reusable role template used by matching and team composition."""

    id: str
    name: str
    description: str = ""
    icon: str = ""
    runtime_profile: str = "default"
    mission: str = ""
    behavior: BehaviorPolicy = field(default_factory=BehaviorPolicy)
    behavior_modules: tuple[str, ...] = ()
    command_sets: tuple[str, ...] = ()
    command_slots: tuple[str | None, ...] = ()
    tool_bundles: tuple[str, ...] = ()
    routing_tags: tuple[str, ...] = ()
    stage_tags: tuple[str, ...] = ()
    input_types: tuple[str, ...] = ()
    output_types: tuple[str, ...] = ()
    team_slots: tuple[str, ...] = ("worker",)
    system_prompt: str = ""
    enabled: bool = True
    schema: int = 1
    translations: dict[str, dict[str, str]] = field(default_factory=dict)
    # Canonical role talent references. ``behavior_modules`` remains readable
    # for existing bundled definitions while the catalog migrates to talents.
    talent_ids: tuple[str, ...] = ()
    # Authored presentation is separate from the legacy identity and tool policy.
    # Missing fields preserve complete legacy names; callers never split them.
    title: str = ""
    personal_name: str = ""
    introduction: str = ""
    story: str = ""
    personality: str = ""
    greeting: str = ""
    completion: str = ""
    catchphrase: str = ""
    address: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _id(self.id))
        object.__setattr__(self, "name", _id(self.name, "name"))
        object.__setattr__(self, "description", _text(self.description))
        object.__setattr__(self, "icon", _text(self.icon))
        object.__setattr__(self, "runtime_profile", _text(self.runtime_profile) or "default")
        object.__setattr__(self, "mission", _text(self.mission))
        if not isinstance(self.behavior, BehaviorPolicy):
            object.__setattr__(self, "behavior", BehaviorPolicy.from_dict(self.behavior))
        talent_ids = _items(self.talent_ids)
        behavior_modules = _items(self.behavior_modules)
        if not talent_ids:
            talent_ids = behavior_modules
        object.__setattr__(self, "talent_ids", talent_ids)
        object.__setattr__(self, "behavior_modules", behavior_modules)
        for field_name in (
            "command_sets",
            "tool_bundles",
            "routing_tags",
            "stage_tags",
            "input_types",
            "output_types",
            "team_slots",
        ):
            object.__setattr__(self, field_name, _items(getattr(self, field_name)))
        slots: list[str | None] = []
        for item in self.command_slots:
            if item is None:
                slots.append(None)
            else:
                value = _text(item)
                slots.append(value or None)
        object.__setattr__(self, "command_slots", tuple(slots[:10]))
        object.__setattr__(self, "system_prompt", _text(self.system_prompt))
        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(self, "translations", normalize_translations(self.translations))
        object.__setattr__(self, "title", _text(self.title))
        object.__setattr__(self, "personal_name", _text(self.personal_name))
        object.__setattr__(self, "introduction", _text(self.introduction))
        object.__setattr__(self, "story", _text(self.story))
        object.__setattr__(self, "personality", _text(self.personality))
        object.__setattr__(self, "greeting", _text(self.greeting))
        object.__setattr__(self, "completion", _text(self.completion))
        object.__setattr__(self, "catchphrase", _text(self.catchphrase))
        object.__setattr__(self, "address", _text(self.address))
        if int(self.schema) != 1:
            raise RoleDataError(f"unsupported role schema: {self.schema}")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RoleDefinition":
        if not isinstance(value, Mapping):
            raise RoleDataError("role definition must be an object")
        return cls(
            id=value.get("id", ""),
            name=value.get("name", ""),
            description=value.get("description", ""),
            icon=value.get("icon", ""),
            runtime_profile=value.get("runtime_profile", "default"),
            mission=value.get("mission", ""),
            behavior=BehaviorPolicy.from_dict(value.get("behavior")),
            talent_ids=_items(
                value.get(
                    "talent_ids",
                    value.get("talents", value.get("behavior_modules")),
                )
            ),
            behavior_modules=_items(value.get("behavior_modules")),
            command_sets=_items(value.get("command_sets")),
            command_slots=tuple(value.get("command_slots") or ()),
            tool_bundles=_items(value.get("tool_bundles")),
            routing_tags=_items(value.get("routing_tags")),
            stage_tags=_items(value.get("stage_tags")),
            input_types=_items(value.get("input_types")),
            output_types=_items(value.get("output_types")),
            team_slots=_items(value.get("team_slots")) or ("worker",),
            system_prompt=value.get("system_prompt", ""),
            enabled=value.get("enabled", True),
            schema=value.get("schema", 1),
            translations=value.get("translations", value.get("i18n", {})),
            title=value.get("title", ""),
            personal_name=value.get("personal_name", ""),
            introduction=value.get("introduction", ""),
            story=value.get("story", ""),
            personality=value.get("personality", ""),
            greeting=value.get("greeting", ""),
            completion=value.get("completion", ""),
            catchphrase=value.get("catchphrase", ""),
            address=value.get("address", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "kind": "role",
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "icon": self.icon,
            "runtime_profile": self.runtime_profile,
            "mission": self.mission,
            "behavior": self.behavior.to_dict(),
            "talent_ids": list(self.talent_ids),
            "behavior_modules": list(self.behavior_modules),
            "command_sets": list(self.command_sets),
            "command_slots": list(self.command_slots),
            "tool_bundles": list(self.tool_bundles),
            "routing_tags": list(self.routing_tags),
            "stage_tags": list(self.stage_tags),
            "input_types": list(self.input_types),
            "output_types": list(self.output_types),
            "team_slots": list(self.team_slots),
            "system_prompt": self.system_prompt,
            "enabled": self.enabled,
            "translations": self.translations,
            "title": self.title,
            "personal_name": self.personal_name,
            "introduction": self.introduction,
            "story": self.story,
            "personality": self.personality,
            "greeting": self.greeting,
            "completion": self.completion,
            "catchphrase": self.catchphrase,
            "address": self.address,
        }


@dataclass
class RoleState:
    """Persistent state for one role copy; history never mutates the definition."""

    id: str
    role_id: str
    display_name: str = ""
    status: str = "available"
    total_experience: float = 0.0
    reliability: float = 0.5
    competencies: dict[str, dict[str, Any]] = field(default_factory=dict)
    preferences: dict[str, Any] = field(default_factory=dict)
    current_job_id: str = ""
    created_at: float = field(default_factory=_now)
    updated_at: float = field(default_factory=_now)
    # ``None`` means inherit the role defaults; an empty tuple is an explicit
    # user choice to equip no talents.
    selected_talent_ids: tuple[str, ...] | None = None
    behavior_overrides: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id = _id(self.id, "role state id")
        self.role_id = _id(self.role_id, "role id")
        self.display_name = _text(self.display_name)
        self.status = _text(self.status) or "available"
        self.total_experience = max(0.0, float(self.total_experience or 0.0))
        self.reliability = _number(self.reliability, 0.5)
        if not isinstance(self.competencies, dict):
            self.competencies = {}
        if self.selected_talent_ids is not None:
            self.selected_talent_ids = _items(self.selected_talent_ids)
        if not isinstance(self.behavior_overrides, dict):
            self.behavior_overrides = {}
        else:
            normalized_overrides: dict[str, float] = {}
            for key, value in self.behavior_overrides.items():
                try:
                    normalized_overrides[_text(key)] = _number(value)
                except (TypeError, ValueError):
                    continue
            self.behavior_overrides = normalized_overrides
        if not isinstance(self.preferences, dict):
            self.preferences = {}
        self.current_job_id = _text(self.current_job_id)

    @classmethod
    def new(cls, role_id: str, display_name: str = "") -> "RoleState":
        return cls(id=_new_id("role"), role_id=role_id, display_name=display_name)

    def apply_experience(self, event: "ExperienceEvent") -> float:
        """Apply one reviewed event and return the awarded experience."""

        if event.role_state_id != self.id:
            raise RoleDataError("experience event belongs to another role state")
        if event.reason == "verified_card_completion":
            applied = self.preferences.setdefault("completion_experience_events", [])
            if event.id in applied:
                return 0.0
            award = float(event.completion_experience)
            self.total_experience += award
            for tag in event.capability_tags:
                entry = self.competencies.setdefault(tag, {"experience":0.0, "confidence":0.0, "evidence_count":0})
                entry["experience"] = max(0.0, float(entry.get("experience", 0.0)) + award)
                entry["evidence_count"] = int(entry.get("evidence_count", 0)) + 1
                entry["last_outcome"] = event.outcome
            applied.append(event.id)
            self.updated_at = _now()
            return award
        quality = event.quality
        if event.outcome == "partial":
            quality *= 0.5
        elif event.outcome == "failed":
            quality = 0.0
        award = event.difficulty * quality * event.reviewer_confidence * event.contribution
        award = max(0.0, min(100.0, award * 10.0))
        self.total_experience += award
        success = 1.0 if event.outcome == "accepted" else 0.5 if event.outcome == "partial" else 0.0
        weight = max(0.1, event.reviewer_confidence * event.difficulty)
        self.reliability = _number((self.reliability * (1.0 - weight)) + success * weight)
        for tag in event.capability_tags:
            entry = self.competencies.setdefault(
                tag,
                {"experience": 0.0, "confidence": 0.0, "evidence_count": 0},
            )
            entry["experience"] = max(0.0, float(entry.get("experience", 0.0)) + award)
            entry["confidence"] = _number(
                float(entry.get("confidence", 0.0)) * (1.0 - weight) + success * weight
            )
            entry["evidence_count"] = int(entry.get("evidence_count", 0) or 0) + 1
            entry["last_outcome"] = event.outcome
        self.updated_at = _now()
        return award

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "id": self.id,
            "role_id": self.role_id,
            "display_name": self.display_name,
            "status": self.status,
            "total_experience": self.total_experience,
            "reliability": self.reliability,
            "competencies": self.competencies,
            "selected_talent_ids": (
                list(self.selected_talent_ids)
                if self.selected_talent_ids is not None
                else None
            ),
            "behavior_overrides": self.behavior_overrides,
            "preferences": self.preferences,
            "current_job_id": self.current_job_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RoleState":
        return cls(
            id=value.get("id", ""),
            role_id=value.get("role_id", ""),
            display_name=value.get("display_name", ""),
            status=value.get("status", "available"),
            total_experience=value.get("total_experience", 0.0),
            reliability=value.get("reliability", 0.5),
            competencies=dict(value.get("competencies") or {}),
            selected_talent_ids=(
                _items(value.get("selected_talent_ids"))
                if value.get("selected_talent_ids") is not None
                else None
            ),
            behavior_overrides=dict(value.get("behavior_overrides") or {}),
            preferences=dict(value.get("preferences") or {}),
            current_job_id=value.get("current_job_id", ""),
            created_at=float(value.get("created_at", _now())),
            updated_at=float(value.get("updated_at", _now())),
        )


@dataclass
class MemoryItem:
    id: str
    role_state_id: str
    kind: str
    scope: str
    content: str
    tags: tuple[str, ...] = ()
    source_job_id: str = ""
    source_artifacts: tuple[str, ...] = ()
    confidence: float = 0.5
    approved: bool = False
    created_at: float = field(default_factory=_now)
    last_used_at: float | None = None
    expires_at: float | None = None
    supersedes: str = ""

    def __post_init__(self) -> None:
        self.id = _id(self.id, "memory id")
        self.role_state_id = _id(self.role_state_id, "role state id")
        self.kind = _text(self.kind) or "semantic"
        self.scope = _text(self.scope) or "role"
        self.content = _text(self.content)
        self.tags = _items(self.tags)
        self.source_job_id = _text(self.source_job_id)
        self.source_artifacts = _items(self.source_artifacts)
        self.confidence = _number(self.confidence, 0.5)
        self.approved = bool(self.approved)
        self.supersedes = _text(self.supersedes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "id": self.id,
            "role_state_id": self.role_state_id,
            "kind": self.kind,
            "scope": self.scope,
            "content": self.content,
            "tags": list(self.tags),
            "source_job_id": self.source_job_id,
            "source_artifacts": list(self.source_artifacts),
            "confidence": self.confidence,
            "approved": self.approved,
            "created_at": self.created_at,
            "last_used_at": self.last_used_at,
            "expires_at": self.expires_at,
            "supersedes": self.supersedes,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MemoryItem":
        return cls(
            id=value.get("id", ""),
            role_state_id=value.get("role_state_id", ""),
            kind=value.get("kind", "semantic"),
            scope=value.get("scope", "role"),
            content=value.get("content", ""),
            tags=_items(value.get("tags")),
            source_job_id=value.get("source_job_id", ""),
            source_artifacts=_items(value.get("source_artifacts")),
            confidence=value.get("confidence", 0.5),
            approved=value.get("approved", False),
            created_at=float(value.get("created_at", _now())),
            last_used_at=(
                float(value["last_used_at"])
                if value.get("last_used_at") is not None
                else None
            ),
            expires_at=(
                float(value["expires_at"])
                if value.get("expires_at") is not None
                else None
            ),
            supersedes=value.get("supersedes", ""),
        )


@dataclass(frozen=True)
class ExperienceEvent:
    id: str
    role_state_id: str
    job_id: str
    stage_id: str
    outcome: str
    capability_tags: tuple[str, ...] = ()
    difficulty: float = 0.5
    quality: float = 0.0
    reviewer_confidence: float = 0.5
    contribution: float = 1.0
    evidence: tuple[str, ...] = ()
    summary: str = ""
    created_at: float = field(default_factory=_now)
    reason: str = ""
    completion_experience: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _id(self.id, "experience id"))
        object.__setattr__(self, "role_state_id", _id(self.role_state_id, "role state id"))
        object.__setattr__(self, "job_id", _id(self.job_id, "job id"))
        object.__setattr__(self, "stage_id", _id(self.stage_id, "stage id"))
        outcome = _text(self.outcome).lower()
        if outcome not in {"accepted", "partial", "failed"}:
            raise RoleDataError("experience outcome must be accepted, partial, or failed")
        object.__setattr__(self, "outcome", outcome)
        object.__setattr__(self, "capability_tags", _items(self.capability_tags))
        object.__setattr__(self, "difficulty", _number(self.difficulty, 0.5))
        object.__setattr__(self, "quality", _number(self.quality, 0.0))
        object.__setattr__(self, "reviewer_confidence", _number(self.reviewer_confidence, 0.5))
        object.__setattr__(self, "contribution", _number(self.contribution, 1.0))
        object.__setattr__(self, "evidence", _items(self.evidence))
        object.__setattr__(self, "summary", _text(self.summary))
        object.__setattr__(self, "reason", _text(self.reason))
        completion = int(self.completion_experience)
        if completion and (completion != 5 or self.reason != "verified_card_completion" or self.outcome != "accepted" or not self.evidence):
            raise RoleDataError("completion experience requires a verified card receipt and the fixed five-point award")
        object.__setattr__(self, "completion_experience", completion)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "id": self.id,
            "role_state_id": self.role_state_id,
            "job_id": self.job_id,
            "stage_id": self.stage_id,
            "outcome": self.outcome,
            "capability_tags": list(self.capability_tags),
            "difficulty": self.difficulty,
            "quality": self.quality,
            "reviewer_confidence": self.reviewer_confidence,
            "contribution": self.contribution,
            "evidence": list(self.evidence),
            "summary": self.summary,
            "created_at": self.created_at,
            "reason": self.reason,
            "completion_experience": self.completion_experience,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExperienceEvent":
        return cls(
            id=value.get("id", ""),
            role_state_id=value.get("role_state_id", ""),
            job_id=value.get("job_id", ""),
            stage_id=value.get("stage_id", ""),
            outcome=value.get("outcome", "failed"),
            capability_tags=_items(value.get("capability_tags")),
            difficulty=value.get("difficulty", 0.5),
            quality=value.get("quality", 0.0),
            reviewer_confidence=value.get("reviewer_confidence", 0.5),
            contribution=value.get("contribution", 1.0),
            evidence=_items(value.get("evidence")),
            summary=value.get("summary", ""),
            created_at=float(value.get("created_at", _now())),
            reason=value.get("reason", ""),
            completion_experience=value.get("completion_experience", 0),
        )


@dataclass(frozen=True)
class StageRequirement:
    id: str
    name: str
    goal: str
    required_tags: tuple[str, ...] = ()
    preferred_tags: tuple[str, ...] = ()
    input_types: tuple[str, ...] = ()
    output_types: tuple[str, ...] = ()
    role_count: int = 1
    required_slots: tuple[str, ...] = ()
    review_required: bool = False
    confirmation_required: bool = True
    timeout_seconds: float = 3600.0
    translations: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _id(self.id, "stage id"))
        object.__setattr__(self, "name", _id(self.name, "stage name"))
        object.__setattr__(self, "goal", _text(self.goal))
        for field_name in (
            "required_tags",
            "preferred_tags",
            "input_types",
            "output_types",
            "required_slots",
        ):
            object.__setattr__(self, field_name, _items(getattr(self, field_name)))
        object.__setattr__(self, "role_count", max(1, min(8, int(self.role_count))))
        object.__setattr__(self, "review_required", bool(self.review_required))
        object.__setattr__(self, "confirmation_required", bool(self.confirmation_required))
        object.__setattr__(self, "timeout_seconds", max(1.0, float(self.timeout_seconds)))
        object.__setattr__(self, "translations", normalize_translations(self.translations))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "goal": self.goal,
            "required_tags": list(self.required_tags),
            "preferred_tags": list(self.preferred_tags),
            "input_types": list(self.input_types),
            "output_types": list(self.output_types),
            "role_count": self.role_count,
            "required_slots": list(self.required_slots),
            "review_required": self.review_required,
            "confirmation_required": self.confirmation_required,
            "timeout_seconds": self.timeout_seconds,
            "translations": self.translations,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "StageRequirement":
        return cls(
            id=value.get("id", ""),
            name=value.get("name", ""),
            goal=value.get("goal", ""),
            required_tags=_items(value.get("required_tags")),
            preferred_tags=_items(value.get("preferred_tags")),
            input_types=_items(value.get("input_types")),
            output_types=_items(value.get("output_types")),
            role_count=value.get("role_count", 1),
            required_slots=_items(value.get("required_slots")),
            review_required=value.get("review_required", False),
            confirmation_required=value.get("confirmation_required", True),
            timeout_seconds=value.get("timeout_seconds", 3600.0),
            translations=value.get("translations", value.get("i18n", {})),
        )


@dataclass(frozen=True)
class WorkflowPlan:
    id: str
    name: str
    goal: str
    stages: tuple[StageRequirement, ...]
    default_team_id: str = ""
    description: str = ""
    translations: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _id(self.id, "workflow id"))
        object.__setattr__(self, "name", _id(self.name, "workflow name"))
        object.__setattr__(self, "goal", _text(self.goal))
        object.__setattr__(self, "stages", tuple(self.stages))
        object.__setattr__(self, "default_team_id", _text(self.default_team_id))
        object.__setattr__(self, "description", _text(self.description))
        object.__setattr__(self, "translations", normalize_translations(self.translations))
        if not self.stages:
            raise RoleDataError("workflow must contain at least one stage")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "kind": "workflow",
            "id": self.id,
            "name": self.name,
            "goal": self.goal,
            "description": self.description,
            "default_team_id": self.default_team_id,
            "stages": [stage.to_dict() for stage in self.stages],
            "translations": self.translations,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "WorkflowPlan":
        raw_stages = value.get("stages")
        if not isinstance(raw_stages, list):
            raise RoleDataError("workflow stages must be a list")
        return cls(
            id=value.get("id", ""),
            name=value.get("name", ""),
            goal=value.get("goal", ""),
            description=value.get("description", ""),
            default_team_id=value.get("default_team_id", ""),
            stages=tuple(StageRequirement.from_dict(item) for item in raw_stages),
            translations=value.get("translations", value.get("i18n", {})),
        )


@dataclass(frozen=True)
class RoleAssignment:
    role_id: str
    role_state_id: str
    stage_id: str
    slot: str = "worker"
    score: float = 0.0
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "role_id", _id(self.role_id, "role id"))
        object.__setattr__(self, "role_state_id", _id(self.role_state_id, "role state id"))
        object.__setattr__(self, "stage_id", _id(self.stage_id, "stage id"))
        object.__setattr__(self, "slot", _text(self.slot) or "worker")
        object.__setattr__(self, "score", _number(self.score))
        object.__setattr__(self, "reasons", _items(self.reasons))

    def to_dict(self) -> dict[str, Any]:
        return {
            "role_id": self.role_id,
            "role_state_id": self.role_state_id,
            "stage_id": self.stage_id,
            "slot": self.slot,
            "score": self.score,
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RoleAssignment":
        return cls(
            role_id=value.get("role_id", ""),
            role_state_id=value.get("role_state_id", ""),
            stage_id=value.get("stage_id", ""),
            slot=value.get("slot", "worker"),
            score=value.get("score", 0.0),
            reasons=_items(value.get("reasons")),
        )


@dataclass(frozen=True)
class TeamMember:
    """One reusable role slot in an authored team template."""

    role_id: str
    slot: str = "worker"
    stage_ids: tuple[str, ...] = ()
    required: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "role_id", _id(self.role_id, "team member role id"))
        object.__setattr__(self, "slot", _text(self.slot) or "worker")
        object.__setattr__(self, "stage_ids", _items(self.stage_ids))
        object.__setattr__(self, "required", bool(self.required))

    def supports_stage(self, stage_id: str) -> bool:
        return not self.stage_ids or stage_id in self.stage_ids

    def to_dict(self) -> dict[str, Any]:
        return {
            "role_id": self.role_id,
            "slot": self.slot,
            "stage_ids": list(self.stage_ids),
            "required": self.required,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TeamMember":
        return cls(
            role_id=value.get("role_id", ""),
            slot=value.get("slot", "worker"),
            stage_ids=_items(value.get("stage_ids")),
            required=value.get("required", True),
        )


@dataclass(frozen=True)
class TeamDefinition:
    """Reusable team composition authored independently from task state."""

    id: str
    name: str
    members: tuple[TeamMember, ...]
    description: str = ""
    goal: str = ""
    coordination_mode: str = "sequential"
    enabled: bool = True
    schema: int = 1
    translations: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _id(self.id, "team id"))
        object.__setattr__(self, "name", _id(self.name, "team name"))
        object.__setattr__(self, "members", tuple(self.members))
        object.__setattr__(self, "description", _text(self.description))
        object.__setattr__(self, "goal", _text(self.goal))
        mode = _text(self.coordination_mode).lower() or "sequential"
        if mode not in {"sequential", "parallel", "hybrid"}:
            raise RoleDataError(
                "team coordination mode must be sequential, parallel, or hybrid"
            )
        object.__setattr__(self, "coordination_mode", mode)
        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(self, "translations", normalize_translations(self.translations))
        if int(self.schema) != 1:
            raise RoleDataError(f"unsupported team schema: {self.schema}")
        if not self.members:
            raise RoleDataError("team must contain at least one member")
        seen: set[tuple[str, str]] = set()
        for member in self.members:
            key = (member.role_id, member.slot)
            if key in seen:
                raise RoleDataError(
                    f"duplicate team member role and slot: {member.role_id}/{member.slot}"
                )
            seen.add(key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "kind": "team",
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "goal": self.goal,
            "coordination_mode": self.coordination_mode,
            "members": [member.to_dict() for member in self.members],
            "enabled": self.enabled,
            "translations": self.translations,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TeamDefinition":
        raw_members = value.get("members")
        if not isinstance(raw_members, list):
            raise RoleDataError("team members must be a list")
        return cls(
            id=value.get("id", ""),
            name=value.get("name", ""),
            description=value.get("description", ""),
            goal=value.get("goal", ""),
            coordination_mode=value.get("coordination_mode", "sequential"),
            members=tuple(TeamMember.from_dict(item) for item in raw_members),
            enabled=value.get("enabled", True),
            schema=value.get("schema", 1),
            translations=value.get("translations", value.get("i18n", {})),
        )


@dataclass(frozen=True)
class TeamPlan:
    id: str
    name: str
    goal: str
    assignments: tuple[RoleAssignment, ...]
    coordination_mode: str = "sequential"
    created_at: float = field(default_factory=_now)
    translations: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _id(self.id, "team plan id"))
        object.__setattr__(self, "name", _id(self.name, "team name"))
        object.__setattr__(self, "goal", _text(self.goal))
        object.__setattr__(self, "assignments", tuple(self.assignments))
        mode = _text(self.coordination_mode).lower() or "sequential"
        if mode not in {"sequential", "parallel", "hybrid"}:
            raise RoleDataError("coordination mode must be sequential, parallel, or hybrid")
        object.__setattr__(self, "coordination_mode", mode)
        object.__setattr__(self, "translations", normalize_translations(self.translations))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "id": self.id,
            "name": self.name,
            "goal": self.goal,
            "coordination_mode": self.coordination_mode,
            "assignments": [assignment.to_dict() for assignment in self.assignments],
            "created_at": self.created_at,
            "translations": self.translations,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TeamPlan":
        raw_assignments = value.get("assignments")
        if not isinstance(raw_assignments, list):
            raise RoleDataError("team assignments must be a list")
        return cls(
            id=value.get("id", ""),
            name=value.get("name", ""),
            goal=value.get("goal", ""),
            assignments=tuple(RoleAssignment.from_dict(item) for item in raw_assignments),
            coordination_mode=value.get("coordination_mode", "sequential"),
            created_at=float(value.get("created_at", _now())),
            translations=value.get("translations", value.get("i18n", {})),
        )


@dataclass
class JobCheckpoint:
    stage_id: str
    status: str = "pending"
    attempt: int = 0
    session_ids: tuple[str, ...] = ()
    output_summary: str = ""
    artifacts: tuple[str, ...] = ()
    error: str = ""
    started_at: float | None = None
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "status": self.status,
            "attempt": self.attempt,
            "session_ids": list(self.session_ids),
            "output_summary": self.output_summary,
            "artifacts": list(self.artifacts),
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "JobCheckpoint":
        return cls(
            stage_id=_text(value.get("stage_id")),
            status=_text(value.get("status")) or "pending",
            attempt=max(0, int(value.get("attempt", 0) or 0)),
            session_ids=_items(value.get("session_ids")),
            output_summary=_text(value.get("output_summary")),
            artifacts=_items(value.get("artifacts")),
            error=_text(value.get("error")),
            started_at=(float(value["started_at"]) if value.get("started_at") is not None else None),
            finished_at=(float(value["finished_at"]) if value.get("finished_at") is not None else None),
        )


@dataclass
class TaskJob:
    id: str
    goal: str
    workflow: WorkflowPlan
    team: TeamPlan
    project_id: str = ""
    status: str = "mounted"
    current_stage_index: int = 0
    checkpoints: list[JobCheckpoint] = field(default_factory=list)
    auto_run: bool = True
    retry_limit: int = 1
    artifacts: list[str] = field(default_factory=list)
    last_error: str = ""
    created_at: float = field(default_factory=_now)
    updated_at: float = field(default_factory=_now)
    translations: dict[str, dict[str, str]] = field(default_factory=dict)
    source_locations: list[dict] = field(default_factory=list)
    inbox_owner_key: str = ""
    card_task: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id = _id(self.id, "job id")
        self.goal = _text(self.goal)
        self.inbox_owner_key = _text(self.inbox_owner_key)
        self.project_id = _text(self.project_id)
        self.status = _text(self.status) or "mounted"
        self.current_stage_index = max(0, int(self.current_stage_index))
        self.retry_limit = max(0, min(5, int(self.retry_limit)))
        self.artifacts = list(_items(self.artifacts))
        self.last_error = _text(self.last_error)
        self.source_locations = normalize_source_locations(self.source_locations)
        self.translations = normalize_translations(self.translations)
        self.card_task = dict(self.card_task) if isinstance(self.card_task, dict) else {}
        if not self.checkpoints:
            self.checkpoints = [JobCheckpoint(stage.id) for stage in self.workflow.stages]

    @property
    def current_stage(self) -> StageRequirement | None:
        if 0 <= self.current_stage_index < len(self.workflow.stages):
            return self.workflow.stages[self.current_stage_index]
        return None

    def touch(self) -> None:
        self.updated_at = _now()

    def checkpoint_for(self, stage_id: str) -> JobCheckpoint:
        for checkpoint in self.checkpoints:
            if checkpoint.stage_id == stage_id:
                return checkpoint
        checkpoint = JobCheckpoint(stage_id)
        self.checkpoints.append(checkpoint)
        return checkpoint

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "id": self.id,
            "goal": self.goal,
            "inbox_owner_key": self.inbox_owner_key,
            "card_task": dict(self.card_task),
            "project_id": self.project_id,
            "status": self.status,
            "current_stage_index": self.current_stage_index,
            "workflow": self.workflow.to_dict(),
            "team": self.team.to_dict(),
            "checkpoints": [checkpoint.to_dict() for checkpoint in self.checkpoints],
            "auto_run": self.auto_run,
            "retry_limit": self.retry_limit,
            "artifacts": list(self.artifacts),
            "last_error": self.last_error,
            "source_locations": normalize_source_locations(self.source_locations),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "translations": self.translations,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TaskJob":
        raw_workflow = value.get("workflow")
        raw_team = value.get("team")
        if not isinstance(raw_workflow, Mapping) or not isinstance(raw_team, Mapping):
            raise RoleDataError("task job workflow and team must be objects")
        raw_checkpoints = value.get("checkpoints")
        checkpoints = (
            [JobCheckpoint.from_dict(item) for item in raw_checkpoints]
            if isinstance(raw_checkpoints, list)
            else []
        )
        return cls(
            id=value.get("id", ""),
            goal=value.get("goal", ""),
            inbox_owner_key=value.get("inbox_owner_key", ""),
            card_task=value.get("card_task", {}),
            project_id=value.get("project_id", ""),
            status=value.get("status", "mounted"),
            current_stage_index=value.get("current_stage_index", 0),
            workflow=WorkflowPlan.from_dict(raw_workflow),
            team=TeamPlan.from_dict(raw_team),
            checkpoints=checkpoints,
            auto_run=bool(value.get("auto_run", True)),
            retry_limit=value.get("retry_limit", 1),
            artifacts=list(value.get("artifacts") or []),
            last_error=value.get("last_error", ""),
            source_locations=normalize_source_locations(value.get("source_locations")),
            created_at=float(value.get("created_at", _now())),
            updated_at=float(value.get("updated_at", _now())),
            translations=value.get("translations", value.get("i18n", {})),
        )
