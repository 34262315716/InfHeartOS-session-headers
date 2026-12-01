"""Immutable models for Agent scheduled messages.

The schedule union is intentionally closed.  This module models four product
rules and deliberately has no cron/RRULE escape hatch.
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, time as datetime_time
from typing import Literal, Mapping, TypeAlias

from .timezone import validate_timezone


TargetMode: TypeAlias = Literal["current_session", "new_session"]
DeliveryStatus: TypeAlias = Literal[
    "never",
    "delivered",
    "queued",
    "missed",
    "failed",
]

TARGET_MODES = frozenset({"current_session", "new_session"})
DELIVERY_STATUSES = frozenset({"never", "delivered", "queued", "missed", "failed"})
MAX_TASK_NAME_CHARS = 120
MAX_PROMPT_CHARS = 32_000
MAX_ERROR_CHARS = 2_000
MAX_INTERVAL_MINUTES = 366 * 24 * 60


def _parse_local_datetime(value: str) -> datetime:
    if not isinstance(value, str) or len(value) < 11 or value[10] not in {"T", " "}:
        raise ValueError("local_datetime must include a local date and time")
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("local_datetime must be an ISO local date and time") from exc
    if parsed.tzinfo is not None:
        raise ValueError("local_datetime must not include a UTC offset")
    return parsed


def _parse_local_time(value: str) -> datetime_time:
    try:
        parsed = datetime_time.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("local_time must use HH:MM[:SS] format") from exc
    if parsed.tzinfo is not None:
        raise ValueError("local_time must not include a UTC offset")
    return parsed


def _canonical_local_datetime(value: str) -> str:
    return _parse_local_datetime(value).isoformat(timespec="seconds")


def _canonical_local_time(value: str) -> str:
    return _parse_local_time(value).isoformat(timespec="seconds")


def _finite_timestamp(value: object, field_name: str, *, optional: bool) -> float | None:
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite timestamp")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{field_name} must be a finite timestamp")
    return result


@dataclass(frozen=True)
class OnceSchedule:
    local_datetime: str
    kind: Literal["once"] = "once"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "local_datetime",
            _canonical_local_datetime(self.local_datetime),
        )


@dataclass(frozen=True)
class IntervalSchedule:
    minutes: int
    anchor_at: float
    kind: Literal["interval"] = "interval"

    def __post_init__(self) -> None:
        if isinstance(self.minutes, bool) or not isinstance(self.minutes, int):
            raise ValueError("interval minutes must be an integer")
        if not 1 <= self.minutes <= MAX_INTERVAL_MINUTES:
            raise ValueError(
                f"interval minutes must be between 1 and {MAX_INTERVAL_MINUTES}"
            )
        object.__setattr__(
            self,
            "anchor_at",
            _finite_timestamp(self.anchor_at, "anchor_at", optional=False),
        )


@dataclass(frozen=True)
class DailySchedule:
    local_time: str
    kind: Literal["daily"] = "daily"

    def __post_init__(self) -> None:
        object.__setattr__(self, "local_time", _canonical_local_time(self.local_time))


@dataclass(frozen=True)
class WeeklySchedule:
    weekdays: tuple[int, ...]
    local_time: str
    kind: Literal["weekly"] = "weekly"

    def __post_init__(self) -> None:
        try:
            values = tuple(self.weekdays)
        except TypeError as exc:
            raise ValueError("weekdays must be a sequence") from exc
        if not values:
            raise ValueError("at least one weekday is required")
        if any(isinstance(day, bool) or not isinstance(day, int) for day in values):
            raise ValueError("weekdays must contain integers")
        if any(day < 0 or day > 6 for day in values):
            raise ValueError("weekdays must be between 0 (Monday) and 6 (Sunday)")
        object.__setattr__(self, "weekdays", tuple(sorted(set(values))))
        object.__setattr__(self, "local_time", _canonical_local_time(self.local_time))


ScheduleSpec: TypeAlias = OnceSchedule | IntervalSchedule | DailySchedule | WeeklySchedule


def schedule_to_dict(schedule: ScheduleSpec) -> dict:
    if isinstance(schedule, OnceSchedule):
        return {"kind": "once", "local_datetime": schedule.local_datetime}
    if isinstance(schedule, IntervalSchedule):
        return {
            "kind": "interval",
            "minutes": schedule.minutes,
            "anchor_at": schedule.anchor_at,
        }
    if isinstance(schedule, DailySchedule):
        return {"kind": "daily", "local_time": schedule.local_time}
    if isinstance(schedule, WeeklySchedule):
        return {
            "kind": "weekly",
            "weekdays": list(schedule.weekdays),
            "local_time": schedule.local_time,
        }
    raise ValueError("Unsupported schedule type")


def _require_exact_keys(data: Mapping[str, object], expected: set[str], label: str) -> None:
    actual = set(data)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        details = []
        if missing:
            details.append(f"missing {', '.join(missing)}")
        if unknown:
            details.append(f"unknown {', '.join(unknown)}")
        raise ValueError(f"Invalid {label}: {'; '.join(details)}")


def schedule_from_dict(value: object) -> ScheduleSpec:
    if not isinstance(value, Mapping):
        raise ValueError("schedule must be an object")
    kind = value.get("kind")
    if kind == "once":
        _require_exact_keys(value, {"kind", "local_datetime"}, "once schedule")
        return OnceSchedule(local_datetime=str(value["local_datetime"]))
    if kind == "interval":
        _require_exact_keys(
            value,
            {"kind", "minutes", "anchor_at"},
            "interval schedule",
        )
        minutes = value["minutes"]
        if isinstance(minutes, bool) or not isinstance(minutes, int):
            raise ValueError("interval minutes must be an integer")
        return IntervalSchedule(minutes=minutes, anchor_at=value["anchor_at"])
    if kind == "daily":
        _require_exact_keys(value, {"kind", "local_time"}, "daily schedule")
        return DailySchedule(local_time=str(value["local_time"]))
    if kind == "weekly":
        _require_exact_keys(
            value,
            {"kind", "weekdays", "local_time"},
            "weekly schedule",
        )
        weekdays = value["weekdays"]
        if not isinstance(weekdays, (list, tuple)):
            raise ValueError("weekdays must be an array")
        return WeeklySchedule(
            weekdays=tuple(weekdays),
            local_time=str(value["local_time"]),
        )
    raise ValueError(f"Unsupported schedule kind: {kind!r}")


@dataclass(frozen=True)
class ScheduledTask:
    id: str
    name: str
    prompt: str
    enabled: bool
    target_mode: TargetMode
    target_session_id: str
    schedule: ScheduleSpec
    timezone: str
    next_fire_at: float | None
    last_fire_at: float | None = None
    last_delivery_status: DeliveryStatus = "never"
    last_error: str = ""
    last_created_session_id: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0

    def __post_init__(self) -> None:
        task_id = str(self.id or "").strip()
        name = str(self.name or "").strip()
        prompt = str(self.prompt or "").strip()
        target_mode = str(self.target_mode or "").strip()
        session_id = str(self.target_session_id or "").strip()
        if not task_id or task_id != self.id or "/" in task_id or "\\" in task_id:
            raise ValueError("task id is invalid")
        if not name:
            raise ValueError("task name is required")
        if len(name) > MAX_TASK_NAME_CHARS:
            raise ValueError(f"task name must be at most {MAX_TASK_NAME_CHARS} characters")
        if not prompt:
            raise ValueError("task message is required")
        if len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError(f"task message must be at most {MAX_PROMPT_CHARS} characters")
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a boolean")
        if target_mode not in TARGET_MODES:
            raise ValueError(f"Unsupported target mode: {target_mode!r}")
        if target_mode == "current_session" and not session_id:
            raise ValueError("current_session target requires a session id")
        if target_mode == "new_session" and session_id:
            raise ValueError("new_session target must not contain a session id")
        if not isinstance(
            self.schedule,
            (OnceSchedule, IntervalSchedule, DailySchedule, WeeklySchedule),
        ):
            raise ValueError("Unsupported schedule type")
        if self.last_delivery_status not in DELIVERY_STATUSES:
            raise ValueError(
                f"Unsupported delivery status: {self.last_delivery_status!r}"
            )
        error = str(self.last_error or "")
        if len(error) > MAX_ERROR_CHARS:
            error = error[:MAX_ERROR_CHARS]
        object.__setattr__(self, "id", task_id)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "prompt", prompt)
        object.__setattr__(self, "target_mode", target_mode)
        object.__setattr__(self, "target_session_id", session_id)
        object.__setattr__(self, "timezone", validate_timezone(self.timezone))
        object.__setattr__(
            self,
            "next_fire_at",
            _finite_timestamp(self.next_fire_at, "next_fire_at", optional=True),
        )
        object.__setattr__(
            self,
            "last_fire_at",
            _finite_timestamp(self.last_fire_at, "last_fire_at", optional=True),
        )
        object.__setattr__(self, "last_error", error)
        object.__setattr__(
            self,
            "created_at",
            _finite_timestamp(self.created_at, "created_at", optional=False),
        )
        object.__setattr__(
            self,
            "updated_at",
            _finite_timestamp(self.updated_at, "updated_at", optional=False),
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "prompt": self.prompt,
            "enabled": self.enabled,
            "target_mode": self.target_mode,
            "target_session_id": self.target_session_id,
            "schedule": schedule_to_dict(self.schedule),
            "timezone": self.timezone,
            "next_fire_at": self.next_fire_at,
            "last_fire_at": self.last_fire_at,
            "last_delivery_status": self.last_delivery_status,
            "last_error": self.last_error,
            "last_created_session_id": self.last_created_session_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, value: object) -> "ScheduledTask":
        if not isinstance(value, Mapping):
            raise ValueError("scheduled task must be an object")
        expected = {
            "id",
            "name",
            "prompt",
            "enabled",
            "target_mode",
            "target_session_id",
            "schedule",
            "timezone",
            "next_fire_at",
            "last_fire_at",
            "last_delivery_status",
            "last_error",
            "last_created_session_id",
            "created_at",
            "updated_at",
        }
        _require_exact_keys(value, expected, "scheduled task")
        return cls(
            id=str(value["id"]),
            name=str(value["name"]),
            prompt=str(value["prompt"]),
            enabled=value["enabled"],
            target_mode=value["target_mode"],
            target_session_id=str(value["target_session_id"]),
            schedule=schedule_from_dict(value["schedule"]),
            timezone=str(value["timezone"]),
            next_fire_at=value["next_fire_at"],
            last_fire_at=value["last_fire_at"],
            last_delivery_status=value["last_delivery_status"],
            last_error=str(value["last_error"]),
            last_created_session_id=str(value["last_created_session_id"]),
            created_at=value["created_at"],
            updated_at=value["updated_at"],
        )


@dataclass(frozen=True)
class CreateScheduledTaskRequest:
    name: str
    prompt: str
    target_mode: TargetMode
    schedule: ScheduleSpec
    timezone: str
    target_session_id: str = ""
    enabled: bool = True


@dataclass(frozen=True)
class UpdateScheduledTaskRequest:
    name: str | None = None
    prompt: str | None = None
    target_mode: TargetMode | None = None
    schedule: ScheduleSpec | None = None
    timezone: str | None = None
    target_session_id: str | None = None
    enabled: bool | None = None


def create_task_model(
    request: CreateScheduledTaskRequest,
    *,
    now: float | None = None,
    next_fire_at: float | None,
) -> ScheduledTask:
    created_at = float(time.time() if now is None else now)
    return ScheduledTask(
        id=uuid.uuid4().hex,
        name=request.name,
        prompt=request.prompt,
        enabled=request.enabled,
        target_mode=request.target_mode,
        target_session_id=request.target_session_id,
        schedule=request.schedule,
        timezone=request.timezone,
        next_fire_at=next_fire_at,
        created_at=created_at,
        updated_at=created_at,
    )
