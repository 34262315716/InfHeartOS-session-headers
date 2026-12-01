"""Time calculations for the four supported scheduled-message rules."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date, datetime, timedelta, tzinfo

from .models import (
    DailySchedule,
    IntervalSchedule,
    OnceSchedule,
    ScheduleSpec,
    ScheduledTask,
    WeeklySchedule,
)
from .timezone import resolve_tzinfo


def _valid_wall_timestamps(local_value: datetime, timezone: tzinfo) -> tuple[float, ...]:
    """Return real instants represented by a naive wall time.

    Round-tripping detects nonexistent DST times.  Sorting and de-duplicating
    ambiguous folds makes the first occurrence the documented choice.
    """

    candidates: set[float] = set()
    for fold in (0, 1):
        aware = local_value.replace(tzinfo=timezone, fold=fold)
        timestamp = aware.timestamp()
        round_trip = datetime.fromtimestamp(timestamp, timezone)
        if round_trip.replace(tzinfo=None) == local_value:
            candidates.add(timestamp)
    return tuple(sorted(candidates))


def _first_wall_timestamp(local_value: datetime, timezone: tzinfo) -> float | None:
    values = _valid_wall_timestamps(local_value, timezone)
    return values[0] if values else None


def _daily_candidate(
    candidate_date: date,
    local_time: str,
    timezone: tzinfo,
) -> float | None:
    wall_time = datetime.fromisoformat(f"{candidate_date.isoformat()}T{local_time}")
    return _first_wall_timestamp(wall_time, timezone)


def next_fire_at(
    schedule: ScheduleSpec,
    timezone: str,
    *,
    strictly_after: float,
) -> float | None:
    """Return the next UTC epoch second strictly after ``strictly_after``."""

    if isinstance(strictly_after, bool) or not isinstance(strictly_after, (int, float)):
        raise ValueError("strictly_after must be a finite timestamp")
    after = float(strictly_after)
    if not math.isfinite(after) or after < 0.0:
        raise ValueError("strictly_after must be a finite timestamp")
    tz = resolve_tzinfo(timezone)

    if isinstance(schedule, OnceSchedule):
        local_value = datetime.fromisoformat(schedule.local_datetime)
        candidate = _first_wall_timestamp(local_value, tz)
        return candidate if candidate is not None and candidate > after else None

    if isinstance(schedule, IntervalSchedule):
        period = float(schedule.minutes * 60)
        if after < schedule.anchor_at:
            return schedule.anchor_at
        steps = math.floor((after - schedule.anchor_at) / period) + 1
        candidate = schedule.anchor_at + steps * period
        # Protect the strict contract from floating point cancellation.
        while candidate <= after:
            candidate += period
        return candidate

    local_after = datetime.fromtimestamp(after, tz)
    start_date = local_after.date()
    if isinstance(schedule, DailySchedule):
        # A bounded scan also cleanly skips nonexistent wall times during DST.
        for offset in range(0, 370):
            candidate = _daily_candidate(
                start_date + timedelta(days=offset),
                schedule.local_time,
                tz,
            )
            if candidate is not None and candidate > after:
                return candidate
        raise RuntimeError("Unable to find the next daily occurrence")

    if isinstance(schedule, WeeklySchedule):
        weekdays = set(schedule.weekdays)
        for offset in range(0, 15):
            candidate_date = start_date + timedelta(days=offset)
            if candidate_date.weekday() not in weekdays:
                continue
            candidate = _daily_candidate(candidate_date, schedule.local_time, tz)
            if candidate is not None and candidate > after:
                return candidate
        raise RuntimeError("Unable to find the next weekly occurrence")

    raise ValueError("Unsupported schedule type")


def skip_past_occurrences(
    task: ScheduledTask,
    *,
    now: float,
) -> ScheduledTask:
    """Skip occurrences at or before startup without dispatching messages."""

    if not task.enabled or task.next_fire_at is None or task.next_fire_at > now:
        return task
    missed_at = task.next_fire_at
    if isinstance(task.schedule, OnceSchedule):
        return replace(
            task,
            enabled=False,
            next_fire_at=None,
            last_fire_at=missed_at,
            last_delivery_status="missed",
            last_error="Blender was not running at the scheduled time",
            updated_at=now,
        )
    return replace(
        task,
        next_fire_at=next_fire_at(
            task.schedule,
            task.timezone,
            strictly_after=now,
        ),
        last_fire_at=missed_at,
        last_delivery_status="missed",
        last_error="Blender was not running at one or more scheduled times",
        updated_at=now,
    )
