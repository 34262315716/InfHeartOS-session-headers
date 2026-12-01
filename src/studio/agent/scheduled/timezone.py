"""IANA timezone lookup with a fallback for Windows Python without tzdata."""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_UTC_ALIASES = frozenset({"UTC", "GMT", "Etc/UTC", "Etc/GMT", "Z"})
_OFFSET_RE = re.compile(r"^UTC([+-])(\d{2}):(\d{2})$")
_LOCALTIME_PATHS = (Path("/etc/localtime"), Path("/var/db/timezone/localtime"))


def _parse_fixed_offset(name: str) -> timezone | None:
    if name in _UTC_ALIASES:
        return timezone.utc
    match = _OFFSET_RE.fullmatch(name)
    if match is None:
        return None
    sign = match.group(1)
    hours = int(match.group(2))
    minutes = int(match.group(3))
    if hours > 23 or minutes > 59:
        return None
    delta = timedelta(hours=hours, minutes=minutes)
    if sign == "-":
        delta = -delta
    if delta == timedelta(0):
        return timezone.utc
    return timezone(delta)


def _fixed_offset_name(offset: timedelta) -> str:
    total_seconds = int(round(offset.total_seconds() / 60.0) * 60)
    if total_seconds == 0:
        return "UTC"
    sign = "+" if total_seconds > 0 else "-"
    total_seconds = abs(total_seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes = remainder // 60
    return f"UTC{sign}{hours:02d}:{minutes:02d}"


def resolve_tzinfo(name: str) -> tzinfo:
    timezone_name = str(name or "").strip()
    if not timezone_name:
        raise ValueError("timezone is required")
    try:
        return ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        offset_tz = _parse_fixed_offset(timezone_name)
        if offset_tz is not None:
            return offset_tz
        raise ValueError(f"Unknown timezone: {timezone_name}") from None


def validate_timezone(value: str) -> str:
    timezone_name = str(value or "").strip()
    resolve_tzinfo(timezone_name)
    if timezone_name in _UTC_ALIASES:
        return "UTC"
    return timezone_name


def local_timezone_name() -> str:
    zone = datetime.now().astimezone().tzinfo
    candidates: list[str] = []
    if isinstance(zone, ZoneInfo):
        candidates.append(zone.key)
    tz_env = str(os.environ.get("TZ", "")).lstrip(":")
    if tz_env:
        candidates.append(tz_env)
    for localtime_path in _LOCALTIME_PATHS:
        try:
            resolved = str(localtime_path.resolve(strict=True))
        except OSError:
            continue
        marker = "zoneinfo/"
        if marker in resolved:
            candidates.append(resolved.split(marker, 1)[1])
    for candidate in candidates:
        if not candidate:
            continue
        try:
            ZoneInfo(candidate)
        except (ZoneInfoNotFoundError, ValueError, OSError):
            continue
        return candidate
    offset = datetime.now().astimezone().utcoffset()
    if offset is None:
        return "UTC"
    return _fixed_offset_name(offset)
