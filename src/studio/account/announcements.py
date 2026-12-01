"""Public, current announcements from the addon backend; no account credential is sent."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from urllib.parse import urlsplit

from .backend_errors import raise_for_backend_error
from .network import get_session

JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
ANNOUNCEMENT_LIMIT = 50


class AnnouncementType(str, Enum):
    NOTICE = "NOTICE"
    FEATURE = "FEATURE"
    MAINTENANCE = "MAINTENANCE"
    BILLING = "BILLING"
    POLICY = "POLICY"


class AnnouncementLevel(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    IMPORTANT = "IMPORTANT"


@dataclass(frozen=True)
class Announcement:
    id: int
    title: str
    content: str
    type: AnnouncementType
    level: AnnouncementLevel
    sort_no: int
    create_time: str
    start_time: str = ""
    end_time: str = ""
    link_url: str = ""


def announcement_link(value: str) -> str:
    """Only user-clicked HTTP(S) destinations are suitable for the browser action."""
    value = value.strip()
    if any(ord(char) < 32 for char in value):
        return ""
    try:
        parsed = urlsplit(value)
        if parsed.scheme.lower() in {"http", "https"} and parsed.hostname:
            return value
    except ValueError:
        pass
    return ""


def _text(data: dict[str, JsonValue], key: str, *, optional: bool = False) -> str:
    value = data.get(key)
    if optional and value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"Announcement field {key} is not text")
    return value


def _integer(data: dict[str, JsonValue], key: str, *, allow_decimal_string: bool = False) -> int:
    value = data.get(key)
    # Deployed Long IDs are decimal strings; convert directly without float precision loss.
    if allow_decimal_string and isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Announcement field {key} is not an integer")
    return value


def parse_announcements(payload: JsonValue) -> tuple[Announcement, ...]:
    """Preserve server order and int64 identities; optional NON_NULL fields may be absent."""
    if not isinstance(payload, dict):
        raise ValueError("Announcement reply is not an object")
    raise_for_backend_error(payload)
    if payload.get("code") != 0:
        raise ValueError("Announcement reply carries no success code")
    data = payload.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("list"), list):
        raise ValueError("Announcement reply carries no list")
    rows: list[Announcement] = []
    identities: set[int] = set()
    for raw in data["list"][:ANNOUNCEMENT_LIMIT]:
        if not isinstance(raw, dict):
            raise ValueError("Announcement entry is not an object")
        identity = _integer(raw, "id", allow_decimal_string=True)
        if identity in identities:
            raise ValueError("Announcement identity is duplicated")
        identities.add(identity)
        rows.append(Announcement(
            id=identity, title=_text(raw, "title"), content=_text(raw, "content"),
            type=AnnouncementType(_text(raw, "type")), level=AnnouncementLevel(_text(raw, "level")),
            sort_no=_integer(raw, "sortNo"), create_time=_text(raw, "createTime"),
            start_time=_text(raw, "startTime", optional=True), end_time=_text(raw, "endTime", optional=True),
            link_url=announcement_link(_text(raw, "linkUrl", optional=True)),
        ))
    return tuple(rows)


def fetch_announcements(base_url: str) -> tuple[Announcement, ...]:
    """Unauthenticated GET; the server owns publication and effective-window filtering."""
    with get_session() as session:
        response = session.get(f"{base_url.rstrip('/')}/v1/sys/announcements", timeout=10)
        response.raise_for_status()
        return parse_announcements(response.json())
