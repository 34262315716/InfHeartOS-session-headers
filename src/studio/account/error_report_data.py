"""Immutable diagnostic reports and conservative, Blender-free redaction."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Iterable, TypeAlias
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

if TYPE_CHECKING:
    from .credential import Credential

JSONValue: TypeAlias = None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]
_REDACTED = "[REDACTED]"
_SECRET_KEY = re.compile(r"(?i)(?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|authorization|x-auth-t|secret|password|passwd|credential|signature|sig)$")
_SECRET_ASSIGNMENT = re.compile(
    r'''(?ix)(\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|authorization|x-auth-t|secret|password|passwd)\b[\s"']*[:=]\s*)
    (?:"[^"\n]*"|'[^'\n]*'|[^\s,;}]+)'''
)
_BEARER = re.compile(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+")
_KNOWN_KEY = re.compile(r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{15,}|github_pat_[A-Za-z0-9_]{15,}|AKIA[A-Z0-9]{16})\b")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")
_URL = re.compile(r'''https?://[^\s<>"']+''')
_USER_PATH = re.compile(r"(?i)(?:[A-Z]:[\\/]+(?:Users|Documents and Settings)[\\/]+[^\\/\s\"']+|/(?:Users|home)/[^/\s\"']+)")


@dataclass(frozen=True)
class ReportOptions:
    include_prompts: bool = False
    include_history: bool = False
    include_console: bool = False
    include_crash_log: bool = False


@dataclass(frozen=True)
class CrashLog:
    name: str
    modified: int
    text: str


_CRASH_LOG_SUFFIX = ".crash.txt"


def latest_crash_log(directories: Iterable[Path], *, max_chars: int) -> CrashLog | None:
    """Return the newest Blender ``*.crash.txt`` tail from the given temp directories.

    Blender writes ``<blend name or "blender">.crash.txt`` into its base temp
    directory when it crashes; only those files are read, never anything else.
    """
    newest: tuple[float, Path] | None = None
    for directory in dict.fromkeys(directories):
        try:
            candidates = [item for item in directory.iterdir() if item.name.endswith(_CRASH_LOG_SUFFIX) and item.is_file()]
        except OSError:
            continue
        for item in candidates:
            try:
                modified = item.stat().st_mtime
            except OSError:
                continue
            if newest is None or modified > newest[0]:
                newest = (modified, item)
    if newest is None:
        return None
    try:
        text = newest[1].read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return CrashLog(newest[1].name, int(newest[0]), text[-max_chars:])


@dataclass(frozen=True)
class ReportIdentity:
    origin: str
    credential: Credential = field(repr=False)
    account_id: str = ""
    revision: int = 0


@dataclass(frozen=True)
class ReportSnapshot:
    report_id: str
    info: str
    endpoint: str
    identity: ReportIdentity = field(repr=False)
    window_pointer: int = 0

    @property
    def payload(self) -> dict[str, str]:
        return {"info": self.info}


def report_endpoint(origin: str) -> str:
    parsed = urlsplit(origin.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("The report service address is invalid")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("The report service address must not contain credentials or query parameters")
    return origin.rstrip("/") + "/v1/sys/error-report"


def _redact_url(match: re.Match[str]) -> str:
    try:
        parsed = urlsplit(match.group(0))
        host = parsed.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        if parsed.port is not None:
            host += f":{parsed.port}"
        # Query values and fragments may contain signed URLs or embedded prompts.
        query = urlencode([(key, _REDACTED) for key, _ in parse_qsl(parsed.query, keep_blank_values=True)])
        return urlunsplit((parsed.scheme, host, parsed.path, query, _REDACTED if parsed.fragment else ""))
    except ValueError:
        return "[REDACTED URL]"


def redact_text(text: str, *, home: str = "", secrets: tuple[str, ...] = ()) -> str:
    result = text
    for secret in sorted((value for value in secrets if value), key=len, reverse=True):
        result = result.replace(secret, _REDACTED)
    if home and home not in {"/", "\\"}:
        result = result.replace(home, "[USER]")
        result = result.replace(home.replace("\\", "/"), "[USER]")
    result = _URL.sub(_redact_url, result)
    result = _BEARER.sub("Bearer " + _REDACTED, result)
    result = _SECRET_ASSIGNMENT.sub(lambda match: match[1] + _REDACTED, result)
    result = _KNOWN_KEY.sub(_REDACTED, result)
    result = _JWT.sub(_REDACTED, result)
    return _USER_PATH.sub("[USER]", result)


def redact_value(value: JSONValue, *, home: str = "", secrets: tuple[str, ...] = ()) -> JSONValue:
    if isinstance(value, str):
        return redact_text(value, home=home, secrets=secrets)
    if isinstance(value, dict):
        return {
            redact_text(key, home=home, secrets=secrets): _REDACTED if _SECRET_KEY.search(key) else redact_value(item, home=home, secrets=secrets)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_value(item, home=home, secrets=secrets) for item in value]
    return value


def serialize_report(data: dict[str, JSONValue], *, home: str = "", secrets: tuple[str, ...] = ()) -> str:
    return json.dumps(redact_value(data, home=home, secrets=secrets), ensure_ascii=False, indent=2, allow_nan=False)


def export_report(snapshot: ReportSnapshot, path: Path) -> None:
    # An explicit export writes exactly the text that was previewed and sent as info.
    path.write_bytes(snapshot.info.encode("utf-8"))
