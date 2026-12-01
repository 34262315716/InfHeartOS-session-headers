"""Exact catalog identities and validation shared by the UI and build tools."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
from string import Formatter

from .source_migrations import SOURCE_RENAMES

LOCALES = ("zh_HANS", "ja_JP", "ko_KR")
_PERCENT = re.compile(r"%(?:\([^)]+\))?[-+#0 ]*(?:\d+|\*)?(?:\.(?:\d+|\*))?[hlL]?[diouxXeEfFgGcrsa%]")


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def identity(kind: str, context: str | None, source: str) -> str:
    return digest(json.dumps([kind, context, source], ensure_ascii=False))


def placeholders(text: str) -> Counter[str]:
    result: Counter[str] = Counter()
    for _, name, spec, conversion in Formatter().parse(text):
        if name is not None:
            result[f"{{{name}!{conversion or ''}:{spec}}}"] += 1
            if spec:
                result.update(placeholders(spec))
    result.update(match.group() for match in _PERCENT.finditer(text) if match.group() != "%%")
    return result


def format_error(source: str, translated: str) -> str:
    try:
        return "Placeholder mismatch" if translated and placeholders(source) != placeholders(translated) else ""
    except ValueError:
        return "Invalid format string"


@dataclass(frozen=True)
class Location:
    path: str
    line: int = 0
    label: str = ""
    route: str = ""
    field: str = ""


@dataclass(frozen=True)
class Entry:
    id: str
    source: str
    context: str | None
    translations: dict[str, str]
    locations: tuple[Location, ...] = ()
    kind: str = "ui"
    module: str = "Other"
    referenced: bool = False

    def base(self, locale: str) -> str:
        return self.source if locale == "en_US" else self.translations.get(locale, "")

    def fingerprint(self, locale: str) -> str:
        return digest(json.dumps([self.id, self.source, self.base(locale)], ensure_ascii=False))


@dataclass
class Draft:
    source: str
    base: str
    translation: str
    fingerprint: str
    reviewed: bool = False
    note: str = ""


@dataclass
class Catalog:
    entries: tuple[Entry, ...]
    source_commit: str = ""
    fingerprint: str = ""
    by_id: dict[str, Entry] = field(init=False)
    legacy_ids: dict[str, Entry] = field(init=False)

    def __post_init__(self) -> None:
        self.by_id = {entry.id: entry for entry in self.entries}
        if len(self.by_id) != len(self.entries):
            raise ValueError("Duplicate catalog identity")
        self.legacy_ids = {identity("ui", entry.context, old): entry
                           for entry in self.entries if entry.kind == "ui"
                           for old, new in SOURCE_RENAMES.items() if entry.source == new}

    @classmethod
    def load(cls, path: Path) -> Catalog:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["format_version"] != 1:
            raise ValueError("Unsupported catalog version")
        entries = tuple(Entry(**{**row, "locations": tuple(Location(**loc) for loc in row["locations"])})
                        for row in data["entries"])
        return cls(entries, data["source_commit"], data["fingerprint"])

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(dict(format_version=1, source_commit=self.source_commit,
                                       fingerprint=self.fingerprint,
                                       entries=[asdict(entry) for entry in self.entries]),
                                   ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def status(entry: Entry, locale: str, draft: Draft | None) -> str:
    if locale == "en_US":
        return "source"
    if draft and draft.fingerprint != entry.fingerprint(locale):
        return "stale"
    translated = draft.translation if draft else entry.base(locale)
    if not translated:
        return "missing"
    if format_error(entry.source, translated):
        return "error"
    return "reviewed" if draft and draft.reviewed else "review"
