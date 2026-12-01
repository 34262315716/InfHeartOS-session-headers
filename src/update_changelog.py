"""Tolerant reader for release notes.

Each published release carries its own ``releaseNotes``; ``release_blocks``
turns the release feed into version blocks, and ``parse_changelog`` still reads
a cumulative plain-text log. The authoring rules are in
``docs/release-changelog.md``. Parsing is lenient so that entries without
bullets or tags still display line by line.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

_HEADER = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:\s+(\d{4})[./-](\d{1,2})[./-](\d{1,2}))?(?:\s|$)", re.IGNORECASE)
_BULLET = re.compile(r"^[·•\-*]\s*")
_TAG = re.compile(r"^【([^】]{1,12})】[:：]?\s*")
# Release notes are Markdown source; the UI shows plain text, so markup is reduced to its text.
_HTML_TAG = re.compile(r"<[^>]*>")
_MD_HEADING = re.compile(r"^#{1,6}\s+")
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\(\s*([^)\s]*)[^)]*\)")
_MD_EMPHASIS = re.compile(r"\*\*|__|`")


@dataclass(frozen=True)
class ChangelogEntry:
    text: str
    tag: str = ""


@dataclass(frozen=True)
class ChangelogBlock:
    version: tuple[int, int, int] | None
    date: str
    entries: tuple[ChangelogEntry, ...]

    @property
    def label(self) -> str:
        return "v" + ".".join(map(str, self.version)) if self.version is not None else ""


def parse_changelog(text: str) -> tuple[ChangelogBlock, ...]:
    blocks: list[tuple[tuple[int, int, int] | None, str, list[ChangelogEntry]]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        header = _HEADER.match(line)
        if header is not None:
            major, minor, patch, year, month, day = header.groups()
            date = f"{year}-{int(month):02d}-{int(day):02d}" if year else ""
            blocks.append(((int(major), int(minor), int(patch)), date, []))
            continue
        if not blocks:
            blocks.append((None, "", []))
        entry = _entry(line)
        if entry.text or entry.tag:
            blocks[-1][2].append(entry)
    return tuple(ChangelogBlock(version, date, tuple(entries)) for version, date, entries in blocks)


def _entry(line: str) -> ChangelogEntry:
    body = _BULLET.sub("", line, count=1)
    tag = _TAG.match(body)
    return ChangelogEntry(body[tag.end():].strip(), tag.group(1)) if tag else ChangelogEntry(body)


def _link_text(match: re.Match[str]) -> str:
    label, url = match.group(1).strip(), match.group(2)
    # Only a plain https address survives; other schemes keep their label alone.
    return f"{label} {url}".strip() if url.startswith("https://") and url != label else label


def _plain_line(raw: str) -> str:
    line = _HTML_TAG.sub("", raw).strip()
    line = _MD_HEADING.sub("", line)
    line = _MD_LINK.sub(_link_text, line)
    return _MD_EMPHASIS.sub("", line).strip()


def release_entries(notes: str) -> tuple[ChangelogEntry, ...]:
    """One release's Markdown notes as plain-text entries, one per non-empty line."""
    entries = (_entry(_plain_line(raw)) for raw in notes.splitlines())
    return tuple(entry for entry in entries if entry.text or entry.tag)


def local_date(published: str) -> str:
    """``2026-10-28T08:00:00.000Z`` → the local calendar date ``2026-10-28``; unreadable stamps give ``""``."""
    try:
        moment = datetime.fromisoformat(published.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return ""
    return (moment.astimezone() if moment.tzinfo is not None else moment).strftime("%Y-%m-%d")


def release_blocks(releases: list[dict]) -> tuple[ChangelogBlock, ...]:
    """Blocks for validated releases, in feed order (newest first)."""
    return tuple(ChangelogBlock(tuple(int(part) for part in release["version"].split(".")),
                                local_date(release.get("publishedTime") or ""),
                                release_entries(release.get("releaseNotes") or ""))
                 for release in releases)


def changelog_text(blocks: tuple[ChangelogBlock, ...]) -> str:
    """Cumulative plain text for the native preferences panel, in the authored log layout."""
    parts = []
    for block in blocks:
        header = " ".join(part for part in (block.label, block.date.replace("-", ".")) if part)
        lines = [f"· 【{entry.tag}】{entry.text}" if entry.tag else f"· {entry.text}" for entry in block.entries]
        parts.append("\n".join(([header] if header else []) + lines))
    return "\n\n".join(parts)


def blocks_after(blocks: tuple[ChangelogBlock, ...], installed: tuple[int, ...]) -> tuple[ChangelogBlock, ...]:
    """Keep versions newer than the installation; an untitled log is always shown."""
    return tuple(block for block in blocks if block.version is None or block.version > tuple(installed))


def release_date(blocks: tuple[ChangelogBlock, ...], version: tuple[int, ...]) -> str:
    return next((block.date for block in blocks if block.version == tuple(version)), "")
