"""已批准的 Agent 记忆条目与模型提议的规范化。

两层记忆共用一种条目: ``scope`` 区分用户级 (跨项目) 与项目级 (随 .blend 保存)。
只有用户在审批卡片里勾选过的条目才会落盘, 因此条目本身不带"待批准"状态;
候选只活在审批票据里。字段名与 ``roles/models.MemoryItem`` 对齐, 但不绑定角色。

本模块不依赖 bpy。
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TypeAlias

SCOPE_USER = "user"
SCOPE_PROJECT = "project"
SCOPES: tuple[str, ...] = (SCOPE_USER, SCOPE_PROJECT)

KIND_PREFERENCE = "preference"
KIND_FACT = "fact"
KIND_WORKFLOW = "workflow"
KINDS: tuple[str, ...] = (KIND_PREFERENCE, KIND_FACT, KIND_WORKFLOW)

MAX_CONTENT_CHARS = 400
MAX_TAGS = 6
MAX_TAG_CHARS = 32
MAX_PROPOSALS = 8
MAX_REASON_CHARS = 300
SCHEMA_VERSION = 1

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]


class MemoryDataError(ValueError):
    """条目或提议不成立 (面向模型的说明文案)。"""


def _text(value: object) -> str:
    return " ".join(str(value or "").split())


def _tags(value: object, *, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise MemoryDataError(f"{where}.tags must be a list of short strings")
    result: list[str] = []
    for item in value:
        tag = _text(item).lower()
        if not tag:
            continue
        if len(tag) > MAX_TAG_CHARS:
            raise MemoryDataError(f"{where}.tags entries must be at most {MAX_TAG_CHARS} characters")
        if tag not in result:
            result.append(tag)
    if len(result) > MAX_TAGS:
        raise MemoryDataError(f"{where}.tags must contain at most {MAX_TAGS} tags")
    return tuple(result)


def _confidence(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.5
    return max(0.0, min(1.0, float(value)))


def content_key(content: str) -> str:
    """去重键: 折叠大小写与空白后的内容。"""
    return _text(content).casefold()


@dataclass(frozen=True)
class MemoryEntry:
    """一条已批准的记忆。``source`` 是提出它的会话 id (可为空)。"""

    id: str
    scope: str
    content: str
    kind: str = KIND_FACT
    tags: tuple[str, ...] = ()
    source: str = ""
    confidence: float = 0.5
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        identifier = _text(self.id)
        if not identifier:
            raise MemoryDataError("memory id cannot be empty")
        object.__setattr__(self, "id", identifier)
        if self.scope not in SCOPES:
            raise MemoryDataError(f"memory scope must be one of: {', '.join(SCOPES)}")
        content = _text(self.content)
        if not content:
            raise MemoryDataError("memory content cannot be empty")
        if len(content) > MAX_CONTENT_CHARS:
            raise MemoryDataError(f"memory content must be at most {MAX_CONTENT_CHARS} characters")
        object.__setattr__(self, "content", content)
        kind = _text(self.kind).lower() or KIND_FACT
        if kind not in KINDS:
            raise MemoryDataError(f"memory kind must be one of: {', '.join(KINDS)}")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "tags", _tags(self.tags, where="entry"))
        object.__setattr__(self, "source", _text(self.source))
        object.__setattr__(self, "confidence", _confidence(self.confidence))
        object.__setattr__(self, "created_at", float(self.created_at))

    @property
    def key(self) -> str:
        return content_key(self.content)

    def to_dict(self) -> JsonObject:
        return {
            "id": self.id,
            "scope": self.scope,
            "kind": self.kind,
            "content": self.content,
            "tags": list(self.tags),
            "source": self.source,
            "confidence": self.confidence,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, JsonValue]) -> "MemoryEntry":
        created = value.get("created_at")
        return cls(
            id=str(value.get("id") or ""),
            scope=str(value.get("scope") or ""),
            content=str(value.get("content") or ""),
            kind=str(value.get("kind") or KIND_FACT),
            tags=_tags(value.get("tags"), where="entry"),
            source=str(value.get("source") or ""),
            confidence=_confidence(value.get("confidence")),
            created_at=float(created) if isinstance(created, (int, float)) and not isinstance(created, bool) else time.time(),
        )


def new_entry_id() -> str:
    return f"mem-{uuid.uuid4().hex[:12]}"


def normalize_proposals(raw: JsonValue, *, source: str = "") -> tuple[MemoryEntry, ...]:
    """校验模型提交的候选列表; 每条得到新 id, 同一批内按内容去重。"""
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_PROPOSALS:
        raise MemoryDataError(f"entries must contain 1 to {MAX_PROPOSALS} items")
    entries: list[MemoryEntry] = []
    seen: set[tuple[str, str]] = set()
    for position, item in enumerate(raw):
        where = f"entries[{position}]"
        if not isinstance(item, dict):
            raise MemoryDataError(f"{where} must be an object")
        unknown = sorted(str(key) for key in item if key not in {"scope", "content", "kind", "tags"})
        if unknown:
            raise MemoryDataError(f"{where} has unsupported field(s): {', '.join(unknown)}")
        scope = item.get("scope")
        if not isinstance(scope, str) or scope not in SCOPES:
            raise MemoryDataError(f"{where}.scope must be one of: {', '.join(SCOPES)}")
        content = item.get("content")
        if not isinstance(content, str) or not _text(content):
            raise MemoryDataError(f"{where}.content must be a non-empty string")
        if len(_text(content)) > MAX_CONTENT_CHARS:
            raise MemoryDataError(f"{where}.content must be at most {MAX_CONTENT_CHARS} characters")
        kind = item.get("kind", KIND_FACT)
        if not isinstance(kind, str) or (_text(kind).lower() or KIND_FACT) not in KINDS:
            raise MemoryDataError(f"{where}.kind must be one of: {', '.join(KINDS)}")
        entry = MemoryEntry(
            id=new_entry_id(),
            scope=scope,
            content=content,
            kind=kind,
            tags=_tags(item.get("tags"), where=where),
            source=source,
        )
        duplicate = (entry.scope, entry.key)
        if duplicate in seen:
            continue
        seen.add(duplicate)
        entries.append(entry)
    return tuple(entries)


__all__ = [
    "KINDS",
    "KIND_FACT",
    "KIND_PREFERENCE",
    "KIND_WORKFLOW",
    "MAX_CONTENT_CHARS",
    "MAX_PROPOSALS",
    "MAX_REASON_CHARS",
    "MAX_TAGS",
    "SCHEMA_VERSION",
    "SCOPES",
    "SCOPE_PROJECT",
    "SCOPE_USER",
    "JsonObject",
    "JsonValue",
    "MemoryDataError",
    "MemoryEntry",
    "content_key",
    "new_entry_id",
    "normalize_proposals",
]
