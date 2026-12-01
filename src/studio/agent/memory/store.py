"""记忆的两个存放处: 用户级 JSON 文件, 项目级进程内缓存。

- ``UserMemoryStore``: ``<data_dir>/memory.json``; 读按 mtime 缓存, 写 ``.tmp`` +
  ``os.replace`` (与 sessions/store.py 一致)。任何线程可用。
- ``ProjectMemoryCache``: 当前 .blend 里项目记忆的线程安全快照。真正的存放处是
  blend 内的 Text datablock (见 blend_store.py, 只能在主线程读写); 工作线程构建
  系统提示时只读这份缓存, 缓存由文件加载 / 撤销 / 写入后的主线程代码刷新。

本模块不依赖 bpy。
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path

from .models import SCHEMA_VERSION, SCOPES, JsonValue, MemoryDataError, MemoryEntry

MAX_ENTRIES_PER_SCOPE = 200


def decode_entries(raw: JsonValue, *, scope: str) -> tuple[MemoryEntry, ...]:
    """把文档 JSON 解成条目; 版本不符或结构错误抛 MemoryDataError, 单条坏数据跳过。"""
    if scope not in SCOPES:
        raise MemoryDataError(f"unknown memory scope: {scope}")
    if not isinstance(raw, dict):
        raise MemoryDataError("memory document must be an object")
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise MemoryDataError("This memory format is not supported")
    items = raw.get("entries")
    if not isinstance(items, list):
        raise MemoryDataError("memory entries must be a list")
    entries: list[MemoryEntry] = []
    seen_ids: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            entry = MemoryEntry.from_dict(item)
        except MemoryDataError:
            continue
        if entry.scope != scope or entry.id in seen_ids:
            continue
        seen_ids.add(entry.id)
        entries.append(entry)
    return tuple(entries)


def encode_entries(entries: Iterable[MemoryEntry]) -> str:
    document = {"schema_version": SCHEMA_VERSION, "entries": [entry.to_dict() for entry in entries]}
    return json.dumps(document, ensure_ascii=False, separators=(",", ":"))


def merge_entries(existing: Sequence[MemoryEntry], added: Iterable[MemoryEntry]) -> tuple[MemoryEntry, ...]:
    """追加新条目, 跳过内容重复者; 超出每层上限抛错 (由调用方转成面向模型的文案)。"""
    result = list(existing)
    keys = {entry.key for entry in result}
    for entry in added:
        if entry.key in keys:
            continue
        keys.add(entry.key)
        result.append(entry)
    if len(result) > MAX_ENTRIES_PER_SCOPE:
        raise MemoryDataError(
            f"memory holds at most {MAX_ENTRIES_PER_SCOPE} entries per scope; remove some before adding more"
        )
    return tuple(result)


class UserMemoryStore:
    """用户级记忆文件。``load`` 在文件未变时返回缓存元组。"""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._cached: tuple[MemoryEntry, ...] = ()
        self._cached_stamp: tuple[int, int] | None = None
        self.load_error = ""

    def _stamp(self) -> tuple[int, int] | None:
        try:
            stat = self.path.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def load(self) -> tuple[MemoryEntry, ...]:
        with self._lock:
            stamp = self._stamp()
            if stamp == self._cached_stamp:
                return self._cached
            entries: tuple[MemoryEntry, ...] = ()
            error = ""
            if stamp is not None:
                try:
                    entries = decode_entries(json.loads(self.path.read_text(encoding="utf-8")), scope="user")
                except (OSError, ValueError) as exc:  # MemoryDataError 是 ValueError
                    error = str(exc)
            self._cached = entries
            self._cached_stamp = stamp
            self.load_error = error
            return entries

    def replace(self, entries: Sequence[MemoryEntry]) -> tuple[MemoryEntry, ...]:
        """整体写回; 成功后缓存与磁盘一致。"""
        for entry in entries:
            if entry.scope != "user":
                raise MemoryDataError("user memory only stores user-scoped entries")
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            try:
                tmp.write_text(encode_entries(entries), encoding="utf-8")
                os.replace(tmp, self.path)
            except OSError:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            self._cached = tuple(entries)
            self._cached_stamp = self._stamp()
            self.load_error = ""
            return self._cached

    def add(self, entries: Iterable[MemoryEntry]) -> tuple[MemoryEntry, ...]:
        return self.replace(merge_entries(self.load(), entries))

    def remove(self, entry_id: str) -> bool:
        current = self.load()
        remaining = tuple(entry for entry in current if entry.id != entry_id)
        if len(remaining) == len(current):
            return False
        self.replace(remaining)
        return True


class ProjectMemoryCache:
    """当前 .blend 项目记忆的线程安全快照 (真源在 blend 内, 主线程刷新)。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: tuple[MemoryEntry, ...] = ()

    def replace(self, entries: Iterable[MemoryEntry]) -> None:
        with self._lock:
            self._entries = tuple(entries)

    def clear(self) -> None:
        self.replace(())

    def snapshot(self) -> tuple[MemoryEntry, ...]:
        with self._lock:
            return self._entries


# 进程内唯一的项目记忆快照: blend_store (主线程) 写, AgentMemory (工作线程) 读。
project_cache = ProjectMemoryCache()


__all__ = [
    "MAX_ENTRIES_PER_SCOPE",
    "ProjectMemoryCache",
    "project_cache",
    "UserMemoryStore",
    "decode_entries",
    "encode_entries",
    "merge_entries",
]
