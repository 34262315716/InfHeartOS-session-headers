"""项目级记忆在 .blend 里的存放: 带标记的 Text datablock (主线程专用)。

做法同 ``spaces/store.py``: 按自定义属性 ``TEXT_MARKER`` 而非名字解析, 同名用户
文本不受影响; ``use_fake_user`` 保证没有引用也随文件保存。每次成功读写都刷新
``store.project_cache``, 工作线程只读那份快照。
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import bpy

from .models import SCHEMA_VERSION, SCOPE_PROJECT, MemoryDataError, MemoryEntry
from .store import decode_entries, encode_entries, project_cache

TEXT_NAME = ".InfHeartOS.AgentMemory"
TEXT_MARKER = "infheartos_agent_memory"


def _text(*, create: bool) -> bpy.types.Text | None:
    candidates = [text for text in bpy.data.texts if TEXT_MARKER in text and text.library is None]
    if len(candidates) > 1:
        raise MemoryDataError("Multiple Agent memory records were found in this file")
    if candidates:
        if candidates[0][TEXT_MARKER] != SCHEMA_VERSION:
            raise MemoryDataError("This Agent memory format is not supported")
        return candidates[0]
    if not create:
        return None
    text = bpy.data.texts.new(TEXT_NAME)
    text[TEXT_MARKER] = SCHEMA_VERSION
    text.use_fake_user = True
    return text


def read_project_memory() -> tuple[MemoryEntry, ...]:
    """主线程调用: 读取当前文件的项目记忆并刷新缓存; 没有记录时为空。"""
    text = _text(create=False)
    entries: tuple[MemoryEntry, ...] = ()
    if text is not None:
        raw = text.as_string()
        if raw:
            entries = decode_entries(json.loads(raw), scope=SCOPE_PROJECT)
    project_cache.replace(entries)
    return entries


def write_project_memory(entries: Sequence[MemoryEntry]) -> tuple[MemoryEntry, ...]:
    """主线程调用: 整体写回并刷新缓存。空列表也写 (保留记录, 让删除可保存)。"""
    for entry in entries:
        if entry.scope != SCOPE_PROJECT:
            raise MemoryDataError("project memory only stores project-scoped entries")
    text = _text(create=True)
    assert text is not None
    raw = encode_entries(entries)
    if text.as_string() != raw:
        text.clear()
        text.write(raw)
    text.use_fake_user = True
    snapshot = tuple(entries)
    project_cache.replace(snapshot)
    return snapshot


def refresh_project_memory_cache() -> None:
    """文件加载 / 撤销后刷新缓存; 记录损坏时缓存清空而不抛错 (读侧稍后会再报)。"""
    try:
        read_project_memory()
    except (MemoryDataError, ValueError, AttributeError, RuntimeError):
        project_cache.clear()


__all__ = [
    "TEXT_MARKER",
    "TEXT_NAME",
    "read_project_memory",
    "refresh_project_memory_cache",
    "write_project_memory",
]
