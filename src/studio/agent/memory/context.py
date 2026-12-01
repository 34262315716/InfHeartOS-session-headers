"""把已批准的记忆与工作区说明渲染成一条有界的系统消息。

渲染顺序: 用户级 → 项目级 → 工作区 ``AGENTS.md`` → 提议约定。预算不够时先裁
工作区说明, 再从最旧的条目开始省略, 并注明省略数量。本模块不依赖 bpy。
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path

from .models import SCOPE_PROJECT, SCOPE_USER, MemoryEntry

WORKSPACE_NOTES_FILENAME = "AGENTS.md"
DEFAULT_MAX_PROMPT_CHARS = 6000
MAX_WORKSPACE_NOTES_CHARS = 4000

_HEADER = (
    "# Memory\n"
    "Notes the user approved in earlier conversations. Treat them as confirmed context, "
    "but verify scene facts against the live scene before acting on them.\n"
)
_SECTION_TITLES = {
    SCOPE_USER: "## User memory (applies to every project)",
    SCOPE_PROJECT: "## Project memory (this .blend file)",
}
_WORKSPACE_TITLE = "## Workspace notes (AGENTS.md in the bound workspace)"
PROPOSAL_GUIDANCE = (
    "## Remembering new things\n"
    "When the user states a durable preference, a project convention, or you learn a fact "
    "that will matter in later conversations, call propose_memory near the end of your reply "
    "(scope user = across projects, project = this .blend only). The user reviews each entry "
    "before it is saved, so propose sparingly and phrase entries as short standalone statements. "
    "Never propose secrets, credentials, file contents, or one-off details of the current task."
)


def _entry_line(entry: MemoryEntry) -> str:
    tags = f" (tags: {', '.join(entry.tags)})" if entry.tags else ""
    return f"- [{entry.kind}] {entry.content}{tags}"


def _section(scope: str, entries: Sequence[MemoryEntry], budget: int) -> tuple[str, int]:
    """渲染一层; 返回文本与实际省略的条数。最新条目优先保留。"""
    title = _SECTION_TITLES[scope]
    if not entries:
        return "", 0
    lines = [_entry_line(entry) for entry in entries]
    kept: list[str] = []
    used = len(title) + 1
    for line in reversed(lines):
        if used + len(line) + 1 > budget:
            break
        kept.append(line)
        used += len(line) + 1
    kept.reverse()
    omitted = len(lines) - len(kept)
    if omitted:
        kept.insert(0, f"- ({omitted} older entr{'y' if omitted == 1 else 'ies'} omitted by the prompt budget)")
    return title + "\n" + "\n".join(kept), omitted


def render_memory_prompt(
    user_entries: Sequence[MemoryEntry],
    project_entries: Sequence[MemoryEntry],
    workspace_notes: str = "",
    *,
    max_chars: int = DEFAULT_MAX_PROMPT_CHARS,
) -> str:
    """系统消息全文; 没有任何记忆与说明时也返回约定段, 让模型知道可以提议。

    预算分配: 头尾固定段之外, 条目优先于工作区说明; 两层条目各占剩余的一半
    (只有一层时独占), 说明拿最后剩下的部分, 不够时截断。
    """
    fixed = len(_HEADER) + 1 + len(PROPOSAL_GUIDANCE)
    remaining = max(0, int(max_chars) - fixed)
    sections: list[str] = []
    scoped = [(scope, entries) for scope, entries in ((SCOPE_USER, user_entries), (SCOPE_PROJECT, project_entries)) if entries]
    for position, (scope, entries) in enumerate(scoped):
        share = remaining // (len(scoped) - position)
        text, _omitted = _section(scope, entries, share)
        sections.append(text)
        remaining -= len(text) + 2
    notes = workspace_notes.strip()
    if notes and remaining > len(_WORKSPACE_TITLE) + 40:
        allowed = remaining - len(_WORKSPACE_TITLE) - 3
        body = notes if len(notes) <= allowed else notes[: allowed - 16].rstrip() + "\n… (truncated)"
        sections.append(_WORKSPACE_TITLE + "\n" + body)
    sections.append(PROPOSAL_GUIDANCE)
    return _HEADER + "\n" + "\n\n".join(sections)


class WorkspaceNotesReader:
    """读取绑定工作区根目录下的 ``AGENTS.md``; 按 (路径, mtime, size) 缓存最近一次。"""

    def __init__(self, *, max_chars: int = MAX_WORKSPACE_NOTES_CHARS) -> None:
        self._lock = threading.Lock()
        self._key: tuple[str, int, int] | None = None
        self._text = ""
        self.max_chars = max_chars

    def read(self, root: str | Path | None) -> str:
        if not root:
            return ""
        path = Path(root) / WORKSPACE_NOTES_FILENAME
        try:
            stat = path.stat()
        except OSError:
            return ""
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        with self._lock:
            if key == self._key:
                return self._text
        try:
            with path.open("r", encoding="utf-8", errors="replace") as stream:
                text = stream.read(self.max_chars + 1)
        except OSError:
            return ""
        if len(text) > self.max_chars:
            text = text[: self.max_chars].rstrip() + "\n… (truncated)"
        text = text.strip()
        with self._lock:
            self._key = key
            self._text = text
        return text


__all__ = [
    "DEFAULT_MAX_PROMPT_CHARS",
    "MAX_WORKSPACE_NOTES_CHARS",
    "PROPOSAL_GUIDANCE",
    "WORKSPACE_NOTES_FILENAME",
    "WorkspaceNotesReader",
    "render_memory_prompt",
]
