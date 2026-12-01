"""AgentService 持有的记忆门面: 两层存储 + 工作区说明 → 每 run 一条系统消息。

工作线程只读: 用户级读文件 (mtime 缓存), 项目级读进程缓存, 工作区说明读
``AGENTS.md``。项目级写入必须在主线程, 由注入的 ``project_writer`` 完成;
``write_project`` 供工作线程经 MainThreadRunner 调用, ``write_project_now``
供已在主线程的 UI 直接调用。本模块不依赖 bpy。
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from .context import DEFAULT_MAX_PROMPT_CHARS, WorkspaceNotesReader, render_memory_prompt
from .models import SCOPE_PROJECT, SCOPE_USER, MemoryDataError, MemoryEntry
from .store import ProjectMemoryCache, UserMemoryStore, merge_entries, project_cache
from ..tools.main_thread import STATUS_DONE, Dispatcher, MainThreadRunner

if TYPE_CHECKING:
    from ..config import AgentConfig

ProjectWriter = Callable[[Sequence[MemoryEntry]], tuple[MemoryEntry, ...]]
WorkspaceRootResolver = Callable[[object], str]

USER_MEMORY_FILENAME = "memory.json"
_PROJECT_WRITE_TIMEOUT_SECONDS = 15.0


class AgentMemory:
    """记忆读写的统一入口; 构造参数全部可注入, 便于无 Blender 测试。"""

    def __init__(
        self,
        config: AgentConfig,
        *,
        workspace_root_for: WorkspaceRootResolver,
        project_writer: ProjectWriter | None = None,
        user_store: UserMemoryStore | None = None,
        cache: ProjectMemoryCache | None = None,
        dispatcher: Dispatcher | None = None,
    ) -> None:
        self._config = config
        self._workspace_root_for = workspace_root_for
        self._project_writer = project_writer
        self.user_store = user_store or UserMemoryStore(config.data_dir / USER_MEMORY_FILENAME)
        self.project_cache = cache or project_cache
        self._notes = WorkspaceNotesReader()
        self._runner = MainThreadRunner(dispatcher)

    # ------------------------------------------------------------------ 配置
    def enabled(self) -> bool:
        return bool(self._config.memory_settings()["enabled"])

    def max_prompt_chars(self) -> int:
        value = self._config.memory_settings()["max_prompt_chars"]
        return int(value) if isinstance(value, int) and value > 0 else DEFAULT_MAX_PROMPT_CHARS

    def project_writable(self) -> bool:
        """项目级记忆能否写回 (.blend 写入需要 Blender 主线程 writer)。"""
        return self._project_writer is not None

    # ------------------------------------------------------------------ 读取
    def entries(self, scope: str) -> tuple[MemoryEntry, ...]:
        if scope == SCOPE_USER:
            return self.user_store.load()
        if scope == SCOPE_PROJECT:
            return self.project_cache.snapshot()
        raise MemoryDataError(f"unknown memory scope: {scope}")

    def system_prompt(self, session: object) -> str:
        """本 run 注入的系统消息; 关闭记忆时为空串。"""
        if not self.enabled():
            return ""
        notes = self._notes.read(self._workspace_root_for(session))
        return render_memory_prompt(
            self.user_store.load(),
            self.project_cache.snapshot(),
            notes,
            max_chars=self.max_prompt_chars(),
        )

    # ------------------------------------------------------------------ 写入
    def add(
        self,
        entries: Sequence[MemoryEntry],
        cancel: threading.Event,
        *,
        timeout: float = _PROJECT_WRITE_TIMEOUT_SECONDS,
    ) -> tuple[MemoryEntry, ...]:
        """工作线程调用: 按 scope 分发写入, 返回实际新增的条目 (重复内容被跳过)。"""
        user_added = tuple(entry for entry in entries if entry.scope == SCOPE_USER)
        project_added = tuple(entry for entry in entries if entry.scope == SCOPE_PROJECT)
        saved: list[MemoryEntry] = []
        if user_added:
            before = {entry.id for entry in self.user_store.load()}
            after = self.user_store.add(user_added)
            saved.extend(entry for entry in after if entry.id not in before)
        if project_added:
            before = {entry.id for entry in self.project_cache.snapshot()}
            merged = merge_entries(self.project_cache.snapshot(), project_added)
            after = self.write_project(merged, cancel, timeout=timeout)
            saved.extend(entry for entry in after if entry.id not in before)
        return tuple(saved)

    def write_project(
        self,
        entries: Sequence[MemoryEntry],
        cancel: threading.Event,
        *,
        timeout: float = _PROJECT_WRITE_TIMEOUT_SECONDS,
    ) -> tuple[MemoryEntry, ...]:
        """工作线程调用: 把项目记忆整体写回 .blend (主线程执行)。"""
        writer = self._require_writer()
        status, payload = self._runner.run(lambda: writer(entries), cancel, timeout)
        if status != STATUS_DONE:
            raise MemoryDataError(
                f"project memory could not be written ({status}): {payload or 'the Blender main thread did not respond'}"
            )
        if not isinstance(payload, tuple):
            raise MemoryDataError("project memory writer returned an unexpected result")
        self.project_cache.replace(payload)
        return payload

    def write_project_now(self, entries: Sequence[MemoryEntry]) -> tuple[MemoryEntry, ...]:
        """主线程 (UI) 调用: 直接写回。"""
        written = self._require_writer()(entries)
        self.project_cache.replace(written)
        return written

    def remove_now(self, scope: str, entry_id: str) -> bool:
        """主线程 (UI) 调用: 删除一条; 不存在返回 False。"""
        if scope == SCOPE_USER:
            return self.user_store.remove(entry_id)
        if scope == SCOPE_PROJECT:
            current = self.project_cache.snapshot()
            remaining = tuple(entry for entry in current if entry.id != entry_id)
            if len(remaining) == len(current):
                return False
            self.write_project_now(remaining)
            return True
        raise MemoryDataError(f"unknown memory scope: {scope}")

    def _require_writer(self) -> ProjectWriter:
        if self._project_writer is None:
            raise MemoryDataError("project memory is unavailable outside Blender")
        return self._project_writer


__all__ = [
    "USER_MEMORY_FILENAME",
    "AgentMemory",
    "ProjectWriter",
    "WorkspaceRootResolver",
]
