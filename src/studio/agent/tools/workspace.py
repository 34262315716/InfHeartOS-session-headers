"""Agent 工作区基座(契约 v1): 路径边界、忽略规则、读取状态与会话绑定。

设计意图: 为并行开发的编码类工具 Provider(文件读写、shell、Blender 闭环等)
提供统一的工作区抽象。本模块是共享契约 v1 中 WorkspaceLike 结构协议的权威
出处与权威实现; 各 Provider 以依赖注入方式消费 WorkspaceContext, 集成阶段
其他模块应改为从本模块 import WorkspaceLike。

- 路径解析: resolve() 统一规范化; 相对路径基于 root, 绝对路径必须位于 root
  内。"../" 逃逸与符号链接逃逸一律拒绝, 抛出的 WorkspaceBoundaryError 文案
  同时包含越界路径与 root, 可直接作为工具错误文案返回给模型。目标文件允许
  不存在(写新文件场景): 沿已存在的父链解析符号链接与 ".." 后再判界。
- 展示路径: display() 返回相对 root 的 POSIX 风格路径; 万一位于 root 外则
  回退为绝对路径字符串。
- 忽略规则: is_ignored() = 内置垃圾名单(.git、__pycache__、.DS_Store、
  node_modules、*.pyc) + 简化 .gitignore 解析(仅 root 下单个 .gitignore),
  支持三类规则: "目录/"、"*.ext" 通配、路径前缀。与 git 原生语义的差异
  (有意简化): 不支持 "!" 否定规则(静默跳过); 无斜杠规则对任意层级的路径
  组件匹配且不校验文件/目录类型; 含斜杠规则忽略行首 "/", 按相对 root 的
  路径前缀(或整路径 fnmatch, 其中 "*" 可跨 "/")匹配; 读取或解析失败静默
  忽略; 规则按 .gitignore 的 mtime 自动重载。root 之外的路径不属于工作区,
  一律视为已忽略。
- 读取状态: record_read() 登记"本会话已读"及当时的 mtime_ns; read_state()
  返回 "unread"(未登记) | "fresh"(mtime 未变) | "stale"(mtime 变化或文件
  已消失), 供编辑类工具实施"先读后写、过期需重读"策略。
- 会话绑定注册表: 模块级 bind_workspace / unbind_workspace /
  workspace_for_session, 进程内存态(持久化属后续集成范围)。

线程安全: 读取状态与 .gitignore 规则缓存由实例锁保护, 注册表由模块级锁
保护。仅依赖标准库, 绝不导入 bpy; 目标 Python >= 3.11。
"""

from __future__ import annotations

import fnmatch
import os
import threading
import typing
from pathlib import Path

_BUILTIN_IGNORED_NAMES = frozenset(
    {".git", "__pycache__", ".DS_Store", "node_modules"}
)
_BUILTIN_IGNORED_PATTERNS = ("*.pyc",)

# .gitignore 缓存的初始哨兵: 与任何 stat 结果(int | None)都不相等, 保证首次加载。
_GITIGNORE_UNLOADED = object()


@typing.runtime_checkable
class WorkspaceLike(typing.Protocol):
    """工作区结构协议(契约 v1 权威定义)。

    仅约束结构: 任何具备同形属性与方法的对象均可注入工具 Provider,
    权威实现见 WorkspaceContext。
    """

    root: Path

    def resolve(self, path: str) -> Path:
        """解析路径; 越界抛 WorkspaceBoundaryError。"""

    def display(self, path: Path) -> str:
        """返回相对 root 的 POSIX 风格展示路径。"""

    def permission_resource(self, path: Path) -> str:
        """返回带工作区根的稳定权限资源标识。"""

    def is_ignored(self, path: Path) -> bool:
        """路径是否命中忽略规则。"""

    def record_read(self, path: Path) -> None:
        """登记"本会话已读"。"""

    def read_state(self, path: Path) -> str:
        """返回 "unread" | "fresh" | "stale"。"""


class WorkspaceBoundaryError(ValueError):
    """请求路径位于工作区 root 之外。

    文案同时包含越界路径与 root, 可直接作为工具错误文案返回给模型。
    """

    def __init__(
        self, path: object, root: Path, resolved: Path | None = None
    ) -> None:
        detail = f" (resolved to: {resolved})" if resolved is not None else ""
        super().__init__(
            f"Path is outside the workspace: {path}{detail}; "
            f"workspace root: {root}"
        )
        self.path = str(path)
        self.root = root
        self.resolved = resolved


class WorkspaceContext:
    """工作区上下文: WorkspaceLike(契约 v1)的权威实现。"""

    def __init__(self, root: Path | str) -> None:
        candidate = Path(root).expanduser()
        try:
            resolved = candidate.resolve()
        except OSError as exc:
            raise ValueError(f"Workspace root cannot be resolved: {root}") from exc
        if not resolved.is_dir():
            raise ValueError(
                f"Workspace root must be an existing directory: {resolved}"
            )
        self.root: Path = resolved
        self._lock = threading.Lock()
        self._read_mtimes: dict[Path, int | None] = {}
        self._gitignore_stamp: object = _GITIGNORE_UNLOADED
        self._gitignore_rules: tuple[tuple[str, str], ...] = ()

    # ------------------------------------------------------------------
    # 路径解析与展示
    def resolve(self, path: str | os.PathLike[str]) -> Path:
        """解析工具传入的路径并强制工作区边界。

        相对路径基于 root; 绝对路径原样规范化。统一 expanduser + 非严格
        resolve(沿已存在的父链解析符号链接并折叠 ".."), 因此目标文件允许
        不存在(写新文件场景)。结果不在 root 内时抛 WorkspaceBoundaryError。
        """
        raw = Path(os.fspath(path)).expanduser()
        candidate = raw if raw.is_absolute() else self.root / raw
        try:
            resolved = candidate.resolve()
        except OSError as exc:  # 极端场景(系统级解析失败), 保守按越界拒绝
            raise WorkspaceBoundaryError(path, self.root) from exc
        if not resolved.is_relative_to(self.root):
            raise WorkspaceBoundaryError(path, self.root, resolved)
        return resolved

    def display(self, path: Path | str) -> str:
        """返回相对 root 的 POSIX 风格展示路径; 位于 root 外则回退绝对路径。"""
        normalized = self._normalize(path)
        if normalized.is_relative_to(self.root):
            return normalized.relative_to(self.root).as_posix()
        return str(normalized)

    def permission_resource(self, path: Path | str) -> str:
        """返回带规范化 root 的权限资源, 避免不同项目共享同名规则。"""

        root = self.root.as_posix()
        return f"workspace:{root}::{self.display(path)}"

    def _normalize(self, path: Path | str) -> Path:
        """宽容规范化(不判界): 相对路径基于 root, 尽力解析符号链接与 ".."。"""
        raw = Path(os.fspath(path)).expanduser()
        candidate = raw if raw.is_absolute() else self.root / raw
        try:
            return candidate.resolve()
        except OSError:
            return Path(os.path.normpath(candidate))

    # ------------------------------------------------------------------
    # 忽略规则
    def is_ignored(self, path: Path | str) -> bool:
        """路径是否命中内置垃圾名单或 root 下 .gitignore 的简化规则。

        root 之外的路径不属于工作区, 一律返回 True; root 本身返回 False。
        """
        normalized = self._normalize(path)
        if not normalized.is_relative_to(self.root):
            return True
        relative = normalized.relative_to(self.root)
        parts = relative.parts
        if not parts:
            return False
        for name in parts:
            if name in _BUILTIN_IGNORED_NAMES:
                return True
            if any(
                fnmatch.fnmatchcase(name, pattern)
                for pattern in _BUILTIN_IGNORED_PATTERNS
            ):
                return True
        rel_posix = relative.as_posix()
        return any(
            self._rule_matches(kind, value, rel_posix, parts)
            for kind, value in self._current_gitignore_rules()
        )

    def _current_gitignore_rules(self) -> tuple[tuple[str, str], ...]:
        """按 mtime 缓存加载 root/.gitignore 规则; 读取或解析失败静默忽略。"""
        gitignore = self.root / ".gitignore"
        stamp: int | None = self._stat_mtime_ns(gitignore)
        with self._lock:
            if stamp == self._gitignore_stamp:
                return self._gitignore_rules
        if stamp is None:
            rules: tuple[tuple[str, str], ...] = ()
        else:
            try:
                text = gitignore.read_text(encoding="utf-8", errors="replace")
                rules = self._parse_gitignore(text)
            except Exception:  # 契约要求: 解析失败静默忽略
                rules = ()
        with self._lock:
            self._gitignore_stamp = stamp
            self._gitignore_rules = rules
        return rules

    @staticmethod
    def _parse_gitignore(text: str) -> tuple[tuple[str, str], ...]:
        """把 .gitignore 文本解析为 (kind, value) 规则序列。

        kind: "name" 任意层级组件精确匹配; "glob" 任意层级组件 fnmatch;
        "prefix" 相对 root 的路径前缀; "glob-path" 整个相对路径 fnmatch。
        """
        rules: list[tuple[str, str]] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue  # 空行、注释跳过; "!" 否定规则不支持, 静默跳过
            # 行首 "/"(锚定)与行尾 "/"(目录规则)在简化语义下并入其余三类。
            value = line.strip("/")
            if not value:
                continue
            has_glob = any(char in value for char in "*?[")
            has_slash = "/" in value
            if has_glob:
                rules.append(("glob-path" if has_slash else "glob", value))
            elif has_slash:
                rules.append(("prefix", value))
            else:
                rules.append(("name", value))
        return tuple(rules)

    @staticmethod
    def _rule_matches(
        kind: str,
        value: str,
        rel_posix: str,
        parts: tuple[str, ...],
    ) -> bool:
        if kind == "name":
            return value in parts
        if kind == "glob":
            return any(fnmatch.fnmatchcase(name, value) for name in parts)
        if kind == "prefix":
            return rel_posix == value or rel_posix.startswith(value + "/")
        if kind == "glob-path":
            return fnmatch.fnmatchcase(rel_posix, value)
        return False

    # ------------------------------------------------------------------
    # "本会话已读"状态跟踪
    def record_read(self, path: Path | str) -> None:
        """登记"本会话已读", 记录当下的 mtime_ns(文件不存在记 None)。"""
        key = self._normalize(path)
        mtime = self._stat_mtime_ns(key)
        with self._lock:
            self._read_mtimes[key] = mtime

    def read_state(self, path: Path | str) -> str:
        """返回 "unread"(未登记) / "fresh"(mtime 未变) / "stale"(已变或已消失)。"""
        key = self._normalize(path)
        with self._lock:
            if key not in self._read_mtimes:
                return "unread"
            recorded = self._read_mtimes[key]
        current = self._stat_mtime_ns(key)
        if current is None:
            return "stale"
        return "fresh" if current == recorded else "stale"

    @staticmethod
    def _stat_mtime_ns(path: Path) -> int | None:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return None


# ----------------------------------------------------------------------
# 会话绑定注册表(进程内存态)
_REGISTRY_LOCK = threading.Lock()
_SESSION_WORKSPACES: dict[str, WorkspaceContext] = {}
# Session 的主键字段是 Session.id(见 sessions/session.py); 保留 session_id 容错。
_SESSION_ID_ATTRS = ("id", "session_id")


def bind_workspace(session_id: str, root: Path | str) -> WorkspaceContext:
    """为会话绑定工作区: 校验 root 并缓存; 重复绑定同一会话时覆盖。"""
    context = WorkspaceContext(root)
    with _REGISTRY_LOCK:
        _SESSION_WORKSPACES[str(session_id)] = context
    return context


def unbind_workspace(session_id: str) -> None:
    """解除会话绑定; 未绑定时为空操作。"""
    with _REGISTRY_LOCK:
        _SESSION_WORKSPACES.pop(str(session_id), None)


def workspace_for_session(session: object) -> WorkspaceContext | None:
    """查询 session 绑定的工作区; session 为 None 或未绑定返回 None。"""
    if session is None:
        return None
    session_id = next(
        (
            value
            for attr in _SESSION_ID_ATTRS
            if (value := getattr(session, attr, None))
        ),
        None,
    )
    if not session_id:
        return None
    with _REGISTRY_LOCK:
        return _SESSION_WORKSPACES.get(str(session_id))


__all__ = [
    "WorkspaceBoundaryError",
    "WorkspaceContext",
    "WorkspaceLike",
    "bind_workspace",
    "unbind_workspace",
    "workspace_for_session",
]
