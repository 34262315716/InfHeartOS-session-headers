"""工作区文件工具 Provider: read / list / write / edit / glob / grep.

给 Agent 提供开发 Blender 插件所需的基础文件能力, 行为对标 Claude Code:

- read_file  带行号分页读取; 读过的文件才允许写/改 (read-before-write 门禁)
- list_directory 浏览目录结构, 可按深度、类型和名称分页过滤
- write_file 新建 / 整文件覆写, 走审批回调, 保留 BOM
- edit_file  基于 edit_engine 容错链的精确替换, 保留 BOM 与行尾风格
- glob_files 文件名 glob 检索 (mtime 降序, 分页)
- grep_files 内容正则检索 (优先 ripgrep 子进程, 无 rg 时纯 Python 回退)

本模块运行在后台工作线程: 禁止调用 bpy; 所有路径经 WorkspaceLike.resolve
约束在工作区内 (越界抛 ValueError 子类, 原样转 is_error 结果); 所有参数
解析失败 / 业务错误一律返回 is_error=True 的 MCPToolResult, 不向上抛异常.

workspace 实例由集成层注入 (workspace_for 回调), 本模块只依赖 typing.Protocol
定义的结构协议, 不 import 并行分支的 workspace 模块.
"""

from __future__ import annotations

import base64
import fnmatch
import json
import os
import re
import shutil
import stat as stat_module
import subprocess
import sys
import threading
import time
import uuid
from bisect import bisect_right
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from ..mcp import MCPToolResult
from .edit_engine import (
    convert_to_line_ending,
    detect_line_ending,
    make_unified_diff,
    replace,
)

__all__ = [
    "ApprovalCallable",
    "FILE_TOOL_NAMES",
    "FileTools",
    "WorkspaceLike",
]

# ---------------------------------------------------------------------------
# 契约类型
# ---------------------------------------------------------------------------

#: 审批回调: (request, cancel, timeout) -> None. 正常返回 = 允许;
#: 拒绝 / 超时由回调 raise RuntimeError(用户可读消息); None = 直接放行.
#: request 至少含 {"action", "title", "detail", "diff"} 四个键.
ApprovalCallable = Callable[[dict, threading.Event, float], None]


class WorkspaceLike(Protocol):
    """并行分支 workspace.py 导出对象需满足的结构协议 (依赖注入)."""

    root: Path

    def resolve(self, path: str) -> Path:
        """解析为工作区内绝对路径; 越界抛 ValueError 子类."""
        ...

    def display(self, path: Path) -> str:
        """转为适合展示给模型/用户的工作区相对路径."""
        ...

    def permission_resource(self, path: Path) -> str:
        """返回带工作区根的稳定权限资源标识."""
        ...

    def is_ignored(self, path: Path) -> bool:
        """路径是否被工作区忽略规则排除."""
        ...

    def record_read(self, path: Path) -> None:
        """登记一次成功读取 (供 read-before-write 门禁)."""
        ...

    def read_state(self, path: Path) -> str:
        """返回 "unread" | "fresh" | "stale"."""
        ...


# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------


def _permission_resource(workspace: WorkspaceLike, path: Path) -> str:
    method = getattr(workspace, "permission_resource", None)
    if callable(method):
        return str(method(path))
    root = Path(workspace.root).resolve().as_posix()
    return f"workspace:{root}::{workspace.display(path)}"

FILE_TOOL_NAMES = (
    "read_file",
    "list_directory",
    "write_file",
    "edit_file",
    "glob_files",
    "grep_files",
)

_MAX_READ_LINES = 2000
_MAX_LINE_CHARS = 2000
_MAX_TEXT_FILE_BYTES = 10 * 1024 * 1024
_LIST_DEFAULT_LIMIT = 100
_LIST_MAX_LIMIT = 200
_LIST_MAX_DEPTH = 3
_PATH_KINDS = ("file", "directory", "any")
_GLOB_DEFAULT_LIMIT = 100
_GLOB_MAX_LIMIT = 100
_GREP_DEFAULT_HEAD_LIMIT = 50
_GREP_MAX_HEAD_LIMIT = 1000
_GREP_MAX_CONTEXT_LINES = 20
_GREP_MAX_OUTPUT_CHARS = 20000
_GREP_MAX_RESULT_LINE_CHARS = 4000
_GREP_OUTPUT_RESERVE_CHARS = 256
_GREP_RG_TIMEOUT_SECONDS = 30.0
_GREP_MAX_FILE_BYTES = 1024 * 1024
_RG_EXCLUDED_GLOBS = (
    "!**/.git/**",
    "!**/__pycache__/**",
    "!**/node_modules/**",
    "!**/.DS_Store",
    "!**/*.pyc",
)
_GREP_FALLBACK_TYPES = {
    "c": ("*.c", "*.h"),
    "cpp": ("*.cc", "*.cpp", "*.cxx", "*.hh", "*.hpp", "*.hxx"),
    "css": ("*.css",),
    "go": ("*.go",),
    "html": ("*.htm", "*.html"),
    "java": ("*.java",),
    "js": ("*.js", "*.jsx", "*.mjs", "*.cjs"),
    "json": ("*.json",),
    "md": ("*.md", "*.markdown"),
    "py": ("*.py", "*.pyi"),
    "ruby": ("*.rb",),
    "rust": ("*.rs",),
    "shell": ("*.sh", "*.bash", "*.zsh"),
    "toml": ("*.toml",),
    "ts": ("*.ts", "*.tsx", "*.mts", "*.cts"),
    "yaml": ("*.yaml", "*.yml"),
}
#: call(timeout=None) 时传给审批回调的兜底等待时长 (秒)
_APPROVAL_DEFAULT_TIMEOUT = 300.0

_NO_WORKSPACE_MESSAGE = (
    "No workspace directory is bound to this session. "
    "Ask the user to bind a plugin project directory first."
)
_CANCELLED_MESSAGE = "Cancelled."
_BINARY_FILE_MESSAGE = "Binary or non-UTF8 file cannot be read as text: {display}"
_LARGE_FILE_MESSAGE = (
    "Text file is too large to read safely: {display} "
    f"(maximum {_MAX_TEXT_FILE_BYTES} bytes)"
)
_GREP_OUTPUT_MODES = ("content", "files_with_matches", "count")


# ---------------------------------------------------------------------------
# 参数校验助手 (校验失败抛 ValueError, 由 call() 统一转 is_error 结果)
# ---------------------------------------------------------------------------


def _require_str(arguments: dict, key: str, *, allow_empty: bool = False) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or (not allow_empty and not value):
        kind = "string" if allow_empty else "non-empty string"
        raise ValueError(f"Parameter '{key}' is required and must be a {kind}.")
    return value


def _optional_str(arguments: dict, key: str) -> str | None:
    value = arguments.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Parameter '{key}' must be a string.")
    return value


def _optional_int(
    arguments: dict,
    key: str,
    *,
    default: int,
    minimum: int,
    maximum: int | None = None,
) -> int:
    value = arguments.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"Parameter '{key}' must be an integer.")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int):
        raise ValueError(f"Parameter '{key}' must be an integer.")
    if value < minimum:
        raise ValueError(f"Parameter '{key}' must be >= {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"Parameter '{key}' must be <= {maximum}.")
    return value


def _optional_bool(arguments: dict, key: str, *, default: bool = False) -> bool:
    value = arguments.get(key)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"Parameter '{key}' must be a boolean.")
    return value


# ---------------------------------------------------------------------------
# 文本 IO 助手
# ---------------------------------------------------------------------------


def _read_file_bytes(path: Path, display: str) -> bytes:
    if path.stat().st_size > _MAX_TEXT_FILE_BYTES:
        raise ValueError(_LARGE_FILE_MESSAGE.format(display=display))
    data = path.read_bytes()
    if len(data) > _MAX_TEXT_FILE_BYTES:
        raise ValueError(_LARGE_FILE_MESSAGE.format(display=display))
    return data


def _decode_text_bytes(data: bytes, display: str) -> tuple[str, bool]:
    has_bom = data.startswith(b"\xef\xbb\xbf")
    if b"\x00" in data:
        raise ValueError(_BINARY_FILE_MESSAGE.format(display=display))
    try:
        return data.decode("utf-8-sig"), has_bom
    except UnicodeDecodeError:
        raise ValueError(_BINARY_FILE_MESSAGE.format(display=display)) from None


def _read_text_file_snapshot(
    path: Path,
    display: str,
) -> tuple[str, bool, bytes]:
    """读取一个有界文本快照, 供审批后做内容级 freshness 复检."""

    data = _read_file_bytes(path, display)
    text, has_bom = _decode_text_bytes(data, display)
    return text, has_bom, data


def _read_text_file(path: Path, display: str) -> tuple[str, bool]:
    text, has_bom, _data = _read_text_file_snapshot(path, display)
    return text, has_bom


def _ensure_file_unchanged(
    path: Path,
    display: str,
    baseline: bytes | None,
) -> None:
    """Fail when the target changed while an approval card was open."""

    if baseline is None:
        if path.exists():
            raise RuntimeError(
                f"File appeared while approval was pending: {display}. "
                "Read it before overwriting."
            )
        return
    try:
        current = _read_file_bytes(path, display)
    except (OSError, ValueError):
        current = None
    if current != baseline:
        raise RuntimeError(
            f"File changed while approval was pending: {display}. Read it again."
        )


def _atomic_write_text_file(
    path: Path,
    text: str,
    *,
    display: str,
    keep_bom: bool,
    replace_existing: bool,
) -> int:
    """Publish complete UTF-8 bytes atomically from a same-directory temp file."""

    payload = text.encode("utf-8-sig" if keep_bom else "utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(temporary, flags, 0o666)
    try:
        with os.fdopen(fd, "wb") as stream:
            fd = -1
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if replace_existing:
            try:
                mode = path.stat().st_mode & 0o777
                os.chmod(temporary, mode)
            except OSError:
                pass
            os.replace(temporary, path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError as exc:
                raise RuntimeError(
                    f"File appeared before it could be created: {display}. "
                    "Read it before overwriting."
                ) from exc
            temporary.unlink()
        return len(payload)
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _python_syntax_warning(path: Path, contents: str) -> str:
    """目标是 .py 时做 compile 语法检查, 失败返回追加用的 warning 文本."""
    if path.suffix.lower() != ".py":
        return ""
    try:
        compile(contents, str(path), "exec")
    except SyntaxError as exc:
        line = exc.lineno if exc.lineno is not None else "?"
        return f"\nwarning: python syntax error: {exc.msg} (line {line})"
    except Exception:
        # compile 的其他异常 (如 ValueError: null bytes) 不阻塞写入结果
        return ""
    return ""


def _glob_filter_match(relative_posix: str, name: str, pattern: str) -> bool:
    """grep 的 --glob 过滤: 不含 "/" 时匹配文件名, 否则匹配相对路径."""
    if "/" in pattern:
        return fnmatch.fnmatch(relative_posix, pattern)
    return fnmatch.fnmatch(name, pattern)


def _normalize_glob_pattern(value: str) -> str:
    pattern = str(value).strip().replace("\\", "/")
    if not pattern:
        raise ValueError("Glob pattern cannot be empty or whitespace.")
    if pattern.startswith(("/", "~")) or re.match(r"^[A-Za-z]:/", pattern):
        raise ValueError("Glob pattern must be relative to the search path.")
    if ".." in pattern.split("/"):
        raise ValueError("Glob pattern cannot contain a parent '..' segment.")
    return pattern


def _path_identity(path: Path) -> str:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = Path(os.path.abspath(path))
    return os.path.normcase(str(resolved))


def _lexical_workspace_display(workspace: WorkspaceLike, path: Path) -> str:
    try:
        return path.absolute().relative_to(
            Path(workspace.root).absolute()
        ).as_posix()
    except (OSError, ValueError):
        return workspace.display(path)


def _link_kind(path: Path) -> str:
    try:
        if path.is_symlink():
            return "symlink"
        is_junction = getattr(path, "is_junction", None)
        if callable(is_junction) and is_junction():
            return "junction"
        if os.name == "nt":
            reparse_tag = int(getattr(os.lstat(path), "st_reparse_tag", 0))
            junction_tag = int(
                getattr(
                    stat_module,
                    "IO_REPARSE_TAG_MOUNT_POINT",
                    0xA0000003,
                )
            )
            if reparse_tag == junction_tag:
                return "junction"
    except OSError:
        pass
    return ""


def _safe_workspace_link_target(
    workspace: WorkspaceLike,
    path: Path,
) -> Path | None:
    try:
        target = path.resolve(strict=True)
        root = Path(workspace.root).resolve()
    except OSError:
        return None
    if target != root and not target.is_relative_to(root):
        return None
    if workspace.is_ignored(target):
        return None
    return target


def _subprocess_creation_flags() -> int:
    if sys.platform == "win32":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


# ---------------------------------------------------------------------------
# 工具 schema (OpenAI function calling, description 用英文并写明行为规则)
# ---------------------------------------------------------------------------

_READ_FILE_DESCRIPTION = (
    "Read a text file inside the bound plugin workspace. Output prefixes every "
    "line with its 1-based line number, right-aligned to 6 columns, followed by "
    "'|'. By default it reads up to 2000 lines from the beginning; use offset "
    "(1-based first line) and limit (max lines) to page through larger files. "
    "Lines longer than 2000 characters are truncated. ALWAYS read a file before "
    "modifying it with edit_file or overwriting it with write_file. Binary or "
    "non-UTF8 files and files larger than 10 MiB are rejected."
)
_LIST_DIRECTORY_DESCRIPTION = (
    "List files and directories inside the bound workspace. path defaults to "
    "the workspace root. depth defaults to 1 and is capped at 3. Optional "
    "pattern is relative to path and filters names or relative paths; kind "
    "selects files, directories, or both. Results are sorted with directories "
    "first, then by path, and "
    "support offset/limit pagination. Safe workspace-internal symlinks and "
    "Windows junctions are shown with their target but never traversed. Use "
    "this to understand directory structure; use glob_files for recursive "
    "file-name matching and grep_files for content search."
)
_WRITE_FILE_DESCRIPTION = (
    "Create a new text file or completely overwrite an existing one (UTF-8, "
    "parent directories are created automatically). If the target file already "
    "exists you MUST read it with read_file first in this session, and read it "
    "again if it changed on disk since the last read. Prefer edit_file for "
    "partial changes; use write_file only for new files or full rewrites. For "
    ".py files a syntax check runs after writing and reports a warning without "
    "rolling back. The target is rechecked after approval and complete bytes "
    "are published atomically."
)
_EDIT_FILE_DESCRIPTION = (
    "Perform an exact string replacement in an existing text file. You MUST "
    "read the file with read_file first in this session. old_string must match "
    "the file content and uniquely identify one location: include 3-5 lines of "
    "unchanged context before and after the target. If old_string matches "
    "multiple locations the edit fails; add more context, or set "
    "replace_all=true to replace every occurrence. old_string and new_string "
    "must differ. Use write_file to create new files. Original line endings "
    "(LF/CRLF), BOM, and file mode are preserved. The file is rechecked after "
    "approval and published atomically."
)
_GLOB_FILES_DESCRIPTION = (
    "Find files by name with a glob pattern, e.g. '*.py' or 'src/**/*.json'. A "
    "pattern without '/' searches recursively ('*.py' behaves like '**/*.py'). "
    "Optional path sets the pattern's base directory. Results are "
    "workspace-relative paths sorted by modification time, newest first, with "
    "offset/limit pagination (at most 100 per call). Use glob_files to locate "
    "files by name; use list_directory to browse folders and grep_files to "
    "search file contents."
)
_GREP_FILES_DESCRIPTION = (
    "Search file contents with a regular expression (ripgrep when available, "
    "otherwise a pure-Python fallback). output_mode: 'content' (default, "
    "'path:line:text'), 'files_with_matches' (paths only), 'count' "
    "(matching-line count per file). Optional path, glob, or ripgrep type "
    "narrows files; case_insensitive and multiline control matching; "
    "before_context/after_context add nearby lines in content mode; offset and "
    "head_limit paginate results. Use grep_files to search inside files and "
    "glob_files to find files by name."
)


def _build_openai_tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": _READ_FILE_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Workspace-relative or absolute file path.",
                        },
                        "offset": {
                            "type": "integer",
                            "description": "1-based line number to start reading from.",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of lines to read.",
                        },
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_directory",
                "description": _LIST_DIRECTORY_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": (
                                "Directory to list. Defaults to the workspace root."
                            ),
                        },
                        "depth": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": _LIST_MAX_DEPTH,
                            "description": "Recursion depth. Default 1, maximum 3.",
                        },
                        "pattern": {
                            "type": "string",
                            "description": (
                                "Optional glob matched against names, or relative "
                                "paths when it contains '/'."
                            ),
                        },
                        "kind": {
                            "type": "string",
                            "enum": list(_PATH_KINDS),
                            "description": (
                                "Return files, directories, or both. Default any."
                            ),
                        },
                        "offset": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "Number of sorted entries to skip.",
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": _LIST_MAX_LIMIT,
                            "description": "Maximum entries. Default 100.",
                        },
                    },
                    "required": [],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": _WRITE_FILE_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Workspace-relative or absolute file path.",
                        },
                        "contents": {
                            "type": "string",
                            "description": "Full new file contents.",
                        },
                    },
                    "required": ["path", "contents"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": _EDIT_FILE_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Workspace-relative or absolute file path.",
                        },
                        "old_string": {
                            "type": "string",
                            "description": (
                                "Exact text to replace, with enough surrounding "
                                "context to be unique."
                            ),
                        },
                        "new_string": {
                            "type": "string",
                            "description": "Replacement text.",
                        },
                        "replace_all": {
                            "type": "boolean",
                            "description": (
                                "true: replace every occurrence. Default false."
                            ),
                        },
                    },
                    "required": ["path", "old_string", "new_string"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "glob_files",
                "description": _GLOB_FILES_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {
                            "type": "string",
                            "description": "Glob pattern, e.g. '*.py', 'src/**/*.json'.",
                        },
                        "path": {
                            "type": "string",
                            "description": (
                                "Base directory to search in. Defaults to the "
                                "workspace root."
                            ),
                        },
                        "offset": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "Number of sorted matches to skip.",
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": _GLOB_MAX_LIMIT,
                            "description": "Maximum matches. Default 100.",
                        },
                    },
                    "required": ["pattern"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "grep_files",
                "description": _GREP_FILES_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {
                            "type": "string",
                            "description": "Regular expression to search for.",
                        },
                        "path": {
                            "type": "string",
                            "description": (
                                "Base directory to search in. Defaults to the "
                                "workspace root."
                            ),
                        },
                        "glob": {
                            "type": "string",
                            "description": "Filename filter, e.g. '*.py'.",
                        },
                        "type": {
                            "type": "string",
                            "description": (
                                "Optional ripgrep file type, e.g. py, rust, js, ts."
                            ),
                        },
                        "case_insensitive": {
                            "type": "boolean",
                            "description": "true: case-insensitive search.",
                        },
                        "multiline": {
                            "type": "boolean",
                            "description": (
                                "Allow patterns to span lines; '.' also matches "
                                "newlines. Default false."
                            ),
                        },
                        "before_context": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": _GREP_MAX_CONTEXT_LINES,
                            "description": (
                                "Context lines before each match in content mode."
                            ),
                        },
                        "after_context": {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": _GREP_MAX_CONTEXT_LINES,
                            "description": (
                                "Context lines after each match in content mode."
                            ),
                        },
                        "output_mode": {
                            "type": "string",
                            "enum": list(_GREP_OUTPUT_MODES),
                            "description": "Result format. Default 'content'.",
                        },
                        "offset": {
                            "type": "integer",
                            "minimum": 0,
                            "description": "Number of result lines/files to skip.",
                        },
                        "head_limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": _GREP_MAX_HEAD_LIMIT,
                            "description": "Max result lines/files. Default 50.",
                        },
                    },
                    "required": ["pattern"],
                    "additionalProperties": False,
                },
            },
        },
    ]


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


class FileTools:
    """工作区文件 Provider (契约签名, 由 router 在集成阶段注册)."""

    def __init__(
        self,
        workspace_for: Callable[[object], WorkspaceLike | None],
        approval: ApprovalCallable | None = None,
    ) -> None:
        self._workspace_for = workspace_for
        self._approval = approval

    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name in FILE_TOOL_NAMES

    def get_openai_tools(self, _session: object) -> list[dict]:
        # 未绑定工作区时也暴露 schema; call() 阶段给出统一的绑定引导错误.
        # 每次重新构造, 防止调用方原地修改共享 schema.
        return _build_openai_tools()

    def call(
        self,
        session: object,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        if not self.handles(tool_name):
            return MCPToolResult(f"Unknown internal tool: {tool_name}", is_error=True)
        if cancel.is_set():
            return MCPToolResult(_CANCELLED_MESSAGE, is_error=True)
        try:
            arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError as exc:
            return MCPToolResult(
                f"Invalid tool arguments (not JSON): {exc}", is_error=True
            )
        if not isinstance(arguments, dict):
            return MCPToolResult(
                "Invalid tool arguments: expected a JSON object", is_error=True
            )
        workspace = self._workspace_for(session)
        if workspace is None:
            return MCPToolResult(_NO_WORKSPACE_MESSAGE, is_error=True)
        handler = self._HANDLERS[tool_name]
        try:
            return MCPToolResult(handler(self, workspace, arguments, cancel, timeout))
        except (ValueError, RuntimeError) as exc:
            # ValueError: 参数/业务错误 (含 workspace 越界与 edit_engine 失败);
            # RuntimeError: 审批拒绝/超时/取消. 消息均面向模型, 原样返回.
            return MCPToolResult(str(exc), is_error=True)
        except Exception as exc:  # 防御: 任何意外异常都不向上抛
            return MCPToolResult(
                f"{tool_name} failed: {exc.__class__.__name__}: {exc}",
                is_error=True,
            )

    # -- 审批 ---------------------------------------------------------------

    def _request_approval(
        self,
        request: dict,
        cancel: threading.Event,
        timeout: float | None,
    ) -> None:
        """approval 为 None 时直接放行; 拒绝/超时由回调抛 RuntimeError."""
        if self._approval is None:
            return
        wait = timeout if timeout is not None else _APPROVAL_DEFAULT_TIMEOUT
        self._approval(request, cancel, wait)

    # -- read_file ----------------------------------------------------------

    def _tool_read_file(
        self,
        workspace: WorkspaceLike,
        arguments: dict,
        cancel: threading.Event,
        timeout: float | None,
    ) -> str:
        del cancel, timeout
        path = workspace.resolve(_require_str(arguments, "path"))
        offset = _optional_int(arguments, "offset", default=1, minimum=1)
        limit = _optional_int(
            arguments, "limit", default=_MAX_READ_LINES, minimum=1
        )
        display = workspace.display(path)
        if path.is_dir():
            raise ValueError(
                f"Path is a directory, not a file: {display}. "
                "Use list_directory to browse it."
            )
        if not path.is_file():
            raise ValueError(f"File does not exist: {display}")
        text, _ = _read_text_file(path, display)
        if text == "":
            workspace.record_read(path)
            return "File is empty."
        lines = text.splitlines()
        total = len(lines)
        if offset > total:
            raise ValueError(
                f"offset {offset} is past the end of the file "
                f"({total} lines total)."
            )
        end = min(total, offset - 1 + limit)
        rendered = []
        for number in range(offset, end + 1):
            line = lines[number - 1]
            if len(line) > _MAX_LINE_CHARS:
                line = line[:_MAX_LINE_CHARS] + "...[line truncated]"
            rendered.append(f"{number:>6}|{line}")
        output = "\n".join(rendered)
        if end < total:
            output += (
                f"\n\n[PARTIAL view: showing lines {offset}-{end} of {total} "
                "total. Use offset/limit to read more.]"
            )
        workspace.record_read(path)
        return output

    # -- list_directory -----------------------------------------------------

    def _tool_list_directory(
        self,
        workspace: WorkspaceLike,
        arguments: dict,
        cancel: threading.Event,
        timeout: float | None,
    ) -> str:
        del timeout
        raw_path = _optional_str(arguments, "path")
        base = workspace.resolve(raw_path if raw_path else ".")
        if not base.is_dir():
            raise ValueError(
                f"Path is not a directory: {workspace.display(base)}"
            )
        depth = _optional_int(
            arguments,
            "depth",
            default=1,
            minimum=1,
            maximum=_LIST_MAX_DEPTH,
        )
        pattern = _optional_str(arguments, "pattern")
        if pattern is not None:
            pattern = _normalize_glob_pattern(pattern)
        kind = _optional_str(arguments, "kind") or "any"
        if kind not in _PATH_KINDS:
            raise ValueError(
                "Parameter 'kind' must be one of: " + ", ".join(_PATH_KINDS)
            )
        offset = _optional_int(arguments, "offset", default=0, minimum=0)
        limit = _optional_int(
            arguments,
            "limit",
            default=_LIST_DEFAULT_LIMIT,
            minimum=1,
            maximum=_LIST_MAX_LIMIT,
        )

        entries: list[tuple[bool, str, str, int, float, str]] = []
        stack: list[tuple[Path, int]] = [(base, 0)]
        visited = 0
        while stack:
            directory, parent_depth = stack.pop()
            if cancel.is_set():
                raise RuntimeError(_CANCELLED_MESSAGE)
            try:
                children = sorted(
                    directory.iterdir(),
                    key=lambda path: (path.name.casefold(), path.name),
                    reverse=True,
                )
            except OSError:
                continue
            for candidate in children:
                visited += 1
                if visited % 64 == 0 and cancel.is_set():
                    raise RuntimeError(_CANCELLED_MESSAGE)
                link_kind = _link_kind(candidate)
                link_target = (
                    _safe_workspace_link_target(workspace, candidate)
                    if link_kind
                    else None
                )
                if link_kind and link_target is None:
                    continue
                inspected = link_target or candidate
                if not link_kind and workspace.is_ignored(candidate):
                    continue
                try:
                    is_directory = inspected.is_dir()
                    is_file = inspected.is_file()
                    if not is_directory and not is_file:
                        continue
                    stat = inspected.stat()
                except OSError:
                    continue
                child_depth = parent_depth + 1
                relative = candidate.relative_to(base).as_posix()
                if (
                    (not pattern or _glob_filter_match(relative, candidate.name, pattern))
                    and (
                        kind == "any"
                        or (kind == "directory" and is_directory)
                        or (kind == "file" and is_file)
                    )
                ):
                    entries.append(
                        (
                            is_directory,
                            link_kind
                            or ("directory" if is_directory else "file"),
                            (
                                _lexical_workspace_display(workspace, candidate)
                                if link_kind
                                else workspace.display(candidate)
                            ),
                            stat.st_size if is_file else 0,
                            stat.st_mtime,
                            workspace.display(link_target) if link_target else "",
                        )
                    )
                if is_directory and not link_kind and child_depth < depth:
                    stack.append((candidate, child_depth))

        if not entries:
            return "No matching directory entries found"
        entries.sort(key=lambda item: (not item[0], item[2].casefold(), item[2]))
        total = len(entries)
        page = entries[offset : offset + limit]
        if not page:
            return f"No directory entries at offset {offset} ({total} total)"
        lines = [
            self._format_directory_entry(
                is_directory,
                entry_type,
                display,
                size,
                mtime,
                target,
            )
            for is_directory, entry_type, display, size, mtime, target in page
        ]
        end = offset + len(page)
        if end < total:
            lines.append(
                f"[partial: showing entries {offset + 1}-{end} of {total}; "
                f"use offset={end} to continue]"
            )
        return "\n".join(lines)

    @staticmethod
    def _format_directory_entry(
        is_directory: bool,
        entry_type: str,
        display: str,
        size: int,
        mtime: float,
        target: str,
    ) -> str:
        try:
            modified = datetime.fromtimestamp(
                mtime,
                tz=timezone.utc,
            ).isoformat(timespec="seconds").replace("+00:00", "Z")
        except (OSError, OverflowError, ValueError):
            modified = "unknown"
        if entry_type in {"symlink", "junction"}:
            suffix = "/" if is_directory else ""
            target_suffix = "/" if is_directory else ""
            size_text = "" if is_directory else f"\tsize={size}"
            return (
                f"{entry_type}\t{display.rstrip('/')}{suffix}"
                f"\ttarget={target.rstrip('/')}{target_suffix}"
                f"{size_text}\tmodified={modified}"
            )
        if is_directory:
            return f"directory\t{display.rstrip('/')}/\tmodified={modified}"
        return f"file\t{display}\tsize={size}\tmodified={modified}"

    # -- write_file ---------------------------------------------------------

    def _tool_write_file(
        self,
        workspace: WorkspaceLike,
        arguments: dict,
        cancel: threading.Event,
        timeout: float | None,
    ) -> str:
        path = workspace.resolve(_require_str(arguments, "path"))
        contents = _require_str(arguments, "contents", allow_empty=True)
        display = workspace.display(path)
        old_text = ""
        keep_bom = False
        baseline: bytes | None = None
        replace_existing = path.exists()
        if replace_existing:
            if path.is_dir():
                raise ValueError(f"Path is a directory, not a file: {display}")
            state = workspace.read_state(path)
            if state == "unread":
                raise ValueError(
                    "File exists but has not been read in this session. "
                    "Read it first."
                )
            if state == "stale":
                raise ValueError(
                    "File changed on disk since last read. Read it again."
                )
            baseline = _read_file_bytes(path, display)
            try:
                old_text, keep_bom = _decode_text_bytes(baseline, display)
            except ValueError:
                # 旧文件不是文本时按空内容出 diff, 不阻塞覆写
                old_text, keep_bom = "", False
        diff = make_unified_diff(old_text, contents, display)
        self._request_approval(
            {
                "action": "file.write",
                "title": f"Write {display}",
                "detail": display,
                "resource": _permission_resource(workspace, path),
                "diff": diff or None,
            },
            cancel,
            timeout,
        )
        if cancel.is_set():
            raise RuntimeError(_CANCELLED_MESSAGE)
        _ensure_file_unchanged(path, display, baseline)
        written = _atomic_write_text_file(
            path,
            contents,
            display=display,
            keep_bom=keep_bom,
            replace_existing=replace_existing,
        )
        workspace.record_read(path)
        return f"Wrote {written} bytes to {display}" + _python_syntax_warning(
            path, contents
        )

    # -- edit_file ----------------------------------------------------------

    def _tool_edit_file(
        self,
        workspace: WorkspaceLike,
        arguments: dict,
        cancel: threading.Event,
        timeout: float | None,
    ) -> str:
        path = workspace.resolve(_require_str(arguments, "path"))
        old_string = _require_str(arguments, "old_string", allow_empty=True)
        new_string = _require_str(arguments, "new_string", allow_empty=True)
        replace_all = _optional_bool(arguments, "replace_all", default=False)
        display = workspace.display(path)
        if path.is_dir():
            raise ValueError(f"Path is a directory, not a file: {display}")
        if not path.is_file():
            raise ValueError(
                f"File does not exist: {display}. "
                "Use write_file to create a new file."
            )
        state = workspace.read_state(path)
        if state == "unread":
            raise ValueError(
                "File has not been read in this session. Read it first."
            )
        if state == "stale":
            raise ValueError("File changed on disk since last read. Read it again.")
        if old_string == new_string:
            raise ValueError(
                "old_string and new_string are identical. They must be different."
            )
        if old_string == "":
            raise ValueError(
                "old_string is empty. To create a new file, use write_file instead."
            )
        original_text, keep_bom, baseline = _read_text_file_snapshot(path, display)
        # 把 old/new 归一后转换到原文的行尾风格, 在未改动的原文上做替换,
        # 从而保留文件原本的 CRLF/LF (混合行尾按多数派).
        ending = detect_line_ending(original_text)
        normalized_old = convert_to_line_ending(old_string, ending)
        normalized_new = convert_to_line_ending(new_string, ending)
        new_text = replace(original_text, normalized_old, normalized_new, replace_all)
        diff = make_unified_diff(original_text, new_text, display)
        self._request_approval(
            {
                "action": "file.edit",
                "title": f"Edit {display}",
                "detail": display,
                "resource": _permission_resource(workspace, path),
                "diff": diff or None,
            },
            cancel,
            timeout,
        )
        if cancel.is_set():
            raise RuntimeError(_CANCELLED_MESSAGE)
        _ensure_file_unchanged(path, display, baseline)
        _atomic_write_text_file(
            path,
            new_text,
            display=display,
            keep_bom=keep_bom,
            replace_existing=True,
        )
        workspace.record_read(path)
        return f"Edit applied to {display}\n\n{diff}" + _python_syntax_warning(
            path, new_text
        )

    # -- glob_files ---------------------------------------------------------

    def _tool_glob_files(
        self,
        workspace: WorkspaceLike,
        arguments: dict,
        cancel: threading.Event,
        timeout: float | None,
    ) -> str:
        del timeout
        pattern = _normalize_glob_pattern(_require_str(arguments, "pattern"))
        raw_base = _optional_str(arguments, "path")
        offset = _optional_int(arguments, "offset", default=0, minimum=0)
        limit = _optional_int(
            arguments,
            "limit",
            default=_GLOB_DEFAULT_LIMIT,
            minimum=1,
            maximum=_GLOB_MAX_LIMIT,
        )
        base = workspace.resolve(raw_base if raw_base else ".")
        if not base.is_dir():
            raise ValueError(
                f"Search path is not a directory: {workspace.display(base)}"
            )
        if "/" not in pattern and "**" not in pattern:
            pattern = f"**/{pattern}"
        entries: list[tuple[float, str]] = []
        seen: set[str] = set()
        try:
            for count, candidate in enumerate(base.glob(pattern)):
                if count % 64 == 0 and cancel.is_set():
                    raise RuntimeError(_CANCELLED_MESSAGE)
                try:
                    if not candidate.is_file():
                        continue
                    if workspace.is_ignored(candidate):
                        continue
                    identity = _path_identity(candidate)
                    if identity in seen:
                        continue
                    mtime = candidate.stat().st_mtime
                    seen.add(identity)
                except OSError:
                    continue
                entries.append((mtime, workspace.display(candidate)))
        except (ValueError, NotImplementedError) as exc:
            raise ValueError(f"Invalid glob pattern {pattern!r}: {exc}") from None
        if not entries:
            return "No files found"
        entries.sort(key=lambda item: (-item[0], item[1]))
        total = len(entries)
        page = entries[offset : offset + limit]
        if not page:
            return f"No files found at offset {offset} ({total} total)"
        lines = [display for _, display in page]
        end = offset + len(page)
        if end < total:
            lines.append(
                f"[partial: showing files {offset + 1}-{end} of {total}; "
                f"use offset={end} to continue]"
            )
        return "\n".join(lines)

    # -- grep_files ---------------------------------------------------------

    def _tool_grep_files(
        self,
        workspace: WorkspaceLike,
        arguments: dict,
        cancel: threading.Event,
        timeout: float | None,
    ) -> str:
        del timeout
        pattern = _require_str(arguments, "pattern")
        raw_base = _optional_str(arguments, "path")
        glob_filter = _optional_str(arguments, "glob")
        type_filter = _optional_str(arguments, "type")
        if type_filter is not None:
            type_filter = type_filter.strip().lower()
            if not type_filter or not re.fullmatch(r"[A-Za-z0-9_+-]+", type_filter):
                raise ValueError("Parameter 'type' has an invalid format.")
        case_insensitive = _optional_bool(arguments, "case_insensitive")
        multiline = _optional_bool(arguments, "multiline")
        before_context = _optional_int(
            arguments,
            "before_context",
            default=0,
            minimum=0,
            maximum=_GREP_MAX_CONTEXT_LINES,
        )
        after_context = _optional_int(
            arguments,
            "after_context",
            default=0,
            minimum=0,
            maximum=_GREP_MAX_CONTEXT_LINES,
        )
        output_mode = _optional_str(arguments, "output_mode") or "content"
        if output_mode not in _GREP_OUTPUT_MODES:
            raise ValueError(
                "Parameter 'output_mode' must be one of: "
                + ", ".join(_GREP_OUTPUT_MODES)
            )
        if output_mode != "content" and (before_context or after_context):
            raise ValueError(
                "before_context and after_context require output_mode='content'."
            )
        offset = _optional_int(arguments, "offset", default=0, minimum=0)
        head_limit = _optional_int(
            arguments,
            "head_limit",
            default=_GREP_DEFAULT_HEAD_LIMIT,
            minimum=1,
            maximum=_GREP_MAX_HEAD_LIMIT,
        )
        base = workspace.resolve(raw_base if raw_base else ".")
        if not base.is_dir():
            raise ValueError(
                f"Search path is not a directory: {workspace.display(base)}"
            )
        rg_path = shutil.which("rg")
        if rg_path:
            results = self._grep_with_rg(
                rg_path,
                workspace,
                base,
                pattern,
                glob_filter,
                type_filter,
                case_insensitive,
                multiline,
                before_context,
                after_context,
                output_mode,
                cancel,
            )
        else:
            results = self._grep_fallback(
                workspace,
                base,
                pattern,
                glob_filter,
                type_filter,
                case_insensitive,
                multiline,
                before_context,
                after_context,
                output_mode,
                cancel,
            )
        if not results:
            return "No matches found"
        return self._render_grep_page(results, offset, head_limit)

    @staticmethod
    def _render_grep_page(
        results: list[str],
        offset: int,
        head_limit: int,
    ) -> str:
        total = len(results)
        candidates = results[offset : offset + head_limit]
        if not candidates:
            return f"No matches found at offset {offset} ({total} total)"

        budget = _GREP_MAX_OUTPUT_CHARS - _GREP_OUTPUT_RESERVE_CHARS
        lines = []
        used = 0
        output_capped = False
        for value in candidates:
            line = value
            if len(line) > _GREP_MAX_RESULT_LINE_CHARS:
                line = (
                    line[:_GREP_MAX_RESULT_LINE_CHARS]
                    + "...[line truncated]"
                )
            added = len(line) + (1 if lines else 0)
            if lines and used + added > budget:
                output_capped = True
                break
            if not lines and added > budget:
                line = line[: max(1, budget - len("...[line truncated]"))]
                line += "...[line truncated]"
                output_capped = True
            lines.append(line)
            used += len(line) + (1 if len(lines) > 1 else 0)
            if output_capped:
                break

        end = offset + len(lines)
        if end < total:
            cap = (
                f"; output capped at {_GREP_MAX_OUTPUT_CHARS} characters"
                if output_capped
                else ""
            )
            lines.append(
                f"...[partial: showing results {offset + 1}-{end} of {total}; "
                f"use offset={end} to continue{cap}]"
            )
        return "\n".join(lines)

    def _grep_with_rg(
        self,
        rg_path: str,
        workspace: WorkspaceLike,
        base: Path,
        pattern: str,
        glob_filter: str | None,
        type_filter: str | None,
        case_insensitive: bool,
        multiline: bool,
        before_context: int,
        after_context: int,
        output_mode: str,
        cancel: threading.Event,
    ) -> list[str]:
        """以 ripgrep 子进程检索; 输出路径统一映射为 workspace display."""
        command = [
            rg_path,
            "--color",
            "never",
            "--hidden",
            "--no-ignore",
            "--max-filesize",
            "1M",
        ]
        for excluded in _RG_EXCLUDED_GLOBS:
            command.extend(["--glob", excluded])
        if output_mode == "content":
            command.append("--json")
        elif output_mode == "files_with_matches":
            command.append("-l")
        elif output_mode == "count":
            command.append("-c")
        if case_insensitive:
            command.append("-i")
        if multiline:
            command.extend(["-U", "--multiline-dotall"])
        if before_context:
            command.extend(["-B", str(before_context)])
        if after_context:
            command.extend(["-A", str(after_context)])
        if glob_filter:
            command.extend(["--glob", glob_filter])
        if type_filter:
            command.extend(["--type", type_filter])
        command.extend(["-e", pattern, "."])
        process = subprocess.Popen(
            command,
            cwd=str(base),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_subprocess_creation_flags(),
        )
        deadline = time.monotonic() + _GREP_RG_TIMEOUT_SECONDS
        while True:
            if cancel.is_set():
                process.kill()
                process.communicate()
                raise RuntimeError(_CANCELLED_MESSAGE)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                process.kill()
                process.communicate()
                raise RuntimeError(
                    f"rg timed out after {int(_GREP_RG_TIMEOUT_SECONDS)} seconds."
                )
            try:
                stdout, stderr = process.communicate(
                    timeout=min(0.2, max(0.01, remaining))
                )
                break
            except subprocess.TimeoutExpired:
                continue
        if process.returncode == 1:
            return []  # rg 退出码 1 = 无匹配
        if process.returncode != 0:
            detail = (stderr or "").strip() or f"exit code {process.returncode}"
            raise ValueError(f"rg failed: {detail}")
        if output_mode == "content":
            return self._parse_rg_json(workspace, base, stdout)
        results = []
        for line in stdout.splitlines():
            if not line:
                continue
            mapped = self._map_rg_line(workspace, base, line, output_mode)
            if mapped is not None:
                results.append(mapped)
        return results

    @classmethod
    def _parse_rg_json(
        cls,
        workspace: WorkspaceLike,
        base: Path,
        stdout: str,
    ) -> list[str]:
        results = []
        for raw in stdout.splitlines():
            try:
                event = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"rg returned invalid JSON: {exc}") from None
            if not isinstance(event, dict) or event.get("type") not in {
                "match",
                "context",
            }:
                continue
            data = event.get("data")
            if not isinstance(data, dict):
                continue
            path = cls._rg_json_text(data.get("path"))
            lines = cls._rg_json_text(data.get("lines"))
            line_number = data.get("line_number")
            if not path or not isinstance(line_number, int):
                continue
            candidate = base / path
            if workspace.is_ignored(candidate):
                continue
            display = workspace.display(candidate)
            separator = ":" if event["type"] == "match" else "-"
            values = lines.rstrip("\r\n").splitlines() or [""]
            results.extend(
                f"{display}{separator}{line_number + index}{separator}{text}"
                for index, text in enumerate(values)
            )
        return results

    @staticmethod
    def _rg_json_text(value: object) -> str:
        if not isinstance(value, dict):
            return ""
        text = value.get("text")
        if isinstance(text, str):
            return text
        encoded = value.get("bytes")
        if not isinstance(encoded, str):
            return ""
        try:
            return base64.b64decode(encoded).decode("utf-8", errors="replace")
        except (ValueError, TypeError):
            return ""

    @staticmethod
    def _map_rg_line(
        workspace: WorkspaceLike, base: Path, line: str, output_mode: str
    ) -> str | None:
        """把 rg 输出行内相对 base 的路径映射为 workspace display 路径.

        content/count 模式按首个/末个 ":" 切分, 文件名含 ":" 时可能映射失败,
        此时原样返回该行.
        """
        raw = line[2:] if line.startswith("./") else line
        if output_mode == "files_with_matches":
            candidate = base / raw
            return None if workspace.is_ignored(candidate) else workspace.display(candidate)
        if output_mode == "count":
            path_part, sep, count = raw.rpartition(":")
            if not sep:
                return raw
            candidate = base / path_part
            if workspace.is_ignored(candidate):
                return None
            return f"{workspace.display(candidate)}:{count}"
        path_part, sep, rest = raw.partition(":")
        if not sep:
            return raw
        candidate = base / path_part
        if workspace.is_ignored(candidate):
            return None
        return f"{workspace.display(candidate)}:{rest}"

    def _grep_fallback(
        self,
        workspace: WorkspaceLike,
        base: Path,
        pattern: str,
        glob_filter: str | None,
        type_filter: str | None,
        case_insensitive: bool,
        multiline: bool,
        before_context: int,
        after_context: int,
        output_mode: str,
        cancel: threading.Event,
    ) -> list[str]:
        """纯 Python 回退实现. 与 rg 的已知行为差异:

        - 两条路径都以 workspace.is_ignored 为结果权威; fallback 在遍历前跳过
          目录, rg 为保持 hidden/no-ignore 语义一致会在解析结果时过滤.
        - glob 过滤基于 fnmatch: 不含 "/" 的模式只匹配文件名; 含 "/" 的模式
          匹配相对 base 的 POSIX 路径, 且 "*" 会跨越路径分隔符 (rg 不会).
        - 正则为 Python re 语法, 与 rg 的 Rust regex 存在细节差异.
        - type 只支持本模块登记的常用语言后缀集合.
        - 跳过 >1MB 的文件, 含 NUL 的二进制文件与非 UTF-8 文件; rg 按自身
          启发式跳过二进制且无大小上限.
        - 遍历顺序为字典序; rg 为并行遍历, 顺序不保证.
        - count 模式与 rg -c 语义一致: 统计命中行数, 同一行多次命中只计一次.
        """
        type_patterns = None
        if type_filter:
            type_patterns = _GREP_FALLBACK_TYPES.get(type_filter.lower())
            if type_patterns is None:
                supported = ", ".join(sorted(_GREP_FALLBACK_TYPES))
                raise ValueError(
                    f"Unsupported fallback file type {type_filter!r}. "
                    f"Supported types: {supported}"
                )
        flags = re.IGNORECASE if case_insensitive else 0
        if multiline:
            flags |= re.MULTILINE | re.DOTALL
        try:
            regex = re.compile(pattern, flags)
        except re.error as exc:
            raise ValueError(f"Invalid regex pattern: {exc}") from None
        results: list[str] = []
        for dirpath, dirnames, filenames in os.walk(base):
            if cancel.is_set():
                raise RuntimeError(_CANCELLED_MESSAGE)
            directory = Path(dirpath)
            dirnames[:] = sorted(
                name
                for name in dirnames
                if not workspace.is_ignored(directory / name)
            )
            for name in sorted(filenames):
                candidate = directory / name
                if workspace.is_ignored(candidate):
                    continue
                relative = candidate.relative_to(base).as_posix()
                if glob_filter and not _glob_filter_match(
                    relative, name, glob_filter
                ):
                    continue
                if type_patterns and not any(
                    fnmatch.fnmatchcase(name, type_pattern)
                    for type_pattern in type_patterns
                ):
                    continue
                try:
                    if candidate.stat().st_size > _GREP_MAX_FILE_BYTES:
                        continue
                    data = candidate.read_bytes()
                except OSError:
                    continue
                if b"\x00" in data:
                    continue
                try:
                    text = data.decode("utf-8-sig")
                except UnicodeDecodeError:
                    continue
                display = workspace.display(candidate)
                lines = text.splitlines()
                match_lines = self._matching_line_indices(
                    regex,
                    text,
                    lines,
                    multiline,
                )
                if not match_lines:
                    continue
                if output_mode == "files_with_matches":
                    results.append(display)
                    continue
                if output_mode == "count":
                    results.append(f"{display}:{len(match_lines)}")
                    continue
                included = set()
                for line_index in match_lines:
                    start = max(0, line_index - before_context)
                    end = min(len(lines), line_index + after_context + 1)
                    included.update(range(start, end))
                for line_index in sorted(included):
                    separator = ":" if line_index in match_lines else "-"
                    results.append(
                        f"{display}{separator}{line_index + 1}"
                        f"{separator}{lines[line_index]}"
                    )
        return results

    @staticmethod
    def _matching_line_indices(
        regex: re.Pattern,
        text: str,
        lines: list[str],
        multiline: bool,
    ) -> set[int]:
        if not multiline:
            return {
                index
                for index, line in enumerate(lines)
                if regex.search(line)
            }
        if not lines:
            return set()
        starts = []
        cursor = 0
        for line in text.splitlines(keepends=True):
            starts.append(cursor)
            cursor += len(line)
        if not starts:
            starts = [0]
        matched = set()
        for match in regex.finditer(text):
            start = max(0, bisect_right(starts, match.start()) - 1)
            end_offset = max(match.start(), match.end() - 1)
            end = max(start, bisect_right(starts, end_offset) - 1)
            matched.update(range(start, min(len(lines) - 1, end) + 1))
        return matched

    _HANDLERS: dict = {
        "read_file": _tool_read_file,
        "list_directory": _tool_list_directory,
        "write_file": _tool_write_file,
        "edit_file": _tool_edit_file,
        "glob_files": _tool_glob_files,
        "grep_files": _tool_grep_files,
    }
