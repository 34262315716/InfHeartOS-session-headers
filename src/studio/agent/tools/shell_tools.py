"""Shell 命令执行工具。

为 Agent 提供 run_command 工具: 在会话绑定的 workspace 目录内执行系统命令
(构建/测试/git 等), 合并 stdout/stderr 流式采集, 支持取消与超时, 超大输出
截断内联并把完整副本落盘到临时日志文件。

共享契约 v1 约束:
- call() 运行在后台工作线程, 禁止调用 bpy, 必须响应 cancel;
- workspace 实例由集成阶段经 workspace_for(session) 注入, 本模块只依赖
  WorkspaceLike 结构协议, 不 import workspace 实现;
- 参数/业务错误一律返回 is_error=True 的 MCPToolResult, 不向上抛异常。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Protocol

from ..mcp import MCPToolResult

RUN_COMMAND_TOOL = "run_command"

_DEFAULT_TIMEOUT_MS = 120_000
_MAX_TIMEOUT_MS = 600_000
_INLINE_OUTPUT_LIMIT = 30_000
_TRUNCATED_HEAD_CHARS = 15_000
_TRUNCATED_TAIL_CHARS = 15_000
_FAILURE_TAIL_CHARS = 15_000
_KILL_GRACE_SECONDS = 2.0
_POLL_INTERVAL_SECONDS = 0.1
_READER_JOIN_SECONDS = 5.0

_NO_WORKSPACE_MESSAGE = (
    "No workspace directory is bound to this session. "
    "Ask the user to bind a plugin project directory first."
)

_DESCRIPTION = (
    "Execute a shell command inside the bound workspace directory and return "
    "its combined stdout/stderr.\n"
    "\n"
    "Use this tool for system commands: builds, tests, git, package managers, "
    "and other terminal operations. Do NOT use it to read files or search the "
    "codebase (cat/head/tail/grep/find): prefer the dedicated read/search "
    "tools instead.\n"
    "\n"
    "Commands run from the workspace root by default; pass cwd to run inside "
    "a subdirectory of the workspace. Long-running commands are terminated "
    "after 120 seconds by default; raise timeout_ms (up to 600000 = 600s) for "
    "slow builds or test suites. Very large output is truncated inline and "
    "the full copy is written to a temporary .log file whose path is included "
    "in the result."
)


class WorkspaceLike(Protocol):
    """workspace 模块(并行分支)的结构协议; 运行期实例由集成阶段注入。"""

    root: Path

    def resolve(self, path: str) -> Path: ...

    def display(self, path: Path) -> str: ...

    def permission_resource(self, path: Path) -> str: ...

    def is_ignored(self, path: Path) -> bool: ...

    def record_read(self, path: Path) -> None: ...

    def read_state(self, path: Path) -> str: ...


ApprovalCallable = Callable[[dict, threading.Event, float], None]


def _permission_resource(workspace: WorkspaceLike, path: Path, command: str) -> str:
    method = getattr(workspace, "permission_resource", None)
    if callable(method):
        base = str(method(path))
    else:
        root = Path(workspace.root).resolve().as_posix()
        base = f"workspace:{root}::{workspace.display(path)}"
    return f"{base}::command:{command}"


def _spawn(command: str, cwd: Path) -> subprocess.Popen:
    """启动 shell 子进程; POSIX 下自成进程组以便整组终止。"""
    common: dict = {
        "cwd": str(cwd),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "posix":
        if os.path.exists("/bin/bash"):
            argv = ["/bin/bash", "-lc", command]
        else:
            argv = ["/bin/sh", "-c", command]
        return subprocess.Popen(argv, start_new_session=True, **common)
    return subprocess.Popen(
        command,
        shell=True,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        **common,
    )


def _drain(stream, sink: list[str], lock: threading.Lock) -> None:
    """Reader 线程: 持续消费管道防 PIPE 写满死锁, 按行累积输出。"""
    try:
        for line in stream:
            with lock:
                sink.append(line)
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _signal_group(pgid: int, signum: int) -> None:
    try:
        os.killpg(pgid, signum)
    except (ProcessLookupError, PermissionError):
        pass


def _terminate_process_tree(proc: subprocess.Popen) -> None:
    """尽力终止整个进程组: POSIX 先 SIGTERM 宽限 2 秒再 SIGKILL。

    Windows 无进程组信号语义, 退化为 proc.kill() (只杀直接子进程, 孙进程
    尽力而为)。
    """
    if os.name == "posix":
        try:
            pgid = os.getpgid(proc.pid)
        except (ProcessLookupError, PermissionError):
            pgid = None
        if pgid is not None:
            _signal_group(pgid, signal.SIGTERM)
            try:
                proc.wait(timeout=_KILL_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                _signal_group(pgid, signal.SIGKILL)
        else:
            proc.kill()
    else:
        # ``shell=True`` starts cmd.exe; killing only that wrapper leaves the
        # user command alive and can keep the workspace directory locked.
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError:
            proc.kill()
    try:
        proc.wait(timeout=_KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass


def _render_output(output: str) -> str:
    """输出 ≤30000 字符内联; 超出则前 15000 + 后 15000 并落盘完整副本。"""
    if not output:
        return "(no output)"
    if len(output) <= _INLINE_OUTPUT_LIMIT:
        return output
    log_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            errors="replace",
            delete=False,
            prefix="bas_shell_",
            suffix=".log",
        ) as handle:
            handle.write(output)
            log_path = handle.name
    except OSError:
        log_path = ""
    omitted = len(output) - _TRUNCATED_HEAD_CHARS - _TRUNCATED_TAIL_CHARS
    notice = (
        f"\n\n... [output truncated: {omitted} of {len(output)} characters "
        "omitted] ...\n\n"
    )
    if log_path:
        hint = (
            f"\n\n[Full output saved to: {log_path}. Use the file read/search "
            "tools on that path if you need the omitted part.]"
        )
    else:
        hint = "\n\n[Full output could not be saved to a log file.]"
    return (
        output[:_TRUNCATED_HEAD_CHARS]
        + notice
        + output[-_TRUNCATED_TAIL_CHARS:]
        + hint
    )


class ShellTools:
    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name == RUN_COMMAND_TOOL

    def __init__(
        self,
        workspace_for: Callable[[object], WorkspaceLike | None],
        approval: ApprovalCallable | None = None,
    ) -> None:
        self._workspace_for = workspace_for
        self._approval = approval

    def get_openai_tools(self, _session: object) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": RUN_COMMAND_TOOL,
                    "description": _DESCRIPTION,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "The shell command to execute.",
                            },
                            "cwd": {
                                "type": "string",
                                "description": (
                                    "Working directory: relative to the "
                                    "workspace root, or an absolute path "
                                    "inside it. Must be an existing "
                                    "directory. Defaults to the workspace "
                                    "root."
                                ),
                            },
                            "timeout_ms": {
                                "type": "number",
                                "description": (
                                    "Time limit in milliseconds. Defaults to "
                                    "120000 (120s); values above 600000 "
                                    "(600s) are clamped."
                                ),
                            },
                            "description": {
                                "type": "string",
                                "description": (
                                    "Clear, concise 5-10 word description of "
                                    "what this command does."
                                ),
                            },
                        },
                        "required": ["command"],
                        "additionalProperties": False,
                    },
                },
            }
        ]

    def call(
        self,
        session: object,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        if tool_name != RUN_COMMAND_TOOL:
            return MCPToolResult(f"Unknown internal tool: {tool_name}", is_error=True)
        try:
            arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError as exc:
            return MCPToolResult(
                f"Invalid tool arguments (not JSON): {exc}",
                is_error=True,
            )
        if not isinstance(arguments, dict):
            return MCPToolResult(
                "Invalid tool arguments: expected a JSON object",
                is_error=True,
            )
        workspace = self._workspace_for(session)
        if workspace is None:
            return MCPToolResult(_NO_WORKSPACE_MESSAGE, is_error=True)
        try:
            command, cwd, timeout_seconds = self._validate(arguments, workspace)
        except (TypeError, ValueError) as exc:
            return MCPToolResult(str(exc), is_error=True)
        # call() 级 timeout 与 timeout_ms 取更小者生效。
        if timeout is not None:
            timeout_seconds = min(timeout_seconds, float(timeout))
        if self._approval is not None:
            request = {
                "action": "shell.run",
                "title": "Run command",
                "detail": command,
                "resource": _permission_resource(workspace, cwd, command),
                "diff": None,
            }
            try:
                self._approval(request, cancel, timeout_seconds)
            except RuntimeError as exc:
                return MCPToolResult(str(exc), is_error=True)
        return self._execute(command, cwd, timeout_seconds, cancel)

    @staticmethod
    def _validate(
        arguments: dict,
        workspace: WorkspaceLike,
    ) -> tuple[str, Path, float]:
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")
        cwd_raw = arguments.get("cwd")
        if cwd_raw is not None and not isinstance(cwd_raw, str):
            raise TypeError("cwd must be a string")
        if cwd_raw and cwd_raw.strip():
            # 越界由 workspace.resolve 抛 ValueError 子类, 消息直接给模型。
            cwd = workspace.resolve(cwd_raw.strip())
        else:
            cwd = workspace.root
        if not cwd.is_dir():
            raise ValueError(
                f"cwd is not an existing directory: {workspace.display(cwd)}"
            )
        timeout_ms = arguments.get("timeout_ms", _DEFAULT_TIMEOUT_MS)
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, (int, float)):
            raise TypeError("timeout_ms must be a number")
        if timeout_ms <= 0:
            raise ValueError("timeout_ms must be positive")
        timeout_ms = min(float(timeout_ms), float(_MAX_TIMEOUT_MS))
        description = arguments.get("description")
        if description is not None and not isinstance(description, str):
            raise TypeError("description must be a string")
        return command, cwd, timeout_ms / 1000.0

    @staticmethod
    def _execute(
        command: str,
        cwd: Path,
        timeout_seconds: float,
        cancel: threading.Event,
    ) -> MCPToolResult:
        started = time.monotonic()
        try:
            proc = _spawn(command, cwd)
        except OSError as exc:
            return MCPToolResult(f"Failed to start command: {exc}", is_error=True)
        chunks: list[str] = []
        lock = threading.Lock()
        reader = threading.Thread(
            target=_drain,
            args=(proc.stdout, chunks, lock),
            name="bas-shell-drain",
            daemon=True,
        )
        reader.start()

        deadline = started + timeout_seconds
        failure = ""  # "" | "cancelled" | "timeout"
        while proc.poll() is None:
            if cancel.is_set():
                failure = "cancelled"
                break
            if time.monotonic() >= deadline:
                failure = "timeout"
                break
            time.sleep(_POLL_INTERVAL_SECONDS)
        if failure:
            _terminate_process_tree(proc)
        # 进程组死亡后管道 EOF, reader 自然退出; Windows 上残留孙进程可能
        # 抓着管道不放, 限时 join 后带着已捕获的部分输出返回。
        reader.join(timeout=_READER_JOIN_SECONDS)
        duration = time.monotonic() - started
        with lock:
            output = "".join(chunks)

        if failure:
            if failure == "cancelled":
                reason = "Command was cancelled"
            else:
                reason = f"Command timed out after {timeout_seconds:.1f}s"
            tail = output[-_FAILURE_TAIL_CHARS:] if output else "(no output)"
            return MCPToolResult(
                f"{reason}; terminated the process group "
                f"(duration: {duration:.1f}s). Captured output tail:\n\n{tail}",
                is_error=True,
            )
        exit_code = proc.returncode
        text = (
            f"Exit code: {exit_code} (duration: {duration:.1f}s)"
            f"\n\n{_render_output(output)}"
        )
        return MCPToolResult(text, is_error=exit_code != 0)


__all__ = [
    "ApprovalCallable",
    "RUN_COMMAND_TOOL",
    "ShellTools",
    "WorkspaceLike",
]
