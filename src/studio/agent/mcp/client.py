"""精简 MCP 客户端: stdio(子进程) 与 streamable HTTP(URL 直连) 两种传输。

只实现 agent 需要的三个方法: initialize / tools/list / tools/call,
外加 initialized 通知。兼容官方 blender_mcp 与社区 blender-mcp 等任意
标准 MCP server:
  - stdio: 我们 spawn 子进程, 换行分隔 JSON-RPC(如 ``uvx blender-mcp``);
  - http:  server 由用户自行运行, 配置只填 URL
           (如 ``blender-mcp --transport http --port 8000`` -> ``http://127.0.0.1:8000/``)。

线程模型: stdio 用 reader 线程按 id 配对 Future; HTTP 为同步请求-响应。
所有阻塞调用(start / call_tool)都应发生在 agent 工作线程, 不碰主线程。
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

try:
    from ....logger import logger
except (ImportError, ValueError):  # Allow isolated loading in tests/tools.
    logger = logging.getLogger(__name__)

from .errors import UIMessage
from .http_session import SessionFactory, default_session_factory
from .runtime_env import command_basename, package_runner_family
from .windows_job import WindowsJob

if TYPE_CHECKING:
    from .runtime_env import MCPRuntime

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "blender-ai-studio-agent", "version": "1.0.0"}

# stdio 冷启动(uvx / npx 首次拉取依赖)的等待策略:
# 只要子进程还在往 stderr 输出, initialize 就继续等, 空闲超过 idle 才判失败;
# 无论如何不超过 total。热启动沿用调用方给的 timeout 作为 idle 上限。
COLD_START_IDLE_TIMEOUT = 180.0
STARTUP_TOTAL_TIMEOUT = 900.0
_STARTUP_POLL_INTERVAL = 0.5
_PROCESS_GRACEFUL_STOP_TIMEOUT = 0.75
_PROCESS_FORCE_STOP_TIMEOUT = 1.0
# Must cover the stderr join (0.2s) that _read_loop performs after EOF, or a
# healthy exit is misreported as a stuck reader.
_READER_JOIN_TIMEOUT = 0.5

# 冷启动前探测 PyPI 镜像索引页的超时 (connect, read); 只读响应头。
_PREFLIGHT_TIMEOUT = (5.0, 8.0)

# uv 因软件源问题失败时的 stderr 特征。403 有两种写法: 索引页被拒(resolver 的
# hint 行)与下载文件被拒; 两者都抓出地址, 提示里只显示 scheme://host。
_INDEX_FORBIDDEN_RE = re.compile(
    r"An index \((?P<index>https?://[^\s)]+)\) returned a 403"
    r"|\(403 Forbidden\) for url \((?P<url>https?://[^\s)]+)\)"
)
_NO_SOLUTION_RE = re.compile(r"No solution found when resolving")


def _windows_executable_dirs(env: dict[str, str]) -> list[Path]:
    """Return user-scoped executable dirs GUI-launched Blender may miss."""
    directories: list[Path] = []

    def add(raw: str | None) -> None:
        if raw:
            path = Path(raw).expanduser()
            if path not in directories:
                directories.append(path)

    add(env.get("UV_INSTALL_DIR"))
    add(env.get("XDG_BIN_HOME"))
    xdg_data_home = env.get("XDG_DATA_HOME")
    if xdg_data_home:
        add(str(Path(xdg_data_home).parent / "bin"))

    user_profile = env.get("USERPROFILE")
    if user_profile:
        user_root = Path(user_profile)
        add(str(user_root / ".local" / "bin"))
        add(str(user_root / ".cargo" / "bin"))  # uv installer before 0.5.
        add(str(user_root / "scoop" / "shims"))

    local_app_data = env.get("LOCALAPPDATA")
    if local_app_data:
        add(str(Path(local_app_data) / "Microsoft" / "WinGet" / "Links"))
    app_data = env.get("APPDATA")
    if app_data:
        add(str(Path(app_data) / "npm"))
    program_data = env.get("ProgramData") or env.get("PROGRAMDATA")
    if program_data:
        add(str(Path(program_data) / "chocolatey" / "bin"))
    return directories


def _resolve_executable(command: str, env: dict[str, str]) -> str:
    """Resolve an MCP command without relying solely on Blender's stale PATH."""
    command = command.strip()
    if not command:
        raise FileNotFoundError("MCP command is empty")

    resolved = shutil.which(command, path=env.get("PATH"))
    if resolved:
        return resolved

    checked: list[Path] = []
    if sys.platform == "win32":
        command_path = Path(command)
        names = [command_path.name]
        if not command_path.suffix:
            names = [f"{command_path.name}{suffix}" for suffix in (".exe", ".cmd", ".bat")]
        for directory in _windows_executable_dirs(env):
            for name in names:
                candidate = directory / name
                checked.append(candidate)
                if candidate.is_file():
                    logger.warning(
                        "[MCP] executable %r was absent from Blender PATH; resolved to %s",
                        command,
                        candidate,
                    )
                    return str(candidate)

    detail = f" Checked: {', '.join(str(path) for path in checked)}." if checked else ""
    hint = ""
    family = package_runner_family(command)
    if family == "uv":
        hint = (
            " Use 'Install uv' in the MCP tab (no restart needed), or install uv "
            "yourself and restart Blender, or set the server command to the "
            "absolute path of uvx.exe."
        )
    elif family == "node":
        hint = (
            " Use 'Install Node.js' in the MCP tab (no restart needed), or install "
            "Node.js yourself and restart Blender, or set the server command to "
            "the absolute path of npx."
        )
    raise FileNotFoundError(
        f"MCP executable {command!r} was not found in Blender's PATH.{detail}{hint}"
    )


class MCPError(Exception):
    """MCP 请求失败(进程退出 / 超时 / 协议错误)。message 面向用户展示。"""


class MCPServerStopped(MCPError):
    """Intentional lifecycle cancellation, not a server startup failure."""


@dataclass(frozen=True)
class MCPImage:
    data: str
    mime_type: str = "image/png"


@dataclass
class MCPToolResult:
    text: str
    is_error: bool = False
    images: list[MCPImage] = field(default_factory=list)


def _parse_tool_result(result: dict) -> MCPToolResult:
    """保留 tools/call 的文本和嵌入图片，供 Agent 做视觉反馈。"""
    parts: list[str] = []
    images: list[MCPImage] = []
    for item in result.get("content", ()):
        if not isinstance(item, dict):
            continue
        if item.get("type") == "text":
            parts.append(str(item.get("text", "")))
        elif item.get("type") == "image" and item.get("data"):
            images.append(
                MCPImage(
                    data=str(item["data"]),
                    mime_type=str(item.get("mimeType") or "image/png"),
                )
            )
        elif item.get("type") == "resource":
            resource = item.get("resource") or {}
            mime = str(resource.get("mimeType") or "")
            if mime.startswith("image/") and resource.get("blob"):
                images.append(MCPImage(data=str(resource["blob"]), mime_type=mime))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        else:
            parts.append(json.dumps(item, ensure_ascii=False))
    text = "\n".join(p for p in parts if p) or ("(image result)" if images else "(empty result)")
    return MCPToolResult(text=text, is_error=bool(result.get("isError", False)), images=images)


# 单个资源文本的上限; 超出部分截断并注明, 由模型按需再读。
_RESOURCE_TEXT_LIMIT = 60_000
_LIST_CHANGED_METHODS = {
    "notifications/tools/list_changed": "tools",
    "notifications/resources/list_changed": "resources",
    "notifications/prompts/list_changed": "prompts",
}


def _parse_resource_result(uri: str, result: dict) -> MCPToolResult:
    """``resources/read`` 的 contents: 文本原样 (加 uri / mime 头), 图片 blob 作图片, 其它 blob 只报大小。"""
    parts: list[str] = []
    images: list[MCPImage] = []
    for item in result.get("contents", ()):
        if not isinstance(item, dict):
            continue
        item_uri = str(item.get("uri") or uri)
        mime = str(item.get("mimeType") or "")
        header = f"[{item_uri}" + (f" · {mime}" if mime else "") + "]"
        if isinstance(item.get("text"), str):
            text = item["text"]
            if len(text) > _RESOURCE_TEXT_LIMIT:
                text = text[:_RESOURCE_TEXT_LIMIT] + f"\n… (truncated, {len(item['text']) - _RESOURCE_TEXT_LIMIT} more characters)"
            parts.append(f"{header}\n{text}")
        elif item.get("blob"):
            blob = str(item["blob"])
            if mime.startswith("image/"):
                images.append(MCPImage(data=blob, mime_type=mime))
                parts.append(f"{header} (image attached)")
            else:
                # base64: 每 4 字符 3 字节, 去掉末尾 '=' 填充。
                decoded_size = len(blob) * 3 // 4 - blob.count("=")
                parts.append(f"{header} (binary, about {decoded_size} bytes; not shown)")
        else:
            parts.append(header + " (empty)")
    text = "\n\n".join(parts) or f"[{uri}] (no contents)"
    return MCPToolResult(text=text, images=images)


def _parse_prompt_result(name: str, result: dict) -> MCPToolResult:
    """``prompts/get`` 的 messages 渲染成 ``role: text`` 行; 嵌入图片作图片结果。"""
    lines: list[str] = []
    images: list[MCPImage] = []
    description = str(result.get("description") or "").strip()
    if description:
        lines.append(f"[prompt {name}] {description}")
    for message in result.get("messages", ()):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "user")
        content = message.get("content")
        blocks = content if isinstance(content, list) else [content]
        for block in blocks:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                lines.append(f"{role}: {block.get('text', '')}")
            elif block.get("type") == "image" and block.get("data"):
                images.append(MCPImage(data=str(block["data"]), mime_type=str(block.get("mimeType") or "image/png")))
                lines.append(f"{role}: (image attached)")
            elif block.get("type") == "resource":
                lines.append(f"{role}: {json.dumps(block.get('resource') or {}, ensure_ascii=False)}")
    text = "\n".join(lines) or f"[prompt {name}] (no messages)"
    return MCPToolResult(text=text, images=images)


class MCPServerBase:
    """两种传输共用的握手与工具调用。status: stopped -> starting -> ready | error"""

    def __init__(self, name: str):
        self.name = name
        self.status = "stopped"
        self.error_message = ""
        self.tools: list[dict] = []
        # initialize 回传的服务端能力; resources / prompts 只在声明了对应能力时才拉取。
        self.server_capabilities: dict = {}
        self.resources: list[dict] = []
        self.resource_templates: list[dict] = []
        self.prompts: list[dict] = []
        # 服务端 ``notifications/*/list_changed`` 只做标记: 读线程不能再向自己发请求,
        # 由 manager 在下一次取工具表时 (工作线程) 调 refresh_pending() 重新拉取。
        self._refresh_pending: set[str] = set()
        self._refresh_lock = threading.Lock()
        # 用户手动停止的 server 不参与 ensure_started_async 的自动拉起。
        self.user_stopped = False
        # 启动期间给 UI 的一行进度(最近一条 stderr / 阶段说明); ready 后清空。
        self.progress = ""
        self.started_at = 0.0
        # stdio 首次通过 uvx/npx 启动(需下载依赖)时为 True; HTTP 传输恒为 False。
        self.cold_start = False
        # 面向用户的定向提示(软件源被拒等), 比 stderr 尾部更可操作; UI 侧翻译。
        # 每次 start() 清空, 启动前探测与失败分类都可能写入。
        self.hint: UIMessage | None = None
        # Manager shutdown may race an asynchronous start.  The event is set
        # before transport teardown so a preflight that finishes late cannot
        # spawn a new process while Blender is exiting.
        self._stop_requested = threading.Event()

    def prepare_start(self) -> None:
        """Allow a manager-owned start after a previous stop or failed attempt."""

        self._stop_requested.clear()

    def request_stop(self) -> None:
        """Make an in-flight or not-yet-entered start cancel itself.

        The caller owns the teardown and must follow up with ``stop()``; the
        cancelled start thread only records the outcome.
        """

        self._stop_requested.set()

    def _check_start_cancelled(self) -> None:
        if self._stop_requested.is_set():
            raise MCPServerStopped(f"MCP server '{self.name}' startup cancelled")

    def _finish_cancelled_start(self, started_at: float) -> None:
        # No stop() here: the thread that requested the stop reaps the process
        # (``_spawn`` re-checks the flag under the lifecycle lock, so nothing can
        # be spawned after it), and doing it twice lets this daemon thread win
        # the teardown race while the shutting-down main thread moves on.
        self.error_message = ""
        self.progress = ""
        self.hint = None
        self.status = "stopped"
        logger.info(
            "[MCP:%s] startup cancelled elapsed=%.2fs",
            self.name,
            time.monotonic() - started_at,
        )

    # 子类实现 ---------------------------------------------------------
    def _connect(self) -> None:
        """建立底层通道(spawn 子进程 / 无操作)。"""

    def _failure_hint(self) -> UIMessage | None:
        """从传输层的诊断信息里识别已知失败原因; 认不出返回 None。"""
        return None

    def request(
        self,
        method: str,
        params: dict | None = None,
        timeout: float = 60.0,
        total_timeout: float | None = None,
    ) -> dict:
        raise NotImplementedError

    def notify(self, method: str, params: dict | None = None) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def _diagnostic_detail(self) -> str:
        """Return a short transport-specific detail for startup errors."""
        return ""

    def _initialize(self, timeout: float) -> dict:
        """发送 initialize 并等待。子类可放宽等待策略(如冷启动安装依赖)。"""
        return self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": CLIENT_INFO,
            },
            timeout=timeout,
        )

    # 共用 --------------------------------------------------------------
    def start(self, timeout: float = 60.0) -> None:
        """连接并完成握手 + 工具发现。阻塞, 需在后台线程调用。"""
        if self.status in ("starting", "ready"):
            logger.debug(
                "[MCP:%s] start ignored because status=%s",
                self.name,
                self.status,
            )
            return
        if self._stop_requested.is_set():
            self.status = "stopped"
            logger.debug("[MCP:%s] start skipped because stop was requested", self.name)
            return
        started_at = time.monotonic()
        self.started_at = started_at
        stage = "connect"
        self.status = "starting"
        self.error_message = ""
        self.progress = ""
        self.hint = None
        logger.info(
            "[MCP:%s] startup begin transport=%s timeout=%.0fs",
            self.name,
            type(self).__name__,
            timeout,
        )
        try:
            self._check_start_cancelled()
            self._connect()
            self._check_start_cancelled()
            stage = "initialize"
            logger.info(
                "[MCP:%s] connected; sending initialize (timeout=%.0fs)",
                self.name,
                timeout,
            )
            initialized = self._initialize(timeout)
            capabilities = initialized.get("capabilities") if isinstance(initialized, dict) else None
            self.server_capabilities = dict(capabilities) if isinstance(capabilities, dict) else {}
            self._check_start_cancelled()
            logger.debug("[MCP:%s] initialize completed", self.name)
            stage = "notifications/initialized"
            self.notify("notifications/initialized")
            self._check_start_cancelled()
            stage = "tools/list"
            logger.info(
                "[MCP:%s] initialized; requesting tools/list (timeout=%.0fs)",
                self.name,
                timeout,
            )
            self.refresh_tools(timeout)
            self._check_start_cancelled()
            # resources / prompts 是可选能力: 拉取失败只记日志, 不影响 ready。
            stage = "resources/list"
            self._refresh_optional("resources", timeout)
            self._check_start_cancelled()
            stage = "prompts/list"
            self._refresh_optional("prompts", timeout)
            self.progress = ""
            self.status = "ready"
            self._check_start_cancelled()
            logger.info(
                "[MCP:%s] ready tools=%d resources=%d prompts=%d elapsed=%.2fs",
                self.name,
                len(self.tools),
                len(self.resources) + len(self.resource_templates),
                len(self.prompts),
                time.monotonic() - started_at,
            )
        except MCPServerStopped:
            self._finish_cancelled_start(started_at)
        except Exception as e:
            # stop() may win the race between a cancellation check and the
            # next transport operation.  In that case the transport can raise
            # a plain MCPError ("not running"); it is still an intentional
            # cancellation and must not become a startup-failed traceback.
            if self._stop_requested.is_set():
                self._finish_cancelled_start(started_at)
                return
            detail = self._diagnostic_detail()
            message = f"{stage} failed: {type(e).__name__}: {e}"
            if detail and detail not in message:
                message = f"{message} | stderr: {detail}"
            self.error_message = message
            self.status = "error"
            # 认出已知原因就覆盖启动前探测留下的提示; 认不出则保留它。
            hint = self._failure_hint()
            if hint is not None:
                self.hint = hint
            logger.exception(
                "[MCP:%s] startup failed stage=%s elapsed=%.2fs: %s",
                self.name,
                stage,
                time.monotonic() - started_at,
                message,
            )
            self.stop()

    def call_tool(self, tool_name: str, arguments: dict, timeout: float = 120.0) -> MCPToolResult:
        """调用工具并保留文本及图片结果。"""
        result = self.request(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
            timeout=timeout,
        )
        return _parse_tool_result(result)

    # 资源 / 提示模板 ----------------------------------------------------
    def supports(self, capability: str) -> bool:
        """服务端在 initialize 里是否声明了 ``resources`` / ``prompts`` 等能力。"""
        return isinstance(self.server_capabilities.get(capability), dict)

    def refresh_tools(self, timeout: float = 30.0) -> None:
        result = self.request("tools/list", {}, timeout=timeout)
        self.tools = list(result.get("tools", ()))

    def refresh_resources(self, timeout: float = 30.0) -> None:
        result = self.request("resources/list", {}, timeout=timeout)
        self.resources = list(result.get("resources", ()))
        try:
            templates = self.request("resources/templates/list", {}, timeout=timeout)
        except MCPError:
            templates = {}
        self.resource_templates = list(templates.get("resourceTemplates", ()))

    def refresh_prompts(self, timeout: float = 30.0) -> None:
        result = self.request("prompts/list", {}, timeout=timeout)
        self.prompts = list(result.get("prompts", ()))

    def _refresh_optional(self, kind: str, timeout: float) -> None:
        if not self.supports(kind):
            return
        try:
            if kind == "resources":
                self.refresh_resources(timeout)
            else:
                self.refresh_prompts(timeout)
        except MCPError as exc:
            logger.warning("[MCP:%s] %s/list failed; continuing without them: %s", self.name, kind, exc)

    def mark_list_changed(self, kind: str) -> None:
        """记下服务端的 list_changed 通知; ``refresh_pending`` 在工作线程处理。"""
        if kind in {"tools", "resources", "prompts"}:
            with self._refresh_lock:
                self._refresh_pending.add(kind)

    def refresh_pending(self, timeout: float = 15.0) -> bool:
        """重新拉取被 list_changed 标记的清单; 返回是否有任何清单变了。"""
        with self._refresh_lock:
            pending, self._refresh_pending = self._refresh_pending, set()
        if not pending or self.status != "ready":
            return False
        changed = False
        for kind in ("tools", "resources", "prompts"):
            if kind not in pending:
                continue
            try:
                if kind == "tools":
                    self.refresh_tools(timeout)
                else:
                    self._refresh_optional(kind, timeout)
                changed = True
            except MCPError as exc:
                logger.warning("[MCP:%s] %s/list refresh failed: %s", self.name, kind, exc)
        return changed

    def read_resource(self, uri: str, timeout: float = 60.0) -> MCPToolResult:
        """``resources/read``: 文本内容拼成一段, 图片 blob 作为图片结果。"""
        result = self.request("resources/read", {"uri": uri}, timeout=timeout)
        return _parse_resource_result(uri, result)

    def get_prompt(self, name: str, arguments: dict, timeout: float = 60.0) -> MCPToolResult:
        """``prompts/get``: 把模板消息渲染成 ``role: text`` 行。"""
        result = self.request("prompts/get", {"name": name, "arguments": arguments}, timeout=timeout)
        return _parse_prompt_result(name, result)


class MCPServerProcess(MCPServerBase):
    """stdio 传输: 一个 MCP server 子进程的生命周期与请求通道。"""

    def __init__(
        self,
        name: str,
        command: str,
        args: tuple[str, ...] = (),
        env: dict[str, str] | None = None,
        runtime: "MCPRuntime | None" = None,
        session_factory: SessionFactory | None = None,
    ):
        super().__init__(name)
        self.command = command
        self.args = tuple(args)
        self.env = dict(env or {})
        # 代理 / 镜像 / 私有目录注入; None 时退回 os.environ + server env。
        self.runtime = runtime
        # 启动前探测镜像用的 HTTP 会话(带插件代理快照); 测试注入假对象。
        self.session_factory = session_factory or default_session_factory
        # 启动前探测被拒的 PyPI 镜像地址; 非空时本次 spawn 不注入该镜像。
        self._mirror_rejected = ""

        self._proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._stderr_reader: threading.Thread | None = None
        self._job: WindowsJob | None = None
        self._lifecycle_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[int, Future] = {}
        self._id_counter = 0
        self._stderr_lock = threading.Lock()
        self._stderr_tail: deque[str] = deque(maxlen=20)
        self._last_stderr_at = 0.0

    def _connect(self) -> None:
        # 冷启动的说明文字由面板按 cold_start 标志自行(翻译后)绘制, 这里只记状态。
        self._check_start_cancelled()
        self.cold_start = self._detect_cold_start()
        # 热启动不联网(uvx 环境已在缓存里), 只有冷启动值得先探一次镜像。
        self._mirror_rejected = self._preflight_pypi_mirror() if self.cold_start else ""
        self._check_start_cancelled()
        self._spawn()

    def _preflight_pypi_mirror(self) -> str:
        """冷启动前探测 PyPI 镜像的索引页(``/mcp/``: uvx 拉起任何 MCP server 都要它)。

        镜像明确拒绝(403)或自身出错(5xx)时返回其地址: 本次 spawn 改为直连官方源,
        并给面板一条提示——uv 遇到这两类状态会直接放弃, 不会自己回落。
        连不上 / 超时 / 401 不算: 官方源未必更好, 私有索引可能只是我们没带凭据。
        """
        if self.runtime is None or package_runner_family(self.command) != "uv":
            return ""
        index = self.runtime.mirrors()["pypi_index_url"].rstrip("/")
        if not index:
            return ""
        url = f"{index}/mcp/"
        try:
            response = self.session_factory().get(url, stream=True, timeout=_PREFLIGHT_TIMEOUT)
            try:
                status = int(response.status_code)
            finally:
                response.close()
        except Exception as exc:
            logger.info("[MCP:%s] PyPI mirror preflight %s failed: %s", self.name, url, exc)
            return ""
        if status != 403 and status < 500:
            logger.debug("[MCP:%s] PyPI mirror preflight %s -> HTTP %s", self.name, url, status)
            return ""
        logger.warning(
            "[MCP:%s] PyPI mirror %s answered HTTP %s; spawning without the mirror",
            self.name,
            url,
            status,
        )
        self.hint = UIMessage(
            "Package index {index} answered HTTP {status}; this start uses the official "
            "PyPI instead. If it keeps happening, switch the package source preset.",
            {"index": index, "status": status},
        )
        return index

    def _failure_hint(self) -> UIMessage | None:
        with self._stderr_lock:
            text = "\n".join(self._stderr_tail)
        match = _INDEX_FORBIDDEN_RE.search(text)
        if match:
            parts = urlsplit(match.group("index") or match.group("url"))
            return UIMessage(
                "Package index {index} rejected the request (HTTP 403). Switch the "
                "package source preset (for example Official sources) and start the "
                "server again.",
                {"index": f"{parts.scheme}://{parts.netloc}"},
            )
        if _NO_SOLUTION_RE.search(text):
            return UIMessage(
                "Dependency resolution failed; the package index may be incomplete or "
                "out of date. Switch the package source preset and start the server again."
            )
        return None

    def _detect_cold_start(self) -> bool:
        """首次通过 uvx/npx 启动: 私有缓存目录还不存在或为空。

        只有真正按需拉包的 runner 才算; 裸 ``node server.js`` / ``uv run`` 不下载。
        """
        if self.runtime is None:
            return False
        base = command_basename(self.command)
        if base not in ("uvx", "npx"):
            return False
        cache_dir = self.runtime.uv_cache_dir if base == "uvx" else self.runtime.npm_cache_dir
        try:
            return not any(cache_dir.iterdir())
        except OSError:
            return True

    def _initialize(self, timeout: float) -> dict:
        idle_timeout = max(timeout, COLD_START_IDLE_TIMEOUT) if self.cold_start else timeout
        return self.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": CLIENT_INFO,
            },
            timeout=idle_timeout,
            total_timeout=STARTUP_TOTAL_TIMEOUT,
        )

    def _process_env(self) -> dict[str, str]:
        if self.runtime is not None:
            return self.runtime.build_env(self.env, pypi_mirror=not self._mirror_rejected)
        env = os.environ.copy()
        env.update({str(k): str(v) for k, v in self.env.items()})
        return env

    def _resolve_spawn_executable(self, env: dict[str, str]) -> str:
        """用户在运行时面板选定的 uvx/npx 副本优先, 其次才按 PATH 查找。"""
        if self.runtime is not None:
            selected = self.runtime.resolve_command(self.command)
            if selected:
                return selected
        return _resolve_executable(self.command, env)

    def _spawn(self) -> None:
        self._check_start_cancelled()
        env = self._process_env()
        executable = self._resolve_spawn_executable(env)
        executable_dir = str(Path(executable).parent)
        current_path = env.get("PATH", "")
        if executable != self.command and executable_dir not in current_path.split(os.pathsep):
            env["PATH"] = os.pathsep.join(part for part in (executable_dir, current_path) if part)
        with self._stderr_lock:
            self._stderr_tail.clear()
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        logger.info(
            "[MCP:%s] spawning command=%r args=%r env_keys=%s",
            self.name,
            executable,
            self.args,
            sorted(self.env),
        )
        with self._lifecycle_lock:
            self._check_start_cancelled()
            proc = subprocess.Popen(
                [executable, *self.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,  # 行缓冲
                **kwargs,
            )
            self._proc = proc
            try:
                self._job = WindowsJob.attach(proc.pid)
            except OSError as exc:
                # Some hosts place Blender in a restrictive parent job.  MCP
                # can still run; shutdown falls back to the direct process.
                self._job = None
                logger.warning(
                    "[MCP:%s] could not assign process tree to a Windows Job: %s",
                    self.name,
                    exc,
                )
            logger.info(
                "[MCP:%s] process spawned pid=%s job=%s",
                self.name,
                proc.pid,
                self._job is not None,
            )
            self._stderr_reader = threading.Thread(
                target=self._read_stderr_loop,
                args=(proc,),
                name=f"mcp-stderr-{self.name}",
                daemon=True,
            )
            self._stderr_reader.start()
            self._reader = threading.Thread(
                target=self._read_loop,
                args=(proc,),
                name=f"mcp-reader-{self.name}",
                daemon=True,
            )
            self._reader.start()

    # ------------------------------------------------------------------
    def _read_loop(self, proc: subprocess.Popen) -> None:
        if proc.stdout is None:
            return
        reader_error: Exception | None = None
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    logger.warning(
                        "[MCP:%s][stdout] ignored non-JSON line: %s",
                        self.name,
                        line[:1000],
                    )
                    continue
                if not isinstance(message, dict):
                    logger.warning(
                        "[MCP:%s][stdout] ignored non-object JSON-RPC message: %s",
                        self.name,
                        line[:1000],
                    )
                    continue
                self._dispatch(message)
        except (OSError, ValueError) as exc:
            reader_error = exc
            if self._proc is proc:
                logger.exception("[MCP:%s] stdout reader failed: %s", self.name, exc)
        stderr_reader = self._stderr_reader
        if stderr_reader is not None and stderr_reader is not threading.current_thread():
            stderr_reader.join(timeout=0.2)
        # stdout EOF can arrive a moment before the OS reports the exit code.
        try:
            return_code: int | None = proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            return_code = None
        detail = self._diagnostic_detail()
        if reader_error is not None:
            message = f"MCP server '{self.name}' stdout reader failed: {reader_error}"
        else:
            message = f"MCP server '{self.name}' exited"
            if return_code is not None:
                message += f" with code {return_code}"
        if detail:
            message += f": {detail}"
        # If this process is still current, the exit was not initiated by stop().
        if self._proc is proc:
            logger.error("[MCP:%s] %s", self.name, message)
            if self.status == "ready":
                self.error_message = message
                self.status = "error"
        else:
            logger.debug("[MCP:%s] process stopped", self.name)
        self._fail_pending(MCPError(message))

    def _read_stderr_loop(self, proc: subprocess.Popen) -> None:
        if proc.stderr is None:
            return
        try:
            for raw_line in proc.stderr:
                line = raw_line.rstrip("\r\n")
                if not line.strip():
                    continue
                line = line[:4000]
                with self._stderr_lock:
                    self._stderr_tail.append(line)
                    self._last_stderr_at = time.monotonic()
                if self.status == "starting" and self._proc is proc:
                    self.progress = line.strip()[:200]
                logger.info("[MCP:%s][stderr] %s", self.name, line)
        except (OSError, ValueError) as exc:
            if self._proc is proc:
                logger.exception("[MCP:%s] stderr reader failed: %s", self.name, exc)

    def _diagnostic_detail(self) -> str:
        with self._stderr_lock:
            lines = list(self._stderr_tail)[-3:]
        detail = " | ".join(lines)
        return detail[-1500:]

    def _dispatch(self, message: dict) -> None:
        msg_id = message.get("id")
        if msg_id is None:
            method = str(message.get("method", ""))
            if method == "notifications/message":
                params = message.get("params") or {}
                if not isinstance(params, dict):
                    params = {"data": params}
                level = str(params.get("level", "info")).lower()
                log_method = {
                    "debug": logger.debug,
                    "info": logger.info,
                    "notice": logger.info,
                    "warning": logger.warning,
                    "error": logger.error,
                    "critical": logger.critical,
                    "alert": logger.critical,
                    "emergency": logger.critical,
                }.get(level, logger.info)
                log_method(
                    "[MCP:%s][%s] %s",
                    self.name,
                    params.get("logger") or "server",
                    params.get("data", ""),
                )
            elif method in _LIST_CHANGED_METHODS:
                # 读线程只做标记, 由工作线程在下次取工具表时重新拉取。
                self.mark_list_changed(_LIST_CHANGED_METHODS[method])
                logger.info("[MCP:%s] %s list changed; refresh pending", self.name, _LIST_CHANGED_METHODS[method])
            else:
                logger.debug(
                    "[MCP:%s] notification method=%s",
                    self.name,
                    method or "<missing>",
                )
            return
        with self._pending_lock:
            future = self._pending.pop(msg_id, None)
        if future is None:
            logger.warning(
                "[MCP:%s] response for unknown request id=%s",
                self.name,
                msg_id,
            )
            return
        if "error" in message:
            error = message["error"] or {}
            error_message = (
                str(error.get("message", "unknown MCP error"))
                if isinstance(error, dict)
                else str(error)
            )
            logger.error(
                "[MCP:%s] request id=%s failed: %s",
                self.name,
                msg_id,
                error_message,
            )
            future.set_exception(MCPError(error_message))
        else:
            future.set_result(message.get("result", {}))

    def _fail_pending(self, exc: Exception) -> None:
        with self._pending_lock:
            pending, self._pending = self._pending, {}
        for future in pending.values():
            if not future.done():
                future.set_exception(exc)

    def request_stop(self) -> None:
        super().request_stop()
        self._fail_pending(MCPServerStopped(f"MCP server '{self.name}' stopped"))

    # ------------------------------------------------------------------
    def _write(self, obj: dict) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise MCPError(f"MCP server '{self.name}' is not running")
        payload = json.dumps(obj, ensure_ascii=False)
        with self._write_lock:
            try:
                proc.stdin.write(payload + "\n")
                proc.stdin.flush()
            except (OSError, ValueError) as e:
                raise MCPError(f"MCP server '{self.name}' write failed: {e}") from e

    def request(
        self,
        method: str,
        params: dict | None = None,
        timeout: float = 60.0,
        total_timeout: float | None = None,
    ) -> dict:
        """发送请求并等待响应。

        ``total_timeout`` 为 None 时 ``timeout`` 是硬超时; 否则 ``timeout`` 是
        "空闲超时"——子进程每输出一行 stderr 都会刷新计时(依赖安装中的
        uvx/npx 会持续输出), 直到累计达到 ``total_timeout``。
        """
        with self._pending_lock:
            self._id_counter += 1
            msg_id = self._id_counter
            future: Future = Future()
            self._pending[msg_id] = future
        message = {"jsonrpc": "2.0", "id": msg_id, "method": method}
        if params is not None:
            message["params"] = params
        try:
            logger.debug(
                "[MCP:%s] request id=%s method=%s timeout=%.0fs total=%s",
                self.name,
                msg_id,
                method,
                timeout,
                f"{total_timeout:.0f}s" if total_timeout else "-",
            )
            self._write(message)
            if total_timeout is None:
                result = future.result(timeout=timeout)
            else:
                result = self._wait_with_activity(future, timeout, total_timeout)
            logger.debug(
                "[MCP:%s] response id=%s method=%s",
                self.name,
                msg_id,
                method,
            )
            return result
        except FutureTimeoutError as e:
            with self._pending_lock:
                self._pending.pop(msg_id, None)
            logger.error(
                "[MCP:%s] request timed out id=%s method=%s timeout=%.0fs: %s",
                self.name,
                msg_id,
                method,
                timeout,
                e,
            )
            reason = str(e) or f"after {timeout:.0f}s"
            raise MCPError(f"MCP '{method}' timed out {reason}") from e

    def _wait_with_activity(self, future: Future, idle_timeout: float, total_timeout: float):
        sent_at = time.monotonic()
        while True:
            try:
                return future.result(timeout=_STARTUP_POLL_INTERVAL)
            except FutureTimeoutError:
                pass
            now = time.monotonic()
            elapsed = now - sent_at
            if elapsed >= total_timeout:
                raise FutureTimeoutError(
                    f"after {elapsed:.0f}s (startup limit {total_timeout:.0f}s)"
                )
            with self._stderr_lock:
                last_activity = max(sent_at, self._last_stderr_at)
            idle = now - last_activity
            if idle >= idle_timeout:
                hint = (
                    " while installing dependencies; check the network settings"
                    if self.cold_start
                    else ""
                )
                raise FutureTimeoutError(
                    f"after {idle:.0f}s without output from the server{hint}"
                )

    def notify(self, method: str, params: dict | None = None) -> None:
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._write(message)

    def stop(self) -> None:
        self.request_stop()
        with self._lifecycle_lock:
            proc, self._proc = self._proc, None
            job, self._job = self._job, None
            reader, self._reader = self._reader, None
            stderr_reader, self._stderr_reader = self._stderr_reader, None
        if proc is None:
            if job is not None:
                try:
                    job.close()
                except OSError as exc:
                    logger.warning("[MCP:%s] closing Windows Job failed: %s", self.name, exc)
            if self.status != "error":
                self.status = "stopped"
            return
        logger.info(
            "[MCP:%s] stopping process pid=%s status=%s",
            self.name,
            proc.pid,
            self.status,
        )
        try:
            if proc.stdin:
                proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            proc.wait(timeout=_PROCESS_GRACEFUL_STOP_TIMEOUT)
        except subprocess.TimeoutExpired:
            terminated_tree = False
            if job is not None:
                try:
                    job.terminate()
                    terminated_tree = True
                except OSError as exc:
                    logger.warning(
                        "[MCP:%s] terminating Windows Job failed: %s",
                        self.name,
                        exc,
                    )
            if not terminated_tree:
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                proc.wait(timeout=_PROCESS_FORCE_STOP_TIMEOUT)
            except subprocess.TimeoutExpired:
                logger.warning(
                    "[MCP:%s] forced stop timed out; killing pid=%s",
                    self.name,
                    proc.pid,
                )
                try:
                    proc.kill()
                    proc.wait(timeout=_PROCESS_FORCE_STOP_TIMEOUT)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        except OSError:
            pass
        finally:
            if job is not None:
                try:
                    job.close()
                except OSError as exc:
                    logger.warning("[MCP:%s] closing Windows Job failed: %s", self.name, exc)
            current_thread = threading.current_thread()
            for thread in (reader, stderr_reader):
                if thread is not None and thread is not current_thread:
                    thread.join(timeout=_READER_JOIN_TIMEOUT)
            for stream, thread in (
                (proc.stdout, reader),
                (proc.stderr, stderr_reader),
            ):
                if stream is None:
                    continue
                # Closing a buffered pipe while another thread is blocked in
                # read() waits on the buffer lock and would turn this bounded
                # stop into an unbounded hang.  Leave the stream open; it is
                # released when the Popen object is collected or Blender exits.
                if thread is not None and thread.is_alive():
                    logger.warning(
                        "[MCP:%s] pipe reader %s is still blocked; leaving its stream open",
                        self.name,
                        thread.name,
                    )
                    continue
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        if self.status != "error":
            self.status = "stopped"


class MCPServerHttp(MCPServerBase):
    """streamable HTTP 传输: 直连用户自行运行的 MCP server(只需配 URL)。

    官方 blender_mcp 用 ``blender-mcp --transport http --port 8000`` 即可暴露
    ``http://127.0.0.1:8000/``。注意 Blender extension 监听的 9876 是它的内部
    TCP 桥, 不是 MCP 端点, 不能直接填在这里。

    实现为无状态请求-响应(server 端 stateless_http 兼容; 有状态 server 依赖
    initialize 返回的 mcp-session-id, 这里会透传)。
    """

    def __init__(self, name: str, url: str, headers: dict[str, str] | None = None):
        super().__init__(name)
        self.url = url
        self.headers = dict(headers or {})
        self._session_id: str | None = None
        self._id_counter = 0
        self._lock = threading.Lock()

    def _connect(self) -> None:
        self._session_id = None

    def _post(self, message: dict, timeout: float) -> dict | None:
        import requests
        from ....network import get_session

        headers = {
            "Content-Type": "application/json",
            # streamable HTTP 规范要求同时接受 json 与 SSE
            "Accept": "application/json, text/event-stream",
            **self.headers,
        }
        if self._session_id:
            headers["mcp-session-id"] = self._session_id
            headers["MCP-Protocol-Version"] = PROTOCOL_VERSION
        try:
            with get_session() as session:
                response = session.post(
                    self.url,
                    headers=headers,
                    json=message,
                    timeout=timeout,
                )
        except requests.RequestException as e:
            raise MCPError(f"MCP server '{self.name}' unreachable: {e}") from e
        if response.status_code in (202, 204):
            return None  # 通知被接受, 无响应体
        if response.status_code != 200:
            raise MCPError(f"MCP server '{self.name}' HTTP {response.status_code}: {response.text[:300]}")
        session_id = response.headers.get("mcp-session-id")
        if session_id:
            self._session_id = session_id

        content_type = response.headers.get("Content-Type", "")
        if "text/event-stream" in content_type:
            # SSE 流: 取最后一个 data 事件作为响应(请求-响应语义下即最终结果)
            payload = None
            for raw_line in response.text.splitlines():
                raw_line = raw_line.strip()
                if raw_line.startswith("data:"):
                    data = raw_line[len("data:"):].strip()
                    if data:
                        try:
                            payload = json.loads(data)
                        except ValueError:
                            continue
            if payload is None:
                raise MCPError(f"MCP server '{self.name}' returned an empty SSE stream")
            return payload
        try:
            return response.json()
        except ValueError as e:
            raise MCPError(f"MCP server '{self.name}' returned non-JSON response") from e

    def request(
        self,
        method: str,
        params: dict | None = None,
        timeout: float = 60.0,
        total_timeout: float | None = None,
    ) -> dict:
        # HTTP 没有"安装依赖"阶段, total_timeout 仅为接口对齐。
        with self._lock:
            self._id_counter += 1
            msg_id = self._id_counter
        message = {"jsonrpc": "2.0", "id": msg_id, "method": method}
        if params is not None:
            message["params"] = params
        reply = self._post(message, timeout)
        if reply is None:
            raise MCPError(f"MCP '{method}' got no response")
        if "error" in reply:
            error = reply["error"] or {}
            raise MCPError(str(error.get("message", "unknown MCP error")))
        return reply.get("result", {})

    def notify(self, method: str, params: dict | None = None) -> None:
        message: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        try:
            self._post(message, timeout=10.0)
        except MCPError:
            pass  # 通知失败不致命(部分无状态 server 不受理独立通知)

    def stop(self) -> None:
        self.request_stop()
        self._session_id = None
        if self.status != "error":
            self.status = "stopped"
