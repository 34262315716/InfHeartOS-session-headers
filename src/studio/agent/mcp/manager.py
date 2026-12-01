"""多 MCP server 管理: 启动、工具聚合(转 OpenAI tools 格式)、调用路由。

工具名对模型暴露为 ``{server}__{tool}``(OpenAI 函数名只允许 [A-Za-z0-9_-]),
调用时按前缀路由回对应 server。
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import threading
import time
from urllib.parse import urlsplit

from ..attachments import file_param_descriptors
from .client import MCPError, MCPServerBase, MCPServerHttp, MCPServerProcess, MCPToolResult
from .runtime_env import MCPRuntime

try:
    from ....logger import logger
except (ImportError, ValueError):  # Allow isolated loading in tests/tools.
    logger = logging.getLogger(__name__)

_NAME_SANITIZER = re.compile(r"[^A-Za-z0-9_-]")
_SEPARATOR = "__"
_START_THREAD_SHUTDOWN_TIMEOUT = 0.75


def _sanitize(name: str) -> str:
    return _NAME_SANITIZER.sub("_", name)


def _is_loopback_url(url: str) -> bool:
    hostname = (urlsplit(url).hostname or "").rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


class MCPManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._servers: dict[str, MCPServerBase] = {}
        # Configured but disabled servers are never built or started; they are
        # kept by name so the UI can list them with an enable toggle.
        self._disabled: dict[str, dict] = {}
        self._trusted_annotations: dict[str, bool] = {}
        self._start_threads: dict[str, threading.Thread] = {}
        self._shutdown = False
        self.runtime: MCPRuntime | None = None

    def _build_server(self, name: str, entry: dict) -> MCPServerBase:
        """url 条目 -> streamable HTTP 直连; command 条目 -> stdio 子进程。"""
        url = str(entry.get("url", "")).strip()
        if url:
            return MCPServerHttp(name=name, url=url, headers=entry.get("headers") or {})
        return MCPServerProcess(
            name=name,
            command=str(entry.get("command", "")),
            args=tuple(str(a) for a in entry.get("args", ())),
            env=entry.get("env") or {},
            runtime=self.runtime,
        )

    # ------------------------------------------------------------------
    def configure(
        self,
        server_configs: dict[str, dict],
        runtime: MCPRuntime | None = None,
    ) -> None:
        """按配置重建 server 集合(不自动启动)。已存在的同名 server 保留连接。

        ``runtime`` 变化会同步到保留下来的 stdio server, 下次 spawn 即生效。
        """
        with self._lock:
            if self._shutdown:
                logger.debug("[MCP] ignoring configuration after manager shutdown")
                return
            if runtime is not None:
                self.runtime = runtime
                for server in self._servers.values():
                    if isinstance(server, MCPServerProcess):
                        server.runtime = runtime
            wanted = {
                name: entry
                for name, entry in server_configs.items()
                if entry.get("enabled", True)
            }
            self._disabled = {
                name: entry
                for name, entry in server_configs.items()
                if name not in wanted
            }
            self._trusted_annotations = {
                name: entry.get("trust_annotations") is True
                for name, entry in server_configs.items()
            }
            for name in list(self._servers):
                if name not in wanted:
                    logger.info("[MCP:%s] removed from configuration", name)
                    self._servers.pop(name).stop()
            for name, entry in wanted.items():
                if name in self._servers:
                    logger.debug("[MCP:%s] preserving configured server", name)
                    continue
                self._servers[name] = self._build_server(name, entry)
                logger.info(
                    "[MCP:%s] configured transport=%s",
                    name,
                    "http" if str(entry.get("url", "")).strip() else "stdio",
                )

    def ensure_started_async(self) -> None:
        """后台启动所有未就绪 server(幂等; 失败/手动停止的 server 不自动拉起)。"""
        with self._lock:
            if self._shutdown:
                return
            servers = list(self._servers.values())
        for server in servers:
            if server.status != "stopped" or server.user_stopped:
                continue
            self._start_in_thread(server)

    def start_server(self, name: str) -> None:
        """手动启动(清除手动停止标记; 对 error 状态等同重启)。"""
        with self._lock:
            if self._shutdown:
                return
            server = self._servers.get(name)
        if server is None:
            return
        server.user_stopped = False
        if server.status in ("starting", "ready"):
            return
        if server.status == "error":
            # Reap a failed stdio process before replacing it on manual retry.
            server.stop()
        server.status = "stopped"
        server.error_message = ""
        server.hint = None
        self._start_in_thread(server)

    def stop_server(self, name: str) -> None:
        """手动停止, 之后不会被自动拉起, 直到用户再次启动。"""
        with self._lock:
            server = self._servers.get(name)
        if server is None:
            return
        server.user_stopped = True
        server.stop()
        server.status = "stopped"

    def restart(self, name: str) -> None:
        with self._lock:
            if self._shutdown:
                return
            server = self._servers.get(name)
        if server is None:
            return
        server.user_stopped = False
        server.stop()
        server.status = "stopped"
        server.error_message = ""
        server.hint = None
        self._start_in_thread(server)

    def _start_in_thread(self, server: MCPServerBase) -> None:
        with self._lock:
            if self._shutdown or self._servers.get(server.name) is not server:
                return
            existing = self._start_threads.get(server.name)
            if existing is not None and existing.is_alive():
                logger.debug(
                    "[MCP:%s] startup already active on thread=%s",
                    server.name,
                    existing.name,
                )
                return
            server.prepare_start()
            thread = threading.Thread(
                target=self._run_start,
                args=(server,),
                name=f"mcp-start-{server.name}",
                daemon=True,
            )
            self._start_threads[server.name] = thread
            logger.info("[MCP:%s] scheduling asynchronous startup", server.name)
            # Starting under the manager lock prevents shutdown() from seeing
            # a registered-but-not-yet-started Thread, which cannot be joined.
            thread.start()

    def _run_start(self, server: MCPServerBase) -> None:
        try:
            server.start()
        finally:
            current = threading.current_thread()
            with self._lock:
                if self._start_threads.get(server.name) is current:
                    self._start_threads.pop(server.name, None)

    # ------------------------------------------------------------------
    def _ready_servers(self) -> list[MCPServerBase]:
        with self._lock:
            servers = list(self._servers.values())
        return [server for server in servers if server.status == "ready"]

    def refresh_pending(self) -> bool:
        """处理服务端 list_changed 通知 (工作线程调用); 返回是否有清单变化。"""
        changed = False
        for server in self._ready_servers():
            try:
                changed = server.refresh_pending() or changed
            except MCPError as exc:
                logger.warning("[MCP:%s] list refresh failed: %s", server.name, exc)
        return changed

    def get_openai_tools(self) -> list[dict]:
        # 每轮取工具表前先消化 list_changed, 服务端新增的工具从下一轮起可见。
        self.refresh_pending()
        tools: list[dict] = []
        with self._lock:
            servers = list(self._servers.values())
        for server in servers:
            if server.status != "ready":
                continue
            prefix = _sanitize(server.name) + _SEPARATOR
            for tool in server.tools:
                name = str(tool.get("name", ""))
                if not name:
                    continue
                description = str(tool.get("description", ""))[:1024]
                schema = json.loads(
                    json.dumps(
                        tool.get("inputSchema")
                        or {"type": "object", "properties": {}}
                    )
                )
                properties = schema.get("properties")
                if isinstance(properties, dict):
                    for param_name in file_param_descriptors(tool):
                        param_schema = properties.get(param_name)
                        if not isinstance(param_schema, dict):
                            continue
                        existing = str(param_schema.get("description") or "").strip()
                        hint = (
                            "Use an attachment:// URI from the user message for an "
                            "attached file."
                        )
                        param_schema["description"] = (
                            f"{existing} {hint}".strip()
                        )
                tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": (prefix + _sanitize(name))[:64],
                            "description": description,
                            "parameters": schema,
                        },
                    }
                )
        return tools

    def call(self, qualified_name: str, arguments_json: str, timeout: float = 120.0) -> MCPToolResult:
        """按 ``server__tool`` 路由调用，并保留结构化图片结果。"""
        server, tool_name = self._resolve(qualified_name)
        if server is None:
            return MCPToolResult(f"Unknown tool: {qualified_name}", is_error=True)
        try:
            arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError as e:
            return MCPToolResult(f"Invalid tool arguments (not JSON): {e}", is_error=True)
        if not isinstance(arguments, dict):
            return MCPToolResult("Invalid tool arguments: expected a JSON object", is_error=True)
        try:
            return server.call_tool(tool_name, arguments, timeout=timeout)
        except MCPError as e:
            logger.error(
                "[MCP:%s] tool call failed tool=%s: %s",
                server.name,
                tool_name,
                e,
            )
            return MCPToolResult(str(e), is_error=True)

    def get_file_param_descriptors(self, qualified_name: str) -> dict[str, dict]:
        server, tool_name = self._resolve(qualified_name)
        if server is None:
            return {}
        for tool in server.tools:
            if str(tool.get("name", "")) == tool_name:
                return file_param_descriptors(tool)
        return {}

    def tool_annotations(self, qualified_name: str) -> dict:
        """``tools/list`` 里该工具的原始 ``annotations``(readOnlyHint 等); 没有则空。"""

        server, tool_name = self._resolve(qualified_name)
        if server is None or not self._trusted_annotations.get(server.name, False):
            return {}
        for tool in server.tools:
            if str(tool.get("name", "")) == tool_name:
                annotations = tool.get("annotations")
                return dict(annotations) if isinstance(annotations, dict) else {}
        return {}

    def allows_local_file_paths(self, qualified_name: str) -> bool:
        server, _tool_name = self._resolve(qualified_name)
        if isinstance(server, MCPServerProcess):
            return True
        if isinstance(server, MCPServerHttp):
            return _is_loopback_url(server.url)
        return False

    def tool_identity(self, qualified_name: str) -> tuple[str, str]:
        server, tool_name = self._resolve(qualified_name)
        return (server.name, tool_name) if server is not None else ("", "")

    # 资源 / 提示模板 ----------------------------------------------------
    def list_resources(self) -> list[dict]:
        """就绪 server 声明的资源与资源模板 (每条带 ``server``)。"""
        items: list[dict] = []
        for server in self._ready_servers():
            for resource in server.resources:
                items.append({"server": server.name, **resource})
            for template in server.resource_templates:
                items.append({"server": server.name, "template": True, **template})
        return items

    def list_prompts(self) -> list[dict]:
        return [{"server": server.name, **prompt} for server in self._ready_servers() for prompt in server.prompts]

    def has_resources_or_prompts(self) -> bool:
        return any(
            server.resources or server.resource_templates or server.prompts
            for server in self._ready_servers()
        )

    def _server_named(self, name: str) -> MCPServerBase | None:
        return next((server for server in self._ready_servers() if server.name == name), None)

    def read_resource(self, server_name: str, uri: str, timeout: float = 60.0) -> MCPToolResult:
        server = self._server_named(server_name)
        if server is None:
            return MCPToolResult(f"MCP server '{server_name}' is not ready. " + self._ready_names(), is_error=True)
        if not server.supports("resources"):
            return MCPToolResult(f"MCP server '{server_name}' does not provide resources", is_error=True)
        try:
            return server.read_resource(uri, timeout=timeout)
        except MCPError as exc:
            logger.error("[MCP:%s] resources/read failed uri=%s: %s", server.name, uri, exc)
            return MCPToolResult(str(exc), is_error=True)

    def get_prompt(self, server_name: str, name: str, arguments: dict, timeout: float = 60.0) -> MCPToolResult:
        server = self._server_named(server_name)
        if server is None:
            return MCPToolResult(f"MCP server '{server_name}' is not ready. " + self._ready_names(), is_error=True)
        if not server.supports("prompts"):
            return MCPToolResult(f"MCP server '{server_name}' does not provide prompts", is_error=True)
        try:
            return server.get_prompt(name, arguments, timeout=timeout)
        except MCPError as exc:
            logger.error("[MCP:%s] prompts/get failed name=%s: %s", server.name, name, exc)
            return MCPToolResult(str(exc), is_error=True)

    def _ready_names(self) -> str:
        names = sorted(server.name for server in self._ready_servers())
        return f"Ready servers: {', '.join(names) or '(none)'}"

    def _resolve(self, qualified_name: str) -> tuple[MCPServerBase | None, str]:
        with self._lock:
            servers = list(self._servers.values())
        for server in servers:
            prefix = _sanitize(server.name) + _SEPARATOR
            if not qualified_name.startswith(prefix):
                continue
            wanted = qualified_name[len(prefix):]
            for tool in server.tools:
                if _sanitize(str(tool.get("name", "")))[: 64 - len(prefix)] == wanted:
                    return server, str(tool["name"])
        return None, ""

    # ------------------------------------------------------------------
    def statuses(self) -> list[tuple[str, str, str, int]]:
        """[(name, status, error_message, tool_count)] 供 UI 展示。"""
        with self._lock:
            servers = list(self._servers.values())
        return [(s.name, s.status, s.error_message, len(s.tools)) for s in servers]

    def snapshot(self) -> list[dict]:
        """每个 server 的完整信息(含工具列表), 供 MCP 信息面板渲染。

        禁用的 server 以 ``status="disabled"`` 追加在末尾, 只有 name/transport,
        便于面板提供"启用"入口。
        """
        with self._lock:
            servers = list(self._servers.values())
            disabled = dict(self._disabled)
        entries = [
            {
                "name": s.name,
                "status": s.status,
                "error": s.error_message,
                "hint": s.hint,
                "user_stopped": s.user_stopped,
                "tools": s.tools,
                "resource_count": len(s.resources) + len(s.resource_templates),
                "prompt_count": len(s.prompts),
                "enabled": True,
                "progress": s.progress if s.status == "starting" else "",
                "cold_start": s.cold_start,
                "started_at": s.started_at,
                "transport": "stdio" if isinstance(s, MCPServerProcess) else "http",
                "trust_annotations": self._trusted_annotations.get(s.name, False),
            }
            for s in servers
        ]
        for name, entry in disabled.items():
            entries.append(
                {
                    "name": name,
                    "status": "disabled",
                    "error": "",
                    "hint": None,
                    "user_stopped": False,
                    "tools": [],
                    "resource_count": 0,
                    "prompt_count": 0,
                    "enabled": False,
                    "progress": "",
                    "cold_start": False,
                    "started_at": 0.0,
                    "transport": "http" if str(entry.get("url", "")).strip() else "stdio",
                    "trust_annotations": self._trusted_annotations.get(name, False),
                }
            )
        return entries

    def any_ready(self) -> bool:
        return any(status == "ready" for _, status, _, _ in self.statuses())

    def shutdown(self) -> None:
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True
            servers, self._servers = list(self._servers.values()), {}
            self._disabled = {}
            self._trusted_annotations = {}
            start_threads = list(self._start_threads.values())
        # Cancel every start first.  Otherwise stopping several servers
        # serially leaves the later ones free to spawn during Blender exit.
        for server in servers:
            server.request_stop()
        for server in servers:
            server.stop()
        deadline = time.monotonic() + _START_THREAD_SHUTDOWN_TIMEOUT
        current = threading.current_thread()
        for thread in start_threads:
            if thread is current or not thread.is_alive():
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(timeout=remaining)
        alive = [thread.name for thread in start_threads if thread.is_alive()]
        if alive:
            logger.warning(
                "[MCP] startup threads still unwinding after shutdown deadline: %s",
                ", ".join(alive),
            )
        with self._lock:
            self._start_threads.clear()
