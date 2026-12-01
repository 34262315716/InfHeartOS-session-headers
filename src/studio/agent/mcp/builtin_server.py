"""Authenticated loopback Streamable HTTP MCP server for built-in tools."""

from __future__ import annotations

import hmac
import json
import secrets
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, ClassVar, Mapping, Protocol, TypedDict
from urllib.parse import urlsplit

from .client import MCPToolResult, PROTOCOL_VERSION


SERVER_INFO: dict[str, str] = {
    "name": "blender-ai-studio",
    "version": "1.0.0",
}
MCP_PATH = "/mcp"
MAX_REQUEST_BYTES = 1024 * 1024
MAX_SESSIONS = 64
_INVALID_BODY = object()


JsonRpcId = str | int | None
JsonObject = dict[str, Any]
TranslationFunction = Callable[[str], str]


def _identity_translation(message: str) -> str:
    return message


class SessionState(TypedDict):
    initialized: bool
    created_at: float


class GenerationToolProvider(Protocol):
    """服务端唯一的工具来源; 运行期是 ``builtin_tools.BuiltinToolAggregate``。"""

    def get_openai_tools(self, session: None) -> list[dict[str, Any]]:
        ...

    def get_file_param_descriptors(self, tool_name: str) -> dict[str, dict]:
        ...

    def call(
        self,
        session: None,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        ...


class _LoopbackHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        owner: "BuiltinMCPServer",
    ) -> None:
        self.owner = owner
        super().__init__(server_address, handler)


class _MCPRequestHandler(BaseHTTPRequestHandler):
    server_version = "BlenderAIStudioMCP/1.0"
    protocol_version = "HTTP/1.1"

    @property
    def owner(self) -> "BuiltinMCPServer":
        return self.server.owner

    def log_message(self, _format: str, *_args: Any) -> None:
        return

    def do_GET(self) -> None:
        if not self._guard():
            return
        self._empty_response(405, {"Allow": "POST, DELETE"})

    def do_DELETE(self) -> None:
        if not self._guard():
            return
        if self.headers.get("MCP-Protocol-Version", "") != PROTOCOL_VERSION:
            self._json_response(
                400,
                {
                    "error": self.owner.translate(
                        "Missing or unsupported MCP-Protocol-Version"
                    )
                },
            )
            return
        session_id = self.headers.get("Mcp-Session-Id", "")
        if not session_id or not self.owner.remove_session(session_id):
            self._json_response(
                404,
                {"error": self.owner.translate("Unknown MCP session")},
            )
            return
        self._empty_response(204)

    def do_POST(self) -> None:
        if not self._guard():
            return
        payload = self._read_json_body()
        if payload is _INVALID_BODY:
            return
        if not isinstance(payload, dict):
            self._jsonrpc_error(
                None,
                -32600,
                self.owner.translate("Invalid Request"),
            )
            return
        request_id = payload.get("id")
        if payload.get("jsonrpc") != "2.0":
            self._jsonrpc_error(
                request_id,
                -32600,
                self.owner.translate("Invalid Request"),
            )
            return
        method = payload.get("method")
        params = payload.get("params") or {}
        if not isinstance(method, str) or not isinstance(params, dict):
            self._jsonrpc_error(
                request_id,
                -32600,
                self.owner.translate("Invalid Request"),
            )
            return

        if method == "initialize":
            self._initialize(request_id, params)
            return
        if method == "notifications/initialized":
            self._initialized_notification()
            return

        session_id = self._require_session(initialized=True)
        if not session_id:
            return
        if method == "ping":
            self._jsonrpc_result(request_id, {})
        elif method == "tools/list":
            self._jsonrpc_result(
                request_id,
                {"tools": self.owner.list_tools()},
            )
        elif method == "tools/call":
            self._call_tool(request_id, params)
        else:
            self._jsonrpc_error(
                request_id,
                -32601,
                self.owner.translate("Method not found"),
            )

    def _initialize(
        self,
        request_id: JsonRpcId,
        params: JsonObject,
    ) -> None:
        client_version = str(params.get("protocolVersion") or "")
        if client_version != PROTOCOL_VERSION:
            self._jsonrpc_error(
                request_id,
                -32602,
                self.owner.translate(
                    "Unsupported protocol version: {version}",
                    version=client_version or "<missing>",
                ),
            )
            return
        session_id = self.owner.create_session()
        self._jsonrpc_result(
            request_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            },
            {"Mcp-Session-Id": session_id},
        )

    def _initialized_notification(self) -> None:
        session_id = self._require_session(initialized=False)
        if not session_id:
            return
        self.owner.mark_initialized(session_id)
        self._empty_response(202)

    def _call_tool(
        self,
        request_id: JsonRpcId,
        params: JsonObject,
    ) -> None:
        tool_name = params.get("name")
        arguments = params.get("arguments", {})
        if not isinstance(tool_name, str) or not tool_name:
            self._jsonrpc_error(
                request_id,
                -32602,
                self.owner.translate("Tool name is required"),
            )
            return
        if not isinstance(arguments, dict):
            self._jsonrpc_error(
                request_id,
                -32602,
                self.owner.translate("Tool arguments must be an object"),
            )
            return
        session_id = self.headers.get("Mcp-Session-Id", "")
        result = self.owner.call_tool(tool_name, arguments, session_id)
        # 截图 / 渲染类工具带图片: 按 MCP 的 image content block 原样回传 (base64)。
        content: list[JsonObject] = [{"type": "text", "text": result.text}]
        content.extend(
            {"type": "image", "data": image.data, "mimeType": image.mime_type}
            for image in result.images
        )
        self._jsonrpc_result(
            request_id,
            {
                "content": content,
                "isError": bool(result.is_error),
            },
        )

    def _guard(self) -> bool:
        if urlsplit(self.path).path != MCP_PATH:
            self._json_response(
                404,
                {"error": self.owner.translate("Not found")},
            )
            return False
        if not self.owner.is_allowed_host(self.headers.get("Host", "")):
            self._json_response(
                403,
                {"error": self.owner.translate("Invalid Host header")},
            )
            return False
        if not self.owner.is_allowed_origin(self.headers.get("Origin")):
            self._json_response(
                403,
                {"error": self.owner.translate("Origin is not allowed")},
            )
            return False
        authorization = self.headers.get("Authorization", "")
        if not self.owner.is_authorized(authorization):
            self._json_response(
                401,
                {"error": self.owner.translate("Unauthorized")},
                {"WWW-Authenticate": 'Bearer realm="Blender AI Studio MCP"'},
            )
            return False
        return True

    def _require_session(self, *, initialized: bool) -> str:
        version = self.headers.get("MCP-Protocol-Version", "")
        if version != PROTOCOL_VERSION:
            self._json_response(
                400,
                {
                    "error": self.owner.translate(
                        "Missing or unsupported MCP-Protocol-Version"
                    )
                },
            )
            return ""
        session_id = self.headers.get("Mcp-Session-Id", "")
        state = self.owner.get_session(session_id)
        if state is None:
            self._json_response(
                404,
                {"error": self.owner.translate("Unknown MCP session")},
            )
            return ""
        if initialized and not state["initialized"]:
            self._json_response(
                409,
                {
                    "error": self.owner.translate(
                        "MCP session is not initialized"
                    )
                },
            )
            return ""
        return session_id

    def _read_json_body(self) -> Any:
        content_type = self.headers.get("Content-Type", "")
        if content_type.split(";", 1)[0].strip().lower() != "application/json":
            self._json_response(
                415,
                {
                    "error": self.owner.translate(
                        "Content-Type must be application/json"
                    )
                },
            )
            return _INVALID_BODY
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_length = -1
        if content_length <= 0 or content_length > MAX_REQUEST_BYTES:
            self._json_response(
                413,
                {"error": self.owner.translate("Invalid request body size")},
            )
            return _INVALID_BODY
        try:
            return json.loads(self.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._jsonrpc_error(
                None,
                -32700,
                self.owner.translate("Parse error"),
            )
            return _INVALID_BODY

    def _jsonrpc_result(
        self,
        request_id: JsonRpcId,
        result: JsonObject,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self._json_response(
            200,
            {"jsonrpc": "2.0", "id": request_id, "result": result},
            headers,
        )

    def _jsonrpc_error(
        self,
        request_id: JsonRpcId,
        code: int,
        message: str,
    ) -> None:
        self._json_response(
            200,
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": code, "message": message},
            },
        )

    def _json_response(
        self,
        status: int,
        payload: JsonObject,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("MCP-Protocol-Version", PROTOCOL_VERSION)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _empty_response(
        self,
        status: int,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.send_header("MCP-Protocol-Version", PROTOCOL_VERSION)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()


class BuiltinMCPServer:
    _INSTANCE: ClassVar["BuiltinMCPServer | None"] = None
    _INSTANCE_LOCK: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        tools: GenerationToolProvider | None = None,
        translate: TranslationFunction | None = None,
    ) -> None:
        self._tools = tools
        self._translate = translate or _identity_translation
        self._lock = threading.RLock()
        self._httpd: _LoopbackHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._sessions: OrderedDict[str, SessionState] = OrderedDict()
        self._active_calls: dict[threading.Event, str] = {}
        self._token = ""
        self.host = "127.0.0.1"
        self.port = 0
        self.status = "stopped"
        self.error_message = ""

    @classmethod
    def get_instance(cls) -> "BuiltinMCPServer":
        if cls._INSTANCE is None:
            with cls._INSTANCE_LOCK:
                if cls._INSTANCE is None:
                    cls._INSTANCE = cls()
        return cls._INSTANCE

    @property
    def tools(self) -> GenerationToolProvider:
        with self._lock:
            tools = self._tools
        if tools is None:
            raise RuntimeError(
                self.translate("Built-in MCP tools are not configured")
            )
        return tools

    def configure_tools(self, tools: GenerationToolProvider) -> None:
        with self._lock:
            self._tools = tools

    def configure_translation(self, translate: TranslationFunction) -> None:
        with self._lock:
            self._translate = translate

    def translate(self, msgid: str, **kwargs: Any) -> str:
        with self._lock:
            translate = self._translate
        try:
            return translate(msgid).format(**kwargs)
        except Exception:
            return msgid.format(**kwargs)

    @property
    def token(self) -> str:
        with self._lock:
            return self._token

    @property
    def endpoint(self) -> str:
        with self._lock:
            if not self.port:
                return ""
            return f"http://{self.host}:{self.port}{MCP_PATH}"

    def start(self, preferred_port: int = 55452) -> bool:
        with self._lock:
            if self.status == "ready":
                return True
            self.status = "starting"
            self.error_message = ""

        last_error: OSError | None = None
        ports = [preferred_port] if preferred_port == 0 else range(
            preferred_port,
            min(65535, preferred_port + 10) + 1,
        )
        httpd: _LoopbackHTTPServer | None = None
        for port in ports:
            try:
                httpd = _LoopbackHTTPServer(
                    (self.host, port),
                    _MCPRequestHandler,
                    self,
                )
                break
            except OSError as exc:
                last_error = exc
        if httpd is None:
            with self._lock:
                self.status = "error"
                self.error_message = self.translate(
                    "Unable to bind MCP server: {error}",
                    error=last_error or self.translate("Unknown error"),
                )
            return False

        actual_port = int(httpd.server_address[1])
        token = secrets.token_urlsafe(32)
        thread = threading.Thread(
            target=self._serve,
            args=(httpd,),
            name="BuiltinMCPServer",
            daemon=True,
        )
        with self._lock:
            self._httpd = httpd
            self._thread = thread
            self.port = actual_port
            self._token = token
            self._sessions.clear()
            self.status = "ready"
        thread.start()
        return True

    def _serve(self, httpd: _LoopbackHTTPServer) -> None:
        try:
            httpd.serve_forever(poll_interval=0.2)
        except Exception as exc:
            with self._lock:
                if self._httpd is httpd:
                    self.status = "error"
                    self.error_message = self.translate(
                        "MCP server stopped unexpectedly: {error}",
                        error=exc,
                    )

    def stop(self) -> None:
        with self._lock:
            httpd = self._httpd
            thread = self._thread
            self._httpd = None
            self._thread = None
            self.status = "stopped"
            self.port = 0
            self._token = ""
            self._sessions.clear()
            active_calls = tuple(self._active_calls)
        for cancel in active_calls:
            cancel.set()
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def restart(self, preferred_port: int = 55452) -> bool:
        self.stop()
        return self.start(preferred_port)

    def snapshot(self) -> dict[str, str | int]:
        with self._lock:
            return {
                "status": self.status,
                "error": self.error_message,
                "host": self.host,
                "port": self.port,
                "endpoint": self.endpoint,
                "token": self._token,
                "session_count": len(self._sessions),
            }

    def is_authorized(self, authorization: str) -> bool:
        prefix = "Bearer "
        token = authorization[len(prefix):] if authorization.startswith(prefix) else ""
        expected = self.token
        return bool(expected) and hmac.compare_digest(token, expected)

    @staticmethod
    def is_allowed_host(host_header: str) -> bool:
        try:
            hostname = urlsplit(f"//{host_header}").hostname
        except ValueError:
            return False
        return hostname in {"127.0.0.1", "localhost", "::1"}

    @staticmethod
    def is_allowed_origin(origin: str | None) -> bool:
        if not origin:
            return True
        try:
            parsed = urlsplit(origin)
        except ValueError:
            return False
        return (
            parsed.scheme in {"http", "https"}
            and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        )

    def create_session(self) -> str:
        session_id = secrets.token_urlsafe(24)
        with self._lock:
            self._sessions[session_id] = {
                "initialized": False,
                "created_at": time.time(),
            }
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
        return session_id

    def get_session(self, session_id: str) -> SessionState | None:
        if not session_id:
            return None
        with self._lock:
            state = self._sessions.get(session_id)
            return dict(state) if state else None

    def mark_initialized(self, session_id: str) -> bool:
        with self._lock:
            state = self._sessions.get(session_id)
            if not state:
                return False
            state["initialized"] = True
            return True

    def remove_session(self, session_id: str) -> bool:
        with self._lock:
            removed = self._sessions.pop(session_id, None) is not None
            active_calls = tuple(
                cancel
                for cancel, active_session_id in self._active_calls.items()
                if active_session_id == session_id
            )
        for cancel in active_calls:
            cancel.set()
        return removed

    def list_tools(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for tool in self.tools.get_openai_tools(None):
            function = tool.get("function") or {}
            name = str(function.get("name") or "")
            if not name:
                continue
            entry = {
                "name": name,
                "description": str(function.get("description") or ""),
                "inputSchema": function.get("parameters")
                or {"type": "object", "properties": {}},
            }
            file_params = self.tools.get_file_param_descriptors(name)
            if file_params:
                entry["_meta"] = {"bas/fileParams": file_params}
            result.append(entry)
        return result

    def call_tool(
        self,
        name: str,
        arguments: JsonObject,
        session_id: str = "",
    ) -> MCPToolResult:
        cancel = threading.Event()
        with self._lock:
            self._active_calls[cancel] = session_id
        try:
            return self.tools.call(
                None,
                name,
                json.dumps(arguments, ensure_ascii=False),
                cancel,
                timeout=120.0,
            )
        finally:
            with self._lock:
                self._active_calls.pop(cancel, None)


__all__ = [
    "BuiltinMCPServer",
    "GenerationToolProvider",
    "MCP_PATH",
    "SERVER_INFO",
    "TranslationFunction",
]
