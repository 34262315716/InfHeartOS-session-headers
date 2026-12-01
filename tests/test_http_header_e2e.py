"""End-to-end check: a real HTTP request carries the session header.

Starts a loopback SSE server, sends one streamed chat request through
openai_client.stream_chat, and asserts the header the server received.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLM_DIR = ROOT / "src" / "studio" / "agent" / "llm"

RECEIVED: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("content-length", "0") or 0)
        self.rfile.read(length)
        RECEIVED.append({key.lower(): value for key, value in self.headers.items()})
        body = (
            b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            b"data: [DONE]\n\n"
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _shell(name, path=None):
    module = types.ModuleType(name)
    if path is not None:
        module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_shell("infheart")
_shell("infheart.core")
_shell("infheart.core.llm")
_shell("infheart.core.llm.llm", LLM_DIR)
network = _shell("infheart.network")
import requests

network.get_session = requests.Session
_load("infheart.core.llm.llm.headers", LLM_DIR / "headers.py")
client = _load("infheart.core.llm.llm.openai_client", LLM_DIR / "openai_client.py")
headers_mod = sys.modules["infheart.core.llm.llm.headers"]

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
port = server.server_address[1]

session_id = "e2e-session"
extra = {"x-opencode-session": headers_mod.opencode_session_id(session_id), "X-Team": "studio"}
chunks = list(client.stream_chat(
    base_url=f"http://127.0.0.1:{port}/v1", api_key="test-key", model="demo",
    messages=[{"role": "user", "content": "hi"}], extra_headers=extra,
))
server.shutdown()

assert RECEIVED, "server saw no request"
seen = RECEIVED[0]
print("headers:", json.dumps({k: v for k, v in seen.items() if k.startswith("x-") or k in ("authorization", "accept")}))
assert seen.get("x-opencode-session") == extra["x-opencode-session"], seen.get("x-opencode-session")
assert seen.get("x-team") == "studio"
assert seen.get("authorization") == "Bearer test-key"
assert chunks, "no stream chunks"
print("E2E_OK", len(chunks), "chunks")
