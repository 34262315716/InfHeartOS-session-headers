"""Offline tests for per-model extra request headers.

Run with:  python -m unittest discover -s tests -v

The modules are loaded from source with a synthetic package so the tests do
not need Blender: headers.py only uses the standard library, and
openai_client.py only needs a stand-in for the add-on network module.
"""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLM_DIR = ROOT / "src" / "studio" / "agent" / "llm"


def _shell(name: str, path: Path | None = None) -> types.ModuleType:
    module = types.ModuleType(name)
    if path is not None:
        module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# openai_client.py resolves "....network" from its package, so give it four
# levels and register the network stand-in where that name resolves.
_shell("infheart")
_shell("infheart.core")
_shell("infheart.core.llm")
_shell("infheart.core.llm.llm", LLM_DIR)
network = _shell("infheart.network")


class _Stop(Exception):
    """Raised by the fake transport once the headers were recorded."""


class _FakeResponse:
    status_code = 200
    headers = {}
    encoding = "utf-8"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeSession:
    def __init__(self) -> None:
        self.seen: list[dict] = []

    def post(self, url, headers=None, json=None, stream=False, timeout=None):
        self.seen.append(dict(headers or {}))
        raise _Stop()

    def mount(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


network.get_session = lambda: _FakeSession()
headers_mod = _load("infheart.core.llm.llm.headers", LLM_DIR / "headers.py")
client_mod = _load("infheart.core.llm.llm.openai_client", LLM_DIR / "openai_client.py")


class HeaderShapeTest(unittest.TestCase):
    def test_opencode_id_shape_and_stability(self):
        first = headers_mod.opencode_session_id("abc123")
        second = headers_mod.opencode_session_id("abc123")
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("ses_"))
        self.assertEqual(len(first), 4 + 26)
        self.assertTrue(all(ch.isalnum() for ch in first[4:]))
        self.assertNotEqual(first, headers_mod.opencode_session_id("abc124"))

    def test_empty_session_gives_empty_id(self):
        self.assertEqual(headers_mod.opencode_session_id(""), "")

    def test_normalize_drops_invalid_entries(self):
        cleaned = headers_mod.normalize_extra_headers({
            " X-Test ": " 1 ", "": "x", "bad": None, "flag": True, "blank": "  ",
        })
        self.assertEqual(cleaned, {"X-Test": "1"})
        self.assertEqual(headers_mod.normalize_extra_headers(["not", "a", "map"]), {})


class ResolveTest(unittest.TestCase):
    class _Model:
        def __init__(self, base_url="https://api.example.com/v1", extra=None):
            self.base_url = base_url
            self.extra_headers = extra or {}

    def test_template_substitution(self):
        model = self._Model(extra={"X-Session": "{session_id}", "X-Raw": "{raw_session_id}"})
        resolved = headers_mod.resolve_extra_headers(model, "sess-1")
        self.assertEqual(resolved["X-Session"], headers_mod.opencode_session_id("sess-1"))
        self.assertEqual(resolved["X-Raw"], "sess-1")

    def test_opencode_endpoint_gets_header_automatically(self):
        model = self._Model(base_url="https://opencode.ai/inference/go/v1")
        resolved = headers_mod.resolve_extra_headers(model, "sess-1")
        self.assertEqual(resolved[headers_mod.OPENCODE_HEADER],
                         headers_mod.opencode_session_id("sess-1"))

    def test_other_endpoints_stay_untouched(self):
        model = self._Model(base_url="https://api.openai.com/v1")
        self.assertEqual(headers_mod.resolve_extra_headers(model, "sess-1"), {})

    def test_auxiliary_request_uses_stable_fallback(self):
        model = self._Model(base_url="https://opencode.ai/inference/go/v1")
        first = headers_mod.resolve_extra_headers(model, "", fallback_session_id="aux:asset_names")
        second = headers_mod.resolve_extra_headers(model, "", fallback_session_id="aux:asset_names")
        self.assertEqual(first, second)
        self.assertIn(headers_mod.OPENCODE_HEADER, first)


class MergeTest(unittest.TestCase):
    def test_extra_headers_win_but_not_transport_headers(self):
        merged = headers_mod.merge_headers(
            {"Authorization": "Bearer a", "Content-Type": "application/json", "Accept": "text/event-stream"},
            {"Authorization": "Bearer b", "Content-Type": "text/plain", "Accept": "text/html", "X-Test": "1"},
        )
        self.assertEqual(merged["Authorization"], "Bearer b")
        self.assertEqual(merged["Content-Type"], "application/json")
        self.assertEqual(merged["Accept"], "text/event-stream")
        self.assertEqual(merged["X-Test"], "1")


class TransportTest(unittest.TestCase):
    def test_post_stream_sends_extra_headers(self):
        seen = []

        class Session(_FakeSession):
            def post(self, url, headers=None, json=None, stream=False, timeout=None):
                seen.append(dict(headers or {}))
                raise _Stop()

        stream = client_mod._post_stream(
            url="https://api.example.com/v1/chat/completions", api_key="key", payload={},
            connect_timeout=1.0, read_timeout=1.0, cancel=None, session_factory=Session,
            extra_headers={"x-opencode-session": "ses_test"},
        )
        with self.assertRaises(_Stop):
            next(stream)
        self.assertEqual(seen[0]["x-opencode-session"], "ses_test")
        self.assertEqual(seen[0]["Authorization"], "Bearer key")

    def test_stream_chat_passes_headers_through(self):
        seen = []

        def transport(**kwargs):
            seen.append(kwargs)
            return iter(())

        list(client_mod.stream_chat(
            base_url="https://api.example.com/v1", api_key="key", model="m", messages=[],
            transport=transport, extra_headers={"X-Test": "1"},
        ))
        self.assertEqual(seen[0]["extra_headers"], {"X-Test": "1"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
