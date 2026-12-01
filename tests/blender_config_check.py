"""Blender-side check: provider entries expand with extra_headers intact."""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT = ROOT / "src" / "studio" / "agent"


def _shell(name, path=None):
    module = types.ModuleType(name)
    if path is not None:
        module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


_shell("infheart", ROOT)
_shell("infheart.studio", ROOT / "src" / "studio")
_shell("infheart.studio.agent", AGENT)

config = importlib.import_module("infheart.studio.agent.config")

providers = {
    "opencode": {
        "base_url": "https://opencode.ai/inference/go/v1",
        "api_key": "key",
        "extra_headers": {"x-opencode-session": "{session_id}", "X-Team": "studio"},
        "models": [
            {"id": "go-1"},
            {"id": "go-2", "extra_headers": {"X-Team": "override", "X-Model": "2"}},
        ],
    },
    "plain": {
        "base_url": "https://api.example.com/v1",
        "api_key": "key",
        "models": [{"id": "m"}],
    },
}
options = {item.model_id: item for item in config._expand_providers(providers)}
assert options["go-1"].extra_headers == {"x-opencode-session": "{session_id}", "X-Team": "studio"}, options["go-1"].extra_headers
assert options["go-2"].extra_headers == {"x-opencode-session": "{session_id}", "X-Team": "override", "X-Model": "2"}, options["go-2"].extra_headers
assert options["m"].extra_headers == {}, options["m"].extra_headers

headers = importlib.import_module("infheart.studio.agent.llm.headers")
resolved = headers.resolve_extra_headers(options["go-1"], "sess-42")
assert resolved["X-Team"] == "studio"
assert resolved["x-opencode-session"].startswith("ses_")
assert len(resolved["x-opencode-session"]) == 30, resolved

print("BLENDER_CHECK_OK", resolved["x-opencode-session"])
