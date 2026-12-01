"""Persistent generation input state shared by all Studio windows.

The store is deliberately independent from a ``.blend`` file.  Generation
state is partitioned by generation type first and by model identity second so
that an image workflow can never overwrite a video workflow.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .path_relocation import relocate_json
from ...logger import logger


SCHEMA_VERSION = 1
_STATE_DIR_NAME = "blender_ai_studio"
_STATE_FILE_NAME = "generation_state.json"

_GENERATION_TYPES = (
    "IMAGE_GENERATION",
    "VIDEO_GENERATION",
    "MODEL_GENERATION",
    "SPLAT_GENERATION",
)

# A tool panel's persisted inputs: JSON-safe scalars plus one level of string maps or string lists.
ToolState = dict[str, "str | bool | dict[str, str] | list[str]"]


def _state_path() -> Path:
    """Resolve the user data path without touching Blender at import time."""
    try:
        import bpy

        root = bpy.utils.user_resource("DATAFILES", path=_STATE_DIR_NAME, create=True)
        if root:
            return Path(root) / _STATE_FILE_NAME
    except Exception:
        pass
    return Path.home() / ".blender_ai_studio" / _STATE_FILE_NAME


def _default_state() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "revision": 0,
        "navigation": {
            "last_panel": "IMAGE_GENERATION",
            "last_history_filter": "ALL",
            # "open"/"closed" once the user toggles the history dock in each
            # layout; empty keeps that layout's default.
            "history_panel": "",
            "history_panel_compact": "",
        },
        "categories": {
            generation_type: {
                "last_model": {},
                "category_last_input": {},
                "models": {},
            }
            for generation_type in _GENERATION_TYPES
        },
        # Inputs of tool panels outside the generation categories, keyed by tool name.
        "tools": {},
    }


def _json_value(value: Any) -> Any:
    """Encode dynamic client values, including image/media asset lists."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    # Asset-list containers expose ``to_dict_list`` (not ``to_dict``).  Keep
    # the container marker so restore can rebuild ImageAsset/MediaAsset
    # objects instead of falling through to ``str(value)``.
    if value.__class__.__name__ in {"ImageAssetList", "MediaAssetList"}:
        return {
            "__bas_type__": value.__class__.__name__,
            "value": _json_value(value.to_dict_list()),
        }
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if hasattr(value, "to_dict") and value.__class__.__name__ in {
        "ImageAssetList",
        "MediaAssetList",
        "PromptAssetBinding",
        "ImageAsset",
        "MediaAsset",
        "PromptAssetRef",
    }:
        return {
            "__bas_type__": value.__class__.__name__,
            "value": _json_value(value.to_dict()),
        }
    enum_value = getattr(value, "value", None)
    if enum_value is not None and isinstance(enum_value, (str, int, float, bool)):
        return enum_value
    return str(value)


def _decode_asset_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_decode_asset_value(item) for item in value]
    if isinstance(value, dict):
        marker = value.get("__bas_type__")
        payload = value.get("value")
        if marker == "ImageAssetList":
            from .image_asset import ImageAssetList

            return ImageAssetList.from_dict_list(payload if isinstance(payload, list) else [])
        if marker == "MediaAssetList":
            from .media_asset import MediaAssetList

            return MediaAssetList.from_dict_list(payload if isinstance(payload, list) else [])
        if marker == "PromptAssetBinding":
            from ..assets.models import PromptAssetBinding

            return PromptAssetBinding.from_dict(payload if isinstance(payload, dict) else {})
        if marker in {"ImageAsset", "MediaAsset", "PromptAssetRef"}:
            return _decode_asset_value(payload)
        return {str(key): _decode_asset_value(item) for key, item in value.items()}
    return value


def encode_params(params: dict[str, Any]) -> dict[str, Any]:
    return {str(key): _json_value(value) for key, value in params.items()}


def decode_params(params: dict[str, Any]) -> dict[str, Any]:
    return {str(key): _decode_asset_value(value) for key, value in params.items()}


def model_identity(model_config: Any, generation_type: str | None = None) -> str:
    category = str(generation_type or getattr(model_config, "category", ""))
    catalog_key = str(getattr(model_config, "catalog_key", "") or "")
    model_id = str(getattr(model_config, "model_id", "") or "")
    return f"{category}:{catalog_key or model_id}"


class GenerationStateStore:
    """Process singleton for global generation state.

    Mutations are field-level in the callers; the writer uses an atomic
    replace so two Blender windows cannot leave a partially written JSON file.
    """

    _instance: "GenerationStateStore | None" = None
    _instance_lock = threading.Lock()

    def __new__(cls):
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._init_once()
            return cls._instance

    def _init_once(self) -> None:
        self._lock = threading.RLock()
        self._state = _default_state()
        self._loaded = False
        self._dirty = False
        self._last_mutation = 0.0
        self._writer: threading.Thread | None = None
        self._retry_after = 0.0

    @staticmethod
    def _write_snapshot(path: Path, state: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    def flush_async(self) -> None:
        """Main-thread UI save; one immutable snapshot and one writer at a time."""
        with self._lock:
            self._ensure_loaded()
            if (not self._dirty or time.monotonic() - self._last_mutation < 0.35
                    or time.monotonic() < self._retry_after
                    or self._writer is not None and self._writer.is_alive()):
                return
            path = self.path  # Blender user_resource is main-thread owned.
            snapshot = copy.deepcopy(self._state)
            revision = snapshot["revision"]

            def write() -> None:
                try:
                    self._write_snapshot(path, snapshot)
                except Exception:
                    with self._lock:
                        self._retry_after = time.monotonic() + 2.0
                    logger.exception("Generation state background save failed")
                    return
                with self._lock:
                    self._retry_after = 0.0
                    if self._state["revision"] == revision:
                        self._dirty = False

            self._writer = threading.Thread(target=write, name="GenerationStateWriter")
            self._writer.start()

    @classmethod
    def get_instance(cls) -> "GenerationStateStore":
        return cls()

    @property
    def path(self) -> Path:
        return _state_path()

    def load(self) -> None:
        with self._lock:
            if self._loaded:
                return
            path = self.path
            try:
                if path.exists():
                    data = json.loads(path.read_text(encoding="utf-8"))
                    self._state = self._normalize(data)
                else:
                    self._state = _default_state()
                self._loaded = True
                self._dirty = False
            except Exception as exc:
                logger.warning(f"Generation state load failed: {exc}")
                self._state = _default_state()
                self._loaded = True

    @staticmethod
    def _normalize(data: Any) -> dict[str, Any]:
        state = _default_state()
        if not isinstance(data, dict):
            return state
        state["revision"] = int(data.get("revision") or 0)
        navigation = data.get("navigation")
        if isinstance(navigation, dict):
            state["navigation"].update(
                {
                    key: str(navigation.get(key) or state["navigation"][key])
                    for key in state["navigation"]
                }
            )
        categories = data.get("categories")
        if isinstance(categories, dict):
            for generation_type in _GENERATION_TYPES:
                source = categories.get(generation_type)
                if not isinstance(source, dict):
                    continue
                target = state["categories"][generation_type]
                if isinstance(source.get("last_model"), dict):
                    target["last_model"] = copy.deepcopy(source["last_model"])
                last_input = source.get("category_last_input", source.get("last_input"))
                if isinstance(last_input, dict):
                    target["category_last_input"] = copy.deepcopy(last_input)
                models = source.get("models")
                if isinstance(models, dict):
                    target["models"] = copy.deepcopy(models)
        tools = data.get("tools")
        if isinstance(tools, dict):
            state["tools"] = {str(name): copy.deepcopy(value) for name, value in tools.items()
                              if isinstance(value, dict)}
        state["schema_version"] = SCHEMA_VERSION
        return state

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def category_state(self, generation_type: str) -> dict[str, Any]:
        with self._lock:
            self._ensure_loaded()
            return copy.deepcopy(self._state["categories"].setdefault(generation_type, {
                "last_model": {}, "category_last_input": {}, "models": {},
            }))

    def model_state(self, generation_type: str, identity: str) -> dict[str, Any]:
        category = self.category_state(generation_type)
        value = category["models"].get(identity)
        return copy.deepcopy(value) if isinstance(value, dict) else {}

    def last_model(self, generation_type: str) -> dict[str, Any]:
        return self.category_state(generation_type).get("last_model", {})

    def category_last_input(self, generation_type: str) -> dict[str, Any]:
        return self.category_state(generation_type).get("category_last_input", {})

    def save_model_state(
        self,
        generation_type: str,
        identity: str,
        state: dict[str, Any],
        *,
        last_input: dict[str, Any] | None = None,
    ) -> None:
        if generation_type not in _GENERATION_TYPES or not identity:
            return
        with self._lock:
            self._ensure_loaded()
            category = self._state["categories"].setdefault(
                generation_type,
                {"last_model": {}, "category_last_input": {}, "models": {}},
            )
            stored_state = category["models"].get(identity)
            new_state = copy.deepcopy(state)
            comparable_old = copy.deepcopy(stored_state) if isinstance(stored_state, dict) else None
            comparable_new = copy.deepcopy(new_state)
            if isinstance(comparable_old, dict):
                comparable_old.pop("last_used_at", None)
            comparable_new.pop("last_used_at", None)
            new_input = copy.deepcopy(last_input) if last_input is not None else None
            if comparable_old == comparable_new and (
                last_input is None
                or category.get("category_last_input") == new_input
            ):
                return
            category["models"][identity] = new_state
            category["last_model"] = {
                "identity": identity,
                "catalog_key": state.get("catalog_key", ""),
                "model_name": state.get("model_name", ""),
            }
            if last_input is not None:
                category["category_last_input"] = new_input
            self._state["revision"] = int(self._state.get("revision", 0)) + 1
            self._dirty = True
            self._last_mutation = time.monotonic()

    def merge_model_state(
        self,
        generation_type: str,
        identity: str,
        patch: dict[str, Any],
        *,
        last_input: dict[str, Any] | None = None,
    ) -> None:
        """Merge field-level changes from one Studio window.

        Windows keep their own edit baseline.  Merging only changed parameter
        keys prevents an unchanged, older window from replacing a newer edit
        made in another window.
        """
        if not patch:
            return
        with self._lock:
            self._ensure_loaded()
            category = self._state["categories"].setdefault(
                generation_type,
                {"last_model": {}, "category_last_input": {}, "models": {}},
            )
            current = copy.deepcopy(category["models"].get(identity) or {})
            if "params" in patch:
                params = current.setdefault("params", {})
                params.update(copy.deepcopy(patch["params"]))
            for name in patch.get("params_removed", ()):
                current.setdefault("params", {}).pop(name, None)
            for key, value in patch.items():
                if key not in {"params", "params_removed"}:
                    current[key] = copy.deepcopy(value)
            self.save_model_state(
                generation_type,
                identity,
                current,
                last_input=last_input,
            )

    def save_navigation(self, panel: str | None = None, history_filter: str | None = None,
                        history_open: bool | None = None, history_compact_open: bool | None = None) -> None:
        with self._lock:
            self._ensure_loaded()
            navigation = self._state["navigation"]
            if panel:
                navigation["last_panel"] = str(panel)
            if history_filter:
                navigation["last_history_filter"] = str(history_filter)
            if history_open is not None:
                navigation["history_panel"] = "open" if history_open else "closed"
            if history_compact_open is not None:
                navigation["history_panel_compact"] = "open" if history_compact_open else "closed"
            self._state["revision"] = int(self._state.get("revision", 0)) + 1
            self._dirty = True
            self._last_mutation = time.monotonic()

    def navigation(self) -> dict[str, str]:
        with self._lock:
            self._ensure_loaded()
            return dict(self._state["navigation"])

    def tool_state(self, name: str) -> ToolState:
        with self._lock:
            self._ensure_loaded()
            return copy.deepcopy(self._state["tools"].get(name, {}))

    def save_tool_state(self, name: str, state: ToolState) -> None:
        if not name:
            return
        with self._lock:
            self._ensure_loaded()
            tools = self._state["tools"]
            if tools.get(name) == state:
                return
            tools[name] = copy.deepcopy(state)
            self._state["revision"] = int(self._state.get("revision", 0)) + 1
            self._dirty = True
            self._last_mutation = time.monotonic()

    def flush(self, *, force: bool = False) -> None:
        """Main-thread lifecycle save, waiting for any outstanding UI snapshot."""
        # Join outside the state lock: completion needs it to acknowledge the revision.
        writer = self._writer
        if writer is not None:
            writer.join()
        with self._lock:
            self._ensure_loaded()
            if not self._dirty:
                return
            if not force and time.monotonic() - self._last_mutation < 0.35:
                return
            path = self.path
            try:
                self._write_snapshot(path, self._state)
                self._dirty = False
                self._retry_after = 0.0
            except Exception as exc:
                logger.warning(f"Generation state save failed: {exc}")

    def relocate_paths(self, previous: Path, target: Path) -> None:
        """Repoint saved file paths after a storage folder moved, then save at once."""
        with self._lock:
            self._ensure_loaded()
            categories = relocate_json(self._state["categories"], previous, target)
            tools = relocate_json(self._state["tools"], previous, target)
            if categories == self._state["categories"] and tools == self._state["tools"]:
                return
            self._state["categories"] = categories
            self._state["tools"] = tools
            self._state["revision"] = int(self._state.get("revision", 0)) + 1
            self._dirty = True
            self._last_mutation = time.monotonic()
        self.flush(force=True)

    def reset_runtime(self) -> None:
        """Reset only the in-process loaded flag (used after file lifecycle events)."""
        with self._lock:
            self._loaded = False


__all__ = [
    "GenerationStateStore",
    "SCHEMA_VERSION",
    "ToolState",
    "decode_params",
    "encode_params",
    "model_identity",
]
