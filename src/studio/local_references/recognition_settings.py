"""Independent quick-recognition preferences, with no provider credentials."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import threading
from uuid import uuid4


MARKER_DISPLAYS = frozenset({"cards", "names"})


@dataclass(frozen=True)
class RecognitionSettings:
    model_key: str = ""
    reasoning_level: str = "none"
    deadline_seconds: float = 45.0
    max_output_tokens: int = 1024
    image_detail: str = "auto"
    discovery_enabled: bool = False
    # Recognition results (local samples and discovered parts, explicit or idle) join the
    # current draft; off, they are only marked on the object. Explicit adds always join.
    auto_insert: bool = True
    # How markers show on the object: part cards around it ("cards"), or names beside them ("names").
    marker_display: str = "cards"

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_settings(value: dict) -> RecognitionSettings:
    if not isinstance(value, dict):
        raise ValueError("Invalid local recognition settings")
    defaults = RecognitionSettings()
    model_key = value.get("model_key", defaults.model_key)
    reasoning = value.get("reasoning_level", defaults.reasoning_level)
    deadline = value.get("deadline_seconds", defaults.deadline_seconds)
    tokens = value.get("max_output_tokens", defaults.max_output_tokens)
    detail = value.get("image_detail", defaults.image_detail)
    enabled = value.get("discovery_enabled", defaults.discovery_enabled)
    # The earlier per-run switches (discovery_insert, discovery_auto_insert) are ignored: the one
    # global switch starts on, as the earlier explicit-run default did.
    auto_insert = value.get("auto_insert", defaults.auto_insert)
    marker_display = value.get("marker_display", defaults.marker_display)
    if not isinstance(model_key, str) or len(model_key) > 256 or any(ord(c) < 32 for c in model_key):
        raise ValueError("Invalid local recognition model")
    if reasoning not in {"none", "auto", "minimal", "low", "medium", "high"}:
        raise ValueError("Invalid local recognition reasoning level")
    if type(deadline) not in (int, float) or not math.isfinite(deadline) or not 5 <= deadline <= 120:
        raise ValueError("Local recognition deadline must be between 5 and 120 seconds")
    if type(tokens) is not int or not 256 <= tokens <= 4096:
        raise ValueError("Local recognition output limit must be between 256 and 4096 tokens")
    if detail not in {"auto", "low", "high"} or type(enabled) is not bool or type(auto_insert) is not bool:
        raise ValueError("Invalid local recognition image settings")
    if marker_display not in MARKER_DISPLAYS:
        raise ValueError("Invalid marker display")
    return RecognitionSettings(model_key.strip(), reasoning, float(deadline), tokens, detail, enabled, auto_insert,
                               marker_display)


class RecognitionSettingsStore:
    """Explicit load/update perform IO; read is a memory-only draw-safe snapshot."""
    def __init__(self, data_dir: str | Path) -> None:
        self.path = Path(data_dir) / "local_recognition.json"
        self._settings = RecognitionSettings()
        self._lock = threading.RLock()
        self.load_error = ""

    def load(self) -> RecognitionSettings:
        with self._lock:
            self.load_error = ""
            if not self.path.exists():
                self._settings = RecognitionSettings()
                return self._settings
            try:
                if self.path.stat().st_size > 16384:
                    raise ValueError("Invalid local recognition settings")
                value = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(value, dict) or value.get("version") != 1:
                    raise ValueError("Invalid local recognition settings")
                self._settings = normalize_settings(value)
            except (OSError, ValueError, TypeError):
                self.load_error = "Local recognition settings could not be loaded"
                self._settings = RecognitionSettings()
            return self._settings

    def read(self) -> RecognitionSettings:
        with self._lock:
            return self._settings

    def update(self, **changes: str | float | int | bool) -> RecognitionSettings:
        with self._lock:
            unknown = set(changes) - set(self._settings.to_dict())
            if unknown:
                raise ValueError("Unsupported local recognition setting")
            updated = normalize_settings(dict(self._settings.to_dict(), **changes))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
            try:
                temporary.write_text(json.dumps(dict(version=1, **updated.to_dict()), ensure_ascii=False,
                                                indent=2) + "\n", encoding="utf-8")
                temporary.replace(self.path)
            finally:
                temporary.unlink(missing_ok=True)
            self._settings, self.load_error = updated, ""
            return updated
