"""Model sizes for drop previews, keyed by the source file and its stamp.

A scene drop records the size its import really produced. Background preview
preparation records the importer's raw size (``raw``), which a history GLB's
drop turns a quarter, swapping X and Y (``ops/asset_drop.py``). An edited file
is measured again because its stamp changes. The file is a small JSON map,
read once per session; writes happen only after an import or a preparation.
"""
from __future__ import annotations

from collections.abc import Sequence
import json
import math
import os
from pathlib import Path
import threading

from .paths import app_data_dir

FILE_NAME = "model_extents.json"
# Entries kept; the oldest go first.
LIMIT = 4096

_lock = threading.Lock()
_entries: dict[str, dict] | None = None
# Tests point the store at a temporary file.
store_path: Path | None = None


def _file() -> Path:
    return store_path if store_path is not None else app_data_dir() / FILE_NAME


def _key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _stamp(path: str) -> list[int] | None:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return [stat.st_size, stat.st_mtime_ns]


def _load() -> dict[str, dict]:
    global _entries
    if _entries is None:
        try:
            data = json.loads(_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        _entries = data if isinstance(data, dict) else {}
    return _entries


def reset() -> None:
    """Forget the session memo (tests, or a different store)."""
    global _entries
    with _lock:
        _entries = None


def _valid(size: Sequence[float]) -> bool:
    return (len(size) == 3 and all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0.0
                                   for value in size) and max(size) > 0.0)


def model_extent(path: str) -> tuple[tuple[float, float, float], bool] | None:
    """The recorded (size, raw) of the model file at ``path`` in its current state, or None."""
    if not path:
        return None
    with _lock:
        entry = _load().get(_key(path))
    stamp = _stamp(path)
    if not isinstance(entry, dict) or stamp is None or entry.get("stamp") != stamp:
        return None
    size = entry.get("size")
    if not isinstance(size, list) or not _valid(size):
        return None
    return (float(size[0]), float(size[1]), float(size[2])), bool(entry.get("raw", False))


def record_model_extent(path: str, size: Sequence[float], *, raw: bool = False) -> None:
    """Remember ``size`` for the file's current state; a raw size never replaces an imported one."""
    stamp = _stamp(path) if path else None
    if stamp is None or not _valid(tuple(size)):
        return
    key = _key(path)
    with _lock:
        entries = _load()
        known = entries.get(key)
        if raw and isinstance(known, dict) and known.get("stamp") == stamp and not known.get("raw", False):
            return
        entries.pop(key, None)
        entries[key] = {"stamp": stamp, "size": [round(float(value), 6) for value in size], "raw": raw}
        while len(entries) > LIMIT:
            entries.pop(next(iter(entries)))
        data = json.dumps(entries, separators=(",", ":"))
    target = _file()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    temporary.write_text(data, encoding="utf-8")
    os.replace(temporary, target)
