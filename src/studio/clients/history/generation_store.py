"""Independent, file-global records for the Generation History surface."""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import RLock
from uuid import uuid4

from .media import heal_history_records, history_media_root


INDEX_VERSION = 1
INDEX_FILENAME = "generations.json"
LEGACY_INDEX_FILENAME = "history.json"
MAX_INDEX_BYTES = 64 * 1024 * 1024
_LOCK = RLock()
JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


def generation_history_path() -> Path:
    return history_media_root() / INDEX_FILENAME


def _valid_payload(payload: JsonValue) -> bool:
    return (
        isinstance(payload, dict)
        and payload.get("version") == INDEX_VERSION
        and isinstance(payload.get("items"), list)
    )


def _read_payload(path: Path) -> list[dict]:
    if not path.exists():
        return []
    if path.stat().st_size > MAX_INDEX_BYTES:
        raise ValueError("The generation history is too large")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not _valid_payload(payload):
        raise ValueError("The generation history is invalid")
    return heal_history_records([value for value in payload["items"] if isinstance(value, dict)], path.parent)


def _write_payload(path: Path, items: list[dict]) -> None:
    payload = {"version": INDEX_VERSION, "items": items}
    raw = (json.dumps(payload, ensure_ascii=True, separators=(",", ":")) + "\n").encode("utf-8")
    if len(raw) > MAX_INDEX_BYTES:
        raise ValueError("The generation history is too large")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _migrate_legacy_index(path: Path) -> list[dict]:
    legacy = path.with_name(LEGACY_INDEX_FILENAME)
    if not legacy.exists():
        return []
    try:
        if legacy.stat().st_size > MAX_INDEX_BYTES:
            return []
        payload = json.loads(legacy.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return []
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        return []
    return heal_history_records([value for value in payload["items"] if isinstance(value, dict)], path.parent)


def _record_key(record: dict) -> tuple[str, str | int] | None:
    task_id = record.get("task_id")
    if isinstance(task_id, str) and task_id:
        scope = record.get("scope")
        scope_key = json.dumps(scope, sort_keys=True, separators=(",", ":")) if isinstance(scope, dict) else ""
        return ("task", f"{scope_key}:{task_id}" if scope_key else task_id)
    index = record.get("index")
    if task_id in (None, "") and type(index) is int and index > 0:
        return ("index", index)
    return None


def read_generation_records() -> list[dict]:
    """Read records that are never deleted by Asset Workshop history."""
    path = generation_history_path()
    with _LOCK:
        if path.exists():
            return _read_payload(path)
        migrated = _migrate_legacy_index(path)
        if migrated:
            _write_payload(path, migrated)
        return migrated


def upsert_generation_record(record: dict) -> None:
    """Persist a snapshot without sharing the mutable StudioHistory object."""
    upsert_generation_records([record])


def upsert_generation_records(records: list[dict]) -> None:
    """Merge snapshots in one transaction, preserving archived workshop items."""
    if not records:
        return
    # Normalize tuples and detach mutable values before comparing to disk JSON.
    snapshots = json.loads(json.dumps(records, ensure_ascii=True))
    with _LOCK:
        path = generation_history_path()
        exists = path.exists()
        items = _read_payload(path) if exists else _migrate_legacy_index(path)
        positions: dict[tuple[str, str | int], int] = {}
        for index, existing in enumerate(items):
            key = _record_key(existing)
            if key is not None:
                positions.setdefault(key, index)
        original_count = len(items)
        changed = not exists
        for snapshot in snapshots:
            key = _record_key(snapshot)
            match = positions.get(key) if key is not None else None
            if match is None:
                if key is not None:
                    positions[key] = len(items)
                items.append(snapshot)
                changed = True
            elif items[match] != snapshot:
                items[match] = snapshot
                changed = True
        if changed:
            # Match successive single-record inserts without repeated list shifts.
            merged = list(reversed(items[original_count:])) + items[:original_count]
            _write_payload(path, merged)


__all__ = [
    "generation_history_path", "read_generation_records",
    "upsert_generation_record", "upsert_generation_records",
]
