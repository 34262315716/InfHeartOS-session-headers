"""Global local generation-history index with one-time blend-file migration."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
from uuid import uuid4

from .media import heal_history_records, history_media_root


MARKER = "infheartos_generation_history"
VERSION = 1
INDEX_VERSION = 1
INDEX_FILENAME = "history.json"
MAX_INDEX_BYTES = 64 * 1024 * 1024


def history_index_path() -> Path:
    return history_media_root() / INDEX_FILENAME


def _text():
    import bpy

    matches = [text for text in bpy.data.texts if MARKER in text and text.library is None]
    if len(matches) > 1:
        raise ValueError("The document contains duplicate task histories")
    if matches and matches[0].get(MARKER) != VERSION:
        raise ValueError("Unsupported document task history version")
    return matches[0] if matches else None


def _timestamp(value) -> float:
    return float(value) if type(value) in (int, float) and math.isfinite(value) else 0.0


def merge_legacy_records(groups: list[list[dict]]) -> list[dict]:
    records: dict[str, dict] = {}
    anonymous: list[dict] = []
    for group in groups:
        for value in group:
            if not isinstance(value, dict) or not isinstance(value.get("spec"), dict):
                continue
            item = copy.deepcopy(value)
            identifier = item.get("task_id")
            if not isinstance(identifier, str) or not identifier:
                anonymous.append(item)
                continue

            def rank(entry: dict) -> tuple[bool, float, bool]:
                def number(name: str) -> float:
                    return _timestamp(entry.get(name))

                return (
                    bool(entry.get("outputs")),
                    max(number("finished_at"), number("timestamp"), number("started_at")),
                    entry.get("status") in {"success", "failed", "cancelled"},
                )

            scope = item.get("scope")
            if isinstance(scope, dict):
                identifier = json.dumps(scope, sort_keys=True, separators=(",", ":")) + ":" + identifier
            previous = records.get(identifier)
            if previous is None or rank(item) > rank(previous):
                records[identifier] = item
    values = [*records.values(), *anonymous]
    values.sort(
        key=lambda item: _timestamp(item.get("created_at"))
        or _timestamp(item.get("timestamp")),
        reverse=True,
    )
    used: set[int] = set()
    next_index = max(
        (
            item["index"]
            for item in values
            if type(item.get("index")) is int and item["index"] > 0
        ),
        default=0,
    )
    for item in values:
        index = item.get("index")
        if type(index) is not int or index < 1 or index in used:
            next_index += 1
            item["index"] = next_index
        used.add(item["index"])
    return values


def _document_record_groups() -> list[list[dict]]:
    import bpy

    text = _text()
    if text is not None:
        try:
            payload = json.loads(text.as_string())
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError("The document task history is invalid") from exc
        if (
            not isinstance(payload, dict)
            or payload.get("version") != VERSION
            or not isinstance(payload.get("items"), list)
        ):
            raise ValueError("The document task history is invalid")
        return [payload["items"]]
    groups: list[list[dict]] = []
    for scene in bpy.data.scenes:
        try:
            raw = json.loads(scene.blender_ai_studio_property.generate_history)
            if isinstance(raw, list):
                groups.append(raw)
        except (AttributeError, json.JSONDecodeError, ReferenceError, TypeError):
            continue
    return groups


def _source_digest(groups: list[list[dict]]) -> str:
    if not groups:
        return ""
    canonical = json.dumps(groups, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_index(path: Path) -> tuple[list[dict], set[str]]:
    if not path.exists():
        return [], set()
    try:
        if path.stat().st_size > MAX_INDEX_BYTES:
            raise ValueError("The local generation history is too large")
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError("The local generation history is invalid") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("version") != INDEX_VERSION
        or not isinstance(payload.get("items"), list)
        or not isinstance(payload.get("migrated_sources", []), list)
    ):
        raise ValueError("The local generation history is invalid")
    sources = {
        value
        for value in payload.get("migrated_sources", [])
        if isinstance(value, str) and value
    }
    # A damaged or hand-edited index may contain scalars alongside records.
    # Ignore those entries at the storage boundary instead of allowing one
    # malformed value to abort restoration of every valid history item.
    items = [value for value in payload["items"] if isinstance(value, dict)]
    return heal_history_records(items, path.parent), sources


def _write_index(path: Path, items: list[dict], migrated_sources: set[str]) -> None:
    payload = {
        "version": INDEX_VERSION,
        "items": items,
        "migrated_sources": sorted(migrated_sources),
    }
    raw = (json.dumps(payload, ensure_ascii=True, separators=(",", ":")) + "\n").encode("utf-8")
    if len(raw) > MAX_INDEX_BYTES:
        raise ValueError("The local generation history is too large")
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


def read_records() -> list[dict]:
    path = history_index_path()
    disk_exists = path.exists()
    items, migrated_sources = _read_index(path)
    try:
        document_groups = _document_record_groups()
    except ValueError:
        if disk_exists:
            return items
        raise
    source_digest = _source_digest(document_groups)
    if source_digest and source_digest not in migrated_sources:
        items = merge_legacy_records([items, *document_groups])
        migrated_sources.add(source_digest)
        _write_index(path, items, migrated_sources)
    elif not disk_exists:
        _write_index(path, items, migrated_sources)
    return items


def write_records(items: list[dict]) -> None:
    path = history_index_path()
    _existing, migrated_sources = _read_index(path)
    _write_index(path, items, migrated_sources)
