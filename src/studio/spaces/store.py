"""Versioned blend-owned map metadata; no file-system or draw-time writes."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from uuid import UUID, uuid4

import bpy


TEXT_NAME = ".InfHeartOS.SpaceMap"
TEXT_MARKER = "infheartos_space_map"
SCHEMA_VERSION = 1
_cached_document_id = ""


def cached_document_id():
    """The draw-time identity, already refreshed by host indexing/capture."""
    return _cached_document_id


@bpy.app.handlers.persistent
def reset_document_cache(*_args):
    global _cached_document_id
    _cached_document_id = ""


def register_store_lifecycle():
    for name in ("load_pre", "undo_pre", "redo_pre"):
        handlers = getattr(bpy.app.handlers, name)
        if reset_document_cache not in handlers:
            handlers.append(reset_document_cache)


def unregister_store_lifecycle():
    for name in ("load_pre", "undo_pre", "redo_pre"):
        handlers = getattr(bpy.app.handlers, name)
        while reset_document_cache in handlers:
            handlers.remove(reset_document_cache)
    reset_document_cache()


def _uuid(value):
    try:
        return str(UUID(value)) if isinstance(value, str) else ""
    except (ValueError, TypeError, AttributeError):
        return ""


def new_document():
    return {"schema_version": SCHEMA_VERSION, "document_id": str(uuid4()),
            "groups": [], "spaces": {}, "relations": []}


def decode_document(raw):
    """Validate the stored contract before replacing any live metadata."""
    data = json.loads(raw) if isinstance(raw, str) else deepcopy(raw)
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("This space map format is not supported")
    identifier = _uuid(data.get("document_id"))
    if not identifier:
        raise ValueError("The saved space map identity is invalid")
    result = {"schema_version": SCHEMA_VERSION, "document_id": identifier,
              "groups": [], "spaces": {}, "relations": []}
    groups = data.get("groups", [])
    spaces = data.get("spaces", {})
    relations = data.get("relations", [])
    if not isinstance(groups, list) or not isinstance(spaces, dict) or not isinstance(relations, list):
        raise ValueError("The saved space map is invalid")
    seen = set()
    for item in groups:
        if not isinstance(item, dict):
            continue
        key, name = str(item.get("id", "")), str(item.get("name", "")).strip()
        if key and name and key not in seen:
            result["groups"].append({"id": key, "name": name})
            seen.add(key)
    for key, item in spaces.items():
        if not isinstance(key, str) or not isinstance(item, dict):
            continue
        position = item.get("position", [0, 0])
        if (not isinstance(position, (list, tuple)) or len(position) != 2
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in position)):
            position = [0, 0]
        group = str(item.get("group_id", ""))
        result["spaces"][key] = {"group_id": group if group in seen else "",
                                  "position": [float(v) for v in position]}
    seen.clear()
    for item in relations:
        if not isinstance(item, dict):
            continue
        key, source, target = (str(item.get(field, "")) for field in ("id", "source_id", "target_id"))
        kind = item.get("kind", "workflow")
        if not key or not source or not target or key in seen or kind not in {"workflow", "transfer"}:
            continue
        count = item.get("count", 1)
        result["relations"].append({"id": key, "source_id": source, "target_id": target,
                                    "kind": kind, "label": str(item.get("label", "")),
                                    "count": max(1, count if type(count) is int else 1)})
        seen.add(key)
    return result


def _text(create=False):
    # Resolve by marker rather than name, so a user's same-named text is safe.
    candidates = [text for text in bpy.data.texts
                  if TEXT_MARKER in text and getattr(text, "library", None) is None]
    if len(candidates) > 1:
        raise ValueError("Multiple space map records were found")
    if candidates:
        if candidates[0].get(TEXT_MARKER) != SCHEMA_VERSION:
            raise ValueError("This space map format is not supported")
        return candidates[0]
    if not create:
        return None
    text = bpy.data.texts.new(TEXT_NAME)
    text[TEXT_MARKER] = SCHEMA_VERSION
    text.use_fake_user = True
    return text


def read_document(*, create=False):
    global _cached_document_id
    text = _text(create)
    if text is None:
        _cached_document_id = ""
        return None
    raw = text.as_string()
    if not raw:
        if not create:
            return None
        data = new_document()
        text.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        _cached_document_id = data["document_id"]
        return data
    value = decode_document(raw)
    _cached_document_id = value["document_id"]
    return value


def write_document(data):
    global _cached_document_id
    value = decode_document(data)
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    text = _text(True)
    if text.as_string() != raw:
        text.clear()
        text.write(raw)
    text.use_fake_user = True
    _cached_document_id = value["document_id"]
    return value


def document_id(*, create=False):
    value = read_document(create=create)
    return value["document_id"] if value else ""


class SpaceMapStore:
    """Only the host timer owns this transient copy; reload after undo/load."""

    def __init__(self):
        self.data = None

    def load(self):
        self.data = read_document(create=True)
        return self.data

    def reset(self):
        self.data = None
        reset_document_cache()

    def commit(self, value):
        self.data = write_document(value)

    def ensure_spaces(self, identifiers):
        value = deepcopy(self.data)
        changed = False
        for identifier in identifiers:
            if identifier not in value["spaces"]:
                index = len(value["spaces"])
                value["spaces"][identifier] = {"group_id": "", "position": [(index % 4) * 300., (index // 4) * 240.]}
                changed = True
        if changed:
            self.commit(value)
        return changed

    def apply(self, action, *, target_id="", name="", data=None):
        value = deepcopy(self.data)
        if action == "group_create":
            name = str(name).strip()
            if not name:
                raise ValueError("Enter a group name")
            value["groups"].append({"id": str(uuid4()), "name": name})
        elif action in {"group_rename", "group_delete"}:
            group = next((g for g in value["groups"] if g["id"] == target_id), None)
            if group is None:
                raise ValueError("This group no longer exists")
            if action == "group_rename":
                if not str(name).strip():
                    raise ValueError("Enter a group name")
                group["name"] = str(name).strip()
            else:
                value["groups"].remove(group)
                for space in value["spaces"].values():
                    if space["group_id"] == target_id:
                        space["group_id"] = ""
        elif action == "set_group":
            if data and not any(g["id"] == data for g in value["groups"]):
                raise ValueError("This group no longer exists")
            value["spaces"][target_id]["group_id"] = str(data or "")
        elif action == "move_node":
            if (not isinstance(data, (tuple, list)) or len(data) != 2
                    or any(type(n) not in (int, float) or not math.isfinite(n) for n in data)):
                raise ValueError("Invalid space position")
            value["spaces"][target_id]["position"] = list(data)
        elif action == "arrange":
            for index, identifier in enumerate(data):
                if identifier in value["spaces"]:
                    value["spaces"][identifier]["position"] = [(index % 4) * 300., (index // 4) * 240.]
        elif action in {"relation_add", "transfer_record"}:
            source_id = data["source_id"]
            if source_id == target_id:
                if action == "transfer_record":
                    return
                raise ValueError("Choose another space for this connection")
            kind = "transfer" if action == "transfer_record" else "workflow"
            existing = next((r for r in value["relations"] if r["source_id"] == source_id
                             and r["target_id"] == target_id and r["kind"] == kind), None)
            if existing:
                if kind == "transfer":
                    existing["count"] += max(1, data.get("count", 1))
                else:
                    existing["label"] = str(name).strip()
            else:
                value["relations"].append({"id": str(uuid4()), "source_id": source_id,
                    "target_id": target_id, "kind": kind, "label": str(name).strip(),
                    "count": max(1, data.get("count", 1)) if kind == "transfer" else 1})
        elif action in {"relation_delete", "relation_rename"}:
            relation = next((r for r in value["relations"] if r["id"] == target_id), None)
            if relation is None or relation["kind"] != "workflow":
                raise ValueError("This workflow connection no longer exists")
            if action == "relation_delete":
                value["relations"].remove(relation)
            else:
                relation["label"] = str(name).strip()
        else:
            raise ValueError("Unknown space map operation")
        self.commit(value)
