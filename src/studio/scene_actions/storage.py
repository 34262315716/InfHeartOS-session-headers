"""File-only durable outputs and offline image-reference drafts."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import threading
from uuid import uuid4

from ..gui.asset_drag_payload import AssetDragPayload
from ..local_references.models import normalize_local_reference


_DRAFT_LOCK = threading.Lock()


class SceneActionStorage:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.draft_path = self.root / "image_reference_draft.json"

    def copy_results(self, items, *, export_directory=""):
        """Always create a fresh output; never overwrite a source or user file."""
        directory = Path(export_directory).expanduser() if export_directory else self.root / "results"
        directory.mkdir(parents=True, exist_ok=True)
        results = []
        for item in items:
            source = Path(item.path)
            if not source.is_file():
                raise ValueError("Source file no longer exists")
            stem = "".join(c if c.isalnum() or c in "-_ " else "_" for c in (item.label or source.stem))[:60].strip() or "asset"
            destination = directory / f"{stem}-{uuid4().hex[:12]}{source.suffix.lower()}"
            # xb guarantees that even a rare name collision cannot replace a file.
            with source.open("rb") as source_file, destination.open("xb") as target:
                shutil.copyfileobj(source_file, target)
            reference = normalize_local_reference(item.local_reference)
            if reference:
                original_crop = reference.get("crop_path", "")
                original_preview = reference.get("preview_path", "")
                if original_crop and Path(original_crop).resolve() == source.resolve():
                    reference["crop_path"] = str(destination.resolve())
                    if original_preview == original_crop:
                        reference["preview_path"] = str(destination.resolve())
            results.append(replace(item, path=str(destination.resolve()), scene_object="", scene_objects=(),
                                   items=(), group_items=(), source="scene_action_result", preview_path="",
                                   asset_id="", source_list_id="", source_index=-1, source_seq=0,
                                   token="", model_structure="", local_reference=reference))
        return tuple(results)

    def read_draft(self, *, target_identity=None):
        with _DRAFT_LOCK:
            entries = self._read_draft_entries()
            return tuple(AssetDragPayload("image", path=str(item["path"]), label=str(item.get("label", "")),
                                          source="scene_action_result", source_locations=item.get("source_locations", []),
                                          local_reference=normalize_local_reference(item.get("local_reference"))) for item in entries
                         if target_identity is None or not item.get("target_identity")
                         or item["target_identity"] == target_identity)

    def _read_draft_entries(self):
        if not self.draft_path.exists():
            return ()
        payload = json.loads(self.draft_path.read_text(encoding="utf-8"))
        if payload.get("schema") != 1 or not isinstance(payload.get("items"), list):
            raise ValueError("The local image-reference draft is invalid")
        if any(not isinstance(item, dict) or not isinstance(item.get("path"), str)
               or not isinstance(item.get("target_identity", ""), str) for item in payload["items"]):
            raise ValueError("The local image-reference draft is invalid")
        return tuple(payload["items"])

    def _write_draft(self, items):
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.draft_path.with_name(f".{self.draft_path.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("x", encoding="utf-8", newline="\n") as handle:
                json.dump({"schema": 1, "items": list(items)},
                          handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.draft_path)
        finally:
            temporary.unlink(missing_ok=True)

    def append_draft(self, items, *, target_identity=""):
        with _DRAFT_LOCK:
            previous = self._read_draft_entries()
            entries = tuple({"path": item.path, "label": item.label, "target_identity": target_identity,
                             "source_locations": item.source_locations,
                             "local_reference": normalize_local_reference(item.local_reference)} for item in items)
            unique = {item["path"]: item for item in (*previous, *entries)}
            self._write_draft(tuple(unique.values()))
            return len(unique)

    def remove_draft_paths(self, paths):
        with _DRAFT_LOCK:
            removed = set(paths)
            remaining = tuple(item for item in self._read_draft_entries() if item["path"] not in removed)
            self._write_draft(remaining)
            return len(remaining)
