"""Asset-owned focus snapshots copied before the library manifest is published."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

from ..core.source_locations import merge_source_locations, normalize_source_locations
from ..local_references.models import normalize_local_reference
from ..local_references.focus_store import EVIDENCE_KEYS, FileFocusBackend, FocusOwner, FocusStore


MAX_ASSET_FOCUSES = 256


def normalize_asset_focuses(values: list[dict] | tuple[dict, ...] | None) -> list[dict]:
    if values is None:
        return []
    if not isinstance(values, (list, tuple)) or len(values) > MAX_ASSET_FOCUSES:
        raise ValueError("Invalid asset focus collection")
    output: list[dict] = []
    positions: dict[str, int] = {}
    for raw in values:
        value = normalize_local_reference(raw)
        if not value:
            raise ValueError("Invalid asset local reference")
        sources = normalize_source_locations(raw.get("source_locations"))
        if sources:
            value["source_locations"] = sources
        key = json.dumps((value.get("focus_owner", ""), value.get("focus_id") or value["id"],
            value.get("focus_revision", 0), value.get("source_revision", "")), sort_keys=True)
        if key in positions:
            index = positions[key]
            combined = merge_source_locations(output[index].get("source_locations"), sources)
            output[index] = value
            if combined:
                output[index]["source_locations"] = combined
        else:
            positions[key] = len(output)
            output.append(value)
    return output


def merge_asset_focuses(existing: list[dict], incoming: list[dict]) -> list[dict]:
    # Normalize individually so a batch of repeated identities does not hit the
    # limit merely because it contains duplicates of the same snapshot.
    combined = normalize_asset_focuses(existing)
    for value in normalize_asset_focuses(incoming):
        key = value.get("focus_id") or value["id"]
        index = next((i for i, old in enumerate(combined)
                      if (old.get("focus_id") or old["id"]) == key
                      and old.get("focus_owner") == value.get("focus_owner")), None)
        if index is None:
            combined.append(value)
        else:
            sources = merge_source_locations(combined[index].get("source_locations"), value.get("source_locations"))
            combined[index] = value
            if sources:
                combined[index]["source_locations"] = sources
    if len(combined) > MAX_ASSET_FOCUSES:
        raise ValueError("This asset has too many saved focuses")
    return combined


def asset_focus_directory(root: Path, asset_id: str) -> Path:
    return root / "focuses" / hashlib.sha256(asset_id.encode("utf-8")).hexdigest()


def resolve_asset_focuses(root: Path, asset_id: str, values: list[dict]) -> list[dict]:
    """Pure path rebasing for a moved library; never read files from a draw call."""
    directory = asset_focus_directory(root, asset_id) / "evidence"
    def resolve(value: dict) -> dict:
        result = deepcopy(value)
        for key in EVIDENCE_KEYS:
            if result.get(key):
                result[key] = str(directory / Path(result[key]).name)
        if isinstance(result.get("sample_reference"), dict):
            result["sample_reference"] = resolve(result["sample_reference"])
        return result
    return [resolve(value) if value.get("focus_owner") == "asset:" + asset_id else deepcopy(value)
            for value in values]


def _verify_evidence(value: dict) -> None:
    paths = {Path(value[key]) for key in EVIDENCE_KEYS if value.get(key)}
    sample = value.get("sample_reference")
    if isinstance(sample, dict):
        paths.update(Path(sample[key]) for key in EVIDENCE_KEYS if sample.get(key))
    for path in paths:
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != path.stem:
            raise ValueError("The saved focus evidence is missing or damaged")


@dataclass(frozen=True)
class _Before:
    directory: Path
    index: bytes | None
    evidence: frozenset[str]


class AssetFocusTransaction:
    """Rollback focus indices and newly copied evidence if manifest commit fails.

    The caller holds the asset library's exclusive writer lock for preservation,
    manifest publication and rollback. Existing immutable evidence is untouched.
    """
    def __init__(self, root: Path) -> None:
        self.root = root
        self._before: dict[str, _Before] = {}

    def preserve(self, asset_id: str, values: list[dict]) -> list[dict]:
        if not values:
            return []
        directory = asset_focus_directory(self.root, asset_id)
        owner = FocusOwner("asset", asset_id)
        backend = FileFocusBackend(directory, owner)
        if asset_id not in self._before:
            self._before[asset_id] = _Before(directory,
                backend.index.read_bytes() if backend.index.exists() else None,
                frozenset(path.name for path in (directory / "evidence").glob("*") if path.is_file()))
        store = FocusStore(backend)
        result = []
        for value in normalize_asset_focuses(values):
            if value.get("focus_owner") == owner.key and value.get("focus_id"):
                existing = store.get(value["focus_id"])
                if existing is not None:
                    _verify_evidence(existing.metadata)
                    result.append(existing.reference())
                    continue
            parent = value.get("focus_id") or value["id"]
            identity = (value.get("focus_owner", ""), parent, value.get("focus_revision", 0),
                        value.get("focus_generation", 0), value.get("source_revision", ""), asset_id)
            migration_id = "library:" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()
            record = store.create(value, migration_id=migration_id, parent_id=parent)
            record = store.get(record.id)
            _verify_evidence(record.metadata)
            result.append(record.reference())
        return result

    def rollback(self) -> None:
        for before in reversed(tuple(self._before.values())):
            directory = before.directory
            directory.resolve().relative_to(self.root.resolve())
            index = directory / "index.json"
            if before.index is None:
                index.unlink(missing_ok=True)
            else:
                temporary = directory / (".rollback-" + uuid4().hex + ".tmp")
                try:
                    temporary.write_bytes(before.index)
                    os.replace(temporary, index)
                finally:
                    temporary.unlink(missing_ok=True)
            evidence_dir = directory / "evidence"
            for path in evidence_dir.glob("*"):
                if path.is_file() and path.name not in before.evidence:
                    path.unlink()
            if evidence_dir.exists() and not any(evidence_dir.iterdir()):
                evidence_dir.rmdir()
            if directory.exists() and not any(directory.iterdir()):
                directory.rmdir()
        self._before.clear()
