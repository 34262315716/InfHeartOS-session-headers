"""Owner-scoped reusable focuses, separate from mutable drafts and sent messages.

The JSON backend owns immutable evidence copies. Blender's backend stores the
same document in a marked Text and packs its evidence into the blend file.
Neither backend is queried from drawing code.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
from threading import RLock
from time import time
from typing import Protocol
from uuid import uuid4

from .models import normalize_local_reference
from .performance import FOCUS_PERFORMANCE


SCHEMA_VERSION = 1
MAX_FOCUSES = 10000
MAX_ORDINAL = 2**31 - 1
EVIDENCE_KEYS = ("crop_path", "preview_path", "context_path", "evidence_path", "source_snapshot_path")
_LOCK = RLock()


class FocusStoreError(ValueError):
    """A focus owner or durable record cannot safely be changed."""


@dataclass(frozen=True)
class FocusOwner:
    kind: str
    id: str

    def __post_init__(self) -> None:
        if self.kind not in {"blend", "asset", "session"} or not self.id or len(self.id) > 256:
            raise FocusStoreError("Invalid focus owner")

    @property
    def key(self) -> str:
        return self.kind + ":" + self.id


@dataclass(frozen=True)
class FocusRecord:
    id: str
    owner: FocusOwner
    revision: int
    generation: int
    metadata: dict
    origin: str = "manual"
    parent_id: str = ""
    migration_id: str = ""
    created_at: float = 0.0
    display_ordinal: int = 0

    def reference(self) -> dict:
        value = deepcopy(self.metadata)
        value.update(focus_id=self.id, focus_revision=self.revision,
                     focus_generation=self.generation, focus_owner=self.owner.key,
                     focus_ordinal=self.display_ordinal)
        return value

    def to_dict(self) -> dict:
        return dict(id=self.id, owner=dict(kind=self.owner.kind, id=self.owner.id),
                    revision=self.revision, generation=self.generation, metadata=deepcopy(self.metadata),
                    origin=self.origin, parent_id=self.parent_id, migration_id=self.migration_id,
                    created_at=self.created_at, display_ordinal=self.display_ordinal)


def clean_metadata(raw: dict) -> dict:
    value = normalize_local_reference(raw)
    if not value:
        raise FocusStoreError("The focus has no valid source reference")
    for key in ("focus_id", "focus_owner", "focus_revision", "focus_generation", "focus_ordinal"):
        value.pop(key, None)
    # Provenance is local metadata and must survive owner changes independently.
    sources = raw.get("source_locations")
    if isinstance(sources, (list, tuple)):
        value["source_locations"] = deepcopy(list(sources[:32]))
    return value


def decode_record(raw: dict, owner: FocusOwner) -> FocusRecord:
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), str) or not raw["id"]:
        raise FocusStoreError("Invalid saved focus")
    expected = {"kind": owner.kind, "id": owner.id}
    if raw.get("owner") != expected:
        raise FocusStoreError("The focus belongs to another owner")
    revision, generation = raw.get("revision"), raw.get("generation")
    if type(revision) is not int or revision < 1 or type(generation) is not int or generation < 1:
        raise FocusStoreError("Invalid focus revision")
    ordinal = raw.get("display_ordinal", 0)
    if type(ordinal) is not int or not 0 <= ordinal <= MAX_ORDINAL:
        raise FocusStoreError("Invalid focus display number")
    return FocusRecord(raw["id"], owner, revision, generation, clean_metadata(raw.get("metadata", {})),
                       "automatic" if raw.get("origin") == "automatic" else "manual",
                       str(raw.get("parent_id", ""))[:256], str(raw.get("migration_id", ""))[:256],
                       float(raw.get("created_at", 0)), ordinal)


def new_document(owner: FocusOwner) -> dict:
    return dict(version=SCHEMA_VERSION, owner=dict(kind=owner.kind, id=owner.id), records=[], transactions=[],
                ordinal_highwater=0)


def decode_document(raw: dict, owner: FocusOwner) -> dict:
    if not isinstance(raw, dict) or raw.get("version") != SCHEMA_VERSION:
        raise FocusStoreError("This focus storage version is not supported")
    if raw.get("owner") != {"kind": owner.kind, "id": owner.id}:
        raise FocusStoreError("The focus collection belongs to another owner")
    rows = raw.get("records")
    if not isinstance(rows, list) or len(rows) > MAX_FOCUSES:
        raise FocusStoreError("Invalid focus collection")
    records = [decode_record(row, owner).to_dict() for row in rows]
    if len({row["id"] for row in records}) != len(records):
        raise FocusStoreError("Duplicate focus identities in storage")
    highwater = raw.get("ordinal_highwater", 0)
    if type(highwater) is not int or not 0 <= highwater <= MAX_ORDINAL:
        raise FocusStoreError("Invalid focus display number")
    assigned = [row["display_ordinal"] for row in records if row["display_ordinal"]]
    if len(set(assigned)) != len(assigned):
        raise FocusStoreError("Duplicate focus display numbers in storage")
    highwater = max([highwater, *assigned])
    # Legacy rows get deterministic numbers in the read cache. Only a real
    # mutation publishes them; drawing or opening a file never writes data.
    for row in records:
        if not row["display_ordinal"]:
            if highwater >= MAX_ORDINAL:
                raise FocusStoreError("The focus display number limit was reached")
            highwater += 1
            row["display_ordinal"] = highwater
    transactions = raw.get("transactions", [])
    if not isinstance(transactions, list) or len(transactions) > 20000:
        raise FocusStoreError("Invalid focus transactions")
    return dict(version=SCHEMA_VERSION, owner=raw["owner"], records=records, ordinal_highwater=highwater,
                transactions=[value for value in transactions if isinstance(value, str) and len(value) <= 256])


class FocusBackend(Protocol):
    owner: FocusOwner

    def read(self) -> dict: ...
    def write(self, data: dict) -> None: ...
    def preserve_evidence(self, metadata: dict) -> dict: ...
    def resolve_evidence(self, metadata: dict) -> dict: ...
    def begin_evidence(self) -> None: ...
    def finish_evidence(self, success: bool) -> None: ...


def session_focus_directory(directory: Path, session_id: str) -> Path:
    if not session_id or Path(session_id).name != session_id or session_id in {".", ".."}:
        raise FocusStoreError("Invalid focus session")
    return Path(directory) / (session_id + ".focus")


class FileFocusBackend:
    """Durable session/asset collection; never writes beside the source image."""

    def __init__(self, directory: Path, owner: FocusOwner) -> None:
        self.directory, self.owner = Path(directory), owner
        self.index = self.directory / "index.json"
        self._staged: list[Path] = []

    def begin_evidence(self) -> None:
        self._staged = []

    def finish_evidence(self, success: bool) -> None:
        if not success:
            for path in self._staged:
                path.unlink(missing_ok=True)
        self._staged = []

    def read(self) -> dict:
        with _LOCK:
            if not self.index.exists():
                return new_document(self.owner)
            try:
                return decode_document(json.loads(self.index.read_text("utf-8")), self.owner)
            except (OSError, json.JSONDecodeError) as error:
                raise FocusStoreError("Cannot read the saved focus collection") from error

    def write(self, data: dict) -> None:
        value = decode_document(data, self.owner)
        with _LOCK:
            self.directory.mkdir(parents=True, exist_ok=True)
            temporary = self.directory / (".index-" + uuid4().hex + ".tmp")
            try:
                with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                    json.dump(value, handle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, self.index)
            finally:
                temporary.unlink(missing_ok=True)

    def preserve_evidence(self, metadata: dict) -> dict:
        result = deepcopy(metadata)
        if isinstance(result.get("sample_reference"), dict):
            result["sample_reference"] = self.preserve_evidence(result["sample_reference"])
        for key in EVIDENCE_KEYS:
            path = metadata.get(key, "")
            if not path:
                continue
            source = Path(path)
            if not source.is_file():
                raise FocusStoreError("The focus evidence is no longer available")
            raw = source.read_bytes()
            if not raw or len(raw) > 128 * 1024 * 1024:
                raise FocusStoreError("The focus evidence is empty or too large")
            digest = hashlib.sha256(raw).hexdigest()
            target = self.directory / "evidence" / (digest + source.suffix.lower())
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                temporary = target.with_name("." + uuid4().hex + ".tmp")
                try:
                    temporary.write_bytes(raw)
                    os.replace(temporary, target)
                    self._staged.append(target)
                finally:
                    temporary.unlink(missing_ok=True)
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise FocusStoreError("The focus evidence could not be verified")
            result[key] = str(target)
        return result

    def resolve_evidence(self, metadata: dict) -> dict:
        # Repair a moved owner directory without searching the original file.
        value = deepcopy(metadata)
        if isinstance(value.get("sample_reference"), dict):
            value["sample_reference"] = self.resolve_evidence(value["sample_reference"])
        for key in EVIDENCE_KEYS:
            if value.get(key):
                original = Path(value[key])
                target = self.directory / "evidence" / original.name
                if target.is_file():
                    value[key] = str(target)
        return value


class FocusStore:
    def __init__(self, backend: FocusBackend) -> None:
        self.backend = backend
        self._records: dict[str, FocusRecord] = {}
        self._transactions: list[str] = []
        self._ordinal_highwater = 0
        self._state_dirty = False
        self.reload()

    @property
    def owner(self) -> FocusOwner:
        return self.backend.owner

    @property
    def snapshot(self) -> tuple[FocusRecord, ...]:
        # Frozen rows and fresh metadata prevent attachments mutating ownership.
        return tuple(deepcopy(record) for record in self._records.values())

    @property
    def transactions(self) -> tuple[str, ...]:
        return tuple(self._transactions)

    def reload(self) -> None:
        data = decode_document(self.backend.read(), self.owner)
        self._records = {row["id"]: decode_record(row, self.owner) for row in data["records"]}
        self._transactions = list(data["transactions"])
        self._ordinal_highwater = data["ordinal_highwater"]
        self._state_dirty = False

    def recover_pending(self) -> bool:
        """Reopened owners have no running jobs; never restart network work."""
        rows = dict(self._records)
        changed = False
        for identifier, record in self._records.items():
            if record.metadata.get("focus_state") not in {"preparing", "queued", "recognizing"}:
                continue
            value = record.to_dict()
            value["generation"] += 1
            value["metadata"]["focus_state"] = "unrecognized"
            rows[identifier] = decode_record(value, self.owner)
            changed = True
        if changed:
            self._commit(rows)
        return changed

    def get(self, identifier: str, *, resolve: bool = True) -> FocusRecord | None:
        row = self._records.get(identifier)
        if row is None:
            return None
        # Stored rows have already been validated. Status polling must not
        # re-normalize every anchor, candidate and nested sample on every tick.
        if not resolve:
            return deepcopy(row)
        with FOCUS_PERFORMANCE.measure("evidence_resolve"):
            return replace(row, metadata=self.backend.resolve_evidence(row.metadata))

    def update_state(self, identifier: str, state: str, *, expected_revision: int,
                     expected_generation: int) -> FocusRecord:
        """Presentation-only transitions never repack evidence or write the owner.

        A durable mutation, save or shutdown flushes the latest state. Losing a
        transient state on crash is safe: pending records recover as unrecognized.
        """
        old = self._records.get(identifier)
        if old is None:
            raise FocusStoreError("This focus no longer exists")
        if old.revision != expected_revision or old.generation != expected_generation:
            raise FocusStoreError("The focus changed before this result was ready")
        if state not in {"preparing", "queued", "recognizing", "ready", "failed", "cancelled", "unrecognized"}:
            raise FocusStoreError("Invalid focus state")
        if old.metadata.get("focus_state") != state:
            old = replace(old, metadata=dict(old.metadata, focus_state=state))
            self._records[identifier] = old
            self._state_dirty = True
        return deepcopy(old)

    def flush(self) -> None:
        if self._state_dirty:
            self._commit(dict(self._records))

    def _commit(self, records: dict[str, FocusRecord], transactions: list[str] | None = None) -> None:
        value = new_document(self.owner)
        value["records"] = [record.to_dict() for record in records.values()]
        value["transactions"] = list(self._transactions if transactions is None else transactions)
        value["ordinal_highwater"] = max([self._ordinal_highwater,
                                          *(record.display_ordinal for record in records.values())])
        with FOCUS_PERFORMANCE.measure("owner_write"):
            self.backend.write(value)
        self._records = records
        self._transactions = value["transactions"]
        self._ordinal_highwater = value["ordinal_highwater"]
        self._state_dirty = False

    def create(self, metadata: dict, *, identifier: str = "", origin: str = "manual",
               parent_id: str = "", migration_id: str = "", preserve: bool = True) -> FocusRecord:
        if migration_id:
            old = next((row for row in self._records.values() if row.migration_id == migration_id), None)
            if old is not None:
                return deepcopy(old)
        if len(self._records) >= MAX_FOCUSES:
            raise FocusStoreError("The focus collection is full")
        if self._ordinal_highwater >= MAX_ORDINAL:
            raise FocusStoreError("The focus display number limit was reached")
        identifier = identifier or str(uuid4())
        if identifier in self._records:
            raise FocusStoreError("This focus already exists")
        value = clean_metadata(metadata)
        self.backend.begin_evidence()
        try:
            if preserve:
                with FOCUS_PERFORMANCE.measure("evidence_preserve"):
                    value = self.backend.preserve_evidence(value)
            record = FocusRecord(identifier, self.owner, 1, 1, value, origin, parent_id, migration_id, time(),
                                 self._ordinal_highwater + 1)
            self._commit(dict(self._records, **{identifier: record}))
        except Exception:
            self.backend.finish_evidence(False)
            raise
        self.backend.finish_evidence(True)
        return deepcopy(record)

    def update(self, identifier: str, metadata: dict, *, expected_revision: int,
               expected_generation: int | None = None, manual: bool = False, preserve: bool = True,
               advance_generation: bool = False) -> FocusRecord:
        old = self._records.get(identifier)
        if old is None:
            raise FocusStoreError("This focus no longer exists")
        if old.revision != expected_revision or (expected_generation is not None and old.generation != expected_generation):
            raise FocusStoreError("The focus changed before this result was ready")
        value = clean_metadata(metadata)
        if not manual and old.metadata.get("label_origin") == "manual":
            for key in ("label", "label_origin", "label_base", "label_index"):
                if key in old.metadata:
                    value[key] = old.metadata[key]
        self.backend.begin_evidence()
        try:
            if preserve:
                with FOCUS_PERFORMANCE.measure("evidence_preserve"):
                    value = self.backend.preserve_evidence(value)
            record = FocusRecord(old.id, old.owner, old.revision + int(manual), old.generation + int(advance_generation),
                                 value, old.origin, old.parent_id, old.migration_id, old.created_at, old.display_ordinal)
            self._commit(dict(self._records, **{identifier: record}))
        except Exception:
            self.backend.finish_evidence(False)
            raise
        self.backend.finish_evidence(True)
        return deepcopy(record)

    def remove_many(self, identifiers: tuple[str, ...]) -> tuple[FocusRecord, ...]:
        wanted = set(identifiers)
        removed = tuple(row for key, row in self._records.items() if key in wanted)
        if removed:
            self._commit({key: row for key, row in self._records.items() if key not in wanted})
        return tuple(deepcopy(row) for row in removed)

    def remove(self, identifier: str) -> FocusRecord | None:
        old = self._records.get(identifier)
        if old is None:
            return None
        rows = dict(self._records)
        del rows[identifier]
        # Keep immutable files: undo and independently sent snapshots can own
        # them. Explicit owner deletion is responsible for evidence cleanup.
        self._commit(rows)
        return deepcopy(old)

    def restore(self, record: FocusRecord, *, advance_generation: bool = True) -> FocusRecord:
        if record.owner != self.owner:
            raise FocusStoreError("Cannot restore a focus to another owner")
        value = record.to_dict()
        if not value["display_ordinal"]:
            value["display_ordinal"] = self._ordinal_highwater + 1
        if advance_generation:
            value["generation"] += 1
        self.backend.begin_evidence()
        try:
            value["metadata"] = self.backend.preserve_evidence(value["metadata"])
            if value["metadata"].get("focus_state") in {"preparing", "queued", "recognizing"}:
                value["metadata"]["focus_state"] = "unrecognized"
            restored = decode_record(value, self.owner)
            self._commit(dict(self._records, **{restored.id: restored}))
        except Exception:
            self.backend.finish_evidence(False)
            raise
        self.backend.finish_evidence(True)
        return deepcopy(restored)

    def append_transaction(self, identifier: str) -> None:
        if identifier not in self._transactions:
            self._commit(dict(self._records), [*self._transactions, identifier])


def copy_focus(source: FocusStore, target: FocusStore, identifier: str, *, migration_id: str,
               metadata: dict | None = None, release_source: bool = False) -> FocusRecord:
    """Copy verified evidence before publishing; retry is idempotent.

    The source is released only after target commit. A failed source release
    intentionally leaves two valid owners rather than losing their evidence.
    """
    old = source.get(identifier)
    if old is None:
        existing = next((row for row in target.snapshot if row.migration_id == migration_id), None)
        if existing is not None:
            return existing
        raise FocusStoreError("This focus no longer exists")
    value = metadata if metadata is not None else old.metadata
    copied = target.create(value, parent_id=old.id, migration_id=migration_id, origin=old.origin)
    if release_source:
        source.remove(identifier)
    return copied
