from __future__ import annotations

import time
import hashlib
import uuid
from dataclasses import dataclass, field
from typing import Any

from ..core.asset_list import MediaType
from ..core.source_locations import normalize_source_locations
from .focuses import normalize_asset_focuses


ASSET_LIBRARY_SCHEMA_VERSION = 8


def _new_id() -> str:
    return uuid.uuid4().hex


def _now() -> float:
    return time.time()


@dataclass
class AssetCollection:
    """A user-created folder grouping managed assets inside one library."""

    name: str
    id: str = field(default_factory=_new_id)
    created_at: float = field(default_factory=_now)
    updated_at: float = field(default_factory=_now)

    parent_id: str = ""
    # Saved browser query; empty means a normal folder.
    query: dict = field(default_factory=dict)
    # Optional theme production metadata; membership remains collection_ids.
    theme: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "parent_id": self.parent_id,
            "query": dict(self.query),
            "theme": dict(self.theme),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AssetCollection":
        if not isinstance(data, dict):
            raise TypeError("collection entry must be an object")
        return cls(
            id=str(data.get("id") or _new_id()),
            name=str(data.get("name") or "Folder"),
            parent_id=str(data.get("parent_id") or ""),
            query=dict(data["query"]) if isinstance(data.get("query"), dict) else {},
            theme=dict(data["theme"]) if isinstance(data.get("theme"), dict) else {},
            created_at=float(data.get("created_at") or _now()),
            updated_at=float(data.get("updated_at") or _now()),
        )


@dataclass
class ManagedAsset:
    display_name: str
    media_type: MediaType
    sha256: str
    managed_relpath: str
    original_path: str = ""
    original_name: str = ""
    size: int = 0
    id: str = field(default_factory=_new_id)
    favorite: bool = False
    tags: list[str] = field(default_factory=list)
    hidden: bool = False
    created_at: float = field(default_factory=_now)
    updated_at: float = field(default_factory=_now)
    last_used_at: float = 0.0
    note: str = ""
    # Preset category key or custom collection id; empty means uncategorized.
    # Optional on schema 2: older add-on versions ignore it when reading.
    category: str = ""
    # Immutable archive metadata, so cards never unpack media just to count it.
    group_count: int = 0
    source_locations: list[dict] = field(default_factory=list)
    local_references: list[dict] = field(default_factory=list)
    # Links into generations.json, including outputs deduplicated by the importer.
    # Optional metadata in the existing manifest; older readers ignore it.
    generation_keys: list[str] = field(default_factory=list)

    collection_ids: list[str] = field(default_factory=list)
    rating: int = 0
    source_url: str = ""
    # Original media measurements, not thumbnail dimensions.
    media_info: dict = field(default_factory=dict)
    derived_from: str = ""
    source_time: float = 0.0
    storage_mode: str = "managed"
    external_path: str = ""
    source_mtime_ns: int = 0
    name_revision: int = 0

    def __post_init__(self) -> None:
        self.media_type = MediaType(self.media_type)
        self.local_references = normalize_asset_focuses(self.local_references)
        if self.storage_mode not in {"managed", "external"}:
            raise ValueError("Unknown asset storage mode")

    @property
    def cache_key(self) -> str:
        if self.storage_mode == "external":
            return hashlib.sha256(f"external:{self.id}:{self.source_mtime_ns}:{self.size}".encode()).hexdigest()
        return hashlib.sha256(self.managed_relpath.encode()).hexdigest() if len(self.managed_relpath.split("/")) > 3 else self.sha256

    @property
    def focus_count(self) -> int:
        return len(self.local_references)

    @property
    def local_reference(self) -> dict:
        return normalize_asset_focuses(self.local_references[:1])[0] if self.local_references else {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "media_type": self.media_type.value,
            "sha256": self.sha256,
            "managed_relpath": self.managed_relpath,
            "original_path": self.original_path,
            "original_name": self.original_name,
            "size": self.size,
            "favorite": self.favorite,
            "tags": list(self.tags),
            "hidden": self.hidden,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_used_at": self.last_used_at,
            "note": self.note,
            "category": self.category,
            "group_count": self.group_count,
            "source_locations": normalize_source_locations(self.source_locations),
            "local_references": normalize_asset_focuses(self.local_references),
            "generation_keys": list(self.generation_keys),
            "collection_ids": list(self.collection_ids),
            "rating": self.rating,
            "source_url": self.source_url,
            "media_info": dict(self.media_info),
            "derived_from": self.derived_from,
            "source_time": self.source_time,
            "storage_mode": self.storage_mode,
            "external_path": self.external_path,
            "source_mtime_ns": self.source_mtime_ns,
            "name_revision": self.name_revision,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ManagedAsset":
        if not isinstance(data, dict):
            raise TypeError("asset entry must be an object")
        raw_tags = data.get("tags") or []
        if not isinstance(raw_tags, list):
            raise TypeError("asset tags must be a list")
        return cls(
            id=str(data.get("id") or _new_id()),
            display_name=str(data.get("display_name") or "Asset"),
            name_revision=max(0, int(data.get("name_revision", 0))),
            media_type=MediaType(data.get("media_type", MediaType.IMAGE.value)),
            sha256=str(data.get("sha256") or ""),
            managed_relpath=str(data.get("managed_relpath") or ""),
            original_path=str(data.get("original_path") or ""),
            original_name=str(data.get("original_name") or ""),
            size=int(data.get("size") or 0),
            storage_mode=str(data.get("storage_mode") or "managed"),
            external_path=str(data.get("external_path") or ""),
            source_mtime_ns=int(data.get("source_mtime_ns") or 0),
            favorite=bool(data.get("favorite", False)),
            tags=[str(item) for item in raw_tags],
            hidden=bool(data.get("hidden", False)),
            created_at=float(data.get("created_at") or _now()),
            updated_at=float(data.get("updated_at") or _now()),
            last_used_at=float(data.get("last_used_at") or 0.0),
            note=str(data.get("note") or ""),
            category=str(data.get("category") or ""),
            collection_ids=list(dict.fromkeys(v for v in data.get("collection_ids", []) if isinstance(v, str)))
                if isinstance(data.get("collection_ids"), list) else [],
            rating=min(5, max(0, int(data.get("rating") or 0))),
            source_url=str(data.get("source_url") or ""),
            media_info=dict(data["media_info"]) if isinstance(data.get("media_info"), dict) else {},
            derived_from=str(data.get("derived_from") or ""),
            source_time=max(0.0, float(data.get("source_time") or 0)),
            group_count=max(0, int(data.get("group_count") or 0)),
            source_locations=normalize_source_locations(data.get("source_locations")),
            local_references=normalize_asset_focuses(data.get("local_references")),
            generation_keys=[key for key in data.get("generation_keys", []) if isinstance(key, str)]
                if isinstance(data.get("generation_keys", []), list) else [],
        )


@dataclass
class PromptAssetRef:
    asset_id: str
    media_type: MediaType
    managed_path: str
    list_asset_id: str = ""
    seq: int = 0
    type_seq: int = 0
    role: str = ""
    weight: float | None = None

    def __post_init__(self) -> None:
        self.media_type = MediaType(self.media_type)

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "media_type": self.media_type.value,
            "managed_path": self.managed_path,
            "list_asset_id": self.list_asset_id,
            "seq": self.seq,
            "type_seq": self.type_seq,
            "role": self.role,
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PromptAssetRef":
        raw_weight = data.get("weight")
        return cls(
            asset_id=str(data.get("asset_id") or ""),
            media_type=MediaType(data.get("media_type", MediaType.IMAGE.value)),
            managed_path=str(data.get("managed_path") or ""),
            list_asset_id=str(data.get("list_asset_id") or ""),
            seq=int(data.get("seq") or 0),
            type_seq=int(data.get("type_seq") or 0),
            role=str(data.get("role") or ""),
            weight=float(raw_weight) if raw_weight is not None else None,
        )


@dataclass
class PromptAssetBinding:
    source_kind: str
    source_id: str
    display_name: str
    refs: list[PromptAssetRef]
    token_text: str = ""
    canonical_text: str = ""
    param_name: str = ""
    id: str = field(default_factory=_new_id)
    created_at: float = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_kind": self.source_kind,
            "source_id": self.source_id,
            "display_name": self.display_name,
            "param_name": self.param_name,
            "token_text": self.token_text,
            "canonical_text": self.canonical_text,
            "refs": [ref.to_dict() for ref in self.refs],
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PromptAssetBinding":
        return cls(
            id=str(data.get("id") or _new_id()),
            source_kind=str(data.get("source_kind") or "asset"),
            source_id=str(data.get("source_id") or ""),
            display_name=str(data.get("display_name") or "Asset"),
            param_name=str(data.get("param_name") or ""),
            token_text=str(data.get("token_text") or ""),
            canonical_text=str(data.get("canonical_text") or ""),
            refs=[PromptAssetRef.from_dict(item) for item in data.get("refs") or []],
            created_at=float(data.get("created_at") or _now()),
        )


def _object_entries(raw: Any, *, entry_name: str) -> list[dict[str, Any]]:
    """Validate a manifest list of object entries with unique, nonempty ids."""
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise TypeError(f"manifest {entry_name}s must be a list")
    if any(not isinstance(item, dict) for item in raw):
        raise TypeError(f"manifest {entry_name} entries must be objects")
    if any(
        not isinstance(item.get("id"), str) or not item["id"].strip()
        for item in raw
    ):
        raise ValueError(f"{entry_name} id must not be empty")
    if len({item["id"] for item in raw}) != len(raw):
        raise ValueError(f"manifest contains duplicate {entry_name} ids")
    return raw


@dataclass
class AssetLibrarySnapshot:
    revision: int = 0
    assets: dict[str, ManagedAsset] = field(default_factory=dict)
    # Custom folder collections; optional on schema 2, so manifests written by
    # older add-on versions simply omit the key and load with no folders.
    collections: dict[str, AssetCollection] = field(default_factory=dict)
    schema_version: int = ASSET_LIBRARY_SCHEMA_VERSION
    read_only: bool = False
    diagnostics: tuple[str, ...] = ()
    purged_generation_keys: list[str] = field(default_factory=list)
    rename_batches: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "purged_generation_keys": list(self.purged_generation_keys),
            "rename_batches": [dict(batch) for batch in self.rename_batches],
            "assets": [asset.to_dict() for asset in self.assets.values()],
            "collections": [
                collection.to_dict() for collection in self.collections.values()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AssetLibrarySnapshot":
        if not isinstance(data, dict):
            raise TypeError("manifest root must be an object")
        schema_version = int(data.get("schema_version") or 0)
        raw_assets = _object_entries(data.get("assets", []), entry_name="asset")
        assets = [ManagedAsset.from_dict(item) for item in raw_assets]
        raw_collections = _object_entries(
            data.get("collections", []),
            entry_name="collection",
        )
        collections = [AssetCollection.from_dict(item) for item in raw_collections]
        return cls(
            schema_version=schema_version,
            purged_generation_keys=[str(key) for key in data.get("purged_generation_keys", [])],
            rename_batches=[dict(batch) for batch in data.get("rename_batches", [])],
            revision=int(data.get("revision") or 0),
            assets={asset.id: asset for asset in assets},
            collections={collection.id: collection for collection in collections},
        )
