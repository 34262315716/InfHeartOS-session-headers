from __future__ import annotations

import copy
import json
import os
import time
import uuid
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, TypeVar

from .collections import is_valid_asset_category
from .models import (
    ASSET_LIBRARY_SCHEMA_VERSION,
    AssetCollection,
    AssetLibrarySnapshot,
    ManagedAsset,
)
from .paths import resolve_asset_root
from .file_locations import asset_path
from ..core.source_locations import merge_source_locations
from .focuses import AssetFocusTransaction, merge_asset_focuses, resolve_asset_focuses


ResultT = TypeVar("ResultT")


class AssetLibraryError(RuntimeError):
    pass


class AssetLibraryLocked(AssetLibraryError):
    pass


class AssetLibraryReadOnly(AssetLibraryError):
    pass


class AssetLibraryCorrupt(AssetLibraryError):
    pass


class AssetLibraryStore:
    MANIFEST_NAME = "asset_library.json"
    LOCK_NAME = "asset_library.lock"
    MANIFEST_POLL_INTERVAL_SECONDS = 0.25

    def __init__(self, root: Path | str | None = None, *, lock_timeout: float = 5.0):
        self.root = Path(root) if root is not None else resolve_asset_root()
        self.root = self.root.resolve(strict=False)
        self.manifest_path = self.root / self.MANIFEST_NAME
        self.lock_path = self.root / self.LOCK_NAME
        self.objects_dir = self.root / "objects"
        self.thumbnail_dir = self.root / "cache" / "video_thumbnails"
        self.staging_dir = self.root / "staging"
        self.lock_timeout = max(0.1, float(lock_timeout))
        self._cached_snapshot: AssetLibrarySnapshot | None = None
        self._cached_mtime_ns: int = -1
        self._observed_mtime_ns: int = -1
        self._last_mtime_poll_at = 0.0
        # resolve() 一次一个 Win32 系统调用, 资产网格每帧每个单元格都会
        # 经过 managed_path; 相对路径在会话内不变, 解析结果按 relpath 记忆。
        self._managed_path_cache: dict[str, Path] = {}

    def ensure_directories(self) -> None:
        for path in (self.root, self.objects_dir, self.thumbnail_dir, self.staging_dir):
            path.mkdir(parents=True, exist_ok=True)

    def _manifest_mtime(self, *, force: bool = False) -> int:
        now = time.monotonic()
        if (
            not force
            and self._cached_snapshot is not None
            and now - self._last_mtime_poll_at < self.MANIFEST_POLL_INTERVAL_SECONDS
        ):
            return self._observed_mtime_ns
        try:
            observed = self.manifest_path.stat().st_mtime_ns
        except OSError:
            observed = -1
        self._observed_mtime_ns = observed
        self._last_mtime_poll_at = now
        return observed

    def snapshot_token(self) -> tuple[int, int]:
        """Cheap change token for UI caches without cloning the manifest."""
        revision = (
            int(self._cached_snapshot.revision)
            if self._cached_snapshot is not None
            else -1
        )
        return self._manifest_mtime(), revision

    def load(self, *, force: bool = False) -> AssetLibrarySnapshot:
        mtime = self._manifest_mtime(force=force)
        if not force and self._cached_snapshot is not None and mtime == self._cached_mtime_ns:
            return copy.deepcopy(self._cached_snapshot)
        snapshot = self._load_unlocked()
        self._cached_snapshot = snapshot
        self._cached_mtime_ns = mtime
        return copy.deepcopy(snapshot)

    def _load_unlocked(self) -> AssetLibrarySnapshot:
        if not self.manifest_path.exists():
            return AssetLibrarySnapshot()
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise TypeError("manifest root must be an object")
            raw_schema = int(raw.get("schema_version") or 0)
            if raw_schema > ASSET_LIBRARY_SCHEMA_VERSION:
                return AssetLibrarySnapshot(
                    schema_version=raw_schema,
                    revision=int(raw.get("revision") or 0),
                    read_only=True,
                    diagnostics=("asset_library_schema_too_new",),
                )
            snapshot = AssetLibrarySnapshot.from_dict(raw)
            for asset in snapshot.assets.values():
                asset.local_references = resolve_asset_focuses(self.root, asset.id, asset.local_references)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            raise AssetLibraryCorrupt(f"Unable to read asset library: {self.manifest_path}") from exc
        if snapshot.schema_version < 1:
            raise AssetLibraryCorrupt("Asset library schema version is invalid")
        return snapshot

    @contextmanager
    def _exclusive_lock(self):
        self.ensure_directories()
        token = uuid.uuid4().hex
        deadline = time.monotonic() + self.lock_timeout
        while True:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError as exc:
                if time.monotonic() >= deadline:
                    raise AssetLibraryLocked(f"Asset library is busy: {self.lock_path}") from exc
                time.sleep(0.05)
                continue
            try:
                payload = json.dumps({"token": token, "pid": os.getpid(), "created_at": time.time()})
                os.write(fd, payload.encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
            break
        try:
            yield
        finally:
            try:
                payload = json.loads(self.lock_path.read_text(encoding="utf-8"))
                if payload.get("token") == token:
                    self.lock_path.unlink(missing_ok=True)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass

    def _atomic_write(self, snapshot: AssetLibrarySnapshot) -> None:
        self.ensure_directories()
        temp = self.manifest_path.with_name(f".{self.manifest_path.name}.{uuid.uuid4().hex}.tmp")
        payload = snapshot.to_dict()
        try:
            with temp.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            parsed = json.loads(temp.read_text(encoding="utf-8"))
            AssetLibrarySnapshot.from_dict(parsed)
            os.replace(temp, self.manifest_path)
        finally:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass

    def transaction(
        self,
        mutator: Callable[[AssetLibrarySnapshot], ResultT],
        *,
        rollback: Callable[[], None] | None = None,
    ) -> tuple[AssetLibrarySnapshot, ResultT]:
        with self._exclusive_lock():
            current = self._load_unlocked()
            if current.read_only:
                raise AssetLibraryReadOnly("Asset library was created by a newer add-on version")
            working = AssetLibrarySnapshot.from_dict(current.to_dict())
            try:
                result = mutator(working)
                for key, asset in working.assets.items():
                    previous = current.assets.get(key)
                    if previous is not None and previous.display_name != asset.display_name:
                        asset.name_revision = previous.name_revision + 1
                working.schema_version = ASSET_LIBRARY_SCHEMA_VERSION
                working.revision = current.revision + 1
                self._atomic_write(working)
            except Exception:
                if rollback is not None:
                    rollback()
                raise
            self._cached_snapshot = working
            self._cached_mtime_ns = self._manifest_mtime(force=True)
            return copy.deepcopy(working), result

    @staticmethod
    def _clean_name(name: str, fallback: str) -> str:
        clean = " ".join(str(name).strip().split())
        return clean or fallback

    @classmethod
    def unique_name(
        cls,
        snapshot: AssetLibrarySnapshot,
        requested: str,
        *,
        exclude_id: str = "",
    ) -> str:
        base = cls._clean_name(requested, "Asset")
        used = {
            asset.display_name.casefold()
            for asset in snapshot.assets.values()
            if not asset.hidden and asset.id != exclude_id
        }
        if base.casefold() not in used:
            return base
        suffix = 2
        while f"{base} ({suffix})".casefold() in used:
            suffix += 1
        return f"{base} ({suffix})"

    def upsert_asset(
        self,
        candidate: ManagedAsset,
        *,
        category: str | None = None,
    ) -> ManagedAsset:
        return self.upsert_assets([candidate], category=category)[0]

    def upsert_assets(
        self,
        candidates: list[ManagedAsset],
        *,
        category: str | None = None,
    ) -> list[ManagedAsset]:
        """Upsert a batch, optionally replacing duplicate assets' categories."""
        focuses = AssetFocusTransaction(self.root)
        def mutate(snapshot: AssetLibrarySnapshot) -> list[ManagedAsset]:
            results: list[ManagedAsset] = []
            for candidate in candidates:
                candidate = copy.deepcopy(candidate)
                existing = next(
                    (
                        asset
                        for asset in snapshot.assets.values()
                        if asset.storage_mode == candidate.storage_mode
                        and ((asset.external_path == candidate.external_path) if candidate.storage_mode == "external"
                             else asset.sha256 == candidate.sha256 and asset.managed_relpath == candidate.managed_relpath)
                        and asset.media_type == candidate.media_type
                    ),
                    None,
                )
                if existing is not None:
                    existing.display_name = self.unique_name(
                        snapshot,
                        existing.display_name,
                        exclude_id=existing.id,
                    )
                    existing.hidden = False
                    existing.original_path = candidate.original_path or existing.original_path
                    existing.original_name = candidate.original_name or existing.original_name
                    existing.tags = list(dict.fromkeys((*existing.tags, *candidate.tags)))
                    existing.generation_keys = list(dict.fromkeys((*existing.generation_keys, *candidate.generation_keys)))
                    existing.source_locations = merge_source_locations(existing.source_locations, candidate.source_locations)
                    existing.local_references = merge_asset_focuses(existing.local_references,
                        focuses.preserve(existing.id, candidate.local_references))
                    if candidate.group_count:
                        existing.group_count = candidate.group_count
                    if category is not None:
                        existing.category = category
                    existing.updated_at = time.time()
                    results.append(copy.deepcopy(existing))
                    continue
                candidate.display_name = self.unique_name(snapshot, candidate.display_name)
                candidate.local_references = focuses.preserve(candidate.id, candidate.local_references)
                snapshot.assets[candidate.id] = copy.deepcopy(candidate)
                results.append(copy.deepcopy(candidate))
            return results

        _snapshot, result = self.transaction(mutate, rollback=focuses.rollback)
        return result

    def rename(self, source_kind: str, source_id: str, name: str) -> str:
        def mutate(snapshot: AssetLibrarySnapshot) -> str:
            new_name = self.unique_name(snapshot, name, exclude_id=source_id)
            if source_kind == "asset":
                item = snapshot.assets[source_id]
                item.display_name = new_name
            else:
                raise ValueError("Unknown asset source")
            item.updated_at = time.time()
            return new_name

        _snapshot, result = self.transaction(mutate)
        return result

    def link_generation_outputs(self, links: dict[str, list[str]]) -> None:
        """Keep all task-output identities when identical bytes share one asset."""
        def mutate(snapshot: AssetLibrarySnapshot) -> None:
            for asset_id, keys in links.items():
                asset = snapshot.assets[asset_id]
                asset.generation_keys = list(dict.fromkeys((*asset.generation_keys, *keys)))
        self.transaction(mutate)

    def update_asset_note(self, asset_id: str, note: str) -> str:
        clean_note = str(note).strip()

        def mutate(snapshot: AssetLibrarySnapshot) -> str:
            asset = snapshot.assets[asset_id]
            asset.note = clean_note
            asset.updated_at = time.time()
            return asset.note

        _snapshot, result = self.transaction(mutate)
        return result

    def update_asset_details(
        self,
        asset_id: str,
        name: str,
        note: str,
        *,
        category: str | None = None,
    ) -> ManagedAsset:
        """Update an asset title, note, and optional category in one transaction."""
        clean_name = str(name).strip()
        clean_note = str(note).strip()
        clean_category = str(category).strip() if category is not None else None
        if not clean_name:
            raise ValueError("Asset name must not be empty")

        def mutate(snapshot: AssetLibrarySnapshot) -> ManagedAsset:
            if clean_category is not None and not is_valid_asset_category(
                snapshot,
                clean_category,
            ):
                raise ValueError("Unknown asset category")
            asset = snapshot.assets[asset_id]
            asset.display_name = self.unique_name(
                snapshot,
                clean_name,
                exclude_id=asset_id,
            )
            asset.note = clean_note
            if clean_category is not None:
                asset.category = clean_category
            asset.updated_at = time.time()
            return copy.deepcopy(asset)

        _snapshot, result = self.transaction(mutate)
        return result

    def set_asset_category(self, asset_id: str, category: str) -> str:
        """Move an asset to a preset category, custom folder, or uncategorized."""
        clean_category = str(category).strip()
        self.set_assets_category((asset_id,), clean_category)
        return clean_category

    def set_assets_category(self, asset_ids: Iterable[str], category: str) -> list[str]:
        """Move the entire requested batch, rejecting missing IDs or categories."""
        return self._update_assets(asset_ids, category=str(category).strip())

    def set_assets_favorite(self, asset_ids: Iterable[str], favorite: bool) -> list[str]:
        """Set a batch's favorite state without changing visibility or identity."""
        return self._update_assets(asset_ids, favorite=bool(favorite))

    def hide_assets(self, asset_ids: Iterable[str]) -> list[str]:
        """Remove assets from library browsing while keeping files and bindings."""
        return self._update_assets(asset_ids, hidden=True)

    def suppress_generation_keys(self, keys: Iterable[str]) -> list[str]:
        """Drop unmanaged generation outputs from browsing; used when their file is gone."""
        identifiers = tuple(dict.fromkeys(keys))
        if not identifiers:
            return []

        def mutate(snapshot: AssetLibrarySnapshot) -> list[str]:
            added = [key for key in identifiers if key not in snapshot.purged_generation_keys]
            snapshot.purged_generation_keys = [*snapshot.purged_generation_keys, *added]
            return added

        _snapshot, result = self.transaction(mutate)
        return result

    def restore_assets(self, asset_ids: Iterable[str]) -> list[str]:
        """Restore the same asset IDs, names, categories, and favorite states."""
        return self._update_assets(asset_ids, hidden=False)

    def _update_assets(
        self, asset_ids: Iterable[str], *, hidden: bool | None = None,
        favorite: bool | None = None, category: str | None = None,
    ) -> list[str]:
        """Commit metadata once; return changed IDs in first-requested order."""
        identifiers = tuple(dict.fromkeys(asset_ids))
        if not identifiers:
            return []

        def mutate(snapshot: AssetLibrarySnapshot) -> list[str]:
            if category is not None and not is_valid_asset_category(snapshot, category):
                raise ValueError("Unknown asset category")
            # Validate every ID before changing anything. A stale selection
            # must not silently apply only the surviving portion of a batch.
            assets = [snapshot.assets[asset_id] for asset_id in identifiers]
            updated_at = time.time()
            changed = []
            for asset in assets:
                dirty = False
                if hidden is not None and asset.hidden != hidden:
                    asset.hidden = hidden
                    dirty = True
                if favorite is not None and asset.favorite != favorite:
                    asset.favorite = favorite
                    dirty = True
                if category is not None and asset.category != category:
                    asset.category = category
                    dirty = True
                if dirty:
                    asset.updated_at = updated_at
                    changed.append(asset.id)
            return changed

        _snapshot, result = self.transaction(mutate)
        return result

    @classmethod
    def unique_collection_name(
        cls,
        snapshot: AssetLibrarySnapshot,
        requested: str,
        *,
        exclude_id: str = "",
    ) -> str:
        base = cls._clean_name(requested, "Folder")
        used = {
            collection.name.casefold()
            for collection in snapshot.collections.values()
            if collection.id != exclude_id
        }
        if base.casefold() not in used:
            return base
        suffix = 2
        while f"{base} ({suffix})".casefold() in used:
            suffix += 1
        return f"{base} ({suffix})"

    def create_collection(self, name: str, *, parent_id: str = "", query: dict | None = None) -> AssetCollection:
        """Create a custom asset folder with a unique display name."""

        def mutate(snapshot: AssetLibrarySnapshot) -> AssetCollection:
            if parent_id and parent_id not in snapshot.collections:
                raise ValueError("Unknown asset folder")
            collection = AssetCollection(
                name=self.unique_collection_name(snapshot, name), parent_id=parent_id,
                query=dict(query or {}),
            )
            snapshot.collections[collection.id] = collection
            return copy.deepcopy(collection)

        _snapshot, result = self.transaction(mutate)
        return result

    def rename_collection(self, collection_id: str, name: str) -> str:
        def mutate(snapshot: AssetLibrarySnapshot) -> str:
            collection = snapshot.collections[collection_id]
            collection.name = self.unique_collection_name(
                snapshot,
                name,
                exclude_id=collection_id,
            )
            collection.updated_at = time.time()
            return collection.name

        _snapshot, result = self.transaction(mutate)
        return result

    def delete_collection(self, collection_id: str) -> int:
        """Delete a custom folder; member assets return to uncategorized.

        Asset entries and their managed media files are never removed here.
        Preset categories are not stored as collections and cannot be deleted.
        """

        def mutate(snapshot: AssetLibrarySnapshot) -> int:
            parent = snapshot.collections.pop(collection_id).parent_id
            for folder in snapshot.collections.values():
                if folder.parent_id == collection_id:
                    folder.parent_id = parent
            moved = 0
            for asset in snapshot.assets.values():
                asset.collection_ids = [key for key in asset.collection_ids if key != collection_id]
                if asset.category == collection_id:
                    asset.category = ""
                    asset.updated_at = time.time()
                    moved += 1
            return moved

        _snapshot, result = self.transaction(mutate)
        return result

    def set_favorite(self, source_kind: str, source_id: str, favorite: bool) -> None:
        if source_kind != "asset":
            raise ValueError("Unknown asset source")
        self.set_assets_favorite((source_id,), favorite)

    def hide(self, source_kind: str, source_id: str) -> None:
        if source_kind != "asset":
            raise ValueError("Unknown asset source")
        self.hide_assets((source_id,))

    def touch(self, source_kind: str, source_id: str) -> None:
        def mutate(snapshot: AssetLibrarySnapshot) -> None:
            if source_kind != "asset":
                raise ValueError("Unknown asset source")
            item = snapshot.assets[source_id]
            item.last_used_at = time.time()
            item.updated_at = time.time()

        self.transaction(mutate)

    def managed_path(self, asset: ManagedAsset) -> Path:
        if asset.storage_mode == "external":
            return asset_path(self.root, asset)
        relpath = asset.managed_relpath
        if not relpath:
            raise AssetLibraryCorrupt("Managed asset path is empty")
        cached = self._managed_path_cache.get(relpath)
        if cached is not None:
            return cached
        candidate = (self.root / relpath).resolve(strict=False)
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise AssetLibraryCorrupt(f"Managed path escapes asset root: {relpath}") from exc
        self._managed_path_cache[relpath] = candidate
        return candidate

    def lock_info(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self.lock_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None

    def repair_stale_lock(self, *, minimum_age: float = 300.0) -> bool:
        info = self.lock_info()
        if info is None:
            return False
        created_at = float(info.get("created_at") or 0.0)
        if time.time() - created_at < max(1.0, minimum_age):
            raise AssetLibraryLocked("Asset library lock is still recent")
        token = str(info.get("token") or "")
        current = self.lock_info()
        if current is None or str(current.get("token") or "") != token:
            raise AssetLibraryLocked("Asset library lock changed while repairing")
        self.lock_path.unlink(missing_ok=True)
        return True


    def edit_assets(self, asset_ids: Iterable[str], *, name: str | None = None,
                    note: str | None = None, tags: list[str] | None = None,
                    add_tags: bool = False, rating: int | None = None,
                    source_url: str | None = None) -> list[str]:
        identifiers = tuple(dict.fromkeys(asset_ids))
        if name is not None and not name.strip():
            raise ValueError("Asset name must not be empty")
        if rating is not None and not 0 <= rating <= 5:
            raise ValueError("Rating must be between 0 and 5")

        def mutate(snapshot: AssetLibrarySnapshot) -> list[str]:
            assets = [snapshot.assets[key] for key in identifiers]
            for index, asset in enumerate(assets, 1):
                if name is not None:
                    requested = name.replace("{n}", str(index))
                    asset.display_name = self.unique_name(snapshot, requested, exclude_id=asset.id)
                if note is not None:
                    asset.note = note
                if tags is not None:
                    asset.tags = list(dict.fromkeys(v.strip() for v in
                        (*(asset.tags if add_tags else []), *tags) if v.strip()))
                if rating is not None:
                    asset.rating = rating
                if source_url is not None:
                    asset.source_url = source_url.strip()
                asset.updated_at = time.time()
            return list(identifiers)
        return self.transaction(mutate)[1]

    def assign_collection(self, asset_ids: Iterable[str], collection_id: str, *, remove: bool = False) -> None:
        identifiers = tuple(dict.fromkeys(asset_ids))

        def mutate(snapshot: AssetLibrarySnapshot) -> None:
            folder = snapshot.collections[collection_id]
            if folder.query:
                raise ValueError("Smart folders cannot contain manual members")
            assets = [snapshot.assets[key] for key in identifiers]
            for asset in assets:
                if remove:
                    asset.collection_ids = [key for key in asset.collection_ids if key != collection_id]
                    if asset.category == collection_id:
                        asset.category = ""
                elif collection_id not in asset.collection_ids and asset.category != collection_id:
                    asset.collection_ids.append(collection_id)
                asset.updated_at = time.time()
        self.transaction(mutate)

    def move_collection(self, collection_id: str, parent_id: str) -> None:
        def mutate(snapshot: AssetLibrarySnapshot) -> None:
            folder = snapshot.collections[collection_id]
            if parent_id and parent_id not in snapshot.collections:
                raise ValueError("Unknown asset folder")
            current, visited = parent_id, {collection_id}
            while current:
                if current in visited:
                    raise ValueError("Folder hierarchy cannot contain a cycle")
                visited.add(current)
                current = snapshot.collections[current].parent_id
            folder.parent_id = parent_id
            folder.updated_at = time.time()
        self.transaction(mutate)

    def set_media_info(self, values: dict[str, dict]) -> None:
        def mutate(snapshot: AssetLibrarySnapshot) -> None:
            for key, info in values.items():
                snapshot.assets[key].media_info = dict(info)
        self.transaction(mutate)

    def link_derivative(self, asset_id: str, source_id: str, source_time: float) -> None:
        def mutate(snapshot: AssetLibrarySnapshot) -> None:
            asset, source = snapshot.assets[asset_id], snapshot.assets[source_id]
            if asset_id == source_id:
                raise ValueError("An asset cannot derive from itself")
            if asset.derived_from:
                return  # Content deduplication must retain the original provenance.
            asset.derived_from, asset.source_time = source.id, max(0.0, source_time)
            asset.source_locations = merge_source_locations(asset.source_locations, source.source_locations)
        self.transaction(mutate)
