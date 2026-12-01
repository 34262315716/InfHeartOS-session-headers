"""External-file recovery and explicit removal of owned library content."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
import copy
import hashlib
import shutil
import time
import base64
import os

from .file_locations import asset_path, external_status
from .import_service import AssetImportService, AssetImportError, AssetImportCancelled, ImportProgress, ImportReporter
from .models import AssetLibrarySnapshot, ManagedAsset
from .model_previews import model_preview_directory, custom_model_cover
from .store import AssetLibraryStore


@dataclass(frozen=True)
class PurgeEstimate:
    copies: int = 0
    references: int = 0
    bytes: int = 0
    shared: int = 0


@dataclass
class PurgeResult:
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    bytes: int = 0
    cancelled: bool = False


def _owned_object(store: AssetLibraryStore, asset: ManagedAsset) -> Path | None:
    if asset.storage_mode == "external":
        return None
    path = store.managed_path(asset)
    if not path.is_relative_to(store.objects_dir):
        raise ValueError("Only library-owned objects can be deleted")
    relative = path.relative_to(store.objects_dir)
    return store.objects_dir / relative.parts[0] / relative.parts[1] if len(relative.parts) > 2 else path


def _bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) if path.is_dir() else path.stat().st_size


def purge_estimate(store: AssetLibraryStore, asset_ids: Iterable[str]) -> PurgeEstimate:
    snapshot, selected = store.load(), set(asset_ids)
    candidates = [a for a in snapshot.assets.values() if a.id in selected and a.hidden]
    retained = {_owned_object(store, a) for a in snapshot.assets.values() if a.id not in selected}
    targets = {_owned_object(store, a) for a in candidates} - {None}
    cache_paths = set()
    for asset in candidates:
        cache_paths.add(custom_model_cover(store.root, asset.id))
        cache_paths.add(store.root / "focuses" / hashlib.sha256(asset.id.encode()).hexdigest())
        if not any(other.id not in selected and other.cache_key == asset.cache_key for other in snapshot.assets.values()):
            cache_paths.add(model_preview_directory(store.root,asset.cache_key))
    return PurgeEstimate(sum(a.storage_mode == "managed" for a in candidates),
        sum(a.storage_mode == "external" for a in candidates),
        sum(_bytes(path) for path in (targets - retained) | cache_paths), len(targets & retained))


def purge_assets(store: AssetLibraryStore, asset_ids: Iterable[str], *,
                 cancelled: Callable[[], bool] | None = None, preview_cache_root: Path | None = None,
                 progress: Callable[[int, int], None] | None = None) -> PurgeResult:
    selected, result = set(asset_ids), PurgeResult()
    def mutate(snapshot: AssetLibrarySnapshot) -> None:
        candidates = [a for a in snapshot.assets.values() if a.id in selected and a.hidden]
        if progress:
            progress(0, len(candidates))
        for index, asset in enumerate(candidates):
            if cancelled and cancelled():
                result.cancelled = True
                break
            try:
                target = _owned_object(store, asset)
                # Other removed records also retain ownership until explicitly purged.
                shared = target is not None and any(other.id != asset.id and _owned_object(store, other) == target
                                                    for other in snapshot.assets.values())
                paths = [] if target is None or shared else [target]
                paths.append(custom_model_cover(store.root, asset.id))
                focus = store.root / "focuses" / hashlib.sha256(asset.id.encode()).hexdigest()
                paths.append(focus)
                if not any(other.id != asset.id and other.cache_key == asset.cache_key for other in snapshot.assets.values()):
                    paths.append(model_preview_directory(store.root, asset.cache_key))
                if preview_cache_root is not None and not any(other.id != asset.id and
                        asset_path(store.root,other) == asset_path(store.root,asset) for other in snapshot.assets.values()):
                    encoded = base64.urlsafe_b64encode(os.path.normcase(os.path.abspath(asset_path(store.root,asset))).encode()).decode("ascii")
                    parts = [encoded[index:index+120] for index in range(0,len(encoded),120)]
                    paths.append(preview_cache_root.joinpath(*parts))
                for path in paths:
                    size = _bytes(path)
                    if path.is_dir():
                        shutil.rmtree(path)
                    else:
                        path.unlink(missing_ok=True)
                    result.bytes += size
                snapshot.purged_generation_keys = list(dict.fromkeys((*snapshot.purged_generation_keys,*asset.generation_keys)))
                del snapshot.assets[asset.id]
                result.removed.append(asset.id)
            except (OSError, ValueError) as exc:
                result.failed[asset.id] = str(exc)
            if progress:
                progress(index + 1, len(candidates))
    store.transaction(mutate)
    return result


def relink_external(store: AssetLibraryStore, asset_id: str, path: Path, *, accept_changed: bool = False) -> ManagedAsset:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise AssetImportError("External file is missing")
    info = path.stat()
    def mutate(snapshot: AssetLibrarySnapshot) -> ManagedAsset:
        asset = snapshot.assets[asset_id]
        if asset.storage_mode != "external":
            raise ValueError("Asset is not an external reference")
        if AssetImportService.media_type_for_path(path) != asset.media_type:
            raise ValueError("Replacement file type does not match")
        if not accept_changed and (info.st_size, info.st_mtime_ns) != (asset.size, asset.source_mtime_ns):
            raise ValueError("Replacement file differs; confirm the replacement")
        asset.external_path = str(path)
        asset.size, asset.source_mtime_ns = info.st_size, info.st_mtime_ns
        asset.media_info = {}
        asset.updated_at = time.time()
        return copy.deepcopy(asset)
    return store.transaction(mutate)[1]


def convert_to_copy(store: AssetLibraryStore, asset_id: str, *,
                    cancelled: Callable[[], bool] | None = None,
                    progress: Callable[[ImportProgress], None] | None = None) -> ManagedAsset:
    source = store.load(force=True).assets[asset_id]
    if source.storage_mode != "external":
        return source
    status = external_status(source)
    if status != "available":
        raise ValueError({"missing": "External file is missing", "offline": "External drive is offline",
                          "changed": "External file changed; refresh its reference"}[status])
    importer = AssetImportService(store)
    report = ImportReporter(1, progress)
    candidate, created = importer._prepare_file(asset_path(store.root, source), cancelled=cancelled, reporter=report)
    try:
        if cancelled and cancelled():
            raise AssetImportCancelled("Import canceled")
        report.update(source.display_name, "commit")
        def mutate(snapshot: AssetLibrarySnapshot) -> ManagedAsset:
            asset = snapshot.assets[asset_id]
            if asset.external_path != source.external_path or asset.updated_at != source.updated_at:
                raise ValueError("Asset changed during conversion")
            asset.storage_mode, asset.external_path = "managed", ""
            asset.managed_relpath, asset.sha256, asset.size = candidate.managed_relpath, candidate.sha256, candidate.size
            asset.media_info.update(candidate.media_info)
            asset.updated_at = time.time()
            return copy.deepcopy(asset)
        return store.transaction(mutate)[1]
    except Exception:
        importer._remove_unreferenced_objects([created] if created else [])
        raise
