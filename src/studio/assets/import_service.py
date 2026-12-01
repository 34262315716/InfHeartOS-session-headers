from __future__ import annotations

import hashlib
import json
import os
import time
import shutil
import shlex
from urllib.parse import unquote
import uuid
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..core.asset_list import MediaType
from ..core.splat import SPLAT_EXTENSION
from ..core.asset_names import readable_asset_name
from ..core.media_formats import (
    IMAGE_SUFFIXES,
    VIDEO_SUFFIXES,
    AUDIO_SUFFIXES,
    MODEL_SUFFIXES,
    GROUP_SUFFIXES,
    SUPPORTED_SUFFIXES,
)
from .models import ManagedAsset
from .model_previews import preserve_model_preview
from .store import AssetLibraryStore
from ..core.source_locations import normalize_source_locations, payload_source_locations
from .focuses import normalize_asset_focuses

if TYPE_CHECKING:
    from ..gui.asset_drag_payload import AssetDragPayload


DRAG_ASSET_SOURCES = {
    "reference", "history", "scene", "scene_model_group", "scene_empty", "scene_image_empty",
    "library", "camera", "external_file", "agent_attachment", "asset_group", "scene_group",
    "forge_result", "generation_draft_result", "scene_action_result", "scene_group_component",
}


class AssetImportError(RuntimeError):
    pass


class AssetImportCancelled(AssetImportError):
    pass


@dataclass(frozen=True)
class ImportProgress:
    completed: int
    total: int
    name: str = ""
    phase: str = "prepare"
    processed_bytes: int = 0
    total_bytes: int = 0
    bytes_per_second: float = 0.0
    updated_at: float = field(default_factory=time.monotonic)

    @property
    def fraction(self) -> float:
        return min(1.0, self.processed_bytes / self.total_bytes) if self.total_bytes else self.completed / max(1, self.total)


class ImportReporter:
    def __init__(self, total: int, callback: Callable[[ImportProgress], None] | None) -> None:
        self.total, self.callback = total, callback
        self.index = 0
        self.started = time.monotonic()
        self.last = 0.0
        self.phase = ""

    def update(self, name: str, phase: str, done: int = 0, total: int = 0) -> None:
        now = time.monotonic()
        changed = phase != self.phase
        if changed:
            self.phase, self.started = phase, now
        if self.callback and (changed or done == total or now - self.last >= .1):
            self.callback(ImportProgress(self.index, self.total, name, phase, done, total,
                done / max(.001, now - self.started)))
            self.last = now


def _check_cancel(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise AssetImportCancelled("Import canceled")


def model_dependencies(source: Path) -> tuple[Path, ...]:
    """Resolve explicit glTF/OBJ resources while preserving relative layout."""
    files: list[Path] = []
    def add(base: Path, name: str) -> Path:
        if "://" in name or Path(name).is_absolute():
            raise AssetImportError("Use relative paths for model resources")
        path = (base / unquote(name)).resolve()
        if not path.is_file():
            raise AssetImportError(f"Model resource is missing: {name}")
        if path not in files and path != source:
            files.append(path)
        return path
    if source.suffix.lower() == ".gltf":
        try:
            doc = json.loads(source.read_text(encoding="utf-8"))
            for item in (*doc.get("buffers", []), *doc.get("images", [])):
                uri = item.get("uri", "")
                if uri and not uri.startswith("data:"):
                    add(source.parent, uri)
        except (ValueError, TypeError, AttributeError) as exc:
            raise AssetImportError("Unable to read the glTF model") from exc
    elif source.suffix.lower() == ".obj":
        with source.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.lstrip().startswith("mtllib "):
                    names = line.strip()[7:].strip()
                    entries = [names] if (source.parent / names).is_file() else shlex.split(names)
                    for name in entries:
                        add(source.parent, name)
        for material in tuple(files):
            with material.open(encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    tokens = shlex.split(line.strip(), comments=True)
                    if tokens and (tokens[0].lower().startswith("map_") or tokens[0].lower() in {"bump", "disp", "decal", "norm"}):
                        candidates = [" ".join(tokens[i:]) for i in range(1, len(tokens))]
                        name = next((name for name in candidates if (material.parent / name).is_file()), tokens[-1])
                        add(material.parent, name)
    return tuple(files)


def _drag_asset_tags(payload, source: str) -> tuple[str, ...]:
    tags = () if source == "library" else (f"source:{source}",)
    if getattr(payload, "media_kind", "") != "model":
        return tags
    structure = getattr(payload, "model_structure", "")
    if structure not in {"group", "empty"}:
        if getattr(payload, "scene_objects", ()) or source == "scene_model_group":
            structure = "group"
        elif source == "scene_empty":
            structure = "empty"
    return (*tags, f"model_structure:{structure}") if structure in {"group", "empty"} else tags


def default_asset_display_name(path: Path, media_type: MediaType) -> str:
    """Keep authored file names, but hide machine-generated hash/UUID stems."""
    return readable_asset_name(path.stem, media_type.value.title())


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024,
                cancelled: Callable[[], bool] | None = None,
                progress: Callable[[int], None] | None = None) -> str:
    digest, done = hashlib.sha256(), 0
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            _check_cancel(cancelled)
            digest.update(chunk)
            done += len(chunk)
            if progress:
                progress(done)
    _check_cancel(cancelled)
    return digest.hexdigest()


class AssetImportService:
    def __init__(self, store: AssetLibraryStore):
        self.store = store

    @staticmethod
    def media_type_for_path(path: Path) -> MediaType:
        suffix = path.suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            return MediaType.IMAGE
        if suffix in VIDEO_SUFFIXES:
            return MediaType.VIDEO
        if suffix in AUDIO_SUFFIXES:
            return MediaType.AUDIO
        if suffix in MODEL_SUFFIXES:
            return MediaType.MODEL
        if suffix == SPLAT_EXTENSION:
            return MediaType.SPLAT
        if suffix in GROUP_SUFFIXES:
            return MediaType.GROUP
        raise AssetImportError(f"Unsupported asset type: {path.suffix or path.name}")

    def _prepare_file(
        self, source_path: Path | str, *, display_name: str = "",
        cancelled: Callable[[], bool] | None = None, storage_mode: str = "managed",
        reporter: ImportReporter | None = None,
    ) -> tuple[ManagedAsset, Path | None]:
        source = Path(source_path).expanduser().resolve(strict=False)
        _check_cancel(cancelled)
        if not source.is_file():
            raise AssetImportError(f"Asset file not found: {source}")
        media_type = self.media_type_for_path(source)
        stat = source.stat()
        candidate = ManagedAsset(display_name=display_name or default_asset_display_name(source, media_type),
            media_type=media_type, sha256="", managed_relpath="", original_path=str(source),
            original_name=source.name, size=stat.st_size, source_mtime_ns=stat.st_mtime_ns)
        if storage_mode == "external" and source.is_relative_to(self.store.objects_dir):
            storage_mode = "managed"
        if storage_mode == "external":
            candidate.storage_mode, candidate.external_path = "external", str(source)
            return candidate, None
        if storage_mode != "managed":
            raise AssetImportError("Unknown asset storage mode")
        if media_type == MediaType.GROUP:
            # Asset groups import the same module that imports this service.
            from ...utils.asset_group import inspect_asset_group, asset_group_resource_count
            manifest = inspect_asset_group(source)
            candidate.group_count = asset_group_resource_count(source)
            candidate.display_name = display_name or str(manifest.get("label") or candidate.display_name)
        resources = model_dependencies(source) if media_type == MediaType.MODEL else ()
        files = (source, *resources)
        common = Path(os.path.commonpath([str(path.parent) for path in files]))
        total = sum(path.stat().st_size for path in files)
        report = reporter or ImportReporter(1, None)
        self.store.ensure_directories()
        staging = self.store.staging_dir / uuid.uuid4().hex
        staging.mkdir()
        hashes: list[tuple[Path, str]] = []
        copied = 0
        try:
            report.update(source.name, "copy", 0, total)
            for path in files:
                dest = staging / path.relative_to(common)
                dest.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                before = path.stat()
                with path.open("rb") as src, dest.open("xb") as dst:
                    while chunk := src.read(1024 * 1024):
                        _check_cancel(cancelled)
                        dst.write(chunk)
                        digest.update(chunk)
                        copied += len(chunk)
                        report.update(source.name, "copy", copied, total)
                    dst.flush()
                    os.fsync(dst.fileno())
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise AssetImportError(f"Source changed during import: {path.name}")
                hashes.append((dest, digest.hexdigest()))
            verified = 0
            report.update(source.name, "verify", 0, total)
            for dest, digest in hashes:
                actual = sha256_file(dest, cancelled=cancelled,
                    progress=lambda done: report.update(source.name, "verify", verified + done, total))
                if actual != digest:
                    raise AssetImportError(f"Asset copy verification failed: {source.name}")
                verified += dest.stat().st_size
            candidate.sha256 = hashes[0][1]
            if resources:
                bundle = hashlib.sha256()
                for dest, digest in hashes:
                    bundle.update((dest.relative_to(staging).as_posix() + "\0" + digest).encode())
                key = bundle.hexdigest()
                final = self.store.objects_dir / key[:2] / key
                entry = final / source.relative_to(common)
                candidate.media_info["bundle_size"] = total
            else:
                final = self.store.objects_dir / candidate.sha256[:2] / (candidate.sha256 + source.suffix.lower())
                entry = final
            final.parent.mkdir(parents=True, exist_ok=True)
            created = None
            _check_cancel(cancelled)
            if final.exists():
                for dest, digest in hashes:
                    existing = final / dest.relative_to(staging) if resources else final
                    if sha256_file(existing, cancelled=cancelled) != digest:
                        raise AssetImportError(f"Managed asset is corrupt: {existing}")
            else:
                os.replace(staging if resources else hashes[0][0], final)
                created = final
            candidate.managed_relpath = entry.relative_to(self.store.root).as_posix()
            return candidate, created
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def _remove_unreferenced_objects(self, created_paths: list[Path]) -> None:
        if not created_paths:
            return
        try:
            snapshot = self.store.load(force=True)
        except Exception:
            return
        if snapshot.read_only:
            return
        referenced = {asset.managed_relpath for asset in snapshot.assets.values()}
        for created_path in created_paths:
            try:
                relpath = created_path.relative_to(self.store.root).as_posix()
                if not any(value == relpath or value.startswith(relpath + "/") for value in referenced):
                    if created_path.is_dir():
                        shutil.rmtree(created_path)
                    else:
                        created_path.unlink(missing_ok=True)
            except (OSError, ValueError):
                pass

    def import_file(
        self,
        source_path: Path | str,
        *,
        display_name: str = "",
        category: str | None = None,
        tags: tuple[str, ...] = (),
        source_locations=(),
        local_references: list[dict] | tuple[dict, ...] = (),
        preview_path: str = "",
    ) -> ManagedAsset:
        candidate, created_path = self._prepare_file(source_path, display_name=display_name)
        if category is not None:
            candidate.category = category
        candidate.tags = list(dict.fromkeys(str(tag) for tag in tags if tag))
        candidate.source_locations = normalize_source_locations(source_locations)
        try:
            candidate.local_references = normalize_asset_focuses(local_references)
            if category is None:
                saved = self.store.upsert_asset(candidate)
            else:
                saved = self.store.upsert_asset(candidate, category=category)
            preserve_model_preview(self.store.root, saved, preview_path)
            return saved
        except Exception:
            self._remove_unreferenced_objects(
                [created_path] if created_path is not None else []
            )
            raise

    def import_dragged_asset(self, payload) -> ManagedAsset:
        """Save materialized drag content without modifying its source record."""
        source, path = self._drag_source_path(payload)
        # A library item already owns immutable content and its provenance.
        asset_id = str(getattr(payload, "asset_id", ""))
        if source == "library" and asset_id:
            existing = self.store.load().assets.get(asset_id)
            if existing is not None and not existing.hidden:
                if self.store.managed_path(existing) == path.resolve(strict=False):
                    return existing
        tags = _drag_asset_tags(payload, source)
        return self.import_file(path, display_name=str(getattr(payload, "label", "") or ""), tags=tags,
                                source_locations=payload_source_locations(payload),
                                local_references=self._payload_focuses(payload, path),
                                preview_path=str(getattr(payload, "preview_path", "") or ""))

    @staticmethod
    def _payload_focuses(payload: AssetDragPayload, path: Path) -> list[dict]:
        reference = getattr(payload, "local_reference", {})
        if not reference:
            return []
        value = normalize_asset_focuses([reference])[0]
        value.setdefault("crop_path", str(path))
        value["source_locations"] = payload_source_locations(payload)
        return [value]

    def _drag_source_path(self, payload):
        source = str(getattr(payload, "source", ""))
        kind = str(getattr(payload, "media_kind", ""))
        if source not in DRAG_ASSET_SOURCES:
            raise AssetImportError("Unsupported asset source")
        if kind not in {"image", "video", "audio", "model", "splat", "group"}:
            raise AssetImportError("Unsupported dragged asset type")
        path = Path(str(getattr(payload, "path", "")))
        reference = getattr(payload, "local_reference", {})
        if kind == "image" and isinstance(reference, dict) and reference.get("crop_path"):
            path = Path(str(reference["crop_path"]))
        if self.media_type_for_path(path).value != kind:
            raise AssetImportError("Dragged asset type does not match its file")
        return source, path

    def import_dragged_assets(self, payloads, *, cancelled: Callable[[], bool] | None = None,
                              progress: Callable[[ImportProgress], None] | None = None) -> list[ManagedAsset]:
        """Publish the complete batch in one index transaction, retaining provenance."""
        candidates, created_paths, results, pending_indices, previews = [], [], [], [], []
        report = ImportReporter(len(payloads), progress)
        try:
            for index, payload in enumerate(payloads):
                report.index = index
                _check_cancel(cancelled)
                source, path = self._drag_source_path(payload)
                if source == "library" and (asset_id := str(getattr(payload, "asset_id", ""))):
                    existing = self.store.load().assets.get(asset_id)
                    if existing is not None and not existing.hidden and self.store.managed_path(existing) == path.resolve(strict=False):
                        results.append(existing)
                        continue
                candidate, created = self._prepare_file(path, display_name=str(getattr(payload, "label", "") or ""), cancelled=cancelled, reporter=report)
                if created is not None:
                    created_paths.append(created)
                candidate.tags = list(_drag_asset_tags(payload, source))
                candidate.source_locations = payload_source_locations(payload)
                candidate.local_references = self._payload_focuses(payload, path)
                candidates.append(candidate)
                previews.append(str(getattr(payload, "preview_path", "") or ""))
                pending_indices.append(len(results))
                results.append(None)
            _check_cancel(cancelled)
            report.update("", "commit")
            for index, saved, preview in zip(pending_indices, self.store.upsert_assets(candidates) if candidates else [], previews):
                results[index] = saved
                preserve_model_preview(self.store.root, saved, preview)
            report.index = report.total
            report.update("", "done")
            return results
        except Exception:
            self._remove_unreferenced_objects(created_paths)
            raise

    def import_files(
        self,
        source_paths: list[Path | str],
        *,
        category: str | None = None,
        cancelled: Callable[[], bool] | None = None,
        progress: Callable[[ImportProgress], None] | None = None,
        storage_mode: str = "managed",
    ) -> list[ManagedAsset]:
        if not source_paths:
            return []
        report = ImportReporter(len(source_paths), progress)
        candidates: list[ManagedAsset] = []
        created_paths: list[Path] = []
        try:
            for index, path in enumerate(source_paths):
                if cancelled is not None and cancelled():
                    raise AssetImportCancelled("Import canceled")
                report.index = index
                report.update(Path(path).name, "prepare")
                candidate, created_path = self._prepare_file(path, cancelled=cancelled, storage_mode=storage_mode, reporter=report)
                if category is not None:
                    candidate.category = category
                candidates.append(candidate)
                if created_path is not None:
                    created_paths.append(created_path)
            if cancelled is not None and cancelled():
                raise AssetImportCancelled("Import canceled")
            report.update("", "commit")
            if category is None:
                results = self.store.upsert_assets(candidates)
            else:
                results = self.store.upsert_assets(candidates, category=category)
            report.index = report.total
            report.update("", "done")
            return results
        except Exception:
            self._remove_unreferenced_objects(created_paths)
            raise
