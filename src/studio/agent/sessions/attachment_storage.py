"""Session-owned copies of group archives, original members, and previews."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
import uuid
from urllib.parse import unquote, urlsplit
from ...local_references.models import normalize_local_reference


@dataclass
class StoredGroupAttachments:
    items: tuple
    created_paths: tuple[Path, ...] = ()

    def discard(self):
        for path in reversed(self.created_paths):
            try:
                path.unlink(missing_ok=True)
                path.parent.rmdir()
            except OSError:
                pass
        self.created_paths = ()


def _detach_group_archive(source: Path, destination: Path, depth: int = 0) -> None:
    """Preserve self-contained archive layout while removing scene provenance.

    basgroup member paths are relative ZIP names, not references to the source
    chat directory. Rewriting only provenance preserves hierarchy, transforms,
    nested groups, media and glTF dependencies without loading large media.
    """
    if depth > 8:
        raise ValueError("Resource group nesting is too deep")
    with zipfile.ZipFile(source) as reader, zipfile.ZipFile(
            destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as writer:
        manifest_info = reader.getinfo("manifest.json")
        if manifest_info.file_size > 2 * 1024 * 1024:
            raise ValueError("Resource group manifest is too large")
        manifest = json.loads(reader.read(manifest_info).decode("utf-8"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("items"), list):
            raise ValueError("Invalid resource group manifest")
        nested = set()
        for item in manifest["items"]:
            if not isinstance(item, dict):
                raise ValueError("Invalid resource group member")
            for field in ("source", "source_locations", "source_object", "source_asset_id", "local_reference"):
                item.pop(field, None)
            if item.get("media_kind") == "group":
                nested.add(item.get("path"))
        for entry in reader.infolist():
            if entry.filename == "manifest.json":
                continue
            if entry.filename in nested:
                with tempfile.TemporaryDirectory(prefix="group-continuation-", dir=destination.parent) as temporary:
                    nested_source = Path(temporary) / "source.basgroup"
                    nested_copy = Path(temporary) / "portable.basgroup"
                    with reader.open(entry) as input_stream, nested_source.open("wb") as output_stream:
                        shutil.copyfileobj(input_stream, output_stream, length=1024 * 1024)
                    _detach_group_archive(nested_source, nested_copy, depth + 1)
                    writer.write(nested_copy, entry.filename)
            else:
                with reader.open(entry) as input_stream, writer.open(entry, "w") as output_stream:
                    shutil.copyfileobj(input_stream, output_stream, length=1024 * 1024)
        writer.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))


def prepare_group_attachments(directory: Path, items, *, force_copy: bool = False) -> StoredGroupAttachments:
    """Copy a complete group before registering any handles to its resources."""
    created = []
    copied = {}

    def adopt(raw_path, identity=""):
        if not raw_path:
            return ""
        source = Path(raw_path).expanduser().resolve(strict=True)
        copy_key = (source, identity)
        if copy_key in copied:
            return copied[copy_key]
        if not source.is_file():
            raise ValueError("Attachment is not a file")
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f".{uuid.uuid4().hex}.partial"
        digest = hashlib.sha256()
        try:
            with source.open("rb") as reader, temporary.open("xb") as writer:
                while chunk := reader.read(1024 * 1024):
                    digest.update(chunk)
                    writer.write(chunk)
                writer.flush()
                os.fsync(writer.fileno())
            suffix = "-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24] if identity else ""
            target = directory / f"{digest.hexdigest()}{suffix}{source.suffix.lower()}"
            if target.exists():
                current = hashlib.sha256()
                with target.open("rb") as reader:
                    while chunk := reader.read(1024 * 1024):
                        current.update(chunk)
                if current.digest() != digest.digest():
                    raise ValueError("Stored attachment content has changed")
            else:
                temporary.replace(target)
                created.append(target)
            copied[copy_key] = str(target)
            return str(target)
        finally:
            temporary.unlink(missing_ok=True)

    def preserve(item, *, inside_group=False):
        if not force_copy and not inside_group and not item.group_members and not item.local_reference:
            return item
        reference = normalize_local_reference(item.local_reference)
        snapshots = [reference]
        if reference.get("sample_reference"):
            snapshots.append(reference["sample_reference"])
        for snapshot in snapshots:
            if snapshot.get("context_path") and not snapshot.get("evidence_path"):
                raise ValueError("The local reference context is unavailable. Capture the reference again.")
            for key in ("crop_path", "context_path", "preview_path", "evidence_path", "source_snapshot_path"):
                if snapshot.get(key):
                    snapshot[key] = adopt(snapshot[key])
        return replace(
            item, path=(adopt_group(item.path) if force_copy and item.media_kind == "group"
                        else adopt_model(item.path) if item.media_kind == "model"
                        else adopt(item.path, reference.get("id", ""))), preview_path=adopt(item.preview_path),
            name=item.name or Path(item.path).name,
            group_members=tuple(preserve(member, inside_group=True) for member in item.group_members),
            local_reference=reference,
        )

    def adopt_group(raw_path: str) -> str:
        source = Path(raw_path).expanduser().resolve(strict=True)
        if (source, "") in copied:
            return copied[(source, "")]
        directory.mkdir(parents=True, exist_ok=True)
        rewritten = directory / f".{uuid.uuid4().hex}.basgroup"
        try:
            _detach_group_archive(source, rewritten)
            copied[(source, "")] = adopt(rewritten)
            return copied[(source, "")]
        finally:
            rewritten.unlink(missing_ok=True)

    def adopt_model(raw_path):
        source = Path(raw_path).expanduser().resolve(strict=True)
        if source.suffix.lower() != ".gltf":
            return adopt(source)
        if (source, "") in copied:
            return copied[(source, "")]
        if source.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("glTF source JSON exceeds the size limit")
        document = json.loads(source.read_text(encoding="utf-8-sig"))
        if not isinstance(document, dict):
            raise ValueError("Invalid glTF model")
        for field in ("buffers", "images"):
            entries = document.get(field, [])
            if not isinstance(entries, list):
                raise ValueError("Invalid glTF resources")
            for entry in entries:
                if not isinstance(entry, dict) or not isinstance(entry.get("uri", ""), str):
                    raise ValueError("Invalid glTF resource")
                uri = entry.get("uri", "")
                if not uri or uri.startswith("data:"):
                    continue
                parsed = urlsplit(uri)
                if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment or "\\" in uri:
                    raise ValueError("glTF resource must be a local relative file")
                dependency = (source.parent / unquote(parsed.path)).resolve(strict=True)
                if not dependency.is_relative_to(source.parent):
                    raise ValueError("glTF resource is outside the attachment")
                entry["uri"] = Path(adopt(dependency)).name
        directory.mkdir(parents=True, exist_ok=True)
        rewritten = directory / f".{uuid.uuid4().hex}.gltf"
        try:
            rewritten.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
            copied[(source, "")] = adopt(rewritten)
            return copied[(source, "")]
        finally:
            rewritten.unlink(missing_ok=True)

    try:
        result = tuple(preserve(item) for item in items)
        return StoredGroupAttachments(result, tuple(created))
    except Exception:
        StoredGroupAttachments((), tuple(created)).discard()
        raise
