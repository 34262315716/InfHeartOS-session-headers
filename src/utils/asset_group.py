"""Portable mixed-media snapshots with validated, process-owned extraction."""

from __future__ import annotations

import atexit
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
from threading import RLock
from urllib.parse import unquote, urlsplit
import zipfile


GROUP_SUFFIX = ".basgroup"
MAX_GROUP_ITEMS = 256
MAX_ARCHIVE_BYTES = 4 * 1024 ** 3
MAX_MANIFEST_BYTES = 2 * 1024 ** 2
_KINDS = {"image", "video", "model", "splat", "audio", "group"}
_CACHE = {}
_CACHE_ROOT = None
_LOCK = RLock()


def _member_name(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value or "\0" in value:
        raise ValueError("Invalid resource group member path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in value.split("/")):
        raise ValueError("Invalid resource group member path")
    return str(path)


def _validated_manifest(archive):
    entries = archive.infolist()
    if len(entries) > MAX_GROUP_ITEMS * 4 + 2:
        raise ValueError("Resource group contains too many files")
    names, size = {}, 0
    for entry in entries:
        name = _member_name(entry.filename)
        folded = name.casefold()
        if folded in names or entry.flag_bits & 1 or stat.S_ISLNK(entry.external_attr >> 16):
            raise ValueError("Invalid or duplicate resource group member")
        if entry.is_dir():
            raise ValueError("Resource group directories must be implicit")
        names[folded] = entry
        size += entry.file_size
        if size > MAX_ARCHIVE_BYTES:
            raise ValueError("Resource group exceeds the extraction size limit")
    manifest_entry = names.get("manifest.json")
    if manifest_entry is None or manifest_entry.file_size > MAX_MANIFEST_BYTES:
        raise ValueError("Resource group manifest is missing or too large")
    data = json.loads(archive.read(manifest_entry).decode("utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Unsupported resource group version")
    items = data.get("items")
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_GROUP_ITEMS:
        raise ValueError("Invalid resource group member count")
    if not isinstance(data.get("label", ""), str):
        raise ValueError("Invalid resource group label")

    def file_reference(value):
        name = _member_name(value)
        if name.casefold() not in names or name.casefold() == "manifest.json":
            raise ValueError("Resource group member file is missing")
        if names[name.casefold()].filename != name:
            raise ValueError("Resource group member path case does not match")
        return name

    preview = data.get("preview_path", "")
    if preview:
        file_reference(preview)
    for index, item in enumerate(items):
        if not isinstance(item, dict) or item.get("media_kind") not in _KINDS:
            raise ValueError("Invalid resource group media type")
        file_reference(item.get("path"))
        resources = item.get("resources", [])
        if not isinstance(resources, list) or len(resources) > MAX_GROUP_ITEMS * 4:
            raise ValueError("Invalid resource group model dependencies")
        for resource in resources:
            file_reference(resource)
        if item.get("preview_path"):
            file_reference(item["preview_path"])
        if not isinstance(item.get("label", ""), str):
            raise ValueError("Invalid resource group member label")
        matrix = item.get("matrix")
        if matrix is not None and (
            not isinstance(matrix, list) or len(matrix) != 4
            or any(not isinstance(row, list) or len(row) != 4 for row in matrix)
            or any(type(value) not in {int, float} or not math.isfinite(value) for row in matrix for value in row)
        ):
            raise ValueError("Invalid resource group transform")
        parent = item.get("parent", -1)
        if type(parent) is not int or parent < -1 or parent >= index:
            raise ValueError("Invalid resource group hierarchy")
        frame, timestamp = item.get("video_frame", -1), item.get("video_time", -1.0)
        if type(frame) is not int or frame < -1:
            raise ValueError("Invalid resource group video frame")
        if type(timestamp) not in {int, float} or not math.isfinite(timestamp) or (timestamp < 0 and timestamp != -1):
            raise ValueError("Invalid resource group video time")
        if item.get("model_structure", "") not in {"", "group", "empty"}:
            raise ValueError("Invalid resource group model structure")
    return data


def inspect_asset_group(path):
    """Validate the manifest and ZIP index without extracting member files."""
    path = Path(path).expanduser().resolve(strict=True)
    if path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError("Resource group exceeds the archive size limit")
    try:
        with zipfile.ZipFile(path) as archive:
            return _validated_manifest(archive)
    except (zipfile.BadZipFile, UnicodeError, KeyError) as error:
        raise ValueError("Invalid resource group archive") from error


def write_asset_group(path, items, *, label="", preview_path=""):
    """Copy all source files into one archive; source data is never modified."""
    items = tuple(items)
    if not 1 <= len(items) <= MAX_GROUP_ITEMS:
        raise ValueError("Invalid resource group member count")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"version": 1, "label": str(label), "items": [], "preview_path": ""}
    copies, generated, size = [], [], 0

    def adopt(raw_path, stem):
        nonlocal size
        source = Path(raw_path).expanduser().resolve(strict=True)
        if not source.is_file():
            raise ValueError("Resource group source is not a file")
        size += source.stat().st_size
        if size > MAX_ARCHIVE_BYTES:
            raise ValueError("Resource group exceeds the archive size limit")
        name = f"assets/{stem}{source.suffix.lower()}"
        copies.append((source, name))
        return name

    def adopt_model(raw_path, stem):
        source = Path(raw_path).expanduser().resolve(strict=True)
        if source.suffix.lower() != ".gltf":
            return adopt(source, stem), []
        if source.stat().st_size > MAX_MANIFEST_BYTES * 16:
            raise ValueError("glTF source JSON exceeds the size limit")
        data = json.loads(source.read_text(encoding="utf-8-sig"))
        resources, uri_names = [], {}
        for field in ("buffers", "images"):
            for entry in data.get(field, []):
                uri = entry.get("uri", "")
                if not uri or uri.startswith("data:"):
                    continue
                if uri not in uri_names:
                    parsed = urlsplit(uri)
                    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment or "\\" in uri:
                        raise ValueError("glTF resource must be a local relative file")
                    relative = Path(unquote(parsed.path))
                    if relative.is_absolute():
                        raise ValueError("glTF resource must be a local relative file")
                    name = adopt(source.parent / relative, f"{stem}-data-{len(uri_names)}")
                    resources.append(name)
                    uri_names[uri] = PurePosixPath(name).name
                entry["uri"] = uri_names[uri]
        name = f"assets/{stem}.gltf"
        generated.append((json.dumps(data, ensure_ascii=False).encode("utf-8"), name))
        return name, resources

    for index, item in enumerate(items):
        entry = {key: item[key] for key in ("media_kind", "label", "matrix", "parent", "video_frame", "video_time", "model_structure", "source", "source_locations") if key in item}
        if item.get("media_kind") == "model":
            entry["path"], resources = adopt_model(item["path"], str(index))
            if resources:
                entry["resources"] = resources
        else:
            entry["path"] = adopt(item["path"], str(index))
        entry["preview_path"] = adopt(item["preview_path"], f"{index}-preview") if item.get("preview_path") else ""
        manifest["items"].append(entry)
    if preview_path:
        manifest["preview_path"] = adopt(preview_path, "group-preview")
    temporary = target.with_name(target.name + ".partial")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for source, name in copies:
                archive.write(source, name)
            for content, name in generated:
                archive.writestr(name, content)
            archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
        inspect_asset_group(temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return str(target)


def _cache_entry(path):
    global _CACHE_ROOT
    source = Path(path).expanduser().resolve(strict=True)
    state = source.stat()
    key = (str(source), state.st_size, state.st_mtime_ns)
    entry = _CACHE.get(key)
    if entry is None:
        manifest = inspect_asset_group(source)
        if _CACHE_ROOT is None:
            _CACHE_ROOT = Path(tempfile.mkdtemp(prefix="bas_group_cache_"))
        root = _CACHE_ROOT / hashlib.sha256(repr(key).encode()).hexdigest()
        root.mkdir()
        entry = _CACHE[key] = (source, root, manifest)
    return entry


def _extract_members(source, root, names):
    with zipfile.ZipFile(source) as archive:
        for name in names:
            target = root / _member_name(name)
            if target.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix(target.suffix + ".partial")
            try:
                with archive.open(name) as reader, part.open("wb") as writer:
                    shutil.copyfileobj(reader, writer, length=1024 * 1024)
                part.replace(target)
            finally:
                part.unlink(missing_ok=True)


def extract_asset_group(path):
    """Extract into this process's cache; valid until cleanup_group_cache()."""
    with _LOCK:
        source, root, manifest = _cache_entry(path)
        names = {"manifest.json"}
        for item in manifest["items"]:
            names.add(item["path"])
            names.update(item.get("resources", ()))
            if item.get("preview_path"):
                names.add(item["preview_path"])
        if manifest.get("preview_path"):
            names.add(manifest["preview_path"])
        _extract_members(source, root, names)
        return root


def asset_group_members(path):
    root = extract_asset_group(path)
    with _LOCK:
        manifest = _cache_entry(path)[2]
        return tuple({**item, "path": str(root / item["path"]),
                      "preview_path": str(root / item["preview_path"]) if item.get("preview_path") else ""}
                     for item in manifest["items"])


def group_preview_path(path):
    """Extract only the cached cover, never the group's videos or models."""
    with _LOCK:
        source, root, manifest = _cache_entry(path)
        name = manifest.get("preview_path")
        if not name:
            return ""
        _extract_members(source, root, (name,))
        return str(root / name)


def asset_group_resource_count(path):
    """Count leaves while extracting only nested archives, never leaf media."""
    count = 0

    def visit(source_path, depth):
        nonlocal count
        if depth > 8:
            raise ValueError("Resource group nesting exceeds the depth limit")
        with _LOCK:
            source, root, manifest = _cache_entry(source_path)
            for item in manifest["items"]:
                if item["media_kind"] == "group":
                    _extract_members(source, root, (item["path"],))
                    visit(root / item["path"], depth + 1)
                else:
                    count += 1
                    if count > MAX_GROUP_ITEMS:
                        raise ValueError("Resource group contains too many resources")

    visit(path, 1)
    return count


def rewrite_asset_group(path, keep_indices, *, destination=None):
    """Write a new group; matrices stay relative to the common group root."""
    manifest = inspect_asset_group(path)
    members = asset_group_members(path)
    keep = tuple(sorted(set(keep_indices)))
    if not keep or any(type(index) is not int or not 0 <= index < len(members) for index in keep):
        raise ValueError("Invalid resource group member selection")
    remap = {index: position for position, index in enumerate(keep)}
    items = []
    for index in keep:
        item = dict(members[index])
        parent = item.get("parent", -1)
        while parent >= 0 and parent not in remap:
            parent = members[parent].get("parent", -1)
        item["parent"] = remap.get(parent, -1)
        items.append(item)
    if destination is None:
        destination = Path(tempfile.mkdtemp(prefix="bas_group_edit_")) / "asset.basgroup"
    return write_asset_group(destination, items, label=manifest.get("label", ""))


def remove_asset_group_member(path, index):
    count = len(inspect_asset_group(path)["items"])
    if type(index) is not int or not 0 <= index < count:
        raise ValueError("Invalid resource group member index")
    return rewrite_asset_group(path, (value for value in range(count) if value != index))


def cleanup_group_cache():
    global _CACHE_ROOT
    with _LOCK:
        root, _CACHE_ROOT = _CACHE_ROOT, None
        _CACHE.clear()
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)


atexit.register(cleanup_group_cache)
