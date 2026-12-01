"""Durable on-disk storage for files referenced by local generation history."""
from __future__ import annotations

import json
import hashlib
import mimetypes
import os
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4



HISTORY_MEDIA_DIRECTORY = "generation_history"
_MAX_COMPONENT_LENGTH = 96
_LOCATION_FILENAME = ".history-location.json"
_INDEX_FILENAMES = {"history.json", "generations.json"}
_last_root_migration: tuple[Path, Path] | None = None
JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


def history_media_root(preferred_root: str | Path | None = None) -> Path:
    """Return the stable directory that owns local history result files.

    The global JSON index and potentially large result files share this root.
    An explicitly configured, non-temporary output directory is preferred so
    the storage setting and actual history files agree. Temporary or unavailable
    settings fall back to add-on user data, avoiding OS cleanup of history cards.
    """
    # This import is deliberately delayed: ``core.utils`` calls this module
    # while the studio package is still being initialized.
    from ...assets.paths import app_data_dir

    global _last_root_migration
    fallback = app_data_dir() / HISTORY_MEDIA_DIRECTORY
    if preferred_root is None:
        try:
            # This is only reached by main-thread history lifecycle calls.
            # Background result writers pass their already-resolved parent
            # directory explicitly to avoid touching Blender RNA here.
            from ....utils import get_pref

            configured_raw = str(get_pref().output_cache_dir or "").strip()
        except (AttributeError, ImportError, KeyError, OSError, ReferenceError, RuntimeError, TypeError, ValueError):
            return fallback
    else:
        configured_raw = str(preferred_root).strip()
    if not configured_raw:
        target = fallback
    else:
        try:
            configured = Path(configured_raw).expanduser()
            configured = configured.resolve(strict=False)
            temporary_roots = {
                Path(tempfile.gettempdir()).resolve(strict=False),
                *(
                    Path(value).resolve(strict=False)
                    for value in (
                        os.environ.get("TEMP"),
                        os.environ.get("TMP"),
                        os.environ.get("TMPDIR"),
                    )
                    if value
                ),
            }
            if any(configured == root or root in configured.parents for root in temporary_roots):
                target = fallback
            else:
                configured.mkdir(parents=True, exist_ok=True)
                target = configured if configured.name == HISTORY_MEDIA_DIRECTORY else configured / HISTORY_MEDIA_DIRECTORY
                if not os.access(configured, os.W_OK):
                    target = fallback
        except (OSError, RuntimeError, ValueError):
            target = fallback
    if preferred_root is not None:
        return target
    previous = _read_location(fallback)
    if previous is not None and previous != target:
        if _relocate_history_root(previous, target):
            _last_root_migration = (previous, target)
    if previous != target:
        _write_location(fallback, target)
    return target


def _location_path(fallback: Path) -> Path:
    return fallback / _LOCATION_FILENAME


def _read_location(fallback: Path) -> Path | None:
    path = _location_path(fallback)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        value = payload.get("root") if isinstance(payload, dict) else ""
        if not isinstance(value, str) or not value:
            return None
        candidate = Path(value).resolve(strict=False)
        # The location file is metadata, not an arbitrary move instruction.
        # A history root created by this module always has this dedicated leaf;
        # rejecting other paths prevents a damaged file from making a preference
        # change walk a broad user directory and move unrelated files.
        return candidate if candidate.name.casefold() == HISTORY_MEDIA_DIRECTORY.casefold() else None
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def _write_location(fallback: Path, root: Path) -> None:
    try:
        fallback.mkdir(parents=True, exist_ok=True)
        _location_path(fallback).write_text(
            json.dumps({"root": root.as_posix()}, ensure_ascii=True),
            encoding="utf-8",
        )
    except OSError:
        pass


def _rewrite_paths(value: JsonValue, previous: Path, target: Path) -> JsonValue:
    """Every absolute path inside ``previous`` moved under ``target``.

    Records keep history files in more than ``outputs``: reference images,
    source models and texture references point into the same folder.
    """
    if isinstance(value, list):
        return [_rewrite_paths(item, previous, target) for item in value]
    if isinstance(value, dict):
        return {key: _rewrite_paths(item, previous, target) for key, item in value.items()}
    if not isinstance(value, str) or not value or not Path(value).is_absolute():
        return value
    try:
        relative = Path(value).resolve(strict=False).relative_to(previous)
    except (OSError, RuntimeError, ValueError):
        return value
    return (target / relative).as_posix()


# (stale path, history root) -> the file under that root ("" when none).
_healed_paths: dict[tuple[str, str], str] = {}
_HISTORY_MARKER = f"/{HISTORY_MEDIA_DIRECTORY}/".casefold()


def _healed_path(value: str, root: Path) -> str:
    """A missing history file found under ``root``, where an earlier folder move put it."""
    key = (value, root.as_posix())
    cached = _healed_paths.get(key)
    if cached is not None:
        return cached or value
    found = ""
    normalized = value.replace("\\", "/")
    index = normalized.casefold().rfind(_HISTORY_MARKER)
    if index >= 0 and not _is_inside(Path(value), root):
        candidate = root / normalized[index + len(_HISTORY_MARKER):]
        try:
            if not Path(value).exists() and candidate.is_file():
                found = candidate.as_posix()
        except OSError:
            found = ""
    _healed_paths[key] = found
    return found or value


def heal_history_paths(value: JsonValue, root: Path) -> JsonValue:
    """Repoint history paths left in an old folder to the copies now under ``root``.

    Folder moves before every field was rewritten left records pointing at a
    previous history folder while their files moved on. Only missing files
    whose copy exists under ``root`` change; everything else is returned as is.
    Paths outside any history folder are skipped without touching the disk.
    """
    if isinstance(value, list):
        return [heal_history_paths(item, root) for item in value]
    if isinstance(value, dict):
        return {key: heal_history_paths(item, root) for key, item in value.items()}
    if not isinstance(value, str) or _HISTORY_MARKER not in value.replace("\\", "/").casefold():
        return value
    if not Path(value).is_absolute():
        return value
    return _healed_path(value, root)


def heal_history_path(value: str, root: Path) -> str:
    """One path repointed like :func:`heal_history_paths`."""
    healed = heal_history_paths(value, root)
    return healed if isinstance(healed, str) else value


def heal_history_records(items: list[dict], root: Path) -> list[dict]:
    """Records read from the index in ``root`` with stale history paths repointed."""
    return [heal_history_paths(item, root) for item in items]


def _rewrite_index(path: Path, previous: Path, target: Path) -> None:
    if not path.is_file():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        return
    payload["items"] = [
        heal_history_paths(_rewrite_paths(item, previous, target), target) if isinstance(item, dict) else item
        for item in payload["items"]
    ]
    temporary = path.with_name(f".{path.name}.relocate.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=True, separators=(",", ":")), encoding="utf-8")
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _merge_index_files(source: Path, target: Path) -> None:
    if not target.exists():
        shutil.move(str(source), str(target))
        return
    try:
        source_payload = json.loads(source.read_text(encoding="utf-8"))
        target_payload = json.loads(target.read_text(encoding="utf-8"))
        source_items = source_payload.get("items", []) if isinstance(source_payload, dict) else []
        target_items = target_payload.get("items", []) if isinstance(target_payload, dict) else []
        merged = [value for value in target_items if isinstance(value, dict)] if isinstance(target_items, list) else []
        seen = {
            (value.get("task_id"), json.dumps(value.get("scope"), sort_keys=True))
            for value in merged
            if isinstance(value, dict) and value.get("task_id")
        }
        if isinstance(source_items, list):
            for value in source_items:
                if not isinstance(value, dict):
                    continue
                task_id = value.get("task_id")
                identity = (task_id, json.dumps(value.get("scope"), sort_keys=True))
                if task_id and identity in seen:
                    continue
                merged.append(value)
                if task_id:
                    seen.add(identity)
        if isinstance(target_payload, dict):
            target_payload["items"] = merged
            source_markers = (
                source_payload.get("migrated_sources", [])
                if isinstance(source_payload, dict)
                else []
            )
            target_markers = target_payload.get("migrated_sources", [])
            if isinstance(source_markers, list) and isinstance(target_markers, list):
                target_payload["migrated_sources"] = sorted(
                    {
                        marker
                        for marker in (*source_markers, *target_markers)
                        if isinstance(marker, str) and marker
                    }
                )
            target.write_text(
                json.dumps(target_payload, ensure_ascii=True, separators=(",", ":")),
                encoding="utf-8",
            )
        source.unlink(missing_ok=True)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        # Keep both files if either index cannot be safely merged.
        return


def _merge_tree(source: Path, target: Path) -> bool:
    if not source.is_dir() or source.resolve(strict=False) == target.resolve(strict=False):
        return False
    try:
        target.mkdir(parents=True, exist_ok=True)
        for child in tuple(source.iterdir()):
            destination = target / child.name
            if child.name in _INDEX_FILENAMES:
                _merge_index_files(child, destination)
                continue
            if child.is_dir() and destination.exists():
                _merge_tree(child, destination)
                if not any(child.iterdir()):
                    child.rmdir()
            elif not destination.exists():
                shutil.move(str(child), str(destination))
        if not any(source.iterdir()):
            source.rmdir()
        return True
    except (OSError, RuntimeError):
        return False


def _relocate_history_root(previous: Path, target: Path) -> bool:
    previous = previous.resolve(strict=False)
    target = target.resolve(strict=False)
    if (
        previous == target
        or not previous.exists()
        or previous.name.casefold() != HISTORY_MEDIA_DIRECTORY.casefold()
    ):
        return False
    try:
        if target.is_relative_to(previous) or previous.is_relative_to(target):
            return False
    except (AttributeError, ValueError):
        return False
    moved = _merge_tree(previous, target)
    if moved:
        for name in _INDEX_FILENAMES:
            _rewrite_index(target / name, previous, target)
    return moved


def consume_history_root_migration() -> tuple[Path, Path] | None:
    global _last_root_migration
    migration = _last_root_migration
    _last_root_migration = None
    return migration


def _safe_component(value: str) -> str:
    cleaned = "".join(character if character.isalnum() or character in "-_" else "_" for character in value)
    return (cleaned or "history")[:_MAX_COMPONENT_LENGTH]


def splat_history_path(task_identity: str, output_root: str) -> Path:
    return history_media_root(output_root) / f"task-{_safe_component(task_identity)}" / "000.splat"


def _is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
    except (OSError, RuntimeError, ValueError):
        return False
    return True


def _extension(mime_type: str, source: Path) -> str:
    suffix = source.suffix.lower()
    if suffix:
        return suffix
    return mimetypes.guess_extension(mime_type) or ".bin"


def _copy_atomically(source: Path, bucket: Path, index: int, extension: str) -> Path:
    bucket.mkdir(parents=True, exist_ok=True)
    temporary = bucket / f".{index:03d}.{uuid4().hex}.tmp"
    digest = hashlib.sha256()
    try:
        with source.open("rb") as source_file, temporary.open("wb") as temporary_file:
            while chunk := source_file.read(1024 * 1024):
                digest.update(chunk)
                temporary_file.write(chunk)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        destination = bucket / f"{index:03d}-{digest.hexdigest()[:16]}{extension}"
        os.replace(temporary, destination)
        return destination
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def outputs_in_durable_bucket(outputs: list[tuple[str, str]], task_id: str, root: Path) -> bool:
    """Lexically confirm every output already lives in durable storage.

    Whole-history flushes run on save and on quit; resolving each path costs
    milliseconds on Windows, so outputs already under ``root`` (resolved once
    by the caller) are recognized by prefix.  ``False`` only means the full
    :func:`persist_history_outputs` check must run.
    """
    root_key = os.path.normcase(os.path.normpath(root))
    prefix = root_key if root_key.endswith(os.sep) else root_key + os.sep
    target_bucket = os.path.normcase(f"task-{_safe_component(task_id or 'anonymous')}")
    for _mime_type, raw_path in outputs:
        if not isinstance(raw_path, str) or not raw_path:
            return False
        key = os.path.normcase(os.path.normpath(raw_path))
        if not key.startswith(prefix):
            return False
        bucket = key[len(prefix):].split(os.sep, 1)[0]
        if task_id and bucket.startswith("task-batch-") and bucket != target_bucket:
            return False
    return True


def persist_history_outputs(
    outputs: list[tuple[str, str]],
    task_id: str = "",
    preferred_root: str | Path | None = None,
) -> list[tuple[str, str]]:
    """Copy existing output files into durable history storage.

    Missing source files are retained as-is so a corrupt/old record cannot be
    silently rewritten.  A failed copy also falls back to the original path;
    the history metadata therefore remains usable even when the user-data
    volume is temporarily unavailable.
    """
    if not outputs:
        return []

    try:
        root = history_media_root(preferred_root)
        root.mkdir(parents=True, exist_ok=True)
        # Anonymous legacy records must use a stable bucket as well; a new
        # random directory on every save would duplicate the same media.
        bucket = root / f"task-{_safe_component(task_id or 'anonymous')}"
        bucket.mkdir(parents=True, exist_ok=True)
    except (OSError, RuntimeError):
        return list(outputs)

    durable: list[tuple[str, str]] = []
    target_bucket_name = f"task-{_safe_component(task_id or 'anonymous')}"
    for index, (mime_type, raw_path) in enumerate(outputs):
        try:
            source = Path(raw_path)
        except (TypeError, ValueError):
            durable.append((mime_type, raw_path))
            continue
        inside_root = _is_inside(source, root)
        rehome_batch_output = False
        if inside_root and task_id:
            try:
                relative = source.resolve(strict=False).relative_to(root.resolve(strict=False))
                rehome_batch_output = bool(
                    relative.parts
                    and relative.parts[0].startswith("task-batch-")
                    and relative.parts[0] != target_bucket_name
                )
            except (OSError, RuntimeError, ValueError):
                rehome_batch_output = False
        if (inside_root and not rehome_batch_output) or not source.is_file():
            durable.append((mime_type, raw_path))
            continue
        try:
            destination = _copy_atomically(
                source,
                root / target_bucket_name,
                index,
                _extension(mime_type, source),
            )
        except (OSError, ValueError):
            durable.append((mime_type, raw_path))
            continue
        durable.append((mime_type, destination.as_posix()))
    return durable


__all__ = [
    "HISTORY_MEDIA_DIRECTORY",
    "consume_history_root_migration",
    "heal_history_path",
    "heal_history_paths",
    "heal_history_records",
    "history_media_root",
    "outputs_in_durable_bucket",
    "persist_history_outputs",
]
