"""Global prompt-optimization history persistence.

The history lives in the OS user data root (``BlenderAIStudio/prompt_optimizer``)
so every Blender version shares one file. Writes follow the asset-library
pattern: short cross-process lock, re-read, validated temp file, ``fsync``,
``os.replace``. Newer schemas become read-only; corrupt files are backed up and
rebuilt instead of blocking new history.
"""

from __future__ import annotations

import copy
import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Mapping, TypeVar

from .models import (
    BUILTIN_PRESET_GROUP_IDS,
    HISTORY_SCHEMA_VERSION,
    LIBRARY_SCHEMA_VERSION,
    MAX_CUSTOM_RULES_CHARS,
    MAX_GROUP_LABEL_CHARS,
    MAX_HISTORY_ITEMS,
    MAX_ITEM_EXAMPLE_CHARS,
    MAX_ITEM_LABEL_CHARS,
    MAX_ITEM_NOTE_CHARS,
    MAX_OPTIMIZER_GROUPS,
    MAX_OPTIMIZER_ITEMS,
    MAX_PRESET_GROUPS,
    MAX_PRESET_REFERENCES,
    MAX_PRESET_TEXT_CHARS,
    MAX_PRESET_TITLE_CHARS,
    MAX_PRESETS,
    OPTIMIZER_MODES,
    HistoryRecord,
    HistorySnapshot,
    OptimizerCustomization,
    OptimizerGroup,
    OptimizerItem,
    OptimizerItemText,
    PromptLibrarySnapshot,
    PromptPreset,
    PromptPresetGroup,
    PresetReference,
    clean_asset_id,
    utc_now_iso,
)
from ..assets.paths import app_data_dir


PROMPT_OPTIMIZER_ROOT_ENV = "BLENDER_AI_STUDIO_PROMPT_OPTIMIZER_ROOT"
STALE_LOCK_MINIMUM_AGE = 30.0

ResultT = TypeVar("ResultT")


class PromptHistoryError(RuntimeError):
    pass


class PromptHistoryLocked(PromptHistoryError):
    pass


class PromptHistoryReadOnly(PromptHistoryError):
    pass


def resolve_history_root(*, environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    override = str(env.get(PROMPT_OPTIMIZER_ROOT_ENV) or "").strip()
    if override:
        return Path(os.path.expandvars(override)).expanduser().resolve(strict=False)
    return app_data_dir(environ=env) / "prompt_optimizer"


class _LockedJsonStore:
    """Cross-process lock-file protocol shared by the prompt optimizer stores."""

    LOCK_NAME = ""

    def __init__(self, root: Path | str | None = None, *, lock_timeout: float = 5.0):
        resolved = Path(root) if root is not None else resolve_history_root()
        self.root = resolved.resolve(strict=False)
        self.lock_path = self.root / self.LOCK_NAME
        self.lock_timeout = max(0.1, float(lock_timeout))

    def ensure_directories(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _file_mtime(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return -1

    @staticmethod
    def _backup_corrupt(path: Path) -> str:
        backup_name = f"{path.name}.corrupt-{int(time.time())}-{uuid.uuid4().hex[:8]}"
        try:
            os.replace(path, path.with_name(backup_name))
        except OSError:
            return ""
        return backup_name

    def _write_json_atomic(self, path: Path, payload: dict, validate: Callable[[dict], None]) -> None:
        self.ensure_directories()
        temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temp.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            validate(json.loads(temp.read_text(encoding="utf-8")))
            os.replace(temp, path)
        finally:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass

    def lock_info(self) -> dict | None:
        try:
            raw = json.loads(self.lock_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
        except (OSError, ValueError, TypeError):
            return None

    @staticmethod
    def _process_is_running(pid: int) -> bool:
        if pid <= 4 or pid == os.getpid():
            return True
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes

                query_limited_information = 0x1000
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.OpenProcess.argtypes = (
                    wintypes.DWORD,
                    wintypes.BOOL,
                    wintypes.DWORD,
                )
                kernel32.OpenProcess.restype = wintypes.HANDLE
                kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
                kernel32.CloseHandle.restype = wintypes.BOOL
                handle = kernel32.OpenProcess(
                    query_limited_information, False, pid
                )
                if handle:
                    kernel32.CloseHandle(handle)
                    return True
                # Access denied is inconclusive; only invalid PID proves exit.
                return ctypes.get_last_error() != 87
            except (AttributeError, OSError, ValueError):
                return True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except (PermissionError, OSError):
            return True
        return True

    def repair_stale_lock(
        self,
        *,
        minimum_age: float = STALE_LOCK_MINIMUM_AGE,
    ) -> bool:
        info = self.lock_info()
        if info is None:
            return False
        try:
            token = str(info["token"])
            pid = int(info["pid"])
            created_at = float(info["created_at"])
        except (KeyError, TypeError, ValueError):
            return False
        if not token or time.time() - created_at < max(1.0, minimum_age):
            return False
        if self._process_is_running(pid):
            return False
        current = self.lock_info()
        if current != info:
            return False
        try:
            self.lock_path.unlink()
        except FileNotFoundError:
            return True
        except OSError:
            return False
        return True

    @contextmanager
    def _exclusive_lock(self):
        self.ensure_directories()
        token = uuid.uuid4().hex
        deadline = time.monotonic() + self.lock_timeout
        stale_repair_attempted = False
        while True:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError as exc:
                if time.monotonic() >= deadline:
                    if not stale_repair_attempted:
                        stale_repair_attempted = True
                        if self.repair_stale_lock():
                            deadline = time.monotonic() + self.lock_timeout
                            continue
                    raise PromptHistoryLocked(
                        f"Prompt optimizer data is busy: {self.lock_path}"
                    ) from exc
                time.sleep(0.05)
                continue
            try:
                payload = json.dumps(
                    {"token": token, "pid": os.getpid(), "created_at": time.time()}
                )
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
            except (OSError, ValueError, TypeError):
                pass


class PromptHistoryStore(_LockedJsonStore):
    HISTORY_NAME = "history.json"
    LOCK_NAME = "history.lock"

    def __init__(self, root: Path | str | None = None, *, lock_timeout: float = 5.0):
        super().__init__(root, lock_timeout=lock_timeout)
        self.history_path = self.root / self.HISTORY_NAME
        self._cached_snapshot: HistorySnapshot | None = None
        self._cached_mtime_ns: int = -1

    def _history_mtime(self) -> int:
        return self._file_mtime(self.history_path)

    def load(self, *, force: bool = False) -> HistorySnapshot:
        mtime = self._history_mtime()
        if not force and self._cached_snapshot is not None and mtime == self._cached_mtime_ns:
            return copy.deepcopy(self._cached_snapshot)
        try:
            snapshot = self._read_unlocked()
        except (OSError, ValueError, TypeError) as exc:
            with self._exclusive_lock():
                snapshot = self._load_or_repair_locked(exc)
        self._cached_snapshot = snapshot
        self._cached_mtime_ns = self._history_mtime()
        return copy.deepcopy(snapshot)

    def _backup_corrupt_file(self) -> str:
        return self._backup_corrupt(self.history_path)

    def _read_unlocked(self) -> HistorySnapshot:
        if not self.history_path.exists():
            return HistorySnapshot()
        raw = json.loads(self.history_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("history root must be an object")
        schema = int(raw.get("schema_version") or 0)
        if schema > HISTORY_SCHEMA_VERSION:
            return HistorySnapshot(
                schema_version=schema,
                revision=int(raw.get("revision") or 0),
                read_only=True,
                diagnostics=("prompt_history_schema_too_new",),
            )
        if schema < 1:
            raise ValueError("history schema version is invalid")
        return HistorySnapshot.from_dict(raw)

    def _load_or_repair_locked(
        self,
        initial_error: Exception | None = None,
    ) -> HistorySnapshot:
        try:
            return self._read_unlocked()
        except (OSError, ValueError, TypeError) as exc:
            error = exc if initial_error is None else initial_error
            backup_name = self._backup_corrupt_file()
            diagnostics = (
                f"prompt_history_corrupt:{type(error).__name__}",
                *((f"prompt_history_backup:{backup_name}",) if backup_name else ()),
            )
            return HistorySnapshot(diagnostics=diagnostics)

    def _atomic_write(self, snapshot: HistorySnapshot) -> None:
        self._write_json_atomic(self.history_path, snapshot.to_dict(), HistorySnapshot.from_dict)

    def transaction(
        self,
        mutator: Callable[[HistorySnapshot], ResultT],
    ) -> tuple[HistorySnapshot, ResultT]:
        with self._exclusive_lock():
            current = self._load_or_repair_locked()
            if current.read_only:
                raise PromptHistoryReadOnly(
                    "Prompt history was created by a newer add-on version"
                )
            working = HistorySnapshot.from_dict(current.to_dict())
            result = mutator(working)
            working.schema_version = HISTORY_SCHEMA_VERSION
            working.revision = current.revision + 1
            del working.items[MAX_HISTORY_ITEMS:]
            self._atomic_write(working)
            self._cached_snapshot = copy.deepcopy(working)
            self._cached_mtime_ns = self._history_mtime()
            return copy.deepcopy(working), result

    def add_record(self, record: HistoryRecord) -> HistoryRecord:
        def mutate(snapshot: HistorySnapshot) -> HistoryRecord:
            snapshot.items.insert(0, copy.deepcopy(record))
            return record

        _snapshot, result = self.transaction(mutate)
        return result

    def mark_applied(self, record_id: str, final_text: str) -> HistoryRecord:
        def mutate(snapshot: HistorySnapshot) -> HistoryRecord:
            for index, item in enumerate(snapshot.items):
                if item.id == record_id:
                    snapshot.items[index] = item.applied_copy(final_text)
                    return copy.deepcopy(snapshot.items[index])
            raise KeyError(record_id)

        _snapshot, result = self.transaction(mutate)
        return result


def _bounded_references(references: tuple[PresetReference, ...]) -> tuple[PresetReference, ...]:
    """Distinct references (by asset id) in order, capped at ``MAX_PRESET_REFERENCES``."""
    seen: set[str] = set()
    kept: list[PresetReference] = []
    for reference in references:
        if reference.asset_id and reference.asset_id not in seen:
            seen.add(reference.asset_id)
            kept.append(reference)
    return tuple(kept[:MAX_PRESET_REFERENCES])


class PromptLibraryStore(_LockedJsonStore):
    """User prompt presets, custom groups and per-mode optimization rules."""

    LIBRARY_NAME = "library.json"
    LOCK_NAME = "library.lock"

    def __init__(self, root: Path | str | None = None, *, lock_timeout: float = 5.0):
        super().__init__(root, lock_timeout=lock_timeout)
        self.library_path = self.root / self.LIBRARY_NAME
        self._cached_snapshot: PromptLibrarySnapshot | None = None
        self._cached_mtime_ns: int = -1

    def load(self, *, force: bool = False) -> PromptLibrarySnapshot:
        mtime = self._file_mtime(self.library_path)
        if not force and self._cached_snapshot is not None and mtime == self._cached_mtime_ns:
            return copy.deepcopy(self._cached_snapshot)
        try:
            snapshot = self._read_unlocked()
        except (OSError, ValueError, TypeError) as exc:
            with self._exclusive_lock():
                snapshot = self._load_or_repair_locked(exc)
        self._cached_snapshot = snapshot
        self._cached_mtime_ns = self._file_mtime(self.library_path)
        return copy.deepcopy(snapshot)

    def _read_unlocked(self) -> PromptLibrarySnapshot:
        if not self.library_path.exists():
            return PromptLibrarySnapshot()
        raw = json.loads(self.library_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("prompt library root must be an object")
        schema = int(raw.get("schema_version") or 0)
        if schema > LIBRARY_SCHEMA_VERSION:
            return PromptLibrarySnapshot(
                schema_version=schema,
                revision=int(raw.get("revision") or 0),
                read_only=True,
                diagnostics=("prompt_library_schema_too_new",),
            )
        if schema < 1:
            raise ValueError("prompt library schema version is invalid")
        return PromptLibrarySnapshot.from_dict(raw)

    def _load_or_repair_locked(
        self,
        initial_error: Exception | None = None,
    ) -> PromptLibrarySnapshot:
        try:
            return self._read_unlocked()
        except (OSError, ValueError, TypeError) as exc:
            error = exc if initial_error is None else initial_error
            backup_name = self._backup_corrupt(self.library_path)
            diagnostics = (
                f"prompt_library_corrupt:{type(error).__name__}",
                *((f"prompt_library_backup:{backup_name}",) if backup_name else ()),
            )
            return PromptLibrarySnapshot(diagnostics=diagnostics)

    def transaction(
        self,
        mutator: Callable[[PromptLibrarySnapshot], ResultT],
    ) -> tuple[PromptLibrarySnapshot, ResultT]:
        with self._exclusive_lock():
            current = self._load_or_repair_locked()
            if current.read_only:
                raise PromptHistoryReadOnly(
                    "Prompt presets were created by a newer add-on version"
                )
            working = PromptLibrarySnapshot.from_dict(current.to_dict())
            result = mutator(working)
            working.schema_version = LIBRARY_SCHEMA_VERSION
            working.revision = current.revision + 1
            self._write_json_atomic(self.library_path, working.to_dict(), PromptLibrarySnapshot.from_dict)
            self._cached_snapshot = copy.deepcopy(working)
            self._cached_mtime_ns = self._file_mtime(self.library_path)
            return copy.deepcopy(working), result

    # -- presets -----------------------------------------------------------

    def add_preset(
        self, group_id: str, title: str, text: str, references: tuple[PresetReference, ...] = (),
        cover_asset_id: str = "",
    ) -> PromptPreset:
        body = text[:MAX_PRESET_TEXT_CHARS]
        kept = _bounded_references(references)
        if not body.strip() and not kept:
            raise ValueError("Preset text is empty")

        def mutate(snapshot: PromptLibrarySnapshot) -> PromptPreset:
            if len(snapshot.presets) >= MAX_PRESETS:
                raise ValueError("Too many presets")
            preset = PromptPreset(
                group_id=group_id if group_id in snapshot.group_ids() else "",
                title=title.strip()[:MAX_PRESET_TITLE_CHARS],
                text=body,
                references=list(kept),
                cover_asset_id=clean_asset_id(cover_asset_id),
            )
            snapshot.presets.append(preset)
            return copy.deepcopy(preset)

        return self.transaction(mutate)[1]

    def update_preset(
        self,
        preset_id: str,
        group_id: str,
        title: str,
        text: str,
        references: tuple[PresetReference, ...] = (),
        cover_asset_id: str = "",
    ) -> PromptPreset:
        body = text[:MAX_PRESET_TEXT_CHARS]
        kept = _bounded_references(references)
        if not body.strip() and not kept:
            raise ValueError("Preset text is empty")

        def mutate(snapshot: PromptLibrarySnapshot) -> PromptPreset:
            preset = snapshot.find_preset(preset_id)
            if preset is None:
                raise KeyError(preset_id)
            preset.group_id = group_id if group_id in snapshot.group_ids() else ""
            preset.title = title.strip()[:MAX_PRESET_TITLE_CHARS]
            preset.text = body
            preset.references = list(kept)
            preset.cover_asset_id = clean_asset_id(cover_asset_id)
            preset.updated_at = utc_now_iso()
            return copy.deepcopy(preset)

        return self.transaction(mutate)[1]

    def delete_preset(self, preset_id: str) -> bool:
        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            before = len(snapshot.presets)
            snapshot.presets = [item for item in snapshot.presets if item.id != preset_id]
            return len(snapshot.presets) != before

        return self.transaction(mutate)[1]

    def move_preset(self, preset_id: str, offset: int, visible_ids: tuple[str, ...] = ()) -> bool:
        """Swap a preset with its neighbour among ``visible_ids`` (all presets when empty)."""

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            ids = [item.id for item in snapshot.presets]
            order = [item_id for item_id in visible_ids if item_id in ids] or ids
            if preset_id not in order:
                return False
            target = order.index(preset_id) + offset
            if target < 0 or target >= len(order):
                return False
            first, second = ids.index(preset_id), ids.index(order[target])
            presets = snapshot.presets
            presets[first], presets[second] = presets[second], presets[first]
            return True

        return self.transaction(mutate)[1]

    # -- groups ------------------------------------------------------------

    def add_group(self, label: str) -> PromptPresetGroup:
        name = label.strip()[:MAX_GROUP_LABEL_CHARS]
        if not name:
            raise ValueError("Group name is empty")

        def mutate(snapshot: PromptLibrarySnapshot) -> PromptPresetGroup:
            if len(snapshot.groups) >= MAX_PRESET_GROUPS:
                raise ValueError("Too many preset groups")
            group = PromptPresetGroup(id="g_" + uuid.uuid4().hex[:12], label=name)
            snapshot.groups.append(group)
            return copy.deepcopy(group)

        return self.transaction(mutate)[1]

    def rename_group(self, group_id: str, label: str) -> bool:
        name = label.strip()[:MAX_GROUP_LABEL_CHARS]
        if not name or group_id in BUILTIN_PRESET_GROUP_IDS:
            return False

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            for group in snapshot.groups:
                if group.id == group_id:
                    group.label = name
                    return True
            return False

        return self.transaction(mutate)[1]

    def delete_group(self, group_id: str) -> bool:
        """Remove a custom group; its presets stay, ungrouped."""
        if group_id in BUILTIN_PRESET_GROUP_IDS:
            return False

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            before = len(snapshot.groups)
            snapshot.groups = [group for group in snapshot.groups if group.id != group_id]
            for preset in snapshot.presets:
                if preset.group_id == group_id:
                    preset.group_id = ""
            return len(snapshot.groups) != before

        return self.transaction(mutate)[1]

    # -- custom optimization rules ----------------------------------------

    def set_rules(self, mode: str, rules: str) -> str:
        if mode not in OPTIMIZER_MODES:
            raise ValueError(f"Unknown optimizer mode: {mode}")
        value = rules[:MAX_CUSTOM_RULES_CHARS]

        def mutate(snapshot: PromptLibrarySnapshot) -> str:
            if value.strip():
                snapshot.rules[mode] = value
            else:
                snapshot.rules.pop(mode, None)
            return snapshot.rules.get(mode, "")

        return self.transaction(mutate)[1]

    def reset_rules(self, mode: str) -> str:
        return self.set_rules(mode, "")

    # -- writing-reference customizations -----------------------------------

    def add_optimizer_group(self, mode: str, label: str) -> OptimizerGroup:
        _checked_mode(mode)
        name = label.strip()[:MAX_GROUP_LABEL_CHARS]
        if not name:
            raise ValueError("Group name is empty")

        def mutate(snapshot: PromptLibrarySnapshot) -> OptimizerGroup:
            custom = _customization(snapshot, mode)
            if len(custom.groups) >= MAX_OPTIMIZER_GROUPS:
                raise ValueError("Too many optimizer groups")
            group = OptimizerGroup(id="ug_" + uuid.uuid4().hex[:12], label=name)
            custom.groups.append(group)
            return copy.deepcopy(group)

        return self.transaction(mutate)[1]

    def rename_optimizer_group(self, mode: str, group_id: str, label: str) -> bool:
        _checked_mode(mode)
        name = label.strip()[:MAX_GROUP_LABEL_CHARS]
        if not name:
            return False

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            for group in _customization(snapshot, mode).groups:
                if group.id == group_id:
                    group.label = name
                    return True
            return False

        return self.transaction(mutate)[1]

    def delete_optimizer_group(self, mode: str, group_id: str) -> bool:
        """Remove a user category together with the points the user added to it."""
        _checked_mode(mode)

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            custom = _customization(snapshot, mode)
            before = len(custom.groups)
            custom.groups = [group for group in custom.groups if group.id != group_id]
            custom.items = [item for item in custom.items if item.category_id != group_id]
            return len(custom.groups) != before

        return self.transaction(mutate)[1]

    def add_optimizer_item(self, mode: str, category_id: str, label: str,
                           note: str = "", example: str = "", image_asset_id: str = "") -> OptimizerItem:
        """Add a user point to ``category_id``; it is listed before every older point."""
        _checked_mode(mode)
        text = _item_text(label, note, example, image_asset_id)

        def mutate(snapshot: PromptLibrarySnapshot) -> OptimizerItem:
            custom = _customization(snapshot, mode)
            if category_id not in custom.category_ids():
                raise ValueError(f"Unknown optimizer category: {category_id}")
            if len(custom.items) >= MAX_OPTIMIZER_ITEMS:
                raise ValueError("Too many optimizer points")
            item = OptimizerItem(id="u_" + uuid.uuid4().hex[:12], category_id=category_id,
                                 label=text.label, note=text.note, example=text.example,
                                 image_asset_id=text.image_asset_id)
            custom.items.insert(0, item)
            return copy.deepcopy(item)

        return self.transaction(mutate)[1]

    def update_optimizer_item(self, mode: str, item_id: str, label: str,
                              note: str = "", example: str = "", image_asset_id: str = "") -> bool:
        """Rewrite a user point, or store an override for a built-in point."""
        _checked_mode(mode)
        text = _item_text(label, note, example, image_asset_id)

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            custom = _customization(snapshot, mode)
            for item in custom.items:
                if item.id == item_id:
                    item.label, item.note, item.example = text.label, text.note, text.example
                    item.image_asset_id = text.image_asset_id
                    return True
            custom.overrides[item_id] = text
            return True

        return self.transaction(mutate)[1]

    def reset_optimizer_item(self, mode: str, item_id: str) -> bool:
        """Drop the override of a built-in point so its packaged wording returns."""
        _checked_mode(mode)

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            return _customization(snapshot, mode).overrides.pop(item_id, None) is not None

        return self.transaction(mutate)[1]

    def delete_optimizer_item(self, mode: str, item_id: str) -> bool:
        _checked_mode(mode)

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            custom = _customization(snapshot, mode)
            before = len(custom.items)
            custom.items = [item for item in custom.items if item.id != item_id]
            return len(custom.items) != before

        return self.transaction(mutate)[1]


def _checked_mode(mode: str) -> None:
    if mode not in OPTIMIZER_MODES:
        raise ValueError(f"Unknown optimizer mode: {mode}")


def _customization(snapshot: PromptLibrarySnapshot, mode: str) -> OptimizerCustomization:
    return snapshot.optimizer.setdefault(mode, OptimizerCustomization())


def _item_text(label: str, note: str, example: str, image_asset_id: str = "") -> OptimizerItemText:
    name = label.strip()[:MAX_ITEM_LABEL_CHARS]
    if not name:
        raise ValueError("Point name is empty")
    return OptimizerItemText(label=name, note=note.strip()[:MAX_ITEM_NOTE_CHARS],
                             example=example.strip()[:MAX_ITEM_EXAMPLE_CHARS],
                             image_asset_id=clean_asset_id(image_asset_id))
