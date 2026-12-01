"""Move the asset library to another folder without losing a file.

Order: copy every file into the new folder and check its checksum, open the
library there (main thread), then delete the old copy. The old library's lock
is held from the first copy until the new folder is open, so nothing can change
it in between. Until the new library is open the old one is untouched; a
failure or cancel removes only the partial copy. Deleting the old copy happens
last and skips any file whose verified copy is missing, so an interrupted
cleanup leaves duplicates, never a gap.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from .store import AssetLibraryStore
from ...logger import logger

_CHUNK = 4 * 1024 * 1024
_PART_SUFFIX = ".moving"
# Free space kept beyond the copy itself, for the manifest and later writes.
_SPACE_MARGIN = 64 * 1024 * 1024
# How long the worker waits for the main thread to open the copied library.
_OPEN_TIMEOUT = 120.0

MovePhase = Literal["copy", "verify", "open", "cleanup"]
MoveState = Literal["running", "done", "failed", "cancelled"]
ChangeMode = Literal["move", "switch"]
LibraryFile = tuple[str, int]
# Untranslated; callers pass them through ``_T``.
MOVE_PHASE_LABELS: dict[MovePhase, str] = {
    "copy": "Copying assets…",
    "verify": "Checking copied files…",
    "open": "Opening the library in the new folder…",
    "cleanup": "Removing the old copy…",
}


class LibraryMoveError(RuntimeError):
    pass


class LibraryMoveCancelled(LibraryMoveError):
    pass


@dataclass(frozen=True)
class MoveProgress:
    phase: MovePhase = "copy"
    done_bytes: int = 0
    total_bytes: int = 0
    done_files: int = 0
    total_files: int = 0

    @property
    def fraction(self) -> float | None:
        """Share of the current phase; None while opening the new library."""
        if self.phase == "open":
            return None
        if self.phase == "cleanup":
            return self.done_files / self.total_files if self.total_files else 1.0
        # Copy and verify each read every byte once and share one bar.
        total = self.total_bytes * 2
        return min(1.0, self.done_bytes / total) if total else 1.0


def _skipped(relative: str) -> bool:
    name = Path(relative).name
    if relative == AssetLibraryStore.LOCK_NAME:
        return True
    if name.endswith(_PART_SUFFIX):
        return True
    return name.startswith("." + AssetLibraryStore.MANIFEST_NAME + ".") and name.endswith(".tmp")


def library_files(root: Path) -> list[LibraryFile]:
    """Every file of the library as (relative path, size), without its lock and temporaries."""
    files: list[LibraryFile] = []
    for directory, _folders, names in os.walk(root):
        for name in names:
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if _skipped(relative):
                continue
            files.append((relative, path.stat().st_size))
    files.sort()
    return files


def _contains_files(root: Path) -> bool:
    for _directory, _folders, names in os.walk(root):
        if names:
            return True
    return False


def _existing_parent(path: Path) -> Path:
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


def plan_library_change(source: Path, target: Path) -> tuple[ChangeMode, list[LibraryFile]]:
    """How to change the library folder; the target must be empty or new.

    ``move`` copies the listed files there; ``switch`` changes folders when the
    current library holds no files. A folder with any file in it, another
    library included, is refused so nothing is merged or overwritten.
    """
    if target == source:
        raise LibraryMoveError("The asset library is already in this folder")
    if target.is_relative_to(source) or source.is_relative_to(target):
        raise LibraryMoveError("Choose a folder outside the current asset library")
    if target.exists() and not target.is_dir():
        raise LibraryMoveError("The selected path is not a folder")
    if target.exists() and _contains_files(target):
        raise LibraryMoveError("Choose an empty folder")
    files = library_files(source) if source.is_dir() else []
    if not files:
        return "switch", []
    needed = sum(size for _relative, size in files) + _SPACE_MARGIN
    if shutil.disk_usage(_existing_parent(target)).free < needed:
        raise LibraryMoveError("Not enough free space in the selected folder")
    return "move", files


def _prune_empty_directories(root: Path, *, remove_root: bool) -> None:
    if not root.is_dir():
        return
    for directory, _folders, _names in os.walk(root, topdown=False):
        path = Path(directory)
        if path == root and not remove_root:
            continue
        try:
            path.rmdir()
        except OSError:
            pass


def _sha256(path: Path, advance: Callable[[int], None], cancelled: Callable[[], bool]) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            if cancelled():
                raise LibraryMoveCancelled("Move canceled")
            digest.update(chunk)
            advance(len(chunk))
    return digest.hexdigest()


class LibraryMoveJob:
    """One background move; the UI reads ``progress`` and ``state`` each frame."""

    def __init__(
        self,
        store: AssetLibraryStore,
        target: Path,
        files: list[LibraryFile],
        commit: Callable[[Path, Path], None],
        dispatch: Callable[[Callable[[], None]], None],
    ) -> None:
        self.source = store.root
        self.target = target
        self._store = store
        self._files = list(files)
        self._commit = commit
        self._dispatch = dispatch
        self._target_existed = target.exists()
        total = sum(size for _relative, size in self._files)
        self.progress = MoveProgress("copy", 0, total, 0, len(self._files))
        self.state: MoveState = "running"
        self.error = ""
        # Old files that could not be deleted; their copies are in the new folder.
        self.leftover = 0
        self._cancel = threading.Event()
        self._opened = threading.Event()
        self._open_error = ""
        # Guards the hand-off: once the worker gives up waiting, the main thread must not open the copy.
        self._open_lock = threading.Lock()
        self._abandoned = False
        self._digests: dict[str, str] = {}
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self.state == "running"

    @property
    def cancellable(self) -> bool:
        return self.running and self.progress.phase in ("copy", "verify")

    def cancel(self) -> None:
        if self.cancellable:
            self._cancel.set()

    def start(self) -> None:
        self._thread = threading.Thread(target=self.run, name="BASAssetLibraryMove", daemon=True)
        self._thread.start()

    def run(self) -> None:
        created: list[Path] = []
        try:
            with self._store._exclusive_lock():
                self._copy(created)
                self._verify()
                self.progress = replace(self.progress, phase="open")
                self._dispatch(self._open_on_main_thread)
                if not self._opened.wait(_OPEN_TIMEOUT):
                    with self._open_lock:
                        if not self._opened.is_set():
                            self._abandoned = True
                            raise LibraryMoveError("Blender did not open the moved library in time")
                if self._open_error:
                    raise LibraryMoveError(self._open_error)
        except LibraryMoveCancelled:
            self._remove_copy(created)
            self.state = "cancelled"
            return
        except Exception as error:
            logger.exception("Asset library move failed; the original library was kept")
            self._remove_copy(created)
            self.error = str(error) or type(error).__name__
            self.state = "failed"
            return
        self._remove_original()
        self.state = "done"

    def _advance_bytes(self, count: int) -> None:
        self.progress = replace(self.progress, done_bytes=self.progress.done_bytes + count)

    def _copy(self, created: list[Path]) -> None:
        for index, (relative, size) in enumerate(self._files):
            source = self.source / relative
            destination = self.target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            part = destination.with_name(destination.name + _PART_SUFFIX)
            created.append(part)
            digest = hashlib.sha256()
            copied = 0
            with source.open("rb") as reader, part.open("wb") as writer:
                while chunk := reader.read(_CHUNK):
                    if self._cancel.is_set():
                        raise LibraryMoveCancelled("Move canceled")
                    digest.update(chunk)
                    writer.write(chunk)
                    copied += len(chunk)
                    self._advance_bytes(len(chunk))
                writer.flush()
                os.fsync(writer.fileno())
            if copied != size:
                raise LibraryMoveError(f"File changed during the move: {relative}")
            stat = source.stat()
            os.utime(part, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            os.replace(part, destination)
            created[-1] = destination
            self._digests[relative] = digest.hexdigest()
            self.progress = replace(self.progress, done_files=index + 1)

    def _verify(self) -> None:
        self.progress = replace(self.progress, phase="verify", done_files=0)
        for index, (relative, size) in enumerate(self._files):
            destination = self.target / relative
            if destination.stat().st_size != size:
                raise LibraryMoveError(f"Copied file size does not match: {relative}")
            if _sha256(destination, self._advance_bytes, self._cancel.is_set) != self._digests[relative]:
                raise LibraryMoveError(f"Copied file does not match the original: {relative}")
            self.progress = replace(self.progress, done_files=index + 1)

    def _open_on_main_thread(self) -> None:
        with self._open_lock:
            if self._abandoned:
                return
            try:
                self._commit(self.source, self.target)
            except Exception as error:
                self._open_error = str(error) or type(error).__name__
            finally:
                self._opened.set()

    def _remove_copy(self, created: list[Path]) -> None:
        """Delete only what this move wrote; the original library is never touched here."""
        for path in reversed(created):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.warning(f"Could not remove partial asset library copy: {path}")
        _prune_empty_directories(self.target, remove_root=not self._target_existed)

    def _remove_original(self) -> None:
        self.progress = replace(self.progress, phase="cleanup", done_files=0)
        failed = 0
        for index, (relative, size) in enumerate(self._files):
            copy = self.target / relative
            try:
                # Never delete an original whose verified copy is gone.
                if copy.stat().st_size == size:
                    (self.source / relative).unlink(missing_ok=True)
                else:
                    failed += 1
            except OSError:
                failed += 1
            self.progress = replace(self.progress, done_files=index + 1)
        _prune_empty_directories(self.source, remove_root=True)
        self.leftover = failed


__all__ = [
    "MOVE_PHASE_LABELS",
    "LibraryMoveCancelled",
    "LibraryMoveError",
    "LibraryMoveJob",
    "MoveProgress",
    "library_files",
    "plan_library_change",
]
