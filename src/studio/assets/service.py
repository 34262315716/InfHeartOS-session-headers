from __future__ import annotations

import threading
import uuid
import os
from pathlib import Path
from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING

from .import_service import AssetImportService, AssetImportCancelled, ImportProgress
from .library_move import ChangeMode, LibraryMoveJob, plan_library_change
from .model_previews import ModelPreviewCache
from .models import ManagedAsset
from .preview_prep import CoverRequest, PreviewPrepService, Priority
from .resolver import AssetResolver
from .store import AssetLibraryStore
from .paths import ASSET_ROOT_ENV, AssetLibraryPathError, write_asset_root_locator
from ..core.asset_list import MediaType
from ...logger import logger
# gui.texture imports assets.paths, so this module can run while gui.texture
# is still loading; bind the module and resolve TexturePool at call time.
from ..gui import texture as gui_texture
from ..gui.splat_render import render_splat_cover
from ...utils.model_reference_render import _view_settings, render_model_reference

if TYPE_CHECKING:
    import bpy
    from ..gui.asset_drag_payload import AssetDragPayload


def _render_model_cover(context: bpy.types.Context, source: str, destination: str) -> None:
    render_model_reference(context, destination, file_path=source, resolution=512)


def _model_cover_ready(path: str) -> None:
    gui_texture.TexturePool.invalidate_file(path)


ImportCallback = Callable[[list[ManagedAsset], Exception | None], None]
# Called on the main thread after a move opened the library in its new folder.
RootMovedListener = Callable[[Path, Path], None]


class AssetImportBusy(RuntimeError):
    pass


class AssetLibraryService:
    _instance: "AssetLibraryService | None" = None
    # The last library move; kept after it ends so the UI can report its result.
    move_job: LibraryMoveJob | None = None
    _root_moved_listeners: list[RootMovedListener] = []

    def __init__(self, store: AssetLibraryStore | None = None):
        self.store = store or AssetLibraryStore()
        self.importer = AssetImportService(self.store)
        self.resolver = AssetResolver(self.store.root)
        self.preview_prep = PreviewPrepService(self.store.root)
        self.model_previews = ModelPreviewCache(self.store, _render_model_cover, _model_cover_ready,
                                                background=self._render_cover_in_background,
                                                splat_renderer=render_splat_cover)
        self._generation = 0
        self._stopping = False
        self._active_job_id = ""
        self._callbacks: dict[str, ImportCallback] = {}
        self._thread: threading.Thread | None = None
        self._import_cancel = threading.Event()
        self.import_progress = ImportProgress(0, 0)
        self.warn_large_import = True
        self._large_confirmed = threading.Event()
        self._group_members: dict[str, tuple | None] = {}
        self._group_errors: dict[str, str] = {}

    def _render_cover_in_background(self, context: bpy.types.Context, source: str, output: str,
                                    done: Callable[[bool, str], None]) -> bool:
        """The automatic cover from the current view, rendered by the preview process with the model's preparation."""
        rotation, orthographic, lens, sensor_width = _view_settings(context)
        settings = context.scene.view_settings
        view = {"view_transform": settings.view_transform, "look": settings.look,
                "exposure": settings.exposure, "gamma": settings.gamma}
        request = CoverRequest(tuple(rotation), orthographic, lens, sensor_width, view,
                               context.scene.frame_current, 512, output)
        return self.preview_prep.request(source, Priority.VISIBLE, cover=request, done=done)

    @classmethod
    def get_instance(cls) -> "AssetLibraryService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def shutdown_instance(cls) -> None:
        if cls._instance is not None:
            cls._instance.shutdown()
            cls._instance = None

    @property
    def importing(self) -> bool:
        """An import is running; the library root cannot change until it ends."""
        return bool(self._active_job_id)

    @classmethod
    def root_controlled_by_environment(cls) -> bool:
        return bool(os.environ.get(ASSET_ROOT_ENV))

    @classmethod
    def moving(cls) -> bool:
        """A library move is running; the library cannot be used until it ends."""
        return cls.move_job is not None and cls.move_job.running

    @classmethod
    def add_root_moved_listener(cls, listener: RootMovedListener) -> None:
        if listener not in cls._root_moved_listeners:
            cls._root_moved_listeners.append(listener)

    @classmethod
    def _check_root_change(cls, previous: "AssetLibraryService") -> None:
        if cls.root_controlled_by_environment():
            raise AssetLibraryPathError("Asset library path is controlled by the environment")
        if cls.moving():
            raise AssetImportBusy("Wait for the asset library move to finish")
        if previous.importing:
            raise AssetImportBusy("Wait for the asset import to finish")

    @classmethod
    def change_root(cls, root: Path) -> ChangeMode:
        """Move the whole library into an empty folder.

        The move runs in the background; ``move_job`` reports it. An empty
        library only switches folders.
        """
        previous = cls.get_instance()
        target = root.expanduser().resolve()
        cls._check_root_change(previous)
        mode, files = plan_library_change(previous.store.root, target)
        if mode != "move":
            cls.switch_root(target)
            return mode
        if previous.store.load(force=True).read_only:
            raise AssetLibraryPathError("Asset library is read-only")
        job = LibraryMoveJob(previous.store, target, files, cls._open_moved_library, cls._dispatch)
        cls.move_job = job
        job.start()
        return mode

    @staticmethod
    def _dispatch(callback: Callable[[], None]) -> None:
        from ...timer import Timer

        Timer.put(callback)

    @classmethod
    def _open_moved_library(cls, source: Path, target: Path) -> None:
        """Main thread: open the verified copy, then repoint saved paths at it."""
        store = AssetLibraryStore(target)
        if store.load(force=True).read_only:
            raise AssetLibraryPathError("Asset library is read-only")
        replacement = cls(store)
        try:
            write_asset_root_locator(target)
        except (OSError, ValueError):
            replacement.shutdown()
            raise
        previous = cls._instance
        cls._instance = replacement
        if previous is not None:
            previous.shutdown()
        for listener in list(cls._root_moved_listeners):
            try:
                listener(source, target)
            except Exception:
                logger.exception("Updating paths after the asset library move failed")

    @classmethod
    def switch_root(cls, root: Path) -> "AssetLibraryService":
        """Open an existing or empty library without moving the old originals."""
        previous = cls.get_instance()
        target = root.expanduser().resolve()
        if target == previous.store.root:
            return previous
        cls._check_root_change(previous)
        store = AssetLibraryStore(target)
        snapshot = store.load(force=True)
        if snapshot.read_only:
            raise AssetLibraryPathError("Asset library is read-only")
        store.ensure_directories()
        replacement = cls(store)
        try:
            write_asset_root_locator(target)
        except (OSError, ValueError):
            replacement.shutdown()
            raise
        previous.shutdown()
        cls._instance = replacement
        return replacement

    def snapshot(self):
        return self.store.load()

    def snapshot_token(self) -> tuple[int, int]:
        return self.store.snapshot_token()

    def group_members(self, asset: ManagedAsset) -> tuple | None:
        """Prepare the originals only when a saved group is expanded."""
        key = asset.cache_key
        if key not in self._group_members and not self._stopping:
            self._group_members[key] = None
            path = self.store.managed_path(asset)
            generation = self._generation

            def worker():
                from ...timer import Timer
                from ...utils.asset_group import asset_group_members

                try:
                    members, error = asset_group_members(path), ""
                except Exception as exc:
                    members, error = (), str(exc)
                Timer.put((self._finish_group_members, generation, key, members, error))

            threading.Thread(target=worker, name="BASGroupExpand", daemon=True).start()
        return self._group_members.get(key)

    def _finish_group_members(self, generation, key, members, error):
        if self._stopping or generation != self._generation:
            return
        self._group_members[key] = members
        self._group_errors[key] = error

    def group_error(self, asset: ManagedAsset) -> str:
        return self._group_errors.get(asset.cache_key, "")

    def import_files_async(
        self,
        paths: list[str],
        callback: ImportCallback,
        *,
        category: str | None = None,
        storage_mode: str = "managed",
        large_confirmed: bool = False,
    ) -> str:
        source_paths = list(paths)
        cancelled = threading.Event()

        def operation() -> list[ManagedAsset]:
            if storage_mode == "managed":
                self._await_copy_confirmation(source_paths, cancelled, confirmed=large_confirmed)
            return self.importer.import_files(source_paths, category=category,
                cancelled=cancelled.is_set, progress=self._set_import_progress, storage_mode=storage_mode)

        job_id = self._import_async(operation, callback, cancelled=cancelled)
        return job_id

    def _set_import_progress(self, progress: ImportProgress) -> None:
        self.import_progress = progress

    def cancel_import(self, job_id: str) -> None:
        if job_id and job_id == self._active_job_id:
            self._import_cancel.set()

    def import_dragged_asset_async(self, payload: AssetDragPayload, callback: ImportCallback) -> str:
        return self.import_dragged_assets_async((payload,), callback)

    def confirm_large_import(self) -> None:
        self._large_confirmed.set()

    def _await_copy_confirmation(self, paths: list[str], cancelled: threading.Event, *, confirmed: bool = False) -> None:
        if not confirmed and self.warn_large_import:
            sizes = [Path(path).stat().st_size for path in paths]
            if any(size > 300_000_000 for size in sizes):
                self._set_import_progress(ImportProgress(0, len(paths), phase="confirm", total_bytes=sum(sizes)))
                while not self._large_confirmed.wait(.1):
                    if cancelled.is_set():
                        raise AssetImportCancelled("Import canceled")
        if cancelled.is_set():
            raise AssetImportCancelled("Import canceled")

    def import_dragged_assets_async(self, payloads: tuple[AssetDragPayload, ...], callback: ImportCallback, *,
            prepare: Callable[[Callable[[], bool], Callable[[ImportProgress], None]], None] | None = None,
            release: Callable[[], None] | None = None) -> str:
        values = deepcopy(tuple(payloads))
        cancelled = threading.Event()
        def operation() -> list[ManagedAsset]:
            try:
                self._await_copy_confirmation([payload.path for payload in values], cancelled)
                if prepare is not None:
                    prepare(cancelled.is_set, self._set_import_progress)
                return self.importer.import_dragged_assets(values,
                    cancelled=cancelled.is_set, progress=self._set_import_progress)
            finally:
                # Temporary scene exports must also be released when shutdown
                # suppresses the UI completion callback.
                if release is not None:
                    release()
        return self._import_async(operation, callback, cancelled=cancelled)

    def _import_async(
        self,
        operation: Callable[[], list[ManagedAsset]],
        callback: ImportCallback,
        *, cancelled: threading.Event | None = None,
    ) -> str:
        if self._stopping:
            raise AssetImportBusy("Asset library is stopping")
        if self.moving():
            raise AssetImportBusy("Wait for the asset library move to finish")
        if self._thread is not None and self._thread.is_alive():
            raise AssetImportBusy("An asset import is already running")
        self._import_cancel = cancelled if cancelled is not None else threading.Event()
        self._large_confirmed.clear()
        job_id = uuid.uuid4().hex
        generation = self._generation
        self._active_job_id = job_id
        self.import_progress = ImportProgress(0, 0)
        self._callbacks[job_id] = callback

        def worker() -> None:
            assets: list[ManagedAsset] = []
            error: Exception | None = None
            try:
                assets = operation()
            except Exception as exc:
                error = exc
            from ...timer import Timer

            Timer.put((self._finish_import, generation, job_id, assets, error))

        self._thread = threading.Thread(target=worker, name="BASAssetImport", daemon=True)
        self._thread.start()
        return job_id

    def _finish_import(
        self,
        generation: int,
        job_id: str,
        assets: list[ManagedAsset],
        error: Exception | None,
    ) -> None:
        callback = self._callbacks.pop(job_id, None)
        if self._active_job_id == job_id:
            self._active_job_id = ""
            self._thread = None
        if self._stopping or generation != self._generation or callback is None:
            return
        for asset in assets:
            self.model_previews.invalidate(asset)
            if asset.media_type == MediaType.MODEL:
                # Prepared while nothing waits, so the first preview opens without the importer.
                self.preview_prep.request(str(self.store.managed_path(asset)), Priority.BACKGROUND)
        callback(assets, error)

    def shutdown(self) -> None:
        self._import_cancel.set()
        self._stopping = True
        self._generation += 1
        self._active_job_id = ""
        self._callbacks.clear()
        self._thread = None
        self._group_members.clear()
        self._group_errors.clear()
        self.model_previews.shutdown()
        self.preview_prep.shutdown()
