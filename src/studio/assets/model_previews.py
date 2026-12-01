"""Persistent model and point cloud covers; drawing requests work but never performs renders.

Point clouds (splats) take the same cache: their automatic cover is the point
cloud preview's opening view (``gui/splat_render.render_splat_cover``), cheap
enough to render whatever the preview quality, and their custom cover is the
view set from the preview, as for models.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import os
import hashlib
from pathlib import Path
import re
import shutil
from threading import current_thread, main_thread
from typing import TYPE_CHECKING
import uuid

from ..core.asset_list import MediaType
from .models import ManagedAsset

if TYPE_CHECKING:
    import bpy
    from ..panels.app import AIStudio
    from .store import AssetLibraryStore


MODEL_PREVIEW_VERSION = 2
_COVER_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
# The media that get covers here.
_COVERED = frozenset({MediaType.MODEL, MediaType.SPLAT})
ModelPreviewRenderer = Callable[["bpy.types.Context", str, str], None]
# Hands a cover to a background process: context, model, output, completion. False keeps it in-session.
BackgroundRenderer = Callable[["bpy.types.Context", str, str, Callable[[bool, str], None]], bool]


def custom_model_cover(root: Path, asset_id: str) -> Path:
    """Authored cover is durable artwork, independent of derived preview caches."""
    return root / "artwork" / "model_covers" / (hashlib.sha256(asset_id.encode()).hexdigest() + ".png")


def model_preview_directory(root: Path, sha256: str) -> Path:
    if re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
        raise ValueError("Invalid model asset checksum")
    return root / "cache" / "model_previews" / f"v{MODEL_PREVIEW_VERSION}" / sha256


def existing_model_preview(root: Path, sha256: str) -> str:
    directory = model_preview_directory(root, sha256)
    for suffix in _COVER_SUFFIXES:
        candidate = directory / ("cover" + suffix)
        if candidate.is_file() and candidate.stat().st_size:
            return str(candidate)
    return ""


def preserve_model_preview(root: Path, asset: ManagedAsset, source_path: str) -> str:
    """Copy supplied covers before the importer releases temporary originals.

    Covers are optional: a failed copy must not invalidate a saved model. The
    content-addressed cache is independent of task/history records and the
    asset manifest, so reopening the library does not need a schema migration.
    """
    if asset.media_type != MediaType.MODEL or not source_path:
        return ""
    temporary: Path | None = None
    try:
        previous = existing_model_preview(root, asset.cache_key)
        if previous:
            return previous
        source = Path(source_path)
        if source.suffix.lower() not in _COVER_SUFFIXES or not source.is_file() or not source.stat().st_size:
            return ""
        directory = model_preview_directory(root, asset.cache_key)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / ("cover" + source.suffix.lower())
        temporary = directory / (uuid.uuid4().hex + ".part")
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
        return str(target)
    except (OSError, ValueError):
        return ""
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


@dataclass
class _PreviewEntry:
    path: str = ""
    status: str = "missing"
    error: str = ""
    revision: int = 0
    disk_checked: bool = False


class ModelPreviewCache:
    """One cover per model hash, with at most one render per Studio TIMER."""

    def __init__(
        self, store: AssetLibraryStore, renderer: ModelPreviewRenderer,
        on_ready: Callable[[str], None] | None = None, background: BackgroundRenderer | None = None,
        splat_renderer: ModelPreviewRenderer | None = None,
    ) -> None:
        self.store = store
        self._renderer = renderer
        self._background = background
        self._splat_renderer = splat_renderer
        self._on_ready = on_ready
        self._entries: dict[str, _PreviewEntry] = {}
        self._pending: deque[tuple[str, str, AIStudio, int, bool, MediaType]] = deque()
        self._scheduled = False
        self._scheduled_app: AIStudio | None = None
        self._schedule_revision = 0
        self._stopping = False
        self.allow_automatic = True
        self.cover_only_owners: set[int] = set()

    def path(self, asset: ManagedAsset) -> str:
        if asset.media_type not in _COVERED:
            return ""
        entry = self._entries.get(asset.cache_key)
        return entry.path if entry is not None else ""

    def status(self, asset: ManagedAsset) -> str:
        entry = self._entries.get(asset.cache_key)
        return entry.status if entry is not None else "missing"

    def error(self, asset: ManagedAsset) -> str:
        entry = self._entries.get(asset.cache_key)
        return entry.error if entry is not None else ""

    def invalidate(self, asset: ManagedAsset) -> None:
        """Recheck a newly imported cover without rerendering an existing one."""
        entry = self._entries.get(asset.cache_key)
        if entry is not None:
            entry.revision += 1
            entry.path, entry.status, entry.error = "", "missing", ""
            entry.disk_checked = False

    def set_custom_cover(self, asset: ManagedAsset, source: Path) -> str:
        if self.store.load().read_only:
            raise RuntimeError("Asset library is read-only")
        target = custom_model_cover(self.store.root, asset.id)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(uuid.uuid4().hex + ".part")
        try:
            shutil.copyfile(source, temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        self.invalidate(asset)
        entry = self._entries.setdefault(asset.cache_key, _PreviewEntry())
        entry.path, entry.status, entry.disk_checked = str(target), "ready", True
        if self._on_ready is not None:
            self._on_ready(str(target))
        return str(target)

    def restore_automatic_cover(self, asset: ManagedAsset, app: AIStudio) -> None:
        if self.store.load().read_only:
            raise RuntimeError("Asset library is read-only")
        path = custom_model_cover(self.store.root, asset.id)
        path.unlink(missing_ok=True)
        if self._on_ready is not None:
            self._on_ready(str(path))
        self.invalidate(asset)
        self.request(asset, app)

    def request(self, asset: ManagedAsset, app: AIStudio, *, force: bool = False) -> str:
        splat = asset.media_type == MediaType.SPLAT
        if asset.media_type not in _COVERED or self._stopping or splat and self._splat_renderer is None:
            return ""
        if self._scheduled_app is not None and (self._scheduled_app.should_exit() or self._scheduled_app.is_closed()):
            self._scheduled = False
            self._scheduled_app = None
            self._schedule_revision += 1
            self._schedule_next()
        entry = self._entries.get(asset.cache_key)
        if entry is None:
            entry = self._entries[asset.cache_key] = _PreviewEntry()
        if not entry.disk_checked or force:
            custom = custom_model_cover(self.store.root, asset.id)
            if custom.is_file():
                entry.path, entry.status, entry.disk_checked = str(custom), "ready", True
                return entry.path
        if entry.status == "pending":
            return entry.path
        if not force and entry.status in {"ready", "failed"}:
            return entry.path
        try:
            if not force or asset.hidden:
                if not entry.disk_checked or force:
                    entry.path = existing_model_preview(self.store.root, asset.cache_key)
                    entry.disk_checked = True
                if entry.path:
                    entry.status = "ready"
                    return entry.path
                if asset.hidden:
                    return ""
            # A point cloud's cover is cheap and is what its Low preview shows, so it never waits.
            if not force and not splat and (not self.allow_automatic or self.cover_only_owners):
                return entry.path
            model_path = str(self.store.managed_path(asset))
            model_preview_directory(self.store.root, asset.cache_key)
        except (OSError, ValueError) as exc:
            entry.status, entry.error = "failed", str(exc)
            return entry.path
        entry.status, entry.error = "pending", ""
        entry.revision += 1
        self._pending.append((asset.cache_key, model_path, app, entry.revision, force, asset.media_type))
        self._schedule_next()
        return entry.path

    def _schedule_next(self) -> None:
        if self._scheduled or self._stopping or not self._pending:
            return
        while self._pending and (self._pending[0][2].should_exit() or self._pending[0][2].is_closed()):
            key, _source, _app, revision, _force, _media = self._pending.popleft()
            if self._entries[key].revision == revision:
                self._entries[key].status = "missing"
        if not self._pending:
            return
        self._scheduled = True
        self._scheduled_app = self._pending[0][2]
        self._schedule_revision += 1
        revision = self._schedule_revision

        def render(context: bpy.types.Context) -> None:
            self._render_next(context, revision)

        self._scheduled_app.schedule_action(render)

    def _render_next(self, context: bpy.types.Context, schedule_revision: int) -> None:
        if schedule_revision != self._schedule_revision:
            return
        self._scheduled = False
        self._scheduled_app = None
        if self._stopping or not self._pending:
            return
        key, source, app, revision, force, media = self._pending.popleft()
        splat = media == MediaType.SPLAT
        entry = self._entries[key]
        temporary: Path | None = None
        try:
            if entry.revision != revision:
                return
            if app.should_exit() or app.is_closed() or (
                    not force and not splat and (not self.allow_automatic or self.cover_only_owners)):
                entry.status = "missing"
                return
            if current_thread() is not main_thread():
                raise RuntimeError("Model previews must render on Blender's main thread")
            if not force:
                # Import copying can finish while this job waits for a TIMER.
                entry.path = existing_model_preview(self.store.root, key)
                if entry.path:
                    entry.status = "ready"
                    return
            directory = model_preview_directory(self.store.root, key)
            directory.mkdir(parents=True, exist_ok=True)
            temporary = directory / (uuid.uuid4().hex + ".png")
            output = temporary
            if not splat and self._background is not None and self._background(
                    context, source, str(output), lambda ok, error: self._finish_cover(key, revision, output, ok, error)):
                # The background process owns the file now; the entry stays pending.
                temporary = None
                return
            (self._splat_renderer if splat else self._renderer)(context, source, str(temporary))
            self._publish(key, entry, temporary)
        except Exception as exc:
            entry.status, entry.error = "failed", str(exc)
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
            self._schedule_next()

    def _finish_cover(self, key: str, revision: int, temporary: Path, ok: bool, error: str) -> None:
        """Main thread: a background cover finished."""
        entry = self._entries.get(key)
        try:
            if entry is None or entry.revision != revision or self._stopping:
                return
            if not ok:
                entry.status, entry.error = "failed", error or "Model preview did not produce an image"
                return
            self._publish(key, entry, temporary)
        except Exception as exc:
            entry.status, entry.error = "failed", str(exc)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def _publish(self, key: str, entry: _PreviewEntry, temporary: Path) -> None:
        if not temporary.is_file() or not temporary.stat().st_size:
            raise RuntimeError("Model preview did not produce an image")
        target = model_preview_directory(self.store.root, key) / "cover.png"
        os.replace(temporary, target)
        entry.path, entry.status = str(target), "ready"
        if self._on_ready is not None:
            self._on_ready(entry.path)

    def shutdown(self) -> None:
        self._stopping = True
        self._pending.clear()
        self._entries.clear()
