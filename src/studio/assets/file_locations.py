"""One file location contract for managed copies and external references."""
from __future__ import annotations

from pathlib import Path
from collections.abc import Callable
from concurrent.futures import Future
import time
from .models import ManagedAsset


class ExternalStatusProbe:
    """One selected-file probe; redraws retain the last known result."""

    def __init__(self, submit: Callable[[ManagedAsset], Future[str]]) -> None:
        self._submit = submit
        self._identity: tuple[str, str, int, int] | None = None
        self._future: Future[str] | None = None
        self._value = ""
        self._refresh = True
        self._started = 0.0

    def invalidate(self) -> None:
        self._refresh = True

    def status(self, asset: ManagedAsset) -> str:
        identity = (asset.id, asset.external_path, asset.size, asset.source_mtime_ns)
        if identity != self._identity:
            self._identity, self._future, self._value, self._refresh = identity, None, "", True
        if self._refresh:
            if self._future is None or self._future.done():
                self._future = self._submit(asset)
                self._started = time.monotonic()
            self._refresh = False
        if self._future is not None and self._future.done():
            try:
                self._value = self._future.result()
            except OSError:
                self._value = "missing"
            self._future = None
        return self._value or ("checking" if time.monotonic() - self._started >= .25 else "unverified")


def asset_path(root: Path, asset: ManagedAsset) -> Path:
    if asset.storage_mode == "external":
        path = Path(asset.external_path)
        if not asset.external_path or not path.is_absolute():
            raise ValueError("External asset path must be absolute")
        return path
    if not asset.managed_relpath:
        raise ValueError("Managed asset path is empty")
    path = (root / asset.managed_relpath).resolve(strict=False)
    if not path.is_relative_to(root.resolve(strict=False)):
        raise ValueError("Managed path escapes asset root")
    return path


def browse_paths(root: Path, assets: list[ManagedAsset]) -> dict[str, Path]:
    """Every asset's file for display, keyed by asset id.

    Each ``resolve()`` is a filesystem round trip per path component, which
    dominates projecting a large library. Managed copies share a few folders,
    so resolve the root and each folder once and join the file name; only a
    symlinked file itself keeps its link path, which display does not care
    about. File operations still go through ``asset_path``.
    """
    resolved_root = root.resolve(strict=False)
    folders: dict[Path, Path] = {}
    paths: dict[str, Path] = {}
    for asset in assets:
        relpath = Path(asset.managed_relpath)
        if asset.storage_mode == "external" or relpath.name in {"", ".", ".."}:
            paths[asset.id] = asset_path(root, asset)
            continue
        folder = folders.get(relpath.parent)
        if folder is None:
            folder = folders[relpath.parent] = (resolved_root / relpath.parent).resolve(strict=False)
        path = folder / relpath.name
        if not path.is_relative_to(resolved_root):
            raise ValueError("Managed path escapes asset root")
        paths[asset.id] = path
    return paths


def external_status(asset: ManagedAsset) -> str:
    """Probe on an explicit refresh/selection, never once per drawn card."""
    path = Path(asset.external_path)
    try:
        info = path.stat()
        if not path.is_file():
            return "missing"
    except OSError:
        parts = path.parts
        if len(parts) > 2 and parts[1] == "Volumes" and not Path(*parts[:3]).exists():
            return "offline"
        if path.drive and not Path(path.anchor).exists():
            return "offline"
        return "missing"
    return "changed" if (info.st_size, info.st_mtime_ns) != (asset.size, asset.source_mtime_ns) else "available"
