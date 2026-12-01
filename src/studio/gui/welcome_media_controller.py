"""Application bridge for asynchronous welcome-page media imports."""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Callable

from .welcome_media import WelcomeMediaResult, WelcomeMediaStore


class WelcomeMediaController:
    """Own the worker that prepares user supplied welcome media.

    The media module deliberately has no Blender UI dependency.  This bridge
    keeps that boundary intact and forwards completed results to the app so the
    caller can marshal preference updates back to Blender's main thread.
    """

    def __init__(self, on_result: Callable[[WelcomeMediaResult], object] | None = None):
        self._on_result = on_result
        self._store = WelcomeMediaStore()
        self._closed = False
        self._revision = 0
        self._lock = Lock()

    def _completed(self, revision: int, result: WelcomeMediaResult) -> None:
        callback = self._on_result
        with self._lock:
            if callback is None or self._closed or revision != self._revision:
                return
            # Keep the revision check and callback handoff together. This
            # prevents a reset/selection on the main thread from racing the
            # worker between the check and scheduling its UI action.
            callback(result)

    def _next_revision(self) -> int:
        with self._lock:
            self._revision += 1
            return self._revision

    def set_custom_media(self, media_kind: str, path: str) -> dict[str, object]:
        """Start importing a selected image/video without blocking the UI."""

        if self._closed:
            raise RuntimeError("欢迎页媒体服务已关闭")
        kind = str(media_kind).strip().lower()
        if kind not in {"image", "video"}:
            raise ValueError(f"Unsupported welcome media kind: {media_kind!r}")
        source = str(Path(path).expanduser())
        revision = self._next_revision()
        self._store.import_media_async(
            source,
            callback=lambda result: self._completed(revision, result),
        )
        return {"pending": True, "media_kind": kind, "source_path": source}

    def capture_thumbnail_from_video(self, path: str, *, timestamp: float = 1.0) -> dict[str, object]:
        """Prepare/rebuild a video poster frame in the background."""

        if self._closed:
            raise RuntimeError("欢迎页媒体服务已关闭")
        source = str(Path(path).expanduser())
        revision = self._next_revision()
        self._store.import_media_async(
            source,
            thumbnail_timestamp=max(0.0, float(timestamp)),
            force_thumbnail=True,
            callback=lambda result: self._completed(revision, result),
        )
        return {"pending": True, "source_path": source}

    def reset_custom_media(self) -> None:
        """Reset preferences without deleting user-owned media cache files."""
        self._next_revision()

    def shutdown(self, *, wait: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._revision += 1
        self._store.close(wait=wait)


__all__ = ["WelcomeMediaController"]
