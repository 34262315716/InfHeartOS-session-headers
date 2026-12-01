"""Storage and thumbnail preparation for user supplied welcome-page media.

The welcome page owns the presentation of a media result; this module owns
the file boundary.  Imports are copied into Blender's application data
directory using content-addressed names, so replacing a welcome visual never
modifies (or deletes) the user's original file.  Video still extraction uses
the bundled :class:`FFmpegDecoder` and writes a small, decoder-independent
RGBA PNG that can be shown while the video is paused or unavailable.

The public functions are deliberately usable from both Blender's main thread
and a worker thread:

``import_welcome_media``
    Synchronous file operation.  It never touches ``bpy`` and is safe to call
    from a worker when the caller needs deterministic completion.
``import_welcome_media_async``
    Returns a :class:`WelcomeMediaTask`; decoding and copying happen on the
    module executor.  A callback, when supplied, runs on that worker thread,
    so callers that update Blender UI should marshal the result back to their
    main-thread action queue.
``WelcomeMediaStore``
    Optional owner-scoped executor for applications that need explicit
    shutdown during addon unload.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import hashlib
import os
import shutil
import struct
import tempfile
import threading
import time
from typing import Callable, Literal, Protocol, TypeVar
import zlib

try:  # Keep the module importable by pure-Python tooling and AST tests.
    from ..assets.paths import app_data_dir
except ImportError:  # pragma: no cover - direct source loading only
    from src.studio.assets.paths import app_data_dir


IMAGE_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".tga", ".exr", ".hdr",
})
VIDEO_EXTENSIONS = frozenset({
    ".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v", ".wmv", ".flv", ".ogv",
})

MediaKind = Literal["image", "video", "unknown"]
MediaStatus = Literal["ready", "thumbnail_failed", "error"]


@dataclass(frozen=True)
class WelcomeMediaResult:
    """Outcome of an import, including a usable partial result on failure.

    ``media_path`` is retained when a video thumbnail cannot be decoded.  The
    caller can then keep the current welcome image and offer retry without
    losing the copied video.  ``usable`` is true only when the static display
    path is available (the media itself for images, or a generated thumbnail
    for videos).
    """

    success: bool
    status: MediaStatus
    media_kind: MediaKind
    source_path: Path
    media_path: Path | None = None
    thumbnail_path: Path | None = None
    error: str = ""
    thumbnail_timestamp: float | None = None
    used_first_frame: bool = False

    @property
    def usable(self) -> bool:
        return self.media_path is not None and (
            self.media_kind == "image" or self.thumbnail_path is not None
        )

    @property
    def display_path(self) -> Path | None:
        """Path that is safe to use for the static welcome-page surface."""

        return self.media_path if self.media_kind == "image" else self.thumbnail_path


# Short name used by settings integrations.  Keeping it as an alias avoids a
# second result type that could drift from the full import status contract.
MediaImportResult = WelcomeMediaResult


@dataclass(frozen=True)
class ThumbnailResult:
    """Result from :func:`capture_video_thumbnail`."""

    success: bool
    path: Path | None
    timestamp: float | None = None
    used_first_frame: bool = False
    error: str = ""


class _Decoder(Protocol):
    eof: bool

    def open(self, file_path: str, *args, **kwargs): ...
    def decode_next_frame(self): ...
    def seek(self, time_seconds: float, *args, **kwargs): ...
    def close(self): ...


_ResultT = TypeVar("_ResultT")
_EXECUTOR: ThreadPoolExecutor | None = None
_EXECUTOR_LOCK = threading.Lock()


def welcome_media_dir(base_dir: str | Path | None = None) -> Path:
    """Return the stable directory used for custom welcome media.

    The default is ``<Blender app data>/welcome/media``.  ``base_dir`` exists
    for tests and for embedders that already resolved their app-data root.
    Directory creation is intentionally separate so a read-only settings page
    does not create files merely by inspecting the path.
    """

    root = Path(base_dir).expanduser() if base_dir is not None else Path(app_data_dir())
    return root / "welcome" / "media"


def ensure_welcome_media_dir(base_dir: str | Path | None = None) -> Path:
    directory = welcome_media_dir(base_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _normalise_source(raw_path: str | Path) -> Path:
    source = Path(raw_path).expanduser()
    try:
        return source.resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return source.absolute()


def _media_kind(path: Path) -> MediaKind:
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    return "unknown"


def _copy_content_addressed(source: Path, directory: Path) -> tuple[Path, str]:
    """Copy ``source`` atomically and return ``(destination, digest)``.

    The temporary file is created under the destination directory so an
    interrupted copy cannot leave a path that looks complete.  Existing
    digest-identical files are reused; no destination containing another
    user's media is overwritten.
    """

    digest = hashlib.sha256()
    suffix = source.suffix.lower() or ".bin"
    directory.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        fd, temporary_name = tempfile.mkstemp(prefix=".welcome-media-", suffix=".part", dir=directory)
        os.close(fd)
        temporary = Path(temporary_name)
        with source.open("rb") as src, temporary.open("wb") as dst:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(block)
                dst.write(block)
            dst.flush()
            os.fsync(dst.fileno())
        key = digest.hexdigest()
        target = directory / f"media-{key}{suffix}"
        if not target.exists():
            try:
                os.replace(temporary, target)
            except FileExistsError:
                # Another import of the same digest won the race.  Reuse it.
                temporary.unlink(missing_ok=True)
        else:
            temporary.unlink(missing_ok=True)
        return target, key
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def _write_rgba_png(path: Path, data) -> None:
    """Write a dependency-light, valid RGBA PNG from a video frame array."""

    try:
        import numpy as np

        pixels = np.asarray(data)
        if pixels.ndim != 3 or pixels.shape[0] <= 0 or pixels.shape[1] <= 0:
            raise ValueError("视频帧没有有效尺寸")
        if pixels.dtype.kind == "f":
            # FFmpegDecoder's ``data`` is uint8; accept normalized f32 in
            # injected/test decoders without silently producing black output.
            if float(np.nanmax(pixels)) <= 1.0:
                pixels = np.clip(pixels * 255.0, 0, 255).astype(np.uint8)
            else:
                pixels = np.clip(pixels, 0, 255).astype(np.uint8)
        else:
            pixels = np.asarray(pixels, dtype=np.uint8)
        channels = pixels.shape[2]
        if channels == 1:
            pixels = np.repeat(pixels, 4, axis=2)
            pixels[:, :, 3] = 255
        elif channels == 3:
            alpha = np.full((*pixels.shape[:2], 1), 255, dtype=np.uint8)
            pixels = np.concatenate((pixels, alpha), axis=2)
        elif channels != 4:
            raise ValueError("视频帧通道数无效")
        pixels = np.ascontiguousarray(pixels)
    except ImportError as exc:  # pragma: no cover - Blender ships numpy
        raise RuntimeError("生成视频缩略图需要 numpy") from exc

    height, width = pixels.shape[:2]
    compressor = zlib.compressobj(level=6)
    body = b"".join(compressor.compress(b"\0" + row.tobytes()) for row in pixels)
    body += compressor.flush()
    content = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + _png_chunk(b"sRGB", b"\0")
        + _png_chunk(b"IDAT", body)
        + _png_chunk(b"IEND", b"")
    )
    temporary = path.with_name(f".{path.name}.part")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def _decoder_type():
    from ..video_decoder import FFmpegDecoder

    return FFmpegDecoder


def _decode_one(decoder: _Decoder, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = decoder.decode_next_frame()
        if frame is not None:
            return frame
        if getattr(decoder, "eof", False):
            return None
        time.sleep(0.01)
    return None


def _seek(decoder: _Decoder, timestamp: float) -> None:
    try:
        decoder.seek(timestamp, discard_preroll=True)
    except TypeError:  # Lightweight test decoders and older integrations.
        decoder.seek(timestamp)


def capture_video_thumbnail(
    video_path: str | Path,
    output_path: str | Path | float | int | None = None,
    *,
    timestamp: float = 1.0,
    decoder_factory: Callable[..., _Decoder] | None = None,
    max_dimension: int = 1280,
) -> ThumbnailResult | Path | None:
    """Capture a video still, preferring ``timestamp`` and falling back to frame 0.

    A decoder is opened and closed inside this function, making it safe for
    worker use.  ``output_path`` is written atomically only after a frame is
    ready.  The output directory must be owned by the caller (the importer
    creates it before calling this function).
    """

    compact_path_request = isinstance(output_path, (float, int))
    source = _normalise_source(video_path)
    # Settings code commonly asks for ``capture_video_thumbnail(path, 1.0)``
    # and expects a stable app-data path.  Preserve the explicit output-path
    # form for importers while accepting that compact form as well.
    if isinstance(output_path, (float, int)):
        timestamp = float(output_path)
        output_path = None
    if output_path is None:
        try:
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            target = welcome_media_dir() / f"thumbnail-{digest}.png"
        except OSError:
            target = welcome_media_dir() / f"thumbnail-{source.stem}.png"
    else:
        target = Path(output_path).expanduser()
    if not source.is_file():
        result = ThumbnailResult(False, None, error="视频文件不存在")
        return result.path if compact_path_request else result
    decoder: _Decoder | None = None
    try:
        factory = decoder_factory or _decoder_type()
        decoder = factory(queue_size=2, compute_float=False)
        info = decoder.open(str(source), max_dimension=max_dimension)
        duration = float(getattr(info, "duration", 0.0) or 0.0)
        preferred = max(0.0, float(timestamp))
        # A one-second request on a shorter clip is guaranteed to miss; use
        # the first frame immediately in that case.
        if duration and duration < preferred:
            preferred = 0.0
        frame = None
        used_first = False
        if preferred > 0.0:
            _seek(decoder, preferred)
            frame = _decode_one(decoder)
        if frame is None:
            used_first = True
            _seek(decoder, 0.0)
            frame = _decode_one(decoder)
        if frame is None:
            error = getattr(decoder, "error", "") or "视频没有可用画面"
            result = ThumbnailResult(False, None, error=str(error))
            return result.path if compact_path_request else result
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_rgba_png(target, frame.data)
        result = ThumbnailResult(
            True,
            target,
            timestamp=float(getattr(frame, "pts", preferred) or 0.0),
            used_first_frame=used_first,
        )
        return result.path if compact_path_request else result
    except Exception as exc:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        result = ThumbnailResult(False, None, error=str(exc))
        return result.path if compact_path_request else result
    finally:
        if decoder is not None:
            try:
                decoder.close()
            except Exception:
                pass


def capture_video_thumbnail_result(
    video_path: str | Path,
    output_path: str | Path | None = None,
    *,
    timestamp: float = 1.0,
    decoder_factory: Callable[..., _Decoder] | None = None,
    max_dimension: int = 1280,
) -> ThumbnailResult:
    """Always return :class:`ThumbnailResult`, including on compact calls."""

    result = capture_video_thumbnail(
        video_path,
        output_path,
        timestamp=timestamp,
        decoder_factory=decoder_factory,
        max_dimension=max_dimension,
    )
    if isinstance(result, ThumbnailResult):
        return result
    return ThumbnailResult(result is not None, result)


def import_welcome_media(
    source_path: str | Path,
    *,
    base_dir: str | Path | None = None,
    thumbnail_timestamp: float = 1.0,
    force_thumbnail: bool = False,
    decoder_factory: Callable[..., _Decoder] | None = None,
) -> WelcomeMediaResult:
    """Copy an image/video into app data and prepare its static display path."""

    source = _normalise_source(source_path)
    kind = _media_kind(source)
    if not source.is_file():
        return WelcomeMediaResult(False, "error", kind, source, error="文件不存在")
    if kind == "unknown":
        return WelcomeMediaResult(False, "error", kind, source, error="不支持的欢迎页媒体格式")

    directory = ensure_welcome_media_dir(base_dir)
    try:
        media_path, digest = _copy_content_addressed(source, directory)
    except Exception as exc:
        return WelcomeMediaResult(False, "error", kind, source, error=f"复制欢迎页媒体失败：{exc}")

    if kind == "image":
        return WelcomeMediaResult(True, "ready", kind, source, media_path=media_path, thumbnail_path=media_path)

    thumb = directory / f"thumbnail-{digest}.png"
    # Reusing an existing valid thumbnail makes repeated settings visits cheap.
    if not force_thumbnail and thumb.is_file() and thumb.stat().st_size > 32:
        return WelcomeMediaResult(True, "ready", kind, source, media_path=media_path,
                                  thumbnail_path=thumb, thumbnail_timestamp=thumbnail_timestamp)
    captured = capture_video_thumbnail(media_path, thumb, timestamp=thumbnail_timestamp,
                                       decoder_factory=decoder_factory)
    if captured.success:
        return WelcomeMediaResult(True, "ready", kind, source, media_path=media_path,
                                  thumbnail_path=captured.path, thumbnail_timestamp=captured.timestamp,
                                  used_first_frame=captured.used_first_frame)
    # Preserve the copied video for retry, while clearly reporting that the
    # static path is unavailable to the welcome-page renderer.
    return WelcomeMediaResult(False, "thumbnail_failed", kind, source, media_path=media_path,
                              error=captured.error or "无法生成视频缩略图",
                              thumbnail_timestamp=captured.timestamp,
                              used_first_frame=captured.used_first_frame)


def import_image(
    source_path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> MediaImportResult:
    """Import an image for settings UIs that expose separate image/video actions."""

    result = import_welcome_media(source_path, base_dir=base_dir)
    if result.media_kind == "image":
        return result
    return WelcomeMediaResult(False, "error", result.media_kind, result.source_path,
                              error=result.error or "所选文件不是图像")


def import_video(
    source_path: str | Path,
    *,
    base_dir: str | Path | None = None,
    thumbnail_time: float = 1.0,
    force_thumbnail: bool = False,
    decoder_factory: Callable[..., _Decoder] | None = None,
) -> MediaImportResult:
    """Import a video and capture its static poster frame."""

    result = import_welcome_media(source_path, base_dir=base_dir,
                                  thumbnail_timestamp=thumbnail_time,
                                  force_thumbnail=force_thumbnail,
                                  decoder_factory=decoder_factory)
    if result.media_kind == "video":
        return result
    return WelcomeMediaResult(False, "error", result.media_kind, result.source_path,
                              error=result.error or "所选文件不是视频")


class WelcomeMediaTask:
    """Future wrapper returned by :func:`import_welcome_media_async`."""

    def __init__(self, future: Future[WelcomeMediaResult]):
        self.future = future

    def cancel(self) -> bool:
        return self.future.cancel()

    def cancelled(self) -> bool:
        return self.future.cancelled()

    def done(self) -> bool:
        return self.future.done()

    def result(self, timeout: float | None = None) -> WelcomeMediaResult:
        return self.future.result(timeout=timeout)

    def add_done_callback(self, callback: Callable[[Future[WelcomeMediaResult]], object]):
        self.future.add_done_callback(callback)
        return self


def _default_executor() -> ThreadPoolExecutor:
    global _EXECUTOR
    with _EXECUTOR_LOCK:
        if _EXECUTOR is None:
            _EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="WelcomeMedia")
        return _EXECUTOR


def import_welcome_media_async(
    source_path: str | Path,
    *,
    base_dir: str | Path | None = None,
    thumbnail_timestamp: float = 1.0,
    force_thumbnail: bool = False,
    decoder_factory: Callable[..., _Decoder] | None = None,
    callback: Callable[[WelcomeMediaResult], object] | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> WelcomeMediaTask:
    """Schedule a non-blocking import; callback runs on the worker thread."""

    future = (executor or _default_executor()).submit(
        import_welcome_media,
        source_path,
        base_dir=base_dir,
        thumbnail_timestamp=thumbnail_timestamp,
        force_thumbnail=force_thumbnail,
        decoder_factory=decoder_factory,
    )
    if callback is not None:
        def _completed(done: Future[WelcomeMediaResult]) -> None:
            try:
                callback(done.result())
            except Exception:
                # A UI callback must not turn an already completed import into
                # an unobserved Future exception.
                pass

        future.add_done_callback(_completed)
    return WelcomeMediaTask(future)


class WelcomeMediaStore:
    """Owner-scoped media store with explicit worker shutdown."""

    def __init__(self, base_dir: str | Path | None = None, *, max_workers: int = 2):
        self.base_dir = base_dir
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="WelcomeMedia")
        self._closed = False
        self._lock = threading.Lock()

    @property
    def directory(self) -> Path:
        return welcome_media_dir(self.base_dir)

    def import_media(self, source_path: str | Path, **kwargs) -> WelcomeMediaResult:
        return import_welcome_media(source_path, base_dir=self.base_dir, **kwargs)

    def import_media_async(self, source_path: str | Path, **kwargs) -> WelcomeMediaTask:
        with self._lock:
            if self._closed:
                raise RuntimeError("欢迎页媒体存储已关闭")
            kwargs.setdefault("base_dir", self.base_dir)
            kwargs["executor"] = self._executor
            return import_welcome_media_async(source_path, **kwargs)

    def close(self, *, wait: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._executor.shutdown(wait=wait, cancel_futures=True)


def shutdown_welcome_media_workers(*, wait: bool = False) -> None:
    """Stop the process-wide worker used by :func:`import_welcome_media_async`."""

    global _EXECUTOR
    with _EXECUTOR_LOCK:
        executor, _EXECUTOR = _EXECUTOR, None
    if executor is not None:
        executor.shutdown(wait=wait, cancel_futures=True)


# Names used by host integrations that prefer an imperative verb.
prepare_welcome_media = import_welcome_media
prepare_welcome_media_async = import_welcome_media_async


__all__ = [
    "IMAGE_EXTENSIONS", "VIDEO_EXTENSIONS", "MediaImportResult", "ThumbnailResult", "WelcomeMediaResult",
    "WelcomeMediaStore", "WelcomeMediaTask", "capture_video_thumbnail", "capture_video_thumbnail_result",
    "ensure_welcome_media_dir", "import_image", "import_video", "import_welcome_media", "import_welcome_media_async",
    "prepare_welcome_media", "prepare_welcome_media_async", "shutdown_welcome_media_workers",
    "welcome_media_dir",
]
