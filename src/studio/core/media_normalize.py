"""Normalize image files before sending them as generation references.

Blender can open a considerably larger set of image formats than the image
generation APIs accept.  This module is the small, dependency-free policy
layer between those two worlds.  Files which already use a universally
accepted format are returned unchanged; formats such as BMP, TIFF and EXR
are converted to a PNG *copy*.  The source file is never written to.

The actual conversion is deliberately lazy.  :class:`ImageProcessor` uses
Blender's OpenImageIO binding for still images.  Pillow decodes GIF frames when
available, with Blender's FFmpeg decoder as a fallback for the first frame.
"""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Final


DIRECT_REFERENCE_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp"}
)
CONVERT_REFERENCE_EXTENSIONS: Final[frozenset[str]] = frozenset(
    {".bmp", ".gif", ".tif", ".tiff", ".tga", ".exr", ".hdr"}
)
SUPPORTED_REFERENCE_EXTENSIONS: Final[frozenset[str]] = (
    DIRECT_REFERENCE_EXTENSIONS | CONVERT_REFERENCE_EXTENSIONS
)


@dataclass(frozen=True)
class ImageReferencePolicy:
    """Capabilities of an image extension for a generation reference."""

    extension: str
    supported: bool
    requires_conversion: bool
    animated: bool = False

    @property
    def output_format(self) -> str | None:
        return "png" if self.requires_conversion else (self.extension.lstrip(".") or None)


@dataclass(frozen=True)
class ImageNormalizationResult:
    """Result of :func:`normalize_image_reference`.

    ``path`` is suitable for upload when ``success`` is true.  For a direct
    format it is the original path; for a converted format it points to a
    cached PNG sibling.  ``error`` is intentionally a short, user-readable
    explanation and does not contain an exception traceback.
    """

    source_path: Path
    path: Path | None
    converted: bool
    frame_index: int | None = None
    error: str = ""

    @property
    def success(self) -> bool:
        return self.path is not None and not self.error


def image_reference_policy(path_or_extension: str | Path) -> ImageReferencePolicy:
    """Return the reference capability for a path or extension.

    Unknown extensions are reported as unsupported instead of being guessed
    as images.  This lets drag/drop surfaces explain the limitation before a
    file reaches the provider request validator.
    """

    raw = str(path_or_extension).strip().lower()
    extension = raw if raw.startswith(".") and "/" not in raw and "\\" not in raw else Path(raw).suffix.lower()
    if extension in DIRECT_REFERENCE_EXTENSIONS:
        return ImageReferencePolicy(extension, True, False)
    if extension in CONVERT_REFERENCE_EXTENSIONS:
        return ImageReferencePolicy(extension, True, True, animated=extension == ".gif")
    return ImageReferencePolicy(extension, False, False)


def is_supported_image_reference(path_or_extension: str | Path) -> bool:
    """Whether a path can be used directly or after PNG normalization."""

    return image_reference_policy(path_or_extension).supported


def _log_warning(message: str) -> None:
    # Keep this module importable by pure-Python tooling while using the
    # project's centralized logger whenever it is available in Blender.
    try:
        from ...logger import logger

        logger.warning(message)
    except Exception:
        pass


def _source_key(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _valid_png(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(8) == b"\x89PNG\r\n\x1a\n"
    except OSError:
        return False


def _convert_with_image_processor(source: Path, target: Path) -> bool:
    try:
        from ...utils.image_processor import ImageProcessor

        if not ImageProcessor.convert_format(str(source), str(target)):
            return False
        # ImageProcessor has a historical copy fallback on decoder errors;
        # reject that output instead of presenting non-PNG bytes as a PNG.
        return _valid_png(target)
    except Exception as exc:
        _log_warning(f"ImageProcessor image normalization failed: {exc}")
        return False


def _convert_with_pillow(source: Path, target: Path, frame_index: int) -> bool:
    try:
        from PIL import Image

        with Image.open(source) as image:
            frame_count = int(getattr(image, "n_frames", 1) or 1)
            if frame_index >= frame_count:
                raise ValueError(f"GIF frame {frame_index} is unavailable")
            if frame_count > 1:
                image.seek(frame_index)
            image.convert("RGBA").save(target, format="PNG")
        return _valid_png(target)
    except Exception as exc:
        _log_warning(f"Pillow image normalization failed: {exc}")
        return False


def normalize_image_reference(
    raw_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    frame_index: int = 0,
) -> ImageNormalizationResult:
    """Return a provider-ready image reference, converting when required.

    Converted files use a content-addressed name under ``output_dir``.  The
    default cache is ``<temp>/InfHeartOS/media-normalized``; callers that need
    file-owned persistence should pass their own directory.  Existing valid
    cache entries are reused, which also avoids repeatedly decoding a video
    board's poster frame.
    """

    source = Path(raw_path).expanduser()
    try:
        source = source.resolve()
    except (OSError, RuntimeError, ValueError):
        return ImageNormalizationResult(Path(raw_path), None, False, error="图像路径无效")

    if not source.is_file():
        return ImageNormalizationResult(source, None, False, error="图像文件不存在")
    policy = image_reference_policy(source)
    if not policy.supported:
        return ImageNormalizationResult(
            source, None, False, error=f"暂不支持 {source.suffix or '未知'} 图像格式"
        )
    if not policy.requires_conversion:
        return ImageNormalizationResult(source, source, False)
    if frame_index < 0:
        return ImageNormalizationResult(source, None, False, error="图像帧号不能为负数")
    return _png_copy(source, output_dir, frame_index if policy.animated else None)


def normalize_png_jpeg_reference(
    raw_path: str | Path,
    output_dir: str | Path | None = None,
) -> ImageNormalizationResult:
    """Like :func:`normalize_image_reference`, but WebP is converted to a PNG copy too.

    For providers that accept only PNG and JPEG (Tripo rejects WebP on some routes).
    """

    normalized = normalize_image_reference(raw_path, output_dir)
    if not normalized.success or normalized.path is None or normalized.path.suffix.lower() != ".webp":
        return normalized
    return _png_copy(normalized.path, output_dir, None)


def _png_copy(
    source: Path,
    output_dir: str | Path | None,
    frame_index: int | None,
) -> ImageNormalizationResult:
    """Convert ``source`` into a content-addressed PNG in the cache; ``frame_index`` is None for still images."""

    frame = frame_index or 0
    try:
        key = _source_key(source)
        cache_dir = (
            Path(output_dir).expanduser()
            if output_dir is not None
            else Path(tempfile.gettempdir()) / "InfHeartOS" / "media-normalized"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = cache_dir / f"{source.stem}-{key}-f{frame}.png"
    except (OSError, RuntimeError, ValueError) as exc:
        return ImageNormalizationResult(source, None, False, error=f"无法创建图像缓存：{exc}")

    if _valid_png(target):
        return ImageNormalizationResult(source, target, True, frame_index)

    if frame_index is None:
        converted = _convert_with_image_processor(source, target) or _convert_with_pillow(source, target, frame)
    else:
        converted = _convert_with_pillow(source, target, frame)
        if not converted and frame == 0:
            converted = _convert_with_image_processor(source, target)
    if not converted:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        return ImageNormalizationResult(
            source,
            None,
            False,
            frame_index,
            error=f"无法将 {source.suffix.lower()} 转换为 PNG，请检查文件是否损坏或安装图像解码支持",
        )
    return ImageNormalizationResult(source, target, True, frame_index)


# ---------------------------------------------------------------------------
# Vision derivatives: what a chat model actually needs to *see*.
#
# Reference images attached to a conversation are re-sent on every tool-loop
# round, either inline or after an upload.  Vision models downsample internally
# anyway (2048 px on the long edge is beyond what current models keep), so a
# bounded derivative saves bandwidth, upload time and vision tokens without a
# visible quality loss.  Screenshots produced by Blender tools are already
# packed by ``agent.tools.blender_scene.runtime``.
VISION_MAX_EDGE: Final[int] = 2048
VISION_MAX_BYTES: Final[int] = 5 * 1024 * 1024
_VISION_MIN_EDGE: Final[int] = 512


def _png_dimensions(header: bytes) -> tuple[int, int] | None:
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        return None
    return int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")


def _gif_dimensions(header: bytes) -> tuple[int, int] | None:
    if len(header) < 10 or header[:6] not in (b"GIF87a", b"GIF89a"):
        return None
    return int.from_bytes(header[6:8], "little"), int.from_bytes(header[8:10], "little")


def _webp_dimensions(header: bytes) -> tuple[int, int] | None:
    if len(header) < 30 or header[:4] != b"RIFF" or header[8:12] != b"WEBP":
        return None
    chunk = header[12:16]
    if chunk == b"VP8X":
        width = int.from_bytes(header[24:27], "little") + 1
        height = int.from_bytes(header[27:30], "little") + 1
        return width, height
    if chunk == b"VP8L" and header[20] == 0x2F:
        bits = int.from_bytes(header[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk == b"VP8 ":
        return int.from_bytes(header[26:28], "little") & 0x3FFF, int.from_bytes(header[28:30], "little") & 0x3FFF
    return None


def _jpeg_dimensions(handle: BinaryIO) -> tuple[int, int] | None:
    handle.seek(0)
    if handle.read(2) != b"\xff\xd8":
        return None
    while True:
        marker = handle.read(2)
        if len(marker) < 2 or marker[0] != 0xFF:
            return None
        code = marker[1]
        if code in {0xD8, 0x01} or 0xD0 <= code <= 0xD7:
            continue
        length_bytes = handle.read(2)
        if len(length_bytes) < 2:
            return None
        length = int.from_bytes(length_bytes, "big")
        if code in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
            segment = handle.read(5)
            if len(segment) < 5:
                return None
            return int.from_bytes(segment[3:5], "big"), int.from_bytes(segment[1:3], "big")
        handle.seek(length - 2, 1)


def image_dimensions(path: str | Path) -> tuple[int, int] | None:
    """Read ``(width, height)`` from PNG/GIF/WebP/JPEG headers without a decoder."""

    try:
        with Path(path).open("rb") as handle:
            header = handle.read(32)
            for probe in (_png_dimensions, _gif_dimensions, _webp_dimensions):
                size = probe(header)
                if size is not None:
                    return size
            return _jpeg_dimensions(handle)
    except (OSError, ValueError):
        return None


def _resize_with_image_processor(source: Path, target: Path, max_edge: int) -> bool:
    try:
        from ...utils.image_processor import ImageProcessor

        return bool(ImageProcessor.resize_by_max_dimension(str(source), str(target), max_edge)) and target.is_file()
    except Exception as exc:
        _log_warning(f"ImageProcessor vision downscale failed: {exc}")
        return False


def _resize_with_pillow(source: Path, target: Path, max_edge: int) -> bool:
    try:
        from PIL import Image

        with Image.open(source) as image:
            image.thumbnail((max_edge, max_edge))
            if target.suffix.lower() in {".jpg", ".jpeg"}:
                image.convert("RGB").save(target, format="JPEG", quality=88)
            else:
                image.save(target)
        return target.is_file()
    except Exception as exc:
        _log_warning(f"Pillow vision downscale failed: {exc}")
        return False


def _within_vision_budget(path: Path, max_edge: int, max_bytes: int) -> bool | None:
    """True/False when measurable; None when the header cannot be read."""

    size = image_dimensions(path)
    if size is None:
        return None
    return max(size) <= max_edge and path.stat().st_size <= max_bytes


def prepare_vision_image(
    raw_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    max_edge: int = VISION_MAX_EDGE,
    max_bytes: int = VISION_MAX_BYTES,
) -> ImageNormalizationResult:
    """Return a bounded copy of an image for a vision model.

    Format normalization happens first (see :func:`normalize_image_reference`).
    Images already within ``max_edge`` / ``max_bytes`` are returned as they
    are.  Larger ones are downscaled into the same content-addressed cache,
    halving the long edge while the file stays above ``max_bytes``.  When no
    resizer is available the normalized image is returned unchanged: sending
    a large image is still better than sending nothing.
    """

    normalized = normalize_image_reference(raw_path, output_dir)
    if not normalized.success or normalized.path is None:
        return normalized
    source = normalized.path
    dimensions = image_dimensions(source)
    if dimensions is None:
        return normalized
    longest = max(dimensions)
    if longest <= max_edge and source.stat().st_size <= max_bytes:
        return normalized
    # Over the edge budget: start at max_edge.  Only over the byte budget:
    # the first useful step is halving the current edge.
    edge = max_edge if longest > max_edge else longest // 2
    if longest <= max_edge and edge < _VISION_MIN_EDGE:
        return normalized  # already small; shrinking further would not help a vision model

    try:
        key = _source_key(source)
        cache_dir = (
            Path(output_dir).expanduser()
            if output_dir is not None
            else Path(tempfile.gettempdir()) / "InfHeartOS" / "media-normalized"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, RuntimeError, ValueError) as exc:
        _log_warning(f"Vision derivative cache unavailable: {exc}")
        return normalized

    current = source
    while True:
        target = cache_dir / f"{source.stem}-{key}-v{edge}{source.suffix.lower()}"
        if not target.is_file():
            if not (_resize_with_image_processor(current, target, edge) or _resize_with_pillow(current, target, edge)):
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    pass
                return normalized
        current = target
        budget = _within_vision_budget(current, max_edge, max_bytes)
        if budget is None or budget or edge // 2 < _VISION_MIN_EDGE:
            return ImageNormalizationResult(
                normalized.source_path, current, True, normalized.frame_index
            )
        edge //= 2


__all__ = [
    "DIRECT_REFERENCE_EXTENSIONS",
    "CONVERT_REFERENCE_EXTENSIONS",
    "SUPPORTED_REFERENCE_EXTENSIONS",
    "VISION_MAX_BYTES",
    "VISION_MAX_EDGE",
    "ImageReferencePolicy",
    "ImageNormalizationResult",
    "image_dimensions",
    "image_reference_policy",
    "is_supported_image_reference",
    "normalize_image_reference",
    "normalize_png_jpeg_reference",
    "prepare_vision_image",
]
