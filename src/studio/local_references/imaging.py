"""Immutable crop and annotated context capture, outside viewport draw paths.

Blender's bundled OpenImageIO is the default backend; Pillow is an optional
fallback for ordinary Python tools.  Output names are unique and source files
are never overwritten.  Callers own the durable output directory and lifecycle.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import threading
from uuid import uuid4

import numpy as np

try:
    import OpenImageIO as oiio
except ImportError:
    oiio = None
try:
    from PIL import Image, ImageOps
except ImportError:
    Image = ImageOps = None

from .models import Point, Rect, normalize_point, normalize_rect, point_crop_rect


MAX_SOURCE_PIXELS = 64_000_000
MAX_SOURCE_BYTES = 512 * 1024 * 1024
MAX_CONTEXT_EDGE = 1600
MAX_CROP_EDGE = 1024
MAX_DECODED_CACHE_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class SourcePixels:
    """An immutable, oriented RGBA capture; safe to share between workers."""
    path: str
    source_revision: str
    pixels: np.ndarray


class SourcePixelCache:
    """Byte bounded, single-flight image decoding without owning output files."""
    def __init__(self, max_bytes: int = MAX_DECODED_CACHE_BYTES) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self._items: OrderedDict[tuple[str, str, int], SourcePixels] = OrderedDict()
        self._loading: dict[tuple[str, str, int], threading.Event] = {}
        self._lock = threading.Lock()
        self._bytes = 0
        self._epoch = 0

    def clear(self) -> None:
        with self._lock:
            self._epoch += 1
            self._items.clear()
            self._bytes = 0

    @property
    def byte_size(self) -> int:
        with self._lock:
            return self._bytes

    def _key(self, source_path: str, expected_revision: str) -> tuple[Path, str]:
        source = Path(source_path).resolve()
        if not source.is_file():
            raise ValueError("The local reference source is unavailable.")
        if source.stat().st_size > MAX_SOURCE_BYTES:
            raise ValueError("The local reference source image is too large.")
        revision = source_file_revision(source)
        if expected_revision and expected_revision != revision:
            raise ValueError("The source image changed while the reference was captured.")
        return source, revision

    def peek(self, source_path: str, *, expected_revision: str = "") -> SourcePixels | None:
        source, revision = self._key(source_path, expected_revision)
        with self._lock:
            key = (str(source), revision, 0)
            result = self._items.get(key)
            if result is not None:
                self._items.move_to_end(key)
            return result

    def load(self, source_path: str, *, expected_revision: str = "") -> SourcePixels:
        source, revision = self._key(source_path, expected_revision)
        key = (str(source), revision, 0)
        while True:
            with self._lock:
                result = self._items.get(key)
                if result is not None:
                    self._items.move_to_end(key)
                    return result
                pending = self._loading.get(key)
                if pending is None:
                    pending = threading.Event()
                    self._loading[key] = pending
                    epoch = self._epoch
                    break
            pending.wait()
            # Another caller may have failed or the source may have changed.
            self._key(str(source), revision)
        try:
            pixels = _read_image(source)
            if revision != source_file_revision(source):
                raise ValueError("The source image changed while the reference was captured.")
            # A bytes-backed array cannot be made writable by a consumer.
            immutable = np.frombuffer(pixels.tobytes(), dtype=np.uint8).reshape(pixels.shape)
            result = SourcePixels(str(source), revision, immutable)
            self._remember(key, result, epoch)
            return result
        finally:
            with self._lock:
                self._loading.pop(key, None)
                pending.set()

    def _remember(self, key: tuple[str, str, int], result: SourcePixels, epoch: int) -> None:
        with self._lock:
            if epoch != self._epoch or result.pixels.nbytes > self.max_bytes:
                return
            for old in tuple(self._items):
                if old[0] == key[0] and old[1] != key[1]:
                    self._bytes -= self._items.pop(old).pixels.nbytes
            while self._items and self._bytes + result.pixels.nbytes > self.max_bytes:
                _, removed = self._items.popitem(last=False)
                self._bytes -= removed.pixels.nbytes
            self._items[key] = result
            self._bytes += result.pixels.nbytes

    def scaled(self, capture: SourcePixels, max_edge: int) -> np.ndarray:
        """Reuse an immutable pick surface under the same total memory budget."""
        if max_edge < 1:
            raise ValueError("The image preview dimensions are invalid.")
        if max(capture.pixels.shape[:2]) <= max_edge:
            return capture.pixels
        key = (capture.path, capture.source_revision, max_edge)
        while True:
            with self._lock:
                result = self._items.get(key)
                if result is not None:
                    self._items.move_to_end(key)
                    return result.pixels
                pending = self._loading.get(key)
                if pending is None:
                    pending = threading.Event()
                    self._loading[key] = pending
                    epoch = self._epoch
                    break
            pending.wait()
        try:
            pixels = _resize(capture.pixels, max_edge)
            immutable = np.frombuffer(pixels.tobytes(), dtype=np.uint8).reshape(pixels.shape)
            result = SourcePixels(capture.path, capture.source_revision, immutable)
            self._remember(key, result, epoch)
            return immutable
        finally:
            with self._lock:
                self._loading.pop(key, None)
                pending.set()


_SOURCE_PIXELS = SourcePixelCache()


class SourceSnapshotCache:
    """Reuse clean frozen PNGs in one output owner, never crops or annotations.

    The two evidence workers share this bounded index. A cached PNG is verified
    before reuse; cache eviction/clear drops bookkeeping only, never files that
    an accepted reference or another worker may still own.
    """
    def __init__(self, max_entries: int = 64) -> None:
        self.max_entries = max_entries
        self._entries: OrderedDict[tuple[str, str, str, int], tuple[Path, str]] = OrderedDict()
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def export(self, capture: SourcePixels, directory: Path, pixels: np.ndarray) -> Path:
        key = (capture.path, capture.source_revision, str(directory), MAX_CONTEXT_EDGE)
        # This is pure worker-side image/file IO. Serializing only the clean
        # source write prevents concurrent crops from encoding duplicate PNGs.
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                path, digest = entry
                try:
                    if hashlib.sha256(path.read_bytes()).hexdigest() == digest:
                        self._entries.move_to_end(key)
                        return path
                except OSError:
                    pass
            else:
                path = directory / f"{uuid4().hex}-source.png"
            temporary = path.with_name(path.stem + ".tmp.png")
            try:
                _write_image(temporary, pixels)
                digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            self._entries[key] = (path, digest)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            return path


_SOURCE_SNAPSHOTS = SourceSnapshotCache()


def load_source_pixels(source_path: str, *, expected_revision: str = "") -> SourcePixels:
    return _SOURCE_PIXELS.load(source_path, expected_revision=expected_revision)


def peek_source_pixels(source_path: str, *, expected_revision: str = "") -> SourcePixels | None:
    return _SOURCE_PIXELS.peek(source_path, expected_revision=expected_revision)


def clear_source_pixel_cache() -> None:
    _SOURCE_PIXELS.clear()


@dataclass(frozen=True)
class RegionSnapshot:
    path: str
    context_path: str
    preview_path: str
    rect: Rect
    point: Point
    source_revision: str
    evidence_path: str = ""
    source_snapshot_path: str = ""


@dataclass(frozen=True)
class SourcePreview:
    path: str
    width: int
    height: int
    source_revision: str


def source_file_revision(path: str | Path) -> str:
    """Stat identity for explicit capture/revalidation, without hashing media."""
    source = Path(path).resolve()
    stat = source.stat()
    value = f"{source}\0{stat.st_size}\0{stat.st_mtime_ns}\0{stat.st_ctime_ns}"
    return "stat-v1:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _validate_dimensions(width: int, height: int) -> None:
    if width <= 0 or height <= 0 or width * height > MAX_SOURCE_PIXELS:
        raise ValueError("The source image dimensions are too large or invalid.")


def _rgba(pixels: np.ndarray) -> np.ndarray:
    if pixels.ndim == 2:
        pixels = pixels[..., np.newaxis]
    if pixels.ndim != 3 or pixels.shape[2] < 1:
        raise ValueError("The local reference source is not a readable image.")
    channels = pixels.shape[2]
    if channels in (1, 2):
        rgb = np.repeat(pixels[..., :1], 3, axis=2)
        alpha = pixels[..., 1:2] if channels == 2 else np.full((*pixels.shape[:2], 1), 255, dtype=np.uint8)
        pixels = np.concatenate((rgb, alpha), axis=2)
    elif channels == 3:
        pixels = np.concatenate((pixels, np.full((*pixels.shape[:2], 1), 255, dtype=np.uint8)), axis=2)
    return np.ascontiguousarray(pixels[..., :4], dtype=np.uint8)


def _read_image(source: Path) -> np.ndarray:
    if oiio is not None:
        image = oiio.ImageBuf(str(source))
        spec = image.spec()
        if image.has_error:
            image.geterror()
            raise ValueError("The local reference source is not a readable image.")
        _validate_dimensions(spec.width, spec.height)
        oriented = oiio.ImageBuf()
        if not oiio.ImageBufAlgo.reorient(oriented, image):
            raise ValueError("The local reference source is not a readable image.")
        pixels = oriented.get_pixels(oiio.UINT8)
        if pixels is None:
            raise ValueError("The local reference source is not a readable image.")
        return _rgba(np.asarray(pixels))
    if Image is None:
        raise RuntimeError("No supported image backend is available for local references.")
    try:
        with Image.open(source) as image:
            _validate_dimensions(image.width, image.height)
            image.seek(0)
            return np.array(ImageOps.exif_transpose(image).convert("RGBA"), dtype=np.uint8)
    except (OSError, SyntaxError) as exc:
        # PIL 的 UnidentifiedImageError / 截断文件 (OSError) 与损坏头 (SyntaxError):
        # 与 OIIO 分支一致, 统一报 "不是可读图片" 的 ValueError。
        raise ValueError("The local reference source is not a readable image.") from exc


def _resize(pixels: np.ndarray, max_edge: int) -> np.ndarray:
    height, width = pixels.shape[:2]
    if max(width, height) <= max_edge:
        return pixels.copy()
    ratio = max_edge / max(width, height)
    size = max(1, round(width * ratio)), max(1, round(height * ratio))
    return _resize_to(pixels, size)


def _resize_to(pixels: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if oiio is not None:
        source = oiio.ImageBuf(np.ascontiguousarray(pixels))
        target = oiio.ImageBuf(oiio.ImageSpec(*size, 4, oiio.UINT8))
        if not oiio.ImageBufAlgo.resize(target, source):
            raise ValueError("The local reference image could not be resized.")
        return _rgba(np.asarray(target.get_pixels(oiio.UINT8)))
    return np.array(Image.fromarray(pixels).resize(size, Image.Resampling.LANCZOS))


def _pixel_rect(rect: Rect, width: int, height: int) -> tuple[int, int, int, int]:
    left = min(width - 1, max(0, math.floor(rect[0] * width)))
    top = min(height - 1, max(0, math.floor(rect[1] * height)))
    right = min(width, max(left + 1, math.ceil(rect[2] * width)))
    bottom = min(height, max(top + 1, math.ceil(rect[3] * height)))
    return left, top, right, bottom


def _annotate(pixels: np.ndarray, rect: Rect, point: Point) -> np.ndarray:
    output = pixels.copy()
    height, width = output.shape[:2]
    left, top, right, bottom = _pixel_rect(rect, width, height)
    color = (255, 87, 51, 255)
    line = min(3, max(1, round(min(width, height) / 250)))
    output[top:min(bottom, top + line), left:right] = color
    output[max(top, bottom - line):bottom, left:right] = color
    output[top:bottom, left:min(right, left + line)] = color
    output[top:bottom, max(left, right - line):right] = color
    x, y = min(width - 1, round(point[0] * width)), min(height - 1, round(point[1] * height))
    radius = min(8, max(2, round(min(width, height) / 70)))
    x0, x1, y0, y1 = max(0, x - radius), min(width, x + radius + 1), max(0, y - radius), min(height, y + radius + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    distance = (xx - x)**2 + (yy - y)**2
    patch = output[y0:y1, x0:x1]
    patch[distance <= radius**2] = (255, 255, 255, 255)
    patch[distance <= max(1, radius - 2)**2] = color
    return output


def _write_image(path: Path, pixels: np.ndarray) -> None:
    if oiio is not None:
        image = oiio.ImageBuf(np.ascontiguousarray(pixels))
        if not image.write(str(path)):
            raise ValueError("The local reference snapshot could not be saved.")
    else:
        Image.fromarray(pixels).save(path, format="PNG")


def prepare_source_preview(source_path: str, output_dir: str, *, expected_revision: str = "") -> SourcePreview:
    """Create a bounded oriented pick surface, matching subsequent crop UVs."""
    capture = load_source_pixels(source_path, expected_revision=expected_revision)
    revision = capture.source_revision
    pixels = _SOURCE_PIXELS.scaled(capture, MAX_CONTEXT_EDGE)
    if revision != source_file_revision(capture.path):
        raise ValueError("The source image changed while the reference was captured.")
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    identifier = uuid4().hex
    path, temporary = directory / f"{identifier}-source.png", directory / f"{identifier}-source.tmp.png"
    try:
        _write_image(temporary, pixels)
        temporary.replace(path)
        height, width = pixels.shape[:2]
        return SourcePreview(str(path), width, height, revision)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)


def compose_evidence(crop_path: str, context_path: str, output_dir: str) -> str:
    """Combine whole annotated source (left) and enlarged crop (right).

    This is one provider image for one logical reference.  It neither replaces
    the clean crop used by drag targets nor adds a second attachment/mention.
    A short accompanying instruction should explain the panel order to vision
    providers.  No source image is modified, and either side stays aspect-correct.
    """
    pixels = []
    for path in (context_path, crop_path):
        source = Path(path).resolve()
        if not source.is_file() or source.stat().st_size > MAX_SOURCE_BYTES:
            raise ValueError("The local reference evidence is unavailable or too large.")
        pixels.append(load_source_pixels(str(source)).pixels)
    return compose_evidence_pixels(pixels[1], pixels[0], output_dir)


def compose_evidence_pixels(crop: np.ndarray, context: np.ndarray, output_dir: str) -> str:
    """Compose already decoded evidence without rereading newly written PNGs."""
    images = []
    for pixels in (context, crop):
        height, width = pixels.shape[:2]
        scale = min(760 / width, 1536 / height)
        images.append(_resize_to(pixels, (max(1, round(width * scale)), max(1, round(height * scale)))))
    height = max(image.shape[0] for image in images) + 48
    canvas = np.empty((height, 1600, 4), dtype=np.uint8)
    canvas[:] = (32, 36, 40, 255)
    canvas[16:height - 16, 798:802] = (255, 87, 51, 255)
    for index, pixels in enumerate(images):
        image_height, image_width = pixels.shape[:2]
        left = 24 + index * 792 + (760 - image_width) // 2
        top = (height - image_height) // 2
        alpha = pixels[..., 3:4].astype(np.float32) / 255.0
        background = canvas[top:top + image_height, left:left + image_width]
        background[..., :3] = np.round(pixels[..., :3] * alpha + background[..., :3] * (1.0 - alpha)).astype(np.uint8)
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    identifier = uuid4().hex
    path, temporary = directory / f"{identifier}-evidence.png", directory / f"{identifier}-evidence.tmp.png"
    try:
        _write_image(temporary, canvas)
        temporary.replace(path)
        return str(path)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)


def create_region_snapshot(
    source_path: str,
    output_dir: str,
    *,
    point: list | tuple | None = None,
    rect: list | tuple | None = None,
    expected_revision: str = "",
) -> RegionSnapshot:
    """Capture the first image frame; video callers pass an exact extracted frame.

    ``rect`` describes a rectangular reference crop, never a segmentation mask.
    A point defaults to a neighborhood with UV radius .12; no arguments selects
    that neighborhood at image center.  Both coordinates use the oriented image.
    """
    location, region = normalize_point(point), normalize_rect(rect)
    if point is not None and location is None or rect is not None and region is None:
        raise ValueError("The local reference coordinates are invalid.")
    if region is None:
        location = location or (0.5, 0.5)
        region = point_crop_rect(location)
    elif location is None:
        location = ((region[0] + region[2]) / 2, (region[1] + region[3]) / 2)
    else:
        location = (max(region[0], min(region[2], location[0])), max(region[1], min(region[3], location[1])))
    capture = load_source_pixels(source_path, expected_revision=expected_revision)
    source, revision, pixels = Path(capture.path), capture.source_revision, capture.pixels
    height, width = pixels.shape[:2]
    left, top, right, bottom = _pixel_rect(region, width, height)
    crop = _resize(pixels[top:bottom, left:right], MAX_CROP_EDGE)
    source_snapshot = _SOURCE_PIXELS.scaled(capture, MAX_CONTEXT_EDGE)
    context = _annotate(source_snapshot, region, location)
    if revision != source_file_revision(source):
        raise ValueError("The source image changed while the reference was captured.")
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    identifier = uuid4().hex
    crop_path, context_path = directory / f"{identifier}-crop.png", directory / f"{identifier}-context.png"
    crop_temp, context_temp = directory / f"{identifier}-crop.tmp.png", directory / f"{identifier}-context.tmp.png"
    owned = [crop_path, context_path, crop_temp, context_temp]
    try:
        _write_image(crop_temp, crop)
        _write_image(context_temp, context)
        crop_temp.replace(crop_path)
        context_temp.replace(context_path)
        evidence_path = compose_evidence_pixels(crop, context, str(directory))
        owned.append(Path(evidence_path))
        # Export last: later crop failures cannot delete a shared source owned
        # by an earlier accepted focus or another simultaneous capture.
        source_snapshot_path = _SOURCE_SNAPSHOTS.export(capture, directory, source_snapshot)
        return RegionSnapshot(str(crop_path), str(context_path), str(crop_path), region, location, revision,
                              evidence_path, str(source_snapshot_path))
    except Exception:
        for path in owned:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
