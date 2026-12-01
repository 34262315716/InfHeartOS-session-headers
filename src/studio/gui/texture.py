import bpy
import gpu
import mimetypes
import os
import shutil
import time
from uuid import uuid4
import numpy as np
import OpenImageIO as oiio
from collections import OrderedDict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from queue import Queue, Empty
from dataclasses import dataclass
from typing import Literal, Optional

from ...utils.assets import STUDIO_ICONS_ROOT
from ...utils.memory_info import get_available_system_memory
from ...logger import logger
from . import frame_stats, effects_policy
from ..assets.paths import app_data_dir
from .preview_loading import PreviewQueue, PreviewRequest, thumbnail_cache_path
from ..video_decoder import FFmpegDecoder


def _resolve_preview_image_path(file_path: str) -> Path:
    """Resolve image formats that need normalization before UI decoding.

    The UI texture worker and Blender's image loader historically attempted to
    decode the source path directly.  That made conversion-capable formats
    (BMP/GIF/TIFF/TGA/EXR/HDR) depend on whichever decoder happened to be
    bundled with the current Blender build.  Keep the cache key as the source
    path, but decode the normalized PNG when the shared media policy provides
    one.  Icon names and missing paths continue through the legacy resolver.
    """
    source = Path(file_path)
    if not source.is_file():
        return parse_image_file_path(file_path)
    try:
        from ..core.media_normalize import image_reference_policy, normalize_image_reference

        policy = image_reference_policy(source)
        if policy.requires_conversion:
            result = normalize_image_reference(source)
            if result.success and result.path is not None:
                return result.path
    except Exception:
        # A decoder/normalizer failure should still allow OIIO/Blender to try
        # the original path, preserving the previous fallback behaviour.
        pass
    return parse_image_file_path(file_path)


ICON_PATH = STUDIO_ICONS_ROOT
NONE_ICON_PATH = ICON_PATH / "common" / "status" / "none.png"
_MISSING_ICON_KEYS: set[str] = set()
# (st_mtime_ns, st_size) of an absolute file key that did not exist when read.
_MISSING_SOURCE_SIGNATURE = (-1, -1)


def _bundled_icon_file(png: Path) -> Path:
    """Icon keys name PNG files; large illustrations ship as WebP under the same key."""
    if png.exists():
        return png
    webp = png.with_suffix(".webp")
    return webp if webp.exists() else png


def parse_image_file_path(file_path: str) -> Path:
    file_path_obj = Path(file_path)
    if not file_path_obj.exists():
        file_path_obj = _bundled_icon_file(ICON_PATH.joinpath(f"{file_path}.png"))
    if not file_path_obj.exists():
        source_path = Path(file_path)
        if not source_path.is_absolute() and not source_path.suffix and file_path not in _MISSING_ICON_KEYS:
            _MISSING_ICON_KEYS.add(file_path)
            print(f"未找到 Studio 图标: {file_path}")
        file_path_obj = NONE_ICON_PATH

    # UI texture loaders and ImGui previews need a decoder-ready path.  Keep
    # the caller's cache key unchanged, but normalize formats whose decoder
    # support differs between Blender/OIIO builds (BMP, GIF, TIFF, TGA, EXR,
    # HDR) to a cached PNG copy.  This also makes conversation attachments and
    # reference thumbnails follow the same path as generation uploads.
    if file_path_obj.is_file():
        try:
            from ..core.media_normalize import normalize_image_reference

            normalized = normalize_image_reference(file_path_obj)
            if normalized.success and normalized.path is not None:
                file_path_obj = normalized.path
        except Exception:
            # Preserve the existing icon fallback below when optional image
            # normalization is unavailable or the source is malformed.
            pass

    mime_type = mimetypes.guess_type(file_path_obj.name)[0]
    if not mime_type or not mime_type.startswith("image/"):
        file_path_obj = NONE_ICON_PATH
    return file_path_obj


def use_bpy_image_load():
    from ...utils import get_pref

    return get_pref().use_bpy_image_load


class LoadingState(Enum):
    """纹理加载状态"""

    PENDING = "pending"  # 等待加载
    LOADING = "loading"  # 正在加载
    LOADED = "loaded"  # 加载完成
    FAILED = "failed"  # 加载失败


@dataclass
class ImageData:
    """解码后的图片数据"""

    img_path: str
    raw_path: str
    pixels: np.ndarray
    width: int
    height: int
    channels: int
    success: bool
    error: Optional[str] = None
    revision: int = 0
    source_signature: Optional[tuple[int, int]] = None
    source_revision: int | None = None
    source_size: tuple[int, int] | None = None


class TexturePool:
    MAX_TEXTURE_DIMENSION = 1024
    MAX_TEXTURE_CACHE_BYTES = 256 * 1024 * 1024
    # The effects profile's cache size; free memory raises the live limit above it.
    _cache_floor_bytes = 256 * 1024 * 1024
    CACHE_BUDGET_CHECK_SECONDS = 2.0
    _cache_budget_checked_at = float("-inf")
    TEXTURE_MAP: dict[str, gpu.types.GPUTexture] = {}
    TEXTURE_ID_MAP: dict[int, gpu.types.GPUTexture] = {}
    ANIMATED_TEXTURE_PLAYERS: dict[str, "AnimatedPlayer"] = {}
    _texture_lru: OrderedDict[str, int] = OrderedDict()
    _texture_sizes: dict[str, int] = {}
    # Original image dimensions share the GPU entry's lifetime, not its resized grid.
    _texture_source_sizes: dict[int, tuple[int, int]] = {}
    _texture_cache_bytes = 0
    # Large, replaceable previews are evicted before persistent interface
    # artwork so opening a media-heavy page cannot blank ordinary UI icons.
    _transient_texture_keys: set[str] = set()
    # Built-in Studio artwork is small, shared by many panels, and must not
    # disappear when a media-heavy page fills the byte budget.  Keep these
    # keys as a protected tier; transient previews are evicted first.
    _persistent_texture_keys: set[str] = set()
    # A frame can request the same icon dozens of times. Refresh recency on
    # its first use per frame, avoiding repeated OrderedDict reordering.
    # Entries used in the same frame are ordered by first use.
    _frame_lru_touched: set[str] = set()

    # 异步加载相关
    # 线程模型: TEXTURE_MAP / TEXTURE_ID_MAP / _loading_states 仅主线程读写;
    # 后台线程只往 _ready_queue 放解码结果 (Queue 自带锁), 因此无需额外的锁。
    _executor: ThreadPoolExecutor | None = None
    _loading_states: dict[str, LoadingState] = {}
    _placeholder_tex: gpu.types.GPUTexture | None = None
    _placeholder_id: int | None = None
    _ready_queue: Queue = Queue()  # 跨线程边界: 后台解码 -> 主线程建纹理
    _pending_textures: bool = False  # 边沿触发: 后台放入新数据时置位, 主线程消费后清除
    _frame_uploads = 0
    MAX_TEXTURE_UPLOADS_PER_FRAME = 5
    MAX_TEXTURE_UPLOAD_SECONDS = 0.001
    MAX_TEXTURE_UPLOAD_BYTES = 8 * 1024 * 1024
    _frame_upload_seconds = 0.0
    _frame_upload_bytes = 0
    _discarded_file_prefixes: set[str] = set()
    _file_revisions: dict[str, int] = {}
    # On-disk identity of each cached absolute file key, taken before its
    # decode read the file, so an edit during the decode still differs.
    _file_signatures: dict[str, tuple[int, int]] = {}
    _previews: PreviewQueue[ImageData | None] | None = None
    _preview_checks: dict[str, float] = {}
    _preview_revisions: dict[str, int] = {}
    _preview_failures: dict[str, tuple[int, int] | None] = {}
    _preview_cache_root: Path | None = None

    @classmethod
    def clear_preview_disk_cache(cls) -> None:
        """Discard derived thumbnails only; callers run this on a worker."""
        root = cls.preview_cache_root()
        if root.exists():
            shutil.rmtree(root)

    @classmethod
    def preview_cache_root(cls) -> Path:
        if cls._preview_cache_root is None:
            cls._preview_cache_root = app_data_dir() / "cache" / "asset-thumbnails-v1"
        return cls._preview_cache_root


    @classmethod
    def _set_effects_budget(cls, budget: effects_policy.EffectsBudget) -> None:
        # A lower budget affects future cache insertions. Existing renderer IDs
        # are not retired inside an RNA callback in the middle of a draw frame;
        # the next frame sizes the cache again from free memory.
        cls._cache_floor_bytes = cls.MAX_TEXTURE_CACHE_BYTES = budget.texture_cache_bytes
        cls._cache_budget_checked_at = float("-inf")

    @classmethod
    def _refresh_cache_budget(cls) -> None:
        now = time.monotonic()
        if now - cls._cache_budget_checked_at < cls.CACHE_BUDGET_CHECK_SECONDS:
            return
        cls._cache_budget_checked_at = now
        cls.MAX_TEXTURE_CACHE_BYTES = effects_policy.display_cache_bytes(
            cls._cache_floor_bytes, cls._texture_cache_bytes, get_available_system_memory())
        if cls._texture_cache_bytes > cls.MAX_TEXTURE_CACHE_BYTES:
            # Memory ran low; hand back thumbnails no longer on screen.
            cls._evict_over_budget(None)

    @classmethod
    def _ensure_initialized(cls):
        """确保线程池和占位图片已初始化"""
        if cls._executor is None:
            cls._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="TextureLoader")

        if cls._placeholder_tex is None:
            # Transparent normalized floats preserve the surface beneath it.
            placeholder_pixels = np.zeros((1, 1, 4), dtype=np.float32)
            gpu_buf = gpu.types.Buffer("FLOAT", (1, 1, 4), placeholder_pixels)
            cls._placeholder_tex = gpu.types.GPUTexture(gpu_buf.dimensions[:2], format="RGBA8", data=gpu_buf)
            cls._placeholder_id = id(cls._placeholder_tex)
            cls.TEXTURE_ID_MAP[cls._placeholder_id] = cls._placeholder_tex

    @staticmethod
    def bpy_read_gpu_tex(file_path: str) -> "gpu.types.GPUTexture":
        file_path_obj = _resolve_preview_image_path(file_path)
        img = bpy.data.images.load(str(file_path_obj), check_existing=False)
        try:
            img.colorspace_settings.name = "Non-Color"
            width, height = int(img.size[0]), int(img.size[1])
            if width <= 0 or height <= 0:
                raise ValueError("Invalid Blender image dimensions")
            # This is a disposable UI preview, not the source image. Match
            # the worker decoder's bound before allocating/uploading floats.
            limit = TexturePool.MAX_TEXTURE_DIMENSION
            if max(width, height) > limit:
                scale = limit / max(width, height)
                width = max(1, int(round(width * scale)))
                height = max(1, int(round(height * scale)))
                img.scale(width, height)
            pixels = np.empty((height, width, 4), dtype=np.float32)
            img.pixels.foreach_get(pixels.ravel())
            pixels = np.ascontiguousarray(np.flipud(pixels))
            gpu_buf = gpu.types.Buffer("FLOAT", (width, height, 4), pixels)
            return gpu.types.GPUTexture((width, height), format="RGBA8", data=gpu_buf)
        finally:
            bpy.data.images.remove(img)

    @staticmethod
    def read_image_data(file_path: str, max_dimension: int | None = None) -> ImageData:
        """读取并解码图片数据(不创建 GPU 纹理)

        此方法可以在后台线程中安全调用
        """
        file_path_obj = _resolve_preview_image_path(file_path)
        raw_path = file_path_obj.resolve().as_posix()
        try:
            buf = oiio.ImageBuf(raw_path)
            if buf.has_error:
                raise RuntimeError(buf.geterror() or "Unable to decode UI texture")

            spec = buf.spec()
            if spec.width <= 0 or spec.height <= 0 or not 1 <= spec.nchannels <= 4:
                raise ValueError("Invalid UI texture dimensions or channels")
            source_size = (spec.width, spec.height)
            dimension_limit = max(1, int(max_dimension or TexturePool.MAX_TEXTURE_DIMENSION))
            if max(spec.width, spec.height) > dimension_limit:
                scale = dimension_limit / max(spec.width, spec.height)
                # Keep the target grid consistent with ImageProcessor's
                # preview loader.  Truncating the short edge here produced
                # a one-pixel aspect mismatch between the source texture and
                # local brush preview for non-divisible image sizes.
                width = max(1, int(round(spec.width * scale)))
                height = max(1, int(round(spec.height * scale)))
                resized = oiio.ImageBuf(oiio.ImageSpec(width, height, spec.nchannels, oiio.FLOAT))
                if not oiio.ImageBufAlgo.resize(resized, buf):
                    raise RuntimeError(resized.geterror() or "Unable to resize UI texture")
                buf = resized
                spec = buf.spec()
            pixels = buf.get_pixels(oiio.FLOAT)
            if buf.has_error:
                raise RuntimeError(buf.geterror() or "Unable to decode UI texture pixels")
            if (not isinstance(pixels, np.ndarray)
                    or pixels.shape != (spec.height, spec.width, spec.nchannels)
                    or not np.isfinite(pixels).all()):
                raise ValueError("Invalid UI texture pixel data")

            return ImageData(
                img_path=file_path,
                raw_path=raw_path,
                pixels=pixels,
                width=spec.width,
                height=spec.height,
                channels=spec.nchannels,
                success=True,
                source_size=source_size,
            )
        except Exception as e:
            return ImageData(
                img_path=file_path,
                raw_path=raw_path,
                pixels=None,
                width=0,
                height=0,
                channels=0,
                success=False,
                error=str(e),
            )

    @staticmethod
    def _apply_gpu_texture_filter(gpu_tex: gpu.types.GPUTexture) -> None:
        """Blender 5.1+ 启用 mipmap/线性过滤, 改善 UI 缩小时采样质量。"""
        try:
            if bpy.app.version < (5, 1):
                return
            gpu_tex.mipmap_mode(use_mipmap=True, use_filter=True)
            gpu_tex.anisotropic_filter(True)
        except Exception:
            return

    @staticmethod
    def create_texture_from_data(img_data: ImageData) -> gpu.types.GPUTexture:
        """从图片数据创建 GPU 纹理(必须在主线程调用)"""
        if not img_data.success or img_data.pixels is None:
            # 创建紫色占位纹理
            gpu_buf = gpu.types.Buffer("FLOAT", (1, 1, 4), np.array([[[255, 0, 255, 255]]], dtype=np.float32))
            return gpu.types.GPUTexture(gpu_buf.dimensions[:2], format="RGBA8", data=gpu_buf)

        gpu_buf = gpu.types.Buffer("FLOAT", (img_data.width, img_data.height, img_data.channels), img_data.pixels)
        tex_format_map = {
            1: "DEPTH_COMPONENT16",
            2: "RG16F",
            3: "RGB16F",
            4: "RGBA8",
        }
        tex_format = tex_format_map.get(img_data.channels, "RGBA8")
        gpu_tex = gpu.types.GPUTexture(gpu_buf.dimensions[:2], format=tex_format, data=gpu_buf)
        return gpu_tex

    @classmethod
    def push_tex(cls, tex):
        cls.TEXTURE_ID_MAP[id(tex)] = tex
        return id(tex)

    @classmethod
    def pop_tex(cls, tex_id):
        cls.TEXTURE_ID_MAP.pop(tex_id, None)
        cls._texture_source_sizes.pop(tex_id, None)

    @classmethod
    def _cache_file_texture(cls, key: str, texture: gpu.types.GPUTexture, width: int, height: int,
                            *, source_size: tuple[int, int] | None = None) -> None:
        if cls._is_discarded_file(key):
            cls._loading_states.pop(key, None)
            cls._transient_texture_keys.discard(key)
            if hasattr(cls, "_persistent_texture_keys"):
                cls._persistent_texture_keys.discard(key)
            return
        old_texture = cls.TEXTURE_MAP.get(key)
        if old_texture is not None:
            cls.TEXTURE_ID_MAP.pop(id(old_texture), None)
            cls._texture_source_sizes.pop(id(old_texture), None)
            cls._texture_cache_bytes -= cls._texture_sizes.pop(key, 0)

        cls.TEXTURE_MAP[key] = texture
        cls.TEXTURE_ID_MAP[id(texture)] = texture
        if source_size is not None:
            cls._texture_source_sizes[id(texture)] = source_size
        cls._frame_lru_touched.discard(key)
        size_bytes = max(1, width) * max(1, height) * 4
        cls._texture_sizes[key] = size_bytes
        cls._texture_cache_bytes += size_bytes
        cls._texture_lru.pop(key, None)
        cls._texture_lru[key] = id(texture)
        if cls._is_builtin_icon_key(key):
            cls._persistent_texture_keys.add(key)
            cls._transient_texture_keys.discard(key)
        else:
            cls._persistent_texture_keys.discard(key)

        cls._evict_over_budget(key)

    @classmethod
    def _evict_over_budget(cls, key: str | None) -> None:
        """Evict least recent entries until the cache fits, never ``key`` or anything on screen.

        Bundled Studio artwork is never evicted, so it does not count against
        the budget: the bundled icons alone exceed the LOW profile's floor,
        and counting them kept the cache permanently over budget, so every
        preview upload evicted the visible thumbnails drawn later in the frame.
        """
        persistent_bytes = sum(cls._texture_sizes.get(persistent, 0)
                               for persistent in cls._persistent_texture_keys)
        while (cls._texture_cache_bytes - persistent_bytes > cls.MAX_TEXTURE_CACHE_BYTES
               and len(cls._texture_lru) > 1):
            evicted_key = next(
                (
                    candidate
                    for candidate in cls._texture_lru
                    if (candidate != key
                            and candidate in cls._transient_texture_keys
                            and candidate not in cls._frame_lru_touched
                            and candidate not in cls._persistent_texture_keys)
                ),
                None,
            )
            if evicted_key is None:
                evicted_key = next(
                    (candidate for candidate in cls._texture_lru
                     if (candidate != key
                         and candidate not in cls._frame_lru_touched
                         and candidate not in cls._persistent_texture_keys)),
                    None,
                )
            if evicted_key is None:
                # The remaining entries are shared UI artwork or thumbnails
                # visible in this/last frame.  The byte budget is a soft bound
                # for those protected tiers; evict them only after they leave
                # the display instead of causing a decode/eviction loop.
                break
            evicted_id = cls._texture_lru.pop(evicted_key)
            cls.TEXTURE_MAP.pop(evicted_key, None)
            cls.TEXTURE_ID_MAP.pop(evicted_id, None)
            cls._texture_source_sizes.pop(evicted_id, None)
            cls._texture_cache_bytes -= cls._texture_sizes.pop(evicted_key, 0)
            cls._loading_states.pop(evicted_key, None)
            cls._file_signatures.pop(evicted_key, None)
            cls._frame_lru_touched.discard(evicted_key)
            cls._transient_texture_keys.discard(evicted_key)
            cls._persistent_texture_keys.discard(evicted_key)

    @staticmethod
    def _source_signature(path: str) -> tuple[int, int] | None:
        """Return the on-disk identity of a file key, or None for icon names.

        A missing file yields a sentinel instead of None so that a file which
        is restored or rewritten after a failed read is still detected.
        """
        if not os.path.isabs(path):
            return None
        try:
            stat = os.stat(path)
        except (OSError, ValueError):
            return _MISSING_SOURCE_SIGNATURE
        return (stat.st_mtime_ns, stat.st_size)

    @staticmethod
    def _is_builtin_icon_key(key: str) -> bool:
        """Return whether *key* resolves to an add-on bundled icon."""
        if "::preview:" in key:
            return False
        try:
            candidate = Path(key)
            if not candidate.is_file():
                candidate = ICON_PATH / key
                if not candidate.suffix:
                    candidate = _bundled_icon_file(candidate.with_suffix(".png"))
            if not candidate.is_file():
                return False
            resolved = candidate.resolve(strict=False)
            root = ICON_PATH.resolve(strict=False)
            return resolved == root or root in resolved.parents
        except (OSError, TypeError, ValueError):
            return False

    @classmethod
    def _load_image_data_async(cls, img_path: str, max_dimension: int | None = None):
        """后台线程中读取和解码图片数据(不创建 GPU 纹理)"""
        revision = cls._file_revisions.get(img_path, 0)
        # Stat before reading: an edit landing mid-decode must still differ
        # from the recorded signature and trigger another reload.
        signature = cls._source_signature(img_path)
        try:
            # 在后台线程中只做 I/O 和解码操作
            img_data = (
                cls.read_image_data(img_path, max_dimension)
                if max_dimension is not None
                else cls.read_image_data(img_path)
            )
            img_data.revision = revision
            img_data.source_signature = signature
            # 将解码好的数据放入队列，等待主线程创建 GPU 纹理
            cls._ready_queue.put(img_data)
        except Exception as e:
            print(f"异步加载图片数据失败: {img_path}, 错误: {e}")
            # 放入失败的数据
            cls._ready_queue.put(ImageData(img_path=img_path, raw_path=img_path, pixels=None, width=0, height=0, channels=0, success=False, error=str(e), revision=revision, source_signature=signature))
        finally:
            # 两条路径都会 put, 置位通知主线程本帧需要建纹理
            cls._pending_textures = True

    @classmethod
    def _process_ready_textures(cls):
        """处理已解码的图片数据，创建 GPU 纹理(在主线程调用)

        仅在 _pending_textures 置位时由 get_tex_id 触发, 稳态下不会进入。
        调用方采用"先清标志再消费"的边沿触发约定, 故处理期间后台新放入的
        数据不会被漏掉。
        """
        remaining = max(0, cls.MAX_TEXTURE_UPLOADS_PER_FRAME - cls._frame_uploads)
        for _ in range(remaining):
            if (cls._frame_upload_seconds >= cls.MAX_TEXTURE_UPLOAD_SECONDS
                    or cls._frame_upload_bytes >= cls.MAX_TEXTURE_UPLOAD_BYTES):
                break
            try:
                img_data: ImageData = cls._ready_queue.get_nowait()
            except Empty:
                return  # 队列已清空, 标志保持已清除状态
            if img_data.revision != cls._file_revisions.get(img_data.img_path, 0):
                continue
            if img_data.source_revision is not None and (
                    img_data.source_revision != cls._file_revisions.get(img_data.raw_path, 0)
                    or cls._is_discarded_file(img_data.raw_path)):
                continue
            # Recorded even if the upload below fails, so a broken file is not
            # re-decoded on every source poll until it changes again.
            if img_data.source_signature is not None:
                cls._file_signatures[img_data.img_path] = img_data.source_signature
            cls._frame_uploads += 1
            started = time.perf_counter()
            byte_count = int(getattr(img_data.pixels, "nbytes", 0))
            cls._frame_upload_bytes += byte_count
            try:
                # 在主线程中创建 GPU 纹理
                gpu_tex = cls.create_texture_from_data(img_data)
                cls._apply_gpu_texture_filter(gpu_tex)
            except Exception:
                logger.exception("Texture upload failed: %s", img_data.img_path)
                cls._loading_states[img_data.img_path] = LoadingState.FAILED
                continue
            finally:
                cls._frame_upload_seconds += time.perf_counter() - started
                if frame_stats.ENABLED:
                    frame_stats.count("file_texture_upload")
                    frame_stats.count("file_texture_upload_bytes", byte_count)
            cls._cache_file_texture(img_data.img_path, gpu_tex, img_data.width, img_data.height,
                                    source_size=img_data.source_size)
            cls._loading_states[img_data.img_path] = LoadingState.LOADED if img_data.success else LoadingState.FAILED
        # Do not assign False from a stale ``empty()`` result: a worker may
        # publish a decoded item between the check and this statement and set
        # the edge-trigger flag. Preserve that notification while re-arming
        # the flag when the upload budget left results queued.
        if not cls._ready_queue.empty():
            cls._pending_textures = True

    @classmethod
    def get_cached_tex_id(cls, img) -> int | None:
        """Touch an existing texture without decoding, uploading or loading RNA."""
        texture = cls.TEXTURE_MAP.get(img)
        if texture is None:
            return None
        if img not in cls._frame_lru_touched:
            try:
                cls._texture_lru.move_to_end(img)
            except (AttributeError, KeyError):
                pass
            cls._frame_lru_touched.add(img)
        return cls.push_tex(texture)

    @classmethod
    def get_tex_id(cls, img) -> int:
        """获取纹理 ID，支持异步加载

        首次请求时返回占位图片 ID，后台加载完成后自动替换
        再次请求时返回真实纹理 ID
        """
        if cls._placeholder_id is None:
            cls._ensure_initialized()

        # 后台解码完成会置位 _pending_textures。"先清后取": 处理期间后台新放入的
        # 数据会再次置位, 不会漏处理。稳态下此分支为单次布尔判断, 几乎零开销。
        if cls._pending_textures and cls._frame_uploads < cls.MAX_TEXTURE_UPLOADS_PER_FRAME:
            cls._pending_textures = False
            cls._process_ready_textures()

        # 快路径(无锁): 已加载直接返回, dict.get 在 GIL 下原子且仅主线程写入
        gpu_tex = cls.TEXTURE_MAP.get(img)
        if gpu_tex is not None:
            if img not in cls._frame_lru_touched:
                try:
                    cls._texture_lru.move_to_end(img)
                except (AttributeError, KeyError):
                    # Tests and legacy callers may provide a plain dict or an
                    # entry that is intentionally outside the file-texture LRU.
                    pass
                cls._frame_lru_touched.add(img)
            return id(gpu_tex)

        # 未加载: 使用 bpy 加载图片
        if use_bpy_image_load():
            signature = cls._source_signature(img)
            gpu_tex = cls.bpy_read_gpu_tex(img)
            tex_id = id(gpu_tex)
            width = getattr(gpu_tex, "width", 1)
            height = getattr(gpu_tex, "height", 1)
            cls._cache_file_texture(img, gpu_tex, width, height)
            if signature is not None and img in cls.TEXTURE_MAP:
                cls._file_signatures[img] = signature
            # Cache hits already touch the frame's visible set. A synchronous
            # miss is displayed immediately too; without this touch, the next
            # miss can evict it and repeat full image decoding every frame.
            cls._frame_lru_touched.add(img)
            return tex_id

        # 未加载: 首次请求时提交异步任务; LOADING / FAILED 均返回占位图
        if cls._loading_states.get(img) is None:
            cls._loading_states[img] = LoadingState.LOADING
            cls._executor.submit(cls._load_image_data_async, img)
        return cls._placeholder_id

    @classmethod
    def get_tex_id_async(cls, img, max_dimension: int | None = None) -> int:
        """Return a texture while always decoding file data off the main thread.

        Large remote previews must not enter Blender's synchronous RNA image
        loader even when that loader is enabled for ordinary UI assets.
        """
        if cls._placeholder_id is None:
            cls._ensure_initialized()

        cls._transient_texture_keys.add(img)
        if cls._pending_textures and cls._frame_uploads < cls.MAX_TEXTURE_UPLOADS_PER_FRAME:
            cls._pending_textures = False
            cls._process_ready_textures()

        tex_id = cls.get_cached_tex_id(img)
        if tex_id is not None:
            return tex_id

        if cls._loading_states.get(img) is None:
            cls._loading_states[img] = LoadingState.LOADING
            cls._executor.submit(cls._load_image_data_async, img, max_dimension)
        return cls._placeholder_id

    @classmethod
    def get_preview_tex_id(cls, path: str, *, max_dimension: int = 512, priority: int = 0,
                           kind: Literal["image", "video"] = "image") -> int:
        """Shared, bounded asset loading; no file probes or Blender reads here."""
        cls._ensure_initialized()
        if cls._previews is None:
            cls._preview_cache_root = app_data_dir() / "cache" / "asset-thumbnails-v1"
            cls._previews = PreviewQueue(cls._decode_preview)
        dimension = max(64, min(8192, int(max_dimension)))
        key = f"{path}::preview:{dimension}:{kind}"
        revision = cls._file_revisions.get(path, 0)
        if cls._preview_revisions.get(key, revision) != revision:
            cls.invalidate_file(key)
            cls._preview_checks.pop(key, None)
            cls._preview_failures.pop(key, None)
        cls._preview_revisions[key] = revision
        cached = cls.get_cached_tex_id(key)
        now = time.monotonic()
        needs_load = cached is None and key not in cls._preview_failures
        if (needs_load or cls._previews.contains(key) or now >= cls._preview_checks.get(key, 0)) and not cls._is_discarded_file(path):
            signature = cls._preview_failures.get(key, cls._file_signatures.get(key) if cached is not None else None)
            cls._previews.request(PreviewRequest(key, path, dimension, revision, signature, kind), priority=priority)
        if cached is not None:
            return cached
        # A detail load keeps the list-size preview visible until it is ready.
        if dimension > 512:
            fallback = cls.get_cached_tex_id(f"{path}::preview:512:{kind}")
            if fallback is not None:
                return fallback
        return cls._placeholder_id

    @classmethod
    def _decode_preview(cls, request: PreviewRequest) -> ImageData | None:
        """Source validation and reusable disk thumbnails run on workers only."""
        try:
            return cls._read_preview(request)
        except Exception as exc:
            return ImageData(request.key, request.path, None, 0, 0, 0, False, str(exc),
                             source_signature=cls._source_signature(request.path),
                             source_revision=request.revision)

    @classmethod
    def _read_preview(cls, request: PreviewRequest) -> ImageData | None:
        signature = cls._source_signature(request.path)
        if signature is not None and signature == request.signature:
            return None
        cached_path = thumbnail_cache_path(cls._preview_cache_root, request, signature or _MISSING_SOURCE_SIGNATURE)
        if signature == _MISSING_SOURCE_SIGNATURE and not cached_path.is_file():
            # A lost external original keeps its last successful thumbnail.
            candidates = list(cached_path.parent.glob(f"*-{request.dimension}.png"))
            if candidates:
                cached_path = max(candidates, key=lambda path: path.stat().st_mtime_ns)
        data = cls.read_image_data(str(cached_path), request.dimension) if cached_path.is_file() else None
        if data is not None and data.success:
            # Existing disk thumbnails contain only the resized pixels. Read
            # the original header on this worker, never from the draw path or
            # by decoding the original pixels again just to obtain its size.
            data.source_size = None
            if request.kind == "image" and signature != _MISSING_SOURCE_SIGNATURE:
                try:
                    reader = oiio.ImageInput.open(str(_resolve_preview_image_path(request.path)))
                    if reader is not None:
                        try:
                            spec = reader.spec()
                            if spec.width > 0 and spec.height > 0:
                                data.source_size = (spec.width, spec.height)
                        finally:
                            reader.close()
                except (OSError, RuntimeError):
                    logger.debug("Unable to read asset image dimensions: %s", request.path)
        if data is None or not data.success:
            if signature == _MISSING_SOURCE_SIGNATURE:
                data = ImageData(request.path, request.path, None, 0, 0, 0, False, "Missing asset")
            elif request.kind == "video":
                data = cls._read_video_preview(request)
            else:
                data = cls.read_image_data(request.path, request.dimension)
            if data.success and signature != _MISSING_SOURCE_SIGNATURE and request.dimension <= 512:
                temporary = cached_path.with_name(f".{uuid4().hex}.png")
                try:
                    cached_path.parent.mkdir(parents=True, exist_ok=True)
                    image = oiio.ImageBuf(np.ascontiguousarray(data.pixels))
                    image.set_write_format(oiio.UINT8)
                    if image.write(str(temporary)):
                        os.replace(temporary, cached_path)
                except (OSError, RuntimeError):
                    logger.debug("Unable to save asset thumbnail: %s", request.path)
                finally:
                    try:
                        temporary.unlink(missing_ok=True)
                    except OSError:
                        pass
        data.img_path = request.key
        data.raw_path = request.path
        data.source_signature = signature
        data.revision = cls._file_revisions.get(request.key, 0)
        data.source_revision = request.revision
        return data

    @staticmethod
    def _read_video_preview(request: PreviewRequest) -> ImageData:
        decoder = FFmpegDecoder(queue_size=1, compute_float=False)
        try:
            decoder.open(request.path, max_dimension=request.dimension)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                frame = decoder.decode_next_frame()
                if frame is not None:
                    pixels = frame.data.astype(np.float32) * (1.0 / 255.0)
                    height, width, channels = pixels.shape
                    return ImageData(request.path, request.path, pixels, width, height, channels, True)
                if decoder.eof:
                    break
                time.sleep(.01)
            return ImageData(request.path, request.path, None, 0, 0, 0, False, "No video frame")
        finally:
            decoder.close()

    @classmethod
    def end_frame(cls) -> None:
        if cls._previews is not None:
            cls._previews.end_frame()

    @classmethod
    def preview_loading(cls) -> bool:
        return cls._previews is not None and cls._previews.visible_work_pending()

    @classmethod
    def begin_frame(cls) -> None:
        """Reset the shared upload budget once per App frame."""
        cls._frame_uploads = 0
        cls._frame_upload_seconds = 0.0
        cls._frame_upload_bytes = 0
        cls._refresh_cache_budget()
        if cls._previews is not None:
            # A bounded number of completed images enter the existing shared
            # upload budget. Keep remaining pixels in their two worker slots.
            while cls._ready_queue.qsize() < 2:
                ready = cls._previews.pop_ready()
                if ready is None:
                    break
                request, data = ready
                if (request.revision != cls._file_revisions.get(request.path, 0)
                        or cls._is_discarded_file(request.path)):
                    continue
                cls._preview_checks[request.key] = time.monotonic() + 2.0
                if data is not None:
                    if not data.success:
                        cls._preview_failures[request.key] = data.source_signature
                        continue
                    cls._preview_failures.pop(request.key, None)
                    cls._transient_texture_keys.add(request.key)
                    cls._ready_queue.put(data)
                    cls._pending_textures = True
        # Process queued uploads while last frame's visible set is still
        # available to the eviction policy.  Draw calls below repopulate the
        # set for the new frame.
        if cls._pending_textures:
            cls._pending_textures = False
            cls._process_ready_textures()
        cls._frame_lru_touched.clear()

    @classmethod
    def get_animated_tex_id(cls, img, time) -> int:
        """返回动画图片在 time 时刻对应帧的纹理 id。

        动画帧不进静态文件纹理的 LRU/字节预算: 播放器自己持有帧缓存,
        每次调用把当前帧登记进 TEXTURE_ID_MAP 供渲染器解析。
        """
        player = cls.ANIMATED_TEXTURE_PLAYERS.get(img)
        if player is None:
            player = AnimatedPlayer(img)
            cls.ANIMATED_TEXTURE_PLAYERS[img] = player
        gpu_tex = player.get_frame(effects_policy.animation_time(time))
        tex_id = id(gpu_tex)
        cls.TEXTURE_ID_MAP[tex_id] = gpu_tex
        return tex_id

    @classmethod
    def get_tex(cls, tex_id) -> gpu.types.GPUTexture | None:
        return cls.TEXTURE_ID_MAP.get(tex_id, None)

    @classmethod
    def get_source_size(cls, tex_id: int) -> tuple[int, int] | None:
        """Return worker-read original dimensions; a thumbnail size is never a fallback."""
        return cls._texture_source_sizes.get(tex_id)

    @classmethod
    def is_placeholder_tex_id(cls, tex_id: int) -> bool:
        return tex_id == cls._placeholder_id

    @classmethod
    def is_file_loading(cls, img: str) -> bool:
        """Return whether a file texture still has active decode work."""
        return cls._loading_states.get(img) == LoadingState.LOADING

    @classmethod
    def refresh_if_changed(cls, img: str) -> bool:
        """Reload *img* when its file changed on disk since it was loaded.

        Only keys loaded from an absolute file path are tracked. A key whose
        reload is still decoding is left alone so a slow decode is not
        resubmitted on every poll. Returns whether a reload was started.
        """
        recorded = cls._file_signatures.get(img)
        if recorded is None:
            return False
        if cls._loading_states.get(img) == LoadingState.LOADING:
            return False
        if cls._source_signature(img) == recorded:
            return False
        cls.refresh_file(img)
        return True

    @classmethod
    def refresh_file(cls, img: str) -> None:
        """Re-decode *img* while keeping its current texture on screen.

        The cached texture is replaced when the new decode uploads, avoiding a
        placeholder flash. Blender's synchronous loader has no background
        path, so in that mode the entry is invalidated and reloaded by the
        next draw instead.
        """
        if use_bpy_image_load() or img not in cls.TEXTURE_MAP:
            cls.invalidate_file(img)
            return
        cls._file_revisions[img] = cls._file_revisions.get(img, 0) + 1
        cls._loading_states[img] = LoadingState.LOADING
        cls._ensure_initialized()
        cls._executor.submit(cls._load_image_data_async, img)

    @classmethod
    def invalidate_failed_file(cls, img: str) -> bool:
        """Allow an explicitly repaired file to load again, without tombstoning it."""
        if cls._loading_states.get(img) != LoadingState.FAILED:
            return False
        cls.invalidate_file(img)
        return True

    @classmethod
    def invalidate_file(cls, img: str) -> None:
        """Reload a replaced file and ignore decodes started before this change.

        Unlike eviction of a deleted directory, a refreshed cover remains a
        valid source. No permanent path tombstone is added here.
        """
        cls._file_revisions[img] = cls._file_revisions.get(img, 0) + 1
        texture = cls.TEXTURE_MAP.pop(img, None)
        if texture is not None and texture is not cls._placeholder_tex:
            cls.TEXTURE_ID_MAP.pop(id(texture), None)
            cls._texture_source_sizes.pop(id(texture), None)
        cls._texture_lru.pop(img, None)
        cls._frame_lru_touched.discard(img)
        cls._transient_texture_keys.discard(img)
        if hasattr(cls, "_persistent_texture_keys"):
            cls._persistent_texture_keys.discard(img)
        cls._texture_cache_bytes = max(0, cls._texture_cache_bytes - cls._texture_sizes.pop(img, 0))
        cls._loading_states.pop(img, None)
        cls._file_signatures.pop(img, None)
        player = cls.ANIMATED_TEXTURE_PLAYERS.pop(img, None)
        if player is not None:
            player.clear_cache()

    @classmethod
    def evict_file_prefixes(cls, prefixes) -> None:
        """Drop cached textures owned by deleted on-disk directories.

        The prefix tombstone also prevents a background decode that was already
        queued from recreating the GPU entry after the underlying file is gone.
        This method must be called from Blender's main thread.
        """

        normalized = {
            str(Path(value).expanduser().resolve(strict=False))
            for value in prefixes
            if value
        }
        if not normalized:
            return
        cls._discarded_file_prefixes.update(normalized)
        for key in list(cls.TEXTURE_MAP):
            if not cls._path_has_prefix(key, normalized):
                continue
            texture = cls.TEXTURE_MAP.pop(key, None)
            if texture is not None:
                cls.TEXTURE_ID_MAP.pop(id(texture), None)
                cls._texture_source_sizes.pop(id(texture), None)
            cls._texture_lru.pop(key, None)
            cls._frame_lru_touched.discard(key)
            cls._transient_texture_keys.discard(key)
            if hasattr(cls, "_persistent_texture_keys"):
                cls._persistent_texture_keys.discard(key)
            cls._texture_cache_bytes -= cls._texture_sizes.pop(key, 0)
            cls._loading_states.pop(key, None)
            cls._file_signatures.pop(key, None)
            player = cls.ANIMATED_TEXTURE_PLAYERS.pop(key, None)
            if player is not None:
                player.clear_cache()
        cls._texture_cache_bytes = max(0, cls._texture_cache_bytes)

    @classmethod
    def _is_discarded_file(cls, value: str) -> bool:
        return cls._path_has_prefix(value, cls._discarded_file_prefixes)

    @staticmethod
    def _path_has_prefix(value: str, prefixes: set[str]) -> bool:
        if not prefixes:
            return False
        try:
            path = Path(value).expanduser().resolve(strict=False)
        except (OSError, ValueError):
            return False
        return any(path == Path(prefix) or Path(prefix) in path.parents for prefix in prefixes)

    @classmethod
    def shutdown(cls):
        """关闭线程池，清理资源"""
        from .avatar_texture import shutdown_avatar_textures
        shutdown_avatar_textures()
        if cls._previews is not None:
            cls._previews.shutdown()
            cls._previews = None
        cls._preview_checks.clear()
        cls._preview_revisions.clear()
        cls._preview_failures.clear()

        if cls._executor:
            cls._executor.shutdown(wait=False, cancel_futures=True)
            cls._executor = None
        while True:
            try:
                cls._ready_queue.get_nowait()
            except Empty:
                break
        cls._loading_states.clear()
        cls.TEXTURE_MAP.clear()
        cls.TEXTURE_ID_MAP.clear()
        cls._texture_source_sizes.clear()
        cls.ANIMATED_TEXTURE_PLAYERS.clear()
        cls._texture_lru.clear()
        cls._frame_lru_touched.clear()
        cls._transient_texture_keys.clear()
        cls._persistent_texture_keys.clear()
        cls._texture_sizes.clear()
        cls._texture_cache_bytes = 0
        cls._discarded_file_prefixes.clear()
        cls._file_revisions.clear()
        cls._file_signatures.clear()
        cls._placeholder_tex = None
        cls._placeholder_id = None
        cls._frame_uploads = 0
        cls._frame_upload_seconds = 0.0
        cls._frame_upload_bytes = 0


class AnimatedPlayer:
    """
    动画播放器 - 高效管理和播放 WebP 动画

    特性:
    - 帧缓存池：避免重复复制帧数据
    - GPU 纹理缓存：复用已创建的 GPU 纹理
    - 时间索引：根据时间快速定位帧
    - 循环播放支持
    """

    def __init__(self, file_path: str):
        """
        初始化动画播放器

        Args:
            file_path: WebP 动画文件路径
        """
        try:
            from ....External.animated_image_decoder import WebPDecoder
        except ImportError:
            from decoder import WebPDecoder

        # 解码动画
        self.decoder = WebPDecoder()
        self.animation = self.decoder.decode(file_path)

        if not self.animation:
            raise ValueError(f"无法解码动画文件: {file_path}")

        # 基本信息
        self.width = self.animation.width
        self.height = self.animation.height
        self.frame_count = len(self.animation.frames)

        # 计算累积时间，用于时间索引
        self._cumulative_times = [0.0]
        total_time = 0.0
        for delay in self.animation.delays:
            total_time += delay
            self._cumulative_times.append(total_time)

        self.total_duration = total_time

        # 帧数据缓存池 - 使用 numpy array 避免重复复制
        self._frame_cache: dict[int, np.ndarray] = {}

        # GPU 纹理缓存池
        self._texture_cache: dict[int, gpu.types.GPUTexture] = {}

        # 当前帧索引(用于优化)
        self._current_frame_index = 0

    def _get_frame_index_by_time(self, time: float) -> int:
        """
        根据时间获取对应的帧索引

        Args:
            time: 时间(秒)，支持循环播放

        Returns:
            帧索引 (0 到 frame_count-1)
        """
        if self.total_duration <= 0:
            return 0

        # 处理循环播放
        time = time % self.total_duration

        # 二分查找对应的帧
        left, right = 0, self.frame_count
        while left < right:
            mid = (left + right) // 2
            if self._cumulative_times[mid] <= time:
                left = mid + 1
            else:
                right = mid

        frame_index = max(0, left - 1)
        return min(frame_index, self.frame_count - 1)

    def _get_frame_data_as_numpy(self, frame_index: int) -> np.ndarray:
        """
        获取帧数据作为 numpy array(使用缓存)

        Args:
            frame_index: 帧索引

        Returns:
            numpy array，形状为 (height, width, 4)，数据类型为 uint8
        """
        # 检查缓存
        if frame_index in self._frame_cache:
            return self._frame_cache[frame_index]

        # 从原始字节数据创建 numpy array
        frame_array = self.animation.frames[frame_index]

        # 缓存帧数据
        self._frame_cache[frame_index] = frame_array

        return frame_array

    def get_frame(self, time: float):
        """
        根据时间获取对应帧的 GPU 纹理

        Args:
            time: 时间(秒)，自动处理循环播放

        Returns:
            GPU 纹理对象
        """
        # 获取帧索引
        frame_index = self._get_frame_index_by_time(time)
        self._current_frame_index = frame_index

        # 检查纹理缓存
        if frame_index in self._texture_cache:
            return self._texture_cache[frame_index]

        # 获取帧数据
        frame_data = self._get_frame_data_as_numpy(frame_index)

        # 创建 GPU 纹理
        buffer = gpu.types.Buffer("FLOAT", frame_data.size, frame_data.flatten().astype(np.float32) / 255.0)
        texture = gpu.types.GPUTexture((self.width, self.height), format="RGBA8", data=buffer)

        # 缓存纹理
        self._texture_cache[frame_index] = texture

        return texture

    def get_frame_by_index(self, frame_index: int):
        """
        直接通过帧索引获取 GPU 纹理

        Args:
            frame_index: 帧索引 (0 到 frame_count-1)

        Returns:
            GPU 纹理对象(Blender 环境)或 MockGPUTexture(非 Blender 环境)
        """
        frame_index = max(0, min(frame_index, self.frame_count - 1))

        # 检查纹理缓存
        if frame_index in self._texture_cache:
            return self._texture_cache[frame_index]

        # 获取帧数据
        frame_data = self._get_frame_data_as_numpy(frame_index)

        # 创建 GPU 纹理
        buffer = gpu.types.Buffer("FLOAT", frame_data.size, frame_data.flatten().astype(np.float32) / 255.0)
        texture = gpu.types.GPUTexture((self.width, self.height), format="RGBA8", data=buffer)

        # 缓存纹理
        self._texture_cache[frame_index] = texture

        return texture

    def get_frame_data(self, time: float) -> np.ndarray:
        """
        获取帧数据作为 numpy array(不创建 GPU 纹理)

        Args:
            time: 时间(秒)

        Returns:
            numpy array，形状为 (height, width, 4)
        """
        frame_index = self._get_frame_index_by_time(time)
        return self._get_frame_data_as_numpy(frame_index)

    def preload_all_frames(self):
        """
        预加载所有帧到缓存(适用于小动画)
        """
        for i in range(self.frame_count):
            self._get_frame_data_as_numpy(i)

    def preload_all_textures(self):
        """
        预加载所有帧的 GPU 纹理(适用于小动画且需要流畅播放)
        警告：会占用较多 GPU 内存
        """
        for i in range(self.frame_count):
            self.get_frame_by_index(i)

    def clear_cache(self):
        """
        清理所有缓存(释放内存)
        """
        # 清理帧数据缓存
        self._frame_cache.clear()

        # GPU 纹理会在 Python 对象被删除时自动释放
        self._texture_cache.clear()

    def get_info(self) -> dict:
        """
        获取动画信息

        Returns:
            包含动画信息的字典
        """
        return {
            "width": self.width,
            "height": self.height,
            "frame_count": self.frame_count,
            "total_duration": self.total_duration,
            "fps": self.frame_count / self.total_duration if self.total_duration > 0 else 0,
            "cached_frames": len(self._frame_cache),
            "cached_textures": len(self._texture_cache),
        }

    def __del__(self):
        """
        析构函数 - 清理资源
        """
        self.clear_cache()
        self.animation = None

    def __repr__(self) -> str:
        return f"AnimatedPlayer({self.width}x{self.height}, {self.frame_count} frames, {self.total_duration:.2f}s)"


# Display caches only: source images, editing resources and exports are untouched.
effects_policy.register_consumer("display-textures", TexturePool._set_effects_budget)
