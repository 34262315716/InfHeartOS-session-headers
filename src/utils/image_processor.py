"""图像处理工具模块

提供图像缩放、JPG/PNG 格式转换等常用功能。
全程使用 OpenImageIO (OIIO)，不依赖 Pillow 等外部图像库。

注意：Blender OIIO binding 的已知限制
- JPG quality 属性无效，压缩质量固定
- PNG compression 属性无效
"""

import base64
import os
import shutil
import tempfile
import OpenImageIO as oiio
import numpy as np

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Sequence

from .. import logger
from .asset_video_preview import write_first_video_frame_png
from .image_transforms import adjust_rgba_array, scaled_size, transform_rgba_array


# ─── 类型别名 ───────────────────────────────────────────────────────────────


ImageFormat = Literal["jpg", "jpeg", "png"]

# 上传前压缩：最长边递减序列(像素)
_UPLOAD_MAX_DIMENSION_STEPS: tuple[int, ...] = (4096, 3072, 2048, 1536, 1024, 768, 512, 384, 256)

_MB = 1024 * 1024


def _translatable_error(msgid: str, **kwargs) -> Exception:
    """构造可延迟翻译的用户可见错误。

    utils 层不直接依赖 studio 包，故惰性导入；导入失败时退化为 ValueError。
    """
    try:
        from ..studio.core.exception import TranslatableParameterValidationException

        return TranslatableParameterValidationException(msgid, **kwargs)
    except ImportError:
        try:
            return ValueError(msgid.format(**kwargs))
        except Exception:
            return ValueError(msgid)


def guess_image_mime_type(path: str | Path) -> str:
    """根据扩展名返回 image/* MIME(用于 Base64 / API)。"""
    ext = Path(path).suffix.lower().lstrip(".")
    if ext in ("jpg", "jpeg"):
        return "image/jpeg"
    if ext == "png":
        return "image/png"
    if ext == "webp":
        return "image/webp"
    if ext == "gif":
        return "image/gif"
    return "image/png"


@dataclass
class PreparedUpload:
    """prepare_images_for_upload 的返回结果。

    paths: 与输入顺序一致的最终文件路径(可能为压缩后的临时文件)。
    temp_files: 需要调用方在适当时机删除的临时文件路径(例如请求发送完成后)。
    """

    paths: list[str]
    temp_files: list[str] = field(default_factory=list)


class _UploadCompressor:
    """prepare_images_for_upload 的内部工作器。

    持有路径槽位与临时文件状态；同一磁盘路径的重复槽位会被同步替换。
    单步压缩动作：PNG(全不透明)->JPG(每张仅一次机会，且仅在体积变小时采纳)
    + 按最长边逐档缩放(_UPLOAD_MAX_DIMENSION_STEPS)。
    """

    def __init__(self, processor: type["ImageProcessor"], paths: list[str]):
        self._proc = processor
        self.paths: list[str] = list(paths)
        self.temp_files: list[str] = []
        self._jpg_attempted: set[int] = set()

    # ─── 体积统计 ─────────────────────────────────────────────────────────────

    def size(self, index: int) -> int:
        path = self.paths[index]
        return os.path.getsize(path) if os.path.isfile(path) else 0

    def total(self) -> int:
        return sum(self.size(i) for i in range(len(self.paths)))

    # ─── 压缩流程 ─────────────────────────────────────────────────────────────

    def shrink_each_file(self, limit: int) -> None:
        """逐张把超限图片压到单文件限制内；无法达成抛 ValueError。"""
        for i in range(len(self.paths)):
            if self.size(i) <= limit:
                continue
            logger.info(
                "单文件超限，开始压缩: %s %.2f MB (限制 %.2f MB)",
                Path(self.paths[i]).name,
                self.size(i) / _MB,
                limit / _MB,
            )
            while self.size(i) > limit:
                if not self._compress_one_step(i):
                    raise _translatable_error(
                        "Image is still too large after compression: {name} ({size:.2f} MB), must be less than {limit:.2f} MB.",
                        name=Path(self.paths[i]).name,
                        size=self.size(i) / _MB,
                        limit=limit / _MB,
                    )

    def fit_long_edge(self, limit: int) -> None:
        """把最长边超过 limit 的图片缩放到 limit 内(上游按像素拒绝，与文件体积无关)。"""
        for i in range(len(self.paths)):
            path = self.paths[i]
            wh = self._proc.get_image_size(path)
            if wh is None or max(wh) <= limit:
                continue
            tmp_out = self._make_temp(Path(path).suffix.lower() or ".png")
            if not self._proc.resize_by_max_dimension(path, tmp_out, max_dimension=limit):
                self._discard_temp(tmp_out)
                raise _translatable_error(
                    "Unable to downscale image {name} ({width}x{height}) to the {limit}px long-side limit.",
                    name=Path(path).name,
                    width=wh[0],
                    height=wh[1],
                    limit=limit,
                )
            logger.info("最长边超限，缩放: %s %dx%d -> 最长边<=%d", Path(path).name, wh[0], wh[1], limit)
            self._replace(path, tmp_out)

    def shrink_total(self, limit: int) -> None:
        """总量超限时按“大图优先”贪心压缩到限制内；无法达成抛 ValueError。"""
        self._log_total_plan(limit)
        while self.total() > limit:
            if not self._compress_largest_first():
                error = _translatable_error(
                    "Total image size still exceeds limit after compression: {size:.2f} MB > {limit:.2f} MB.",
                    size=self.total() / _MB,
                    limit=limit / _MB,
                )
                for path in self.temp_files[:]:
                    self._discard_temp(path)
                raise error

    def _log_total_plan(self, limit: int) -> None:
        order = sorted(range(len(self.paths)), key=self.size, reverse=True)
        logger.info(
            "总量超限，压缩计划(大图优先): 合计 %.2f MB / 限制 %.2f MB",
            self.total() / _MB,
            limit / _MB,
        )
        for rank, i in enumerate(order, 1):
            logger.info("  %d. %s %.2f MB", rank, Path(self.paths[i]).name, self.size(i) / _MB)

    def _compress_largest_first(self) -> bool:
        """按当前体积从大到小尝试一步压缩，任何一张产生总量收益即返回。"""
        for i in sorted(range(len(self.paths)), key=self.size, reverse=True):
            before_total = self.total()
            if self._compress_one_step(i) and self.total() < before_total:
                return True
        return False

    # ─── 单步压缩动作 ──────────────────────────────────────────────────────────

    def _compress_one_step(self, index: int) -> bool:
        """对单张图执行一步压缩(优先 JPG 转换)；返回是否有进展。"""
        if self._try_convert_jpg(index):
            return True
        return self._try_downscale(index)

    def _try_convert_jpg(self, index: int) -> bool:
        if index in self._jpg_attempted:
            return False
        self._jpg_attempted.add(index)
        path = self.paths[index]
        if Path(path).suffix.lower() != ".png":
            return False
        if not self._proc.png_is_fully_opaque(path):
            logger.info("保留PNG(含透明通道): %s 跳过格式转换", path)
            return False
        tmp_jpg = self._make_temp(".jpg")
        if not self._proc.convert_format(path, tmp_jpg):
            self._discard_temp(tmp_jpg)
            return False
        old_size = os.path.getsize(path)
        new_size = os.path.getsize(tmp_jpg)
        if old_size and new_size >= old_size:
            logger.info("PNG->JPG 无收益，保留原图: %s", Path(path).name)
            self._discard_temp(tmp_jpg)
            return False
        logger.info(
            "PNG->JPG: %s %.2f MB -> %.2f MB (-%.1f%%)",
            Path(path).name,
            old_size / _MB,
            new_size / _MB,
            (1.0 - new_size / old_size) * 100 if old_size else 0.0,
        )
        self._replace(path, tmp_jpg)
        return True

    def _try_downscale(self, index: int) -> bool:
        path = self.paths[index]
        wh = self._proc.get_image_size(path)
        if not wh:
            return False
        target = self._proc._next_resize_target(max(wh))
        if target is None:
            return False
        suffix = Path(path).suffix.lower() or ".png"
        tmp_out = self._make_temp(suffix)
        before_size = os.path.getsize(path)
        if not self._proc.resize_by_max_dimension(path, tmp_out, max_dimension=target):
            self._discard_temp(tmp_out)
            return False
        new_wh = self._proc.get_image_size(tmp_out) or (0, 0)
        logger.info(
            "缩放: %s %dx%d (%.2f MB) -> %dx%d (%.2f MB) 最长边<=%d",
            Path(path).name,
            wh[0],
            wh[1],
            before_size / _MB,
            new_wh[0],
            new_wh[1],
            os.path.getsize(tmp_out) / _MB,
            target,
        )
        self._replace(path, tmp_out)
        return True

    # ─── 临时文件与槽位管理 ─────────────────────────────────────────────────────

    def _make_temp(self, suffix: str) -> str:
        t = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        t.close()
        self.temp_files.append(t.name)
        return t.name

    def _discard_temp(self, path: str) -> None:
        try:
            os.remove(path)
        except OSError:
            pass
        if path in self.temp_files:
            self.temp_files.remove(path)

    def _replace(self, old_path: str, new_path: str) -> None:
        """将所有引用同一磁盘路径的槽位更新为 new_path，并删除我们创建的旧临时文件。"""
        if old_path == new_path:
            return
        if old_path in self.temp_files:
            self._discard_temp(old_path)
        for j in range(len(self.paths)):
            if self.paths[j] == old_path:
                self.paths[j] = new_path


# ─── OIIO 内部工具 ───────────────────────────────────────────────────────────


# libpng PNG_FILTER_SUB, as accepted by OIIO's "png:filter" attribute.
_PNG_FILTER_SUB = 16


def _oiio_write(buf: oiio.ImageBuf, path: str) -> bool:
    """将 ImageBuf 写入文件，按扩展名自动推断格式。"""
    try:
        ok = buf.write(path)
        if not ok and buf.has_error:
            err = buf.geterror().strip()
            if err:
                logger.warning(f"_oiio_write error: {err}")
        return ok
    except Exception as e:
        logger.warning(f"_oiio_write exception: {e}")
        return False


def _oiio_new_buf(w: int, h: int, channels: int) -> oiio.ImageBuf:
    """创建指定尺寸的空 ImageBuf。"""
    spec = oiio.ImageSpec(w, h, channels, oiio.UINT8)
    return oiio.ImageBuf(spec)


def _oiio_buf_from_array(arr: np.ndarray) -> oiio.ImageBuf:
    """从 numpy 数组创建 ImageBuf(HWC)。"""
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = arr.shape[:2]
    ch = arr.shape[2] if arr.ndim == 3 else 1
    spec = oiio.ImageSpec(w, h, ch, oiio.UINT8)
    buf = oiio.ImageBuf(spec)
    roi = oiio.ROI(0, w, 0, h, 0, 1)
    buf.set_pixels(roi, arr)
    return buf


# ─── ImageProcessor ───────────────────────────────────────────────────────────


class ImageProcessor:
    """图像处理器

    支持图像缩放、格式转换以及本地旋转/镜像变换，全程使用 OpenImageIO (OIIO)。

    Attributes:
        MAX_DIMENSION: 支持的最大边长 (4096)
        MAX_FILE_SIZE_MB: 最大文件大小 (20MB)
    """

    MAX_DIMENSION: int = 4096
    MAX_FILE_SIZE_MB: int = 20

    # ─── 公开 API ─────────────────────────────────────────────────────────────

    @classmethod
    def get_image_size(cls, filepath: str) -> tuple[int, int] | None:
        """获取图像尺寸"""
        try:
            buf = oiio.ImageBuf(filepath)
            if not buf.initialized:
                err = buf.geterror().strip()
                if err:
                    logger.warning(f"get_image_size failed: {err}")
                return None
            spec = buf.spec()
            return spec.width, spec.height
        except Exception as e:
            logger.warning(f"get_image_size failed: {e}")
            return None

    @classmethod
    def get_file_size_mb(cls, filepath: str) -> float:
        """获取文件大小(MB)"""
        return os.path.getsize(filepath) / (1024 * 1024)

    @classmethod
    def resize_by_max_dimension(
        cls,
        input_path: str,
        output_path: str,
        max_dimension: int | None = None,
    ) -> bool:
        """按最长边缩放图像"""
        if max_dimension is None:
            max_dimension = cls.MAX_DIMENSION

        size = cls.get_image_size(input_path)
        if size is None:
            return False
        w, h = size

        if max(w, h) <= max_dimension:
            return cls._copy_oiio(input_path, output_path)

        scale = max_dimension / max(w, h)
        return cls._resize_oiio(input_path, output_path, int(round(w * scale)), int(round(h * scale)))

    @classmethod
    def compress_by_quality(
        cls,
        input_path: str,
        output_path: str,
        max_size_mb: float | None = None,
        format: ImageFormat | None = None,
    ) -> bool:
        """质量压缩图像

        Args:
            max_size_mb: 目标大小(OIIO 不可控，保留接口兼容)
        """
        out_format = format or cls._detect_format(output_path)
        if out_format not in ("jpg", "jpeg", "png"):
            return cls._copy_file(input_path, output_path)
        return cls._write_oiio(input_path, output_path)

    @classmethod
    def compress_image_to_tempfile(
        cls,
        input_path: str,
        max_dimension: int | None = None,
        max_size_mb: float | None = None,
        format: ImageFormat | None = None,
    ) -> str:
        """压缩图片到临时文件"""
        default_fmt = Path(input_path).suffix.lower().lstrip(".")
        max_dimension = max_dimension or cls.MAX_DIMENSION
        out_fmt = format or cls._detect_format(input_path) or default_fmt

        tmp = tempfile.NamedTemporaryFile(suffix="." + out_fmt, delete=False)
        tmp.close()
        output_path = tmp.name

        try:
            if not cls.resize_by_max_dimension(input_path, output_path, max_dimension):
                cls._copy_file(input_path, output_path)
        except Exception as e:
            logger.warning(f"compress_image_to_tempfile failed: {e}")
            return ""

        return output_path

    @classmethod
    def compress_image(
        cls,
        input_path: str,
        output_path: str | None = None,
        max_dimension: int | None = None,
        max_size_mb: float | None = None,
        format: ImageFormat | None = None,
    ) -> str | None:
        """缩放 + 质量压缩

        Args:
            max_size_mb: 目标大小(OIIO 不可控，保留接口兼容)
        """
        if not output_path:
            output_path = input_path

        intermediate_path = cls.compress_image_to_tempfile(input_path, max_dimension, max_size_mb, format)
        if not intermediate_path:
            return None
        try:
            return shutil.copy2(intermediate_path, output_path)
        finally:
            try:
                os.remove(intermediate_path)
            except OSError:
                pass

    @classmethod
    def convert_format(cls, input_path: str, output_path: str) -> bool:
        """转换图像格式(按 output_path 扩展名自动识别)"""
        target = Path(output_path)
        if Path(input_path).suffix.lower() == ".gif" and target.suffix.lower() == ".png":
            return write_first_video_frame_png(input_path, target)
        return cls._write_oiio(input_path, output_path)

    @classmethod
    def transform_image(
        cls,
        input_path: str,
        output_path: str,
        *,
        rotation: int = 0,
        scale: float = 1.0,
        flip_horizontal: bool = False,
        flip_vertical: bool = False,
        max_dimension: int = 8192,
    ) -> tuple[int, int] | None:
        """Write a transformed RGBA copy and return its ``(width, height)``.

        The input is never overwritten.  Rotation is clockwise and limited to
        quarter turns; scale is applied after geometric orientation.  OIIO's
        resize filter is used for scaled output so local editing does not fall
        back to nearest-neighbour thumbnails.
        """
        if input_path == output_path:
            raise ValueError("Local image transforms cannot overwrite the source")
        if max_dimension <= 0:
            raise ValueError("Maximum image dimension must be positive")
        if not isinstance(rotation, int):
            raise TypeError("Image rotation must be an integer number of degrees")
        if rotation % 90 != 0:
            raise ValueError("Image rotation must be a multiple of 90 degrees")
        source_size = cls.get_image_size(input_path)
        if source_size is None:
            return None
        oriented_size = source_size[::-1] if (rotation // 90) % 2 else source_size
        target_width, target_height = scaled_size(*oriented_size, scale)
        if max(target_width, target_height) > max_dimension:
            return None
        rgba = cls._load_rgba_array(input_path)
        if rgba is None:
            return None

        oriented = transform_rgba_array(
            rgba,
            rotation=rotation,
            flip_horizontal=flip_horizontal,
            flip_vertical=flip_vertical,
        )
        if (target_width, target_height) != (oriented.shape[1], oriented.shape[0]):
            source = _oiio_buf_from_array(oriented)
            resized = _oiio_new_buf(target_width, target_height, oriented.shape[2])
            oiio.ImageBufAlgo.resize(resized, source)
            if resized.has_error:
                logger.warning(f"local image transform resize error: {resized.geterror()}")
                return None
            oriented = np.asarray(resized.get_pixels(oiio.UINT8), dtype=np.uint8)
            oriented = np.ascontiguousarray(oriented)

        if not cls._save_rgba_array(output_path, oriented):
            return None
        return target_width, target_height

    @classmethod
    def adjust_image(
        cls,
        input_path: str,
        output_path: str,
        *,
        brightness: float = 0.0,
        contrast: float = 0.0,
        saturation: float = 0.0,
        highlights: float = 0.0,
        shadows: float = 0.0,
        max_dimension: int | None = None,
    ) -> tuple[int, int] | None:
        """Write a color-adjusted RGBA copy without overwriting the input.

        ``max_dimension`` is intended for interactive previews.  It keeps the
        expensive numpy operation and PNG upload bounded while the user drags
        a control; callers that need the editable result should leave it unset
        so the source resolution is preserved.
        """
        if input_path == output_path:
            raise ValueError("Local image adjustments cannot overwrite the source")
        if max_dimension is not None and max_dimension <= 0:
            raise ValueError("Preview image dimension must be positive")
        rgba = cls._load_rgba_array(input_path, max_dimension=max_dimension)
        if rgba is None:
            return None
        adjusted = adjust_rgba_array(
            rgba,
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            highlights=highlights,
            shadows=shadows,
        )
        if not cls._save_rgba_array(output_path, adjusted):
            return None
        return int(adjusted.shape[1]), int(adjusted.shape[0])

    @classmethod
    def image_histogram(
        cls,
        input_path: str,
        *,
        bins: int = 32,
        max_dimension: int | None = None,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None:
        """Return compact RGB histograms suitable for an inspector preview."""
        if bins <= 0:
            raise ValueError("Histogram bins must be positive")
        rgba = cls._load_rgba_array(input_path, max_dimension=max_dimension)
        if rgba is None:
            return None
        channels: list[tuple[int, ...]] = []
        for channel in range(3):
            counts, _edges = np.histogram(rgba[..., channel], bins=bins, range=(0, 256))
            channels.append(tuple(int(value) for value in counts.tolist()))
        return channels[0], channels[1], channels[2]

    @classmethod
    def png_is_fully_opaque(cls, path: str) -> bool:
        """PNG 是否可视为无透明信息(全不透明)，可安全转为 JPG。"""
        if Path(path).suffix.lower() != ".png":
            return False
        rgba = cls._load_rgba_array(path)
        if rgba is None:
            return False
        if rgba.ndim != 3 or rgba.shape[2] < 4:
            return True
        return bool(np.all(rgba[:, :, 3] == 255))

    @classmethod
    def image_to_base64(
        cls,
        path: str,
        *,
        output_format: Literal["gemini", "raw", "data_url"] = "gemini",
    ) -> dict | str:
        """将图片文件编码为 Base64。

        Args:
            path: 图片路径。
            output_format:
                - gemini: ``{"inline_data": {"mime_type", "data"}}``
                - raw: 纯 base64 字符串
                - data_url: ``data:image/...;base64,...``
        """
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(path)
        mime = guess_image_mime_type(p)
        raw_b64 = base64.b64encode(p.read_bytes()).decode("utf-8")
        size_mb = round(len(raw_b64) / (1024 * 1024), 2)
        logger.info(f"image_to_base64: mime={mime} base64_size_mb={size_mb} path={path}")
        if output_format == "gemini":
            return {"inline_data": {"mime_type": mime, "data": raw_b64}}
        if output_format == "raw":
            return raw_b64
        return f"data:{mime};base64,{raw_b64}"

    @classmethod
    def _total_paths_bytes(cls, paths: Sequence[str]) -> int:
        return sum(os.path.getsize(p) for p in paths if p and os.path.isfile(p))

    @classmethod
    def _current_max_edge(cls, paths: Sequence[str]) -> int:
        m = 0
        for p in paths:
            if not p or not os.path.isfile(p):
                continue
            wh = cls.get_image_size(p)
            if wh:
                m = max(m, max(wh[0], wh[1]))
        return m

    @classmethod
    def _next_resize_target(cls, current_max_edge: int) -> int | None:
        """返回小于 current_max_edge 的下一档最长边目标；无可缩则 None。"""
        for d in _UPLOAD_MAX_DIMENSION_STEPS:
            if current_max_edge > d:
                return d
        return None

    @classmethod
    def prepare_images_for_upload(
        cls,
        paths: Sequence[str | None],
        total_size_limit_bytes: int | None = None,
        per_file_limit_bytes: int | None = None,
        max_long_edge: int | None = None,
    ) -> PreparedUpload:
        """在单文件与总量两级限制下压缩图片(PNG 无透明可转 JPG + 按最长边递减缩放)。

        - 阶段一(传入 per_file_limit_bytes 时)：逐张把超限图片压到单文件限制内，
          对应 OSS PostObject 按单文件拒绝的场景。
        - 阶段二：总量仍超限时按"大图优先"的贪心计划逐步压缩，直到达标。
        - 任一阶段无法达标则抛 ``ValueError``。

        Args:
            paths: 文件路径序列(忽略 None / 空串)。
            total_size_limit_bytes: 总大小上限，默认 20MB。
            per_file_limit_bytes: 单文件上限(如 OSS 的 10MB)，None 表示不限制。
            max_long_edge: 最长边像素上限(上游模型按尺寸拒绝时)，None 表示不限制。

        Returns:
            PreparedUpload: ``paths`` 为与输入**非空路径**同序的结果；``temp_files`` 为临时文件列表。
        """
        total_limit = total_size_limit_bytes if total_size_limit_bytes is not None else cls.MAX_FILE_SIZE_MB * _MB

        ordered: list[str] = []
        for raw in paths:
            if not raw:
                continue
            p = str(Path(raw))
            if not os.path.isfile(p):
                raise FileNotFoundError(p)
            ordered.append(p)

        if not ordered:
            return PreparedUpload(paths=[], temp_files=[])

        # The upstream image endpoints accept only JPEG, PNG, GIF and WebP.
        # Normalize conversion-capable local formats before any size checks so
        # a small BMP/TIFF/EXR cannot bypass compression and be uploaded as
        # invalid raw bytes.  The shared cache preserves the source file and
        # keeps repeated requests inexpensive.
        normalized_ordered: list[str] = []
        try:
            from ..studio.core.media_normalize import normalize_image_reference

            for path in ordered:
                result = normalize_image_reference(path)
                if not result.success or result.path is None:
                    raise ValueError(result.error or f"Unable to normalize image: {path}")
                normalized_ordered.append(str(result.path))
        except ImportError:
            # Keep this utility usable by standalone tooling that does not
            # package the studio modules; its historical OIIO path remains.
            normalized_ordered = list(ordered)
        ordered = normalized_ordered

        worker = _UploadCompressor(cls, ordered)
        initial_snapshot = [{"path": p, "size": os.path.getsize(p), "wh": cls.get_image_size(p)} for p in ordered]
        initial_total = worker.total()

        # 阶段零：像素尺寸限制(体积再小的超长图也会被上游拒绝)
        if max_long_edge and max_long_edge > 0:
            worker.fit_long_edge(max_long_edge)

        # 阶段一：单文件限制
        if per_file_limit_bytes and per_file_limit_bytes > 0:
            worker.shrink_each_file(per_file_limit_bytes)

        # 阶段二：总量限制(大图优先贪心)
        if worker.total() > total_limit:
            worker.shrink_total(total_limit)
        elif not worker.temp_files:
            logger.info(
                "图片总大小未超限，无需压缩: 合计 %.2f MB (限制 %.2f MB)",
                initial_total / _MB,
                total_limit / _MB,
            )
            return PreparedUpload(paths=list(ordered), temp_files=[])

        cls._log_upload_compress_summary(initial_snapshot, worker.paths, initial_total)
        return PreparedUpload(paths=worker.paths, temp_files=worker.temp_files)

    @classmethod
    def _log_upload_compress_summary(
        cls,
        initial_snapshot: list[dict],
        final_paths: list[str],
        initial_total: int,
    ) -> None:
        final_total = cls._total_paths_bytes(final_paths)
        saved = round((1.0 - final_total / initial_total) * 100, 1) if initial_total else 0.0
        logger.info(
            "压缩摘要: 原始合计 %.2f MB -> 压缩后 %.2f MB (节省 %s%%)",
            initial_total / _MB,
            final_total / _MB,
            saved,
        )
        for i, snap in enumerate(initial_snapshot):
            orig_p = snap["path"]
            fin_p = final_paths[i]
            o_sz = snap["size"]
            f_sz = os.path.getsize(fin_p) if os.path.isfile(fin_p) else 0
            o_wh = snap["wh"]
            f_wh = cls.get_image_size(fin_p)
            o_wh_s = f"{o_wh[0]}x{o_wh[1]}" if o_wh else "?"
            f_wh_s = f"{f_wh[0]}x{f_wh[1]}" if f_wh else "?"
            ratio = round((1.0 - f_sz / o_sz) * 100, 1) if o_sz else 0.0
            logger.info(
                "  [%d] %s: %.2f MB (%s) -> %.2f MB (%s) 压缩率 %s%%",
                i,
                Path(orig_p).name,
                o_sz / _MB,
                o_wh_s,
                f_sz / _MB,
                f_wh_s,
                ratio,
            )

    @classmethod
    def split_png_loose_parts(
        cls,
        input_path: str,
        output_dir: str | None = None,
        alpha_threshold: int = 1,
        min_area: int = 1,
        connectivity: int = 8,
    ) -> list[str]:
        """按透明通道松散区域拆分 PNG。

        基于 alpha 连通域进行拆分，返回每个拆分子图的输出路径。
        """
        if connectivity not in (4, 8):
            connectivity = 8
        alpha_threshold = int(np.clip(alpha_threshold, 0, 255))
        min_area = max(1, int(min_area))

        rgba = cls._load_rgba_array(input_path)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
            return []

        alpha_mask = rgba[..., 3] >= alpha_threshold
        if not np.any(alpha_mask):
            return []

        components = cls._find_connected_components(alpha_mask, connectivity)
        components = [comp for comp in components if comp["area"] >= min_area]
        if not components:
            return []

        src_path = Path(input_path)
        out_dir = Path(output_dir) if output_dir else src_path.with_name(f"{src_path.stem}_split")
        out_dir.mkdir(parents=True, exist_ok=True)

        outputs: list[str] = []
        for i, comp in enumerate(components, 1):
            min_x, min_y, max_x, max_y = comp["bbox"]
            ys = comp["ys"]
            xs = comp["xs"]

            cropped = rgba[min_y:max_y + 1, min_x:max_x + 1].copy()
            local_mask = np.zeros((max_y - min_y + 1, max_x - min_x + 1), dtype=bool)
            local_mask[ys - min_y, xs - min_x] = True

            cropped[..., 3][~local_mask] = 0
            cropped[..., :3][~local_mask] = 0

            output_path = out_dir / f"{src_path.stem}_part_{i:03d}.png"
            if cls._save_rgba_array(str(output_path), cropped):
                outputs.append(str(output_path))

        return outputs

    @classmethod
    def split_png_loose_parts_with_meta(
        cls,
        input_path: str,
        output_dir: str | None = None,
        alpha_threshold: int = 1,
        min_area: int = 1,
        connectivity: int = 8,
    ) -> list[dict]:
        """按透明通道松散区域拆分 PNG(同时返回 bbox 元数据)。

        bbox 的坐标系使用 numpy 图像坐标：
        - 左上角为 (0, 0)
        - bbox=(min_x, min_y, max_x, max_y) 且 max_* 为包含值(inclusive)
        """
        if connectivity not in (4, 8):
            connectivity = 8
        alpha_threshold = int(np.clip(alpha_threshold, 0, 255))
        min_area = max(1, int(min_area))

        rgba = cls._load_rgba_array(input_path)
        if rgba is None or rgba.ndim != 3 or rgba.shape[2] < 4:
            return []

        alpha_mask = rgba[..., 3] >= alpha_threshold
        if not np.any(alpha_mask):
            return []

        components = cls._find_connected_components(alpha_mask, connectivity)
        components = [comp for comp in components if comp["area"] >= min_area]
        if not components:
            return []

        src_path = Path(input_path)
        out_dir = Path(output_dir) if output_dir else src_path.with_name(f"{src_path.stem}_split")
        out_dir.mkdir(parents=True, exist_ok=True)

        results: list[dict] = []
        for i, comp in enumerate(components, 1):
            min_x, min_y, max_x, max_y = comp["bbox"]
            ys = comp["ys"]
            xs = comp["xs"]

            cropped = rgba[min_y : max_y + 1, min_x : max_x + 1].copy()
            local_mask = np.zeros((max_y - min_y + 1, max_x - min_x + 1), dtype=bool)
            local_mask[ys - min_y, xs - min_x] = True

            # 清理 bbox 外像素，保证子图只包含该连通域
            cropped[..., 3][~local_mask] = 0
            cropped[..., :3][~local_mask] = 0

            output_path = out_dir / f"{src_path.stem}_part_{i:03d}.png"
            if cls._save_rgba_array(str(output_path), cropped):
                results.append(
                    {
                        "index": i,
                        "output_path": str(output_path),
                        "bbox": (int(min_x), int(min_y), int(max_x), int(max_y)),
                        "area": int(comp["area"]),
                    }
                )

        return results

    @classmethod
    def split_png_loose_parts_batch(
        cls,
        input_paths: Sequence[str],
        output_dir: str | None = None,
        alpha_threshold: int = 1,
        min_area: int = 1,
        connectivity: int = 8,
    ) -> dict[str, list[str]]:
        """批量按透明通道松散区域拆分 PNG。"""
        results: dict[str, list[str]] = {}
        for input_path in input_paths:
            results[input_path] = cls.split_png_loose_parts(
                input_path=input_path,
                output_dir=output_dir,
                alpha_threshold=alpha_threshold,
                min_area=min_area,
                connectivity=connectivity,
            )
        return results

    # ─── OIIO 实现 ────────────────────────────────────────────────────────────

    @classmethod
    def _copy_oiio(cls, input_path: str, output_path: str) -> bool:
        """OIIO 读取再写出(用于无操作保存)"""
        buf = oiio.ImageBuf(input_path)
        if not buf.initialized:
            err = buf.geterror().strip()
            if err:
                logger.warning(f"_copy_oiio: cannot load {input_path}: {err}")
            return cls._copy_file(input_path, output_path)
        return _oiio_write(buf, output_path)

    @classmethod
    def _resize_oiio(cls, input_path: str, output_path: str, new_w: int, new_h: int) -> bool:
        """OIIO 图像缩放"""
        src = oiio.ImageBuf(input_path)
        if not src.initialized:
            err = src.geterror().strip()
            if err:
                logger.warning(f"_resize_oiio: cannot load {input_path}: {err}")
            else:
                logger.warning(f"_resize_oiio: cannot load {input_path}")
            return False

        dst = _oiio_new_buf(new_w, new_h, src.spec().nchannels)
        if not dst.initialized:
            return False

        oiio.ImageBufAlgo.resize(dst, src)
        if dst.has_error:
            logger.warning(f"resize error: {dst.geterror()}")

        return _oiio_write(dst, output_path)

    @classmethod
    def _write_oiio(cls, input_path: str, output_path: str) -> bool:
        """OIIO 读取再写出(用于格式转换或质量压缩)"""
        buf = oiio.ImageBuf(input_path)
        if not buf.initialized:
            err = buf.geterror().strip()
            if err:
                logger.warning(f"_write_oiio: cannot load {input_path}: {err}")
            return cls._copy_file(input_path, output_path)
        return _oiio_write(buf, output_path)

    @classmethod
    def _load_rgba_array(
        cls,
        input_path: str,
        *,
        max_dimension: int | None = None,
    ) -> np.ndarray | None:
        """读取图像为 RGBA uint8 numpy 数组。优先 OIIO，失败回退 Pillow。"""
        if max_dimension is not None and max_dimension <= 0:
            raise ValueError("Preview image dimension must be positive")
        try:
            buf = oiio.ImageBuf(input_path)
            if buf.initialized:
                spec = buf.spec()
                if max_dimension is not None and max(spec.width, spec.height) > max_dimension:
                    scale = max_dimension / max(spec.width, spec.height)
                    target_width, target_height = scaled_size(spec.width, spec.height, scale)
                    resized = oiio.ImageBuf(
                        oiio.ImageSpec(target_width, target_height, spec.nchannels, oiio.UINT8)
                    )
                    oiio.ImageBufAlgo.resize(resized, buf)
                    if resized.has_error:
                        logger.warning(f"_load_rgba_array resize failed: {resized.geterror()}")
                        return None
                    buf = resized
                pixels = np.asarray(buf.get_pixels(oiio.UINT8), dtype=np.uint8)
                if pixels.ndim == 2:
                    pixels = pixels[..., np.newaxis]
                if pixels.ndim == 3:
                    if pixels.shape[2] == 4:
                        return np.ascontiguousarray(pixels)
                    if pixels.shape[2] == 3:
                        alpha = np.full((pixels.shape[0], pixels.shape[1], 1), 255, dtype=np.uint8)
                        return np.ascontiguousarray(np.concatenate([pixels, alpha], axis=2))
                    if pixels.shape[2] == 1:
                        rgb = np.repeat(pixels, 3, axis=2)
                        alpha = np.full((pixels.shape[0], pixels.shape[1], 1), 255, dtype=np.uint8)
                        return np.ascontiguousarray(np.concatenate([rgb, alpha], axis=2))
                    if pixels.shape[2] > 4:
                        return np.ascontiguousarray(pixels[..., :4])
        except Exception as e:
            logger.warning(f"_load_rgba_array oiio failed: {e}")

        try:
            from PIL import Image

            with Image.open(input_path) as im:
                converted = im.convert("RGBA")
                if max_dimension is not None and max(converted.size) > max_dimension:
                    converted.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
                return np.array(converted, dtype=np.uint8)
        except Exception as e:
            logger.warning(f"_load_rgba_array pillow fallback failed: {e}")
            return None

    @classmethod
    def _save_rgba_array(cls, output_path: str, rgba: np.ndarray) -> bool:
        """保存 RGBA 数组为 PNG。优先 OIIO，失败回退 Pillow。"""
        try:
            buf = _oiio_buf_from_array(rgba)
            if _oiio_write(buf, output_path):
                return True
        except Exception as e:
            logger.warning(f"_save_rgba_array oiio failed: {e}")

        try:
            from PIL import Image

            Image.fromarray(rgba, mode="RGBA").save(output_path, format="PNG")
            return True
        except Exception as e:
            logger.warning(f"_save_rgba_array pillow fallback failed: {e}")
            return False

    @classmethod
    def _load_straight_rgba_array(cls, input_path: str) -> np.ndarray | None:
        """Read SDR pixels without OIIO's implicit alpha premultiplication."""
        source = None
        try:
            config = oiio.ImageSpec()
            config.attribute("oiio:UnassociatedAlpha", 1)
            source = oiio.ImageInput.open(input_path, config)
            if source is None:
                return None
            pixels = np.asarray(source.read_image(oiio.UINT8), dtype=np.uint8)
            if pixels.ndim == 2:
                pixels = pixels[..., np.newaxis]
            if pixels.ndim != 3:
                return None
            channels = pixels.shape[2]
            if channels == 4:
                return np.ascontiguousarray(pixels)
            if channels == 3:
                alpha = np.full((*pixels.shape[:2], 1), 255, dtype=np.uint8)
                return np.ascontiguousarray(np.concatenate((pixels, alpha), axis=2))
            if channels == 2:
                return np.ascontiguousarray(np.concatenate((np.repeat(pixels[..., :1], 3, axis=2),
                                                              pixels[..., 1:2]), axis=2))
            if channels == 1:
                alpha = np.full((*pixels.shape[:2], 1), 255, dtype=np.uint8)
                return np.ascontiguousarray(np.concatenate((np.repeat(pixels, 3, axis=2), alpha), axis=2))
            return None
        except Exception as error:
            logger.warning(f"_load_straight_rgba_array failed: {error}")
            return None
        finally:
            if source is not None:
                source.close()

    @classmethod
    def _save_straight_rgba_array(cls, output_path: str, rgba: np.ndarray, *, compression: int | None = None) -> bool:
        """Write uint8 RGBA as straight-alpha PNG without changing edge colors."""
        if (not isinstance(rgba, np.ndarray) or rgba.dtype != np.uint8
                or rgba.ndim != 3 or rgba.shape[2] != 4):
            return False
        try:
            buffer = _oiio_buf_from_array(rgba)
            spec = buffer.specmod()
            spec.attribute("oiio:UnassociatedAlpha", 1)
            if compression is not None:
                spec.attribute("png:compressionLevel", int(compression))
                # The SUB filter alone keeps the same size at low levels but
                # skips libpng's adaptive filter search, the dominant cost.
                spec.attribute("png:filter", _PNG_FILTER_SUB)
            return _oiio_write(buffer, output_path)
        except Exception as error:
            logger.warning(f"_save_straight_rgba_array failed: {error}")
            return False

    @classmethod
    def _find_connected_components(cls, mask: np.ndarray, connectivity: int) -> list[dict]:
        """在二值掩码上做连通域标记。"""
        h, w = mask.shape
        visited = np.zeros((h, w), dtype=bool)
        components: list[dict] = []
        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if connectivity == 8:
            neighbors.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])

        for y in range(h):
            for x in range(w):
                if not mask[y, x] or visited[y, x]:
                    continue

                stack = [(y, x)]
                visited[y, x] = True
                ys: list[int] = []
                xs: list[int] = []
                min_y = max_y = y
                min_x = max_x = x

                while stack:
                    cy, cx = stack.pop()
                    ys.append(cy)
                    xs.append(cx)
                    min_y = min(min_y, cy)
                    max_y = max(max_y, cy)
                    min_x = min(min_x, cx)
                    max_x = max(max_x, cx)

                    for dy, dx in neighbors:
                        ny = cy + dy
                        nx = cx + dx
                        if ny < 0 or ny >= h or nx < 0 or nx >= w:
                            continue
                        if visited[ny, nx] or not mask[ny, nx]:
                            continue
                        visited[ny, nx] = True
                        stack.append((ny, nx))

                components.append(
                    {
                        "bbox": (min_x, min_y, max_x, max_y),
                        "ys": np.asarray(ys, dtype=np.int32),
                        "xs": np.asarray(xs, dtype=np.int32),
                        "area": len(xs),
                    }
                )

        return components

    # ─── 工具方法 ─────────────────────────────────────────────────────────────

    @classmethod
    def _detect_format(cls, filepath: str) -> ImageFormat | None:
        """根据文件扩展名推断格式"""
        ext = Path(filepath).suffix.lower().lstrip(".")
        if ext in ("jpg", "jpeg", "png"):
            return ext  # type: ignore
        return None

    @classmethod
    def _copy_file(cls, src: str, dst: str) -> bool:
        try:
            shutil.copy2(src, dst)
            return True
        except Exception as e:
            logger.warning(f"_copy_file failed: {e}")
            return False


# ─── 测试 ───────────────────────────────────────────────────────────────────


class ImageProcessorTests:
    """ImageProcessor 单元测试(仅在直接运行本文件时执行)"""

    @staticmethod
    def _create_test_image(
        output_path: str,
        width: int = 512,
        height: int = 512,
        channels: int = 3,
        pattern: str = "gradient",
    ) -> str:
        """生成测试用图片(纯 OIIO)"""
        if pattern == "gradient":
            row = np.linspace(0, 255, width, dtype=np.uint8)
            pixels = np.stack([row] * height, axis=0)
            if channels == 3:
                pixels = np.stack([pixels, pixels * 0, pixels * 0], axis=-1)
            else:
                alpha = np.full((height, width), 255, dtype=np.uint8)
                pixels = np.stack([pixels, pixels * 0, pixels * 0, alpha], axis=-1)
        elif pattern == "random":
            pixels = np.random.randint(0, 256, (height, width, channels), dtype=np.uint8)
        else:
            color = [200, 100, 50, 255][:channels]
            pixels = np.full((height, width, channels), color, dtype=np.uint8)

        buf = _oiio_buf_from_array(pixels)
        _oiio_write(buf, output_path)
        return output_path

    @classmethod
    def run(cls) -> bool:
        """运行全部测试"""
        test_dir = tempfile.mkdtemp(prefix="image_processor_test_")
        print(f"[TEST] temp dir: {test_dir}")

        def pass_(condition: bool, msg: str) -> None:
            if not condition:
                raise AssertionError(f"FAILED: {msg}")
            print(f"  PASS  {msg}")

        def pass_equal(a, b, msg: str) -> None:
            if a != b:
                raise AssertionError(f"FAILED: {msg}  ({a!r} != {b!r})")
            print(f"  PASS  {msg}  ({a!r} == {b!r})")

        def pass_exists(path: str, msg: str) -> None:
            if not os.path.exists(path):
                raise AssertionError(f"FAILED: {msg}  (file not found: {path})")
            print(f"  PASS  {msg}  ({os.path.basename(path)})")

        try:
            # test_get_image_size
            print("\n=== test_get_image_size ===")
            img_1k = os.path.join(test_dir, "img_1k.png")
            cls._create_test_image(img_1k, 1024, 768, channels=3, pattern="gradient")
            w, h = ImageProcessor.get_image_size(img_1k)
            pass_equal(w, 1024, "width")
            pass_equal(h, 768, "height")

            # test_get_file_size_mb
            print("\n=== test_get_file_size_mb ===")
            size_mb = ImageProcessor.get_file_size_mb(img_1k)
            pass_(0 < size_mb < 5, f"file size reasonable ({size_mb:.3f} MB)")

            # test_resize_downscale
            print("\n=== test_resize_downscale ===")
            img_8k = os.path.join(test_dir, "img_8k.png")
            cls._create_test_image(img_8k, 8192, 4096, channels=3, pattern="random")
            out = os.path.join(test_dir, "resized.png")
            ok = ImageProcessor.resize_by_max_dimension(img_8k, out, max_dimension=4096)
            pass_(ok, "resize returns True")
            pass_exists(out, "output file created")
            w2, h2 = ImageProcessor.get_image_size(out)
            pass_equal(max(w2, h2), 4096, "longest side == 4096")

            # test_resize_noop
            print("\n=== test_resize_noop ===")
            img_small = os.path.join(test_dir, "img_small.png")
            cls._create_test_image(img_small, 512, 512, channels=3, pattern="solid")
            out_small = os.path.join(test_dir, "small_noop.png")
            ok = ImageProcessor.resize_by_max_dimension(img_small, out_small, max_dimension=4096)
            pass_(ok, "noop returns True")
            w3, h3 = ImageProcessor.get_image_size(out_small)
            pass_equal(w3, 512, "width unchanged")
            pass_equal(h3, 512, "height unchanged")

            # test_compress_jpg
            print("\n=== test_compress_jpg ===")
            large_jpg = os.path.join(test_dir, "large.jpg")
            cls._create_test_image(large_jpg, 2048, 2048, channels=3, pattern="random")
            out_jpg = os.path.join(test_dir, "compressed.jpg")
            ok = ImageProcessor.compress_by_quality(large_jpg, out_jpg, max_size_mb=0.5)
            pass_(ok, "compress returns True")
            pass_exists(out_jpg, "compressed file created")
            sz_jpg = ImageProcessor.get_file_size_mb(out_jpg)
            pass_(0 < sz_jpg < 20, f"JPG size reasonable ({sz_jpg:.2f} MB)")

            # test_compress_png
            print("\n=== test_compress_png ===")
            large_png = os.path.join(test_dir, "large.png")
            cls._create_test_image(large_png, 2048, 2048, channels=4, pattern="gradient")
            out_png = os.path.join(test_dir, "compressed.png")
            ok = ImageProcessor.compress_by_quality(large_png, out_png, max_size_mb=2.0)
            pass_(ok, "PNG compress returns True")
            pass_exists(out_png, "compressed file created")

            # test_compress_image_pipeline
            print("\n=== test_compress_image_pipeline ===")
            huge_png = os.path.join(test_dir, "huge.png")
            cls._create_test_image(huge_png, 8192, 8192, channels=3, pattern="random")
            out_pipeline = os.path.join(test_dir, "pipeline_out.png")
            result = ImageProcessor.compress_image(huge_png, output_path=out_pipeline, max_dimension=4096, max_size_mb=5.0)
            pass_(result is not None, "returns output path")
            pass_exists(result, "pipeline output exists")
            w_final, h_final = ImageProcessor.get_image_size(result)
            pass_equal(max(w_final, h_final), 4096, "longest side == 4096")
            # OIIO PNG 压缩不可控，仅验证文件存在
            pass_(ImageProcessor.get_file_size_mb(result) < 50, f"output < 50 MB ({ImageProcessor.get_file_size_mb(result):.2f} MB)")

            # test_convert_format
            print("\n=== test_convert_format ===")
            src_png = os.path.join(test_dir, "src_for_convert.png")
            cls._create_test_image(src_png, 512, 512, channels=3, pattern="solid")
            out_jpg2 = os.path.join(test_dir, "converted.jpg")
            ok = ImageProcessor.convert_format(src_png, out_jpg2)
            pass_(ok, "PNG->JPG returns True")
            pass_exists(out_jpg2, "JPG file created")

            out_png2 = os.path.join(test_dir, "converted_back.png")
            ok = ImageProcessor.convert_format(out_jpg2, out_png2)
            pass_(ok, "JPG->PNG returns True")
            pass_exists(out_png2, "PNG file created")

            # test_nonexistent
            print("\n=== test_nonexistent_file ===")
            size = ImageProcessor.get_image_size("/__nonexistent_12345__.png")
            pass_equal(size, None, "nonexistent returns None")

            # test_split_png_loose_parts
            print("\n=== test_split_png_loose_parts ===")
            split_src = os.path.join(test_dir, "split_src.png")
            arr = np.zeros((80, 80, 4), dtype=np.uint8)
            arr[5:20, 5:20, :3] = [255, 0, 0]
            arr[5:20, 5:20, 3] = 255
            arr[40:60, 45:70, :3] = [0, 255, 0]
            arr[40:60, 45:70, 3] = 255
            _oiio_write(_oiio_buf_from_array(arr), split_src)
            split_out = ImageProcessor.split_png_loose_parts(split_src)
            pass_equal(len(split_out), 2, "split into 2 parts")
            for p in split_out:
                pass_exists(p, "split output exists")

            # test_split_empty
            print("\n=== test_split_empty ===")
            split_empty = os.path.join(test_dir, "split_empty.png")
            empty_arr = np.zeros((32, 32, 4), dtype=np.uint8)
            _oiio_write(_oiio_buf_from_array(empty_arr), split_empty)
            empty_out = ImageProcessor.split_png_loose_parts(split_empty)
            pass_equal(len(empty_out), 0, "empty alpha returns empty list")

            # test_split_min_area
            print("\n=== test_split_min_area ===")
            split_noise = os.path.join(test_dir, "split_noise.png")
            noise_arr = np.zeros((32, 32, 4), dtype=np.uint8)
            noise_arr[2, 2] = [255, 255, 255, 255]
            noise_arr[10:20, 10:20] = [255, 100, 100, 255]
            _oiio_write(_oiio_buf_from_array(noise_arr), split_noise)
            noise_out = ImageProcessor.split_png_loose_parts(split_noise, min_area=10)
            pass_equal(len(noise_out), 1, "small noise removed by min_area")

            # test_split_batch
            print("\n=== test_split_batch ===")
            batch = ImageProcessor.split_png_loose_parts_batch([split_src, split_empty])
            pass_equal(len(batch.keys()), 2, "batch returns all inputs")
            pass_equal(len(batch[split_src]), 2, "batch split_src parts")
            pass_equal(len(batch[split_empty]), 0, "batch split_empty parts")

            print("\n" + "=" * 60)
            print("ALL TESTS PASSED")
            print("=" * 60)
            return True

        except Exception as e:
            print(f"\nTEST FAILED: {e}")
            import traceback

            traceback.print_exc()
            return False

        finally:
            shutil.rmtree(test_dir, ignore_errors=True)
            print(f"\n[TEST] cleaned: {test_dir}")


def register():
    pass


def unregister():
    pass


if __name__ == "__main__":
    ImageProcessorTests.run()
