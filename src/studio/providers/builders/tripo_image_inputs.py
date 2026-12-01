"""Shape reference images for Tripo ``generation/image-to-image``.

Tripo recommends PNG and JPEG for ``input`` / ``inputs``; WebP is rejected on
some provider routes, so it is sent as a PNG copy. Each image must also have
both sides of at least 14 px, an aspect ratio within [1:3, 3:1] and at most
6000 x 6000 pixels in total: shape violations are refused before uploading,
larger images are downscaled into a temporary copy.
"""

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ...core.media_normalize import image_dimensions, normalize_png_jpeg_reference
from ....i18n import _T
from ....utils.image_processor import ImageProcessor

TRIPO_MAX_INPUT_PIXELS = 6000 * 6000
TRIPO_MIN_INPUT_SIDE = 14
TRIPO_MAX_INPUT_ASPECT = 3


@dataclass(frozen=True)
class TripoInputs:
    """按提交顺序交给上传的参考图, 以及上传结束后要删除的缩小副本。"""

    paths: list[str]
    temp_files: list[str]


def prepare_tripo_inputs(image_paths: list[str]) -> TripoInputs:
    """整理成 Tripo 可收的参考图: PNG / JPEG, 边长与宽高比合规, 总像素超限的换成等比缩小的副本。"""
    paths = png_jpeg_paths(image_paths)
    for path in paths:
        check_input_shape(path)
    fitted: list[str] = []
    temp_files: list[str] = []
    try:
        for path in paths:
            fitted_path = _fit_pixel_budget(path)
            if fitted_path != path:
                temp_files.append(fitted_path)
            fitted.append(fitted_path)
    except Exception:
        remove_files(temp_files)
        raise
    return TripoInputs(fitted, temp_files)


def png_jpeg_paths(image_paths: list[str]) -> list[str]:
    """按原顺序返回 PNG / JPEG 参考图; WebP 等格式换成缓存里的 PNG 副本, 其余保持原路径。"""
    paths: list[str] = []
    for path in image_paths:
        result = normalize_png_jpeg_reference(path)
        if not result.success or result.path is None:
            raise ValueError(result.error)
        paths.append(str(result.path) if result.converted else path)
    return paths


def check_input_shape(path: str) -> None:
    """边长或宽高比超出 Tripo 限制时拒绝; 读不出尺寸时交给 Tripo 判断。"""
    size = image_dimensions(path)
    if size is None:
        return
    width, height = size
    if min(width, height) < TRIPO_MIN_INPUT_SIDE:
        raise ValueError(
            _T("Reference image '{name}' is {width}x{height}; Tripo needs both sides to be at least {minimum} px.").format(
                name=Path(path).name, width=width, height=height, minimum=TRIPO_MIN_INPUT_SIDE
            )
        )
    if max(width, height) > TRIPO_MAX_INPUT_ASPECT * min(width, height):
        raise ValueError(
            _T("Reference image '{name}' is {width}x{height}; Tripo accepts aspect ratios from 1:3 to 3:1.").format(
                name=Path(path).name, width=width, height=height
            )
        )


def remove_files(paths: list[str]) -> None:
    """尽力删除临时文件, 已不存在或删不掉的忽略。"""
    for path in paths:
        try:
            os.remove(path)
        except OSError:
            pass


def _fit_pixel_budget(path: str) -> str:
    """总像素超过 Tripo 上限时返回等比缩小的临时副本, 否则原样返回。"""
    size = image_dimensions(path)
    if size is None or size[0] * size[1] <= TRIPO_MAX_INPUT_PIXELS:
        return path
    width, height = size
    # 缩放器对短边四舍五入, 长边少取 1px 使乘积仍在上限内(宽高比已限制在 3:1 以内)
    max_edge = math.floor(max(width, height) * math.sqrt(TRIPO_MAX_INPUT_PIXELS / (width * height))) - 1
    handle, target = tempfile.mkstemp(prefix="tripo_ref_", suffix=Path(path).suffix)
    os.close(handle)
    if not ImageProcessor.resize_by_max_dimension(path, target, max_edge):
        remove_files([target])
        raise ValueError(
            _T("Could not downscale reference image '{name}' to Tripo's 36 MP limit.").format(name=Path(path).name)
        )
    return target
