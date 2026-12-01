"""本地图片复核工具 (blender.inspect): 把已保存的图片内联给模型, 逐像素校验裁剪。

制作角色常用 run_python 把切片、最近邻放大副本写到磁盘, 但工具结果只有路径;
复核角色又不能运行 Python。这两个只读工具让任意角色 (含复核 fork) 直接看到图片
本身、并用确定的像素比较代替目测:

- inspect_local_images: 读取 1..N 张本地图片, 经 runtime.pack_image 缩到模型可用
  体积后作为图片内容返回, 并报告原始尺寸。
- verify_image_crop: 校验裁剪图是否等于源图指定矩形 (可选整数倍最近邻放大),
  报告尺寸、差异像素数、首个差异坐标与最大通道差。

只读取允许根目录内的图片: 绑定工作区、当前 .blend 所在目录、场景渲染输出目录、
Blender 临时目录与系统临时目录 (run_python 的常见落盘处)。其余路径给出可用根目录。
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ...mcp import MCPImage
from . import runtime
from .json_types import JsonObject, JsonValue
from .spec import (
    INSPECT_ACTION,
    ToolContext,
    ToolOutcome,
    ToolSpec,
    boolean_param,
    int_arg,
    integer_param,
    object_schema,
    string_param,
)

INSPECT_LOCAL_IMAGES = "inspect_local_images"
VERIFY_IMAGE_CROP = "verify_image_crop"

MAX_IMAGES_PER_CALL = 6
MAX_CROP_SCALE = 64
_MISMATCH_SAMPLES = 5

_SIZE_LIMIT_DESCRIPTION = (
    "Upper bound in bytes for each returned image; larger images are downscaled until "
    f"they fit. 0 = default ({runtime.MAX_IMAGE_BYTES}). Values below "
    f"{runtime.MIN_IMAGE_BYTES_LIMIT} are raised to that minimum."
)


def blender_image_roots() -> list[Path]:
    """主线程调用: Blender 侧允许读取的目录 (.blend 目录、渲染输出目录、Blender 临时目录)。"""
    import bpy  # Blender 专有, 惰性

    roots: list[Path] = []
    if bpy.app.tempdir:
        roots.append(Path(bpy.app.tempdir))
    if bpy.data.filepath:
        roots.append(Path(bpy.data.filepath).parent)
    scene = bpy.context.scene
    if scene is not None and scene.render.filepath:
        output = Path(bpy.path.abspath(scene.render.filepath))
        roots.append(output if output.is_dir() else output.parent)
    return roots


def allowed_image_roots(workspace_root: Path | None, blender_roots: Sequence[Path]) -> list[Path]:
    """去重后的允许根目录: 工作区、Blender 目录与系统临时目录。"""
    candidates = [*([workspace_root] if workspace_root is not None else []), *blender_roots]
    candidates.append(Path(tempfile.gettempdir()))
    roots: list[Path] = []
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved not in roots:
            roots.append(resolved)
    return roots


def resolve_image_path(raw: str, roots: Sequence[Path], label: str) -> Path | str:
    """返回允许根目录内存在的图片绝对路径, 或错误文案 (str)。纯函数, 便于单测。"""
    text = raw.strip()
    if not text:
        return f"{label} must not be empty"
    candidate = Path(text)
    if not candidate.is_absolute():
        return f"{label} must be an absolute path (got '{text}')"
    if candidate.suffix.lower() not in runtime.IMAGE_SUFFIXES:
        return f"{label} must be an image file ({', '.join(runtime.IMAGE_SUFFIXES)}); got '{candidate.name}'"
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        return f"{label} could not be resolved: {exc}"
    if not any(resolved.is_relative_to(root) for root in roots):
        allowed = ", ".join(str(root) for root in roots) or "(none)"
        return f"{label} '{resolved}' is outside the readable folders: {allowed}"
    if not resolved.is_file():
        return f"{label} '{resolved}' does not exist"
    return resolved


def _roots(context: ToolContext) -> list[Path]:
    return allowed_image_roots(context.workspace_root, blender_image_roots())


def _string_list(value: JsonValue) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def inspect_local_images(args: JsonObject, context: ToolContext) -> ToolOutcome:
    """Return saved local images as image content, in the order given."""
    paths = _string_list(args.get("paths"))
    if not paths:
        return ToolOutcome.error("paths must list at least one image path")
    if len(paths) > MAX_IMAGES_PER_CALL:
        return ToolOutcome.error(f"paths lists {len(paths)} images; send at most {MAX_IMAGES_PER_CALL} per call")
    roots = _roots(context)
    resolved: list[Path] = []
    for index, raw in enumerate(paths):
        path = resolve_image_path(raw, roots, f"paths[{index}]")
        if isinstance(path, str):
            return ToolOutcome.error(path)
        resolved.append(path)
    size_limit = runtime.image_size_limit(int_arg(args, "size_limit_in_bytes"))
    ops = runtime.image_ops()
    images: list[MCPImage] = []
    lines: list[str] = []
    for index, path in enumerate(resolved, start=1):
        original = ops.get_image_size(str(path))
        if original is None:
            return ToolOutcome.error(f"{INSPECT_LOCAL_IMAGES}: could not read image {path}")
        with tempfile.TemporaryDirectory(prefix="bas_local_image_") as tmp:
            packed = runtime.pack_image(path, size_limit=size_limit, ops=ops, work_dir=Path(tmp))
        if isinstance(packed, str):
            return ToolOutcome.error(f"{INSPECT_LOCAL_IMAGES}: {packed}")
        image, sent_text = packed
        images.append(image)
        lines.append(f"Image {index}: {path} (original {original[0]}x{original[1]} px; sent {sent_text})")
    note = (
        "Images are attached in this order. A downscaled copy is not pixel-exact; "
        f"use {VERIFY_IMAGE_CROP} to compare pixels."
    )
    return ToolOutcome(text="\n".join([*lines, note]), images=tuple(images))


def load_rgba(path: Path) -> np.ndarray | None:
    """默认像素读取: RGBA uint8, 行 0 为图片顶部; 惰性导入 (image_processor 依赖 OpenImageIO)。"""
    from .....utils.image_processor import ImageProcessor

    return ImageProcessor._load_rgba_array(str(path))


def compare_crop(
    source: np.ndarray,
    crop: np.ndarray,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    scale: int,
    tolerance: int,
) -> JsonObject:
    """比较 crop 与 source[y:y+height, x:x+width] (按 scale 最近邻放大); 纯函数。"""
    source_height, source_width = int(source.shape[0]), int(source.shape[1])
    expected_size = [width * scale, height * scale]
    crop_size = [int(crop.shape[1]), int(crop.shape[0])]
    report: JsonObject = {
        "source_size": [source_width, source_height],
        "crop_size": crop_size,
        "expected_crop_size": expected_size,
        "rect": {"x": x, "y": y, "width": width, "height": height},
        "scale": scale,
        "tolerance": tolerance,
    }
    problems: list[JsonValue] = []
    if x + width > source_width or y + height > source_height:
        problems.append(
            f"rect reaches ({x + width}, {y + height}) but the source is {source_width}x{source_height} px"
        )
    if crop_size != expected_size:
        problems.append(f"crop is {crop_size[0]}x{crop_size[1]} px; expected {expected_size[0]}x{expected_size[1]} px")
    if problems:
        report["match"] = False
        report["problems"] = problems
        return report
    expected = source[y:y + height, x:x + width]
    if scale > 1:
        expected = np.repeat(np.repeat(expected, scale, axis=0), scale, axis=1)
    difference = np.abs(expected.astype(np.int16) - crop.astype(np.int16))
    per_pixel = difference.max(axis=2)
    mismatched = np.argwhere(per_pixel > tolerance)
    total = int(per_pixel.size)
    report["mismatched_pixels"] = int(mismatched.shape[0])
    report["total_pixels"] = total
    report["max_channel_difference"] = int(difference.max()) if total else 0
    report["match"] = mismatched.shape[0] == 0
    if mismatched.shape[0]:
        samples: list[JsonValue] = []
        for row, column in mismatched[:_MISMATCH_SAMPLES]:
            samples.append({
                "crop_xy": [int(column), int(row)],
                "source_xy": [x + int(column) // scale, y + int(row) // scale],
                "expected_rgba": [int(value) for value in expected[row, column]],
                "actual_rgba": [int(value) for value in crop[row, column]],
            })
        report["first_mismatches"] = samples
    return report


def verify_image_crop(args: JsonObject, context: ToolContext) -> ToolOutcome:
    """Compare a saved crop (optionally nearest-neighbor upscaled) with its source rectangle."""
    roots = _roots(context)
    source_path = resolve_image_path(str(args["source_path"]), roots, "source_path")
    if isinstance(source_path, str):
        return ToolOutcome.error(source_path)
    crop_path = resolve_image_path(str(args["crop_path"]), roots, "crop_path")
    if isinstance(crop_path, str):
        return ToolOutcome.error(crop_path)
    source = load_rgba(source_path)
    if source is None:
        return ToolOutcome.error(f"{VERIFY_IMAGE_CROP}: could not read source image {source_path}")
    crop = load_rgba(crop_path)
    if crop is None:
        return ToolOutcome.error(f"{VERIFY_IMAGE_CROP}: could not read crop image {crop_path}")
    report = compare_crop(
        source,
        crop,
        x=int_arg(args, "x"),
        y=int_arg(args, "y"),
        width=int_arg(args, "width"),
        height=int_arg(args, "height"),
        scale=int_arg(args, "scale"),
        tolerance=int_arg(args, "tolerance"),
    )
    report["source_path"] = str(source_path)
    report["crop_path"] = str(crop_path)
    verdict = "matches" if report["match"] else "does NOT match"
    text = f"Crop {crop_path.name} {verdict} source {source_path.name} at the given rectangle."
    if not args.get("return_crop_image"):
        return ToolOutcome(data=report, text=text)
    size_limit = runtime.image_size_limit(0)
    with tempfile.TemporaryDirectory(prefix="bas_crop_check_") as tmp:
        packed = runtime.pack_image(crop_path, size_limit=size_limit, work_dir=Path(tmp))
    if isinstance(packed, str):
        return ToolOutcome(data=report, text=f"{text}\nCrop image not attached: {packed}")
    image, sent_text = packed
    return ToolOutcome(data=report, text=f"{text}\nCrop image attached ({sent_text}).", images=(image,))


_PATHS_PARAM: dict[str, object] = {
    "type": "array",
    "description": (
        "Absolute paths of saved images (PNG, JPEG or WebP), e.g. files written by "
        "run_python. They must be inside the bound workspace, the .blend file's folder, "
        "the scene's render output folder, or Blender's or the system's temporary folder."
    ),
    "items": {"type": "string"},
    "minItems": 1,
    "maxItems": MAX_IMAGES_PER_CALL,
}

_COORDINATE_LIMIT = 1 << 20


SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=INSPECT_LOCAL_IMAGES,
        description=(
            "Look at images already saved on disk: returns each image itself inline (not "
            "just its path), downscaled to fit the byte limit, with its original pixel "
            f"size. Up to {MAX_IMAGES_PER_CALL} images per call. Use it to review slices, "
            "upscaled copies, renders or comparison images written by run_python; an HTML "
            "page is not a substitute, look at the images. Read-only."
        ),
        parameters=object_schema(
            {
                "paths": _PATHS_PARAM,
                "size_limit_in_bytes": integer_param(
                    _SIZE_LIMIT_DESCRIPTION,
                    minimum=0,
                    maximum=runtime.MAX_IMAGE_BYTES_LIMIT,
                    default=0,
                ),
            },
            required=["paths"],
        ),
        action=INSPECT_ACTION,
        handler=inspect_local_images,
        approval_title="View saved images",
    ),
    ToolSpec(
        name=VERIFY_IMAGE_CROP,
        description=(
            "Check pixel by pixel that a saved crop equals a rectangle of a saved source "
            "image, optionally nearest-neighbor upscaled by an integer scale. Coordinates "
            "are source pixels with (0, 0) at the top-left. Reports the source, crop and "
            "expected sizes, whether the rectangle fits the source, the number of "
            "mismatched pixels, the first mismatches with source coordinates and RGBA "
            "values, and the largest channel difference. Same readable folders as "
            "inspect_local_images. Read-only."
        ),
        parameters=object_schema(
            {
                "source_path": string_param("Absolute path of the source image."),
                "crop_path": string_param("Absolute path of the crop (or upscaled crop) to check."),
                "x": integer_param("Left edge of the rectangle in source pixels.", minimum=0, maximum=_COORDINATE_LIMIT),
                "y": integer_param("Top edge of the rectangle in source pixels.", minimum=0, maximum=_COORDINATE_LIMIT),
                "width": integer_param("Rectangle width in source pixels.", minimum=1, maximum=_COORDINATE_LIMIT),
                "height": integer_param("Rectangle height in source pixels.", minimum=1, maximum=_COORDINATE_LIMIT),
                "scale": integer_param(
                    "Integer nearest-neighbor upscale factor applied to the crop; 1 = plain crop.",
                    minimum=1,
                    maximum=MAX_CROP_SCALE,
                    default=1,
                ),
                "tolerance": integer_param(
                    "Largest allowed per-channel difference (0-255); 0 = exact.",
                    minimum=0,
                    maximum=255,
                    default=0,
                ),
                "return_crop_image": boolean_param(
                    "Also attach the crop image itself to the result.", default=False
                ),
            },
            required=["source_path", "crop_path", "x", "y", "width", "height"],
        ),
        action=INSPECT_ACTION,
        handler=verify_image_crop,
        approval_title="Verify image crop",
    ),
)


__all__ = [
    "INSPECT_LOCAL_IMAGES",
    "MAX_IMAGES_PER_CALL",
    "SPECS",
    "VERIFY_IMAGE_CROP",
    "allowed_image_roots",
    "blender_image_roots",
    "compare_crop",
    "inspect_local_images",
    "load_rgba",
    "resolve_image_path",
    "verify_image_crop",
]
