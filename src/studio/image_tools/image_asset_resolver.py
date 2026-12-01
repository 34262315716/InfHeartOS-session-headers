from __future__ import annotations

import threading

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import bpy

from ..core.image_asset import ImageAsset, ImageSource
from ...utils.render import RenderType, BlenderRenderHelper, capture_render_context

from ...logger import logger


@dataclass(frozen=True)
class _ResolveRequest:
    source_type: ImageSource
    path: str
    render_type: RenderType
    frame: int | None
    context: dict[str, object] | None
    viewport: bool


def resolve_image_asset_path_async(
    image: ImageAsset,
    on_success: Callable[[str], None],
    on_error: Callable[[str], None],
    *,
    viewport: bool = False,
) -> None:
    """异步解析 ImageAsset 为可直接使用的本地图片路径。

    回调运行在线程中；调用方如需操作 Blender UI/数据，应自行切回主线程。
    ``viewport`` 让快速渲染使用当前视口视角，默认使用场景相机。
    """
    try:
        request = _build_request(image, viewport)
    except Exception as exc:
        on_error(str(exc))
        return

    def _job() -> None:
        try:
            resolved_path = _resolve_request(request)
        except Exception as exc:
            logger.error("resolve_image_asset_path_async failed: %s", exc)
            on_error(str(exc))
            return
        on_success(resolved_path)

    threading.Thread(target=_job, daemon=True).start()


def _build_request(image: ImageAsset, viewport: bool) -> _ResolveRequest:
    source_type = image.source_type
    render_type = image.render_type
    frame = image.frame if source_type == ImageSource.FRAME else None
    path = ""
    context = None

    if source_type.is_render_source:
        if render_type == RenderType.NO:
            render_type = RenderType.FAST_RENDER if source_type == ImageSource.FRAME else RenderType.CAMERA_RENDER
        try:
            context = capture_render_context()
        except Exception as exc:
            raise RuntimeError(f"Failed to capture Blender context: {exc}") from exc
    else:
        path = _normalize_path(image.path)

    return _ResolveRequest(
        source_type=source_type,
        path=path,
        render_type=render_type,
        frame=frame,
        context=context,
        viewport=viewport,
    )


def _resolve_request(request: _ResolveRequest) -> str:
    if request.source_type.is_render_source:
        if request.context is None:
            raise RuntimeError("Missing Blender context for render source")
        helper = BlenderRenderHelper()
        resolved_path = helper.render(
            request.render_type,
            request.context,
            frame=request.frame,
            viewport=request.viewport,
        )
        if not resolved_path:
            raise RuntimeError("Render result is empty")
        return resolved_path

    if not request.path:
        raise RuntimeError("Image path is empty")

    if Path(request.path).exists():
        return request.path

    raise FileNotFoundError(f"Image file not found: {request.path}")


def _normalize_path(path: str) -> str:
    raw = (path or "").strip()
    if not raw:
        return ""
    try:
        abs_path = bpy.path.abspath(raw)
    except Exception:
        abs_path = raw
    return abs_path or raw
