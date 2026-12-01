"""统一的媒体悬停预览: 所有缩略图/引用的 hover 大图都走这里, 保证样式一致。

底层复用 AppHelperDraw.draw_image_preview_tooltip (资产管理、历史面板、参考图网格
已在使用), 按媒体原始宽高比显示。视频和 GIF 共用 tooltip, 由选中的悬停预览
驱动 video_preview 播放预览帧。
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from slimgui import imgui

from .display_scale import ui_unit
from .hover_media_types import HoverMedia
from .texture import TexturePool
from .typography import DESIGN_SCALE
from ..core.media_normalize import image_reference_policy

if TYPE_CHECKING:
    from .video_preview import VideoPlaybackPreview
    from ..panels.app import AIStudio

# The preview's long edge in raw ImGui units at the 0.5 design scale: 210 design pixels on every display.
PREVIEW_EDGE = 420.0
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tga", ".tif", ".tiff", ".exr", ".hdr"}

__all__ = ["HoverMedia", "draw_media_hover", "media_from_path"]


def media_from_path(path: str, *, title: str = "", note: str = "", details: str = "",
                    kind: str = "", preview_path: str = "", key: str = "") -> HoverMedia:
    """从文件路径构造 HoverMedia; kind 缺省时按后缀判断图片/视频。"""
    suffix = Path(path).suffix.lower() if path else ""
    if not kind:
        kind = "image" if suffix in _IMAGE_SUFFIXES else "video" if suffix in {
            ".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"} else "file"
    return HoverMedia(path=path, kind=kind, title=title or Path(path).stem, note=note, details=details,
                      preview_path=preview_path, key=key or path)


def _texture_for(media: HoverMedia):
    """返回 (tex_id, texture); 视频优先使用 video_preview 的实时帧。"""
    visual = media.preview_path or (media.path if media.kind == "image" else "")
    if media.kind == "video":
        from .video_preview import VideoThumbnailCache

        fallback = TexturePool.get_tex_id("media/new")
        tex_id = TexturePool.get_preview_tex_id(visual, max_dimension=2048, priority=-1) if visual else VideoThumbnailCache.get_tex_id(media.path, fallback)
    elif visual:
        tex_id = TexturePool.get_preview_tex_id(visual, max_dimension=2048, priority=-1)
    else:
        return 0, None
    return tex_id, TexturePool.get_tex(tex_id) if tex_id else None


def media_hover_frame(
    preview: VideoPlaybackPreview | None, path: str, kind: str, poster: int,
) -> tuple[int, Callable[[], None] | None]:
    """Use the current playback frame and let the winning tooltip request the next one."""
    if preview is None or not path:
        return poster, None
    animated_image = kind == "image" and image_reference_policy(path).animated
    if kind != "video" and not animated_image:
        return poster, None
    return preview.get_tex_id(path, poster), lambda: preview.mark_hovered(path, muted=animated_image)


# 所有悬停预览统一的定位规则: 以被悬停项的矩形为锚点, 优先放在右侧,
# 放不下时依次尝试左/下/上 (tooltip.place_hover_overlay 的统一回退顺序)。
HOVER_SIDE = "RIGHT"


def media_preview_size(app: AIStudio, width: float, height: float, *, enlargement: float = 1.0) -> tuple[float, float]:
    if enlargement == 1.0:
        # Design pixels, like the text beside it: the same size at screen_scale 0.5 as on a Retina display.
        edge = min(PREVIEW_EDGE * DESIGN_SCALE * ui_unit(app.screen_scale), app.screen_width * .8,
                   app.screen_height * .7)
        scale = edge / max(1.0, width, height)
    else:
        scale = min(PREVIEW_EDGE * enlargement * ui_unit(app.screen_scale) / max(1.0, width, height),
                    app.screen_width * .94 / max(1.0, width), app.screen_height * .78 / max(1.0, height))
    return width * scale, height * scale


def draw_media_hover(app, media: HoverMedia, *, anchor=None, tex_id: int | None = None,
                     image_overlay=None, edge: float | None = None, preferred: str = HOVER_SIDE,
                     delay_ms: float = 280.0, reveal: float = 1.0, follow_pointer: bool = True,
                     min_width: float | None = None, max_upscale: float | None = None) -> bool:
    """在当前 hover 项上显示统一样式与统一位置的大图预览; 无可用纹理时退回文字提示。

    ``anchor`` 缺省时取 ImGui 上一个 item 的矩形, 所以调用方紧跟在被悬停的控件后调用即可。
    ``edge`` (ImGui units) sets the image's long edge; ``max_upscale`` then limits it to that many
    physical pixels per image pixel, so a small image is not blurred. ``min_width`` widens the card
    so its text lines are not cut beside a narrow image.
    """
    from ..descriptors.asset_list import hover_preview_allowed
    from ..descriptors.images import AppHelperDraw
    from .tooltip import HoverRect, request_item_tooltip

    if not hover_preview_allowed():
        return False
    if anchor is None:
        anchor = HoverRect(tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
    if tex_id is None:
        tex_id, tex = _texture_for(media)
    else:
        tex = TexturePool.get_tex(tex_id) if tex_id else None
    frame_id, on_selected = media_hover_frame(
        getattr(app, "video_preview", None), media.path, media.kind, tex_id,
    )
    if frame_id != tex_id:
        tex_id = frame_id
        tex = TexturePool.get_tex(tex_id) if tex_id else None
    if tex is None or not getattr(tex, "width", 0) or not getattr(tex, "height", 0):
        text = "\n".join(part for part in (media.title, media.details, media.note) if part)
        if text:
            request_item_tooltip(text)
        return False

    preview_size = media_preview_size(app, tex.width, tex.height)
    if edge is not None:
        scale = min(edge / max(tex.width, tex.height), app.screen_width * .8 / tex.width,
                    app.screen_height * .7 / tex.height)
        if max_upscale is not None:
            scale = min(scale, max_upscale / max(float(app.screen_scale), 1e-6))
        preview_size = (tex.width * scale, tex.height * scale)
    details = media.details or f"{tex.width}x{tex.height}"
    return AppHelperDraw.draw_image_preview_tooltip(
        app,
        tex_id,
        media.title,
        note=media.note,
        details=details,
        button_id=f"##MediaHover_{abs(hash(media.key)) & 0xFFFFFF:x}",
        anchor=anchor,
        preferred=preferred,
        hover_key=f"media_hover:{media.key}",
        hover_delay_ms=delay_ms,
        preview_size=preview_size,
        min_window_width=260.0 if min_width is None else min_width,
        on_selected=on_selected,
        image_overlay=image_overlay,
        reveal=reveal,
        follow_pointer=follow_pointer,
    )
