"""Native-resolution canvas window for zoomed-in, pixel-exact display.

At or above 100% zoom a downsampled display proxy cannot show individual
pixels. Like Photoshop, the canvas then samples the document's own pixels:
only the visible window (plus a margin) is uploaded, so the texture stays
bounded by the viewport instead of the image. Nearest sampling keeps hard
pixel edges; a pixel grid is drawn at very high zoom.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal

try:
    import gpu
except ImportError:
    gpu = None  # type: ignore
import numpy as np

from ..gui.texture import TexturePool
from .mask_preview import RGBAImageTexture

if TYPE_CHECKING:
    from slimgui import imgui


PixelMode = Literal["smooth", "pixels"]
# Zoom (screen pixels per image pixel) above which exact pixels are shown.
NATIVE_ZOOM_THRESHOLD = 1.0
# Pixel grid appears once each image pixel covers this many screen pixels.
PIXEL_GRID_ZOOM = 8.0
_MARGIN = 64
_GRID_COLOR = 0x40808080
# Checker texture side in texels; one texel is one backing tile.
CHECKER_TEXELS = 128
# Light checker tile over the dark backing, in 8-bit RGB.
_CHECKER_RGB = (71, 71, 76)


class CheckerTexture:
    """Nearest-filtered checkerboard: a whole block of backing tiles draws as one quad.

    Texel (a, b) is the light tile when ``(a + b)`` is even and transparent
    otherwise, so the dark backing rectangle shows through the other tiles.
    """

    def __init__(self) -> None:
        self._texture: gpu.types.GPUTexture | None = None
        self._texture_id = 0

    def texture_id(self) -> int:
        """Pooled texture id, created on first use; 0 without a GPU module."""
        # TexturePool shutdown clears its map; re-register the same texture after it.
        if self._texture_id and TexturePool.TEXTURE_ID_MAP.get(self._texture_id) is self._texture:
            return self._texture_id
        if gpu is None:
            return 0
        if self._texture is None:
            size = CHECKER_TEXELS
            texels = np.zeros((size, size, 4), dtype=np.float32)
            even = (np.add.outer(np.arange(size), np.arange(size)) % 2) == 0
            texels[even] = (*(channel / 255.0 for channel in _CHECKER_RGB), 1.0)
            buffer = gpu.types.Buffer("FLOAT", texels.size, texels.ravel())
            texture = gpu.types.GPUTexture((size, size), format="RGBA8", data=buffer)
            if hasattr(texture, "filter_mode"):
                texture.filter_mode(False)
            self._texture = texture
        self._texture_id = TexturePool.push_tex(self._texture)
        return self._texture_id


CHECKER_TEXTURE = CheckerTexture()


class NativePixelWindow:
    """One nearest-filtered texture covering the visible part of the image."""

    def __init__(self) -> None:
        self.texture_id = 0
        self._key: tuple[str, int, int, int, int] | None = None
        self._rect = (0, 0, 0, 0)
        # Full image size behind a whole-document upload; None for pre-cut regions.
        self.image_size: tuple[int, int] | None = None

    def close(self) -> None:
        if self.texture_id:
            RGBAImageTexture._retire(self.texture_id)
        self.texture_id = 0
        self._key = None
        self.image_size = None

    def update(self, source_key: str, pixels: np.ndarray, visible: tuple[int, int, int, int]) -> None:
        """Upload ``visible`` (left, top, right, bottom) plus a margin when it moved out."""
        height, width = pixels.shape[:2]
        left, top, right, bottom = visible
        current = self._rect
        if (self._key is not None and self._key[0] == source_key and self.texture_id
                and current[0] <= left and current[1] <= top and current[2] >= right and current[3] >= bottom):
            return
        if gpu is None:
            return
        left, top = max(0, left - _MARGIN), max(0, top - _MARGIN)
        right, bottom = min(width, right + _MARGIN), min(height, bottom + _MARGIN)
        if right <= left or bottom <= top:
            return
        region = np.ascontiguousarray(pixels[top:bottom, left:right].astype(np.float32) * (1.0 / 255.0))
        buffer = gpu.types.Buffer("FLOAT", region.size, region.ravel())
        texture = gpu.types.GPUTexture((region.shape[1], region.shape[0]), format="RGBA8", data=buffer)
        # Blender 5.0 lacks filter_mode; its default is already nearest.
        if hasattr(texture, "filter_mode"):
            texture.filter_mode(False)
        previous = self.texture_id
        self.texture_id = TexturePool.push_tex(texture)
        if previous:
            RGBAImageTexture._retire(previous)
        self._key = (source_key, left, top, right, bottom)
        self._rect = (left, top, right, bottom)
        self.image_size = (width, height)

    def upload_region(self, source_key: str, region_pixels: np.ndarray, rect: tuple[int, int, int, int],
                      image_size: tuple[int, int] | None = None) -> None:
        """Upload a pre-cut nearest-filtered region covering ``rect`` (left, top, right, bottom).

        ``image_size`` lets the canvas keep this window on screen for the
        frames between a gesture's release and its committed composite.
        """
        if gpu is None or region_pixels.size == 0:
            return
        region = np.ascontiguousarray(region_pixels.astype(np.float32) * (1.0 / 255.0))
        buffer = gpu.types.Buffer("FLOAT", region.size, region.ravel())
        texture = gpu.types.GPUTexture((region.shape[1], region.shape[0]), format="RGBA8", data=buffer)
        if hasattr(texture, "filter_mode"):
            texture.filter_mode(False)
        previous = self.texture_id
        self.texture_id = TexturePool.push_tex(texture)
        if previous:
            RGBAImageTexture._retire(previous)
        left, top, right, bottom = rect
        self._key = (source_key, left, top, right, bottom)
        self._rect = (left, top, right, bottom)
        self.image_size = image_size

    def screen_rect(self, image_origin: tuple[float, float],
                    zoom: float) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Screen (min, max) the uploaded window covers, or None before an upload."""
        if not self.texture_id:
            return None
        left, top, right, bottom = self._rect
        return ((image_origin[0] + left * zoom, image_origin[1] + top * zoom),
                (image_origin[0] + right * zoom, image_origin[1] + bottom * zoom))

    def draw(self, draw_list: imgui.DrawList, image_origin: tuple[float, float], zoom: float) -> None:
        if not self.texture_id:
            return
        left, top, right, bottom = self._rect
        draw_list.add_image(self.texture_id,
                            (image_origin[0] + left * zoom, image_origin[1] + top * zoom),
                            (image_origin[0] + right * zoom, image_origin[1] + bottom * zoom))


def visible_image_rect(viewport: tuple[float, float, float, float], image_origin: tuple[float, float],
                       zoom: float, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Image pixels intersecting the viewport, as (left, top, right, bottom)."""
    width, height = size
    left = math.floor((viewport[0] - image_origin[0]) / zoom)
    top = math.floor((viewport[1] - image_origin[1]) / zoom)
    right = math.ceil((viewport[0] + viewport[2] - image_origin[0]) / zoom)
    bottom = math.ceil((viewport[1] + viewport[3] - image_origin[1]) / zoom)
    return max(0, left), max(0, top), min(width, right), min(height, bottom)


def draw_pixel_grid(draw_list: imgui.DrawList, viewport: tuple[float, float, float, float],
                    image_origin: tuple[float, float], zoom: float, visible: tuple[int, int, int, int]) -> None:
    """Thin pixel grid over the visible area, Photoshop's View > Show > Pixel Grid."""
    if zoom < PIXEL_GRID_ZOOM:
        return
    left, top, right, bottom = visible
    y0 = image_origin[1] + top * zoom
    y1 = image_origin[1] + bottom * zoom
    for column in range(left, right + 1):
        x = image_origin[0] + column * zoom
        draw_list.add_line((x, y0), (x, y1), _GRID_COLOR, 1.0)
    x0 = image_origin[0] + left * zoom
    x1 = image_origin[0] + right * zoom
    for row in range(top, bottom + 1):
        y = image_origin[1] + row * zoom
        draw_list.add_line((x0, y), (x1, y), _GRID_COLOR, 1.0)
