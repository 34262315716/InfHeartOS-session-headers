"""GPU-composited layers for a transform drag.

Recompositing the document for every drag frame cannot keep up with a fast
pointer, least of all at native zoom where each frame needs a full-resolution
region. Instead the moving layer and the normal layers above it are lifted
out of the composite: the canvas shows the static backdrop beneath them once
and draws the lifted layers as textured quads, so a drag frame costs a few
draw commands. Normal source-over is associative, so blending the quads over
the backdrop in the frame buffer matches the CPU composite up to filtering.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

try:
    import gpu
except ImportError:
    gpu = None  # type: ignore
import numpy as np

from ..gui.texture import TexturePool
from .display_proxy import downsample_by_step
from .mask_preview import RGBAImageTexture
from .pixel_layers import PixelElement

if TYPE_CHECKING:
    from slimgui import imgui


@dataclass(frozen=True, eq=False)
class LiftTexels:
    """Upload-ready texels of one lifted layer: contiguous float RGBA in 0..1."""

    texels: np.ndarray
    # Texture coordinate of the layer's bottom-right native corner; a
    # downsampled edge texel may overhang the layer.
    uv_max: tuple[float, float]
    step: int


def lift_texels(pixel: PixelElement, max_edge: int) -> LiftTexels:
    """Masked layer pixels, area-averaged to at most ``max_edge`` texels per side."""
    rgba = pixel.masked_pixels()
    height, width = rgba.shape[:2]
    step = max(1, math.ceil(max(width, height) / max_edge))
    if step > 1:
        rgba = downsample_by_step(rgba, step)
    rows, columns = rgba.shape[:2]
    return LiftTexels(_bleed(rgba), (width / (columns * step), height / (rows * step)), step)


def _bleed(rgba: np.ndarray) -> np.ndarray:
    """Float texels whose transparent ones next to solid ones take their neighbours' color.

    The frame buffer blends straight alpha, so linear filtering across an
    edge mixes in the black of transparent texels and darkens the outline.
    """
    texels = rgba.astype(np.float32)
    texels *= 1.0 / 255.0
    empty = rgba[..., 3] == 0
    if not empty.any() or empty.all():
        return np.ascontiguousarray(texels)
    weight = _box3((~empty).astype(np.float32))
    fill = empty & (weight > 0)
    if fill.any():
        weights = weight[fill]
        for channel in range(3):
            # Transparent texels already hold zero color, so the plain sum is the solid sum.
            texels[..., channel][fill] = _box3(texels[..., channel])[fill] / weights
    return np.ascontiguousarray(texels)


def _box3(plane: np.ndarray) -> np.ndarray:
    """3x3 neighbourhood sums with zero outside the plane."""
    padded = np.pad(plane, 1)
    rows = padded[:-2] + padded[1:-1] + padded[2:]
    return rows[:, :-2] + rows[:, 1:-1] + rows[:, 2:]


def _tint(opacity: float) -> int:
    return (round(min(max(opacity, 0.0), 1.0) * 255) << 24) | 0x00FFFFFF


class LiftedLayerTextures:
    """GPU textures of the lifted layers, kept while the same texels stay lifted."""

    def __init__(self) -> None:
        self._textures: dict[tuple[int, bool], tuple[LiftTexels, int]] = {}

    def close(self) -> None:
        for _texels, texture_id in self._textures.values():
            RGBAImageTexture._retire(texture_id)
        self._textures.clear()

    def _texture_id(self, texels: LiftTexels, nearest: bool) -> int:
        key = (id(texels), nearest)
        entry = self._textures.get(key)
        if entry is not None and entry[0] is texels:
            return entry[1]
        if gpu is None:
            return 0
        data = texels.texels
        buffer = gpu.types.Buffer("FLOAT", data.size, data.ravel())
        texture = gpu.types.GPUTexture((data.shape[1], data.shape[0]), format="RGBA8", data=buffer)
        # Blender 5.0 lacks filter_mode; its default is already nearest.
        if hasattr(texture, "filter_mode"):
            texture.filter_mode(not nearest)
        texture_id = TexturePool.push_tex(texture)
        self._textures[key] = (texels, texture_id)
        return texture_id

    def draw(self, draw_list: imgui.DrawList, layers: Sequence[tuple[PixelElement, LiftTexels]],
             image_origin: tuple[float, float], zoom: float,
             clip: tuple[tuple[float, float], tuple[float, float]], *, nearest: bool) -> None:
        """Blend ``layers`` bottom to top as quads over whatever the canvas drew beneath them."""
        used: set[tuple[int, bool]] = set()
        origin_x, origin_y = image_origin
        draw_list.push_clip_rect(clip[0], clip[1], True)
        try:
            for pixel, texels in layers:
                if not pixel.visible or pixel.opacity == 0:
                    continue
                texture_id = self._texture_id(texels, nearest)
                if not texture_id:
                    continue
                used.add((id(texels), nearest))
                p1, p2, p3, p4 = ((origin_x + x * zoom, origin_y + y * zoom) for x, y in pixel.corners())
                u, v = texels.uv_max
                draw_list.add_image_quad(texture_id, p1, p2, p3, p4, (0.0, 0.0), (u, 0.0), (u, v), (0.0, v),
                                         col=_tint(pixel.opacity))
        finally:
            draw_list.pop_clip_rect()
        for key in [key for key in self._textures if key not in used]:
            RGBAImageTexture._retire(self._textures.pop(key)[1])
