"""Session-owned alpha textures from the same native masks used for export."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import gpu
import numpy as np

from ..gui.texture import TexturePool
from ...timer import Timer
from .display_proxy import DISPLAY_MAX_EDGE, downsample_display_proxy, proxy_rect, tile_dirty_rect_indices
if TYPE_CHECKING:
    from slimgui import imgui

    from .layers import MaskLayer


class MaskPreview:
    def __init__(self) -> None:
        self.texture_id = 0
        self.revision = -1
        self._shape: tuple[int, int] | None = None
        self._checker_signature: tuple[float, ...] | None = None

    def close(self) -> None:
        if self.texture_id:
            TexturePool.pop_tex(self.texture_id)
        self.texture_id = 0
        self.revision = -1
        self._shape = None
        self._checker_signature = None

    def texture(self, layer: MaskLayer, width: int, height: int) -> int:
        mask = layer.mask(width, height)
        return self.texture_mask(mask, layer.mask_revision)

    def texture_mask(
        self,
        mask: np.ndarray,
        revision: int,
        *,
        checker_colors: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
        checker_tile_size: float = 0.0,
        checker_origin: tuple[float, float] = (0.0, 0.0),
        preview_origin: tuple[float, float] = (0.0, 0.0),
        preview_size: tuple[float, float] = (0.0, 0.0),
    ) -> int:
        """Upload a native uint8 coverage mask for a canvas stroke preview."""
        if mask.ndim != 2 or mask.dtype != np.uint8:
            raise ValueError("Mask previews require a two-dimensional uint8 array")
        shape = (mask.shape[0], mask.shape[1])
        checker_signature = None
        if checker_colors is not None:
            checker_signature = (
                *checker_colors[0],
                *checker_colors[1],
                checker_tile_size,
                *checker_origin,
                *preview_origin,
                *preview_size,
            )
        if (
            self.revision == revision
            and self._shape == shape
            and self._checker_signature == checker_signature
            and self.texture_id
        ):
            return self.texture_id
        # Bound GPU upload cost without changing the native export coverage.
        step = max(1, math.ceil(max(shape) / TexturePool.MAX_TEXTURE_DIMENSION))
        alpha = self._downsample_mask(mask, step)
        rgba = np.empty((*alpha.shape, 4), dtype=np.float32)
        if checker_colors is None:
            rgba[..., :3] = 1.0
        else:
            if checker_tile_size <= 0.0:
                raise ValueError("Checker preview tiles must have positive size")
            sample_x = np.minimum(
                (np.arange(alpha.shape[1], dtype=np.float32) + 0.5) * step,
                shape[1],
            )
            sample_y = np.minimum(
                (np.arange(alpha.shape[0], dtype=np.float32) + 0.5) * step,
                shape[0],
            )
            screen_x = preview_origin[0] + sample_x / shape[1] * preview_size[0]
            screen_y = preview_origin[1] + sample_y / shape[0] * preview_size[1]
            checker_x = np.floor((screen_x - checker_origin[0]) / checker_tile_size).astype(np.int32)
            checker_y = np.floor((screen_y - checker_origin[1]) / checker_tile_size).astype(np.int32)
            use_light = ((checker_y[:, None] + checker_x[None, :]) & 1) == 0
            rgba[..., :3] = checker_colors[1]
            rgba[use_light, :3] = checker_colors[0]
        rgba[..., 3] = alpha.astype(np.float32) / 255.0
        pixels = np.ascontiguousarray(rgba)
        buffer = gpu.types.Buffer("FLOAT", pixels.size, pixels.ravel())
        texture = gpu.types.GPUTexture((alpha.shape[1], alpha.shape[0]), format="RGBA8", data=buffer)
        # Blender 5.0 does not expose this sampler override. Its default
        # sampling still displays the same uploaded alpha coverage; filtering
        # only smooths the preview and never changes the native export mask.
        if hasattr(texture, "filter_mode"):
            texture.filter_mode(True)
        # Source image textures use the same mipmap path.  Without it, the
        # brush mask and source image were sampled at different levels while
        # the canvas was fitted below native resolution, changing the visible
        # stroke width between preview and committed pixels.
        try:
            TexturePool._apply_gpu_texture_filter(texture)
        except (AttributeError, RuntimeError, TypeError):
            # Lightweight test doubles and older Blender builds may expose
            # only the base linear filter.
            pass
        previous = self.texture_id
        self.texture_id = TexturePool.push_tex(texture)
        self.revision = revision
        self._shape = shape
        self._checker_signature = checker_signature
        if previous:
            TexturePool.pop_tex(previous)
        return self.texture_id

    @staticmethod
    def _downsample_mask(mask: np.ndarray, step: int) -> np.ndarray:
        """Area-average coverage in small row batches to preserve thin edges."""
        if step <= 1:
            return mask
        height, width = mask.shape
        output_height = math.ceil(height / step)
        output_width = math.ceil(width / step)
        output = np.empty((output_height, output_width), dtype=np.uint8)
        for output_y in range(0, output_height, 32):
            rows = min(32, output_height - output_y)
            y0 = output_y * step
            y1 = min(height, (output_y + rows) * step)
            source = mask[y0:y1]
            pad_height = rows * step - source.shape[0]
            pad_width = output_width * step - width
            padded = np.pad(source, ((0, pad_height), (0, pad_width)))
            blocks = padded.reshape(rows, step, output_width, step)
            totals = blocks.sum(axis=(1, 3), dtype=np.uint32)
            valid_heights = np.minimum(
                step,
                height - (np.arange(output_y, output_y + rows) * step),
            )
            valid_widths = np.minimum(
                step,
                width - (np.arange(output_width) * step),
            )
            counts = valid_heights[:, None] * valid_widths[None, :]
            output[output_y:output_y + rows] = np.rint(totals / counts).astype(np.uint8)
        return output


class RGBAImageTexture:
    """Bounded, ephemeral RGBA upload for non-destructive canvas previews."""

    _retired: set[int] = set()
    _retirement_scheduled = False

    def __init__(self) -> None:
        self.texture_id = 0
        self._key: tuple[int, tuple[int, ...]] | None = None

    def close(self) -> None:
        if self.texture_id:
            self._retire(self.texture_id)
        self.texture_id = 0
        self._key = None

    @classmethod
    def _retire(cls, texture_id: int) -> None:
        # Draw commands may still reference this ID in the current frame.
        # Blender's main-thread timer runs after this draw callback returns.
        cls._retired.add(texture_id)
        if not cls._retirement_scheduled:
            cls._retirement_scheduled = True
            Timer.put(cls.flush_retired)

    @classmethod
    def flush_retired(cls) -> None:
        retired = tuple(cls._retired)
        cls._retired.clear()
        cls._retirement_scheduled = False
        for texture_id in retired:
            TexturePool.pop_tex(texture_id)

    def texture_rgba(self, rgba: np.ndarray, revision: int) -> int:
        if rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4:
            raise ValueError("Canvas previews require uint8 RGBA pixels")
        key = revision, rgba.shape
        if self._key == key and self.texture_id:
            return self.texture_id
        proxy, _step = downsample_display_proxy(rgba, max_edge=DISPLAY_MAX_EDGE)
        pixels = np.ascontiguousarray(proxy.astype(np.float32) / 255.0)
        buffer = gpu.types.Buffer("FLOAT", pixels.size, pixels.ravel())
        texture = gpu.types.GPUTexture((pixels.shape[1], pixels.shape[0]), format="RGBA8", data=buffer)
        if hasattr(texture, "filter_mode"):
            texture.filter_mode(True)
        try:
            TexturePool._apply_gpu_texture_filter(texture)
        except (AttributeError, RuntimeError, TypeError):
            pass
        previous = self.texture_id
        self.texture_id = TexturePool.push_tex(texture)
        self._key = key
        if previous:
            self._retire(previous)
        return self.texture_id


class TiledDisplayTexture:
    """Display-resolution RGBA split into GPU tiles; only changed tiles upload.

    Blender's ``GPUTexture`` cannot be updated in place, so a stroke re-uploads
    just the 256-pixel tiles it touched. Each tile carries a one-pixel border
    copied from its neighbours and samples its interior, so linear filtering
    stays continuous across tile edges.
    """

    TILE_SIZE = 256

    def __init__(self, *, nearest: bool = False) -> None:
        self._tiles: dict[tuple[int, int], int] = {}
        self._pixels: np.ndarray | None = None
        # Native-zoom previews keep hard pixel edges like NativePixelWindow.
        self._nearest = nearest

    @property
    def pixels(self) -> np.ndarray | None:
        return self._pixels

    def close(self) -> None:
        for texture_id in self._tiles.values():
            RGBAImageTexture._retire(texture_id)
        self._tiles.clear()
        self._pixels = None

    def replace(self, pixels: np.ndarray) -> None:
        """Adopt new display pixels and upload every tile."""
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 4:
            raise ValueError("Tiled previews require uint8 RGBA pixels")
        self.close()
        self._pixels = np.ascontiguousarray(pixels)
        rows = math.ceil(pixels.shape[0] / self.TILE_SIZE)
        columns = math.ceil(pixels.shape[1] / self.TILE_SIZE)
        for row in range(rows):
            for column in range(columns):
                self._upload_tile(row, column)

    def update(self, rect: tuple[int, int, int, int], pixels: np.ndarray) -> None:
        """Write ``pixels`` at display ``rect`` and re-upload the touched tiles."""
        if self._pixels is None:
            raise ValueError("Replace the tiled preview before updating it")
        left, top, right, bottom = rect
        if right <= left or bottom <= top:
            return
        self._pixels[top:bottom, left:right] = pixels
        height, width = self._pixels.shape[:2]
        # A changed edge pixel also lives in the neighbouring tile's border.
        touched = tile_dirty_rect_indices((left - 1, top - 1, right + 1, bottom + 1),
                                          self.TILE_SIZE, width, height)
        for row, column in touched:
            self._upload_tile(row, column)

    def _upload_tile(self, row: int, column: int) -> None:
        assert self._pixels is not None
        height, width = self._pixels.shape[:2]
        x0, y0 = column * self.TILE_SIZE, row * self.TILE_SIZE
        x1, y1 = min(width, x0 + self.TILE_SIZE), min(height, y0 + self.TILE_SIZE)
        tile = np.pad(self._pixels[max(0, y0 - 1):min(height, y1 + 1), max(0, x0 - 1):min(width, x1 + 1)],
                      ((int(y0 == 0), int(y1 == height)), (int(x0 == 0), int(x1 == width)), (0, 0)),
                      mode="edge")
        pixels = np.ascontiguousarray(tile.astype(np.float32) / 255.0)
        buffer = gpu.types.Buffer("FLOAT", pixels.size, pixels.ravel())
        texture = gpu.types.GPUTexture((pixels.shape[1], pixels.shape[0]), format="RGBA8", data=buffer)
        if hasattr(texture, "filter_mode"):
            texture.filter_mode(not self._nearest)
        previous = self._tiles.get((row, column))
        self._tiles[(row, column)] = TexturePool.push_tex(texture)
        if previous:
            RGBAImageTexture._retire(previous)

    def draw(self, draw_list: imgui.DrawList, image_origin: tuple[float, float],
             image_max: tuple[float, float], tint: int = 0xFFFFFFFF) -> None:
        """Draw the tiles over the image rectangle; the caller owns clipping."""
        if self._pixels is None or not self._tiles:
            return
        height, width = self._pixels.shape[:2]
        scale_x = (image_max[0] - image_origin[0]) / width
        scale_y = (image_max[1] - image_origin[1]) / height
        for (row, column), texture_id in self._tiles.items():
            x0, y0 = column * self.TILE_SIZE, row * self.TILE_SIZE
            x1, y1 = min(width, x0 + self.TILE_SIZE), min(height, y0 + self.TILE_SIZE)
            # The padded texture is two pixels larger; sample only its interior.
            tile_width, tile_height = x1 - x0 + 2, y1 - y0 + 2
            draw_list.add_image(
                texture_id,
                (image_origin[0] + x0 * scale_x, image_origin[1] + y0 * scale_y),
                (image_origin[0] + x1 * scale_x, image_origin[1] + y1 * scale_y),
                (1.0 / tile_width, 1.0 / tile_height),
                (1.0 - 1.0 / tile_width, 1.0 - 1.0 / tile_height),
                tint,
            )


class TiledMaskPreview:
    """Region-mask coverage at display resolution in GPU tiles.

    A live brush stroke changes a few hundred pixels per frame; re-averaging
    and re-uploading the whole mask each frame stalled large images. Only the
    display pixels inside the stroke's new bounds are recomputed, with the same
    area average as a full rebuild, and only their tiles are re-uploaded.
    """

    def __init__(self) -> None:
        self._tiles = TiledDisplayTexture()
        self._shape: tuple[int, int] | None = None
        self._step = 1

    def close(self) -> None:
        self._tiles.close()
        self._shape = None

    def update(self, mask: np.ndarray, rebuilt: bool, dirty: tuple[int, int, int, int] | None) -> None:
        """Adopt ``mask`` changes: a full rebuild, or the native ``dirty`` rect only."""
        if mask.ndim != 2 or mask.dtype != np.uint8:
            raise ValueError("Mask previews require a two-dimensional uint8 array")
        shape = (mask.shape[0], mask.shape[1])
        if rebuilt or self._shape != shape or self._tiles.pixels is None:
            self._step = max(1, math.ceil(max(shape) / TexturePool.MAX_TEXTURE_DIMENSION))
            self._tiles.replace(self._coverage_rgba(MaskPreview._downsample_mask(mask, self._step)))
            self._shape = shape
            return
        if dirty is None:
            return
        step = self._step
        pixels = self._tiles.pixels
        left, top, right, bottom = proxy_rect(dirty, step, pixels.shape[:2])
        if right <= left or bottom <= top:
            return
        # Whole display blocks: a sub-rect average equals the full rebuild's.
        native = mask[top * step:bottom * step, left * step:right * step]
        self._tiles.update((left, top, right, bottom),
                           self._coverage_rgba(MaskPreview._downsample_mask(native, step)))

    @staticmethod
    def _coverage_rgba(alpha: np.ndarray) -> np.ndarray:
        rgba = np.full((*alpha.shape, 4), 255, dtype=np.uint8)
        rgba[..., 3] = alpha
        return rgba

    def draw(self, draw_list: imgui.DrawList, image_origin: tuple[float, float],
             image_max: tuple[float, float], tint: int) -> None:
        self._tiles.draw(draw_list, image_origin, image_max, tint)
