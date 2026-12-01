"""Rasterize normalized mask strokes into PNG masks for upload.

The raster is top-down: normalized ``y`` maps directly onto the row index,
which matches how OIIO/Pillow write PNG files and how the canvas displays
the source image. Blender-side consumers that read ``Image.pixels`` must
flip vertically themselves.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from ...utils.image_processor import ImageProcessor
from .stroke_rasterizer import (
    DEFAULT_BRUSH_HARDNESS,
    DEFAULT_STROKE_FEATHER,
    apply_stroke_points,
)
from .vector_path import composite_path_mask
if TYPE_CHECKING:
    from .layers import MaskLayer, Stroke

# Fraction of the brush radius that fades out at the edge. A hard edge
# tends to leave visible seams in the generated result.
DEFAULT_FEATHER = DEFAULT_STROKE_FEATHER


def rasterize_layer(
    layer: MaskLayer,
    width: int,
    height: int,
    *,
    feather: float = DEFAULT_FEATHER,
    path_feather_scale: float = 1.0,
) -> np.ndarray:
    """Return the layer mask as a top-down ``(H, W)`` uint8 array.

    White (255) marks the region to change, black (0) marks the area to
    keep. Eraser strokes subtract from the accumulated mask.
    """
    width = max(int(width), 1)
    height = max(int(height), 1)
    if not math.isfinite(path_feather_scale) or not 0 < path_feather_scale <= 1:
        raise ValueError("Path feather scale must be in (0, 1]")
    buffer = np.zeros((height, width), dtype=np.uint8)
    for stroke in layer.strokes:
        apply_stroke(buffer, stroke, feather=feather)
    if any(subpath.closed for subpath in layer.vector_path.subpaths):
        composite_path_mask(
            buffer, layer.vector_path, feather_pixels=layer.path_feather_pixels * path_feather_scale,
        )
    return buffer


def apply_stroke(buffer: np.ndarray, stroke: Stroke, start: int = 0, *, feather: float = DEFAULT_FEATHER) -> None:
    """Append only new samples; replay uses exactly the same stamp sequence."""
    height, width = buffer.shape
    if stroke.selection is not None:
        if start == 0:
            source = stroke.selection
            left, top, right, bottom = stroke.selection_bounds(width, height)
            if right <= left or bottom <= top:
                return
            xs = np.minimum(np.arange(left, right) * source.shape[1] // width, source.shape[1] - 1)
            # Bound temporary allocations even for a large exported image.
            for row in range(top, bottom, 128):
                end = min(row + 128, bottom)
                ys = np.minimum(np.arange(row, end) * source.shape[0] // height, source.shape[0] - 1)
                selected = source[ys[:, None], xs[None, :]]
                region = buffer[row:end, left:right]
                if stroke.erase:
                    region[selected > 0] = 0
                else:
                    np.maximum(region, selected, out=region)
        return
    stroke_feather = 1.0 - stroke.hardness
    if stroke.hardness == DEFAULT_BRUSH_HARDNESS and feather != DEFAULT_STROKE_FEATHER:
        stroke_feather = feather
    apply_stroke_points(
        buffer,
        stroke.points,
        stroke.radius,
        stroke.erase,
        start,
        feather=stroke_feather,
        strength=stroke.strength,
    )


def mask_is_empty(mask: np.ndarray) -> bool:
    return not bool(np.any(mask))


def mask_to_rgba(mask: np.ndarray) -> np.ndarray:
    """Expand a greyscale mask into an opaque RGBA array."""
    height, width = mask.shape
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[..., 0] = mask
    rgba[..., 1] = mask
    rgba[..., 2] = mask
    rgba[..., 3] = 255
    return rgba


def save_layer_mask(
    layer: MaskLayer,
    width: int,
    height: int,
    destination: str,
    *,
    feather: float = DEFAULT_FEATHER,
) -> str:
    """Rasterize *layer* and write it as a PNG at *destination*."""
    mask = layer.mask(width, height) if feather == DEFAULT_FEATHER else rasterize_layer(layer, width, height, feather=feather)
    if not ImageProcessor._save_rgba_array(destination, mask_to_rgba(mask)):
        raise RuntimeError("Failed to write mask image")
    return destination
