"""Cover images from a preview's offscreen pixels: the canvas backdrop behind them, saved as PNG.

The model preview (``model_viewport.ModelViewport.save_cover``) and the point
cloud preview (``splat_render``) both draw onto a transparent target; a cover
puts the same backdrop the canvas shows behind it.
"""
from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np
from numpy.typing import NDArray

from .app.themes.asset_browser import asset_browser_colors


def compose_backdrop(pixels: NDArray[np.float32], size: tuple[int, int], background: str) -> NDArray[np.float32]:
    """``pixels`` (bottom-up rows of RGBA, 0..1, premultiplied) over the canvas backdrop of ``background``."""
    if background == "transparent":
        # GPU output is premultiplied; PNG stores straight alpha.
        pixels[:, :3] /= np.maximum(pixels[:, 3, None], 1e-6)
        return pixels
    colors = asset_browser_colors()
    edge = np.array(colors["preview_edge"][:3], dtype=np.float32)
    backdrop = np.broadcast_to(edge, (*reversed(size), 3)).copy()
    if background == "gradient":
        yy, xx = np.mgrid[0:size[1], 0:size[0]]
        # Image buffers are bottom-up, unlike the UI backdrop's origin.
        weight = np.maximum(0, 1 - np.sqrt(((xx / size[0] - .48) / .7) ** 2 + (((1 - yy / size[1]) - .48) / .75) ** 2)) ** 1.3
        backdrop += weight[:, :, None] * (np.array(colors["preview_center"][:3]) - edge)
    pixels[:, :3] += backdrop.reshape(-1, 3) * (1 - pixels[:, 3, None])
    pixels[:, 3] = 1
    return pixels


def save_png(path: Path, pixels: NDArray[np.float32], size: tuple[int, int]) -> None:
    """Write bottom-up RGBA ``pixels`` of ``size`` to ``path`` as they are (already display encoded)."""
    image = bpy.data.images.new("InfHeart Custom Cover", width=size[0], height=size[1], alpha=True, is_data=True)
    try:
        # Native offscreen colors are already display encoded. Save them as
        # data to avoid a second view transform; Blender returns bottom-up.
        image.pixels.foreach_set(pixels.ravel())
        image.filepath_raw, image.file_format = str(path), "PNG"
        image.save()
    finally:
        bpy.data.images.remove(image)
