"""Build a deterministic colour-only mask for reference-only providers."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from ...utils.image_processor import ImageProcessor
from .layers import EditSession, MaskLayer
from .region_location import RegionBox, mask_spots

# Matches the first upload downscale step; 4096x4096 stays far below the
# provider per-image pixel limits (e.g. 40 MP for gpt-image).
_GUIDE_MAX_EDGE = 4096


@dataclass(frozen=True)
class SpatialGuideRegion:
    color_hex: str
    layer_positions: tuple[int, ...]


def layer_hex(layer_index: int) -> str:
    """Return the deterministic guide colour assigned to a layer."""
    palette = ((255, 32, 32), (32, 128, 255), (32, 200, 80), (255, 180, 24),
               (180, 64, 255), (24, 220, 200), (255, 64, 160), (255, 112, 32))
    if layer_index < len(palette):
        red, green, blue = palette[layer_index]
    else:
        # Keep later layers unique instead of wrapping back to the first
        # eight colours.  The 7-bit channels provide stable exact colours
        # for every practical model reference limit while staying away from
        # black and the overlap-colour range below.
        value = layer_index - len(palette) + 1
        red = 64 + ((value >> 14) & 0x7F)
        green = 64 + ((value >> 7) & 0x7F)
        blue = 64 + (value & 0x7F)
    return f"#{red:02X}{green:02X}{blue:02X}"


def build_spatial_guide(session: EditSession) -> tuple[np.ndarray, tuple[SpatialGuideRegion, ...]]:
    """Build an opaque black-background RGBA mask and its colour manifest."""
    membership, layers = _membership(session)
    output = np.zeros((membership.shape[0], membership.shape[1], 4), dtype=np.uint8)
    output[..., 3] = 255
    regions: list[SpatialGuideRegion] = []
    for code in np.unique(membership):
        code_value = int(code)
        if code_value == 0:
            continue
        positions = tuple(index for index in range(len(layers)) if code_value & (1 << index))
        region = SpatialGuideRegion(_region_hex(positions), positions)
        regions.append(region)
        output[membership == code_value, :3] = _hex_rgb(region.color_hex)
    return output, tuple(regions)


def spatial_guide_regions(session: EditSession) -> tuple[SpatialGuideRegion, ...]:
    """Return every colour actually present, including overlap colours."""
    return build_spatial_guide(session)[1]


def layer_spots(session: EditSession) -> tuple[tuple[RegionBox, ...], ...]:
    """Marked spots of each uploaded layer, indexed like ``layer_hex`` positions."""
    membership, layers = _membership(session)
    return tuple(mask_spots((membership >> index) & 1) for index in range(len(layers)))


def save_spatial_guide(session: EditSession, destination: str) -> str:
    """Save a same-aspect PNG containing only solid mask colours.

    Upload compression only reacts to file bytes, and a mostly black guide
    stays tiny on disk even at 8K, so providers reject it by pixel count.
    Cap the longest edge here with nearest sampling to keep colours exact.
    """
    output, _ = build_spatial_guide(session)
    if not ImageProcessor._save_rgba_array(destination, _limit_edge(output, _GUIDE_MAX_EDGE)):
        raise RuntimeError("Failed to write spatial guide image")
    return destination


def _limit_edge(pixels: np.ndarray, max_edge: int) -> np.ndarray:
    height, width = pixels.shape[:2]
    longest = max(width, height)
    if longest <= max_edge:
        return pixels
    scale = max_edge / longest
    target_width = max(1, round(width * scale))
    target_height = max(1, round(height * scale))
    rows = ((np.arange(target_height) + 0.5) * height / target_height).astype(np.intp)
    cols = ((np.arange(target_width) + 0.5) * width / target_width).astype(np.intp)
    return pixels[rows[:, None], cols[None, :]]


def _hex_rgb(value: str) -> tuple[int, int, int]:
    return tuple(int(value[index:index + 2], 16) for index in (1, 3, 5))


def _membership(session: EditSession) -> tuple[np.ndarray, tuple[MaskLayer, ...]]:
    width = max(int(session.image_width), 1)
    height = max(int(session.image_height), 1)
    layers = tuple(layer for layer in session.uploadable_layers if layer.has_coverage(width, height))
    if not layers:
        raise ValueError("Paint a mask first")
    if len(layers) > 32:
        raise ValueError("Select at most 32 regions for one AI edit")
    membership = np.zeros((height, width), dtype=np.uint32)
    for index, layer in enumerate(layers):
        membership |= (layer.mask(width, height) > 0).astype(np.uint32) << index
    return membership, layers


def _region_hex(positions: tuple[int, ...]) -> str:
    if len(positions) == 1:
        return layer_hex(positions[0])
    # Encode the overlap membership directly so distinct layer combinations
    # cannot accidentally share a colour.  Model reference limits are well
    # below the 20 bits represented by these channels; retain a hashed
    # fallback for unusually large imported sessions.
    membership = sum(1 << index for index in positions)
    if membership < (1 << 20):
        red = 192 + ((membership >> 14) & 0x3F)
        green = 64 + ((membership >> 7) & 0x7F)
        blue = 64 + (membership & 0x7F)
        return f"#{red:02X}{green:02X}{blue:02X}"
    digest = hashlib.sha256(",".join(str(index) for index in positions).encode("ascii")).digest()
    return f"#{192 + digest[0] // 5:02X}{64 + digest[1] // 2:02X}{64 + digest[2] // 2:02X}"
