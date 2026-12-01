"""Straight-alpha pixel elements for a top-down, SDR image document.

All public arrays are uint8 RGBA. The source image is never changed by an
extraction. Scaling interpolates premultiplied color only transiently, then
returns straight-alpha pixels suitable for the existing PNG writer.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
import math
from numbers import Real
import os
from typing import Callable, Literal, Sequence, get_args

import numpy as np


_MAX_DIMENSION = 8192
_MAX_SCALE = 64.0
# Rows composite in bands of about ``_BAND_PIXELS``; numpy releases the GIL
# inside the per-band array work, so regions of several bands spread them over
# a few threads.
_BAND_PIXELS = 96 * 1024
_MIN_BAND_ROWS = 8
_BAND_POOL = ThreadPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 1) // 2)),
                                thread_name_prefix="image-composite-band")

BlendMode = Literal[
    "normal", "multiply", "screen", "overlay", "darken", "lighten", "color_dodge", "color_burn",
    "soft_light", "hard_light", "difference", "exclusion", "linear_dodge", "linear_burn",
]
BLEND_MODES: tuple[BlendMode, ...] = get_args(BlendMode)
# Photoshop layer-record blend keys; every mode here is separable.
PSD_BLEND_KEYS: dict[BlendMode, str] = {
    "normal": "norm", "multiply": "mul ", "screen": "scrn", "overlay": "over", "darken": "dark",
    "lighten": "lite", "color_dodge": "div ", "color_burn": "idiv", "soft_light": "sLit",
    "hard_light": "hLit", "difference": "diff", "exclusion": "smud", "linear_dodge": "lddg",
    "linear_burn": "lbrn",
}
BLEND_MODE_FROM_PSD: dict[str, BlendMode] = {key: mode for mode, key in PSD_BLEND_KEYS.items()}


def _hard_light(backdrop: np.ndarray, source: np.ndarray) -> np.ndarray:
    return np.where(source <= 0.5, backdrop * 2 * source, 1 - (1 - backdrop) * (1 - (2 * source - 1)))


def _blend(mode: BlendMode, backdrop: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Separable W3C blend functions on normalized straight colors."""
    if mode == "multiply":
        return backdrop * source
    if mode == "screen":
        return backdrop + source - backdrop * source
    if mode == "overlay":
        return _hard_light(source, backdrop)
    if mode == "darken":
        return np.minimum(backdrop, source)
    if mode == "lighten":
        return np.maximum(backdrop, source)
    if mode == "color_dodge":
        quotient = np.divide(backdrop, 1 - source, out=np.ones_like(backdrop), where=source < 1)
        return np.where(backdrop <= 0, 0.0, np.minimum(1.0, quotient))
    if mode == "color_burn":
        quotient = np.divide(1 - backdrop, source, out=np.ones_like(backdrop), where=source > 0)
        return np.where(backdrop >= 1, 1.0, 1 - np.minimum(1.0, quotient))
    if mode == "soft_light":
        darker = np.where(backdrop <= 0.25, ((16 * backdrop - 12) * backdrop + 4) * backdrop, np.sqrt(backdrop))
        return np.where(source <= 0.5, backdrop - (1 - 2 * source) * backdrop * (1 - backdrop),
                        backdrop + (2 * source - 1) * (darker - backdrop))
    if mode == "hard_light":
        return _hard_light(backdrop, source)
    if mode == "difference":
        return np.abs(backdrop - source)
    if mode == "exclusion":
        return backdrop + source - 2 * backdrop * source
    if mode == "linear_dodge":
        return np.minimum(1.0, backdrop + source)
    if mode == "linear_burn":
        return np.maximum(0.0, backdrop + source - 1)
    return source


def _rgba(value: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray) or value.ndim != 3 or value.shape[2] != 4 or value.dtype != np.uint8:
        raise ValueError(f"{name} must be an RGBA uint8 array")
    if not (1 <= value.shape[0] <= _MAX_DIMENSION and 1 <= value.shape[1] <= _MAX_DIMENSION):
        raise ValueError(f"{name} dimensions must be between 1 and 8192")
    return value


def _mask(value: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if not isinstance(value, np.ndarray) or value.ndim != 2 or value.dtype != np.uint8 or value.shape != shape:
        raise ValueError("Selection mask must be uint8 and match the source image")
    return value


def _finite_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


@dataclass
class PixelElement:
    pixels: np.ndarray
    x: float = 0.0
    y: float = 0.0
    # Horizontal scale; ``scale_y`` is the vertical one and follows ``scale`` when omitted.
    scale: float = 1.0
    visible: bool = True
    opacity: float = 1.0
    source_bounds: tuple[int, int, int, int] | None = None
    selection_mask: np.ndarray | None = None
    rotation_degrees: float = 0.0
    flip_x: bool = False
    flip_y: bool = False
    visibility_mask: np.ndarray | None = None
    mask_enabled: bool = True
    blend_mode: BlendMode = "normal"
    scale_y: float | None = None

    def __post_init__(self) -> None:
        self.validate()
        self.pixels = self.pixels.copy()
        self.pixels[..., :3][self.pixels[..., 3] == 0] = 0
        if self.selection_mask is not None:
            self.selection_mask = self.selection_mask.copy()
        if self.visibility_mask is not None:
            self.visibility_mask = self.visibility_mask.copy()

    def validate(self) -> None:
        source = _rgba(self.pixels, "Element pixels")
        self.x = _finite_number(self.x, "Element x")
        self.y = _finite_number(self.y, "Element y")
        self.scale = _finite_number(self.scale, "Element scale")
        self.scale_y = self.scale if self.scale_y is None else _finite_number(self.scale_y, "Element scale")
        self.opacity = _finite_number(self.opacity, "Element opacity")
        self.rotation_degrees = _finite_number(self.rotation_degrees, "Element rotation")
        if not (0 < self.scale <= _MAX_SCALE and 0 < self.vertical_scale <= _MAX_SCALE):
            raise ValueError("Element scale must be greater than 0 and at most 64")
        if not 0 <= self.opacity <= 1:
            raise ValueError("Element opacity must be between 0 and 1")
        if not isinstance(self.visible, bool):
            raise TypeError("Element visibility must be bool")
        if not isinstance(self.flip_x, bool) or not isinstance(self.flip_y, bool):
            raise TypeError("Element flips must be bool")
        if not isinstance(self.mask_enabled, bool):
            raise TypeError("Element mask enablement must be bool")
        if self.blend_mode not in BLEND_MODES:
            raise ValueError("Unknown layer blend mode")
        if self.source_bounds is not None:
            bounds = self.source_bounds
            if (len(bounds) != 4 or any(isinstance(edge, bool) or not isinstance(edge, int) for edge in bounds)
                    or bounds[2] - bounds[0] != source.shape[1]
                    or bounds[3] - bounds[1] != source.shape[0]):
                raise ValueError("Element source bounds must match its native pixel size")
        if self.selection_mask is not None:
            _mask(self.selection_mask, source.shape[:2])
        if self.visibility_mask is not None:
            _mask(self.visibility_mask, source.shape[:2])

    @property
    def native_size(self) -> tuple[int, int]:
        return self.pixels.shape[1], self.pixels.shape[0]

    @property
    def vertical_scale(self) -> float:
        return self.scale if self.scale_y is None else self.scale_y

    @property
    def uniform_scale(self) -> bool:
        return self.vertical_scale == self.scale

    def scaled(self, factor: float) -> PixelElement:
        """Shallow copy with both axis scales multiplied by ``factor``; arrays are shared."""
        pixel = copy(self)
        pixel.scale = self.scale * factor
        pixel.scale_y = self.vertical_scale * factor
        return pixel

    def local_to_document(self, x: float, y: float) -> tuple[float, float]:
        """Map native edge coordinates; rotation and flips pivot on the center.

        x/y placement remains the unrotated top-left corner so v1 documents
        keep precisely the same uniform-scale placement after migration.
        """
        width, height = self.native_size
        scale_y = self.vertical_scale
        dx = (x - width / 2) * self.scale * (-1 if self.flip_x else 1)
        dy = (y - height / 2) * scale_y * (-1 if self.flip_y else 1)
        angle = math.radians(self.rotation_degrees % 360)
        cosine, sine = math.cos(angle), math.sin(angle)
        return (self.x + width * self.scale / 2 + cosine * dx - sine * dy,
                self.y + height * scale_y / 2 + sine * dx + cosine * dy)

    def document_to_local(self, x: float, y: float) -> tuple[float, float]:
        width, height = self.native_size
        scale_y = self.vertical_scale
        dx = x - self.x - width * self.scale / 2
        dy = y - self.y - height * scale_y / 2
        angle = math.radians(self.rotation_degrees % 360)
        cosine, sine = math.cos(angle), math.sin(angle)
        return ((cosine * dx + sine * dy) / self.scale * (-1 if self.flip_x else 1) + width / 2,
                (-sine * dx + cosine * dy) / scale_y * (-1 if self.flip_y else 1) + height / 2)

    def corners(self) -> tuple[tuple[float, float], ...]:
        width, height = self.native_size
        return tuple(self.local_to_document(x, y) for x, y in
                     ((0, 0), (width, 0), (width, height), (0, height)))

    def bounds(self) -> tuple[float, float, float, float]:
        corners = self.corners()
        return (min(p[0] for p in corners), min(p[1] for p in corners),
                max(p[0] for p in corners), max(p[1] for p in corners))

    def masked_pixels(self) -> np.ndarray:
        pixels = self.pixels.copy()
        if self.visibility_mask is not None and self.mask_enabled:
            pixels[..., 3] = np.rint(pixels[..., 3].astype(np.float32)
                                    * self.visibility_mask.astype(np.float32) / 255).astype(np.uint8)
        pixels[..., :3][pixels[..., 3] == 0] = 0
        return pixels


def extract_element(source_rgba: np.ndarray, selection_mask: np.ndarray) -> tuple[np.ndarray, PixelElement]:
    """Return an owned working base with a hole and a cropped editable element.

    The mask multiplies source alpha. The base alpha is solved so placing the
    element at its original coordinates reproduces the source, including soft
    selections. Keep the original source separately for undo and re-extraction.
    """
    source = _rgba(source_rgba, "Source image")
    mask = _mask(selection_mask, source.shape[:2])
    base = source.copy()
    selected_alpha = np.empty(mask.shape, dtype=np.uint8)
    for row in range(0, mask.shape[0], 256):
        end = min(row + 256, mask.shape[0])
        source_alpha = source[row:end, :, 3].astype(np.float32)
        selected = np.rint(source_alpha * mask[row:end].astype(np.float32) / 255).astype(np.uint8)
        selected_alpha[row:end] = selected
        selected_float = selected.astype(np.float32)
        remaining = np.zeros_like(source_alpha)
        partial = selected < 255
        np.divide(
            (source_alpha - selected_float) * 255,
            255 - selected_float,
            out=remaining,
            where=partial,
        )
        base_alpha = np.rint(np.clip(remaining, 0, 255)).astype(np.uint8)
        base[row:end, :, 3] = base_alpha
        base[row:end, :, :3][base_alpha == 0] = 0

    occupied_rows = np.flatnonzero(np.any(selected_alpha > 0, axis=1))
    occupied_columns = np.flatnonzero(np.any(selected_alpha > 0, axis=0))
    if occupied_rows.size == 0:
        raise ValueError("Selection contains no visible source pixels")
    x0, x1 = int(occupied_columns[0]), int(occupied_columns[-1] + 1)
    y0, y1 = int(occupied_rows[0]), int(occupied_rows[-1] + 1)
    pixels = source[y0:y1, x0:x1].copy()
    pixels[..., 3] = selected_alpha[y0:y1, x0:x1]
    element = PixelElement(
        pixels,
        x=float(x0),
        y=float(y0),
        source_bounds=(x0, y0, x1, y1),
        selection_mask=mask[y0:y1, x0:x1],
    )
    return base, element


def _sampled_premultiplied(element: PixelElement, x0: int, x1: int, y0: int, y1: int) -> tuple[np.ndarray, np.ndarray]:
    pixels = element.pixels
    width, height = element.native_size
    scale_y = element.vertical_scale
    if (element.scale == 1.0 and scale_y == 1.0 and element.x.is_integer() and element.y.is_integer()
            and element.rotation_degrees % 360 == 0 and not element.flip_x and not element.flip_y):
        source_x = x0 - int(element.x)
        source_y = y0 - int(element.y)
        sample = pixels[source_y:source_y + y1 - y0, source_x:source_x + x1 - x0]
        alpha = sample[..., 3].astype(np.float32) / 255.0
        if element.visibility_mask is not None and element.mask_enabled:
            alpha *= element.visibility_mask[source_y:source_y + y1 - y0,
                                             source_x:source_x + x1 - x0].astype(np.float32) / 255
        color = np.empty((*alpha.shape, 3), dtype=np.float32)
        for channel in range(3):
            np.multiply(sample[..., channel], alpha, out=color[..., channel])
        return color, alpha
    angle = math.radians(element.rotation_degrees % 360)
    cosine, sine = math.cos(angle), math.sin(angle)
    dx = np.arange(x0, x1, dtype=np.float32)[None, :] + 0.5 - element.x - width * element.scale / 2
    dy = np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5 - element.y - height * scale_y / 2
    flip_x = -1 if element.flip_x else 1
    flip_y = -1 if element.flip_y else 1
    if sine == 0:
        # Unrotated: columns depend on x alone and rows on y alone, so the tap
        # coordinates and weights stay one-dimensional until combined.
        columns = cosine * dx / element.scale * flip_x + width / 2 - 0.5
        rows = cosine * dy / scale_y * flip_y + height / 2 - 0.5
    else:
        columns = (cosine * dx + sine * dy) / element.scale * flip_x + width / 2 - 0.5
        rows = (-sine * dx + cosine * dy) / scale_y * flip_y + height / 2 - 0.5
    # float32 throughout: float64 temporaries over every RGB channel dominated
    # interactive previews.
    floor_x, floor_y = np.floor(columns), np.floor(rows)
    weight_x, weight_y = columns - floor_x, rows - floor_y
    lower_x, lower_y = floor_x.astype(np.int64), floor_y.astype(np.int64)
    shape = (y1 - y0, x1 - x0)
    alpha = np.zeros(shape, dtype=np.float32)
    color = np.zeros((*shape, 3), dtype=np.float32)
    # Per-channel planes: broadcasting a coverage map over three channels costs
    # about three times as much as the same arithmetic on one 1-D channel view.
    channels = tuple(color[..., channel] for channel in range(3))
    # Gather whole RGBA texels as uint32 by flat index: one gather per tap
    # instead of a 2-D fancy index over every channel.
    texels = np.ascontiguousarray(pixels).view(np.uint32).reshape(-1)
    mask = None
    if element.visibility_mask is not None and element.mask_enabled:
        mask = np.ascontiguousarray(element.visibility_mask).reshape(-1)
    for y_offset in (0, 1):
        ys = lower_y + y_offset
        y_weights = (1 - weight_y if y_offset == 0 else weight_y) * ((ys >= 0) & (ys < height))
        rows_start = np.clip(ys, 0, height - 1) * width
        for x_offset in (0, 1):
            xs = lower_x + x_offset
            x_weights = (1 - weight_x if x_offset == 0 else weight_x) * ((xs >= 0) & (xs < width))
            index = np.broadcast_to(rows_start + np.clip(xs, 0, width - 1), shape)
            sample = texels[index].view(np.uint8).reshape(*shape, 4)
            coverage = sample[..., 3] * np.broadcast_to(y_weights * x_weights / 255.0, shape)
            if mask is not None:
                coverage *= mask[index].astype(np.float32) / 255
            alpha += coverage
            for channel, plane in enumerate(channels):
                plane += sample[..., channel] * coverage
    return color, alpha


def composite_layers(base_rgba: np.ndarray, elements: Sequence[PixelElement]) -> np.ndarray:
    """Composite visible elements in list order onto a new straight-alpha RGBA."""
    base = _rgba(base_rgba, "Base image")
    output = base.copy()
    composite_layers_into(output, elements, (0, 0, output.shape[1], output.shape[0]))
    return output


def composite_layers_into(output: np.ndarray, elements: Sequence[PixelElement],
                          rect: tuple[int, int, int, int],
                          origin: tuple[int, int] = (0, 0)) -> None:
    """Composite elements over ``output`` in place, only inside ``rect`` (left, top, right, bottom).

    Every pixel is computed from document coordinates alone, so a region
    composited over the same base pixels equals that region of a full pass.
    ``origin`` is the document coordinate of ``output``'s top-left pixel; it is
    ``(0, 0)`` for a full-canvas ``output`` and lets callers recomposite only a
    crop of a larger composite.
    """
    rect_left, rect_top, rect_right, rect_bottom = rect
    origin_x, origin_y = origin
    if origin_x > rect_left or origin_y > rect_top:
        raise ValueError("Composite origin must not be inside the rect")
    for element in elements:
        if not isinstance(element, PixelElement):
            raise TypeError("Elements must be PixelElement instances")
        element.validate()
        if not element.visible or element.opacity == 0:
            continue
        left, top, right, bottom = element.bounds()
        x0 = max(rect_left, math.floor(left))
        y0 = max(rect_top, math.floor(top))
        x1 = min(rect_right, math.ceil(right))
        y1 = min(rect_bottom, math.ceil(bottom))
        if x1 <= x0 or y1 <= y0:
            continue
        # Bands write disjoint rows and read only their own, so the result
        # equals the sequential pass; layers still composite in order.
        map_row_bands(lambda row, end, item=element, left=x0, right=x1: _composite_band(
            output, item, left, right, row, end, origin), y0, y1, x1 - x0)


def map_row_bands(work: Callable[[int, int], None], top: int, bottom: int, width: int) -> None:
    """Call ``work(row, end)`` over row bands covering ``top:bottom``, on threads when there are several.

    ``work`` must write only its own rows and read nothing another band
    writes, so the result equals one sequential pass. Do not call it from
    inside ``work``: the bands share one small pool.
    """
    rows = max(_MIN_BAND_ROWS, _BAND_PIXELS // max(width, 1))
    starts = range(top, bottom, rows)
    if len(starts) > 1:
        list(_BAND_POOL.map(lambda row: work(row, min(row + rows, bottom)), starts))
    elif bottom > top:
        work(top, bottom)


def _composite_band(output: np.ndarray, element: PixelElement, x0: int, x1: int, row: int, end: int,
                    origin: tuple[int, int]) -> None:
    """Source-over one element onto document rows ``row:end`` and columns ``x0:x1`` of ``output``."""
    origin_x, origin_y = origin
    premultiplied, sampled_alpha = _sampled_premultiplied(element, x0, x1, row, end)
    region = output[row - origin_y:end - origin_y, x0 - origin_x:x1 - origin_x]
    foreground_alpha = sampled_alpha * element.opacity
    destination_alpha = region[..., 3].astype(np.float32) / 255.0
    remaining = destination_alpha * (1.0 - foreground_alpha)
    result_alpha = foreground_alpha + remaining
    source_color = premultiplied if element.opacity == 1.0 else premultiplied * element.opacity
    # Per-channel float32 planes: three 1-D passes over the batch are
    # clearly cheaper than 3-channel temporaries plus broadcasting.
    destination_color = np.empty(premultiplied.shape, dtype=np.float32)
    for channel in range(3):
        destination_color[..., channel] = region[..., channel]
    if element.blend_mode != "normal":
        # Source-over with a blended source: Cs' = (1 - ab) Cs + ab B(Cb, Cs).
        straight = np.divide(premultiplied, sampled_alpha[..., None], out=np.zeros_like(premultiplied),
                             where=sampled_alpha[..., None] > 0)
        mixed = _blend(element.blend_mode, destination_color / 255.0, straight / 255.0) * 255.0
        source_color = source_color * (1.0 - destination_alpha[..., None]) + (
            mixed * (foreground_alpha * destination_alpha)[..., None])
    for channel in range(3):
        plane = destination_color[..., channel]
        plane *= remaining
        plane += source_color[..., channel]
    safe_alpha = np.maximum(result_alpha, 1e-12)
    for channel in range(3):
        plane = destination_color[..., channel]
        np.divide(plane, safe_alpha, out=plane)
        np.clip(plane, 0, 255, out=plane)
        np.rint(plane, out=plane)
        region[..., channel] = plane
    solid = result_alpha * 255.0
    np.clip(solid, 0, 255, out=solid)
    np.rint(solid, out=solid)
    region[..., 3] = solid.astype(np.uint8)
    region[..., :3][region[..., 3] == 0] = 0


def render_element(element: PixelElement, width: int, height: int) -> np.ndarray:
    """Return a transparent native-canvas RGBA result ready for PNG export."""
    if (isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int)
            or not 1 <= width <= _MAX_DIMENSION or not 1 <= height <= _MAX_DIMENSION):
        raise ValueError("Canvas dimensions must be integers between 1 and 8192")
    transparent = np.zeros((height, width, 4), dtype=np.uint8)
    return composite_layers(transparent, (element,))
