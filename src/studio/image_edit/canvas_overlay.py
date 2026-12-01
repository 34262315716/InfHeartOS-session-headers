"""Cursor overlays that stay legible on light and dark pixels alike."""
from __future__ import annotations

from collections.abc import Callable
import math
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from slimgui import imgui


# Dark halo under every cursor/path stroke: readable on white and black alike,
# the two-tone outline Photoshop, Krita and GIMP use for brush tips.
CURSOR_HALO_COLOR = (0.0, 0.0, 0.0, 0.85)
_HALO = 0xD9000000
_LIGHT_HALO = 0xD9FFFFFF
_DARK_RING = 0xFF000000
_SEGMENTS = 32
# Rec. 709 luma above which a ring reads better black than white.
_LIGHT_LUMA = 0.6
_RING_SAMPLES = 24


def ring_over_light(composite: np.ndarray, step: int, center: tuple[float, float], radius: float) -> bool:
    """Whether most opaque pixels under a ring around ``center`` are bright.

    ``composite`` is a straight-alpha RGBA proxy of the document where one
    proxy pixel covers ``step`` document pixels; ``center`` and ``radius``
    are document pixels. Transparent pixels show the canvas backing and are
    skipped; a ring entirely off the image is reported dark.
    """
    height, width = composite.shape[:2]
    scale = 1.0 / max(1, step)
    angles = np.linspace(0.0, 2.0 * math.pi, _RING_SAMPLES, endpoint=False)
    xs = np.floor((center[0] + np.cos(angles) * radius) * scale).astype(np.int64)
    ys = np.floor((center[1] + np.sin(angles) * radius) * scale).astype(np.int64)
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    if not inside.any():
        return False
    pixels = composite[ys[inside], xs[inside]].astype(np.float32) / 255.0
    opaque = pixels[:, 3] > 0.5
    if not opaque.any():
        return False
    luma = pixels[opaque, :3] @ np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
    return bool(np.count_nonzero(luma > _LIGHT_LUMA) * 2 > len(luma))


def draw_contrast_circle(draw_list: imgui.DrawList, center: tuple[float, float], radius: float,
                         color: int = 0xFFFFFFFF, *, on_light: bool = False) -> None:
    """Brush outline with a contrasting halo on both sides of the ring.

    Over bright pixels the default white ring turns black on a light halo,
    so it stays visible on white or grey images.
    """
    halo = _HALO
    if on_light and color == 0xFFFFFFFF:
        color, halo = _DARK_RING, _LIGHT_HALO
    draw_list.add_circle(center, radius + 1.0, halo, _SEGMENTS, 1.5)
    draw_list.add_circle(center, max(1.0, radius - 1.0), halo, _SEGMENTS, 1.5)
    draw_list.add_circle(center, radius, color, _SEGMENTS, 1.0)


def draw_contrast_line(draw_list: imgui.DrawList, start: tuple[float, float], end: tuple[float, float]) -> None:
    """A white guide line on a dark halo, e.g. the smoothing string or a symmetry axis."""
    draw_list.add_line(start, end, _HALO, 3.0)
    draw_list.add_line(start, end, 0xFFFFFFFF, 1.0)


# Screen pixels of vertical drag that sweep hardness across its whole range.
_HARDNESS_DRAG_RANGE = 200.0
# Pointer travel before a quick-adjust drag commits to one axis.
_AXIS_LOCK_DISTANCE = 4.0
# Rings used to show the brush falloff; enough to read as a smooth gradient.
_FALLOFF_RINGS = 16


class BrushQuickAdjust:
    """Photoshop's Alt + right-drag brush adjustment, shared by every brush tool.

    Horizontal motion changes the radius so the ring edge tracks the
    pointer; vertical motion changes hardness (up is harder). After a few
    pixels of travel the drag locks to its dominant axis, so sizing never
    nudges hardness and vice versa; returning to the start unlocks it. The
    ring stays anchored where the drag started. Values are in the caller's
    own units: ``pixels_per_unit`` converts one radius unit to screen pixels.
    """

    def __init__(self) -> None:
        self.active = False
        self.center: tuple[float, float] = (0.0, 0.0)
        self.axis: Literal["", "size", "hardness"] = ""
        self._start_radius = 0.0
        self._start_hardness = 0.0

    def begin(self, mouse: tuple[float, float], radius: float, hardness: float) -> None:
        self.active = True
        self.center = mouse
        self.axis = ""
        self._start_radius = radius
        self._start_hardness = hardness

    def end(self) -> None:
        self.active = False
        self.axis = ""

    def update(self, mouse: tuple[float, float], pixels_per_unit: float,
               radius_range: tuple[float, float]) -> tuple[float, float]:
        """New (radius, hardness) for the pointer at ``mouse``."""
        dx = mouse[0] - self.center[0]
        dy = mouse[1] - self.center[1]
        if max(abs(dx), abs(dy)) < _AXIS_LOCK_DISTANCE:
            self.axis = ""
        elif not self.axis:
            self.axis = "size" if abs(dx) >= abs(dy) else "hardness"
        radius = self._start_radius
        hardness = self._start_hardness
        if self.axis == "size":
            radius += dx / max(pixels_per_unit, 1e-9)
        elif self.axis == "hardness":
            hardness -= dy / _HARDNESS_DRAG_RANGE
        return (max(radius_range[0], min(radius_range[1], radius)), max(0.0, min(1.0, hardness)))


def brush_hud_rows(translate: Callable[[str], str], diameter_pixels: float, hardness: float,
                   opacity: float) -> tuple[tuple[str, str], ...]:
    """Photoshop's quick-adjust readout: diameter, hardness, opacity."""
    return ((translate("Diameter") + ":", f"{diameter_pixels:.0f} px"),
            (translate("Hardness") + ":", f"{hardness * 100:.0f}%"),
            (translate("Opacity") + ":", f"{opacity * 100:.0f}%"))


def _pack_rgba(rgb: tuple[float, float, float], alpha: float) -> int:
    red, green, blue = (max(0, min(255, round(channel * 255.0))) for channel in rgb)
    return red | (green << 8) | (blue << 16) | (max(0, min(255, round(alpha * 255.0))) << 24)


def draw_brush_tip(draw_list: imgui.DrawList, center: tuple[float, float], screen_radius: float,
                   hardness: float, opacity: float, rgb: tuple[float, float, float]) -> None:
    """Filled brush tip with the same linear falloff the stroke rasterizer uses.

    Coverage is full inside ``radius * hardness`` and fades to zero at the
    rim, scaled by ``opacity`` (see ``stroke_rasterizer._stamp``).
    """
    radius = max(1.0, screen_radius)
    core = radius * max(0.0, min(1.0, hardness))
    segments = max(_SEGMENTS, min(128, int(radius * 0.5)))
    if core > 0.5:
        draw_list.add_circle_filled(center, core, _pack_rgba(rgb, opacity), segments)
    ring = (radius - core) / _FALLOFF_RINGS
    if ring <= 0.0:
        return
    for index in range(_FALLOFF_RINGS):
        # Sample each ring at its middle so the steps average to the ramp.
        alpha = opacity * (1.0 - (index + 0.5) / _FALLOFF_RINGS)
        draw_list.add_circle(center, core + ring * (index + 0.5), _pack_rgba(rgb, alpha), segments, ring + 0.5)


def draw_brush_hud(draw_list: imgui.DrawList, center: tuple[float, float], screen_radius: float,
                   rows: tuple[tuple[str, str], ...], text_width: Callable[[str], float], line: float,
                   text_color: int = 0xFFFFFFFF, *, hardness: float = 1.0, opacity: float = 1.0,
                   tip_rgb: tuple[float, float, float] | None = None, on_light: bool = False) -> None:
    """Brush tip preview, ring and the diameter/hardness/opacity readout, as in Photoshop.

    ``text_width`` and ``line`` come from the caller's current font. With
    ``tip_rgb`` the tip is filled to preview size, hardness and opacity.
    ``on_light`` darkens the ring over bright pixels, as for the live cursor.
    """
    if tip_rgb is not None:
        draw_brush_tip(draw_list, center, screen_radius, hardness, opacity, tip_rgb)
    draw_contrast_circle(draw_list, center, max(1.0, screen_radius), on_light=on_light)
    label_width = max(text_width(label) for label, _value in rows)
    value_width = max(text_width(value) for _label, value in rows)
    pad, gap = 6.0, 8.0
    x = center[0] + max(1.0, screen_radius) * 0.72 + 8.0
    y = center[1] - max(1.0, screen_radius) * 0.72 - line * len(rows) - pad * 2.0
    width = label_width + gap + value_width + pad * 2.0
    height = line * len(rows) + pad * 2.0
    draw_list.add_rect_filled((x, y), (x + width, y + height), _HALO, 3.0)
    for index, (label, value) in enumerate(rows):
        row_y = y + pad + index * line
        draw_list.add_text((x + pad + label_width - text_width(label), row_y), text_color, label)
        draw_list.add_text((x + pad + label_width + gap + value_width - text_width(value), row_y),
                           text_color, value)
