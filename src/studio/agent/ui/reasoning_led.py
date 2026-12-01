"""Pure geometry and native painting for Genesis reasoning LED modules.

The owner supplies the actual supported capabilities, handles input, and draws
translated labels.  This module has no session, preference or timer state.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

from slimgui import imgui

from ...gui.paint import (
    Vec2,
    draw_smooth_gradient_rect_filled,
    draw_smooth_rect,
    draw_smooth_rect_filled,
)
from .reasoning_gauge import GaugePalette, Rect, _alpha, _finite_scale, surface_colors


@dataclass(frozen=True)
class LedLayout:
    """Native screen rectangles, ordered exactly like the provider levels."""

    cells: tuple[Rect, ...]
    label_rects: tuple[Rect, ...]
    height: float
    scale: float
    columns: int


@lru_cache(maxsize=64)
def _relative_layout(width: float, scale: float, count: int,
                     min_cell_width: float) -> LedLayout:
    """Cache stable metrics without retaining a changing popup position."""
    if count <= 0:
        return LedLayout((), (), 0.0, scale, 0)
    gap = 7.0 * scale
    minimum = max(32.0 * scale, min_cell_width)
    maximum_columns = min(count, max(1, int((width + gap) / (minimum + gap))))
    rows = (count + maximum_columns - 1) // maximum_columns
    columns = (count + rows - 1) // rows
    cell_width = max(1.0, (width - gap * (columns - 1)) / columns)
    cell_height = 94.0 * scale
    cells: list[Rect] = []
    labels: list[Rect] = []
    for index in range(count):
        row, column = divmod(index, columns)
        x = column * (cell_width + gap)
        y = row * (cell_height + gap)
        cells.append(((x, y), (x + cell_width, y + cell_height)))
        label_padding = min(5.0 * scale, cell_width * .12)
        labels.append(((x + label_padding, y + 51.0 * scale),
                       (x + cell_width - label_padding, y + 77.0 * scale)))
    height = rows * cell_height + max(0, rows - 1) * gap
    return LedLayout(tuple(cells), tuple(labels), height, scale, columns)


def led_layout(lo: Vec2, width: float, font_size: float, count: int,
               min_cell_width: float) -> LedLayout:
    """Wrap real capabilities into equal-width cells without inventing stops.

    ``min_cell_width`` is in native ImGui coordinates, usually the owner's
    widest translated label plus horizontal padding.  A partial last row
    keeps the same cell widths and left alignment as the rows above it.
    """
    scale = _finite_scale(font_size)
    safe_width = float(width)
    if not math.isfinite(safe_width) or safe_width <= 0.0:
        safe_width = 1.0
    minimum = float(min_cell_width)
    if not math.isfinite(minimum) or minimum <= 0.0:
        minimum = 54.0 * scale
    relative = _relative_layout(safe_width, scale, max(0, int(count)), minimum)
    if not relative.cells:
        return relative
    x, y = float(lo[0]), float(lo[1])
    cells = tuple(((x + left[0], y + left[1]), (x + right[0], y + right[1]))
                  for left, right in relative.cells)
    labels = tuple(((x + left[0], y + left[1]), (x + right[0], y + right[1]))
                   for left, right in relative.label_rects)
    return LedLayout(cells, labels, relative.height, scale, relative.columns)


def draw_led_cell(
    dl: imgui.DrawList,
    lo: Vec2,
    hi: Vec2,
    palette: GaugePalette,
    *,
    lit: bool,
    selected: bool,
    hovered: bool,
    active: bool,
    focused: bool,
    disabled: bool,
    scale: float,
) -> None:
    """Draw a module plate, lamp and selection outline; reserve the label area."""
    width, height = hi[0] - lo[0], hi[1] - lo[1]
    if width <= 0.0 or height <= 0.0:
        return
    surfaces = surface_colors()
    alpha = 0.52 if disabled else 1.0
    interactive = not disabled
    hovered = hovered and interactive
    active = active and interactive
    focused = focused and interactive
    selected = bool(selected)
    body = surfaces.raised if active else surfaces.hovered if hovered else surfaces.track
    edge = palette.accent if selected else surfaces.muted if hovered else surfaces.track_edge
    rounding = min(10.0 * scale, width * .25, height * .25)
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(_alpha(body, alpha)), rounding, target="controls")
    if selected:
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(_alpha(palette.accent, .09 * alpha)), rounding,
                                target="controls")
    stroke = 1.5 * scale if selected or active else scale
    inset = max(0.0, stroke * .5)
    draw_smooth_rect(dl, (lo[0] + inset, lo[1] + inset),
                     (hi[0] - inset, hi[1] - inset), imgui.get_color_u32(_alpha(edge, alpha)),
                     max(0.0, rounding - inset), stroke, target="controls")
    if focused:
        focus_inset = min(3.0 * scale, width * .08, height * .08)
        draw_smooth_rect(dl, (lo[0] + focus_inset, lo[1] + focus_inset),
                         (hi[0] - focus_inset, hi[1] - focus_inset),
                         imgui.get_color_u32(_alpha(palette.light, .80)),
                         max(0.0, rounding - focus_inset), scale, target="controls")

    padding = min(9.0 * scale, width * .20)
    lamp_top = lo[1] + height * .22
    lamp_height = min(18.0 * scale, height * .20)
    lamp_lo, lamp_hi = (lo[0] + padding, lamp_top), (hi[0] - padding, lamp_top + lamp_height)
    lamp_radius = min(4.0 * scale, lamp_height * .5, (lamp_hi[0] - lamp_lo[0]) * .5)
    if lit:
        draw_smooth_gradient_rect_filled(dl, lamp_lo, lamp_hi, _alpha(palette.dark, alpha),
                                         _alpha(palette.light, alpha), lamp_radius, target="controls")
        if selected:
            draw_smooth_rect(dl, lamp_lo, lamp_hi,
                             imgui.get_color_u32(_alpha(palette.light, .35 * alpha)),
                             lamp_radius, scale, target="controls")
    else:
        draw_smooth_rect_filled(dl, lamp_lo, lamp_hi,
                                imgui.get_color_u32(_alpha(surfaces.lamp_off, alpha)), lamp_radius, target="controls")
