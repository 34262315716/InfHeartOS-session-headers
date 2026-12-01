"""Native electronic energy gauge for Genesis reasoning levels.

The gauge owns appearance only.  It does not own slider input, labels, or a
session value.  Callers provide a supported ordered level tuple and the
currently selected provider enum, then use :class:`GaugeLayout` for hit areas
and label placement.  ``now`` is deliberately supplied by the caller so a
visible popup can animate without a timer or background work.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Final

from slimgui import imgui

from ...gui.app.themes import Theme, get_theme
from ...gui.paint import (
    Vec2,
    _circle_segment_count,
    draw_circle,
    draw_circle_filled,
)

Color = tuple[float, float, float, float]
Rect = tuple[Vec2, Vec2]

# The approved design is measured at the 14px base font. All dimensions follow
# that ratio, then the renderer applies the display scale to the whole popup.
_BASE_FONT_SIZE: Final[float] = 14.0
_TRACK_HEIGHT: Final[float] = 16.0
_THUMB_DIAMETER: Final[float] = 20.0
_METER_HEIGHT: Final[float] = 60.0
_SLIDER_HEIGHT: Final[float] = 28.0
_TICKS_TOP: Final[float] = 26.0
_LABEL_TOP: Final[float] = 38.0
_LABEL_HEIGHT: Final[float] = 22.0
_INTERPOLATION_SECONDS: Final[float] = 0.18
_SCAN_PERIOD: Final[float] = 7.0
_GRADIENT_STOP: Final[float] = 0.52


class _GaugeVertex(ctypes.Structure):
    """SlimGUI's writable vertex layout, shared by all bundled platforms."""

    _fields_ = (("x", ctypes.c_float), ("y", ctypes.c_float),
                ("u", ctypes.c_float), ("v", ctypes.c_float),
                ("color", ctypes.c_uint32))

# Semantic colors are kept independent of the active Studio theme.  They make
# a reasoning choice immediately legible in the Genesis popup.
_LEVEL_COLORS: Final[dict[str, tuple[Color, Color, Color, Color]]] = {
    "none": (
        (85 / 255.0, 185 / 255.0, 148 / 255.0, 1.0),
        (102 / 255.0, 219 / 255.0, 170 / 255.0, 1.0),
        (173 / 255.0, 241 / 255.0, 213 / 255.0, 1.0),
        (173 / 255.0, 241 / 255.0, 213 / 255.0, 1.0),
    ),
    "low": (
        (88 / 255.0, 156 / 255.0, 219 / 255.0, 1.0),
        (104 / 255.0, 185 / 255.0, 243 / 255.0, 1.0),
        (187 / 255.0, 223 / 255.0, 255 / 255.0, 1.0),
        (187 / 255.0, 223 / 255.0, 255 / 255.0, 1.0),
    ),
    "medium": (
        (153 / 255.0, 128 / 255.0, 216 / 255.0, 1.0),
        (180 / 255.0, 150 / 255.0, 244 / 255.0, 1.0),
        (222 / 255.0, 204 / 255.0, 255 / 255.0, 1.0),
        (222 / 255.0, 204 / 255.0, 255 / 255.0, 1.0),
    ),
    "high": (
        (204 / 255.0, 131 / 255.0, 179 / 255.0, 1.0),
        (233 / 255.0, 160 / 255.0, 203 / 255.0, 1.0),
        (248 / 255.0, 210 / 255.0, 232 / 255.0, 1.0),
        (248 / 255.0, 210 / 255.0, 232 / 255.0, 1.0),
    ),
    "xhigh": (
        (213 / 255.0, 119 / 255.0, 119 / 255.0, 1.0),
        (243 / 255.0, 145 / 255.0, 145 / 255.0, 1.0),
        (255 / 255.0, 203 / 255.0, 186 / 255.0, 1.0),
        (255 / 255.0, 203 / 255.0, 186 / 255.0, 1.0),
    ),
    "max": (
        (212 / 255.0, 175 / 255.0, 54 / 255.0, 1.0),  # #d4af36
        (235 / 255.0, 189 / 255.0, 40 / 255.0, 1.0),  # #ebbd28
        (246 / 255.0, 218 / 255.0, 121 / 255.0, 1.0),  # #f6da79
        (246 / 255.0, 218 / 255.0, 121 / 255.0, 1.0),
    ),
}
_AUTO_COLORS: Final[tuple[Color, Color, Color, Color]] = (
    (0.247, 0.263, 0.255, 1.0),
    (0.659, 0.667, 0.651, 1.0),
    (0.788, 0.800, 0.788, 1.0),
    (0.875, 0.882, 0.867, 1.0),
)


@dataclass(frozen=True)
class GaugePalette:
    """Colors used by one gauge state, from dark fill to readable label ink."""

    dark: Color
    accent: Color
    light: Color
    ink: Color


_PALETTES: Final[dict[str, GaugePalette]] = {
    key: GaugePalette(*colors) for key, colors in _LEVEL_COLORS.items()
}
_AUTO_PALETTE: Final[GaugePalette] = GaugePalette(*_AUTO_COLORS)


@dataclass(frozen=True)
class GaugeSurfaces:
    """Shared structural colors, cached on the active theme's identity."""

    theme: Theme
    surface: Color
    raised: Color
    hovered: Color
    border: Color
    muted: Color
    track: Color
    track_edge: Color
    tick: Color
    lamp_off: Color


_surface_cache: GaugeSurfaces | None = None


@dataclass(frozen=True)
class GaugeLayout:
    """Scaled gauge geometry in screen coordinates.

    ``slider_rect`` is the invisible input area the caller gives to ImGui;
    ``track_rect`` is the 32px visual rail. Labels are intentionally exposed
    so the owner can draw translated text without this paint module importing
    the i18n layer.
    """

    scale: float
    slider_rect: Rect
    track_rect: Rect
    axis_left: float
    axis_right: float
    center_y: float
    thumb_radius: float
    tick_top: float
    tick_bottom: float
    label_top: float
    label_height: float
    height: float


@dataclass(frozen=True)
class GaugeFrame:
    """Resolved visual state returned by :meth:`ReasoningGauge.frame`."""

    fraction: float
    palette: GaugePalette
    automatic: bool
    animated: bool
    transitioning: bool
    selected: str


def _finite_scale(font_size: float) -> float:
    try:
        size = float(font_size)
    except (TypeError, ValueError):
        size = _BASE_FONT_SIZE
    if not math.isfinite(size) or size <= 0.0:
        size = _BASE_FONT_SIZE
    return max(0.1, size / _BASE_FONT_SIZE)


def _alpha(color: Color, amount: float) -> Color:
    return (color[0], color[1], color[2], max(0.0, min(1.0, color[3] * amount)))


def _mix(first: Color, second: Color, amount: float) -> Color:
    t = max(0.0, min(1.0, amount))
    return (
        first[0] + (second[0] - first[0]) * t,
        first[1] + (second[1] - first[1]) * t,
        first[2] + (second[2] - first[2]) * t,
        first[3] + (second[3] - first[3]) * t,
    )


def surface_colors() -> GaugeSurfaces:
    """Resolve theme-derived colors once for both energy and LED controls."""
    global _surface_cache
    theme = get_theme()
    if _surface_cache is not None and _surface_cache.theme is theme:
        return _surface_cache
    palette = theme.palette
    surface = palette.surface
    muted = palette.text_muted
    _surface_cache = GaugeSurfaces(
        theme=theme,
        surface=surface,
        raised=_mix(surface, palette.surface_hovered, 0.45),
        hovered=palette.surface_hovered,
        border=palette.border,
        muted=muted,
        track=_mix(surface, (0.075, 0.10, 0.14, 1.0), 0.28),
        track_edge=_mix(surface, muted, 0.28),
        tick=_mix(surface, muted, 0.64),
        lamp_off=_mix(surface, muted, 0.25),
    )
    return _surface_cache


def _mix_palette(first: GaugePalette, second: GaugePalette, amount: float) -> GaugePalette:
    return GaugePalette(
        _mix(first.dark, second.dark, amount),
        _mix(first.accent, second.accent, amount),
        _mix(first.light, second.light, amount),
        _mix(first.ink, second.ink, amount),
    )


def palette_for(levels: tuple[str, ...], selected: str) -> GaugePalette:
    """Resolve semantic colors; the model's last real level is always gold."""
    if selected == "auto" or not levels or selected not in levels:
        return _AUTO_PALETTE
    # ``none`` remains green, including a provider exposing only that state.
    if selected == levels[-1] and selected != "none":
        return _PALETTES["max"]
    if selected == "minimal":
        return _PALETTES["none"]
    if selected in _PALETTES:
        return _PALETTES[selected]
    # An unfamiliar provider enum still gets an ordinal color without adding
    # fictional capabilities or collapsing every unknown choice to purple.
    fraction = levels.index(selected) / max(1, len(levels) - 1)
    semantic_order = ("none", "low", "medium", "high", "xhigh", "max")
    return _PALETTES[semantic_order[min(5, int(fraction * 5.0 + 0.5))]]


def layout(lo: Vec2, width: float, font_size: float) -> GaugeLayout:
    """Build a compact 16px rail/20px thumb with a 28px input area."""
    scale = _finite_scale(font_size)
    try:
        safe_width = max(1.0, float(width))
    except (TypeError, ValueError):
        safe_width = 1.0
    if not math.isfinite(safe_width):
        safe_width = 1.0
    track_height = min(_TRACK_HEIGHT * scale, safe_width)
    thumb_radius = min(_THUMB_DIAMETER * scale, safe_width) * 0.5
    slider_height = _SLIDER_HEIGHT * scale
    center_y = float(lo[1]) + 14.0 * scale
    axis_left = float(lo[0]) + thumb_radius
    axis_right = max(axis_left, float(lo[0]) + safe_width - thumb_radius)
    track_rect = (
        (axis_left - thumb_radius, center_y - track_height * 0.5),
        (axis_right + thumb_radius, center_y + track_height * 0.5),
    )
    return GaugeLayout(
        scale=scale,
        slider_rect=((float(lo[0]), float(lo[1])),
                     (float(lo[0]) + safe_width, float(lo[1]) + slider_height)),
        track_rect=track_rect,
        axis_left=axis_left,
        axis_right=axis_right,
        center_y=center_y,
        thumb_radius=thumb_radius,
        tick_top=float(lo[1]) + _TICKS_TOP * scale,
        tick_bottom=float(lo[1]) + (_TICKS_TOP + 8.0) * scale,
        label_top=float(lo[1]) + _LABEL_TOP * scale,
        label_height=_LABEL_HEIGHT * scale,
        height=_METER_HEIGHT * scale,
    )


class ReasoningGauge:
    """Paint-only gauge with a short, frame-sampled selection transition."""

    def __init__(self) -> None:
        self._context: tuple[tuple[str, ...], str] | None = None
        self._selected = ""
        self._from_fraction = self._target_fraction = self._current_fraction = 0.0
        self._from_palette = self._target_palette = self._current_palette = _AUTO_PALETTE
        self._started_at = 0.0
        self._duration = 0.0
        self._last_at: float | None = None

    def reset(self) -> None:
        """Forget transient paint state when the popup closes or becomes fixed."""
        self.__init__()

    @staticmethod
    def _target(levels: tuple[str, ...], selected: str) -> tuple[float, bool]:
        if not levels or selected == "auto" or selected not in levels:
            return 0.0, True
        return levels.index(selected) / max(1, len(levels) - 1), False

    def frame(
        self,
        levels: tuple[str, ...],
        selected: str,
        *,
        now: float,
        disabled: bool = False,
        reduced_motion: bool = False,
        low_effects: bool = False,
        dragging: bool = False,
        model_key: str = "",
    ) -> GaugeFrame:
        """Resolve a visual frame without mutating provider/session state.

        First paint, another model, automatic, direct, and accessibility states
        resolve immediately. Dragging follows the pointer without lag. Other
        same-model choices ease from the sampled visual position over 180ms.
        """
        target, automatic = self._target(levels, selected)
        palette = palette_for(levels, selected)
        context = (levels, model_key)
        timestamp = float(now)
        if not math.isfinite(timestamp):
            timestamp = 0.0
        static = bool(disabled or reduced_motion or low_effects or automatic or selected == "none")
        snap = (static or dragging or self._context != context or self._last_at is None
                or timestamp < self._last_at or timestamp - self._last_at > 0.5
                or self._selected == "auto")
        if snap:
            self._from_fraction = self._target_fraction = self._current_fraction = target
            self._from_palette = self._target_palette = self._current_palette = palette
            self._duration = 0.0
        else:
            self._sample(timestamp)
            if selected != self._selected:
                self._from_fraction, self._target_fraction = self._current_fraction, target
                self._from_palette, self._target_palette = self._current_palette, palette
                self._started_at, self._duration = timestamp, _INTERPOLATION_SECONDS
            self._sample(timestamp)
        self._context, self._selected, self._last_at = context, selected, timestamp
        return GaugeFrame(
            fraction=self._current_fraction,
            palette=self._current_palette,
            automatic=automatic,
            animated=not static,
            transitioning=self._duration > 0.0,
            selected=selected,
        )

    def _sample(self, now: float) -> None:
        if self._duration <= 0.0:
            return
        elapsed = max(0.0, now - self._started_at)
        if elapsed >= self._duration:
            self._current_fraction, self._current_palette = self._target_fraction, self._target_palette
            self._duration = 0.0
            return
        eased = 1.0 - (1.0 - elapsed / self._duration) ** 3
        self._current_fraction = self._from_fraction + (self._target_fraction - self._from_fraction) * eased
        self._current_palette = _mix_palette(self._from_palette, self._target_palette, eased)

    @staticmethod
    def _point(layout_data: GaugeLayout, fraction: float) -> Vec2:
        x = layout_data.axis_left + (layout_data.axis_right - layout_data.axis_left) * fraction
        return x, layout_data.center_y

    def draw(
        self,
        dl: imgui.DrawList,
        geometry: GaugeLayout,
        levels: tuple[str, ...],
        selected: str,
        *,
        now: float,
        disabled: bool = False,
        reduced_motion: bool = False,
        low_effects: bool = False,
        dragging: bool = False,
        hovered: bool = False,
        focus: bool = False,
        model_key: str = "",
    ) -> GaugeFrame:
        """Paint the energy rail, short electronic ticks and flat handle."""
        frame = self.frame(
            levels, selected, now=now, disabled=disabled, dragging=dragging,
            reduced_motion=reduced_motion, low_effects=low_effects, model_key=model_key,
        )
        palette = frame.palette
        scale = geometry.scale
        track_min, track_max = geometry.track_rect
        track_radius = (track_max[1] - track_min[1]) * 0.5
        alpha = 0.52 if disabled else 1.0
        surfaces = surface_colors()
        # A fine electronic outline replaces the raised metallic bezel. The
        # same single capsule mesh remains responsible for every rail layer.
        rim = _alpha(surfaces.track_edge, alpha)
        _draw_capsule(dl, track_min, track_max, rim, rim)
        inset = min(1.0 * scale, track_radius * 0.22)
        inner_min = (track_min[0] + inset, track_min[1] + inset)
        inner_max = (track_max[0] - inset, track_max[1] - inset)
        track_color = _alpha(surfaces.track, alpha)
        _draw_capsule(dl, inner_min, inner_max, track_color, track_color)
        if frame.automatic:
            fill_right, fill_alpha = inner_max[0], 0.22 * alpha
        else:
            fill_right = self._point(geometry, frame.fraction)[0]
            if selected == "none":
                fill_right = track_min[0] + geometry.thumb_radius * 2.0
            elif frame.fraction >= 1.0:
                fill_right = inner_max[0]
            fill_right = min(inner_max[0], max(inner_min[0] + 0.1, fill_right))
            fill_alpha = alpha
        fill_max = (fill_right, inner_max[1])
        _draw_fill(dl, inner_min, fill_max, palette, fill_alpha)
        if not frame.automatic:
            _draw_microticks(dl, inner_min, fill_max, geometry, alpha)
            if frame.animated:
                phase = (float(now) % _SCAN_PERIOD) / _SCAN_PERIOD
                _draw_sweep(dl, inner_min, fill_max, palette, phase, scale, alpha)
        # One short stop per supported capability keeps the visual hierarchy
        # quieter than an automotive dial. Fine subdivisions live in the fill.
        stop_count = len(levels)
        for index in range(stop_count):
            fraction = index / max(1, stop_count - 1)
            x = geometry.axis_left + (geometry.axis_right - geometry.axis_left) * fraction
            chosen = not frame.automatic and levels[index] == selected
            lit = not frame.automatic and fraction <= frame.fraction + 1e-5
            tick_color = palette.accent if lit else surfaces.tick
            thickness = (2.0 if chosen else 1.5) * scale
            tick_height = (8.0 if chosen else 5.0) * scale
            dl.add_rect_filled(
                (x - thickness * .5, geometry.tick_top),
                (x + thickness * .5, geometry.tick_top + tick_height),
                imgui.get_color_u32(_alpha(tick_color, alpha)), scale * .5,
            )
        if not frame.automatic:
            center = self._point(geometry, frame.fraction)
            radius = geometry.thumb_radius
            # Flat pale face plus a fine color ring, with no grip, needle,
            # floating marker, vertical line, or offset cast shadow.
            draw_circle_filled(dl, center, radius + 2.0 * scale, _alpha(surfaces.surface, alpha))
            draw_circle_filled(dl, center, radius, _alpha((233 / 255., 239 / 255., 243 / 255., 1.), alpha))
            draw_circle(dl, center, radius - .75 * scale, _alpha(palette.accent, alpha), 1.5 * scale)
            if (dragging or hovered or focus) and not disabled:
                draw_circle(dl, center, radius + 2.5 * scale,
                            _alpha(palette.light, 0.72 * alpha), max(1.0, scale))
        return frame


def _draw_fill(dl: imgui.DrawList, lo: Vec2, hi: Vec2, palette: GaugePalette, alpha: float) -> None:
    """One capsule mesh has no antialiased boundary at the middle color stop."""
    _draw_capsule(
        dl, lo, hi, _alpha(palette.dark, alpha), _alpha(palette.light, alpha),
        middle_color=_alpha(palette.accent, alpha),
    )


@lru_cache(maxsize=128)
def _capsule_points(width: float, height: float, segments: int) -> tuple[Vec2, ...]:
    """Clockwise circular outline, rooted at the gradient's upper color stop.

    Putting matching top/bottom stop vertices on the convex fan's root line
    keeps every interior triangle on one side of the three-color transition.
    Rim, empty rail and progress use this exact silhouette, independent of
    the theme's decorative continuous-corner setting.
    """
    radius = min(width, height) * 0.5
    stop = width * _GRADIENT_STOP
    positions = {0.0, width, stop, radius, width - radius}
    for index in range(1, segments):
        x = radius * (1.0 - math.cos(math.pi * 0.5 * index / segments))
        positions.add(x)
        positions.add(width - x)
    ordered = sorted(positions)
    top = []
    bottom = []
    for x in ordered:
        y0, y1 = _capsule_y_bounds(x, (0.0, 0.0), (width, height), radius)
        top.append((x, y0))
        bottom.append((x, y1))
    split_index = ordered.index(stop)
    path = top[split_index:] + list(reversed(bottom)) + top[:split_index]
    # Horizontal capsules meet at the left/right midpoint; a duplicate there
    # would create an invalid zero-length antialiasing edge.
    points: list[Vec2] = []
    for point in path:
        if not points or point != points[-1]:
            points.append(point)
    if points[-1] == points[0]:
        points.pop()
    return tuple(points)


@lru_cache(maxsize=128)
def _capsule_path(lo: Vec2, hi: Vec2, segments: int) -> tuple[Vec2, ...]:
    """Keep stable popup geometry out of the per-frame allocation path."""
    offsets = _capsule_points(hi[0] - lo[0], hi[1] - lo[1], segments)
    return tuple((lo[0] + x, lo[1] + y) for x, y in offsets)


def _draw_capsule(
    dl: imgui.DrawList, lo: Vec2, hi: Vec2, left_color: Color, right_color: Color,
    *, middle_color: Color | None = None,
) -> None:
    """Shade one native AA mesh, preserving coverage only on its outer edge."""
    width, height = hi[0] - lo[0], hi[1] - lo[1]
    if width <= 0.0 or height <= 0.0:
        return
    segments = _circle_segment_count(min(width, height) * 0.5) // 4
    points = _capsule_path(lo, hi, segments)
    if left_color == right_color and (middle_color is None or middle_color == left_color):
        dl.add_convex_poly_filled(points, imgui.get_color_u32(left_color))
        return
    if int(getattr(imgui, "VERTEX_SIZE", 0)) != ctypes.sizeof(_GaugeVertex):
        # Old/test bindings without the native layout still draw one solid
        # capsule instead of exposing a white mesh or reintroducing seams.
        dl.add_convex_poly_filled(points, imgui.get_color_u32(middle_color or left_color))
        return
    start = dl.vtx_buffer_size
    dl.add_convex_poly_filled(points, 0xFFFFFFFF)
    count = dl.vtx_buffer_size - start
    vertices = (_GaugeVertex * count).from_address(
        dl.vtx_buffer_data + start * ctypes.sizeof(_GaugeVertex),
    )
    middle_color = middle_color or _mix(left_color, right_color, _GRADIENT_STOP)
    colors = tuple(imgui.get_color_u32(color) for color in (left_color, middle_color, right_color))
    for vertex in vertices:
        position = max(0.0, min(1.0, (vertex.x - lo[0]) / width))
        if position <= _GRADIENT_STOP:
            first, last, amount = colors[0], colors[1], position / _GRADIENT_STOP
        else:
            first, last = colors[1], colors[2]
            amount = (position - _GRADIENT_STOP) / (1.0 - _GRADIENT_STOP)
        color = 0
        for shift in (0, 8, 16, 24):
            low, high = (first >> shift) & 255, (last >> shift) & 255
            channel = int(low + (high - low) * amount + 0.5)
            if shift == 24:
                channel = ((vertex.color >> 24) * channel + 127) // 255
            color |= channel << shift
        vertex.color = color


def _capsule_y_bounds(x: float, lo: Vec2, hi: Vec2, radius: float) -> tuple[float, float]:
    edge_distance = min(x - lo[0], hi[0] - x)
    if edge_distance >= radius:
        return lo[1], hi[1]
    inset = radius - math.sqrt(max(0.0, radius * radius - (radius - edge_distance) ** 2))
    return lo[1] + inset, hi[1] - inset


def _draw_microticks(dl: imgui.DrawList, lo: Vec2, hi: Vec2,
                     geometry: GaugeLayout, alpha: float) -> None:
    """Fine static marks sit inside the rail, away from the curved ends."""
    left = max(lo[0], geometry.axis_left)
    right = min(hi[0] - 2.0 * geometry.scale, geometry.axis_right)
    top = hi[1] - 7.0 * geometry.scale
    bottom = hi[1] - 3.0 * geometry.scale
    spacing = 9.0 * geometry.scale
    if right <= left or bottom <= top:
        return
    color = imgui.get_color_u32((0.075, 0.11, 0.15, 0.26 * alpha))
    count = int((right - left) / spacing) + 1
    for index in range(count):
        x = left + index * spacing
        dl.add_rect_filled((x, top), (x + geometry.scale, bottom), color)


def _draw_sweep(dl: imgui.DrawList, lo: Vec2, hi: Vec2, palette: GaugePalette,
                phase: float, scale: float, alpha: float) -> None:
    """Slow, low-contrast electronic scan with a pause outside both ends."""
    width = max(0.0, hi[0] - lo[0])
    if width <= 1.0:
        return
    radius = min(width, hi[1] - lo[1]) * 0.5
    beam_width = max(12.0 * scale, width * 0.25)
    travel = max(0.0, min(1.0, (phase - 0.15) / 0.60))
    beam_center = lo[0] - beam_width + (width + beam_width * 2.0) * travel
    color = _mix(palette.light, (1.0, 1.0, 1.0, 1.0), 0.65)
    bands = 32
    for band in range(bands):
        left = max(lo[0], beam_center + beam_width * (band / bands - 0.5))
        right = min(hi[0], beam_center + beam_width * ((band + 1) / bands - 0.5))
        if right <= left:
            continue
        top_left, bottom_left = _capsule_y_bounds(left, lo, hi, radius)
        top_right, bottom_right = _capsule_y_bounds(right, lo, hi, radius)
        opacity = 0.18 * math.sin(math.pi * (band + 0.5) / bands) ** 2 * alpha
        dl.add_quad_filled((left, top_left), (right, top_right),
                           (right, bottom_right), (left, bottom_left),
                           imgui.get_color_u32(_alpha(color, opacity)))
