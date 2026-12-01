"""Reusable daily-series chart with caller-owned data and local view state.

Missing or nonfinite observations are gaps.  The component never substitutes a
zero, sums usage, fetches data, or changes the caller's source records.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from .....i18n import _T
from ...app.renderer import imgui
from .common import ComponentCanvas, Rect


ChartMode = Literal["line", "bar"]
ChartPhase = Literal["ready", "loading", "empty", "error"]


@dataclass(frozen=True)
class SeriesPoint:
    """An ordered observation; ``None`` means an unavailable observation."""

    label: str
    value: float | None


@dataclass(frozen=True)
class ChartSpec:
    """Labels and observations supplied by the feature that owns the chart.

    ``value`` is the caller's formatted summary, not a computed sum. ``period``
    is its short unit suffix, while ``range_label`` describes the plotted span.
    """

    title: str
    value: str
    unit: str
    period: str
    legend: str
    points: tuple[SeriesPoint, ...]
    range_label: str = ""


@dataclass(frozen=True)
class ChartResult:
    mode: ChartMode
    hover_index: int | None
    retry: bool = False


@dataclass(frozen=True)
class _Scale:
    minimum: float
    maximum: float
    ticks: tuple[float, ...]


def _finite_value(point: SeriesPoint) -> float | None:
    value = point.value
    return value if value is not None and math.isfinite(value) else None


def _scale(points: tuple[SeriesPoint, ...]) -> _Scale:
    """Three to five readable intervals with a zero baseline when possible."""
    values = tuple(value for point in points if (value := _finite_value(point)) is not None)
    if not values:
        return _Scale(0.0, 1.0, (0.0, 1.0))
    minimum, maximum = min(0.0, min(values)), max(0.0, max(values))
    span = maximum - minimum
    if span == 0.0:
        return _Scale(0.0, 1.0, (0.0, .25, .5, .75, 1.0))
    raw_step = span / 3.0
    exponent = 10.0 ** math.floor(math.log10(raw_step))
    magnitude = raw_step / exponent
    step = next((candidate for candidate in (1.0, 2.0, 2.5, 5.0, 10.0)
                 if candidate >= magnitude), 10.0) * exponent
    lower = math.floor(minimum / step) * step
    upper = math.ceil(maximum / step) * step
    count = round((upper - lower) / step)
    return _Scale(lower, upper, tuple(lower + index * step for index in range(count + 1)))


def _x_for_index(index: int, count: int, plot: Rect) -> float:
    return plot.x + (index / (count - 1) if count > 1 else .5) * plot.w


def _y_for_value(value: float, scale: _Scale, plot: Rect) -> float:
    return plot.bottom - (value - scale.minimum) / (scale.maximum - scale.minimum) * plot.h


def _nearest_index(x: float, count: int, plot: Rect) -> int | None:
    if count == 0 or plot.w <= 0.0:
        return None
    position = min(1.0, max(0.0, (x - plot.x) / plot.w))
    return min(count - 1, int(position * (count - 1) + .5))


def _tick_text(value: float) -> str:
    if value == 0.0:
        return "0"
    return f"{value:g}"


def _visible_labels(count: int, width: float) -> tuple[int, ...]:
    if count <= 1:
        return tuple(range(count))
    capacity = max(2, int(width / 54.0) + 1)
    stride = max(1, math.ceil((count - 1) / (capacity - 1)))
    indices = tuple(range(0, count, stride))
    if indices[-1] != count - 1:
        # Keep the final date and prevent two labels from colliding there.
        indices = tuple(index for index in indices if count - 1 - index >= stride) + (count - 1,)
    return indices


def _draw_modes(canvas: ComponentCanvas, ident: str, rect: Rect, mode: ChartMode) -> ChartMode:
    unit = canvas.unit
    canvas.box(rect, fill="bg", radius=22)
    inset = 6 * unit
    gap = 3 * unit
    width = (rect.w - 2 * inset - gap) * .5
    for index, (key, label) in enumerate((("line", _T('Trend')), ("bar", _T('Bars')))):
        button = Rect(rect.x + inset + index * (width + gap), rect.y + inset,
                      width, max(1.0, rect.h - 2 * inset))
        if canvas.hit(ident + "/mode/" + key, button):
            mode = "line" if key == "line" else "bar"
        if mode == key or canvas.hover(button):
            canvas.box(button, fill="purple" if mode == key else "raised", radius=14, border=False)
        canvas.text(button, label, size=11, color="text" if mode == key else "muted", align=(.5, .5))
    return mode


def _draw_series(canvas: ComponentCanvas, plot: Rect, points: tuple[SeriesPoint, ...],
                 scale: _Scale, mode: ChartMode) -> None:
    dl, unit = canvas.dl, canvas.unit
    chart = canvas.colors["chart"]
    tint = imgui.get_color_u32(chart)
    baseline = _y_for_value(0.0, scale, plot)
    count = len(points)
    coordinates = tuple(None if (value := _finite_value(point)) is None else
                        (_x_for_index(index, count, plot), _y_for_value(value, scale, plot))
                        for index, point in enumerate(points))
    previous: tuple[float, float] | None = None
    if mode == "line":
        for current in coordinates:
            if current is None:
                previous = None
                continue
            if previous is not None:
                # A separate convex quadrilateral for each span is valid even
                # when the overall area under a zigzag line is concave.
                # Precompose the reference's subtle wash; Blender's linear
                # alpha blend otherwise produces a much stronger cyan area.
                fill = imgui.get_color_u32(canvas.colors["chart_area"])
                if (previous[1] - baseline) * (current[1] - baseline) < 0.0:
                    fraction = (baseline - previous[1]) / (current[1] - previous[1])
                    crossing = (previous[0] + (current[0] - previous[0]) * fraction, baseline)
                    dl.add_triangle_filled(previous, crossing, (previous[0], baseline), fill)
                    dl.add_triangle_filled(crossing, current, (current[0], baseline), fill)
                else:
                    area = (previous, current, (current[0], baseline), (previous[0], baseline))
                    dl.add_convex_poly_filled(area, fill)
            previous = current
    # The opaque, precomposed wash must precede the grid and every marker.
    # Otherwise the next span erases the previous point's lower half.
    grid = imgui.get_color_u32(canvas.colors["grid"])
    for value in scale.ticks:
        y = _y_for_value(value, scale, plot)
        dl.add_line((plot.x, y), (plot.right, y), grid, unit)
    previous = None
    for current in coordinates:
        if current is None:
            previous = None
            continue
        if mode == "bar":
            width = min(28 * unit, plot.w / max(3.0, count * 1.57))
            x = min(plot.right - width, max(plot.x, current[0] - width * .5))
            dl.add_rect_filled((x, min(current[1], baseline)),
                               (x + width, max(current[1], baseline)),
                               imgui.get_color_u32((*chart[:3], .8)), 3 * unit)
        elif previous is not None:
            dl.add_line(previous, current, tint, 2.4 * unit)
        previous = current
    if mode == "line":
        for current in coordinates:
            if current is not None:
                dl.add_circle_filled(current, 3 * unit, tint)


def _draw_hover(canvas: ComponentCanvas, ident: str, holder: Rect, plot: Rect,
                spec: ChartSpec, scale: _Scale) -> int | None:
    canvas.record(ident + "/plot", plot)
    if not canvas.hover(plot):
        return None
    index = _nearest_index(imgui.get_io().mouse_pos[0], len(spec.points), plot)
    if index is None:
        return None
    dl, unit = canvas.dl, canvas.unit
    point = spec.points[index]
    value = _finite_value(point)
    x = _x_for_index(index, len(spec.points), plot)
    line_color = imgui.get_color_u32(canvas.colors["muted"])
    y = plot.y
    while y < plot.bottom:
        dl.add_line((x, y), (x, min(plot.bottom, y + 3 * unit)), line_color, unit)
        y += 7 * unit
    if value is not None:
        dl.add_circle_filled((x, _y_for_value(value, scale, plot)), 4 * unit,
                             imgui.get_color_u32(canvas.colors["chart"]))
    value_text = _T('No data') if value is None else _tick_text(value) + (" " + spec.unit if spec.unit else "")
    label = point.label + "  ·  " + value_text
    width = min(holder.w - 8 * unit, canvas.measure(label, size=11)[0] + 24 * unit)
    left = min(max(holder.x, x - 35 * unit), max(holder.x, holder.right - width))
    tip = Rect(left, holder.y + 5 * unit, max(1.0, width), 33 * unit)
    canvas.box(tip, fill="raised", radius=8)
    canvas.text(tip.inset(6 * unit), label, size=11, align=(.5, .5))
    canvas.record(ident + "/tooltip", tip)
    return index


class TimeSeriesChart:
    """Draw the same chart in a dashboard, specimen, or another native page."""

    @staticmethod
    def draw(canvas: ComponentCanvas, ident: str, rect: Rect, spec: ChartSpec,
             mode: ChartMode = "line", phase: ChartPhase = "ready") -> ChartResult:
        canvas.record(ident, rect)
        canvas.box(rect, fill="bg")
        if phase != "ready":
            return ChartResult(mode, None, canvas.state(ident, rect, phase))
        if not any(_finite_value(point) is not None for point in spec.points):
            canvas.state(ident, rect, "empty")
            return ChartResult(mode, None)
        unit, dl = canvas.unit, canvas.dl
        padding = (12 if rect.w < 360 * unit else 18) * unit
        selector = Rect(rect.right - padding - 108 * unit, rect.y + 14 * unit, 108 * unit, 40 * unit)
        title = Rect(rect.x + padding + 25 * unit, rect.y + 16 * unit,
                     max(1.0, selector.x - rect.x - 2 * padding - 25 * unit), 34 * unit)
        canvas.glyph("chart", Rect(rect.x + padding, rect.y + 24 * unit, 17 * unit, 17 * unit))
        canvas.text(title, spec.title, size=13)
        mode = _draw_modes(canvas, ident, selector, mode)
        summary = Rect(rect.x + padding, rect.y + 55 * unit,
                       max(1.0, rect.w - 2 * padding), 35 * unit)
        canvas.text(summary, spec.value, size=24)
        value_width = canvas.measure(spec.value, size=24)[0]
        suffix = spec.unit + (" / " + spec.period if spec.period else "")
        suffix_x = summary.x + min(summary.w, value_width + 7 * unit)
        canvas.text(Rect(suffix_x, summary.y + 10 * unit, max(0.0, summary.right - suffix_x), 22 * unit),
                    suffix, size=11, color="muted")
        holder = Rect(rect.x + 10 * unit, rect.y + 90 * unit,
                      max(1.0, rect.w - 20 * unit), max(90 * unit, rect.h - 121 * unit))
        plot = Rect(holder.x + 41 * unit, holder.y + 23 * unit,
                    max(1.0, holder.w - 57 * unit), max(1.0, holder.h - 58 * unit))
        scale = _scale(spec.points)
        for value in scale.ticks:
            y = _y_for_value(value, scale, plot)
            canvas.text(Rect(holder.x, y - 7 * unit, 32 * unit, 14 * unit),
                        _tick_text(value), size=11, color="muted", align=(1.0, .5))
        canvas.text(Rect(plot.x, holder.y, plot.w, 16 * unit), spec.unit, size=11, color="muted")
        _draw_series(canvas, plot, spec.points, scale, mode)
        for index in _visible_labels(len(spec.points), plot.w / unit):
            x = _x_for_index(index, len(spec.points), plot)
            label_width = min(70 * unit, plot.w)
            align_x = 0.0 if index == 0 else 1.0 if index == len(spec.points) - 1 else .5
            canvas.text(Rect(x - label_width * align_x, holder.bottom - 24 * unit, label_width, 17 * unit),
                        spec.points[index].label, size=11, color="muted", align=(align_x, .5))
        legend_y = rect.bottom - 31 * unit
        dl.add_circle_filled((rect.x + padding + 3 * unit, legend_y + 8 * unit),
                             3 * unit, imgui.get_color_u32(canvas.colors["chart"]))
        legend_width = min(rect.w * .48, canvas.measure(spec.legend, size=11)[0] + 10 * unit)
        canvas.text(Rect(rect.x + padding + 11 * unit, legend_y, legend_width, 17 * unit),
                    spec.legend, size=11, color="muted")
        range_x = rect.x + padding + 11 * unit + legend_width + 10 * unit
        canvas.text(Rect(range_x, legend_y, max(0.0, rect.right - padding - range_x), 17 * unit),
                    spec.range_label, size=11, color="muted", align=(1.0, .5))
        return ChartResult(mode, _draw_hover(canvas, ident, holder, plot, spec, scale))
