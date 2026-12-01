"""自绘控件的纯绘制原语层。

设计要点(见聊天记录中的重构方案):
  - 这 7 类自定义控件本质都是「圆角盒子 + N 层描边 + 状态色 + 内容(icon/文字/填充)」。
  - 本模块只负责**几何与绘制**:不查 imgui 交互状态、不播音效。交互/音效封装在
    controls.Control._open() 里,叶子/复合控件在 controls 层组合。
  - 唯一的盒子画法 paint_box():填底 + 逐层描边,返回描边内缩后的内容区 rect,
    后续内容(icon/文字/胶囊填充)都画进这个内容区,自动与圆角贴合。

颜色既可传普通 RGBA,也可传主题里的 StateColor(由 WidgetState.pick 按状态选色)。
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import frame_stats
from .app.renderer import imgui
from .app.themes.manager import get_theme
from .app.themes.scheme import Color, StateColor, Stroke
from .texture import TexturePool

Vec2 = tuple[float, float]
# 一层描边 = (颜色, 线宽);颜色可为 StateColor(状态色) 或普通 RGBA。
StrokeLayer = tuple[StateColor | Color, float]


# ---------------------------------------------------------------------------
# 交互状态 -> 颜色选取(纯数据,由 controls.Control._open 填充 bool,这里只做选色)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WidgetState:
    """一帧内某控件的交互态。active 优先于 hovered,与旧 _state_color 行为一致。"""

    hovered: bool = False
    active: bool = False
    activated: bool = False

    def pick(self, color: StateColor | Color | None) -> Color | None:
        """按当前状态从 StateColor 取色;普通 RGBA 原样返回。"""
        if color is None:
            return None
        if isinstance(color, StateColor):
            if self.active:
                return color.pressed
            if self.hovered:
                return color.hovered
            return color.normal
        return color


# 全帧静态态(用于无交互的纯展示盒子,如块容器外壳)。
STATIC_STATE = WidgetState()


# ---------------------------------------------------------------------------
# 盒子样式 + 画法
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoxStyle:
    """一个圆角盒子的皮肤:底色 + 由外到内的任意层描边。

    所有自绘控件(按钮/下拉框/拖拽/块容器/枚举项)都以 BoxStyle 描述外观,
    差别仅在描边层数与是否有内容填充。strokes 顺序为最外 -> 最内,无间隙相邻。
    """

    rounding: float = 0.0
    fill: StateColor | Color | None = None
    strokes: tuple[StrokeLayer, ...] = ()


def inset_rect(pmin: Vec2, pmax: Vec2, inset: float) -> tuple[Vec2, Vec2]:
    return (pmin[0] + inset, pmin[1] + inset), (pmax[0] - inset, pmax[1] - inset)


def _rect_visible(dl: imgui.DrawList, pmin: Vec2, pmax: Vec2, margin: float = 2.0, *, _clip=None) -> bool:
    """Reject geometry outside this draw list, preserving stroke/AA fringes."""
    try:
        if _clip is None:
            cmin = dl.get_clip_rect_min()
            cmax = dl.get_clip_rect_max()
        else:
            cmin, cmax = _clip
    except AttributeError:
        return True
    return (
        cmax[0] > cmin[0] and cmax[1] > cmin[1]
        and pmax[0] + margin >= cmin[0] and pmin[0] - margin <= cmax[0]
        and pmax[1] + margin >= cmin[1] and pmin[1] - margin <= cmax[1]
    )


def _pixel_snap_rect(pmin: Vec2, pmax: Vec2) -> tuple[Vec2, Vec2]:
    """Align self-drawn box edges to pixels so rounded borders do not shimmer."""
    # Snap the origin and the *size* independently.  Rounding both endpoints
    # can change a 40px item into 39px or 41px when its coordinates straddle
    # different fractional phases (common with display scaling), which would
    # split the trigger/popup height contract by a pixel.
    raw_width = max(0.0, float(pmax[0]) - float(pmin[0]))
    raw_height = max(0.0, float(pmax[1]) - float(pmin[1]))
    snapped_min = (float(round(pmin[0])), float(round(pmin[1])))
    snapped_width = max(1.0, float(round(raw_width)))
    snapped_height = max(1.0, float(round(raw_height)))
    snapped_max = (
        snapped_min[0] + snapped_width,
        snapped_min[1] + snapped_height,
    )
    return snapped_min, snapped_max


@lru_cache(maxsize=128)
def stroke_layers(stroke: Stroke | None) -> tuple[StrokeLayer, ...]:
    """把主题里的 Stroke(outer/inner/thickness)摊成 paint 的描边层元组。"""
    if stroke is None:
        return ()
    layers: list[StrokeLayer] = []
    if stroke.outer:
        layers.append((stroke.outer, stroke.thickness))
    if stroke.inner:
        layers.append((stroke.inner, stroke.thickness))
    return tuple(layers)


# ---------------------------------------------------------------------------
# 连续圆角 (Corner Smoothing)
# ---------------------------------------------------------------------------


_CORNER_SMOOTHING_EPSILON = 1e-3

# Corner Smoothing is intentionally a bounded visual control.  The exponent
# is kept well below the square-like end of a superellipse, while the radius
# growth supplies the visible transition on compact controls.
_CORNER_SMOOTHING_MIN = 0.0
_CORNER_SMOOTHING_MAX = 100.0
_CORNER_SCOPE_CONTROLS = "CONTROLS"
_CORNER_SCOPE_SURFACES = "SURFACES"
_SMOOTH_EXPONENT_MIN = 2.0
_SMOOTH_EXPONENT_MAX = 3.25
_SMOOTH_RADIUS_GROWTH_MAX = 0.30
_SMOOTH_CORNER_SEGMENTS_MIN = 6
_SMOOTH_CORNER_SEGMENTS = 18
_SMOOTH_CORNER_MAX_DEVIATION = 0.20
# Compact controls use the native rounded fill and outline so strokes keep
# the fill silhouette. Larger structural surfaces retain the superellipse path.
_FAST_NATIVE_FILL_MAX_RADIUS = 14.0


class _ImDrawVert(ctypes.Structure):
    """Binary layout exposed by SlimGUI's ImDrawList vertex buffer."""

    _fields_ = (
        ("pos", ctypes.c_float * 2),
        ("uv", ctypes.c_float * 2),
        ("col", ctypes.c_uint32),
    )


_IM_DRAW_VERT_SIZE = 20


# The corner spec (smoothing amount + scope) is constant until the user edits
# the theme, while every smooth-corner check used to resolve it through the
# theme manager twice per box per frame.  Cache it on the resolved theme's
# identity; the strong reference keeps the ``is`` comparison sound.
_corner_spec_cache: tuple[object, float, bool, bool] | None = None


def _corner_spec() -> tuple[float, bool, bool]:
    """Return smoothing, surface scope and square policy for the active theme."""
    global _corner_spec_cache
    theme = get_theme()
    cached = _corner_spec_cache
    if cached is not None and cached[0] is theme:
        return cached[1], cached[2], cached[3]
    try:
        smoothing = max(
            _CORNER_SMOOTHING_MIN,
            min(_CORNER_SMOOTHING_MAX, float(theme.radius.smoothing)),
        )
    except (AttributeError, TypeError, ValueError):
        # Older test doubles/themes may not expose the optional token yet.
        smoothing = 0.0
    try:
        surfaces = (
            str(theme.radius.smoothing_scope).upper() == _CORNER_SCOPE_SURFACES
        )
    except (AttributeError, TypeError, ValueError):
        surfaces = False
    try:
        square = theme.radius.corner_style == "SQUARE"
    except AttributeError:
        square = False
    _corner_spec_cache = (theme, smoothing, surfaces, square)
    return smoothing, surfaces, square


def _rect_rounding(rounding: float, spec: tuple[float, bool, bool], target: str) -> float:
    """Honor true square rectangles even where legacy callers specify radii.

    The explicit ``pill`` target is reserved for functional capsule geometry;
    dedicated circle primitives do not pass through the rectangle policy.
    """
    return 0.0 if spec[2] and target != "pill" else float(rounding)


def _corner_smoothing() -> float:
    """Return the active theme's continuous-corner amount in percent.

    The preference is deliberately resolved through the theme manager rather
    than imported from Blender preferences here.  This keeps the paint layer
    usable in headless/unit-test contexts and lets every custom control react
    to a preference change on the next frame.
    """
    return _corner_spec()[0]


def _smooth_corner_exponent(smoothing: float) -> float:
    """Map 0-100 smoothing to a superellipse exponent.

    Exponent 2 is a circular quarter arc.  The capped 3.25 endpoint keeps the
    control visibly continuous instead of converging toward a sharp rectangle.
    """
    amount = max(
        0.0,
        min(1.0, float(smoothing) / _CORNER_SMOOTHING_MAX),
    )
    return _SMOOTH_EXPONENT_MIN + amount * (
        _SMOOTH_EXPONENT_MAX - _SMOOTH_EXPONENT_MIN
    )


def _smooth_corner_radius(
    base_radius: float,
    max_radius: float,
    smoothing: float,
) -> float:
    """Return the visual radius after applying the smoothing amount."""
    amount = max(
        0.0,
        min(1.0, float(smoothing) / _CORNER_SMOOTHING_MAX),
    )
    return min(
        max(0.0, float(base_radius)) * (
            1.0 + _SMOOTH_RADIUS_GROWTH_MAX * amount
        ),
        max(0.0, float(max_radius)),
    )


def _superellipse_corner_point(
    center: Vec2,
    radius: float,
    theta: float,
    exponent: float,
) -> Vec2:
    """Return one point on a quarter of a superellipse in screen space."""
    cos_value = math.cos(theta)
    sin_value = math.sin(theta)
    power = 2.0 / exponent
    x = math.copysign(abs(cos_value) ** power, cos_value)
    y = math.copysign(abs(sin_value) ** power, sin_value)
    return center[0] + radius * x, center[1] + radius * y


@lru_cache(maxsize=512)
def _smooth_corner_segment_count(radius: float, smoothing: float) -> int:
    """Choose the cheapest tessellation close to the former fixed curve.

    The 18-segment curve remains the visual reference.  On each cold radius /
    smoothing pair, choose the smallest polygon whose maximum deviation from
    that reference stays within a sub-pixel tolerance.  Both curves are linear
    between their vertices, so their union of parameter breakpoints contains
    the exact maximum.  Circular fallback paths retain the old density;
    production uses ImGui's native arc there.
    """
    radius = max(0.0, float(radius))
    smoothing = max(
        _CORNER_SMOOTHING_MIN,
        min(_CORNER_SMOOTHING_MAX, float(smoothing)),
    )
    if (
        radius <= _CORNER_SMOOTHING_EPSILON
        or smoothing <= _CORNER_SMOOTHING_EPSILON
    ):
        return _SMOOTH_CORNER_SEGMENTS

    exponent = _smooth_corner_exponent(smoothing)

    def vertices(segment_count: int) -> tuple[Vec2, ...]:
        return tuple(
            _superellipse_corner_point(
                (0.0, 0.0),
                radius,
                math.pi * 0.5 * index / segment_count,
                exponent,
            )
            for index in range(segment_count + 1)
        )

    def interpolate(points: tuple[Vec2, ...], progress: float) -> Vec2:
        segment_count = len(points) - 1
        scaled = progress * segment_count
        index = min(segment_count - 1, int(scaled))
        fraction = scaled - index
        start = points[index]
        end = points[index + 1]
        return (
            start[0] + (end[0] - start[0]) * fraction,
            start[1] + (end[1] - start[1]) * fraction,
        )

    reference = vertices(_SMOOTH_CORNER_SEGMENTS)
    reference_breakpoints = {
        index / _SMOOTH_CORNER_SEGMENTS
        for index in range(1, _SMOOTH_CORNER_SEGMENTS)
    }
    max_deviation_sq = _SMOOTH_CORNER_MAX_DEVIATION**2
    for segment_count in range(
        _SMOOTH_CORNER_SEGMENTS_MIN,
        _SMOOTH_CORNER_SEGMENTS,
    ):
        candidate = vertices(segment_count)
        breakpoints = reference_breakpoints | {
            index / segment_count
            for index in range(1, segment_count)
        }
        for progress in breakpoints:
            reference_point = interpolate(reference, progress)
            candidate_point = interpolate(candidate, progress)
            dx = reference_point[0] - candidate_point[0]
            dy = reference_point[1] - candidate_point[1]
            if dx * dx + dy * dy > max_deviation_sq:
                break
        else:
            return segment_count
    return _SMOOTH_CORNER_SEGMENTS


@lru_cache(maxsize=512)
def _smooth_corner_sample_fractions(radius: float, smoothing: float) -> tuple[float, ...]:
    """Select reference samples with the same parameter-space error bound.

    Each candidate chord is checked at every intervening reference vertex.
    Between those vertices both curves are linear, so the maximum deviation
    is attained at a checked endpoint. Solve half the arc and mirror the samples
    so tie-breaking cannot introduce asymmetric corners.
    """
    count = _SMOOTH_CORNER_SEGMENTS
    if radius <= _CORNER_SMOOTHING_EPSILON or smoothing <= _CORNER_SMOOTHING_EPSILON:
        return tuple(index / count for index in range(count + 1))
    exponent = _smooth_corner_exponent(smoothing)
    reference = tuple(
        _superellipse_corner_point((0.0, 0.0), radius, math.pi * 0.5 * index / count, exponent)
        for index in range(count + 1)
    )
    tolerance_sq = _SMOOTH_CORNER_MAX_DEVIATION ** 2
    max_span = max(1, count // _SMOOTH_CORNER_SEGMENTS_MIN)
    midpoint = count // 2
    costs = [count + 1] * (midpoint + 1)
    previous = [0] * (midpoint + 1)
    costs[0] = 0
    for end in range(1, midpoint + 1):
        for start in range(max(0, end - max_span), end):
            if costs[start] + 1 >= costs[end]:
                continue
            x0, y0 = reference[start]
            dx = reference[end][0] - x0
            dy = reference[end][1] - y0
            for index in range(start + 1, end):
                fraction = (index - start) / (end - start)
                error_x = reference[index][0] - (x0 + dx * fraction)
                error_y = reference[index][1] - (y0 + dy * fraction)
                if error_x * error_x + error_y * error_y > tolerance_sq:
                    break
            else:
                costs[end] = costs[start] + 1
                previous[end] = start
    indices = [midpoint]
    while indices[-1]:
        indices.append(previous[indices[-1]])
    first_half = list(reversed(indices))
    full_arc = first_half + [count - index for index in indices[1:]]
    # Large, nearly circular corners can be cheaper with uniform samples.
    uniform_count = _smooth_corner_segment_count(radius, smoothing)
    if uniform_count <= len(full_arc) - 1:
        return tuple(index / uniform_count for index in range(uniform_count + 1))
    return tuple(index / count for index in full_arc)


@lru_cache(maxsize=256)
def _smooth_round_rect_path_offsets(
    width: float,
    height: float,
    rounding: float,
    smoothing: float,
) -> tuple[Vec2, ...]:
    """Return translation-independent continuous-corner path geometry.

    Studio redraws many boxes whose position changes while their dimensions and
    theme geometry remain identical.  Keeping only relative plain-float points
    avoids repeating the trigonometry and exponentiation without retaining an
    ImGui draw list, layout object, or interaction state.
    """
    x0 = y0 = 0.0
    x1 = max(0.0, float(width))
    y1 = max(0.0, float(height))
    base_radius = min(
        max(0.0, float(rounding)),
        max(0.0, min(x1, y1) * 0.5),
    )
    radius = _smooth_corner_radius(
        base_radius,
        max(0.0, min(x1, y1) * 0.5),
        smoothing,
    )
    if radius <= 0.0:
        return (
            ((x0 + x1) * 0.5, y0),
            (x1, y0),
            (x1, y1),
            (x0, y1),
            (x0, y0),
        )

    exponent = _smooth_corner_exponent(smoothing)
    fractions = _smooth_corner_sample_fractions(radius, smoothing)
    points: list[Vec2] = []

    def append_corner(
        center: Vec2,
        start_angle: float,
        end_angle: float,
        *,
        start_index: int = 1,
    ) -> None:
        for progress in fractions[max(1, int(start_index)):]:
            theta = start_angle + (end_angle - start_angle) * progress
            points.append(
                _superellipse_corner_point(center, radius, theta, exponent)
            )

    top_left_center = (x0 + radius, y0 + radius)
    top_right_center = (x1 - radius, y0 + radius)
    bottom_right_center = (x1 - radius, y1 - radius)
    bottom_left_center = (x0 + radius, y1 - radius)
    corner_step = math.pi * 0.5 * fractions[1]
    points.append(
        _superellipse_corner_point(
            top_left_center,
            radius,
            math.pi + corner_step,
            exponent,
        )
    )
    append_corner(
        top_left_center,
        math.pi,
        math.pi * 1.5,
        start_index=2,
    )

    top_span = (x1 - radius) - (x0 + radius)
    if top_span > _CORNER_SMOOTHING_EPSILON:
        points.append((x1 - radius, y0))
    append_corner(top_right_center, -math.pi / 2.0, 0.0)

    right_span = (y1 - radius) - (y0 + radius)
    if right_span > _CORNER_SMOOTHING_EPSILON:
        points.append((x1, y1 - radius))
    append_corner(bottom_right_center, 0.0, math.pi / 2.0)

    if top_span > _CORNER_SMOOTHING_EPSILON:
        points.append((x0 + radius, y1))
    append_corner(bottom_left_center, math.pi / 2.0, math.pi)

    if right_span > _CORNER_SMOOTHING_EPSILON:
        points.append((x0, y0 + radius))
    return tuple(points)


@lru_cache(maxsize=256)
def _smooth_round_rect_path_points(
    x0: float,
    y0: float,
    width: float,
    height: float,
    rounding: float,
    smoothing: float,
) -> tuple[Vec2, ...]:
    offsets = _smooth_round_rect_path_offsets(
        width,
        height,
        rounding,
        smoothing,
    )
    return tuple((x0 + offset_x, y0 + offset_y) for offset_x, offset_y in offsets)


@lru_cache(maxsize=256)
def _smooth_round_rect_path_offsets_array(
    width: float,
    height: float,
    rounding: float,
    smoothing: float,
) -> np.ndarray:
    """Cache the immutable float32 geometry independently of screen position."""
    offsets = _smooth_round_rect_path_offsets(width, height, rounding, smoothing)
    points = np.asarray(offsets, dtype=np.float32)
    points.setflags(write=False)
    return points


@lru_cache(maxsize=256)
def _smooth_round_rect_path_array(
    x0: float,
    y0: float,
    width: float,
    height: float,
    rounding: float,
    smoothing: float,
) -> np.ndarray:
    """Return the identical cached path in SlimGUI's zero-copy array form."""
    # Moving a box changes its absolute cache key but not its relative mesh.
    # Copy the cached float32 points, preserving the original float32 cast and
    # addition order without converting every point from Python on each move.
    points = _smooth_round_rect_path_offsets_array(
        width,
        height,
        rounding,
        smoothing,
    ).copy()
    points += np.asarray((float(x0), float(y0)), dtype=np.float32)
    points.setflags(write=False)
    return points


@lru_cache(maxsize=256)
def _smooth_round_rect_path_buffer(
    x0: float, y0: float, width: float, height: float,
    rounding: float, smoothing: float,
) -> memoryview:
    # A buffer bypasses SlimGUI's sequence-overload probe for NumPy arrays.
    # It owns a strong reference to the immutable, contiguous float32 points.
    # This buffer already caches the absolute path. Bypass the array cache so
    # scrolling does not insert/evict the same moving shape in two LRU tables.
    return memoryview(_smooth_round_rect_path_array.__wrapped__(
        x0, y0, width, height, rounding, smoothing,
    ))


def _append_smooth_round_rect_path(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    rounding: float,
    smoothing: float,
) -> None:
    """Build a closed continuous-corner rectangle path.

    The tangent points stay on the same straight edges as the native ImGui
    rounded rectangle, so layout and hit rectangles do not change when the
    visual smoothing slider moves.
    """
    x0, y0 = pmin
    width = float(pmax[0]) - float(x0)
    height = float(pmax[1]) - float(y0)
    points = _smooth_round_rect_path_points(
        float(x0),
        float(y0),
        width,
        height,
        float(rounding),
        float(smoothing),
    )
    dl.path_clear()
    for point in points:
        dl.path_line_to(point)


def _use_smooth_corners(
    rounding: float,
    pmin: Vec2,
    pmax: Vec2,
    *,
    target: str = "controls",
    spec: tuple[float, bool, bool] | None = None,
) -> bool:
    smoothing, surfaces, square = _corner_spec() if spec is None else spec
    return (
        not square
        and smoothing > _CORNER_SMOOTHING_EPSILON
        and float(rounding) > _CORNER_SMOOTHING_EPSILON
        and pmax[0] > pmin[0]
        and pmax[1] > pmin[1]
        and (target != "surfaces" or surfaces)
    )


def draw_smooth_rect_filled(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    color: int,
    rounding: float,
    *,
    # Unqualified calls are legacy shared controls.  Structural panels pass
    # ``target="surfaces"`` explicitly so the scope preference remains
    # meaningful without silently disabling smoothing on older controls.
    target: str = "controls",
    _spec=None,
    _visible: bool | None = None,
) -> None:
    """Draw a solid rectangle with optional scope-controlled smoothing."""
    if not (_rect_visible(dl, pmin, pmax) if _visible is None else _visible):
        return
    spec = _corner_spec() if _spec is None else _spec
    rounding = _rect_rounding(rounding, spec, target)
    if target == "controls" and float(rounding) <= _FAST_NATIVE_FILL_MAX_RADIUS:
        if frame_stats.ENABLED:
            frame_stats.count("native_round_fill")
        dl.add_rect_filled(pmin, pmax, color, rounding)
        return
    if _use_smooth_corners(rounding, pmin, pmax, target=target, spec=spec):
        _draw_smooth_filled(
            dl, pmin, pmax, rounding, color, spec[0], target=target
        )
    else:
        dl.add_rect_filled(pmin, pmax, color, rounding)


def draw_smooth_rect_fills(dl, fills, *, target: str = "controls") -> None:
    """Draw adjacent layers with one live clip/theme lookup, preserving order."""
    try:
        clip = dl.get_clip_rect_min(), dl.get_clip_rect_max()
    except AttributeError:
        clip = None
    spec = None
    for pmin, pmax, color, rounding in fills:
        if not _rect_visible(dl, pmin, pmax, _clip=clip):
            continue
        # Most layered control frames have a custom outer rim followed by
        # one or two compact native layers.  Avoid routing those layers back
        # through the public helper after visibility and clip were resolved.
        if spec is None:
            spec = _corner_spec()
        rounding_value = _rect_rounding(rounding, spec, target)
        if target == "controls" and rounding_value <= _FAST_NATIVE_FILL_MAX_RADIUS:
            if frame_stats.ENABLED:
                frame_stats.count("native_round_fill")
            dl.add_rect_filled(pmin, pmax, color, rounding_value)
            continue
        draw_smooth_rect_filled(
            dl,
            pmin,
            pmax,
            color,
            rounding_value,
            target=target,
            _spec=spec,
            _visible=True,
        )


def draw_smooth_rect(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    color: int,
    rounding: float,
    thickness: float,
    *,
    target: str = "controls",
) -> None:
    """Draw a rectangle outline with optional scope-controlled smoothing."""
    if thickness <= 0.0 or not _rect_visible(dl, pmin, pmax, thickness * 0.5 + 2.0):
        return
    spec = _corner_spec()
    rounding = _rect_rounding(rounding, spec, target)
    if target != "controls" or rounding > _FAST_NATIVE_FILL_MAX_RADIUS:
        if _use_smooth_corners(rounding, pmin, pmax, target=target, spec=spec):
            _draw_smooth_stroke(dl, pmin, pmax, rounding, color, thickness, spec[0])
            return
    dl.add_rect(pmin, pmax, color, rounding, thickness=thickness)


def corner_arc_points(pmin: Vec2, pmax: Vec2, rounding: float, *, trim: float = 0.0, left: bool = False,
                      target: str = "controls", segments: int = 12) -> tuple[Vec2, ...]:
    """Bottom-right (with ``left``: bottom-left) corner curve of the outline ``draw_smooth_rect`` would stroke.

    Honors the same smoothing, radius growth, native fallback and square policy, so a
    stroke along these points stays on that corner.  ``trim`` shortens both ends by a
    length in pixels.  A square corner has no curve and returns no points.
    """
    spec = _corner_spec()
    half = max(0.0, min(pmax[0] - pmin[0], pmax[1] - pmin[1]) * 0.5)
    base = min(_rect_rounding(rounding, spec, target), half)
    if base <= _CORNER_SMOOTHING_EPSILON:
        return ()
    native = target == "controls" and base <= _FAST_NATIVE_FILL_MAX_RADIUS
    if native or not _use_smooth_corners(base, pmin, pmax, target=target, spec=spec):
        radius, exponent = base, 2.0
    else:
        radius = _smooth_corner_radius(base, half, spec[0])
        exponent = _smooth_corner_exponent(spec[0])
    margin = min(math.pi * 0.2, max(0.0, trim) / radius)
    centre = (pmin[0] + radius if left else pmax[0] - radius, pmax[1] - radius)
    start, span = (math.pi * 0.5 if left else 0.0) + margin, math.pi * 0.5 - margin * 2
    return tuple(_superellipse_corner_point(centre, radius, start + span * index / segments, exponent)
                 for index in range(segments + 1))


def _smooth_rect_y_bounds(
    x: float,
    pmin: Vec2,
    pmax: Vec2,
    radius: float,
    exponent: float,
) -> tuple[float, float]:
    """Return the top/bottom silhouette at one column of a superellipse."""
    x0, y0 = pmin
    x1, y1 = pmax
    if radius <= 0.0:
        return y0, y1
    if x < x0 + radius:
        dx = (x0 + radius - x) / radius
        offset = radius * max(0.0, 1.0 - dx**exponent) ** (1.0 / exponent)
        return y0 + radius - offset, y1 - radius + offset
    if x > x1 - radius:
        dx = (x - (x1 - radius)) / radius
        offset = radius * max(0.0, 1.0 - dx**exponent) ** (1.0 / exponent)
        return y0 + radius - offset, y1 - radius + offset
    return y0, y1


def _smooth_gradient_band_positions(
    pmin: Vec2,
    pmax: Vec2,
    radius: float,
    exponent: float,
    bands: int,
) -> tuple[float, ...]:
    """Return strip boundaries with dense samples at both smooth corners.

    Uniform strips become very wide when a panel expands. The first and last
    strip then approximate an entire continuous corner with one triangle,
    which makes an otherwise smooth end look pointed. Keep a modest uniform
    density for the color transition and inject the exact x coordinates used
    by the sampled superellipse corners.
    """
    x0 = float(pmin[0])
    x1 = float(pmax[0])
    width = max(1.0, x1 - x0)
    band_count = max(
        8,
        min(96, max(int(bands), int(math.ceil(width / 24.0)))),
    )
    positions = {
        x0 + width * index / band_count
        for index in range(band_count + 1)
    }

    if radius > _CORNER_SMOOTHING_EPSILON:
        center = (x0 + radius, float(pmin[1]) + radius)
        smoothing = (
            max(
                _SMOOTH_EXPONENT_MIN,
                min(_SMOOTH_EXPONENT_MAX, float(exponent)),
            )
            - _SMOOTH_EXPONENT_MIN
        ) / (_SMOOTH_EXPONENT_MAX - _SMOOTH_EXPONENT_MIN)
        segment_count = _smooth_corner_segment_count(
            radius,
            smoothing * _CORNER_SMOOTHING_MAX,
        )
        for index in range(segment_count + 1):
            progress = index / segment_count
            corner_x = _superellipse_corner_point(
                center,
                radius,
                math.pi + math.pi * 0.5 * progress,
                exponent,
            )[0]
            corner_x = max(x0, min(x0 + radius, corner_x))
            positions.add(corner_x)
            positions.add(x1 - (corner_x - x0))

    ordered = sorted(positions)
    filtered = [ordered[0]]
    for position in ordered[1:]:
        if position - filtered[-1] > _CORNER_SMOOTHING_EPSILON:
            filtered.append(position)
    if x1 - filtered[-1] > _CORNER_SMOOTHING_EPSILON:
        filtered.append(x1)
    else:
        filtered[-1] = x1
    return tuple(filtered)


def _draw_list_buffer_value(dl: imgui.DrawList, name: str) -> int | None:
    """Read a SlimGUI buffer property across property/method bindings."""
    try:
        value = getattr(dl, name)
        if callable(value):
            value = value()
        return int(value)
    except (AttributeError, TypeError, ValueError):
        return None


_VTX_BUFFER_DTYPE = np.dtype(
    [("pos", "<f4", (2,)), ("uv", "<f4", (2,)), ("col", "<u4")]
)


@lru_cache(maxsize=64)
def _vertex_bytes_type(size: int) -> type[ctypes.Array[ctypes.c_uint8]]:
    return ctypes.c_uint8 * size


@lru_cache(maxsize=128)
def _gradient_color_endpoints(left_u32: int, right_u32: int):
    # Pack through ImGui on every call before consulting this cache, so live
    # style alpha and endpoint colors remain part of the key.
    left = np.array(
        [(left_u32 >> shift) & 0xFF for shift in (0, 8, 16, 24)],
        dtype=np.float32,
    )
    right = np.array(
        [(right_u32 >> shift) & 0xFF for shift in (0, 8, 16, 24)],
        dtype=np.float32,
    )
    delta = right - left
    left.setflags(write=False)
    delta.setflags(write=False)
    return left, delta


def _shade_vertex_range_linear_gradient(
    dl: imgui.DrawList,
    start: int,
    end: int,
    x0: float,
    x1: float,
    left_color: Color,
    right_color: Color,
) -> bool:
    """Assign gradient endpoint colors while preserving fill AA coverage."""
    vertex_count = _draw_list_buffer_value(dl, "vtx_buffer_size")
    vertex_address = _draw_list_buffer_value(dl, "vtx_buffer_data")
    if (
        ctypes.sizeof(_ImDrawVert) != _IM_DRAW_VERT_SIZE
        or _VTX_BUFFER_DTYPE.itemsize != _IM_DRAW_VERT_SIZE
        or vertex_count is None
        or vertex_address is None
        or vertex_address <= 0
        or start < 0
        or end <= start
        or end > vertex_count
    ):
        return False

    width = max(1.0, float(x1) - float(x0))
    # Map only the shaded range; the ctypes array type is cached per size so
    # each frame does not build a fresh type spanning the whole vertex buffer.
    raw = _vertex_bytes_type((end - start) * _IM_DRAW_VERT_SIZE).from_address(
        vertex_address + start * _IM_DRAW_VERT_SIZE
    )
    segment = np.frombuffer(raw, dtype=_VTX_BUFFER_DTYPE)

    # Endpoints go through ImGui's own packing so the byte order (RGBA/BGRA)
    # always matches the renderer; the gradient then interpolates per byte.
    left_u32 = int(imgui.get_color_u32(left_color))
    right_u32 = int(imgui.get_color_u32(right_color))
    left_bytes, delta = _gradient_color_endpoints(left_u32, right_u32)

    t = np.clip((segment["pos"][:, 0] - np.float32(x0)) / width, 0.0, 1.0)
    channels = left_bytes + delta * t[:, None]
    packed = np.clip(channels + 0.5, 0.0, 255.0).astype(np.uint8)

    coverage_alpha = segment["col"] >> 24
    gradient_alpha = packed[:, 3].astype(np.uint32)
    final_alpha = (coverage_alpha * gradient_alpha + 127) // 255
    packed[:, 3] = final_alpha
    # The four already-rounded bytes encode the same RGBA integer directly;
    # avoid separate uint32 arrays for each shift and bitwise combination.
    segment["col"] = packed.view("<u4").reshape(-1)
    return True


@lru_cache(maxsize=128)
def _smooth_gradient_path_array(x0, y0, width, height, rounding, smoothing):
    # Preserve path_line_to's double-add then float32 conversion exactly.
    points = np.asarray(
        _smooth_round_rect_path_points(x0, y0, width, height, rounding, smoothing),
        dtype=np.float32,
    )
    points.setflags(write=False)
    return points


def _draw_smooth_vertex_gradient(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    rounding: float,
    smoothing: float,
    left_color: Color,
    right_color: Color,
) -> bool:
    """Draw one smooth mesh and let the renderer interpolate vertex colors."""
    start = _draw_list_buffer_value(dl, "vtx_buffer_size")
    if start is None or _draw_list_buffer_value(dl, "vtx_buffer_data") is None:
        return False
    # White creates a 0-255 coverage mask in ImGui's anti-aliased fringe.
    if _can_batch_smooth_paths(dl):
        points = _smooth_gradient_path_array(
            float(pmin[0]), float(pmin[1]),
            float(pmax[0]) - float(pmin[0]), float(pmax[1]) - float(pmin[1]),
            float(rounding), float(smoothing),
        )
        dl.add_convex_poly_filled(points, 0xFFFFFFFF)
    else:
        _append_smooth_round_rect_path(dl, pmin, pmax, rounding, smoothing)
        dl.path_fill_convex(0xFFFFFFFF)
    end = _draw_list_buffer_value(dl, "vtx_buffer_size")
    if end is None:
        return True
    _shade_vertex_range_linear_gradient(
        dl,
        start,
        end,
        float(pmin[0]),
        float(pmax[0]),
        left_color,
        right_color,
    )
    return True


def draw_smooth_gradient_rect_filled(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    left_color: Color,
    right_color: Color,
    rounding: float,
    *,
    target: str = "controls",
    bands: int = 28,
) -> None:
    """Draw a horizontal gradient whose silhouette follows the smoothing scope."""
    if not _rect_visible(dl, pmin, pmax):
        return
    if frame_stats.ENABLED:
        frame_stats.count("gradient_rect")
    spec = _corner_spec()
    rounding = _rect_rounding(rounding, spec, target)
    if not _use_smooth_corners(rounding, pmin, pmax, target=target, spec=spec):
        dl.add_rect_filled_multi_color_rounded(
            pmin,
            pmax,
            imgui.get_color_u32(left_color),
            imgui.get_color_u32(right_color),
            imgui.get_color_u32(right_color),
            imgui.get_color_u32(left_color),
            rounding,
            imgui.DrawFlags.ROUND_CORNERS_ALL,
        )
        return

    smoothing = spec[0]
    if _draw_smooth_vertex_gradient(
        dl,
        pmin,
        pmax,
        rounding,
        smoothing,
        left_color,
        right_color,
    ):
        return

    # Test doubles and older bindings without writable draw-list vertices use
    # a geometry-safe fallback. Real SlimGUI takes the continuous path above.
    width = max(1.0, pmax[0] - pmin[0])
    height = max(1.0, pmax[1] - pmin[1])
    base_radius = min(max(0.0, float(rounding)), min(width, height) * 0.5)
    radius = _smooth_corner_radius(base_radius, min(width, height) * 0.5, smoothing)
    exponent = _smooth_corner_exponent(smoothing)
    positions = _smooth_gradient_band_positions(
        pmin,
        pmax,
        radius,
        exponent,
        bands,
    )
    for x0, x1 in zip(positions, positions[1:]):
        xm = (x0 + x1) * 0.5
        top0, bottom0 = _smooth_rect_y_bounds(x0, pmin, pmax, radius, exponent)
        top1, bottom1 = _smooth_rect_y_bounds(x1, pmin, pmax, radius, exponent)
        t = max(0.0, min(1.0, (xm - pmin[0]) / width))
        color = tuple(
            left_color[channel] + (right_color[channel] - left_color[channel]) * t
            for channel in range(4)
        )
        dl.add_convex_poly_filled(
            [(x0, top0), (x1, top1), (x1, bottom1), (x0, bottom0)],
            imgui.get_color_u32(color),
        )


@lru_cache(maxsize=8)
def _draw_list_type_can_batch_smooth_paths(draw_list_type: type) -> bool:
    """Whether a draw-list binding exposes the complete batched path API."""
    draw_flags = getattr(imgui, "DrawFlags", None)
    return (
        callable(getattr(draw_list_type, "add_convex_poly_filled", None))
        and callable(getattr(draw_list_type, "add_polyline", None))
        and draw_flags is not None
        and hasattr(draw_flags, "CLOSED")
    )


def _can_batch_smooth_paths(dl: imgui.DrawList) -> bool:
    return _draw_list_type_can_batch_smooth_paths(type(dl))


def _draw_smooth_filled(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    rounding: float,
    color: int,
    smoothing: float | None = None,
    *,
    target: str = "controls",
) -> None:
    if frame_stats.ENABLED:
        frame_stats.count("smooth_fill_request")
    if smoothing is None:
        smoothing = _corner_smoothing()
    if target == "controls" and float(rounding) <= _FAST_NATIVE_FILL_MAX_RADIUS:
        if frame_stats.ENABLED:
            frame_stats.count("native_round_fill")
        dl.add_rect_filled(pmin, pmax, color, rounding)
        return
    if frame_stats.ENABLED:
        frame_stats.count("custom_smooth_fill")
    if not _can_batch_smooth_paths(dl):
        _append_smooth_round_rect_path(dl, pmin, pmax, rounding, smoothing)
        dl.path_fill_convex(color)
        return

    x0, y0 = pmin
    points = _smooth_round_rect_path_buffer(
        float(x0),
        float(y0),
        float(pmax[0]) - float(x0),
        float(pmax[1]) - float(y0),
        float(rounding),
        float(smoothing),
    )
    dl.add_convex_poly_filled(points, color)


def _draw_smooth_stroke(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    rounding: float,
    color: int,
    thickness: float,
    smoothing: float | None = None,
) -> None:
    if frame_stats.ENABLED:
        frame_stats.count("smooth_stroke")
    if smoothing is None:
        smoothing = _corner_smoothing()
    if _can_batch_smooth_paths(dl):
        x0, y0 = pmin
        points = _smooth_round_rect_path_buffer(
            float(x0),
            float(y0),
            float(pmax[0]) - float(x0),
            float(pmax[1]) - float(y0),
            float(rounding),
            float(smoothing),
        )
        dl.add_polyline(
            points,
            color,
            flags=imgui.DrawFlags.CLOSED,
            thickness=thickness,
        )
        return

    _append_smooth_round_rect_path(
        dl,
        pmin,
        pmax,
        rounding,
        smoothing,
    )
    # The path has no duplicate endpoint.  CLOSED supplies the final join
    # between adjacent samples on the top-left curve, so it cannot create a
    # cross-corner seam even at 100% smoothing.
    dl.path_stroke(color, 1, thickness)


def _is_opaque_color(color: StateColor | Color | None) -> bool:
    """Whether every state of a color can be safely composited as a solid ring."""
    try:
        return _is_opaque_color_cached(color)
    except TypeError:
        return _is_opaque_color_cached.__wrapped__(color)


@lru_cache(maxsize=256)
def _is_opaque_color_cached(color: StateColor | Color | None) -> bool:
    if color is None:
        return True
    if isinstance(color, StateColor):
        colors = (color.normal, color.hovered, color.pressed, color.disabled)
    else:
        colors = (color,)
    return all(len(value) < 4 or value[3] >= 0.999 for value in colors)


def _can_use_nested_layers(
    fill: StateColor | Color | None,
    layers: tuple[StrokeLayer, ...],
) -> bool:
    """Nested fills are safe only when every composited layer is opaque."""
    try:
        return _can_use_nested_layers_cached(fill, layers)
    except TypeError:
        return _can_use_nested_layers_cached.__wrapped__(fill, layers)


@lru_cache(maxsize=512)
def _can_use_nested_layers_cached(
    fill: StateColor | Color | None,
    layers: tuple[StrokeLayer, ...],
) -> bool:
    return fill is not None and _is_opaque_color(fill) and all(
        _is_opaque_color(color) for color, _ in layers
    )


def draw_stroke_layers(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    rounding: float,
    layers: tuple[StrokeLayer, ...],
    st: WidgetState = STATIC_STATE,
    *,
    target: str = "controls",
    _visible: bool | None = None,
    _spec=None,
) -> float:
    """由外到内连续贴合地画多层描边,返回占用的总内缩宽度。

    第 i 层中心线内缩 = 前面各层宽度之和 + 本层宽 *0.5;圆角随内缩同步收小保持同心。
    这是旧 CustomWidgets._draw_border_layers 的泛化版(支持每层不同宽度 + 状态色)。
    """
    visible = _rect_visible(dl, pmin, pmax) if _visible is None else _visible
    spec = (_corner_spec() if visible else None) if _spec is None else _spec
    if spec is not None:
        rounding = _rect_rounding(rounding, spec, target)
    inset = 0.0
    for color, width in layers:
        width = max(0.0, float(width))
        if width <= 0.0:
            continue
        center = inset + width * 0.5
        bmin, bmax = inset_rect(pmin, pmax, center)
        if bmax[0] <= bmin[0] or bmax[1] <= bmin[1]:
            break
        picked = st.pick(color)
        if not visible or (len(picked) > 3 and picked[3] <= 0.0):
            # Fully transparent rims still reserve their inset but draw nothing.
            inset += width
            continue
        col = imgui.get_color_u32(picked)
        _rounding = max(0.0, float(rounding) - center)
        if (
            (target != "controls" or _rounding > _FAST_NATIVE_FILL_MAX_RADIUS)
            and _use_smooth_corners(_rounding, bmin, bmax, target=target, spec=spec)
        ):
            _draw_smooth_stroke(dl, bmin, bmax, _rounding, col, width, spec[0])
        else:
            dl.add_rect(bmin, bmax, col, _rounding, thickness=width)
        inset += width
    return inset


def draw_nested_box(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    rounding: float,
    layers: tuple[StrokeLayer, ...],
    fill: StateColor | Color | None = None,
    st: WidgetState = STATIC_STATE,
    *,
    target: str = "controls",
    _known_opaque: bool = False,
) -> tuple[Vec2, Vec2]:
    """嵌套实心圆角矩形画外框(对比 ``draw_stroke_layers`` 线框,避免圆角接缝/溢色)。

    layers 由外到内 ``((color, width), ...)``;fill 为最内侧内容底色(None 跳过)。
    不透明层走嵌套填充；半透明层自动回退到原描边路径以保留混合语义。
    返回 (cmin, cmax)。
    """
    pmin, pmax = _pixel_snap_rect(pmin, pmax)
    width = pmax[0] - pmin[0]
    height = pmax[1] - pmin[1]
    rounding = min(max(0.0, float(rounding)), min(width, height) * 0.5)
    visible = _rect_visible(dl, pmin, pmax)
    spec = _corner_spec() if visible else None
    if spec is not None:
        rounding = _rect_rounding(rounding, spec, target)
    if not _known_opaque and not _can_use_nested_layers(fill, layers):
        if visible and fill is not None:
            fill_color = imgui.get_color_u32(st.pick(fill))
            if _use_smooth_corners(rounding, pmin, pmax, target=target, spec=spec):
                _draw_smooth_filled(
                    dl, pmin, pmax, rounding, fill_color, spec[0], target=target
                )
            else:
                dl.add_rect_filled(pmin, pmax, fill_color, rounding)
        inset = draw_stroke_layers(
            dl, pmin, pmax, rounding, layers, st, target=target,
            _visible=visible, _spec=spec,
        )
        return inset_rect(pmin, pmax, inset)
    if visible and target == "controls" and rounding <= _FAST_NATIVE_FILL_MAX_RADIUS:
        # Compact controls always resolve to native rounded fills; skip the
        # per-layer smoothing dispatch on this per-frame hot path.
        x0, y0 = pmin
        x1, y1 = pmax
        inset = 0.0
        for color, width in layers:
            width = max(0.0, float(width))
            if width <= 0.0:
                continue
            if x1 - x0 <= 2.0 * inset or y1 - y0 <= 2.0 * inset:
                return inset_rect(pmin, pmax, inset)
            dl.add_rect_filled(
                (x0 + inset, y0 + inset), (x1 - inset, y1 - inset),
                imgui.get_color_u32(st.pick(color)), max(0.0, rounding - inset),
            )
            inset += width
        cmin, cmax = inset_rect(pmin, pmax, inset)
        if fill is not None and cmax[0] > cmin[0] and cmax[1] > cmin[1]:
            dl.add_rect_filled(
                cmin, cmax, imgui.get_color_u32(st.pick(fill)),
                max(0.0, rounding - inset),
            )
        return cmin, cmax
    inset = 0.0
    for color, width in layers:
        width = max(0.0, float(width))
        if width <= 0.0:
            continue
        bmin, bmax = inset_rect(pmin, pmax, inset)
        if bmax[0] <= bmin[0] or bmax[1] <= bmin[1]:
            return bmin, bmax
        if not visible:
            inset += width
            continue
        layer_rounding = max(0.0, rounding - inset)
        layer_color = imgui.get_color_u32(st.pick(color))
        if _use_smooth_corners(layer_rounding, bmin, bmax, target=target, spec=spec):
            _draw_smooth_filled(
                dl, bmin, bmax, layer_rounding, layer_color, spec[0], target=target
            )
        else:
            dl.add_rect_filled(bmin, bmax, layer_color, layer_rounding)
        inset += width
    cmin, cmax = inset_rect(pmin, pmax, inset)
    if visible and fill is not None and cmax[0] > cmin[0] and cmax[1] > cmin[1]:
        fill_rounding = max(0.0, rounding - inset)
        fill_color = imgui.get_color_u32(st.pick(fill))
        if _use_smooth_corners(fill_rounding, cmin, cmax, target=target, spec=spec):
            _draw_smooth_filled(
                dl, cmin, cmax, fill_rounding, fill_color, spec[0], target=target
            )
        else:
            dl.add_rect_filled(cmin, cmax, fill_color, fill_rounding)
    return cmin, cmax


# Styles are frozen and usually module/theme cached, so an identity lookup
# (strong ref + ``is`` check) skips re-hashing nested StateColor dataclasses.
_NESTED_BOX_CACHE: dict[int, tuple[BoxStyle, bool]] = {}


def _can_use_nested_box(style: BoxStyle) -> bool:
    """Nested fills avoid overlapping AA edges without changing alpha blending."""
    cached = _NESTED_BOX_CACHE.get(id(style))
    if cached is not None and cached[0] is style:
        return cached[1]
    result = _can_use_nested_layers(style.fill, style.strokes)
    if len(_NESTED_BOX_CACHE) >= 1024:
        _NESTED_BOX_CACHE.clear()
    _NESTED_BOX_CACHE[id(style)] = (style, result)
    return result


def paint_box(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    style: BoxStyle,
    st: WidgetState = STATIC_STATE,
    *,
    target: str = "controls",
) -> tuple[Vec2, Vec2]:
    """填底 + 逐层描边,返回内容区 (cmin, cmax)。所有自绘控件共用的盒子骨架。"""
    if frame_stats.ENABLED:
        frame_stats.count("paint_box")
    if _can_use_nested_box(style):
        return draw_nested_box(
            dl, pmin, pmax, style.rounding, style.strokes, style.fill, st,
            target=target, _known_opaque=True,
        )
    # Both the opaque nested path and the translucent stroke fallback share
    # the same pixel-aligned outer edge. This prevents half-pixel AA fringes
    # from returning whenever a theme uses a translucent border.
    pmin, pmax = _pixel_snap_rect(pmin, pmax)
    rounding = min(
        max(0.0, float(style.rounding)),
        max(0.0, min(pmax[0] - pmin[0], pmax[1] - pmin[1]) * 0.5),
    )
    visible = _rect_visible(dl, pmin, pmax)
    spec = _corner_spec() if visible else None
    if spec is not None:
        rounding = _rect_rounding(rounding, spec, target)
    if style.fill and visible:
        fill_color = imgui.get_color_u32(st.pick(style.fill))
        if _use_smooth_corners(rounding, pmin, pmax, target=target, spec=spec):
            _draw_smooth_filled(
                dl, pmin, pmax, rounding, fill_color, spec[0], target=target
            )
        else:
            dl.add_rect_filled(pmin, pmax, fill_color, rounding)
    inset = draw_stroke_layers(
        dl, pmin, pmax, rounding, style.strokes, st, target=target,
        _visible=visible, _spec=spec,
    )
    return inset_rect(pmin, pmax, inset)


# ---------------------------------------------------------------------------
# 圆形原语
# ---------------------------------------------------------------------------

_CIRCLE_ERROR_SCALE = 0.25
_CIRCLE_SEGMENTS_MIN = 32
_CIRCLE_SEGMENTS_MAX = 256


@lru_cache(maxsize=256)
def _circle_segment_count_cached(radius: float, style_error: float) -> int:
    """Return a bounded circle density for the current on-screen radius."""
    radius = max(0.0, float(radius))
    if radius <= 0.0:
        return _CIRCLE_SEGMENTS_MIN
    error = max(1e-3, min(radius, float(style_error) * _CIRCLE_ERROR_SCALE))
    angle = math.acos(max(-1.0, min(1.0, 1.0 - error / radius)))
    if angle <= 1e-6:
        return _CIRCLE_SEGMENTS_MAX
    segments = int(math.ceil(math.pi / angle))
    segments = int(math.ceil(segments / 4.0)) * 4
    return max(_CIRCLE_SEGMENTS_MIN, min(_CIRCLE_SEGMENTS_MAX, segments))


def _circle_segment_count(radius: float) -> int:
    """Use the DPI-adjusted ImGui error with a tighter HUD-circle tolerance."""
    try:
        style_error = float(imgui.get_style().circle_tessellation_max_error)
    except (AttributeError, TypeError, ValueError):
        style_error = 0.30
    return _circle_segment_count_cached(
        round(max(0.0, float(radius)), 3),
        round(max(1e-3, style_error), 4),
    )


def draw_circle_filled(
    dl: imgui.DrawList,
    center: Vec2,
    radius: float,
    color: Color,
) -> None:
    """填充圆:按屏幕半径显式提高细分,避免小型 HUD 圆露出多边形边缘。"""
    radius = max(0.0, float(radius))
    if radius <= 0.0:
        return
    if frame_stats.ENABLED:
        frame_stats.count("circle")
    dl.add_circle_filled(
        center,
        radius,
        imgui.get_color_u32(color),
        _circle_segment_count(radius),
    )


def draw_circle(
    dl: imgui.DrawList,
    center: Vec2,
    radius: float,
    color: Color,
    thickness: float = 1.0,
) -> None:
    """描边圆:与填充圆共享 DPI 感知的高密度轮廓。"""
    radius = max(0.0, float(radius))
    if radius <= 0.0:
        return
    dl.add_circle(
        center,
        radius,
        imgui.get_color_u32(color),
        _circle_segment_count(radius),
        thickness,
    )


_GRADIENT_CIRCLE_COLORS: dict[tuple[int, float, int, int, int], np.ndarray] = {}


def _vertex_range(dl: imgui.DrawList, start: int, end: int) -> np.ndarray | None:
    """Map vertices ``[start, end)`` of the draw list's live vertex buffer."""
    address = _draw_list_buffer_value(dl, "vtx_buffer_data")
    if address is None or address <= 0:
        return None
    raw = _vertex_bytes_type((end - start) * _IM_DRAW_VERT_SIZE).from_address(
        address + start * _IM_DRAW_VERT_SIZE
    )
    return np.frombuffer(raw, dtype=_VTX_BUFFER_DTYPE)


def draw_gradient_circle_filled(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    left_color: Color,
    right_color: Color,
) -> None:
    """Draw a pixel-aligned circle with a true horizontal vertex gradient."""
    pmin, pmax = _pixel_snap_rect(pmin, pmax)
    diameter = min(pmax[0] - pmin[0], pmax[1] - pmin[1])
    radius = max(0.0, diameter * 0.5)
    if radius <= 0.0:
        return
    center = ((pmin[0] + pmax[0]) * 0.5, (pmin[1] + pmax[1]) * 0.5)
    start = _draw_list_buffer_value(dl, "vtx_buffer_size")
    if start is None:
        fallback = tuple(
            (left_color[channel] + right_color[channel]) * 0.5
            for channel in range(4)
        )
        draw_circle_filled(dl, center, radius, fallback)
        return
    segments = _circle_segment_count(radius)
    dl.add_circle_filled(center, radius, 0xFFFFFFFF, segments)
    end = _draw_list_buffer_value(dl, "vtx_buffer_size")
    if end is None:
        return
    # Pixel-snapped circles with the same radius and endpoint colors emit the
    # same mesh relative to their left edge, so reuse the packed colors.
    key = (
        end - start, radius, segments,
        int(imgui.get_color_u32(left_color)), int(imgui.get_color_u32(right_color)),
    )
    colors = _GRADIENT_CIRCLE_COLORS.get(key)
    if colors is not None:
        vertices = _vertex_range(dl, start, end)
        if vertices is not None:
            vertices["col"] = colors
        return
    if _shade_vertex_range_linear_gradient(
        dl,
        start,
        end,
        center[0] - radius,
        center[0] + radius,
        left_color,
        right_color,
    ):
        vertices = _vertex_range(dl, start, end)
        if vertices is not None:
            shaded = vertices["col"].copy()
            shaded.setflags(write=False)
            if len(_GRADIENT_CIRCLE_COLORS) >= 64:
                _GRADIENT_CIRCLE_COLORS.clear()
            _GRADIENT_CIRCLE_COLORS[key] = shaded


def draw_gradient_circle_surface(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    left_color: Color,
    right_color: Color,
    layers: tuple[StrokeLayer, ...] = (),
    st: WidgetState = STATIC_STATE,
) -> None:
    """Draw a gradient disc and exact nested filled-circle border rings."""
    pmin, pmax = _pixel_snap_rect(pmin, pmax)
    diameter = min(pmax[0] - pmin[0], pmax[1] - pmin[1])
    radius = max(0.0, diameter * 0.5)
    if radius <= 0.0:
        return
    center = ((pmin[0] + pmax[0]) * 0.5, (pmin[1] + pmax[1]) * 0.5)
    inset = 0.0
    for color, width in layers:
        layer_radius = radius - inset
        if layer_radius <= 0.0:
            return
        picked = st.pick(color)
        if picked is not None:
            draw_circle_filled(dl, center, layer_radius, picked)
        inset += max(0.0, float(width))
    fill_radius = radius - inset
    if fill_radius <= 0.0:
        return
    draw_gradient_circle_filled(
        dl,
        (center[0] - fill_radius, center[1] - fill_radius),
        (center[0] + fill_radius, center[1] + fill_radius),
        left_color,
        right_color,
    )


# ---------------------------------------------------------------------------
# 内容渲染小件(都画进 paint_box 给出的矩形里)
# ---------------------------------------------------------------------------


def draw_visibility_eye(dl: imgui.DrawList, pmin: Vec2, pmax: Vec2, visible: bool, tint: Color,
                        side: float = 0.0) -> None:
    """The layer-visibility eye centered in a rect: an open eye with a pupil, or slashed when hidden.

    ``side`` is the square the eye fills; 0 uses the rect's short edge.
    """
    side = side if side > 0.0 else min(pmax[0] - pmin[0], pmax[1] - pmin[1])
    center = ((pmin[0] + pmax[0]) * 0.5, (pmin[1] + pmax[1]) * 0.5)
    radius_x = max(3.0, side * 0.28)
    radius_y = max(2.0, side * 0.18)
    color = imgui.get_color_u32(tint)
    dl.add_ellipse(center, (radius_x, radius_y), color, 0.0, 20, 1.4)
    if visible:
        dl.add_circle_filled(center, max(1.0, radius_y * 0.5), color, 16)
    else:
        dl.add_line((center[0] - radius_x, center[1] - radius_y), (center[0] + radius_x, center[1] + radius_y),
                    color, 1.4)


def draw_centered_icon(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    icon: str,
    icon_size: Vec2,
    tint: Color,
    *, flip_x: bool = False,
) -> None:
    """在矩形中居中绘制 icon。icon_size 任一维 <=0 时按矩形短边 0.55 自适应。"""
    if frame_stats.ENABLED:
        frame_stats.count("icon")
    width = pmax[0] - pmin[0]
    height = pmax[1] - pmin[1]
    icon_w = icon_size[0] if icon_size[0] > 0 else min(width, height) * 0.55
    icon_h = icon_size[1] if icon_size[1] > 0 else icon_w
    icon_x = pmin[0] + (width - icon_w) * 0.5
    icon_y = pmin[1] + (height - icon_h) * 0.5
    texture_id = TexturePool.get_tex_id(icon)
    if TexturePool.is_placeholder_tex_id(texture_id) and _draw_image_editor_icon_fallback(
        dl,
        (icon_x, icon_y),
        (icon_w, icon_h),
        icon,
        imgui.get_color_u32(tint),
    ):
        return
    dl.add_image(
        texture_id,
        (icon_x, icon_y),
        (icon_x + icon_w, icon_y + icon_h),
        uv_min=(1, 0) if flip_x else (0, 0),
        uv_max=(0, 1) if flip_x else (1, 1),
        col=imgui.get_color_u32(tint),
    )


def _draw_image_editor_icon_fallback(
    dl: imgui.DrawList,
    origin: Vec2,
    size: Vec2,
    icon: str,
    color: int,
) -> bool:
    """Draw lightweight rail glyphs while their async texture is uploading."""
    if icon not in {
        "material_symbols/brush",
        "material_symbols/ink_eraser",
        "material_symbols/auto_fix_high",
        "material_symbols/rotate_left",
        "material_symbols/rotate_right",
        "material_symbols/flip",
        "material_symbols/flip_vertical",
        "navigation/fit",
        "material_symbols/zoom_out",
        "material_symbols/zoom_in",
    }:
        return False
    ox, oy = origin
    sx, sy = size
    scale = min(sx, sy)

    def point(x: float, y: float) -> Vec2:
        return (ox + sx * x, oy + sy * y)

    stroke = max(2.0, scale * 0.12)
    if icon == "material_symbols/brush":
        dl.add_line(point(0.30, 0.70), point(0.72, 0.28), color, stroke)
        dl.add_triangle_filled(point(0.16, 0.82), point(0.37, 0.63), point(0.40, 0.85), color)
        dl.add_triangle_filled(point(0.69, 0.21), point(0.81, 0.09), point(0.91, 0.19), color)
        return True
    if icon == "material_symbols/ink_eraser":
        dl.add_convex_poly_filled(
            (
                point(0.18, 0.60),
                point(0.60, 0.16),
                point(0.86, 0.42),
                point(0.44, 0.86),
            ),
            color,
        )
        return True
    if icon == "material_symbols/auto_fix_high":
        dl.add_line(point(0.24, 0.80), point(0.74, 0.30), color, stroke * 0.9)
        dl.add_triangle_filled(point(0.73, 0.22), point(0.79, 0.32), point(0.84, 0.27), color)
        dl.add_line(point(0.76, 0.12), point(0.76, 0.34), color, stroke * 0.55)
        dl.add_line(point(0.65, 0.23), point(0.87, 0.23), color, stroke * 0.55)
        dl.add_line(point(0.25, 0.15), point(0.25, 0.32), color, stroke * 0.45)
        dl.add_line(point(0.17, 0.235), point(0.33, 0.235), color, stroke * 0.45)
        return True
    if icon in {"material_symbols/rotate_left", "material_symbols/rotate_right"}:
        clockwise = icon.endswith("right")
        start = 0.2 if clockwise else 2.2
        points = tuple(
            point(
                0.5 + 0.31 * math.cos(start + (2.2 * index / 20.0) * (1 if clockwise else -1)),
                0.5 + 0.31 * math.sin(start + (2.2 * index / 20.0) * (1 if clockwise else -1)),
            )
            for index in range(21)
        )
        dl.add_polyline(points, color, imgui.DrawFlags.NONE, thickness=stroke)
        tip = point(0.19 if not clockwise else 0.81, 0.30 if not clockwise else 0.70)
        wing_a = point(0.19 if not clockwise else 0.81, 0.13 if not clockwise else 0.87)
        wing_b = point(0.36 if not clockwise else 0.64, 0.18 if not clockwise else 0.82)
        dl.add_triangle_filled(tip, wing_a, wing_b, color)
        return True
    if icon == "material_symbols/flip":
        dl.add_line(point(0.50, 0.16), point(0.50, 0.84), color, stroke * 0.65)
        dl.add_triangle_filled(point(0.16, 0.50), point(0.41, 0.27), point(0.41, 0.73), color)
        dl.add_triangle_filled(point(0.84, 0.50), point(0.59, 0.27), point(0.59, 0.73), color)
        return True
    if icon == "material_symbols/flip_vertical":
        dl.add_line(point(0.16, 0.50), point(0.84, 0.50), color, stroke * 0.65)
        dl.add_triangle_filled(point(0.50, 0.16), point(0.27, 0.41), point(0.73, 0.41), color)
        dl.add_triangle_filled(point(0.50, 0.84), point(0.27, 0.59), point(0.73, 0.59), color)
        return True
    if icon == "navigation/fit":
        corner = 0.28
        for x, y, dx, dy in (
            (0.18, 0.18, 1, 1),
            (0.82, 0.18, -1, 1),
            (0.18, 0.82, 1, -1),
            (0.82, 0.82, -1, -1),
        ):
            dl.add_line(point(x, y), point(x + dx * corner, y), color, stroke * 0.7)
            dl.add_line(point(x, y), point(x, y + dy * corner), color, stroke * 0.7)
        return True
    if icon in {"material_symbols/zoom_out", "material_symbols/zoom_in"}:
        dl.add_circle(point(0.44, 0.44), scale * 0.25, color, 20, stroke * 0.7)
        dl.add_line(point(0.62, 0.62), point(0.84, 0.84), color, stroke * 0.8)
        dl.add_line(point(0.35, 0.44), point(0.53, 0.44), color, stroke * 0.55)
        if icon.endswith("zoom_in"):
            dl.add_line(point(0.44, 0.35), point(0.44, 0.53), color, stroke * 0.55)
        return True
    return False


def draw_label_value(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    label: str,
    value: str,
    color: Color,
    *,
    pad_x: float = 12.0,
) -> None:
    """左对齐 label + 右对齐 value,垂直居中(拖拽/下拉框文本布局)。"""
    if frame_stats.ENABLED:
        frame_stats.count("text")
    item_h = pmax[1] - pmin[1]
    col = imgui.get_color_u32(color)
    if label:
        ts = imgui.calc_text_size(label)
        dl.add_text((pmin[0] + pad_x, pmin[1] + (item_h - ts[1]) * 0.5), col, label)
    if value:
        vs = imgui.calc_text_size(value)
        dl.add_text((pmax[0] - pad_x - vs[0], pmin[1] + (item_h - vs[1]) * 0.5), col, value)


# Text that measures within half a pixel of its box fits: boxes are often sized
# from the same text's width, and summing offsets in floating point can leave
# the box a few ulps short, which used to ellipsize "思考一下" as "思考…".
FIT_TOLERANCE = 0.5
# Called as (text, width, needed) for each ellipsized line while
# gui/truncation_guard records them for a validation; None otherwise.
TRUNCATION_OBSERVER = None


def text_fits(text_width: float, max_width: float) -> bool:
    """Whether a measured line fits ``max_width``, within ``FIT_TOLERANCE``."""
    return float(text_width) <= float(max_width) + FIT_TOLERANCE


def _ellipsize_text(text: str, max_width: float) -> tuple[str, bool]:
    """按当前字体的实际像素宽度把单行文本截成 ``前缀…``。"""
    rendered, truncated, _size = _ellipsize_text_sized(text, max_width)
    return rendered, truncated


def _ellipsize_text_sized(text: str, max_width: float) -> tuple[str, bool, Vec2 | None]:
    """Ellipsize and also return the full text's size when it already fits."""
    text = str(text)
    if not text or max_width <= 0.0:
        return "", bool(text), None
    size = imgui.calc_text_size(text)
    if size[0] <= max_width + 0.5:  # FIT_TOLERANCE; literal so sliced copies stay self-contained.
        return text, False, size
    # Looked up through globals() so copies of this function built for tests
    # without the module's other names keep working.
    observer = globals().get("TRUNCATION_OBSERVER")
    if observer is not None:
        observer(text, max_width, size[0])

    ellipsis = "…"
    ellipsis_w = imgui.calc_text_size(ellipsis)[0]
    if ellipsis_w > max_width:
        return "", True, None

    # 宽度随前缀长度单调增长，二分可避免长标题逐字符重复测量。
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if imgui.calc_text_size(text[:mid] + ellipsis)[0] <= max_width:
            lo = mid
        else:
            hi = mid - 1
    prefix = text[:lo].rstrip()
    return (prefix + ellipsis) if prefix else ellipsis, True, None


def draw_ellipsized_text(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    text: str,
    color: Color,
    align: Vec2 = (0.0, 0.5),
) -> bool:
    """在矩形内绘制单行文字，超宽时尾部省略，并强制裁剪到矩形。

    返回文字是否发生过省略，供控件层决定是否显示完整文本 tooltip。
    """
    if frame_stats.ENABLED:
        frame_stats.count("text")
    width = max(0.0, pmax[0] - pmin[0])
    height = max(0.0, pmax[1] - pmin[1])
    rendered, truncated, ts = _ellipsize_text_sized(text, width)
    if not rendered or height <= 0.0:
        return truncated

    if ts is None:
        ts = imgui.calc_text_size(rendered)
    x = pmin[0] + max(0.0, width - ts[0]) * align[0]
    y = pmin[1] + (height - ts[1]) * align[1]
    if type(text) is not str and hasattr(text, "record_geometry"):
        clip_lo, clip_hi = dl.get_clip_rect_min(), dl.get_clip_rect_max()
        text.record_geometry((max(x, pmin[0], clip_lo[0]), max(y, pmin[1], clip_lo[1]),
                                           min(x + ts[0], pmax[0], clip_hi[0]), min(y + ts[1], pmax[1], clip_hi[1])),
                                    imgui.is_window_hovered())
    # Widen the clip by the fit tolerance (plus antialiasing) so a line that
    # fits within it keeps its last glyph's edge.
    slack = 1.5  # FIT_TOLERANCE + 1
    dl.push_clip_rect((pmin[0], pmin[1]), (pmax[0] + slack, pmax[1]), True)
    try:
        dl.add_text((x, y), imgui.get_color_u32(color), rendered)
    finally:
        dl.pop_clip_rect()
    return truncated


def record_translation_item(text: str) -> None:
    """Publish native text geometry only while proofreading is active."""
    if type(text) is str or not hasattr(text, "record_geometry"):
        return
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    draw = imgui.get_window_draw_list()
    clip_lo, clip_hi = draw.get_clip_rect_min(), draw.get_clip_rect_max()
    text.record_geometry((max(lo[0], clip_lo[0]), max(lo[1], clip_lo[1]),
                                       min(hi[0], clip_hi[0]), min(hi[1], clip_hi[1])),
                                imgui.is_window_hovered())


def draw_aligned_text(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    text: str,
    color: Color,
    align: Vec2 = (0.5, 0.5),
) -> None:
    """在矩形内按 align(0~1)对齐绘制单行文本(0.5,0.5=居中)。"""
    if not text:
        return
    if frame_stats.ENABLED:
        frame_stats.count("text")
    ts = imgui.calc_text_size(text)
    x = pmin[0] + (pmax[0] - pmin[0] - ts[0]) * align[0]
    y = pmin[1] + (pmax[1] - pmin[1] - ts[1]) * align[1]
    dl.add_text((x, y), imgui.get_color_u32(color), text)


def draw_dropdown_arrow(
    dl: imgui.DrawList,
    pmin: Vec2,
    pmax: Vec2,
    color: Color,
    *,
    expanded: bool = False,
    size: float | None = None,
) -> None:
    """在矩形中央画 V 形箭头:收起态朝下、展开态朝上(下拉框默认指示符)。"""
    cx = (pmin[0] + pmax[0]) * 0.5
    cy = (pmin[1] + pmax[1]) * 0.5
    s = size if size else min(pmax[0] - pmin[0], pmax[1] - pmin[1]) * 0.5
    h = s * 0.5
    v = h * 0.6
    u = imgui.get_color_u32(color)
    thickness = max(1.0, s * 0.14)
    if expanded:
        pts = ((cx - h, cy + v), (cx, cy - v), (cx + h, cy + v))
    else:
        pts = ((cx - h, cy - v), (cx, cy + v), (cx + h, cy - v))
    dl.add_polyline(pts, u, imgui.DrawFlags.NONE, thickness=thickness)


def draw_capsule_fill(
    dl: imgui.DrawList,
    cmin: Vec2,
    cmax: Vec2,
    ratio: float,
    color: Color,
    rounding: float,
) -> None:
    """在内容区按比例从左铺一段填充条(与内缩后的圆角贴合的胶囊)。"""
    if frame_stats.ENABLED:
        frame_stats.count("capsule")
    ratio = max(0.0, min(1.0, ratio))
    fill_w = (cmax[0] - cmin[0]) * ratio
    if fill_w > 0.0:
        # A partial fill may be narrower than the outer capsule radius.  Using
        # the full radius there makes ImGui's rounded quad overshoot its rect
        # and produces the small corner spikes visible during hover/drag.
        fill_rounding = min(
            max(0.0, float(rounding)),
            max(0.0, (cmax[1] - cmin[1]) * 0.5),
            fill_w * 0.5,
        )
        draw_smooth_rect_filled(
            dl,
            cmin,
            (cmin[0] + fill_w, cmax[1]),
            imgui.get_color_u32(color),
            fill_rounding,
            target="controls",
        )
