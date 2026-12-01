"""Layer-aware paint, mask and adjustment tools for the shared image canvas.

The main thread only rasterizes brush samples into the frozen gesture and
re-averages the display tiles they touch. Proxy previews for adjustments and
chroma key, the full-resolution filter result and the document files are
produced by one worker; the main thread adopts finished work on a later frame.
"""
from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, TypeVar

import numpy as np
from slimgui import imgui

from ...chroma_key.matting import apply_chroma_key_rgba
from ...i18n import _T
from ...logger import logger
from ...utils.image_transforms import adjust_rgba_array
from ..gui.app.themes import get_theme
from ..gui.asset_browser_chrome import draw_browser_button
from ..gui.controls import Drag, Dropdown, decorated_control_metrics, drag_style, dropdown_style
from ..gui.tooltip import request_item_tooltip
from .blur import blur_rgba
from .display_proxy import DISPLAY_MAX_EDGE, compute_rgb_histogram, downsample_by_step, proxy_rect, union_rect
from .brush_settings import MAX_BRUSH_RADIUS_PIXELS, MIN_BRUSH_RADIUS_PIXELS, BrushDynamics, BrushSettings
from .brush_smoothing import StrokeSmoother
from .canvas_overlay import (BrushQuickAdjust, brush_hud_rows, draw_brush_hud, draw_contrast_circle,
                             draw_contrast_line, ring_over_light)
from .document import ImageDocument, ResourceKind
from .document_elements import DisplayProxy, DocumentElements, ElementInfo, StagedCommit, _State
from .mask_preview import RGBAImageTexture, TiledDisplayTexture
from .native_pixels import NATIVE_ZOOM_THRESHOLD, draw_pixel_grid, visible_image_rect
from .options_row import OptionsRow, color_bar3
from .pixel_selection import PixelSelection
from .pixel_tool_state import SHAPE_LAYER_BLOCKED, TEXT_LAYER_BLOCKED, PixelToolMode, PixelToolTransaction
from .shape_layer import (DEFAULT_SHAPE_SIDES, DEFAULT_STAR_RATIO, MAX_SHAPE_SIDES, MAX_STAR_RATIO, MIN_SHAPE_SIDES,
                          MIN_STAR_RATIO, ShapeKind, ShapeStyle, ShapeSubpath, corner_outline, place_path,
                          ShapeSpec, map_path, place_shape, render_shape, restyle_shape, shape_spec_from_json)
from .snapping import Point, SnapPoint, constrained_box
from .tone_adjust import (IDENTITY_CURVE, MAX_CURVE_POINTS, TONE_CHANNELS, CurvePoints, CurveSet, HueSaturation,
                          Levels, LevelsSet, ToneChannel, apply_curves, apply_hue_saturation, apply_levels,
                          curve_values)

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from .canvas import EditCanvas
    from .layers import EditSession


Histogram = tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
Adjustments = tuple[float, float, float, float, float]
ChromaValues = tuple[tuple[float, float, float], float, float]
BlurValues = tuple[str, float, float, int]  # (kind, amount, angle_degrees, step)
FilterKind = Literal["adjust", "levels", "curves", "hsl", "chroma", "blur"]
FilterValues = Adjustments | ChromaValues | BlurValues | LevelsSet | CurveSet | HueSaturation
AdjustKind = Literal["basic", "levels", "curves", "hsl"]
_ADJUST_NAMES = ("Brightness", "Contrast", "Saturation", "Highlights", "Shadows")
_TONE_KINDS: frozenset[FilterKind] = frozenset({"adjust", "levels", "curves", "hsl"})
_ADJUST_KINDS: tuple[tuple[AdjustKind, str], ...] = (
    ("basic", "Brightness/Contrast"), ("levels", "Levels"), ("curves", "Curves"), ("hsl", "Hue/Saturation"))
_CHANNEL_LABELS: tuple[tuple[ToneChannel, str], ...] = (("rgb", "RGB"), ("r", "Red"), ("g", "Green"), ("b", "Blue"))
_CURVE_PRESETS: dict[str, CurvePoints] = {
    "linear": IDENTITY_CURVE,
    "lighter": ((0.0, 0.0), (0.5, 0.62), (1.0, 1.0)),
    "darker": ((0.0, 0.0), (0.5, 0.38), (1.0, 1.0)),
    "contrast_up": ((0.0, 0.0), (0.25, 0.18), (0.75, 0.82), (1.0, 1.0)),
    "contrast_down": ((0.0, 0.0), (0.25, 0.32), (0.75, 0.68), (1.0, 1.0)),
    "negative": ((0.0, 1.0), (1.0, 0.0)),
}
_CURVE_PRESET_LABELS = (("custom", "Custom"), ("linear", "Linear"), ("lighter", "Lighter"), ("darker", "Darker"),
                        ("contrast_up", "Increase Contrast"), ("contrast_down", "Decrease Contrast"),
                        ("negative", "Negative"))
_CURVE_SAMPLES = 96
_CURVE_HIT_PIXELS = 8.0
_ERASE_TIP_RGB = (1.0, 0.0, 0.0)
# A held airbrush keeps laying dabs at this rate, capped per frame after a stall.
_AIRBRUSH_DABS_PER_SECOND = 25.0
_AIRBRUSH_MAX_FRAME_DABS = 8
# The fill mode hosts three rail tools: bucket fill, gradient and shapes.
FillVariant = Literal["bucket", "gradient", "shape"]
_SHAPE_KINDS: tuple[tuple[ShapeKind, str], ...] = (("rectangle", "Rectangle"), ("ellipse", "Ellipse"),
                                                   ("line", "Line"), ("polygon", "Polygon"), ("star", "Star"))
_CORNER_KINDS: frozenset[ShapeKind] = frozenset({"polygon", "star"})
_TResult = TypeVar("_TResult")


@dataclass(frozen=True)
class _FilterRequest:
    """One immutable adjustment, chroma-key or blur parameter set."""

    generation: int
    kind: FilterKind
    values: FilterValues


@dataclass(frozen=True)
class _FilterResult:
    generation: int
    composite: np.ndarray
    histogram: Histogram | None


@dataclass(frozen=True)
class _PixelFrame:
    """The edit target resolved once per frame for the options bar and the side panel."""

    requested: PixelToolMode
    mode: PixelToolMode
    elements: DocumentElements
    identifier: str
    selected: ElementInfo | None
    blocked: str


@dataclass(frozen=True)
class _ShapeDraw:
    """A shape in document pixels, drawn as vectors until its raster commit lands."""

    kind: ShapeKind
    start: Point
    end: Point
    fill: tuple[float, float, float] | None
    stroke: tuple[float, float, float] | None
    width: float
    opacity: float
    sides: int = DEFAULT_SHAPE_SIDES
    inner_ratio: float = DEFAULT_STAR_RATIO


@dataclass
class _BrushStroke:
    """Brush settings frozen at pointer down plus the stroke's smoothing and airbrush state."""

    radius_pixels: float
    strength: float
    hardness: float
    color: tuple[float, float, float, float]
    erase: bool
    dynamics: BrushDynamics
    smoother: StrokeSmoother
    airbrush: bool
    airbrush_due: float = 0.0

    def advance(self, cursor: Point, dt: float, zoom: float) -> tuple[Point, int] | None:
        """Next tip position and airbrush dabs for this frame, or None when nothing is laid."""
        tip = self.smoother.update(cursor, dt, zoom)
        dabs = 0
        if self.airbrush:
            self.airbrush_due = min(self.airbrush_due + max(dt, 0.0) * _AIRBRUSH_DABS_PER_SECOND,
                                    float(_AIRBRUSH_MAX_FRAME_DABS))
            dabs = int(self.airbrush_due)
            self.airbrush_due -= dabs
        if tip is None:
            tip = self.smoother.tip
            if tip is None or not dabs:
                return None
        return tip, dabs


def _filter_pixels(source: np.ndarray, request: _FilterRequest, *, is_proxy: bool = False) -> np.ndarray:
    values = request.values
    if isinstance(values, LevelsSet):
        return apply_levels(source, values)
    if isinstance(values, CurveSet):
        return apply_curves(source, values)
    if isinstance(values, HueSaturation):
        return apply_hue_saturation(source, values)
    if request.kind == "adjust":
        brightness, contrast, saturation, highlights, shadows = request.values
        result = adjust_rgba_array(source, brightness=brightness, contrast=contrast, saturation=saturation,
                                   highlights=highlights, shadows=shadows)
        result[..., :3][result[..., 3] == 0] = 0
        return result
    if request.kind == "blur":
        blur_kind, amount, angle, step = request.values
        eff_amount = amount / step if is_proxy and step > 1 else amount
        return blur_rgba(source, blur_kind, eff_amount, angle)
    key_color, tolerance, falloff = request.values
    return apply_chroma_key_rgba(source, key_color, tolerance=tolerance, falloff=falloff)


def _run_preview(transaction: PixelToolTransaction, display: DisplayProxy | None,
                 proxy_source: np.ndarray, request: _FilterRequest) -> _FilterResult:
    """Worker job: filter the display proxy and composite it like the canvas."""
    filtered = transaction.limited_proxy(proxy_source, _filter_pixels(proxy_source, request, is_proxy=True))
    histogram = compute_rgb_histogram(filtered) if request.kind in _TONE_KINDS else None
    if display is not None:
        # Background edits: the layers composite over the filtered base proxy.
        state = transaction.elements.current_state()
        composite = DocumentElements.compose_state_region(state, filtered, display.step, 0, 0)
    else:
        # A layer edit previews through the document at display resolution.
        height, width = transaction.source.shape[:2]
        rows = np.minimum(np.arange(height) * filtered.shape[0] // height, filtered.shape[0] - 1)
        columns = np.minimum(np.arange(width) * filtered.shape[1] // width, filtered.shape[1] - 1)
        composite = transaction.preview_for_result(filtered[rows[:, None], columns[None, :]],
                                                   max_edge=DISPLAY_MAX_EDGE)
    return _FilterResult(request.generation, composite, histogram)


def _snap_45(start: tuple[float, float], end: tuple[float, float]) -> tuple[float, float]:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    angle = round(math.atan2(dy, dx) / (math.pi / 4.0)) * (math.pi / 4.0)
    return (start[0] + math.cos(angle) * length, start[1] + math.sin(angle) * length)


def _rgb_u32(rgb: tuple[float, float, float], alpha: float) -> int:
    """Pack 0..1 RGB plus alpha into ImGui's ABGR draw-list color."""
    r, g, b, a = (int(round(min(1.0, max(0.0, value)) * 255)) for value in (*rgb, alpha))
    return r | (g << 8) | (b << 16) | (a << 24)


def _text_width(text: str) -> float:
    return imgui.calc_text_size(text)[0]


def _stage_cleanup(future: Future[StagedCommit]) -> None:
    """Release a staging folder whose result nobody will adopt."""
    if future.cancelled() or future.exception() is not None:
        return
    future.result().stage_dir.cleanup()


def draw_rgb_histogram(histogram: Histogram | None, width: float, height: float) -> None:
    """Compact three-channel histogram drawn with theme status colors."""
    origin = imgui.get_cursor_screen_pos()
    imgui.dummy((width, height))
    if histogram is None:
        return
    maximum = max(1, max(max(channel) for channel in histogram))
    palette = get_theme().palette
    draw_list = imgui.get_window_draw_list()
    colors = tuple(imgui.get_color_u32((*color[:3], 0.65))
                   for color in (palette.danger, palette.success, palette.accent))
    bar_width = width / max(1, len(histogram[0]))
    for channel, values in enumerate(histogram):
        for index, count in enumerate(values):
            x0 = origin[0] + index * bar_width
            draw_list.add_rect_filled((x0, origin[1] + height * (1.0 - count / maximum)),
                                      (x0 + max(1.0, bar_width + 0.5), origin[1] + height), colors[channel])


def _curve_point_at(points: CurvePoints, origin: tuple[float, float], size: float,
                    mouse: tuple[float, float], radius: float) -> int | None:
    best, best_distance = None, radius * radius
    for index, (u, v) in enumerate(points):
        dx, dy = origin[0] + u * size - mouse[0], origin[1] + (1.0 - v) * size - mouse[1]
        distance = dx * dx + dy * dy
        if distance <= best_distance:
            best, best_distance = index, distance
    return best


class WorkspacePixelTools:
    def __init__(self, current_document: Callable[[], ImageDocument | None],
                 current_element: Callable[[], str], before_change: Callable[[], bool],
                 after_change: Callable[[], None], *,
                 on_commit: Callable[[ImageDocument, str], None] | None = None,
                 retain_preview: Callable[[RGBAImageTexture, str, tuple[int, int]], None] | None = None,
                 request_redraw: Callable[[], None] | None = None,
                 current_elements: Callable[[], DocumentElements | None] | None = None,
                 select_element: Callable[[str], None] | None = None,
                 brush: BrushSettings | None = None, selection: PixelSelection | None = None) -> None:
        self._current_document = current_document
        self._select_element = select_element
        self.brush = brush if brush is not None else BrushSettings()
        # Shared with the marquee and lasso tools; every new gesture edits only inside it.
        self.selection = selection if selection is not None else PixelSelection()
        # The editor shares the layer panel's instance: one set of display and
        # composite caches, so a commit from either side is shown without a
        # decode, a smooth-proxy frame or a blank file-texture frame.
        self._current_elements = current_elements
        self._current_element = current_element
        self._before_change = before_change
        self._after_change = after_change
        self._on_commit = on_commit
        self._retain_preview = retain_preview
        self._request_redraw = request_redraw
        self._elements_cache: DocumentElements | None = None
        self._transaction: PixelToolTransaction | None = None
        self._preview = RGBAImageTexture()
        self._retired_previews: list[tuple[int, RGBAImageTexture]] = []
        self._draw_epoch = 0
        self._preview_revision = 0
        self._preview_generation = -1
        self._target: tuple[str, str, str] | None = None
        self._dragging = False
        self._stroke: _BrushStroke | None = None
        self._stroke_view: tuple[float, ...] | None = None
        self.color = (0.05, 0.05, 0.05, 1.0)
        # Photoshop-style foreground/background pair; X swaps them.
        self.secondary_color = (1.0, 1.0, 1.0, 1.0)
        self.erase = False
        self._adjustments: list[float] = [0.0] * len(_ADJUST_NAMES)
        self._adjust_kind: AdjustKind = "basic"
        self._adjust_kind_dropdown = Dropdown(dropdown_style(), "##WorkspaceAdjustKind")
        self._levels: dict[ToneChannel, Levels] = {channel: Levels() for channel in TONE_CHANNELS}
        self._levels_channel: ToneChannel = "rgb"
        self._levels_channel_dropdown = Dropdown(dropdown_style(), "##WorkspaceLevelsChannel")
        self._curves: dict[ToneChannel, CurvePoints] = {channel: IDENTITY_CURVE for channel in TONE_CHANNELS}
        self._curve_channel: ToneChannel = "rgb"
        self._curve_channel_dropdown = Dropdown(dropdown_style(), "##WorkspaceCurveChannel")
        self._curve_preset = "linear"
        self._curve_preset_dropdown = Dropdown(dropdown_style(), "##WorkspaceCurvePreset")
        self._curve_drag: int | None = None
        self._curve_polyline: tuple[CurvePoints, tuple[tuple[float, float], ...]] | None = None
        self._hue_saturation = HueSaturation()
        self._chroma_active = False
        self._key_color = (0.0, 1.0, 0.0)
        self._key_tolerance = 0.25
        self._key_falloff = 0.08
        self._blur_active = False
        self._blur_kind: Literal["gaussian", "motion"] = "gaussian"
        self._blur_radius: float = 10.0
        self._blur_distance: float = 20.0
        self._blur_angle: float = 0.0
        self._blur_kind_dropdown = Dropdown(dropdown_style(), "##WorkspaceBlurKind")
        self.fill_tolerance = 32
        self.fill_contiguous = True
        self.fill_anti_alias = True
        self.fill_all_layers = False
        self.fill_opacity = 1.0
        self.gradient_radial = False
        self.gradient_reverse = False
        self.gradient_opacity = 1.0
        self._gradient_start: tuple[float, float] | None = None
        self._gradient_start_screen: tuple[float, float] | None = None
        self.shape_kind: ShapeKind = "rectangle"
        self.shape_fill = True
        self.shape_stroke = False
        self.shape_fill_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.shape_stroke_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self.shape_stroke_width = 2.0
        self.shape_opacity = 1.0
        self.shape_sides = DEFAULT_SHAPE_SIDES
        self.shape_inner_ratio = DEFAULT_STAR_RATIO
        self.shape_anti_alias = True
        self._inspector_kind = Dropdown(dropdown_style(), "##InspectorShapeKind")
        self._shape_start: Point | None = None
        self._shape_pending: _ShapeDraw | None = None
        # (layer id, spec JSON) whose style the shape options show, and the
        # restyle last staged for it so a failed edit is not retried each frame.
        self._shape_loaded: tuple[str, str] | None = None
        # The options bar and inspector read the selected layer every frame; parse it once per change.
        self._parsed_shape: tuple[str, ShapeSpec | None] = ("", None)
        self._shape_attempt: tuple[str, str, ShapeStyle] | None = None
        self._shape_sync_frame = -1
        # One worker keeps previews, full-resolution renders and staged
        # commits ordered. A newer preview request replaces a pending one.
        # Created on demand: the host reuses this object across editor opens,
        # and ``close()`` shuts the worker down at the end of each one.
        self._worker_pool: ThreadPoolExecutor | None = None
        self._filter_generation = 0
        self._filter_dirty = False
        self._filter_request: _FilterRequest | None = None
        self._filter_future: Future[_FilterResult] | None = None
        self._filter_source: tuple[tuple[str, int, str], np.ndarray, DisplayProxy | None] | None = None
        self._histogram: Histogram | None = None
        self._render_future: Future[np.ndarray] | None = None
        self._render_label = ""
        self._stage_future: Future[StagedCommit] | None = None
        self._stage_label = ""
        self._stage_on_success: Callable[[], None] | None = None
        self._display_future: Future[DisplayProxy] | None = None
        self._composite_future: Future[tuple[str, np.ndarray]] | None = None
        # (done, dispatch) pairs; dispatch delivers the typed result on the main thread.
        self._background_tasks: list[tuple[Callable[[], bool], Callable[[], None]]] = []
        self._display_key = ""
        # Background strokes re-average only the display pixels they touch,
        # with the same filter used for the committed display proxy.
        self._stroke_tiles = TiledDisplayTexture()
        self._stroke_display: DisplayProxy | None = None
        # Native-zoom live stroke: the visible window in nearest-filtered tiles.
        self._native_window = TiledDisplayTexture(nearest=True)
        self._native_preview_key = ""
        # Native brush bounds not yet shown by each preview.
        self._smooth_dirty: tuple[int, int, int, int] | None = None
        self._native_dirty: tuple[int, int, int, int] | None = None
        self._quick_adjust = BrushQuickAdjust()
        self._eyedropper_active = False
        self._eyedropper_prior_color: tuple[float, float, float, float] | None = None
        self.error = ""
        self._unit = 1.0
        self._frame: _PixelFrame | None = None
        self._frame_index = -1
        self._controls = {name: Drag(drag_style(), f"##WorkspacePixel{name}")
                          for name in (*_ADJUST_NAMES, "Tolerance", "Falloff", "BlurRadius", "BlurDistance", "BlurAngle",
                                       "FillTolerance", "FillOpacity", "GradientOpacity", "ShapeStrokeWidth",
                                       "ShapeOpacity", "ShapeSides", "ShapeInnerRatio", "InspectorStrokeWidth",
                                       "InspectorOpacity", "InspectorSides", "InspectorRatio", "LevelsInBlack",
                                       "LevelsGamma", "LevelsInWhite", "LevelsOutBlack", "LevelsOutWhite", "Hue",
                                       "HslSaturation", "HslLightness")}

    @property
    def commit_pending(self) -> bool:
        """A finished gesture is still rendering or staging its document files."""
        return self._render_future is not None or self._stage_future is not None

    @property
    def gesture_active(self) -> bool:
        return self._transaction is not None or self.commit_pending

    def cancel(self) -> None:
        """Discard the current gesture and any of its unfinished worker results."""
        self._discard_pending_commit()
        self._reset_gesture()

    def _reset_gesture(self) -> None:
        self._filter_generation += 1
        self._filter_dirty = False
        self._filter_request = None
        if self._filter_future is not None:
            self._filter_future.cancel()
        self._filter_future = None
        self._histogram = None
        if self._transaction is not None:
            self._transaction.cancel()
        self._transaction = None
        self._dragging = False
        self._stroke = None
        self._stroke_view = None
        self._gradient_start = None
        self._gradient_start_screen = None
        self._shape_start = None
        self._shape_pending = None
        self._adjustments = [0.0] * len(_ADJUST_NAMES)
        self._levels = {channel: Levels() for channel in TONE_CHANNELS}
        self._curves = {channel: IDENTITY_CURVE for channel in TONE_CHANNELS}
        self._curve_preset = "linear"
        self._curve_drag = None
        self._hue_saturation = HueSaturation()
        self._blur_radius = 10.0
        self._blur_distance = 20.0
        self._blur_angle = 0.0
        self._preview_generation = -1
        self._stroke_tiles.close()
        self._stroke_display = None
        self._native_window.close()
        self._native_preview_key = ""
        self._smooth_dirty = None
        self._native_dirty = None
        self._quick_adjust.end()
        self._eyedropper_active = False
        self._eyedropper_prior_color = None
        if self._preview.texture_id:
            # The canvas may already reference this id in the current ImGui
            # draw list when an inspector button cancels/applies the preview.
            self._retired_previews.append((self._draw_epoch, self._preview))
            self._preview = RGBAImageTexture()

    def close(self) -> None:
        """Call from the host's deferred teardown, after draw data was used."""
        self.cancel()
        if self._worker_pool is not None:
            self._worker_pool.shutdown(wait=False, cancel_futures=True)
            self._worker_pool = None
        self._display_future = None
        self._display_key = ""
        self._composite_future = None
        self._filter_source = None
        self._background_tasks = []
        for _epoch, preview in self._retired_previews:
            preview.close()
        self._retired_previews.clear()
        self._preview.close()
        self._native_window.close()
        self._native_preview_key = ""
        self._elements_cache = None

    @property
    def _worker(self) -> ThreadPoolExecutor:
        if self._worker_pool is None:
            self._worker_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-pixel-worker")
        return self._worker_pool

    def _discard_pending_commit(self) -> None:
        if self._render_future is not None:
            self._render_future.cancel()
        self._render_future = None
        stage = self._stage_future
        self._stage_future = None
        if stage is not None and not stage.cancel():
            # The worker owns the staging folder until it finishes.
            stage.add_done_callback(_stage_cleanup)
        self._stage_on_success = None

    def _elements(self) -> DocumentElements | None:
        if self._current_elements is not None:
            return self._current_elements()
        document = self._current_document()
        if document is None:
            return None
        if self._elements_cache is None or self._elements_cache.document is not document:
            self._elements_cache = DocumentElements(document)
        return self._elements_cache

    def poll(self) -> None:
        """Adopt finished worker results; call once per frame from the host."""
        self._poll_filter()
        self._poll_render()
        self._poll_stage()
        self._poll_background_tasks()

    def _poll_background_tasks(self) -> None:
        if not self._background_tasks:
            return
        pending = self._background_tasks
        self._background_tasks = [task for task in pending if not task[0]()]
        for done, dispatch in pending:
            if done():
                dispatch()

    def sample_color(self, point: tuple[float, float]) -> tuple[float, float, float, float] | None:
        """Sample the composite color at document coordinates ``point`` (x, y).

        Reads ``cached_composite()`` when available without blocking the UI thread;
        if not yet computed, triggers worker composite and falls back to display proxy.
        Returns straight (r, g, b, 1.0) with components in 0.0-1.0, or None if out of bounds.
        """
        elements = self._elements()
        if elements is None:
            return None
        x, y = point
        # Trigger background composite if not ready
        self.native_pixels()

        # Try full-resolution cached composite first
        cached = elements.cached_composite()
        if cached is not None:
            _, composite = cached
            height, width = composite.shape[:2]
            ix, iy = int(math.floor(x)), int(math.floor(y))
            if 0 <= ix < width and 0 <= iy < height:
                pixel = composite[iy, ix]
                return (float(pixel[0]) / 255.0, float(pixel[1]) / 255.0, float(pixel[2]) / 255.0, 1.0)
            return None

        # Fall back to display proxy
        display = elements.cached_display()
        if display is None:
            # Trigger display proxy on worker if needed
            if self._display_future is None or self._display_future.done():
                self._display_key = elements.state_key()
                self._display_future = self._worker.submit(elements.display_proxy)
                self._notify_when_done(self._display_future)
            return None

        step = max(1, display.step)
        px, py = int(math.floor(x / step)), int(math.floor(y / step))
        height, width = display.composite.shape[:2]
        if 0 <= px < width and 0 <= py < height:
            pixel = display.composite[py, px]
            return (float(pixel[0]) / 255.0, float(pixel[1]) / 255.0, float(pixel[2]) / 255.0, 1.0)
        return None

    def ring_is_on_light(self, point: tuple[float, float], radius: float) -> bool:
        """Whether a brush ring at document ``point`` mostly crosses bright pixels.

        Reads only the already cached display proxy, so the per-frame cursor
        never schedules work; an unknown surface keeps the default white ring.
        """
        elements = self._elements()
        display = elements.cached_display() if elements is not None else None
        if display is None:
            return False
        return ring_over_light(display.composite, display.step, point, radius)

    def native_pixels(self) -> tuple[str, np.ndarray] | None:
        """Exact document pixels for the zoomed-in canvas; composites on the worker."""
        elements = self._elements()
        if elements is None:
            return None
        cached = elements.cached_composite()
        if cached is not None:
            return cached
        future = self._composite_future
        if future is None or future.done():
            self._composite_future = self._worker.submit(elements.composite_now)
            self._notify_when_done(self._composite_future)
        return None

    def sync_canvas_display(self, canvas: EditCanvas) -> None:
        """Show the document through its area-averaged display proxy.

        Live strokes, adjustment previews and committed frames all use this
        one filter, so switching between them never shifts or softens pixels.
        The proxy is computed on the worker; the file texture shows meanwhile.
        """
        elements = self._elements()
        if elements is None or self.commit_pending:
            return
        path = elements.document.current_path_key
        if canvas.committed_preview_path == path or self._retain_preview is None:
            return
        display = elements.cached_display()
        if display is not None:
            preview = RGBAImageTexture()
            preview.texture_rgba(display.composite, -1)
            frame = elements.document.state.frame
            self._retain_preview(preview, path, (frame.width, frame.height))
            return
        key = elements.state_key()
        future = self._display_future
        if future is not None and (not future.done() or self._display_key == key):
            if future.done():
                self._display_future = None
                try:
                    future.result()
                except Exception as exc:
                    logger.warning("Image display proxy failed: %s", exc)
            return
        self._display_key = key
        self._display_future = self._worker.submit(elements.display_proxy)
        self._notify_when_done(self._display_future)

    def _sync_target(self, mode: PixelToolMode) -> DocumentElements | None:
        # Staged commits are adopted only by the host's start-of-frame poll():
        # adopting here, after the canvas already drew the old frame, dropped
        # the stroke overlay for one frame and flashed the pre-stroke image.
        self._poll_filter()
        self._poll_render()
        self._poll_background_tasks()
        elements = self._elements()
        if elements is None:
            self.cancel()
            self._target = None
            return None
        target = (elements.document.id, self._current_element(), mode)
        if target != self._target and not self.commit_pending:
            self.cancel()
            self._target = target
            self.error = ""
        if (self._transaction is not None and not self.commit_pending
                and self._transaction.revision != elements.document.revision):
            self.cancel()
        return elements

    def _prepare_change(self) -> None:
        if self._before_change() is False:
            raise RuntimeError("Unable to checkpoint the current image edits")

    def _begin(self, mode: PixelToolMode) -> PixelToolTransaction:
        if self.commit_pending:
            raise RuntimeError("Wait for the previous edit to finish saving")
        self._prepare_change()
        elements = self._elements()
        if elements is None:
            raise ValueError("Open an image document before editing pixels")
        frame = elements.document.state.frame
        self._transaction = PixelToolTransaction(elements, self._current_element(), mode=mode,
                                                 selection=self.selection.mask_for(frame.width, frame.height))
        self._preview_generation = -1
        self.error = ""
        return self._transaction

    # ------------------------------------------------------------------
    # worker results

    def _poll_filter(self) -> None:
        future = self._filter_future
        if future is not None and future.done():
            self._filter_future = None
            try:
                result = future.result()
            except Exception as exc:
                logger.warning("Pixel preview worker failed: %s", exc)
            else:
                if result.generation == self._filter_generation and self._transaction is not None:
                    self._histogram = result.histogram
                    self._preview_revision += 1
                    self._preview.texture_rgba(result.composite, self._preview_revision)
        if self._filter_future is None and self._filter_request is not None:
            self._submit_filter()

    def _poll_render(self) -> None:
        future = self._render_future
        if future is None or not future.done():
            return
        self._render_future = None
        transaction = self._transaction
        try:
            result = future.result()
            if transaction is None:
                return
            transaction.adopt_result(result)
            self._stage(transaction, self._render_label)
        except Exception as exc:
            self._error(exc)

    def _poll_stage(self) -> None:
        future = self._stage_future
        if future is None or not future.done():
            return
        self._stage_future = None
        label = self._stage_label
        on_success = self._stage_on_success
        self._stage_on_success = None
        try:
            staged = future.result()
        except Exception as exc:
            self._error(exc)
            return
        elements = self._elements()
        if elements is None or staged.revision != elements.document.revision:
            staged.stage_dir.cleanup()
            self.cancel()
            return
        try:
            # Adoption also caches the staged full-resolution composite, so
            # pixel mode stays exact on the next frame for layered documents.
            changed = elements.apply_staged_commit(staged, label=label)
        except Exception as exc:
            self._error(exc)
            return
        self._finish_commit(elements.document, label, changed, staged.display, on_success)

    def _finish_commit(self, document: ImageDocument, label: str, changed: bool,
                       display: DisplayProxy, on_success: Callable[[], None] | None) -> None:
        preview = None
        if changed and self._retain_preview is not None:
            # Keep the exact area-averaged result on canvas until the file
            # texture is resident, so release never shifts visible pixels.
            preview = RGBAImageTexture()
            preview.texture_rgba(display.composite, -1)
        self._reset_gesture()
        if not changed:
            if preview is not None:
                preview.close()
            return
        try:
            self._after_change()
            if on_success is not None:
                on_success()
            if preview is not None:
                frame = document.state.frame
                self._retain_preview(preview, document.current_path.as_posix(), (frame.width, frame.height))
        except Exception:
            if preview is not None:
                preview.close()
            raise
        if self._on_commit is not None:
            self._on_commit(document, label)

    def _notify_when_done(self, future: Future[_TResult]) -> None:
        if self._request_redraw is not None:
            redraw = self._request_redraw
            future.add_done_callback(lambda _future: redraw())

    # ------------------------------------------------------------------
    # previews

    def _proxy_source(self, transaction: PixelToolTransaction) -> tuple[np.ndarray, DisplayProxy | None]:
        """The gesture's frozen source reduced once to display resolution."""
        elements = transaction.elements
        key = (elements.document.id, transaction.revision, transaction.element_id)
        if self._filter_source is None or self._filter_source[0] != key:
            if transaction.element_id:
                height, width = transaction.source.shape[:2]
                step = DocumentElements.display_step(width, height)
                proxy = downsample_by_step(transaction.source, step) if step > 1 else transaction.source
                self._filter_source = (key, proxy, None)
            else:
                display = elements.display_proxy()
                self._filter_source = (key, display.base, display)
        return self._filter_source[1], self._filter_source[2]

    def _proxy_step(self, transaction: PixelToolTransaction) -> int:
        elements = transaction.elements
        if transaction.element_id:
            height, width = transaction.source.shape[:2]
            return DocumentElements.display_step(width, height)
        display = elements.display_proxy()
        return display.step

    def _request_filter(self, kind: FilterKind, values: FilterValues) -> None:
        if self._transaction is None:
            mode: PixelToolMode = "adjust" if kind in _TONE_KINDS else ("chroma" if kind == "chroma" else "blur")
            self._begin(mode)
        self._filter_generation += 1
        self._filter_dirty = True
        self._filter_request = _FilterRequest(self._filter_generation, kind, values)
        if self._filter_future is None:
            self._submit_filter()

    def _submit_filter(self) -> None:
        request = self._filter_request
        transaction = self._transaction
        self._filter_request = None
        if request is None or transaction is None:
            return
        source, display = self._proxy_source(transaction)
        self._filter_future = self._worker.submit(_run_preview, transaction, display, source, request)
        self._notify_when_done(self._filter_future)

    def _update_preview(self, transaction: PixelToolTransaction) -> None:
        """Hand the newest brush bounds to both the display and native-zoom tiles."""
        if transaction.generation == self._preview_generation:
            return
        dirty = transaction.take_dirty_bounds()
        if dirty is not None:
            self._smooth_dirty = union_rect(self._smooth_dirty, dirty)
            self._native_dirty = union_rect(self._native_dirty, dirty)
        self._preview_generation = transaction.generation

    @staticmethod
    def _live_state(transaction: PixelToolTransaction) -> _State:
        """The gesture's candidate document without copying native pixels.

        ``dataclasses.replace`` on a pixel element would copy its arrays (and
        the commit path also compares them); per frame only the shared, frozen
        arrays are swapped in for compositing.
        """
        state = transaction.elements.current_state()
        if not transaction.element_id:
            return replace(state, base=transaction.result)
        elements = []
        for item in state.elements:
            if item.id == transaction.element_id:
                pixel = copy(item.pixel)
                if transaction.mode == "mask":
                    pixel.visibility_mask = transaction.result
                else:
                    pixel.pixels = transaction.result
                item = replace(item, pixel=pixel)
            elements.append(item)
        return replace(state, elements=tuple(elements))

    @staticmethod
    def _document_bounds(transaction: PixelToolTransaction,
                         dirty: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
        """Document-space bounds of native ``dirty`` pixels, padded for bilinear sampling."""
        if not transaction.element_id:
            return dirty
        left, top, right, bottom = dirty
        elements = transaction.elements
        corners = [elements.element_to_document(transaction.element_id, x, y)
                   for x, y in ((left - 1, top - 1), (right + 1, top - 1),
                                (right + 1, bottom + 1), (left - 1, bottom + 1))]
        return (min(point[0] for point in corners) - 1, min(point[1] for point in corners) - 1,
                max(point[0] for point in corners) + 1, max(point[1] for point in corners) + 1)

    def _update_stroke_tiles(self, transaction: PixelToolTransaction) -> None:
        """Re-average only the display pixels the newest brush samples touched."""
        elements = transaction.elements
        if self._stroke_display is None:
            display = elements.display_proxy()
            self._stroke_display = DisplayProxy(display.key, display.base.copy(), display.composite.copy(),
                                                display.step)
            self._stroke_tiles.replace(self._stroke_display.composite.copy())
        dirty, self._smooth_dirty = self._smooth_dirty, None
        if dirty is None:
            return
        display = self._stroke_display
        step = display.step
        height, width = display.base.shape[:2]
        left, top, right, bottom = proxy_rect(self._document_bounds(transaction, dirty), step, (height, width))
        if transaction.element_id:
            # Proxy samples of a transformed layer reach one pixel further.
            left, top = max(0, left - 1), max(0, top - 1)
            right, bottom = min(width, right + 1), min(height, bottom + 1)
        if right <= left or bottom <= top:
            return
        if not transaction.element_id:
            native = transaction.result[top * step:bottom * step, left * step:right * step]
            display.base[top:bottom, left:right] = downsample_by_step(native, step) if step > 1 else native
        state = self._live_state(transaction)
        base_region = display.base[top:bottom, left:right]
        # Composite the region with layers so they stay above new paint.
        region = (DocumentElements.compose_state_region(state, base_region, step, left, top)
                  if state.elements else base_region)
        display.composite[top:bottom, left:right] = region
        self._stroke_tiles.update((left, top, right, bottom), region)

    def _draw_preview(self, canvas: EditCanvas, display: tuple[float, float]) -> None:
        transaction = self._transaction
        if canvas._viewport is None or transaction is None:
            return
        if transaction.mode in {"paint", "mask"} and transaction.generation and not self.commit_pending:
            self._update_preview(transaction)

        # High-zoom native preview: show pixel-exact nearest-filtered overlay
        if (canvas.pixel_mode == "pixels" and canvas.zoom >= NATIVE_ZOOM_THRESHOLD
                and transaction.mode in {"paint", "mask"}):
            self._draw_native_preview(canvas, display, transaction)
            return

        self._native_window.close()
        self._native_preview_key = ""
        if transaction.mode in {"paint", "mask"} and transaction.generation:
            self._update_stroke_tiles(transaction)
        if self._stroke_display is None and not self._preview.texture_id:
            return
        viewport = canvas._viewport
        origin = canvas.pan
        image_max = (origin[0] + display[0], origin[1] + display[1])
        clipped_min = (max(origin[0], viewport[0]), max(origin[1], viewport[1]))
        clipped_max = (min(image_max[0], viewport[0] + viewport[2]), min(image_max[1], viewport[1] + viewport[3]))
        if clipped_min[0] >= clipped_max[0] or clipped_min[1] >= clipped_max[1]:
            return
        draw_list = imgui.get_window_draw_list()
        draw_list.push_clip_rect(clipped_min, clipped_max, True)
        try:
            canvas.draw_image_backing(draw_list, origin, image_max, unit=self._unit)
            if self._stroke_display is not None:
                self._stroke_tiles.draw(draw_list, origin, image_max)
            else:
                draw_list.add_image(self._preview.texture_id, origin, image_max, (0, 0), (1, 1), 0xFFFFFFFF)
        finally:
            draw_list.pop_clip_rect()

    def _draw_native_preview(self, canvas: EditCanvas, display: tuple[float, float],
                             transaction: PixelToolTransaction) -> None:
        viewport = canvas._viewport
        if viewport is None:
            return
        origin = canvas.pan
        zoom = canvas.zoom
        elements = transaction.elements
        frame = elements.document.state.frame
        visible = visible_image_rect(viewport, origin, zoom, (frame.width, frame.height))
        vx0, vy0, vx1, vy1 = visible
        if vx1 <= vx0 or vy1 <= vy0:
            return

        image_max = (origin[0] + display[0], origin[1] + display[1])
        clipped_min = (max(origin[0], viewport[0]), max(origin[1], viewport[1]))
        clipped_max = (min(image_max[0], viewport[0] + viewport[2]), min(image_max[1], viewport[1] + viewport[3]))
        if clipped_min[0] >= clipped_max[0] or clipped_min[1] >= clipped_max[1]:
            return

        # The stroke cancels when the view moves, so the visible window is
        # fixed for a gesture: composite it once, then only the brush bounds.
        key = f"live-stroke-{id(transaction)}-{vx0}-{vy0}-{vx1}-{vy1}"
        if self._native_preview_key != key:
            self._native_preview_key = key
            self._native_dirty = None
            # A copy: without layers the region is a view of the live result.
            self._native_window.replace(DocumentElements.state_region(self._live_state(transaction), visible).copy())
        else:
            dirty, self._native_dirty = self._native_dirty, None
            if dirty is not None:
                left, top, right, bottom = self._document_bounds(transaction, dirty)
                left, top = max(vx0, math.floor(left)), max(vy0, math.floor(top))
                right, bottom = min(vx1, math.ceil(right)), min(vy1, math.ceil(bottom))
                if right > left and bottom > top:
                    region = DocumentElements.state_region(self._live_state(transaction), (left, top, right, bottom))
                    self._native_window.update((left - vx0, top - vy0, right - vx0, bottom - vy0), region)

        draw_list = imgui.get_window_draw_list()
        draw_list.push_clip_rect(clipped_min, clipped_max, True)
        try:
            canvas.draw_image_backing(draw_list, origin, image_max, unit=self._unit)
            self._native_window.draw(draw_list, (origin[0] + vx0 * zoom, origin[1] + vy0 * zoom),
                                     (origin[0] + vx1 * zoom, origin[1] + vy1 * zoom))
            draw_pixel_grid(draw_list, viewport, origin, zoom, visible)
        finally:
            draw_list.pop_clip_rect()

    # ------------------------------------------------------------------
    # commits

    def _commit(self, label: str) -> None:
        """Finish the gesture; heavy work runs on the worker, adoption later."""
        transaction = self._transaction
        if transaction is None or self.commit_pending:
            return
        try:
            if transaction.mode in {"adjust", "chroma", "blur"} and self._filter_dirty and transaction.generation == 0:
                request = self._latest_filter_request(transaction.mode)
                if request is None:
                    self.cancel()
                    return
                self._render_label = label
                self._render_future = self._worker.submit(_filter_pixels, transaction.source, request)
                self._notify_when_done(self._render_future)
                return
            self._stage(transaction, label)
        except Exception as exc:
            self._error(exc)

    def _latest_filter_request(self, kind: PixelToolMode) -> _FilterRequest | None:
        if kind == "adjust":
            tone_kind, values = self._tone_values()
            if self._tone_identity(values):
                return None
            return _FilterRequest(self._filter_generation, tone_kind, values)
        if kind == "blur":
            amount = self._blur_radius if self._blur_kind == "gaussian" else self._blur_distance
            if amount < 0.1:
                return None
            angle = self._blur_angle if self._blur_kind == "motion" else 0.0
            step = self._proxy_step(self._transaction) if self._transaction is not None else 1
            return _FilterRequest(self._filter_generation, "blur", (self._blur_kind, amount, angle, step))
        return _FilterRequest(self._filter_generation, "chroma",
                              (self._key_color, self._key_tolerance, self._key_falloff))

    def _stage(self, transaction: PixelToolTransaction, label: str) -> None:
        state = transaction.target_state()
        if state is None:
            self.cancel()
            return
        self.stage_state(transaction.elements, state, label)

    def stage_state(self, elements: DocumentElements, state: _State, label: str, *,
                    width: int = 0, height: int = 0,
                    on_success: Callable[[], None] | None = None,
                    extra_resources: Mapping[ResourceKind, Path] | None = None) -> None:
        """Write ``state`` on the worker and adopt it as one revision later."""
        if self.commit_pending:
            raise RuntimeError("Wait for the previous edit to finish saving")
        self._stage_label = label
        self._stage_on_success = on_success
        self._stage_future = self._worker.submit(elements.stage_commit, state, width=width, height=height,
                                                 extra_resources=extra_resources)
        self._notify_when_done(self._stage_future)

    def stage_work(self, work: Callable[[], StagedCommit], label: str, *,
                   on_success: Callable[[], None] | None = None) -> None:
        """Run ``work`` (pure state change + ``stage_commit``) on the worker."""
        if self.commit_pending:
            raise RuntimeError("Wait for the previous edit to finish saving")
        self._stage_label = label
        self._stage_on_success = on_success
        self._stage_future = self._worker.submit(work)
        self._notify_when_done(self._stage_future)

    def stage_transform(self, elements: DocumentElements, label: str, *, rotation: int = 0,
                        flip_horizontal: bool = False, flip_vertical: bool = False,
                        extra_resources: Mapping[ResourceKind, Path] | None = None,
                        on_success: Callable[[], None] | None = None) -> None:
        """Rotate/mirror the whole canvas on the worker, then adopt one revision."""
        if self.commit_pending:
            raise RuntimeError("Wait for the previous edit to finish saving")
        snapshot = elements.current_state()

        def work() -> StagedCommit:
            state, width, height = elements.transform_state(snapshot, rotation=rotation,
                                                            flip_horizontal=flip_horizontal,
                                                            flip_vertical=flip_vertical)
            return elements.stage_commit(state, width=width, height=height, extra_resources=extra_resources)

        self._stage_label = label
        self._stage_on_success = on_success
        self._stage_future = self._worker.submit(work)
        self._notify_when_done(self._stage_future)

    def run_background(self, work: Callable[[], _TResult], on_done: Callable[[_TResult], None],
                       on_error: Callable[[Exception], None]) -> None:
        """Run ``work`` on the pixel worker; callbacks run on the main thread in ``poll()``."""
        future = self._worker.submit(work)

        def dispatch() -> None:
            try:
                result = future.result()
            except Exception as exc:
                on_error(exc)
                return
            on_done(result)

        def guarded() -> None:
            try:
                dispatch()
            except Exception as exc:
                logger.warning("Background image task callback failed: %s", exc)

        self._background_tasks.append((future.done, guarded))
        self._notify_when_done(future)

    def wait_for_commit(self) -> None:
        """Block until pending work is adopted; for teardown and tests only."""
        while self.commit_pending:
            future = self._render_future or self._stage_future
            if future is not None:
                try:
                    future.result()
                except Exception:
                    pass
            self._poll_render()
            self._poll_stage()

    # ------------------------------------------------------------------
    # inspector

    def _check_stroke_view(self, view: tuple[float, ...]) -> bool:
        if self._dragging and self._stroke_view != view:
            self.cancel()
            return False
        return True

    # ------------------------------------------------------------------
    # fill and gradient gestures

    def _fill_at(self, point: tuple[float, float]) -> None:
        try:
            transaction = self._begin("fill")
        except Exception as exc:
            self._error(exc)
            return
        elements = transaction.elements
        color = self.color[:3]
        tolerance, contiguous, anti_alias = self.fill_tolerance, self.fill_contiguous, self.fill_anti_alias
        opacity, all_layers = self.fill_opacity, self.fill_all_layers

        def render() -> np.ndarray:
            composite = elements.composite_now()[1] if all_layers else None
            return transaction.compute_fill(point, color, tolerance=tolerance, contiguous=contiguous,
                                            anti_alias=anti_alias, opacity=opacity, composite=composite)

        self._render_label = "Fill layer" if transaction.element_id else "Fill background"
        self._render_future = self._worker.submit(render)
        self._notify_when_done(self._render_future)

    def _gradient_end(self, point: tuple[float, float], snap: bool) -> tuple[float, float]:
        start = self._gradient_start
        return _snap_45(start, point) if snap and start is not None else point

    def _gradient_gesture(self, hovered: bool, point: tuple[float, float], view: tuple[float, ...],
                          snap: bool) -> None:
        if (self._gradient_start is None and hovered and not self.commit_pending
                and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)):
            self._gradient_start = point
            self._dragging = True
            self._stroke_view = view
            return
        start = self._gradient_start
        if start is None or imgui.is_mouse_down(imgui.MouseButton.LEFT):
            return
        end = self._gradient_end(point, snap)
        self._reset_gesture()
        if math.hypot(end[0] - start[0], end[1] - start[1]) < 1.0:
            return
        try:
            transaction = self._begin("fill")
        except Exception as exc:
            self._error(exc)
            return
        start_color, end_color = self.color[:3], self.secondary_color[:3]
        radial, reverse, opacity = self.gradient_radial, self.gradient_reverse, self.gradient_opacity

        def render() -> np.ndarray:
            return transaction.compute_gradient(start, end, start_color, end_color,
                                                radial=radial, reverse=reverse, opacity=opacity)

        self._render_label = "Gradient layer" if transaction.element_id else "Gradient background"
        self._render_future = self._worker.submit(render)
        self._notify_when_done(self._render_future)

    def _shape_end(self, point: Point, *, shift: bool, alt: bool) -> tuple[Point, Point]:
        """Drag start and end in document pixels after Shift/Alt constraints."""
        start = self._shape_start
        if start is None:
            return point, point
        if self.shape_kind == "line":
            end = _snap_45(start, point) if shift else point
            return ((2.0 * start[0] - end[0], 2.0 * start[1] - end[1]), end) if alt else (start, end)
        x0, y0, x1, y1 = constrained_box(start, point, square=shift, centered=alt)
        return (x0, y0), (x1, y1)

    def _shape_style(self, start: Point, end: Point) -> _ShapeDraw | None:
        """The current shape settings spanning ``start``..``end``, or None when nothing would paint."""
        kind = self.shape_kind
        line = kind == "line"
        fill = None if line or not self.shape_fill else self.shape_fill_color
        stroke = self.shape_stroke_color if line or self.shape_stroke else None
        width = self.shape_stroke_width
        if fill is None and (stroke is None or width <= 0.0):
            return None
        return _ShapeDraw(kind, start, end, fill, stroke if width > 0.0 else None, width, self.shape_opacity,
                          self.shape_sides, self.shape_inner_ratio)

    def _options_style(self, kind: ShapeKind | None = None) -> ShapeStyle:
        """The shape options as a normalized layer style (not validated); ``kind`` overrides the options' kind."""
        kind = self.shape_kind if kind is None else kind
        line = kind == "line"
        fill = None if line or not self.shape_fill else self.shape_fill_color
        stroke = self.shape_stroke_color if line or self.shape_stroke else None
        return ShapeStyle(kind, fill, stroke, max(0.0, self.shape_stroke_width), self.shape_opacity,
                          self.shape_sides, self.shape_inner_ratio, self.shape_anti_alias).normalized()

    def _load_shape_style(self, style: ShapeStyle) -> None:
        """Show a shape layer's style in the options; ``_options_style`` round-trips it.

        A vector layer's kind is not a drawing kind, so the shape tool keeps its own.
        """
        if style.kind != "path":
            self.shape_kind = style.kind
        if style.kind in _CORNER_KINDS:
            self.shape_sides = style.sides
        if style.kind == "star":
            self.shape_inner_ratio = style.inner_ratio
        if style.kind != "line":
            self.shape_fill = style.fill is not None
            self.shape_stroke = style.stroke is not None
        if style.fill is not None:
            self.shape_fill_color = style.fill
        if style.stroke is not None:
            self.shape_stroke_color = style.stroke
            self.shape_stroke_width = style.stroke_width
        self.shape_opacity = style.opacity
        self.shape_anti_alias = style.anti_alias

    def _shape_gesture(self, hovered: bool, point: Point, view: tuple[float, ...], *,
                       shift: bool, alt: bool) -> None:
        if (self._shape_start is None and hovered and not self.commit_pending
                and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)):
            # Checkpoint while the drag starts, not on release.
            try:
                self._prepare_change()
            except Exception as exc:
                self._error(exc)
                return
            self._shape_start = point
            self._dragging = True
            self._stroke_view = view
            return
        if self._shape_start is None or imgui.is_mouse_down(imgui.MouseButton.LEFT):
            return
        start, end = self._shape_end(point, shift=shift, alt=alt)
        self._shape_start = None
        self._dragging = False
        self._stroke_view = None
        if abs(end[0] - start[0]) < 1.0 and abs(end[1] - start[1]) < 1.0:
            return
        shape = self._shape_style(start, end)
        elements = self._elements()
        if shape is None or elements is None:
            self.error = "Enable a fill or a stroke" if shape is None else ""
            return
        try:
            spec, left, top = place_shape(start, end, self._options_style())
        except ValueError as exc:
            self._error(exc)
            return
        snapshot = elements.current_state()
        above = self._current_element()
        created: list[str] = []

        def work() -> StagedCommit:
            state, identifier = elements.insert_element_state(render_shape(spec), left, top, name="Shape",
                                                              shape_spec=spec.to_json(), above=above,
                                                              base=snapshot)
            created.append(identifier)
            return elements.stage_commit(state)

        def select() -> None:
            if self._select_element is not None and created:
                self._select_element(created[0])

        try:
            self.stage_work(work, "Add shape layer", on_success=select)
        except Exception as exc:
            self._error(exc)
            return
        # The vector shape stays on canvas until the layer commit replaces it.
        self._shape_pending = shape

    def _sync_shape_layer(self, selected: ElementInfo | None, elements: DocumentElements) -> None:
        """Load a selected shape layer's style into the options, or restyle it after an options edit.

        The options bar and the layer inspector share these options, so either may call it each frame.
        """
        frame_index = imgui.get_frame_count()
        if frame_index - self._shape_sync_frame > 1:
            # The options were hidden: whatever they show now is not an edit.
            self._shape_loaded = None
        self._shape_sync_frame = frame_index
        if selected is None or not selected.shape_spec:
            self._shape_loaded = None
            return
        key = (selected.id, selected.shape_spec)
        spec = self._shape_spec(selected)
        if spec is None:
            return
        if self._shape_loaded != key:
            attempt = self._shape_attempt
            # Our own restyle landed: keep any option edits made while it rendered.
            own = (self._shape_loaded is not None and self._shape_loaded[0] == selected.id
                   and attempt is not None and attempt[0] == selected.id and attempt[2] == spec.style)
            self._shape_loaded = key
            self._shape_attempt = None
            if not own:
                self._load_shape_style(spec.style)
                return
        style = self._options_style("path" if spec.style.kind == "path" else None)
        if (style == spec.style or selected.locked or self.commit_pending or imgui.is_any_item_active()
                or self._shape_attempt == (*key, style)):
            return
        try:
            style.validate()
        except ValueError:
            return  # mid-edit, e.g. fill turned off before the stroke is turned on
        self._shape_attempt = (*key, style)
        identifier = selected.id
        try:
            self._prepare_change()
            new_spec, left, top = restyle_shape(spec, style)
            snapshot = elements.current_state()

            def work() -> StagedCommit:
                state = elements.replace_shape_element_state(identifier, render_shape(new_spec),
                                                             shape_spec=new_spec.to_json(), offset=(left, top),
                                                             base=snapshot)
                return elements.stage_commit(state)

            self.stage_work(work, "Edit shape layer")
        except Exception as exc:
            self._error(exc)

    def _rasterize_selected(self, frame: _PixelFrame) -> None:
        if frame.selected is not None:
            self._rasterize_layer(frame.elements, frame.selected)

    def _rasterize_layer(self, elements: DocumentElements, selected: ElementInfo) -> None:
        try:
            self._prepare_change()
            state = elements.rasterize_element_state(selected.id)
            self.stage_state(elements, state, "Rasterize layer")
        except Exception as exc:
            self._error(exc)

    def _draw_shape(self, draw_list: imgui.DrawList, viewport: tuple[float, float, float, float],
                    shape: _ShapeDraw | None, start: Point, end: Point, scale: float, *, outline: bool) -> None:
        """Draw ``shape`` (screen ``start``..``end``) filled/stroked, plus the drag outline when asked."""
        draw_list.push_clip_rect((viewport[0], viewport[1]),
                                 (viewport[0] + viewport[2], viewport[1] + viewport[3]), True)
        try:
            kind = self.shape_kind if shape is None else shape.kind
            low = (min(start[0], end[0]), min(start[1], end[1]))
            high = (max(start[0], end[0]), max(start[1], end[1]))
            center = ((low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0)
            radius = ((high[0] - low[0]) / 2.0, (high[1] - low[1]) / 2.0)
            corners: list[Point] = []
            if kind in _CORNER_KINDS:
                sides, ratio = ((self.shape_sides, self.shape_inner_ratio) if shape is None
                                else (shape.sides, shape.inner_ratio))
                corners = corner_outline(kind, start, end, sides, ratio)
            if shape is not None:
                if shape.fill is not None and kind != "line":
                    color = _rgb_u32(shape.fill, shape.opacity)
                    if corners:
                        draw_list.add_concave_poly_filled(corners[:-1], color)
                    elif kind == "ellipse":
                        draw_list.add_ellipse_filled(center, radius, color, 0.0, 0)
                    else:
                        draw_list.add_rect_filled(low, high, color)
                if shape.stroke is not None:
                    color = _rgb_u32(shape.stroke, shape.opacity)
                    thickness = max(1.0, shape.width * scale)
                    if corners:
                        draw_list.add_polyline(corners, color, imgui.DrawFlags.NONE, thickness)
                    elif kind == "line":
                        draw_list.add_line(start, end, color, thickness)
                    elif kind == "ellipse":
                        draw_list.add_ellipse(center, radius, color, 0.0, 0, thickness)
                    else:
                        draw_list.add_rect(low, high, color, thickness=thickness)
            if not outline:
                return
            for color, thickness in ((0xD9000000, 3.0), (0xFFFFFFFF, 1.5)):
                if corners:
                    draw_list.add_polyline(corners, color, imgui.DrawFlags.NONE, thickness)
                elif kind == "line":
                    draw_list.add_line(start, end, color, thickness)
                elif kind == "ellipse":
                    draw_list.add_ellipse(center, radius, color, 0.0, 0, thickness)
                else:
                    draw_list.add_rect(low, high, color, thickness=thickness)
        finally:
            draw_list.pop_clip_rect()

    def _freeze_stroke(self, point: Point, *, symmetry: bool) -> _BrushStroke:
        brush = self.brush
        stroke = _BrushStroke(brush.radius_pixels, brush.strength, brush.hardness, self.color, self.erase,
                              brush.dynamics(symmetry=symmetry), StrokeSmoother.from_brush(brush), brush.airbrush)
        stroke.smoother.begin(point)
        return stroke

    def _lay_dabs(self, point: Point, pressure: float, build_up: int) -> None:
        """Extend the frozen paint or mask stroke to document ``point``."""
        stroke, transaction = self._stroke, self._transaction
        if stroke is None or transaction is None:
            return
        transaction.stroke_to(point, radius_pixels=stroke.radius_pixels, strength=stroke.strength,
                              hardness=stroke.hardness, color=stroke.color, erase=stroke.erase,
                              dynamics=stroke.dynamics, pressure=pressure, build_up=build_up)

    def _follow_stroke(self, point: Point, pressure: float, dt: float, zoom: float) -> bool:
        """Advance the held stroke; on release land it and return False."""
        stroke = self._stroke
        if stroke is None:
            return False
        if imgui.is_mouse_down(imgui.MouseButton.LEFT):
            step = stroke.advance(point, dt, zoom)
            if step is not None:
                self._lay_dabs(step[0], pressure, step[1])
            return True
        landing = stroke.smoother.finish(point)
        if landing is not None:
            self._lay_dabs(landing, pressure, 0)
        return False

    def _draw_gradient_line(self, draw_list: imgui.DrawList, viewport: tuple[float, float, float, float],
                            start: tuple[float, float], end: tuple[float, float]) -> None:
        draw_list.push_clip_rect((viewport[0], viewport[1]),
                                 (viewport[0] + viewport[2], viewport[1] + viewport[3]), True)
        try:
            radius = 3.0 * self._unit
            draw_list.add_line(start, end, 0xD9000000, 3.0)
            draw_list.add_line(start, end, 0xFFFFFFFF, 1.5)
            for center in (start, end):
                draw_list.add_circle_filled(center, radius + 1.0, 0xD9000000)
                draw_list.add_circle_filled(center, radius, 0xFFFFFFFF)
        finally:
            draw_list.pop_clip_rect()

    def _draw_symmetry_axes(self, draw_list: imgui.DrawList, viewport: tuple[float, float, float, float],
                            origin: tuple[float, float], display: tuple[float, float]) -> None:
        symmetry = self.brush.symmetry
        left, top = origin
        right, bottom = left + display[0], top + display[1]
        center_x, center_y = left + display[0] * 0.5, top + display[1] * 0.5
        draw_list.push_clip_rect((viewport[0], viewport[1]),
                                 (viewport[0] + viewport[2], viewport[1] + viewport[3]), True)
        try:
            if symmetry in {"vertical", "both"}:
                draw_contrast_line(draw_list, (center_x, top), (center_x, bottom))
            if symmetry in {"horizontal", "both"}:
                draw_contrast_line(draw_list, (left, center_y), (right, center_y))
        finally:
            draw_list.pop_clip_rect()

    def _error(self, exc: Exception) -> None:
        self.error = str(exc)
        self.cancel()
        logger.warning("Image workspace pixel tool failed: %s", exc)

    def _effective_mode(self, mode: PixelToolMode) -> PixelToolMode:
        if mode == "adjust":
            if self._blur_active:
                return "blur"
            if self._chroma_active:
                return "chroma"
        return mode

    def _tone_values(self) -> tuple[FilterKind, FilterValues]:
        if self._adjust_kind == "levels":
            levels = self._levels
            return "levels", LevelsSet(levels["rgb"], levels["r"], levels["g"], levels["b"])
        if self._adjust_kind == "curves":
            curves = self._curves
            return "curves", CurveSet(curves["rgb"], curves["r"], curves["g"], curves["b"])
        if self._adjust_kind == "hsl":
            return "hsl", self._hue_saturation
        values = self._adjustments
        return "adjust", (values[0], values[1], values[2], values[3], values[4])

    @staticmethod
    def _tone_identity(values: FilterValues) -> bool:
        if isinstance(values, (LevelsSet, CurveSet, HueSaturation)):
            return values.identity
        return all(isinstance(value, float) and abs(value) <= 1e-6 for value in values)

    def _update_tone(self) -> None:
        kind, values = self._tone_values()
        self._request_filter(kind, values)

    def _update_chroma(self) -> None:
        self._request_filter("chroma", (self._key_color, self._key_tolerance, self._key_falloff))

    def _update_blur(self) -> None:
        amount = self._blur_radius if self._blur_kind == "gaussian" else self._blur_distance
        angle = self._blur_angle if self._blur_kind == "motion" else 0.0
        step = self._proxy_step(self._transaction) if self._transaction is not None else 1
        self._request_filter("blur", (self._blur_kind, amount, angle, step))

    def swap_colors(self) -> None:
        self.color, self.secondary_color = self.secondary_color, self.color

    def reset_colors(self) -> None:
        self.color, self.secondary_color = (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0, 1.0)

    def prepare(self, mode: PixelToolMode, unit: float) -> _PixelFrame | None:
        """Sync the edit target once per frame; the options bar and the panel share the result."""
        frame_index = imgui.get_frame_count()
        cached = self._frame
        if cached is not None and self._frame_index == frame_index and cached.requested == mode:
            return cached
        self._unit = unit
        effective = self._effective_mode(mode)
        elements = self._sync_target(effective)
        self._frame_index = frame_index
        if elements is None:
            self._frame = None
            return None
        identifier = self._current_element()
        selected = next((item for item in elements.elements() if item.id == identifier), None) if identifier else None
        blocked = ""
        if identifier and selected is None:
            blocked = "Select a pixel layer before editing"
        elif selected is not None and selected.locked:
            blocked = "Unlock the pixel layer before editing"
        elif selected is not None and selected.text_spec and effective != "mask":
            blocked = TEXT_LAYER_BLOCKED
        elif selected is not None and selected.shape_spec and effective != "mask":
            blocked = SHAPE_LAYER_BLOCKED
        elif effective == "mask" and selected is None:
            blocked = "Select a pixel layer to edit its mask"
        elif not identifier and elements.background_locked():
            blocked = "Unlock the background before editing"
        self._frame = _PixelFrame(mode, effective, elements, identifier, selected, blocked)
        return self._frame

    # ------------------------------------------------------------------
    # tool-options bar

    def draw_options_bar(self, row: OptionsRow, mode: PixelToolMode, *, variant: FillVariant = "bucket") -> None:
        """Every adjustable value and action of the active pixel mode, inline in the options bar."""
        frame = self.prepare(mode, row.unit)
        if frame is None:
            return
        # Shapes always land on a new layer, so the selected layer never blocks them.
        if frame.blocked and not (frame.mode == "fill" and variant == "shape"):
            row.group()
            row.disabled_label(_T(frame.blocked))
            return
        try:
            if frame.mode == "paint":
                self._draw_paint_options(row)
            elif frame.mode == "mask":
                self._draw_mask_options(row, frame)
            elif frame.mode == "adjust":
                self._draw_adjust_options(row, frame)
            elif frame.mode == "blur":
                self._draw_blur_options(row, frame)
            elif frame.mode == "chroma":
                self._draw_chroma_options(row, frame)
            elif frame.mode == "fill" and variant == "gradient":
                self._draw_gradient_options(row)
            elif frame.mode == "fill" and variant == "shape":
                self._draw_shape_options(row, frame)
            elif frame.mode == "fill":
                self._draw_fill_options(row)
        except Exception as exc:
            self._error(exc)

    def _draw_paint_options(self, row: OptionsRow) -> None:
        if self.erase:
            return
        self._draw_color_pair(row)

    def _draw_color_pair(self, row: OptionsRow) -> None:
        row.group()
        changed, color = row.color3("##WorkspacePixelColor", self.color[:3], key="pixel:color_primary")
        if changed:
            self.color = (*color, 1.0)
        changed, color = row.color3("##WorkspacePixelColorSecondary", self.secondary_color[:3],
                                    key="pixel:color_secondary")
        if changed:
            self.secondary_color = (*color, 1.0)
        if row.button("##PixelSwapColors", "⇄", width=row.height * 1.4, key="pixel:color_swap"):
            self.swap_colors()
        if imgui.is_item_hovered():
            request_item_tooltip(_T("X swaps colors · D resets to black and white"))
        if row.button("##PixelResetColors", "D", width=row.height * 1.4, key="pixel:color_reset"):
            self.reset_colors()

    def _draw_opacity(self, row: OptionsRow, control: str, value: float, key: str) -> float:
        width = row.fit_width(1, 0.0, low=90.0, high=130.0)
        changed, percent = row.drag(self._controls[control], value * 100, 1, 100, fmt="%.0f%%",
                                    label=_T("Opacity"), width=width, key=key)
        return percent / 100 if changed else value

    def _draw_fill_options(self, row: OptionsRow) -> None:
        row.group()
        changed, color = row.color3("##WorkspaceFillColor", self.color[:3], key="pixel:fill_color")
        if changed:
            self.color = (*color, 1.0)
        row.group()
        width = row.fit_width(2, 0.0, low=90.0, high=130.0)
        changed, tolerance = row.drag(self._controls["FillTolerance"], float(self.fill_tolerance), 0, 255,
                                      fmt="%.0f", label=_T("Tolerance"), width=width, key="pixel:fill_tolerance")
        if changed:
            self.fill_tolerance = int(round(tolerance))
        _changed, self.fill_contiguous = row.checkbox(_T("Contiguous"), self.fill_contiguous,
                                                      key="pixel:fill_contiguous")
        _changed, self.fill_anti_alias = row.checkbox(_T("Anti-alias"), self.fill_anti_alias,
                                                      key="pixel:fill_anti_alias")
        _changed, self.fill_all_layers = row.checkbox(_T("Sample All Layers"), self.fill_all_layers,
                                                      key="pixel:fill_all_layers")
        row.group()
        self.fill_opacity = self._draw_opacity(row, "FillOpacity", self.fill_opacity, "pixel:fill_opacity")

    def _draw_gradient_options(self, row: OptionsRow) -> None:
        self._draw_color_pair(row)
        row.group()
        for radial, label in ((False, "Linear"), (True, "Radial")):
            if row.button("##Gradient" + label, _T(label), selected=self.gradient_radial == radial,
                          key="pixel:gradient_" + label.lower()):
                self.gradient_radial = radial
        _changed, self.gradient_reverse = row.checkbox(_T("Reverse"), self.gradient_reverse,
                                                       key="pixel:gradient_reverse")
        row.group()
        self.gradient_opacity = self._draw_opacity(row, "GradientOpacity", self.gradient_opacity,
                                                   "pixel:gradient_opacity")

    def _draw_shape_options(self, row: OptionsRow, frame: _PixelFrame) -> None:
        # Load a newly selected shape layer before its values are drawn.
        self._sync_shape_layer(frame.selected, frame.elements)
        row.group()
        for kind, label in _SHAPE_KINDS:
            if row.button("##Shape" + label, _T(label), selected=self.shape_kind == kind, key="pixel:shape_" + kind):
                self.shape_kind = kind
        line = self.shape_kind == "line"
        row.group()
        if line:
            row.disabled_label(_T("Fill"))
        else:
            _changed, self.shape_fill = row.checkbox(_T("Fill"), self.shape_fill, key="pixel:shape_fill")
            changed, color = row.color3("##WorkspaceShapeFill", self.shape_fill_color, key="pixel:shape_fill_color")
            if changed:
                self.shape_fill_color = color
            _changed, self.shape_stroke = row.checkbox(_T("Stroke"), self.shape_stroke, key="pixel:shape_stroke")
        changed, color = row.color3("##WorkspaceShapeStroke", self.shape_stroke_color,
                                    key="pixel:shape_stroke_color")
        if changed:
            self.shape_stroke_color = color
        row.group()
        width = row.fit_width(2, 0.0, low=90.0, high=130.0)
        changed, stroke_width = row.drag(self._controls["ShapeStrokeWidth"], self.shape_stroke_width, 0, 200,
                                         fmt="%.1f px", label=_T("Stroke Width"), speed=0.2, width=width,
                                         key="pixel:shape_stroke_width")
        if changed:
            self.shape_stroke_width = max(0.0, stroke_width)
        self.shape_opacity = self._draw_opacity(row, "ShapeOpacity", self.shape_opacity, "pixel:shape_opacity")
        _changed, self.shape_anti_alias = row.checkbox(_T("Anti-alias"), self.shape_anti_alias,
                                                      key="pixel:shape_anti_alias")
        if self.shape_kind in _CORNER_KINDS:
            row.group()
            width = row.fit_width(2, 0.0, low=80.0, high=120.0)
            changed, sides = row.drag(self._controls["ShapeSides"], float(self.shape_sides), MIN_SHAPE_SIDES,
                                      MAX_SHAPE_SIDES, fmt="%.0f", label=_T("Sides"), speed=0.1, width=width,
                                      key="pixel:shape_sides")
            if changed:
                self.shape_sides = int(round(sides))
            if self.shape_kind == "star":
                changed, ratio = row.drag(self._controls["ShapeInnerRatio"], self.shape_inner_ratio * 100,
                                          MIN_STAR_RATIO * 100, MAX_STAR_RATIO * 100, fmt="%.0f%%",
                                          label=_T("Star Inner Ratio"), speed=0.5, width=width,
                                          key="pixel:shape_inner_ratio")
                if changed:
                    self.shape_inner_ratio = ratio / 100
        selected = frame.selected
        if selected is not None and selected.shape_spec:
            row.group()
            if selected.locked or self.commit_pending:
                row.disabled_label(_T("Rasterize"))
            elif row.button("##ShapeRasterize", _T("Rasterize"), key="pixel:shape_rasterize"):
                self._rasterize_selected(frame)
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Turn the shape layer into plain pixels"))

    def draw_shape_inspector(self, info: ElementInfo, elements: DocumentElements, unit: float) -> None:
        """Vertical shape-layer properties for the side panel, shared with the shape options bar."""
        self._sync_shape_layer(info, elements)
        spec = self._shape_spec(info)
        if spec is None:
            return
        vector = spec.style.kind == "path"
        imgui.text(_T("Vector Layer" if vector else "Shape Layer"))
        height = decorated_control_metrics()[0]
        imgui.begin_disabled(info.locked)
        try:
            kind = "path" if vector else self.shape_kind
            if not vector:
                items = [(value, _T(label)) for value, label in _SHAPE_KINDS]
                changed, selected = self._inspector_kind.size(-1.0, height).render(
                    _T(dict(_SHAPE_KINDS)[self.shape_kind]), items, self.shape_kind)
                if changed:
                    self.shape_kind = selected
                    kind = selected
            if kind in _CORNER_KINDS:
                changed, sides = self._controls["InspectorSides"].size(-1.0, height).range(
                    MIN_SHAPE_SIDES, MAX_SHAPE_SIDES).speed(0.1).fmt("%.0f").text(_T("Sides")).render(
                    float(self.shape_sides))
                if changed:
                    self.shape_sides = int(round(sides))
            if kind == "star":
                changed, ratio = self._controls["InspectorRatio"].size(-1.0, height).range(
                    MIN_STAR_RATIO * 100, MAX_STAR_RATIO * 100).speed(0.5).fmt("%.0f%%").text(
                    _T("Star Inner Ratio")).render(self.shape_inner_ratio * 100)
                if changed:
                    self.shape_inner_ratio = ratio / 100
            if kind != "line":
                fill, changed, color = color_bar3("##InspectorShapeFill", _T("Fill"), self.shape_fill_color,
                                                  enabled=self.shape_fill)
                self.shape_fill = bool(fill)
                if changed:
                    self.shape_fill_color = color
            # A line is all stroke, so it has no stroke toggle.
            stroke, changed, color = color_bar3("##InspectorShapeStroke", _T("Stroke"), self.shape_stroke_color,
                                                enabled=None if kind == "line" else self.shape_stroke)
            if stroke is not None:
                self.shape_stroke = stroke
            if changed:
                self.shape_stroke_color = color
            changed, stroke_width = self._controls["InspectorStrokeWidth"].size(-1.0, height).range(0, 200).speed(
                0.2).fmt("%.1f px").text(_T("Stroke Width")).render(self.shape_stroke_width)
            if changed:
                self.shape_stroke_width = max(0.0, stroke_width)
            changed, percent = self._controls["InspectorOpacity"].size(-1.0, height).range(1, 100).speed(
                0.5).fmt("%.0f%%").text(_T("Opacity")).render(self.shape_opacity * 100)
            if changed:
                self.shape_opacity = percent / 100
            _changed, self.shape_anti_alias = imgui.checkbox(_T("Anti-alias") + "##InspectorShapeAntiAlias",
                                                             self.shape_anti_alias)
            imgui.begin_disabled(self.commit_pending)
            try:
                if draw_browser_button("##InspectorShapeRasterize", _T("Rasterize"),
                                       max(1.0, imgui.get_content_region_avail()[0]), unit=unit):
                    self._rasterize_layer(elements, info)
            finally:
                imgui.end_disabled()
            if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
                request_item_tooltip(_T("Turn the shape layer into plain pixels"))
        finally:
            imgui.end_disabled()
        if self.error:
            imgui.text_wrapped(_T(self.error))

    def _shape_spec(self, info: ElementInfo) -> ShapeSpec | None:
        """``info``'s shape record, parsed only when it changes; None when it is invalid."""
        if self._parsed_shape[0] != info.shape_spec:
            try:
                spec: ShapeSpec | None = shape_spec_from_json(info.shape_spec)
            except ValueError as exc:
                logger.warning("Invalid shape layer %s: %s", info.id, exc)
                spec = None
            self._parsed_shape = (info.shape_spec, spec)
        return self._parsed_shape[1]

    def replace_vector_path(self, info: ElementInfo, elements: DocumentElements,
                            path: tuple[ShapeSubpath, ...]) -> str | None:
        """Re-render vector layer ``info`` along ``path`` (document pixels), keeping its style and transform.

        Returns the staged layer record, or None when nothing was staged.
        """
        spec = self._shape_spec(info)
        if spec is None or spec.style.kind != "path" or info.locked or self.commit_pending or not path:
            return None
        identifier = info.id
        try:
            local = map_path(path, lambda x, y: elements.document_to_element(identifier, x, y))
            new_spec, left, top = place_path(local, spec.style)
            self._prepare_change()
            snapshot = elements.current_state()

            def work() -> StagedCommit:
                state = elements.replace_shape_element_state(identifier, render_shape(new_spec),
                                                             shape_spec=new_spec.to_json(), offset=(left, top),
                                                             base=snapshot)
                return elements.stage_commit(state)

            self.error = ""
            self.stage_work(work, "Edit vector path")
        except Exception as exc:
            self._error(exc)
            return None
        return new_spec.to_json()

    def add_vector_layer(self, path: tuple[ShapeSubpath, ...]) -> None:
        """Save a pen path, in document pixels, as a new vector layer above the current one.

        Closed or fillable paths fill with the foreground color; open ones stroke with it.
        """
        elements = self._elements()
        if elements is None or self.commit_pending:
            return
        rgb = (float(self.color[0]), float(self.color[1]), float(self.color[2]))
        fillable = any(subpath.fillable for subpath in path)
        style = ShapeStyle("path", rgb if fillable else None, None if fillable else rgb,
                           0.0 if fillable else max(1.0, self.shape_stroke_width), float(self.color[3]),
                           anti_alias=self.shape_anti_alias)
        try:
            spec, left, top = place_path(path, style)
            self._prepare_change()
        except Exception as exc:
            self._error(exc)
            return
        snapshot = elements.current_state()
        above = self._current_element()
        created: list[str] = []

        def work() -> StagedCommit:
            state, identifier = elements.insert_element_state(render_shape(spec), left, top, name="Vector",
                                                              shape_spec=spec.to_json(), above=above,
                                                              base=snapshot)
            created.append(identifier)
            return elements.stage_commit(state)

        def select() -> None:
            if self._select_element is not None and created:
                self._select_element(created[0])

        try:
            self.error = ""
            self.stage_work(work, "Add vector layer", on_success=select)
        except Exception as exc:
            self._error(exc)

    def _draw_mask_options(self, row: OptionsRow, frame: _PixelFrame) -> None:
        selected = frame.selected
        assert selected is not None
        row.group()
        changed, enabled = row.checkbox(_T("Enable Layer Mask"), selected.mask_enabled, key="pixel:mask_enabled")
        if changed:
            self.cancel()
            self._prepare_change()
            frame.elements.update_element(frame.identifier, mask_enabled=enabled, label="Toggle layer mask")
            self._after_change()
        if not enabled:
            return
        _changed, self.erase = row.checkbox(_T("Hide Mask"), self.erase, key="pixel:erase")
        if row.button("##PixelInvertMask", _T("Invert Mask"), key="pixel:invert_mask"):
            self._begin("mask").invert_mask()
            self._commit("Invert layer mask")
        if row.button("##PixelResetMask", _T("Reset Mask"), key="pixel:reset_mask"):
            self.cancel()
            self._prepare_change()
            if frame.elements.update_element_mask(frame.identifier, None, label="Reset layer mask"):
                self._after_change()

    def _commit_reserve(self, row: OptionsRow) -> float:
        return row.button_width(_T("Apply")) + row.button_width(_T("Cancel")) + 3.0 * row.spacing()

    def _draw_commit_options(self, row: OptionsRow, history_label: str) -> None:
        row.group()
        imgui.begin_disabled(self._transaction is None or self.commit_pending)
        try:
            apply = row.button("##PixelApplyPreview", _T("Apply"), key="pixel:apply")
            cancel = row.button("##PixelCancelPreview", _T("Cancel"), key="pixel:cancel")
        finally:
            imgui.end_disabled()
        if apply:
            self._commit(history_label)
        elif cancel:
            self.cancel()

    def _draw_adjust_options(self, row: OptionsRow, frame: _PixelFrame) -> None:
        row.group()
        kinds = [(kind, _T(label)) for kind, label in _ADJUST_KINDS]
        changed, selected = row.dropdown(self._adjust_kind_dropdown, kinds, self._adjust_kind,
                                         width=150.0 * row.unit, key="pixel:adjust_kind")
        if changed and selected != self._adjust_kind:
            self.cancel()
            self._adjust_kind = next((kind for kind, _label in _ADJUST_KINDS if kind == selected), "basic")
            return
        if row.button("##PixelBlurMode", _T("Blur Filter"), key="pixel:blur_mode"):
            self.cancel()
            self._blur_active, self._chroma_active = True, False
            return
        if row.button("##PixelChromaMode", _T("Chroma Key"), key="pixel:chroma_mode"):
            self.cancel()
            self._blur_active, self._chroma_active = False, True
            return
        row.group()
        if self._adjust_kind == "levels":
            self._draw_levels_options(row)
            label = "Levels layer" if frame.identifier else "Levels background"
        elif self._adjust_kind == "curves":
            self._draw_curves_options(row)
            label = "Curves layer" if frame.identifier else "Curves background"
        elif self._adjust_kind == "hsl":
            self._draw_hue_saturation_options(row)
            label = "Hue/Saturation layer" if frame.identifier else "Hue/Saturation background"
        else:
            self._draw_basic_adjust_options(row)
            label = "Adjust layer colors" if frame.identifier else "Adjust background colors"
        self._draw_commit_options(row, label)

    def _draw_basic_adjust_options(self, row: OptionsRow) -> None:
        width = row.fit_width(len(_ADJUST_NAMES), self._commit_reserve(row), low=72.0, high=150.0)
        for index, name in enumerate(_ADJUST_NAMES):
            changed, value = row.drag(self._controls[name], self._adjustments[index] * 100, -100, 100,
                                      fmt="%.0f%%", label=_T(name), width=width, key="pixel:" + name.lower())
            if changed:
                self._adjustments[index] = value / 100
                self._update_tone()

    def _channel_dropdown(self, row: OptionsRow, control: Dropdown, current: ToneChannel,
                          key: str) -> ToneChannel:
        channels = [(channel, _T(label)) for channel, label in _CHANNEL_LABELS]
        changed, selected = row.dropdown(control, channels, current, width=86.0 * row.unit, key=key)
        if not changed:
            return current
        return next((channel for channel in TONE_CHANNELS if channel == selected), current)

    def _reset_button(self, row: OptionsRow, ident: str, key: str) -> bool:
        return row.button(ident, _T("Reset"), key=key)

    def _draw_levels_options(self, row: OptionsRow) -> None:
        self._levels_channel = self._channel_dropdown(row, self._levels_channel_dropdown, self._levels_channel,
                                                      "pixel:levels_channel")
        levels = self._levels[self._levels_channel]
        reserve = self._commit_reserve(row) + row.button_width(_T("Reset")) + row.spacing()
        width = row.fit_width(5, reserve, low=72.0, high=120.0)
        changed, value = row.drag(self._controls["LevelsInBlack"], levels.in_black * 255, 0, 253, fmt="%.0f",
                                  label=_T("Input Black"), width=width, key="pixel:levels_in_black")
        if changed:
            levels = replace(levels, in_black=min(value, levels.in_white * 255 - 2) / 255)
        changed, value = row.drag(self._controls["LevelsGamma"], levels.gamma, 0.1, 9.99, fmt="%.2f",
                                  label=_T("Midtones"), speed=0.01, width=width, key="pixel:levels_gamma")
        if changed:
            levels = replace(levels, gamma=value)
        changed, value = row.drag(self._controls["LevelsInWhite"], levels.in_white * 255, 2, 255, fmt="%.0f",
                                  label=_T("Input White"), width=width, key="pixel:levels_in_white")
        if changed:
            levels = replace(levels, in_white=max(value, levels.in_black * 255 + 2) / 255)
        changed, value = row.drag(self._controls["LevelsOutBlack"], levels.out_black * 255, 0, 255, fmt="%.0f",
                                  label=_T("Output Black"), width=width, key="pixel:levels_out_black")
        if changed:
            levels = replace(levels, out_black=value / 255)
        changed, value = row.drag(self._controls["LevelsOutWhite"], levels.out_white * 255, 0, 255, fmt="%.0f",
                                  label=_T("Output White"), width=width, key="pixel:levels_out_white")
        if changed:
            levels = replace(levels, out_white=value / 255)
        if self._reset_button(row, "##PixelLevelsReset", "pixel:levels_reset"):
            levels = Levels()
        if levels != self._levels[self._levels_channel]:
            self._levels[self._levels_channel] = levels
            self._update_tone()

    def _draw_curves_options(self, row: OptionsRow) -> None:
        self._curve_channel = self._channel_dropdown(row, self._curve_channel_dropdown, self._curve_channel,
                                                     "pixel:curve_channel")
        presets = [(name, _T(label)) for name, label in _CURVE_PRESET_LABELS]
        changed, selected = row.dropdown(self._curve_preset_dropdown, presets, self._curve_preset,
                                         width=150.0 * row.unit, key="pixel:curve_preset")
        points = _CURVE_PRESETS.get(selected) if changed else None
        if self._reset_button(row, "##PixelCurvesReset", "pixel:curves_reset"):
            selected, points = "linear", IDENTITY_CURVE
        if points is not None:
            self._curve_preset = selected
            self._set_curve(points)
        row.disabled_label(_T("Edit the curve in the side panel"))

    def _set_curve(self, points: CurvePoints) -> None:
        if points == self._curves[self._curve_channel]:
            return
        self._curves[self._curve_channel] = points
        self._update_tone()

    def _draw_hue_saturation_options(self, row: OptionsRow) -> None:
        values = self._hue_saturation
        reserve = self._commit_reserve(row) + row.button_width(_T("Reset")) + row.spacing()
        width = row.fit_width(3, reserve, low=90.0, high=150.0)
        changed, value = row.drag(self._controls["Hue"], values.hue, -180, 180, fmt="%.0f°", label=_T("Hue"),
                                  width=width, key="pixel:hsl_hue")
        if changed:
            values = replace(values, hue=value)
        changed, value = row.drag(self._controls["HslSaturation"], values.saturation * 100, -100, 100,
                                  fmt="%.0f%%", label=_T("Saturation"), width=width, key="pixel:hsl_saturation")
        if changed:
            values = replace(values, saturation=value / 100)
        changed, value = row.drag(self._controls["HslLightness"], values.lightness * 100, -100, 100,
                                  fmt="%.0f%%", label=_T("Lightness"), width=width, key="pixel:hsl_lightness")
        if changed:
            values = replace(values, lightness=value / 100)
        if self._reset_button(row, "##PixelHslReset", "pixel:hsl_reset"):
            values = HueSaturation()
        if values != self._hue_saturation:
            self._hue_saturation = values
            self._update_tone()

    def _draw_back_to_adjust(self, row: OptionsRow) -> bool:
        row.group()
        if not row.button("##PixelBackToAdjust", "← " + _T("Back"), key="pixel:back"):
            return False
        self.cancel()
        self._chroma_active = False
        self._blur_active = False
        return True

    def _draw_blur_options(self, row: OptionsRow, frame: _PixelFrame) -> None:
        if self._draw_back_to_adjust(row):
            return
        row.group()
        blur_kinds = [("gaussian", _T("Gaussian Blur")), ("motion", _T("Motion Blur"))]
        changed, selected = row.dropdown(self._blur_kind_dropdown, blur_kinds, self._blur_kind,
                                         width=130.0 * row.unit, key="pixel:blur_kind")
        if changed:
            self._blur_kind = "motion" if selected == "motion" else "gaussian"
            self._update_blur()
        width = row.fit_width(2, self._commit_reserve(row), low=90.0, high=160.0)
        if self._blur_kind == "gaussian":
            changed, radius = row.drag(self._controls["BlurRadius"], self._blur_radius, 0.0, 250.0,
                                       fmt="%.1f px", label=_T("Radius"), width=width, key="pixel:blurradius")
            if changed:
                self._blur_radius = radius
                self._update_blur()
        else:
            changed, distance = row.drag(self._controls["BlurDistance"], self._blur_distance, 0.0, 500.0,
                                         fmt="%.1f px", label=_T("Distance"), width=width, key="pixel:blurdistance")
            if changed:
                self._blur_distance = distance
                self._update_blur()
            changed, angle = row.drag(self._controls["BlurAngle"], self._blur_angle, -180.0, 180.0,
                                      fmt="%.0f°", label=_T("Angle"), width=width, key="pixel:blurangle")
            if changed:
                self._blur_angle = angle
                self._update_blur()
        self._draw_commit_options(row, "Blur layer" if frame.identifier else "Blur background")

    def _draw_chroma_options(self, row: OptionsRow, frame: _PixelFrame) -> None:
        if self._draw_back_to_adjust(row):
            return
        row.group()
        changed, key = row.color3("##WorkspaceKeyColor", self._key_color, key="pixel:key_color")
        if changed:
            self._key_color = key
            self._update_chroma()
        if row.button("##PixelEstimateKey", _T("Estimate Key Color"), key="pixel:estimate_key"):
            transaction = self._transaction or self._begin("chroma")
            self._key_color = transaction.estimate_key_color()
            self._update_chroma()
        preview_label = _T("Preview")
        width = row.fit_width(2, self._commit_reserve(row) + row.button_width(preview_label) + row.spacing(),
                              low=90.0, high=150.0)
        changed, tolerance = row.drag(self._controls["Tolerance"], self._key_tolerance * 100, 0, 100,
                                      fmt="%.0f%%", label=_T("Tolerance"), width=width, key="pixel:tolerance")
        if changed:
            self._key_tolerance = tolerance / 100
            self._update_chroma()
        changed, falloff = row.drag(self._controls["Falloff"], self._key_falloff * 100, 0, 100,
                                    fmt="%.0f%%", label=_T("Falloff"), width=width, key="pixel:falloff")
        if changed:
            self._key_falloff = falloff / 100
            self._update_chroma()
        if row.button("##PixelPreviewKey", preview_label, key="pixel:preview_key"):
            self._update_chroma()
        self._draw_commit_options(row, "Chroma key layer" if frame.identifier else "Chroma key background")

    # ------------------------------------------------------------------
    # side panel

    def draw_properties(self, unit: float, mode: PixelToolMode = "paint", *,
                        variant: FillVariant = "bucket") -> None:
        """Status, histogram and hints; the values themselves live in the options bar."""
        frame = self.prepare(mode, unit)
        if frame is None:
            return
        selected = frame.selected
        imgui.text_wrapped(_T("Current Layer") + ": " + (selected.name if selected else _T("Background")))
        # Shapes always land on a new layer, so the selected layer never blocks them.
        if frame.blocked and not (frame.mode == "fill" and variant == "shape"):
            imgui.text_wrapped(_T(frame.blocked))
            return
        if frame.mode == "adjust":
            width = max(1.0, imgui.get_content_region_avail()[0])
            draw_rgb_histogram(self._histogram, width, max(64.0 * unit, 72.0))
            if self._adjust_kind == "curves":
                self._draw_curve_editor(min(width, 260.0 * unit), unit)
        elif frame.mode == "blur":
            imgui.text_wrapped(_T("Blur Filter"))
        elif frame.mode == "chroma":
            imgui.text_wrapped(_T("Chroma Key"))
        elif frame.mode == "mask" and selected is not None and not selected.mask_enabled:
            imgui.text_wrapped(_T("Enable the layer mask before painting"))
        elif frame.mode != "fill":
            imgui.text_wrapped(_T("Drag on the canvas. Release to apply; Esc to cancel."))
        if self.error:
            imgui.text_wrapped(_T(self.error))

    def _draw_curve_editor(self, size: float, unit: float) -> None:
        origin = (float(imgui.get_cursor_screen_pos()[0]), float(imgui.get_cursor_screen_pos()[1]))
        imgui.invisible_button("##PixelCurveEditor", (size, size))
        hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
        io_mouse = imgui.get_io().mouse_pos
        mouse = (float(io_mouse[0]), float(io_mouse[1]))
        x = min(1.0, max(0.0, (mouse[0] - origin[0]) / size))
        y = min(1.0, max(0.0, 1.0 - (mouse[1] - origin[1]) / size))
        points = self._curves[self._curve_channel]
        try:
            if imgui.is_item_activated():
                self._curve_drag = _curve_point_at(points, origin, size, mouse, _CURVE_HIT_PIXELS * unit)
                if self._curve_drag is None and len(points) < MAX_CURVE_POINTS:
                    inserted = tuple(sorted((*points, (x, y))))
                    self._curve_drag = inserted.index((x, y))
                    self._edit_curve(inserted)
            elif active and self._curve_drag is not None and self._curve_drag < len(points):
                index = self._curve_drag
                low = points[index - 1][0] + 1.0 / 255.0 if index > 0 else 0.0
                high = points[index + 1][0] - 1.0 / 255.0 if index + 1 < len(points) else 1.0
                moved = (min(high, max(low, x)), y)
                if moved != points[index]:
                    self._edit_curve((*points[:index], moved, *points[index + 1:]))
            elif not active:
                self._curve_drag = None
            if hovered and not active and len(points) > 2 and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
                index = _curve_point_at(points, origin, size, mouse, _CURVE_HIT_PIXELS * unit)
                if index is not None:
                    self._edit_curve((*points[:index], *points[index + 1:]))
        except Exception as exc:
            self._error(exc)
        self._paint_curve(origin, size, unit)
        imgui.text_wrapped(_T("Click to add a point, drag to move it, right-click to remove it."))

    def _edit_curve(self, points: CurvePoints) -> None:
        self._curve_preset = "custom"
        self._set_curve(points)

    def _paint_curve(self, origin: tuple[float, float], size: float, unit: float) -> None:
        palette = get_theme().palette
        draw_list = imgui.get_window_draw_list()
        x0, y0 = origin
        x1, y1 = x0 + size, y0 + size
        draw_list.add_rect_filled(origin, (x1, y1), imgui.get_color_u32(palette.input_area_bg))
        grid = imgui.get_color_u32(palette.divider)
        for step in (0.25, 0.5, 0.75):
            draw_list.add_line((x0 + size * step, y0), (x0 + size * step, y1), grid, 1.0)
            draw_list.add_line((x0, y0 + size * step), (x1, y0 + size * step), grid, 1.0)
        draw_list.add_line((x0, y1), (x1, y0), grid, 1.0)
        draw_list.add_rect(origin, (x1, y1), imgui.get_color_u32(palette.border))
        points = self._curves[self._curve_channel]
        if self._curve_polyline is None or self._curve_polyline[0] != points:
            xs = np.linspace(0.0, 1.0, _CURVE_SAMPLES)
            ys = curve_values(points, xs)
            self._curve_polyline = (points, tuple(zip(xs.tolist(), ys.tolist())))
        channel_colors = {"rgb": palette.text, "r": palette.danger, "g": palette.success, "b": palette.accent}
        color = imgui.get_color_u32(channel_colors[self._curve_channel])
        line = [(x0 + u * size, y1 - v * size) for u, v in self._curve_polyline[1]]
        draw_list.add_polyline(line, color, imgui.DrawFlags.NONE, thickness=max(1.5 * unit, 1.0))
        radius = max(3.5 * unit, 3.0)
        for index, (u, v) in enumerate(points):
            center = (x0 + u * size, y1 - v * size)
            draw_list.add_circle_filled(center, radius * (1.35 if index == self._curve_drag else 1.0), color)

    # ------------------------------------------------------------------
    # canvas

    def draw_canvas(self, app: AIStudio, canvas: EditCanvas, session: EditSession,
                    mode: PixelToolMode = "paint", *, variant: FillVariant = "bucket",
                    snap: SnapPoint | None = None) -> None:
        requested = mode
        mode = self._effective_mode(mode)
        self._draw_epoch += 1
        for epoch, preview in self._retired_previews:
            if epoch < self._draw_epoch:
                preview.close()
        self._retired_previews = [(epoch, preview) for epoch, preview in self._retired_previews
                                  if epoch >= self._draw_epoch]
        elements = self._sync_target(mode)
        if elements is None or canvas._viewport is None:
            return
        frame = self.prepare(requested, self._unit)
        try:
            io = imgui.get_io()
            if (not io.want_text_input and not self.commit_pending
                    and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False)):
                self.cancel()
                return
            if (mode in {"paint", "fill"} and not io.want_text_input and not self._dragging
                    and not (io.key_ctrl or io.key_super or io.key_alt)):
                if imgui.is_key_pressed(imgui.Key.KEY_X, False):
                    self.swap_colors()
                elif imgui.is_key_pressed(imgui.Key.KEY_D, False):
                    self.reset_colors()
            viewport = canvas._viewport
            display = canvas._display_size(session)
            mouse = (float(io.mouse_pos[0]), float(io.mouse_pos[1]))
            origin = canvas.pan
            view = (*viewport, *origin, *display)
            if not self._check_stroke_view(view):
                return
            image_max = (origin[0] + display[0], origin[1] + display[1])
            inside_viewport = (viewport[0] <= mouse[0] < viewport[0] + viewport[2]
                               and viewport[1] <= mouse[1] < viewport[1] + viewport[3])
            inside_image = origin[0] <= mouse[0] < image_max[0] and origin[1] <= mouse[1] < image_max[1]
            # The canvas InvisibleButton owns the active pointer while a new
            # stroke begins. Keep popup/window blocking, but allow that active
            # item just as EditCanvas does when resolving its input region.
            hovered = inside_viewport and inside_image and imgui.is_window_hovered(
                imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
            point = ((mouse[0] - origin[0]) / max(display[0], 1e-6) * session.image_width,
                     (mouse[1] - origin[1]) / max(display[1], 1e-6) * session.image_height)

            # Alt + right-drag: horizontal sets size, vertical sets hardness.
            quick = self._quick_adjust
            screen_per_pixel = display[0] / max(1, session.image_width)
            if mode in {"paint", "mask"} and not self._dragging:
                if (not quick.active and hovered and io.key_alt and not io.want_text_input
                        and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT)):
                    quick.begin(mouse, self.brush.radius_pixels, self.brush.hardness)
                elif quick.active and not imgui.is_mouse_down(imgui.MouseButton.RIGHT):
                    quick.end()
                elif quick.active:
                    self.brush.radius_pixels, self.brush.hardness = quick.update(
                        mouse, screen_per_pixel, (MIN_BRUSH_RADIUS_PIXELS, MAX_BRUSH_RADIUS_PIXELS))

            # Alt eyedropper in paint mode (excluding eraser and mask). The
            # press-time Alt snapshot persists until the next left press, so it
            # only extends a pick drag that is still held, never idle hover.
            alt_held = (io.key_alt
                        or (app.left_pointer_press_alt() and imgui.is_mouse_down(imgui.MouseButton.LEFT)))
            eyedropper_mode = mode == "paint" and not self.erase and not io.want_text_input and alt_held
            sampled_color_this_frame = None
            if eyedropper_mode and hovered and not self._dragging and not quick.active:
                imgui.set_mouse_cursor(imgui.MouseCursor.NONE)
                self._eyedropper_active = True
                if self._eyedropper_prior_color is None:
                    self._eyedropper_prior_color = self.color
                if imgui.is_mouse_down(imgui.MouseButton.LEFT) or imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
                    sampled = self.sample_color(point)
                    if sampled is not None:
                        self.color = sampled
                        sampled_color_this_frame = sampled
            else:
                # Releasing Alt, leaving the image or starting another gesture
                # hands the cursor straight back to the brush.
                self._eyedropper_active = False
                self._eyedropper_prior_color = None

            blocked = (frame.blocked if frame is not None and not self._eyedropper_active
                       and not self.gesture_active and not (mode == "fill" and variant == "shape") else "")
            if blocked:
                if hovered and not quick.active:
                    imgui.set_mouse_cursor(imgui.MouseCursor.NOT_ALLOWED)
                    request_item_tooltip(_T(blocked))
                    if imgui.is_mouse_clicked(imgui.MouseButton.LEFT) and not io.key_alt:
                        app.push_warning_message(blocked)
            elif mode in {"paint", "mask"}:
                suppress_stroke = io.key_alt or quick.active or self._eyedropper_active
                if (hovered and imgui.is_mouse_clicked(imgui.MouseButton.LEFT) and not suppress_stroke
                        and not self.commit_pending):
                    self._begin(mode)
                    self._dragging = True
                    self._stroke_view = view
                    self._stroke = self._freeze_stroke(point, symmetry=True)
                    self._lay_dabs(point, app.pointer_pressure(), 0)
                if self._dragging and self._transaction is not None and self._stroke is not None:
                    if not imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS):
                        self.cancel()
                        return
                    if not self._follow_stroke(point, app.pointer_pressure(), io.delta_time, screen_per_pixel):
                        self._dragging = False
                        self._update_preview(self._transaction)
                        self._commit("Edit layer mask" if mode == "mask" else ("Paint layer" if self._current_element() else "Paint background"))
            elif mode == "fill" and variant == "gradient":
                self._gradient_gesture(hovered, point if snap is None else snap(point), view, io.key_shift)
            elif mode == "fill" and variant == "shape":
                self._shape_gesture(hovered, point if snap is None else snap(point), view,
                                    shift=io.key_shift, alt=io.key_alt)
            elif mode == "fill":
                if hovered and imgui.is_mouse_clicked(imgui.MouseButton.LEFT) and not self.commit_pending:
                    self._fill_at(point)
            self._draw_preview(canvas, display)

            def to_screen(document_point: tuple[float, float]) -> tuple[float, float]:
                return (origin[0] + document_point[0] * display[0] / max(1, session.image_width),
                        origin[1] + document_point[1] * display[1] / max(1, session.image_height))

            # Draw bottom-left shortcut hint
            if mode in {"paint", "mask", "fill"}:
                hint_draw_list = imgui.get_window_draw_list()
                if blocked:
                    hint = _T(blocked)
                elif mode == "fill" and variant == "gradient":
                    hint = _T("Drag to draw a gradient · Shift: snap to 45° · Space/MMB: pan · Wheel: zoom")
                elif mode == "fill" and variant == "shape":
                    hint = _T("Drag to draw a shape · Shift: square/circle or 45° · Alt: from center · "
                              "Space/MMB: pan · Wheel: zoom")
                elif mode == "fill":
                    hint = _T("Click to fill similar colors · Space/MMB: pan · Wheel: zoom")
                elif mode == "paint" and not self.erase:
                    hint = _T("Alt + right-drag: size / hardness · Alt: pick color · X: swap colors · D: reset colors · Space/MMB: pan · Wheel: zoom")
                else:
                    hint = _T("Alt + right-drag: size / hardness · Space/MMB: pan · Wheel: zoom")
                canvas._draw_shortcut_hint(hint_draw_list, (viewport[0], viewport[1]), (viewport[2], viewport[3]), hint_text=hint)

            draw_list = imgui.get_window_draw_list()
            snapped = point if snap is None else snap(point)
            if mode == "fill" and variant == "gradient" and self._gradient_start is not None:
                self._draw_gradient_line(draw_list, viewport, to_screen(self._gradient_start),
                                         to_screen(self._gradient_end(snapped, io.key_shift)))
            if mode == "fill" and variant == "shape" and self._shape_start is not None:
                start, end = self._shape_end(snapped, shift=io.key_shift, alt=io.key_alt)
                self._draw_shape(draw_list, viewport, self._shape_style(start, end),
                                 to_screen(start), to_screen(end), screen_per_pixel, outline=True)
            elif self._shape_pending is not None:
                pending = self._shape_pending
                self._draw_shape(draw_list, viewport, pending, to_screen(pending.start), to_screen(pending.end),
                                 screen_per_pixel, outline=False)
            if mode in {"paint", "mask"} and self.brush.symmetry != "off" and (hovered or self._dragging):
                self._draw_symmetry_axes(draw_list, viewport, origin, display)
            # Draw eyedropper cursor and dual swatch
            if self._eyedropper_active and hovered and not quick.active:
                draw_list.push_clip_rect((viewport[0], viewport[1]),
                                         (viewport[0] + viewport[2], viewport[1] + viewport[3]), True)
                try:
                    # Crosshair
                    reach = 8.0 * self._unit
                    mx, my = mouse
                    draw_list.add_line((mx - reach, my), (mx + reach, my), 0xFFFFFFFF, 1.5)
                    draw_list.add_line((mx, my - reach), (mx, my + reach), 0xFFFFFFFF, 1.5)
                    draw_list.add_line((mx - reach, my), (mx + reach, my), 0xD9000000, 1.0)
                    draw_list.add_line((mx, my - reach), (mx, my + reach), 0xD9000000, 1.0)

                    # Dual swatch beside cursor: top half new color, bottom half prior color
                    sx, sy = mx + 16.0 * self._unit, my - 24.0 * self._unit
                    sw, sh = 24.0 * self._unit, 28.0 * self._unit
                    half_h = sh * 0.5
                    current_c = sampled_color_this_frame or self.color
                    prior_c = self._eyedropper_prior_color or self.color

                    curr_u32 = (int(np.clip(current_c[0] * 255, 0, 255)) |
                                (int(np.clip(current_c[1] * 255, 0, 255)) << 8) |
                                (int(np.clip(current_c[2] * 255, 0, 255)) << 16) | 0xFF000000)
                    prior_u32 = (int(np.clip(prior_c[0] * 255, 0, 255)) |
                                 (int(np.clip(prior_c[1] * 255, 0, 255)) << 8) |
                                 (int(np.clip(prior_c[2] * 255, 0, 255)) << 16) | 0xFF000000)

                    # Outer border / drop shadow
                    draw_list.add_rect_filled((sx - 1.0, sy - 1.0), (sx + sw + 1.0, sy + sh + 1.0), 0xD9000000, 3.0)
                    # Top half (new color)
                    draw_list.add_rect_filled((sx, sy), (sx + sw, sy + half_h), curr_u32, 2.0, imgui.DrawFlags.ROUND_CORNERS_TOP)
                    # Bottom half (prior color)
                    draw_list.add_rect_filled((sx, sy + half_h), (sx + sw, sy + sh), prior_u32, 2.0, imgui.DrawFlags.ROUND_CORNERS_BOTTOM)
                    # White border
                    draw_list.add_rect((sx, sy), (sx + sw, sy + sh), 0xFFFFFFFF, 2.0, 0, 1.0)
                finally:
                    draw_list.pop_clip_rect()

            elif mode in {"paint", "mask"} and (quick.active or (hovered and not blocked)):
                radius = self.brush.radius_pixels * screen_per_pixel
                # The ring stays where an Alt-drag began; sample under that spot.
                ring_screen = quick.center if quick.active else mouse
                stroke = self._stroke
                smoothed_tip = stroke.smoother.tip if self._dragging and stroke is not None else None
                if smoothed_tip is not None and stroke is not None and stroke.smoother.active and not quick.active:
                    ring_screen = to_screen(smoothed_tip)
                ring_point = ((ring_screen[0] - origin[0]) / max(display[0], 1e-6) * session.image_width,
                              (ring_screen[1] - origin[1]) / max(display[1], 1e-6) * session.image_height)
                on_light = self.ring_is_on_light(ring_point, self.brush.radius_pixels)
                imgui.set_mouse_cursor(imgui.MouseCursor.NONE)
                draw_list.push_clip_rect((viewport[0], viewport[1]),
                                         (viewport[0] + viewport[2], viewport[1] + viewport[3]), True)
                try:
                    if quick.active:
                        # Eraser and mask tips preview in red, Photoshop's quick-mask hue.
                        tip = _ERASE_TIP_RGB if self.erase or mode == "mask" else self.color[:3]
                        draw_brush_hud(draw_list, quick.center, radius, brush_hud_rows(
                            _T, self.brush.radius_pixels * 2.0, self.brush.hardness, self.brush.strength),
                            _text_width, imgui.get_text_line_height(),
                            hardness=self.brush.hardness, opacity=self.brush.strength, tip_rgb=tip, on_light=on_light)
                    elif ring_screen != mouse:
                        # Smoothing: the ring trails on a string; the cursor keeps a small dot.
                        draw_contrast_line(draw_list, ring_screen, mouse)
                        draw_contrast_circle(draw_list, ring_screen, max(1.0, radius), on_light=on_light)
                        draw_contrast_circle(draw_list, mouse, 2.0 * self._unit)
                    else:
                        draw_contrast_circle(draw_list, mouse, max(1.0, radius), on_light=on_light)
                finally:
                    draw_list.pop_clip_rect()
        except Exception as exc:
            self._error(exc)
