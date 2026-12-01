"""Marquee and lasso tools that edit the shared document pixel selection."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import numpy as np
from slimgui import imgui

from ...i18n import _T
from ..gui.controls import Drag, drag_style
from .pixel_selection import (
    MAX_FEATHER_RADIUS,
    SELECTION_OPERATIONS,
    PixelSelection,
    SelectionOperation,
    boundary_runs,
    ellipse_mask,
    polygon_mask,
    rectangle_mask,
)
from .snapping import SnapPoint, constrained_box

if TYPE_CHECKING:
    from .canvas import EditCanvas
    from .layers import EditSession
    from .options_row import OptionsRow

MarqueeToolKind = Literal["marquee", "lasso"]
# Every tool whose result lands in the pixel selection; wand and pen only reuse the options bar.
SelectionToolKind = Literal["marquee", "lasso", "wand", "pen"]
MarqueeShape = Literal["rectangle", "ellipse", "object"]
LassoKind = Literal["freehand", "polygon"]
Point = tuple[float, float]
Frame = tuple[int, int]
Box = tuple[float, float, float, float]
WandRequest = Callable[[Point, SelectionOperation], None]
# Object marquee: (document-pixel box, operation, color tolerance 0-1).
ObjectRequest = Callable[[Box, SelectionOperation, float], None]

DEFAULT_OBJECT_TOLERANCE = 0.12

_DRAG_THRESHOLD = 3.0
_CLOSE_RADIUS = 8.0
_ANTS_DARK = 0xFF000000
_ANTS_LIGHT = 0xFFFFFFFF
_ANTS_THICKNESS = 1.5
_ANTS_PERIOD = 8.0
_ANTS_DASH = 4.0
_ANTS_STEP_SECONDS = 0.1
_ANTS_STEP_PIXELS = 2.0
# Drawn outline runs are capped; past this the trace coarsens by doubling its step.
_OUTLINE_MAX_RUNS = 12000


def _outline_step(pixels_per_screen_pixel: float) -> int:
    """Largest power-of-two document step not coarser than one screen pixel."""
    if not math.isfinite(pixels_per_screen_pixel) or pixels_per_screen_pixel < 2.0:
        return 1
    return 1 << int(math.floor(math.log2(pixels_per_screen_pixel)))
_OPERATION_LABELS: dict[SelectionOperation, str] = {
    "replace": "New selection", "add": "Add to selection",
    "subtract": "Subtract from selection", "intersect": "Intersect with selection",
}
_MARQUEE_SHAPES: tuple[tuple[MarqueeShape, str], ...] = (
    ("rectangle", "Rectangle"), ("ellipse", "Ellipse"), ("object", "Object"))
_LASSO_KINDS: tuple[tuple[LassoKind, str], ...] = (("freehand", "Lasso"), ("polygon", "Polygonal"))


def modifier_operation(shift: bool, alt: bool, fallback: SelectionOperation) -> SelectionOperation:
    """Photoshop press modifiers: Shift adds, Alt subtracts, both intersect."""
    if shift and alt:
        return "intersect"
    if shift:
        return "add"
    if alt:
        return "subtract"
    return fallback


def _to_screen(point: Point, origin: Point, display: tuple[float, float], frame: Frame) -> Point:
    return (origin[0] + point[0] / max(frame[0], 1) * display[0],
            origin[1] + point[1] / max(frame[1], 1) * display[1])


def ant_dashes(lines: np.ndarray, phase: float) -> np.ndarray:
    """Cut axis-aligned screen segments into dashes of one pattern running along x + y.

    Keying the pattern on x + y keeps dashes continuous around corners, and shifting
    ``phase`` marches them along the outline.
    """
    if not len(lines):
        return np.zeros((0, 4), dtype=np.float32)
    x0 = np.minimum(lines[:, 0], lines[:, 2])
    y0 = np.minimum(lines[:, 1], lines[:, 3])
    x1 = np.maximum(lines[:, 0], lines[:, 2])
    y1 = np.maximum(lines[:, 1], lines[:, 3])
    horizontal = (x1 - x0) >= (y1 - y0)
    length = np.where(horizontal, x1 - x0, y1 - y0)
    lead = np.mod(x0 + y0 + phase, _ANTS_PERIOD)
    count = np.floor((length + lead) / _ANTS_PERIOD).astype(np.int64) + 1
    segment = np.repeat(np.arange(len(lines)), count)
    index = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    start = index * _ANTS_PERIOD - lead[segment]
    end = np.minimum(start + _ANTS_DASH, length[segment])
    start = np.maximum(start, 0.0)
    keep = end > start
    segment, start, end = segment[keep], start[keep], end[keep]
    along = horizontal[segment]
    sx, sy = x0[segment], y0[segment]
    return np.stack((np.where(along, sx + start, sx), np.where(along, sy, sy + start),
                     np.where(along, sx + end, sx), np.where(along, sy, sy + end)), axis=1).astype(np.float32)


def _ants_phase() -> float:
    step = math.floor(imgui.get_time() / _ANTS_STEP_SECONDS)
    return -(step * _ANTS_STEP_PIXELS) % _ANTS_PERIOD


def _draw_ant_lines(draw_list: imgui.DrawList, lines: np.ndarray) -> None:
    for x0, y0, x1, y1 in lines.tolist():
        draw_list.add_line((x0, y0), (x1, y1), _ANTS_DARK, _ANTS_THICKNESS)
    for x0, y0, x1, y1 in ant_dashes(lines, _ants_phase()).tolist():
        draw_list.add_line((x0, y0), (x1, y1), _ANTS_LIGHT, _ANTS_THICKNESS)


class PixelSelectionTool:
    """Canvas gestures, marching ants and option-bar state for marquee and lasso."""

    def __init__(self, selection: PixelSelection, request_redraw: Callable[[], None],
                 redraw_after: Callable[[float], None] | None = None) -> None:
        self.selection = selection
        self._request_redraw = request_redraw
        self._redraw_after = redraw_after
        self.shape: MarqueeShape = "rectangle"
        self.lasso_kind: LassoKind = "freehand"
        self.operation: SelectionOperation = "replace"
        self.feather = 0.0
        self._feather_control = Drag(drag_style(), "##SelectionFeather").reset_to(0.0)
        self.object_tolerance = DEFAULT_OBJECT_TOLERANCE
        self._tolerance_control = Drag(drag_style(), "##SelectionObjectTolerance").reset_to(
            DEFAULT_OBJECT_TOLERANCE * 100.0)
        self._object_request: ObjectRequest | None = None
        self._document_id = ""
        self._gesture_kind: MarqueeToolKind | None = None
        self._gesture_operation: SelectionOperation = "replace"
        self._start: Point = (0.0, 0.0)
        self._current: Point = (0.0, 0.0)
        self._points: list[Point] = []
        self._dragged = False
        # Shift/Alt held at press pick the operation; they constrain only once pressed again.
        self._shift_free = True
        self._alt_free = True
        self._runs_revision = -1
        self._runs_by_step: dict[int, np.ndarray] = {}

    @property
    def gesture_active(self) -> bool:
        return self._gesture_kind is not None

    def cancel(self) -> None:
        self._gesture_kind = None
        self._points = []

    def sync_document(self, document_id: str) -> None:
        """A selection belongs to one document; switching documents drops it."""
        if document_id != self._document_id:
            self._document_id = document_id
            self.cancel()
            self.selection.deselect()

    @staticmethod
    def _pointer(canvas: EditCanvas, session: EditSession, frame: Frame,
                 viewport: tuple[float, float, float, float]) -> tuple[Point, Point, bool]:
        """Mouse position on screen and in document pixels, and whether the canvas is hovered."""
        io = imgui.get_io()
        display = canvas._display_size(session)
        origin = canvas.pan
        mouse = (float(io.mouse_pos[0]), float(io.mouse_pos[1]))
        doc = ((mouse[0] - origin[0]) / max(display[0], 1e-6) * frame[0],
               (mouse[1] - origin[1]) / max(display[1], 1e-6) * frame[1])
        inside = (viewport[0] <= mouse[0] < viewport[0] + viewport[2]
                  and viewport[1] <= mouse[1] < viewport[1] + viewport[3])
        hovered = inside and imgui.is_window_hovered(imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
        return mouse, doc, hovered

    def draw_wand_canvas(self, canvas: EditCanvas, session: EditSession, frame: Frame,
                         request: WandRequest) -> None:
        """A click on the image asks ``request`` for a color region in document pixels."""
        viewport = canvas._viewport
        if viewport is None:
            return
        self.cancel()
        io = imgui.get_io()
        _mouse, doc, hovered = self._pointer(canvas, session, frame, viewport)
        if (hovered and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)
                and not imgui.is_key_down(imgui.Key.KEY_SPACE)
                and 0.0 <= doc[0] < frame[0] and 0.0 <= doc[1] < frame[1]):
            request(doc, modifier_operation(io.key_shift, io.key_alt, self.operation))

    def apply_shape(self, shape: np.ndarray, operation: SelectionOperation) -> None:
        """Combine a computed selection shape (wand region, rasterized path) into the selection."""
        self.cancel()
        self.selection.apply(shape, operation, feather=self.feather)
        self._request_redraw()

    def draw_canvas(self, canvas: EditCanvas, session: EditSession, frame: Frame, kind: MarqueeToolKind,
                    snap: SnapPoint | None = None, object_request: ObjectRequest | None = None) -> None:
        viewport = canvas._viewport
        if viewport is None:
            return
        self._object_request = object_request
        io = imgui.get_io()
        display = canvas._display_size(session)
        origin = canvas.pan
        mouse, doc, hovered = self._pointer(canvas, session, frame, viewport)
        if snap is not None and kind == "marquee":
            doc = snap(doc)
        if self._gesture_kind is not None and self._gesture_kind != kind:
            self.cancel()
        if not io.want_text_input:
            self._handle_keys(frame)
        if self._gesture_kind is None:
            if (hovered and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)
                    and not imgui.is_key_down(imgui.Key.KEY_SPACE)):
                self._begin(kind, doc, io.key_shift, io.key_alt)
        elif kind == "lasso" and self.lasso_kind == "polygon":
            self._polygon_input(doc, mouse, origin, display, frame, hovered)
        else:
            self._drag_input(kind, doc, mouse, origin, display, frame, io.key_shift, io.key_alt)
        draw_list = imgui.get_window_draw_list()
        draw_list.push_clip_rect((viewport[0], viewport[1]),
                                 (viewport[0] + viewport[2], viewport[1] + viewport[3]), True)
        try:
            self._draw_gesture(draw_list, origin, display, frame, io.key_shift, io.key_alt)
        finally:
            draw_list.pop_clip_rect()

    def _begin(self, kind: MarqueeToolKind, doc: Point, shift: bool, alt: bool) -> None:
        self._gesture_kind = kind
        self._gesture_operation = modifier_operation(shift, alt, self.operation)
        self._start = self._current = doc
        self._dragged = False
        self._shift_free = not shift
        self._alt_free = not alt
        # A polygon keeps a trailing rubber-band vertex that follows the mouse.
        self._points = [doc, doc] if kind == "lasso" and self.lasso_kind == "polygon" else [doc]

    def _drag_input(self, kind: MarqueeToolKind, doc: Point, mouse: Point, origin: Point,
                    display: tuple[float, float], frame: Frame, shift: bool, alt: bool) -> None:
        self._shift_free = self._shift_free or not shift
        self._alt_free = self._alt_free or not alt
        self._current = doc
        start_screen = _to_screen(self._start, origin, display, frame)
        if abs(mouse[0] - start_screen[0]) > _DRAG_THRESHOLD or abs(mouse[1] - start_screen[1]) > _DRAG_THRESHOLD:
            self._dragged = True
        if kind == "lasso":
            last = _to_screen(self._points[-1], origin, display, frame)
            if math.hypot(mouse[0] - last[0], mouse[1] - last[1]) >= 1.5:
                self._points.append(doc)
        if imgui.is_mouse_down(imgui.MouseButton.LEFT):
            return
        if not self._dragged:
            # A plain click drops the selection, like clicking off a marquee in Photoshop.
            operation = self._gesture_operation
            self.cancel()
            if operation == "replace":
                self.deselect()
            return
        if kind == "marquee":
            bounds = constrained_box(self._start, doc, square=shift and self._shift_free,
                                     centered=alt and self._alt_free)
            if self.shape == "object":
                self._request_object(bounds, frame)
                return
            builder = rectangle_mask if self.shape == "rectangle" else ellipse_mask
            self._commit(builder(frame[0], frame[1], bounds))
        else:
            self._commit(polygon_mask(frame[0], frame[1], self._points))

    def _request_object(self, bounds: Box, frame: Frame) -> None:
        """Hand the box to the editor, which mattes the object off the visible image in the background."""
        operation = self._gesture_operation
        self.cancel()
        x0, x1 = sorted((max(0.0, min(float(frame[0]), bounds[0])), max(0.0, min(float(frame[0]), bounds[2]))))
        y0, y1 = sorted((max(0.0, min(float(frame[1]), bounds[1])), max(0.0, min(float(frame[1]), bounds[3]))))
        if self._object_request is not None and x1 - x0 >= 1.0 and y1 - y0 >= 1.0:
            self._object_request((x0, y0, x1, y1), operation, self.object_tolerance)

    def _polygon_input(self, doc: Point, mouse: Point, origin: Point, display: tuple[float, float],
                       frame: Frame, hovered: bool) -> None:
        self._points[-1] = doc
        if not hovered:
            return
        if imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT):
            # The double click's first press already added this vertex.
            self._close_polygon(frame)
            return
        if imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
            first = _to_screen(self._points[0], origin, display, frame)
            if len(self._points) > 3 and math.hypot(mouse[0] - first[0], mouse[1] - first[1]) <= _CLOSE_RADIUS:
                self._close_polygon(frame)
            else:
                self._points.append(doc)

    def _close_polygon(self, frame: Frame) -> None:
        points = self._points[:-1]
        self.cancel()
        if len(points) >= 3:
            self._commit(polygon_mask(frame[0], frame[1], points))

    def _commit(self, shape: np.ndarray) -> None:
        self.cancel()
        self.selection.apply(shape, self._gesture_operation, feather=self.feather)
        self._request_redraw()

    def _handle_keys(self, frame: Frame) -> None:
        if self._gesture_kind is None:
            return
        if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False):
            self.cancel()
        elif self._gesture_kind == "lasso" and self.lasso_kind == "polygon":
            if imgui.is_key_pressed(imgui.Key.KEY_ENTER, False) or imgui.is_key_pressed(imgui.Key.KEY_KEYPAD_ENTER, False):
                self._close_polygon(frame)
            elif imgui.is_key_pressed(imgui.Key.KEY_BACKSPACE, True):
                if len(self._points) > 2:
                    self._points.pop(-2)
                else:
                    self.cancel()

    def _draw_gesture(self, draw_list: imgui.DrawList, origin: Point, display: tuple[float, float],
                      frame: Frame, shift: bool, alt: bool) -> None:
        if self._gesture_kind is None or (self._gesture_kind == "marquee" and not self._dragged):
            return
        if self._gesture_kind == "marquee":
            x0, y0, x1, y1 = constrained_box(self._start, self._current, square=shift and self._shift_free,
                                             centered=alt and self._alt_free)
            a = _to_screen((min(x0, x1), min(y0, y1)), origin, display, frame)
            b = _to_screen((max(x0, x1), max(y0, y1)), origin, display, frame)
            if self.shape != "ellipse":
                _draw_ant_lines(draw_list, np.array(((a[0], a[1], b[0], a[1]), (b[0], a[1], b[0], b[1]),
                                                     (a[0], b[1], b[0], b[1]), (a[0], a[1], a[0], b[1])),
                                                    dtype=np.float32))
            else:
                center = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
                radius = (max(0.5, (b[0] - a[0]) * 0.5), max(0.5, (b[1] - a[1]) * 0.5))
                draw_list.add_ellipse(center, radius, _ANTS_DARK, 0.0, 0, 3.0)
                draw_list.add_ellipse(center, radius, _ANTS_LIGHT, 0.0, 0, 1.0)
            return
        points = [_to_screen(point, origin, display, frame) for point in self._points]
        if len(points) < 2:
            return
        closed = self.lasso_kind == "freehand"
        flags = imgui.DrawFlags.CLOSED if closed else imgui.DrawFlags.NONE
        draw_list.add_polyline(points, _ANTS_DARK, flags, 3.0)
        draw_list.add_polyline(points, _ANTS_LIGHT, flags, 1.0)
        if not closed:
            draw_list.add_circle(points[0], _CLOSE_RADIUS * 0.5, _ANTS_LIGHT, 0, 1.5)

    def draw_ants(self, canvas: EditCanvas, session: EditSession, frame: Frame) -> None:
        """Outline the active selection for every tool so limited edits stay visible."""
        viewport = canvas._viewport
        mask = self.selection.mask_for(*frame)
        if viewport is None or mask is None:
            return
        display = canvas._display_size(session)
        step = _outline_step(max(frame[0] / max(display[0], 1e-6), frame[1] / max(display[1], 1e-6)))
        if self._runs_revision != self.selection.revision:
            self._runs_by_step.clear()
            self._runs_revision = self.selection.revision
        runs = self._runs_by_step.get(step)
        if runs is None:
            # Trace at the zoom's own resolution: one document pixel per screen pixel or finer.
            runs = boundary_runs(mask, max_runs=_OUTLINE_MAX_RUNS, step=step)
            self._runs_by_step[step] = runs
        if not len(runs):
            return
        origin = canvas.pan
        scale = np.array([display[0] / max(frame[0], 1), display[1] / max(frame[1], 1)] * 2, dtype=np.float32)
        offset = np.array([origin[0], origin[1]] * 2, dtype=np.float32)
        lines = runs * scale + offset
        left, top = viewport[0] - 2.0, viewport[1] - 2.0
        right, bottom = viewport[0] + viewport[2] + 2.0, viewport[1] + viewport[3] + 2.0
        visible = ((np.maximum(lines[:, 0], lines[:, 2]) >= left) & (np.minimum(lines[:, 0], lines[:, 2]) <= right)
                   & (np.maximum(lines[:, 1], lines[:, 3]) >= top) & (np.minimum(lines[:, 1], lines[:, 3]) <= bottom))
        lines = np.clip(lines[visible], (left, top, left, top), (right, bottom, right, bottom))
        if not len(lines):
            return
        draw_list = imgui.get_window_draw_list()
        draw_list.push_clip_rect((viewport[0], viewport[1]),
                                 (viewport[0] + viewport[2], viewport[1] + viewport[3]), True)
        try:
            _draw_ant_lines(draw_list, lines)
        finally:
            draw_list.pop_clip_rect()
        if self._redraw_after is not None:
            self._redraw_after(_ANTS_STEP_SECONDS)

    def draw_options_bar(self, row: OptionsRow, kind: SelectionToolKind, frame: Frame | None) -> None:
        if kind == "marquee":
            row.group()
            for shape, text in _MARQUEE_SHAPES:
                if row.button(f"##SelectionShape{shape}", _T(text), selected=self.shape == shape,
                              key=f"selection:shape:{shape}"):
                    self.shape = shape
        elif kind == "lasso":
            row.group()
            for lasso, text in _LASSO_KINDS:
                if row.button(f"##SelectionLasso{lasso}", _T(text), selected=self.lasso_kind == lasso,
                              key=f"selection:lasso:{lasso}"):
                    if lasso != self.lasso_kind:
                        self.cancel()
                    self.lasso_kind = lasso
        row.group()
        for operation in SELECTION_OPERATIONS:
            if row.button(f"##SelectionOp{operation}", _T(_OPERATION_LABELS[operation]),
                          selected=self.operation == operation, key=f"selection:op:{operation}"):
                self.operation = operation
        row.group()
        changed, value = row.drag(self._feather_control, self.feather, 0.0, MAX_FEATHER_RADIUS,
                                  fmt="%.0f px", label=_T("Feather"), speed=0.5, width=110.0 * row.unit,
                                  key="selection:feather")
        if changed:
            self.feather = max(0.0, min(MAX_FEATHER_RADIUS, float(value)))
        if kind == "marquee" and self.shape == "object":
            changed, value = row.drag(self._tolerance_control, self.object_tolerance * 100.0, 0.0, 100.0,
                                      fmt="%.0f%%", label=_T("Object Tolerance"), speed=0.5,
                                      width=110.0 * row.unit, key="selection:object_tolerance")
            if changed:
                self.object_tolerance = max(0.0, min(1.0, float(value) / 100.0))
        if frame is None:
            return
        row.group()
        if row.button("##SelectionAll", _T("Select All"), key="selection:all"):
            self.select_all(frame)
        imgui.begin_disabled(not self.selection.active)
        try:
            if row.button("##SelectionDeselect", _T("Deselect"), key="selection:deselect"):
                self.deselect()
            if row.button("##SelectionInvert", _T("Inverse"), key="selection:invert"):
                self.invert(frame)
        finally:
            imgui.end_disabled()

    def select_all(self, frame: Frame) -> None:
        self.cancel()
        self.selection.select_all(*frame)
        self._request_redraw()

    def deselect(self) -> None:
        self.cancel()
        self.selection.deselect()
        self._request_redraw()

    def reselect(self, frame: Frame) -> None:
        if self.selection.reselect(*frame):
            self._request_redraw()

    def invert(self, frame: Frame) -> None:
        self.selection.invert(*frame)
        self._request_redraw()
