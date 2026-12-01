"""Re-editable shape layers: a vector spec in layer pixels and its raster, hard- or soft-edged.

Kept free of Blender and of the document so layers can persist and re-render
their shape on a worker thread.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import json
import math
from typing import Literal, TypedDict

import numpy as np

from .vector_path import BezierAnchor, BezierPath, BezierSubpath, flatten_cubic


ShapeKind = Literal["rectangle", "ellipse", "line", "polygon", "star", "path"]
SHAPE_KINDS: tuple[ShapeKind, ...] = ("rectangle", "ellipse", "line", "polygon", "star", "path")
RGB = tuple[float, float, float]
Point = tuple[float, float]
MAX_SHAPE_STROKE = 1000.0
# Matches the largest native raster a document archive accepts.
MAX_SHAPE_EDGE = 8192
MIN_SHAPE_SIDES, MAX_SHAPE_SIDES, DEFAULT_SHAPE_SIDES = 3, 64, 5
MIN_STAR_RATIO, MAX_STAR_RATIO, DEFAULT_STAR_RATIO = 0.05, 0.95, 0.5
# Keeps a vector layer's record well inside the document's spec size limit.
MAX_PATH_ANCHORS = 200
_SPEC_FIELDS = {"kind", "start", "end", "fill", "stroke", "stroke_width", "opacity"}
# Kind-specific record fields; the original kinds have none, so their records stay unchanged.
_KIND_FIELDS: dict[str, set[str]] = {"polygon": {"sides"}, "star": {"sides", "inner_ratio"}, "path": {"path"}}
# Written only when set, so hard-edged records stay unchanged.
_OPTIONAL_FIELDS = {"anti_alias"}
_ROWS = 256
_FLATNESS = 0.1


class SubpathRecord(TypedDict):
    closed: bool
    operation: Literal["add", "subtract"]
    # ``[x, y]``, or ``[x, y, in_x, in_y, out_x, out_y]`` when a handle bends a segment.
    anchors: list[list[float]]


@dataclass(frozen=True)
class ShapeAnchor:
    """A path anchor in layer pixels; a missing handle keeps that side of its segment straight."""

    position: Point
    handle_in: Point | None = None
    handle_out: Point | None = None

    def shifted(self, dx: float, dy: float) -> ShapeAnchor:
        def move(point: Point | None) -> Point | None:
            return None if point is None else (round(point[0] + dx, 2), round(point[1] + dy, 2))

        return ShapeAnchor((round(self.position[0] + dx, 2), round(self.position[1] + dy, 2)),
                           move(self.handle_in), move(self.handle_out))


@dataclass(frozen=True)
class ShapeSubpath:
    """One pen subpath of a vector layer: strokes follow it, fills close it like Photoshop."""

    anchors: tuple[ShapeAnchor, ...]
    closed: bool
    operation: Literal["add", "subtract"] = "add"

    def points(self, *, closed: bool) -> list[Point]:
        """The subpath flattened to a polyline, joined back to its start when ``closed``."""
        anchors = self.anchors
        points: list[Point] = [anchors[0].position]
        for index in range(len(anchors) if closed else len(anchors) - 1):
            start, end = anchors[index], anchors[(index + 1) % len(anchors)]
            points.extend(flatten_cubic(start.position, start.handle_out or start.position,
                                        end.handle_in or end.position, end.position, _FLATNESS))
        return points

    @property
    def fillable(self) -> bool:
        return self.closed or len(self.anchors) >= 3


@dataclass(frozen=True)
class ShapeStyle:
    """Everything about a shape except where it is."""

    kind: ShapeKind
    fill: RGB | None
    stroke: RGB | None
    stroke_width: float
    opacity: float
    # Corner count of a polygon or star, and a star's inner radius as a share of its outer one.
    sides: int = DEFAULT_SHAPE_SIDES
    inner_ratio: float = DEFAULT_STAR_RATIO
    # Soft edges: pixels on the edge take their covered share; off paints whole pixels only.
    anti_alias: bool = False

    def normalized(self) -> ShapeStyle:
        """Drop settings that cannot paint: a line has no fill, a zero-width stroke is no stroke.

        Corner settings fall back to their defaults on kinds without corners.
        Other out-of-range values are kept so ``validate`` rejects them.
        """
        fill = None if self.kind == "line" else self.fill
        stroke = None if self.stroke_width == 0 else self.stroke
        return ShapeStyle(self.kind, fill, stroke, float(self.stroke_width) if stroke is not None else 0.0,
                          float(self.opacity),
                          self.sides if self.kind in ("polygon", "star") else DEFAULT_SHAPE_SIDES,
                          float(self.inner_ratio) if self.kind == "star" else DEFAULT_STAR_RATIO,
                          self.anti_alias)

    def validate(self) -> None:
        colors = [color for color in (self.fill, self.stroke) if color is not None]
        if self.kind not in SHAPE_KINDS:
            raise ValueError("Unknown shape kind")
        if (not all(math.isfinite(value) for value in (self.stroke_width, self.opacity))
                or not 0 <= self.opacity <= 1 or not 0 <= self.stroke_width <= MAX_SHAPE_STROKE
                or any(len(color) != 3 or not all(math.isfinite(value) and 0 <= value <= 1 for value in color)
                       for color in colors)):
            raise ValueError("Invalid shape settings")
        if not colors or (self.fill is None and self.stroke_width <= 0):
            raise ValueError("Enable a fill or a stroke")
        if self.kind == "line" and (self.stroke is None or self.stroke_width <= 0):
            raise ValueError("A line needs a stroke")
        if (type(self.sides) is not int or not MIN_SHAPE_SIDES <= self.sides <= MAX_SHAPE_SIDES
                or not math.isfinite(self.inner_ratio)
                or not MIN_STAR_RATIO <= self.inner_ratio <= MAX_STAR_RATIO or type(self.anti_alias) is not bool):
            raise ValueError("Invalid shape settings")

    @property
    def padding(self) -> float:
        """Raster margin around the geometry: half the stroke plus one pixel for rounding."""
        return (self.stroke_width / 2 if self.stroke is not None else 0.0) + 1.0


@dataclass(frozen=True)
class ShapeSpec:
    """One shape in its layer's native pixels: ``start``/``end`` span the box, or the line's ends.

    A vector layer (kind ``path``) keeps its pen subpaths; ``start``/``end``
    then bound their flattened outline.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    style: ShapeStyle
    path: tuple[ShapeSubpath, ...] = ()

    def validate(self) -> None:
        self.style.validate()
        if not all(math.isfinite(value) and value >= 0 for value in (*self.start, *self.end)):
            raise ValueError("Invalid shape geometry")
        if (self.style.kind == "path") != bool(self.path):
            raise ValueError("Invalid shape geometry")
        anchors = [anchor for subpath in self.path for anchor in subpath.anchors]
        if len(anchors) > MAX_PATH_ANCHORS:
            raise ValueError("The path has too many anchors")
        if (any(len(subpath.anchors) < 2 or subpath.operation not in ("add", "subtract") for subpath in self.path)
                or not all(math.isfinite(value) for anchor in anchors
                           for point in (anchor.position, anchor.handle_in, anchor.handle_out)
                           if point is not None for value in point)):
            raise ValueError("Invalid shape geometry")
        width, height = self.size
        if width > MAX_SHAPE_EDGE or height > MAX_SHAPE_EDGE:
            raise ValueError("The shape is too large")

    @property
    def size(self) -> tuple[int, int]:
        """Native raster size that holds the shape with its padding."""
        pad = self.style.padding
        return (max(1, math.ceil(max(self.start[0], self.end[0]) + pad)),
                max(1, math.ceil(max(self.start[1], self.end[1]) + pad)))

    def to_json(self) -> str:
        """Canonical JSON stored with the layer so it stays re-editable."""
        style = self.style
        record: dict[str, str | int | float | list[float] | list[SubpathRecord] | None] = {
            "kind": style.kind, "start": [float(value) for value in self.start],
            "end": [float(value) for value in self.end],
            "fill": [float(value) for value in style.fill] if style.fill is not None else None,
            "stroke": [float(value) for value in style.stroke] if style.stroke is not None else None,
            "stroke_width": float(style.stroke_width), "opacity": float(style.opacity),
        }
        if style.kind in ("polygon", "star"):
            record["sides"] = style.sides
        if style.kind == "star":
            record["inner_ratio"] = float(style.inner_ratio)
        if style.anti_alias:
            record["anti_alias"] = True
        if style.kind == "path":
            record["path"] = [{"closed": subpath.closed, "operation": subpath.operation,
                               "anchors": [_anchor_record(anchor) for anchor in subpath.anchors]}
                              for subpath in self.path]
        return json.dumps(record, sort_keys=True, separators=(",", ":"))


def _numbers(value: list[float] | None, count: int) -> bool:
    return (type(value) is list and len(value) == count
            and all(type(item) in (int, float) for item in value))


def _anchor_record(anchor: ShapeAnchor) -> list[float]:
    position = anchor.position
    if anchor.handle_in is None and anchor.handle_out is None:
        return [float(position[0]), float(position[1])]
    handle_in, handle_out = anchor.handle_in or position, anchor.handle_out or position
    return [float(value) for value in (*position, *handle_in, *handle_out)]


def _anchor_from_record(values: list[float]) -> ShapeAnchor:
    position = (float(values[0]), float(values[1]))
    if len(values) == 2:
        return ShapeAnchor(position)
    handle_in, handle_out = (float(values[2]), float(values[3])), (float(values[4]), float(values[5]))
    return ShapeAnchor(position, None if handle_in == position else handle_in,
                       None if handle_out == position else handle_out)


def _path_from_record(value: list[SubpathRecord]) -> tuple[ShapeSubpath, ...]:
    if type(value) is not list:
        raise ValueError("Invalid shape-layer record")
    subpaths: list[ShapeSubpath] = []
    for item in value:
        if type(item) is not dict or set(item) != {"closed", "operation", "anchors"}:
            raise ValueError("Invalid shape-layer record")
        anchors = item["anchors"]
        if (type(item["closed"]) is not bool or item["operation"] not in ("add", "subtract")
                or type(anchors) is not list
                or not all(_numbers(anchor, 2) or _numbers(anchor, 6) for anchor in anchors)):
            raise ValueError("Invalid shape-layer record")
        subpaths.append(ShapeSubpath(tuple(_anchor_from_record(anchor) for anchor in anchors),
                                     item["closed"], item["operation"]))
    return tuple(subpaths)


def shape_spec_from_json(data: str) -> ShapeSpec:
    """Decode and validate a layer record written by ``ShapeSpec.to_json``."""
    try:
        record = json.loads(data)
    except json.JSONDecodeError as error:
        raise ValueError("Invalid shape-layer record") from error
    if (type(record) is not dict or record.get("kind") not in SHAPE_KINDS
            or set(record) - _OPTIONAL_FIELDS != _SPEC_FIELDS | _KIND_FIELDS.get(record["kind"], set())
            or record.get("anti_alias", True) is not True):
        raise ValueError("Invalid shape-layer record")
    fill, stroke = record["fill"], record["stroke"]
    sides, inner_ratio = record.get("sides", DEFAULT_SHAPE_SIDES), record.get("inner_ratio", DEFAULT_STAR_RATIO)
    if (not _numbers(record["start"], 2) or not _numbers(record["end"], 2)
            or (fill is not None and not _numbers(fill, 3)) or (stroke is not None and not _numbers(stroke, 3))
            or type(record["stroke_width"]) not in (int, float) or type(record["opacity"]) not in (int, float)
            or type(sides) is not int or type(inner_ratio) not in (int, float)):
        raise ValueError("Invalid shape-layer record")
    style = ShapeStyle(record["kind"],
                       (float(fill[0]), float(fill[1]), float(fill[2])) if fill is not None else None,
                       (float(stroke[0]), float(stroke[1]), float(stroke[2])) if stroke is not None else None,
                       float(record["stroke_width"]), float(record["opacity"]), sides, float(inner_ratio),
                       "anti_alias" in record)
    spec = ShapeSpec((float(record["start"][0]), float(record["start"][1])),
                     (float(record["end"][0]), float(record["end"][1])), style,
                     _path_from_record(record["path"]) if "path" in record else ())
    spec.validate()
    if style.normalized() != style:
        raise ValueError("Invalid shape-layer record")
    return spec


def place_shape(start: tuple[float, float], end: tuple[float, float],
                style: ShapeStyle) -> tuple[ShapeSpec, int, int]:
    """Spec in raster-local pixels plus the raster's top-left in the frame ``start``/``end`` came from.

    The origin sits on whole pixels so the raster matches painting the same
    shape in place. Restyling a layer passes its old local geometry and gets
    the new raster's top-left in the old raster's pixels.
    """
    style = style.normalized()
    style.validate()
    if style.kind == "path":
        raise ValueError("Unknown shape kind")
    pad = style.padding
    left = math.floor(min(start[0], end[0]) - pad)
    top = math.floor(min(start[1], end[1]) - pad)
    spec = ShapeSpec((start[0] - left, start[1] - top), (end[0] - left, end[1] - top), style)
    spec.validate()
    return spec, left, top


def place_path(path: tuple[ShapeSubpath, ...], style: ShapeStyle) -> tuple[ShapeSpec, int, int]:
    """Vector-layer spec in raster-local pixels plus the raster's top-left, like ``place_shape``."""
    style = style.normalized()
    style.validate()
    if style.kind != "path" or not path or any(len(subpath.anchors) < 2 for subpath in path):
        raise ValueError("Invalid shape geometry")
    if sum(len(subpath.anchors) for subpath in path) > MAX_PATH_ANCHORS:
        raise ValueError("The path has too many anchors")
    outline = [point for subpath in path for point in subpath.points(closed=True)]
    low = (min(point[0] for point in outline), min(point[1] for point in outline))
    high = (max(point[0] for point in outline), max(point[1] for point in outline))
    pad = style.padding
    left, top = math.floor(low[0] - pad), math.floor(low[1] - pad)
    local = tuple(ShapeSubpath(tuple(anchor.shifted(-left, -top) for anchor in subpath.anchors),
                               subpath.closed, subpath.operation) for subpath in path)
    spec = ShapeSpec((low[0] - left, low[1] - top), (high[0] - left, high[1] - top), style, local)
    spec.validate()
    return spec, left, top


def restyle_shape(spec: ShapeSpec, style: ShapeStyle) -> tuple[ShapeSpec, int, int]:
    """``spec``'s geometry under ``style``, placed in the old raster's pixels.

    A vector layer keeps its kind; the box kinds share one box and switch freely.
    """
    if spec.style.kind == "path":
        return place_path(spec.path, replace(style, kind="path"))
    return place_shape(spec.start, spec.end, style)


def path_from_bezier(path: BezierPath, width: int, height: int) -> tuple[ShapeSubpath, ...]:
    """A pen path normalized to a ``width`` x ``height`` frame, in frame pixels.

    Subpaths with fewer than two anchors draw nothing and are dropped.
    """
    def scale(point: Point | None) -> Point | None:
        return None if point is None else (round(point[0] * width, 2), round(point[1] * height, 2))

    return tuple(
        ShapeSubpath(tuple(ShapeAnchor((round(anchor.position[0] * width, 2), round(anchor.position[1] * height, 2)),
                                       scale(anchor.handle_in), scale(anchor.handle_out))
                           for anchor in subpath.anchors), subpath.closed, subpath.operation)
        for subpath in path.subpaths if len(subpath.anchors) >= 2)


def map_path(path: tuple[ShapeSubpath, ...],
             transform: Callable[[float, float], Point]) -> tuple[ShapeSubpath, ...]:
    """``path`` with every anchor and handle passed through ``transform`` (an affine map keeps the curves)."""
    def move(point: Point) -> Point:
        x, y = transform(point[0], point[1])
        return round(x, 2), round(y, 2)

    return tuple(ShapeSubpath(tuple(ShapeAnchor(move(anchor.position),
                                                None if anchor.handle_in is None else move(anchor.handle_in),
                                                None if anchor.handle_out is None else move(anchor.handle_out))
                                    for anchor in subpath.anchors), subpath.closed, subpath.operation)
                 for subpath in path)


def bezier_from_path(path: tuple[ShapeSubpath, ...], width: int, height: int) -> BezierPath:
    """The inverse of ``path_from_bezier``: frame pixels normalized to a ``width`` x ``height`` pen path.

    Anchors within half a pixel of the frame snap onto its edge; farther out raises ValueError,
    since the pen keeps its anchors on the image.
    """
    def anchor_point(point: Point) -> Point:
        x, y = point
        if not (-0.5 <= x <= width + 0.5 and -0.5 <= y <= height + 0.5):
            raise ValueError("Move the vector layer inside the canvas to edit its path")
        return min(1.0, max(0.0, x / width)), min(1.0, max(0.0, y / height))

    def handle(point: Point | None) -> Point | None:
        return None if point is None else (point[0] / width, point[1] / height)

    return BezierPath([BezierSubpath([BezierAnchor(anchor_point(anchor.position), handle(anchor.handle_in),
                                                   handle(anchor.handle_out)) for anchor in subpath.anchors],
                                     subpath.closed, subpath.operation) for subpath in path])


def corner_outline(kind: ShapeKind, start: Point, end: Point, sides: int, inner_ratio: float) -> list[Point]:
    """Closed outline of a polygon or star inscribed in the ``start``..``end`` box, first corner up."""
    center = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
    radius = (abs(end[0] - start[0]) / 2, abs(end[1] - start[1]) / 2)
    count = sides * 2 if kind == "star" else sides
    points: list[Point] = []
    for index in range(count):
        angle = -math.pi / 2 + 2 * math.pi * index / count
        share = inner_ratio if kind == "star" and index % 2 else 1.0
        points.append((center[0] + radius[0] * share * math.cos(angle),
                       center[1] + radius[1] * share * math.sin(angle)))
    points.append(points[0])
    return points


def render_shape(spec: ShapeSpec) -> np.ndarray:
    """Straight-alpha RGBA raster of ``spec``: the fill, then the stroke centered on the edge.

    Hard edges paint a pixel when its center lies inside the shape, so fills
    stay solid pixels with no fringe; anti-aliased edges ramp over one pixel
    by the signed distance from the pixel center to the edge.
    """
    spec.validate()
    style = spec.style
    width, height = spec.size
    if style.kind in ("polygon", "star", "path"):
        return _render_outline(spec, width, height)
    a = np.asarray(spec.start, dtype=np.float64)
    b = np.asarray(spec.end, dtype=np.float64)
    center = (a + b) / 2
    half = np.abs(b - a) / 2
    xs = np.arange(width, dtype=np.float64) + 0.5
    out = np.zeros((height, width, 4), dtype=np.uint8)
    for row in range(0, height, _ROWS):
        ys = (np.arange(row, min(row + _ROWS, height), dtype=np.float64) + 0.5)[:, None]
        px = np.broadcast_to(xs[None, :], (ys.shape[0], width))
        py = np.broadcast_to(ys, (ys.shape[0], width))
        distance = shape_distance(style.kind, px, py, a, b, center, half)
        chunk = out[row:row + _ROWS]
        if style.fill is not None:
            share = _coverage(distance, style.anti_alias) * style.opacity
            chunk = paint_over(chunk, np.asarray(style.fill, dtype=np.float32), share)
        if style.stroke is not None:
            edge = (distance if style.kind == "line" else np.abs(distance)) - style.stroke_width / 2
            share = _coverage(edge, style.anti_alias) * style.opacity
            chunk = paint_over(chunk, np.asarray(style.stroke, dtype=np.float32), share)
        out[row:row + _ROWS] = chunk
    return out


def _render_outline(spec: ShapeSpec, width: int, height: int) -> np.ndarray:
    """Polygons, stars and vector layers: an even-odd fill, then round-jointed stroke capsules."""
    style = spec.style
    if style.kind == "path":
        fills = [(subpath.operation, subpath.points(closed=True)) for subpath in spec.path if subpath.fillable]
        strokes = [subpath.points(closed=subpath.closed) for subpath in spec.path]
    else:
        outline = corner_outline(style.kind, spec.start, spec.end, style.sides, style.inner_ratio)
        fills, strokes = [("add", outline)], [outline]
    out = np.zeros((height, width, 4), dtype=np.uint8)
    if style.fill is not None and fills:
        # Shares combine like the boolean areas: union by max, subtraction by the complement.
        inside = np.zeros((height, width), dtype=np.float32)
        for operation, points in fills:
            polygon = _polygon_inside(points, width, height)
            if style.anti_alias:
                edge = _edge_distance([points], 1.0, width, height)
                share = _coverage(np.where(polygon, -edge, edge), True)
            else:
                share = polygon.astype(np.float32)
            inside = np.maximum(inside, share) if operation == "add" else np.minimum(inside, 1.0 - share)
        out = paint_over(out, np.asarray(style.fill, dtype=np.float32), inside * style.opacity)
    if style.stroke is not None:
        radius = style.stroke_width / 2
        edge = _edge_distance(strokes, radius + 1.0, width, height) - radius
        out = paint_over(out, np.asarray(style.stroke, dtype=np.float32),
                         _coverage(edge, style.anti_alias) * style.opacity)
    return out


def _coverage(distance: np.ndarray, anti_alias: bool) -> np.ndarray:
    """Pixel share from the signed distance (negative inside) of its center to an edge."""
    if anti_alias:
        return np.clip(0.5 - distance, 0.0, 1.0).astype(np.float32)
    return (distance <= 0).astype(np.float32)


def _polygon_inside(points: list[Point], width: int, height: int) -> np.ndarray:
    """Pixels whose centers lie inside the closed polyline ``points`` by the even-odd rule."""
    toggles = np.zeros((height, width + 1), dtype=np.int32)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if y0 == y1:
            continue
        # Rows whose center lies in the edge's half-open y span.
        rows = np.arange(max(0, math.ceil(min(y0, y1) - 0.5)), min(height, math.ceil(max(y0, y1) - 0.5)))
        if not len(rows):
            continue
        xs = x0 + (rows + 0.5 - y0) * (x1 - x0) / (y1 - y0)
        # Parity flips from the first pixel whose center lies right of the crossing.
        np.add.at(toggles, (rows, np.clip(np.floor(xs + 0.5).astype(np.int64), 0, width)), 1)
    return (np.cumsum(toggles[:, :width], axis=1) & 1).astype(bool)


def _edge_distance(polylines: list[list[Point]], reach: float, width: int, height: int) -> np.ndarray:
    """Distance from each pixel center to the nearest polyline segment, exact within ``reach`` pixels.

    Farther pixels may keep infinity, which reads as fully outside.
    """
    nearest = np.full((height, width), np.inf)
    for points in polylines:
        for (ax, ay), (bx, by) in zip(points, points[1:]):
            x_lo = max(0, math.floor(min(ax, bx) - reach))
            x_hi = min(width, math.ceil(max(ax, bx) + reach))
            y_lo = max(0, math.floor(min(ay, by) - reach))
            y_hi = min(height, math.ceil(max(ay, by) + reach))
            if x_lo >= x_hi or y_lo >= y_hi:
                continue
            px = np.arange(x_lo, x_hi, dtype=np.float64)[None, :] + 0.5 - ax
            py = np.arange(y_lo, y_hi, dtype=np.float64)[:, None] + 0.5 - ay
            dx, dy = bx - ax, by - ay
            length_squared = dx * dx + dy * dy
            t = 0.0 if length_squared < 1e-12 else np.clip((px * dx + py * dy) / length_squared, 0, 1)
            window = nearest[y_lo:y_hi, x_lo:x_hi]
            np.minimum(window, np.hypot(px - t * dx, py - t * dy), out=window)
    return nearest


def shape_distance(kind: ShapeKind, px: np.ndarray, py: np.ndarray, a: np.ndarray, b: np.ndarray,
                   center: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Signed pixel distance to the shape edge (negative inside); a line is centered on its segment."""
    if kind == "line":
        direction = b - a
        length_squared = float(direction @ direction)
        t = 0.0 if length_squared < 1e-12 else np.clip(
            ((px - a[0]) * direction[0] + (py - a[1]) * direction[1]) / length_squared, 0, 1)
        return np.hypot(px - a[0] - t * direction[0], py - a[1] - t * direction[1])
    dx, dy = px - center[0], py - center[1]
    if kind == "rectangle":
        qx, qy = np.abs(dx) - half[0], np.abs(dy) - half[1]
        return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
    rx, ry = max(float(half[0]), 1e-6), max(float(half[1]), 1e-6)
    level = np.hypot(dx / rx, dy / ry)
    gradient = np.hypot(dx / (rx * rx), dy / (ry * ry))
    return np.where(gradient > 1e-12, (level - 1) * level / np.maximum(gradient, 1e-12), -min(rx, ry))


def paint_over(original: np.ndarray, color: np.ndarray, share: np.ndarray) -> np.ndarray:
    """Composite an opaque ``color`` (0..1 RGB) with coverage ``share`` over straight-alpha pixels."""
    old_alpha = original[..., 3].astype(np.float32) / 255
    remaining = old_alpha * (1 - share)
    alpha = share + remaining
    premultiplied = color * 255 * share[..., None] + original[..., :3].astype(np.float32) * remaining[..., None]
    out = np.empty(original.shape, dtype=np.uint8)
    out[..., :3] = np.rint(np.clip(premultiplied / np.maximum(alpha[..., None], 1e-12), 0, 255)).astype(np.uint8)
    out[..., 3] = np.rint(alpha * 255).astype(np.uint8)
    out[..., :3][out[..., 3] == 0] = 0
    return out
