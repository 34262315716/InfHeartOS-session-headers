"""Editable Bezier selections and native-resolution top-down coverage masks.

Coordinates use image-edge-normalized space: (0, 0) is the upper-left edge and
(1, 1) the lower-right edge. Viewport zoom and pan never enter this module.
The rasterizer uses NumPy so it also works in Blender installations without
Pillow. A closed subpath fills by the even-odd rule; subpaths compose in order.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from numbers import Real
from typing import Literal, TypedDict

import numpy as np


Point = tuple[float, float]
PathOperation = Literal["add", "subtract"]


class AnchorRecord(TypedDict):
    position: list[float]
    handle_in: list[float] | None
    handle_out: list[float] | None


class SubpathRecord(TypedDict):
    anchors: list[AnchorRecord]
    closed: bool
    operation: PathOperation


class PathRecord(TypedDict):
    version: Literal[1]
    subpaths: list[SubpathRecord]


_MAX_IMAGE_DIMENSION = 16384
_MAX_IMAGE_PIXELS = 64 * 1024 * 1024
_MAX_FEATHER_PIXELS = 128.0
_MAX_CURVE_DEPTH = 18


def _point(value: Point, *, anchor: bool) -> Point:
    if len(value) != 2 or any(isinstance(axis, bool) or not isinstance(axis, Real) or not math.isfinite(axis) for axis in value):
        raise ValueError("Path coordinates must be finite (x, y) pairs")
    x, y = float(value[0]), float(value[1])
    if anchor and not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError("Anchor coordinates must be within the source image")
    return x, y


@dataclass(frozen=True)
class BezierAnchor:
    position: Point
    handle_in: Point | None = None
    handle_out: Point | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "position", _point(self.position, anchor=True))
        if self.handle_in is not None:
            object.__setattr__(self, "handle_in", _point(self.handle_in, anchor=False))
        if self.handle_out is not None:
            object.__setattr__(self, "handle_out", _point(self.handle_out, anchor=False))


@dataclass
class BezierSubpath:
    anchors: list[BezierAnchor] = field(default_factory=list)
    closed: bool = False
    operation: PathOperation = "add"

    def __post_init__(self) -> None:
        if not isinstance(self.closed, bool):
            raise TypeError("Subpath closed state must be bool")
        if self.operation not in ("add", "subtract"):
            raise ValueError("Path operation must be add or subtract")
        if any(not isinstance(anchor, BezierAnchor) for anchor in self.anchors):
            raise TypeError("Subpath anchors must be BezierAnchor instances")
        if self.closed and len(self.anchors) < 3:
            raise ValueError("A closed subpath needs at least three anchors")

    def close(self) -> None:
        if len(self.anchors) < 3:
            raise ValueError("A closed subpath needs at least three anchors")
        self.closed = True

    def add_anchor(self, anchor: BezierAnchor) -> None:
        if not isinstance(anchor, BezierAnchor):
            raise TypeError("Subpath anchors must be BezierAnchor instances")
        self.anchors.append(anchor)

    def move_anchor(self, index: int, position: Point) -> None:
        anchor = self.anchors[index]
        new_position = _point(position, anchor=True)
        dx = new_position[0] - anchor.position[0]
        dy = new_position[1] - anchor.position[1]
        in_handle = None if anchor.handle_in is None else (anchor.handle_in[0] + dx, anchor.handle_in[1] + dy)
        out_handle = None if anchor.handle_out is None else (anchor.handle_out[0] + dx, anchor.handle_out[1] + dy)
        self.anchors[index] = BezierAnchor(new_position, in_handle, out_handle)

    def set_handle(self, index: int, side: Literal["in", "out"], position: Point | None) -> None:
        if side not in ("in", "out"):
            raise ValueError("Handle side must be in or out")
        handle = None if position is None else _point(position, anchor=False)
        anchor = self.anchors[index]
        self.anchors[index] = replace(anchor, **({"handle_in": handle} if side == "in" else {"handle_out": handle}))

    def insert_anchor(self, segment: int, t: float) -> int:
        """Split one cubic without changing its shape; return the new index."""
        if isinstance(t, bool) or not isinstance(t, Real) or not math.isfinite(t) or not 0.0 < t < 1.0:
            raise ValueError("Segment split must use a finite t between 0 and 1")
        segment_count = len(self.anchors) if self.closed else len(self.anchors) - 1
        if not 0 <= segment < segment_count:
            raise IndexError("Path segment is out of range")
        start = self.anchors[segment]
        end_index = (segment + 1) % len(self.anchors)
        end = self.anchors[end_index]
        p0, p1 = start.position, start.handle_out or start.position
        p2, p3 = end.handle_in or end.position, end.position
        q0, q1, q2 = _mix(p0, p1, t), _mix(p1, p2, t), _mix(p2, p3, t)
        r0, r1 = _mix(q0, q1, t), _mix(q1, q2, t)
        middle = BezierAnchor(_mix(r0, r1, t), r0, r1)
        self.anchors[segment] = replace(start, handle_out=q0)
        self.anchors[end_index] = replace(end, handle_in=q2)
        self.anchors.insert(segment + 1, middle)
        return segment + 1

    def point_at(self, segment: int, t: float) -> Point:
        """Evaluate a segment for pointer hit testing in source coordinates."""
        if isinstance(t, bool) or not isinstance(t, Real) or not math.isfinite(t) or not 0.0 <= t <= 1.0:
            raise ValueError("Segment position must be between 0 and 1")
        segment_count = len(self.anchors) if self.closed else len(self.anchors) - 1
        if not 0 <= segment < segment_count:
            raise IndexError("Path segment is out of range")
        start = self.anchors[segment]
        end = self.anchors[(segment + 1) % len(self.anchors)]
        a, b = start.position, start.handle_out or start.position
        c, d = end.handle_in or end.position, end.position
        ab, bc, cd = _mix(a, b, t), _mix(b, c, t), _mix(c, d, t)
        return _mix(_mix(ab, bc, t), _mix(bc, cd, t), t)

    def delete_anchor(self, index: int) -> BezierAnchor:
        if self.closed and len(self.anchors) <= 3:
            raise ValueError("A closed subpath needs at least three anchors")
        return self.anchors.pop(index)


@dataclass
class BezierPath:
    subpaths: list[BezierSubpath] = field(default_factory=list)

    def __post_init__(self) -> None:
        if any(not isinstance(subpath, BezierSubpath) for subpath in self.subpaths):
            raise TypeError("Path subpaths must be BezierSubpath instances")

    def to_record(self) -> PathRecord:
        """Return JSON-safe, detached path geometry for a saved draft."""
        return {
            "version": 1,
            "subpaths": [
                {
                    "closed": subpath.closed,
                    "operation": subpath.operation,
                    "anchors": [
                        {
                            "position": list(anchor.position),
                            "handle_in": None if anchor.handle_in is None else list(anchor.handle_in),
                            "handle_out": None if anchor.handle_out is None else list(anchor.handle_out),
                        }
                        for anchor in subpath.anchors
                    ],
                }
                for subpath in self.subpaths
            ],
        }

    @classmethod
    def from_record(cls, record: PathRecord) -> BezierPath:
        if not isinstance(record, dict) or type(record.get("version")) is not int or record["version"] != 1:
            raise ValueError("Unsupported path record version")
        try:
            subpaths = [
                BezierSubpath(
                    [
                        BezierAnchor(
                            anchor["position"],
                            anchor["handle_in"],
                            anchor["handle_out"],
                        )
                        for anchor in subpath["anchors"]
                    ],
                    closed=subpath["closed"],
                    operation=subpath["operation"],
                )
                for subpath in record["subpaths"]
            ]
            return cls(subpaths)
        except (KeyError, TypeError, IndexError, ValueError) as error:
            raise ValueError("Invalid path record geometry") from error

    def transformed(
        self,
        *,
        rotation: int = 0,
        flip_horizontal: bool = False,
        flip_vertical: bool = False,
    ) -> BezierPath:
        """Apply clockwise quarter turns, then mirrors in the oriented image."""
        if isinstance(rotation, bool) or not isinstance(rotation, int) or rotation % 90:
            raise ValueError("Rotation must be an integer multiple of 90 degrees")
        if not isinstance(flip_horizontal, bool) or not isinstance(flip_vertical, bool):
            raise TypeError("Mirror flags must be bool")

        def transform(point: Point) -> Point:
            x, y = point
            turns = (rotation // 90) % 4
            for _ in range(turns):
                x, y = 1.0 - y, x
            return (1.0 - x if flip_horizontal else x, 1.0 - y if flip_vertical else y)

        return BezierPath([
            BezierSubpath(
                [BezierAnchor(
                    transform(anchor.position),
                    None if anchor.handle_in is None else transform(anchor.handle_in),
                    None if anchor.handle_out is None else transform(anchor.handle_out),
                ) for anchor in subpath.anchors],
                closed=subpath.closed,
                operation=subpath.operation,
            )
            for subpath in self.subpaths
        ])

    def fill_region(self) -> BezierPath:
        """A detached copy whose open subpaths of three or more anchors are closed.

        Photoshop fills and loads an open path as if its ends were joined; shorter
        open subpaths enclose nothing and are dropped.
        """
        return BezierPath([
            BezierSubpath(
                list(subpath.anchors),
                closed=True,
                operation=subpath.operation,
            )
            for subpath in self.subpaths
            if len(subpath.anchors) >= 3
        ])


def _mix(a: Point, b: Point, t: float) -> Point:
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def _flatness(a: Point, b: Point, c: Point, d: Point) -> float:
    dx, dy = d[0] - a[0], d[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1e-12:
        return max(math.dist(a, b), math.dist(a, c))
    return max(abs(dx * (b[1] - a[1]) - dy * (b[0] - a[0])),
               abs(dx * (c[1] - a[1]) - dy * (c[0] - a[0]))) / length


def _flatten_cubic(a: Point, b: Point, c: Point, d: Point, tolerance: float, depth: int, output: list[Point]) -> None:
    if depth >= _MAX_CURVE_DEPTH or _flatness(a, b, c, d) <= tolerance:
        output.append(d)
        return
    ab, bc, cd = _mix(a, b, 0.5), _mix(b, c, 0.5), _mix(c, d, 0.5)
    abc, bcd = _mix(ab, bc, 0.5), _mix(bc, cd, 0.5)
    midpoint = _mix(abc, bcd, 0.5)
    _flatten_cubic(a, ab, abc, midpoint, tolerance, depth + 1, output)
    _flatten_cubic(midpoint, bcd, cd, d, tolerance, depth + 1, output)


def flatten_cubic(a: Point, b: Point, c: Point, d: Point, tolerance: float) -> list[Point]:
    """Polyline points after ``a`` along one cubic, ending at ``d``, within ``tolerance``."""
    output: list[Point] = []
    _flatten_cubic(a, b, c, d, tolerance, 0, output)
    return output


def _polygon(subpath: BezierSubpath, width: int, height: int) -> list[Point]:
    anchors = subpath.anchors
    first = anchors[0].position
    points: list[Point] = [(first[0] * width, first[1] * height)]
    for index, start in enumerate(anchors):
        end = anchors[(index + 1) % len(anchors)]
        p0 = start.position[0] * width, start.position[1] * height
        p1 = (start.handle_out or start.position)
        p1 = p1[0] * width, p1[1] * height
        p2 = (end.handle_in or end.position)
        p2 = p2[0] * width, p2[1] * height
        p3 = end.position[0] * width, end.position[1] * height
        _flatten_cubic(p0, p1, p2, p3, 0.02, 0, points)
    return points


def _box_blur_axis(source: np.ndarray, radius: int, axis: int) -> np.ndarray:
    result = np.empty_like(source)
    if axis == 1:
        for row in range(0, source.shape[0], 32):
            block = np.pad(source[row:row + 32], ((0, 0), (radius, radius)), mode="edge")
            cumulative = np.pad(np.cumsum(block, axis=1, dtype=np.uint32), ((0, 0), (1, 0)))
            totals = cumulative[:, 2 * radius + 1:] - cumulative[:, :-(2 * radius + 1)]
            result[row:row + 32] = np.rint(totals / (2 * radius + 1)).astype(np.uint8)
    else:
        for column in range(0, source.shape[1], 256):
            block = np.pad(source[:, column:column + 256], ((radius, radius), (0, 0)), mode="edge")
            cumulative = np.pad(np.cumsum(block, axis=0, dtype=np.uint32), ((1, 0), (0, 0)))
            totals = cumulative[2 * radius + 1:] - cumulative[:-(2 * radius + 1)]
            result[:, column:column + 256] = np.rint(totals / (2 * radius + 1)).astype(np.uint8)
    return result


def rasterize_path(
    path: BezierPath,
    width: int,
    height: int,
    *,
    supersampling: int = 4,
    feather_pixels: float = 0.0,
) -> np.ndarray:
    """Return an (H, W) uint8 selection mask at the source image resolution.

    A 4x subpixel grid gives antialiased coverage. Feather is a three-pass box
    approximation of a Gaussian in final-image pixels, after path composition.
    """
    if not isinstance(path, BezierPath):
        raise TypeError("Expected a BezierPath")
    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int):
        raise TypeError("Image dimensions must be integers")
    if (not 1 <= width <= _MAX_IMAGE_DIMENSION or not 1 <= height <= _MAX_IMAGE_DIMENSION
            or width * height > _MAX_IMAGE_PIXELS):
        raise ValueError("Image dimensions exceed the 16384-edge or 64MP path limit")
    if isinstance(supersampling, bool) or not isinstance(supersampling, int) or supersampling not in (1, 2, 4, 8):
        raise ValueError("Supersampling must be 1, 2, 4 or 8")
    if isinstance(feather_pixels, bool) or not isinstance(feather_pixels, Real) or not math.isfinite(feather_pixels) or not 0 <= feather_pixels <= _MAX_FEATHER_PIXELS:
        raise ValueError("Feather must be a finite radius between 0 and 128 pixels")

    output = np.zeros((height, width), dtype=np.uint8)
    for subpath in path.subpaths:
        if not isinstance(subpath, BezierSubpath):
            raise TypeError("Path subpaths must be BezierSubpath instances")
        if any(not isinstance(anchor, BezierAnchor) for anchor in subpath.anchors):
            raise TypeError("Subpath anchors must be BezierAnchor instances")
        if subpath.operation not in ("add", "subtract"):
            raise ValueError("Path operation must be add or subtract")
        if subpath.closed and len(subpath.anchors) < 3:
            raise ValueError("A closed subpath needs at least three anchors")
    polygons = [(subpath.operation, _polygon(subpath, width, height))
                for subpath in path.subpaths if subpath.closed]
    if not polygons:
        return output
    scale = supersampling
    # Rows are bounded even for 8K originals and 8x antialiasing.
    for row_start in range(0, height, 32):
        row_end = min(row_start + 32, height)
        tile = np.zeros(((row_end - row_start) * scale, width * scale), dtype=np.uint8)
        for operation, points in polygons:
            edges = [(a[0], a[1], b[0], b[1]) for a, b in zip(points, points[1:]) if a[1] != b[1]]
            if not edges:
                continue
            for local_y in range(tile.shape[0]):
                y = row_start + (local_y + 0.5) / scale
                intersections = sorted(x0 + (y - y0) * (x1 - x0) / (y1 - y0)
                                       for x0, y0, x1, y1 in edges if min(y0, y1) <= y < max(y0, y1))
                for left, right in zip(intersections[::2], intersections[1::2]):
                    begin = max(0, math.ceil(left * scale - 0.5))
                    end = min(width * scale, math.ceil(right * scale - 0.5))
                    if end > begin:
                        tile[local_y, begin:end] = 255 if operation == "add" else 0
        output[row_start:row_end] = np.rint(tile.reshape(row_end - row_start, scale, width, scale).mean(axis=(1, 3))).astype(np.uint8)

    if feather_pixels:
        # Three box passes closely approximate a Gaussian without optional
        # imaging packages. A minimum radius retains useful subpixel softness.
        radius = max(1, round(feather_pixels * math.sqrt(12.0 / 3.0) / 2.0))
        hard = output if feather_pixels < 1.0 else None
        for _ in range(3):
            output = _box_blur_axis(output, radius, 1)
            output = _box_blur_axis(output, radius, 0)
        if hard is not None:
            output = np.rint(hard * (1.0 - feather_pixels) + output * feather_pixels).astype(np.uint8)
    return output


def composite_path_mask(
    base_mask: np.ndarray,
    path: BezierPath,
    *,
    supersampling: int = 4,
    feather_pixels: float = 0.0,
) -> np.ndarray:
    """Apply ordered add/subtract subpaths to an owned uint8 mask buffer."""
    if not isinstance(base_mask, np.ndarray) or base_mask.ndim != 2 or base_mask.dtype != np.uint8:
        raise ValueError("Base mask must be a top-down uint8 array")
    height, width = base_mask.shape
    if not path.subpaths:
        return base_mask
    if not np.any(base_mask):
        np.maximum(
            base_mask,
            rasterize_path(path, width, height, supersampling=supersampling, feather_pixels=feather_pixels),
            out=base_mask,
        )
        return base_mask
    for subpath in path.subpaths:
        if not subpath.closed:
            continue
        shape = rasterize_path(
            BezierPath([BezierSubpath(subpath.anchors, closed=True)]),
            width,
            height,
            supersampling=supersampling,
            feather_pixels=feather_pixels,
        )
        if subpath.operation == "add":
            np.maximum(base_mask, shape, out=base_mask)
        else:
            for row in range(0, height, 256):
                end = min(row + 256, height)
                product = base_mask[row:end].astype(np.uint16) * (255 - shape[row:end].astype(np.uint16))
                base_mask[row:end] = np.rint(product / 255).astype(np.uint8)
    return base_mask
