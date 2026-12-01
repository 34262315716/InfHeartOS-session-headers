"""Pure native-pixel geometry for image workspace selection and transforms.

Gestures freeze their start state. Updates only return previews; the caller owns
one document transaction at release and discards the preview on cancellation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math


Point = tuple[float, float]
Bounds = tuple[float, float, float, float]
_GRIPS = (("nw", -1, -1), ("n", 0, -1), ("ne", 1, -1),
          ("e", 1, 0), ("se", 1, 1), ("s", 0, 1),
          ("sw", -1, 1), ("w", -1, 0))


def rectangle_handles(bounds: Bounds) -> tuple[tuple[str, Point], ...]:
    left, top, right, bottom = bounds
    cx, cy = (left + right) / 2, (top + bottom) / 2
    return tuple((name, (cx + (right - left) * x / 2,
                         cy + (bottom - top) * y / 2)) for name, x, y in _GRIPS)


def rectangle_hit(bounds: Bounds, point: Point, radius: float) -> str | None:
    for name, position in rectangle_handles(bounds):
        if math.hypot(point[0] - position[0], point[1] - position[1]) <= radius:
            return name
    x0, y0, x1, y1 = bounds
    return "move" if x0 <= point[0] <= x1 and y0 <= point[1] <= y1 else None


@dataclass(frozen=True)
class RectangleGesture:
    before: Bounds | None
    start: Point
    grip: str
    image_size: tuple[int, int]

    def preview(self, point: Point, *, shift: bool = False) -> Bounds:
        width, height = self.image_size
        px = max(0.0, min(float(width), point[0]))
        py = max(0.0, min(float(height), point[1]))
        if self.before is None or self.grip == "new":
            x0, y0 = self.start
            dx, dy = px - x0, py - y0
            if shift:
                size = min(max(abs(dx), abs(dy)),
                           width - x0 if dx >= 0 else x0,
                           height - y0 if dy >= 0 else y0)
                dx, dy = math.copysign(size, dx), math.copysign(size, dy)
            return (min(x0, x0 + dx), min(y0, y0 + dy),
                    max(x0, x0 + dx), max(y0, y0 + dy))
        x0, y0, x1, y1 = self.before
        dx, dy = point[0] - self.start[0], point[1] - self.start[1]
        if self.grip == "move":
            if shift:
                dx, dy = (dx, 0.0) if abs(dx) >= abs(dy) else (0.0, dy)
            dx = max(-x0, min(width - x1, dx))
            dy = max(-y0, min(height - y1, dy))
            return x0 + dx, y0 + dy, x1 + dx, y1 + dy
        horizontal = -1 if "w" in self.grip else 1 if "e" in self.grip else 0
        vertical = -1 if "n" in self.grip else 1 if "s" in self.grip else 0
        ax = x1 if horizontal < 0 else x0
        ay = y1 if vertical < 0 else y0
        new_width = max(1.0, abs(px - ax)) if horizontal else x1 - x0
        new_height = max(1.0, abs(py - ay)) if vertical else y1 - y0
        if shift and horizontal and vertical:
            ratio = (x1 - x0) / max(1.0, y1 - y0)
            new_width = max(new_width, new_height * ratio)
            new_width = min(new_width, ax if horizontal < 0 else width - ax,
                            (ay if vertical < 0 else height - ay) * ratio)
            new_height = new_width / ratio
        if horizontal < 0:
            x0 = max(0.0, ax - new_width)
        elif horizontal > 0:
            x1 = min(float(width), ax + new_width)
        if vertical < 0:
            y0 = max(0.0, ay - new_height)
        elif vertical > 0:
            y1 = min(float(height), ay + new_height)
        return x0, y0, x1, y1


_MIN_SCALE, _MAX_SCALE = 0.01, 64.0


@dataclass(frozen=True)
class ElementTransform:
    x: float
    y: float
    # Horizontal scale; ``scale_y`` is the vertical one and follows ``scale`` when omitted.
    scale: float
    rotation_degrees: float
    native_size: tuple[int, int]
    scale_y: float | None = None

    @property
    def vertical_scale(self) -> float:
        return self.scale if self.scale_y is None else self.scale_y

    @property
    def center(self) -> Point:
        return (self.x + self.native_size[0] * self.scale / 2,
                self.y + self.native_size[1] * self.vertical_scale / 2)

    def project(self, normalized: Point) -> Point:
        cx, cy = self.center
        angle = math.radians(self.rotation_degrees)
        dx = normalized[0] * self.native_size[0] * self.scale / 2
        dy = normalized[1] * self.native_size[1] * self.vertical_scale / 2
        return (cx + math.cos(angle) * dx - math.sin(angle) * dy,
                cy + math.sin(angle) * dx + math.cos(angle) * dy)

    def handles(self, rotate_offset: float) -> tuple[tuple[str, Point], ...]:
        points = [(name, self.project((x, y))) for name, x, y in _GRIPS]
        top = self.project((0.0, -1.0))
        angle = math.radians(self.rotation_degrees)
        points.append(("rotate", (top[0] + math.sin(angle) * rotate_offset,
                                   top[1] - math.cos(angle) * rotate_offset)))
        return tuple(points)

    def hit_handle(self, point: Point, radius: float) -> str | None:
        return next((name for name, position in self.handles(radius * 4)
                     if math.hypot(point[0] - position[0], point[1] - position[1]) <= radius), None)


@dataclass(frozen=True)
class ElementGesture:
    identifier: str
    revision: int
    before: ElementTransform
    start: Point
    grip: str

    def preview(self, point: Point, *, shift: bool = False) -> ElementTransform:
        """Edge grips stretch one axis; corners scale proportionally, or freely with ``shift``."""
        before = self.before
        dx, dy = point[0] - self.start[0], point[1] - self.start[1]
        if self.grip == "move":
            if shift:
                dx, dy = (dx, 0.0) if abs(dx) >= abs(dy) else (0.0, dy)
            return replace(before, x=before.x + dx, y=before.y + dy)
        cx, cy = before.center
        if self.grip == "rotate":
            start_angle = math.atan2(self.start[1] - cy, self.start[0] - cx)
            angle = before.rotation_degrees + math.degrees(math.atan2(point[1] - cy, point[0] - cx) - start_angle)
            if shift:
                angle = round(angle / 15.0) * 15.0
            return replace(before, rotation_degrees=angle % 360)
        grip = next((pair for name, *pair in _GRIPS if name == self.grip), None)
        if grip is None:
            raise ValueError("Unknown element transform handle")
        gx, gy = grip
        anchor = before.project((-gx, -gy))
        initial = before.project((gx, gy))
        scale_x, scale_y = before.scale, before.vertical_scale
        if gx and gy and not shift:
            vector = (initial[0] - anchor[0], initial[1] - anchor[1])
            denominator = vector[0] ** 2 + vector[1] ** 2
            factor = ((initial[0] + dx - anchor[0]) * vector[0]
                      + (initial[1] + dy - anchor[1]) * vector[1]) / max(denominator, 1e-12)
            # One factor for both axes, clamped so neither leaves the scale range.
            factor = max(_MIN_SCALE / min(scale_x, scale_y), min(_MAX_SCALE / max(scale_x, scale_y), factor))
            scale_x, scale_y = scale_x * factor, scale_y * factor
        else:
            # The pointer offset from the anchor, in the layer's unrotated axes.
            angle = math.radians(before.rotation_degrees)
            cosine, sine = math.cos(angle), math.sin(angle)
            offset_x, offset_y = initial[0] + dx - anchor[0], initial[1] + dy - anchor[1]
            width, height = before.native_size
            if gx:
                local = cosine * offset_x + sine * offset_y
                scale_x = max(_MIN_SCALE, min(_MAX_SCALE, local * gx / width))
            if gy:
                local = -sine * offset_x + cosine * offset_y
                scale_y = max(_MIN_SCALE, min(_MAX_SCALE, local * gy / height))
        resized = replace(before, scale=scale_x, scale_y=scale_y)
        # Keep the opposite grip fixed: the new center sits half the new extent from it.
        new_anchor = resized.project((-gx, -gy))
        return replace(resized, x=resized.x + anchor[0] - new_anchor[0],
                       y=resized.y + anchor[1] - new_anchor[1])
