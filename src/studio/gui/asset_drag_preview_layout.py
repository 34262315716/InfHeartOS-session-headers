"""Pointer-relative drag previews with session-owned edge decisions.

Coordinates are ImGui units; ``unit`` converts UI design pixels. Normal previews
follow the pointer; a compact preview can fit between occupied drop surfaces.
"""

from __future__ import annotations


Point = tuple[float, float]
Rectangle = tuple[float, float, float, float]


class AssetDragPreviewLayout:
    """Follow the pointer immediately; retain each side until it cannot fit."""

    TRANSITION_SECONDS = 0.1
    RESTORE_SECONDS = 0.2
    MAX_POINTER_DISTANCE = 96.0

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.horizontal = 1
        self.vertical = 1
        self.position = (0.0, 0.0)
        self.extent = (0.0, 0.0)
        self.opacity = 1.0
        self.compact = False
        self.thumbnail_only = False
        self.visible = True
        self._initialized = False
        self._changed_at = -1.0
        self._clip_axis: int | None = None
        self._full_available_since: float | None = None
        self._compact_available_since: float | None = None

    @staticmethod
    def _distance_squared(pointer: Point, position: Point, extent: Point) -> float:
        dx = max(position[0] - pointer[0], pointer[0] - position[0] - extent[0], 0.0)
        dy = max(position[1] - pointer[1], pointer[1] - position[1] - extent[1], 0.0)
        return dx * dx + dy * dy

    @staticmethod
    def _clears_pointer(pointer: Point, position: Point, extent: Point, gap: float) -> bool:
        x, y = position
        width, height = extent
        return not (x - gap <= pointer[0] <= x + width + gap
                    and y - gap <= pointer[1] <= y + height + gap)

    def _nearby_positions(self, pointer: Point, extent: Point, viewport: Point,
                          obstacles: tuple[Rectangle, ...], preferred: Point,
                          unit: float, *, obstacle_gap: float | None = None) -> list[Point]:
        """Consider pointer sides and nearby obstacle edges, never a remote corner."""
        width, height = extent
        margin, gap, clearance = 8.0 * unit, 20.0 * unit, 4.0 * unit
        obstacle_gap = clearance if obstacle_gap is None else obstacle_gap
        max_x, max_y = viewport[0] - margin - width, viewport[1] - margin - height
        if max_x < margin or max_y < margin:
            return []

        def clamp_x(value: float) -> float:
            return min(max(value, margin), max_x)

        def clamp_y(value: float) -> float:
            return min(max(value, margin), max_y)

        px, py = pointer
        reach = self.MAX_POINTER_DISTANCE * unit
        xs = {clamp_x(preferred[0]), clamp_x(px + gap), clamp_x(px - gap - width), clamp_x(px - width / 2)}
        ys = {clamp_y(preferred[1]), clamp_y(py + gap), clamp_y(py - gap - height), clamp_y(py - height / 2)}
        for x, y, w, h in obstacles:
            for candidate in (clamp_x(x - width - obstacle_gap), clamp_x(x + w + obstacle_gap)):
                if px - width - reach <= candidate <= px + reach:
                    xs.add(candidate)
            for candidate in (clamp_y(y - height - obstacle_gap), clamp_y(y + h + obstacle_gap)):
                if py - height - reach <= candidate <= py + reach:
                    ys.add(candidate)
        candidates = [(x, y) for x in sorted(xs) for y in sorted(ys)
                      if self._clears_pointer(pointer, (x, y), extent, clearance)
                      and self._distance_squared(pointer, (x, y), extent) <= reach * reach]
        return sorted(candidates, key=lambda point: ((point[0] - preferred[0]) ** 2
                                                     + (point[1] - preferred[1]) ** 2, point))

    @staticmethod
    def _free(position: Point, extent: Point, obstacles: tuple[Rectangle, ...], gap: float) -> bool:
        x, y = position
        width, height = extent
        return not any(x < ox + ow + gap and x + width > ox - gap
                       and y < oy + oh + gap and y + height > oy - gap
                       for ox, oy, ow, oh in obstacles)

    @staticmethod
    def _covered_area(position: Point, extent: Point, obstacles: tuple[Rectangle, ...]) -> float:
        """Area of the obstacle union inside the preview; overlaps count once."""
        x, y = position
        width, height = extent
        clipped = [(max(x, ox), max(y, oy), min(x + width, ox + ow), min(y + height, oy + oh))
                   for ox, oy, ow, oh in obstacles
                   if x < ox + ow and x + width > ox and y < oy + oh and y + height > oy]
        boundaries = sorted({value for left, _top, right, _bottom in clipped for value in (left, right)})
        area = 0.0
        for left, right in zip(boundaries, boundaries[1:]):
            intervals = sorted((top, bottom) for x0, top, x1, bottom in clipped if x0 < right and x1 > left)
            covered, end = 0.0, float("-inf")
            for top, bottom in intervals:
                covered += max(0.0, bottom - max(top, end))
                end = max(end, bottom)
            area += (right - left) * covered
        return area

    def _thumbnail_fallback(self, pointer: Point, extent: Point, viewport: Point,
                            obstacles: tuple[Rectangle, ...], preferred: Point, unit: float) -> Point:
        candidates = self._nearby_positions(pointer, extent, viewport, obstacles, preferred, unit, obstacle_gap=0.0)
        if candidates:
            # When all nearby space is occupied, sacrifice the least target
            # area. Equal coverage keeps the ordinary pointer-relative anchor.
            return min(candidates, key=lambda point: (self._covered_area(point, extent, obstacles),
                (point[0] - preferred[0]) ** 2 + (point[1] - preferred[1]) ** 2))
        # A tiny viewport may not fit even the thumbnail beside the pointer.
        # Preserve its size and clip the least part; never cover the drop point.
        px, py = pointer
        width, height = extent
        gap = min(4.0 * unit, max(viewport) / 8.0)
        x = max(0.0, min(px - width / 2, viewport[0] - width))
        y = max(0.0, min(py - height / 2, viewport[1] - height))
        clipped = ((px + gap, y), (px - gap - width, y), (x, py + gap), (x, py - gap - height))

        def score(point: Point) -> tuple[float, float, float]:
            visible_width = max(0.0, min(viewport[0], point[0] + width) - max(0.0, point[0]))
            visible_height = max(0.0, min(viewport[1], point[1] + height) - max(0.0, point[1]))
            return (-visible_width * visible_height, self._covered_area(point, extent, obstacles),
                    (point[0] - preferred[0]) ** 2 + (point[1] - preferred[1]) ** 2)

        return min(clipped, key=score)

    def resolve_preview(self, pointer: Point, full_extent: Point, compact_extent: Point,
                        thumbnail_extent: Point, viewport: Point, obstacles: tuple[Rectangle, ...],
                        *, now: float = 0.0, unit: float = 1.0, compact_only: bool = False) -> Point:
        """Choose a visible preview near the real pointer without moving input.

        Degrade immediately when space disappears. Restore a larger preview only
        after it has remained available for 0.2 seconds, including while moving.
        A full preview in ordinary free space uses the legacy anchor unchanged.
        ``compact_only`` keeps reference feedback small even in free space.
        """
        previous_mode = 2 if self.thumbnail_only else 1 if self.compact else 0
        preferred = self.resolve(pointer, full_extent, viewport, now=now, unit=unit)
        blockers = tuple(rect for rect in obstacles if rect[2] > 0 and rect[3] > 0)

        def anchor(extent: Point) -> Point:
            return (pointer[0] + 20.0 * unit if self.horizontal > 0 else pointer[0] - 20.0 * unit - extent[0],
                    pointer[1] + 20.0 * unit if self.vertical > 0 else pointer[1] - 20.0 * unit - extent[1])

        def free_position(extent: Point, preference: Point) -> Point | None:
            return next((position for position in self._nearby_positions(
                pointer, extent, viewport, blockers, preference, unit)
                         if self._free(position, extent, blockers, 4.0 * unit)), None)

        full = free_position(full_extent, preferred)
        compact = free_position(compact_extent, anchor(compact_extent))
        self._full_available_since = (None if full is None else now if self._full_available_since is None
                                       or now < self._full_available_since else self._full_available_since)
        self._compact_available_since = (None if compact is None else now if self._compact_available_since is None
                                          or now < self._compact_available_since else self._compact_available_since)

        def stable(since: float | None) -> bool:
            return since is not None and now - since >= self.RESTORE_SECONDS - 1e-9

        if not compact_only and full is not None and (previous_mode == 0 or stable(self._full_available_since)):
            position, extent, mode = full, full_extent, 0
        elif compact is not None and (previous_mode <= 1 or stable(self._compact_available_since)):
            position, extent, mode = compact, compact_extent, 1
        else:
            thumb_anchor = anchor(thumbnail_extent)
            position = free_position(thumbnail_extent, thumb_anchor)
            if position is None:
                position = self._thumbnail_fallback(pointer, thumbnail_extent, viewport, blockers, thumb_anchor, unit)
            extent, mode = thumbnail_extent, 2
        self.position, self.extent = position, extent
        self.compact, self.thumbnail_only, self.visible = mode > 0, mode == 2, True
        if mode:
            self.opacity = 1.0
        if position[0] + extent[0] < pointer[0]:
            self.horizontal = -1
        elif position[0] > pointer[0]:
            self.horizontal = 1
        if position[1] + extent[1] < pointer[1]:
            self.vertical = -1
        elif position[1] > pointer[1]:
            self.vertical = 1
        return self.position

    @staticmethod
    def _side(pointer: float, length: float, viewport: float, current: int,
              initial: bool, margin: float, gap: float, hysteresis: float) -> int:
        positive = viewport - margin - pointer - gap
        negative = pointer - margin - gap
        if initial:
            if positive >= length:
                return 1
            if negative >= length:
                return -1
            return 1 if positive >= negative else -1
        available, opposite = (positive, negative) if current > 0 else (negative, positive)
        # Retain the chosen side after leaving an edge. In a cramped viewport,
        # require a useful gain before switching so 1px motion cannot chatter.
        if available < length and opposite >= length and opposite - available >= hysteresis:
            return -current
        return current

    def resolve(self, position: tuple[float, float], extent: tuple[float, float],
                viewport: tuple[float, float], *, now: float = 0.0,
                unit: float = 1.0) -> tuple[float, float]:
        margin, gap, hysteresis = 8.0 * unit, 20.0 * unit, 24.0 * unit
        px, py = position
        width, height = extent
        previous = (self.horizontal, self.vertical)
        self.horizontal = self._side(px, width, viewport[0], self.horizontal,
                                     not self._initialized, margin, gap, hysteresis)
        self.vertical = self._side(py, height, viewport[1], self.vertical,
                                   not self._initialized, margin, gap, hysteresis)
        if self._initialized and previous != (self.horizontal, self.vertical):
            self._changed_at = now
        self._initialized = True

        anchor_x = px + gap if self.horizontal > 0 else px - gap - width
        anchor_y = py + gap if self.vertical > 0 else py - gap - height
        max_x, max_y = max(margin, viewport[0] - margin - width), max(margin, viewport[1] - margin - height)
        x, y = min(max(anchor_x, margin), max_x), min(max(anchor_y, margin), max_y)
        if x <= px <= x + width and y <= py <= y + height:
            # If neither axis can fit beside the pointer, allow clipping on
            # the cheaper axis. Keeping the drop point clear takes precedence
            # over forcing an oversized preview entirely into a tiny viewport.
            if self._clip_axis is None:
                overflow_x = max(margin - anchor_x, anchor_x - max_x, 0.0) * height
                overflow_y = max(margin - anchor_y, anchor_y - max_y, 0.0) * width
                self._clip_axis = 0 if overflow_x <= overflow_y else 1
            if self._clip_axis == 0:
                x = anchor_x
            else:
                y = anchor_y
        self.position, self.extent = (x, y), extent
        progress = min(1.0, max(0.0, (now - self._changed_at) / self.TRANSITION_SECONDS))
        # A short fade at the destination avoids interpolating across the
        # pointer. Normal motion always uses the current pointer immediately.
        self.opacity = 0.25 + 0.75 * (1.0 - (1.0 - progress) ** 2) if self._changed_at >= 0.0 else 1.0
        return self.position

    def overlaps(self, obstacles: tuple) -> bool:
        x, y = self.position
        width, height = self.extent
        return any(x < ox + ow and x + width > ox and y < oy + oh and y + height > oy
                   for ox, oy, ow, oh in obstacles if ow > 0 and oh > 0)

    def fit_unobscured(self, pointer: tuple[float, float], viewport: tuple[float, float],
                       obstacles: tuple, *, unit: float = 1.0) -> tuple[float, float] | None:
        """Place a compact hint in free space, or omit it when none exists.

        Only this decorative preview moves. The pointer and native drop targets
        retain their real geometry. No thumbnail or text is scaled down to fit.
        """
        width, height = self.extent
        margin, gap = 8 * unit, 4 * unit
        max_x, max_y = viewport[0] - margin - width, viewport[1] - margin - height
        self.visible = False
        if max_x < margin or max_y < margin:
            return None
        clamp_x = lambda x: min(max(x, margin), max_x)
        clamp_y = lambda y: min(max(y, margin), max_y)
        px, py = self.position
        xs, ys = {clamp_x(px), margin, max_x}, {clamp_y(py), margin, max_y}
        blockers = tuple(rect for rect in obstacles if rect[2] > 0 and rect[3] > 0)
        for x, y, w, h in blockers:
            xs.update((clamp_x(x - width - gap), clamp_x(x + w + gap)))
            ys.update((clamp_y(y - height - gap), clamp_y(y + h + gap)))
        candidates = []
        for x in sorted(xs):
            for y in sorted(ys):
                if x - gap <= pointer[0] <= x + width + gap and y - gap <= pointer[1] <= y + height + gap:
                    continue
                if any(x < ox + ow + gap and x + width > ox - gap
                       and y < oy + oh + gap and y + height > oy - gap for ox, oy, ow, oh in blockers):
                    continue
                candidates.append((x, y))
        if not candidates:
            return None
        self.position = min(candidates, key=lambda point: (point[0] - px) ** 2 + (point[1] - py) ** 2)
        self.visible = True
        return self.position
