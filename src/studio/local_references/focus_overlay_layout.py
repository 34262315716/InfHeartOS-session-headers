"""Bounded focus-cluster geometry independent of Blender and ImGui."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil


Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class ClusterPage:
    rect: Rect
    rows: tuple[Rect, ...]
    previous: Rect | None
    next: Rect | None
    page: int
    page_count: int
    offset: int


@dataclass(frozen=True)
class FocusBubble:
    ids: tuple[str, ...]
    point: tuple[float, float]
    rect: Rect


def bubble_layout(entries: tuple[tuple[tuple[str, ...], tuple[float, float], float], ...],
                  display_size: tuple[float, float], unit: float, *,
                  obstacles: tuple[Rect, ...] = ()) -> tuple[FocusBubble, ...]:
    """Stable near-anchor labels; crowded labels merge into an accessible cluster."""
    width, height = display_size
    margin, gap, line = 6 * unit, 5 * unit, 32 * unit
    result: list[FocusBubble] = []
    # A spatial index keeps dense labels bounded by nearby occupied cells.
    cells: dict[tuple[int, int], set[int]] = {}
    cell_size = 64 * unit
    def covered(rect: Rect) -> tuple[tuple[int, int], ...]:
        return tuple((x, y) for x in range(int(rect[0] // cell_size), int(rect[2] // cell_size) + 1)
                     for y in range(int(rect[1] // cell_size), int(rect[3] // cell_size) + 1))
    for ids, point, requested_width in entries:
        bubble_width = min(max(58 * unit, requested_width), max(unit, width - 2 * margin))
        bubble_height = min(line, max(unit, height - 2 * margin))
        candidate = None
        collisions: set[int] = set()
        offsets = ((12 * unit, -line - 8 * unit), (-bubble_width - 12 * unit, -line - 8 * unit),
                   (12 * unit, 8 * unit), (-bubble_width - 12 * unit, 8 * unit),
                   (12 * unit, -2 * line - 14 * unit), (12 * unit, line + 14 * unit))
        for obstacle in obstacles:
            offsets += ((obstacle[2] + gap - point[0], -line - 8 * unit),
                        (obstacle[0] - gap - bubble_width - point[0], -line - 8 * unit),
                        (12 * unit, obstacle[1] - gap - bubble_height - point[1]),
                        (12 * unit, obstacle[3] + gap - point[1]))
        for dx, dy in offsets:
            left = min(max(margin, point[0] + dx), max(margin, width - margin - bubble_width))
            top = min(max(margin, point[1] + dy), max(margin, height - margin - bubble_height))
            rect = (left, top, left + bubble_width, top + bubble_height)
            padded = (rect[0] - gap, rect[1] - gap, rect[2] + gap, rect[3] + gap)
            if any(overlaps(padded, obstacle) for obstacle in obstacles):
                continue
            neighbors = set().union(*(cells.get(cell, set()) for cell in covered(padded)))
            blocked = {index for index in neighbors if not (
                result[index].rect[2] <= padded[0] or result[index].rect[0] >= padded[2]
                or result[index].rect[3] <= padded[1] or result[index].rect[1] >= padded[3])}
            if not blocked:
                candidate = rect
                break
            collisions.update(blocked)
        if candidate is None and collisions:
            index = min(collisions, key=lambda idx: (result[idx].point[0] - point[0]) ** 2
                        + (result[idx].point[1] - point[1]) ** 2)
            old = result[index]
            result[index] = FocusBubble(old.ids + ids, old.point, old.rect)
        elif candidate is not None:
            index = len(result)
            result.append(FocusBubble(ids, point, candidate))
            for cell in covered(candidate):
                cells.setdefault(cell, set()).add(index)
    return tuple(result)


def cluster_page(point: tuple[float, float], total: int, page: int,
                 display_size: tuple[float, float], unit: float, *,
                 obstacles: tuple[Rect, ...] = ()) -> ClusterPage:
    width, height = display_size
    margin, row_height, gap = 8 * unit, 30 * unit, 6 * unit
    panel_width = min(238 * unit, max(1., width - 2 * margin))
    page_size = min(6, max(1, int((height - 2 * margin - 42 * unit - 2 * gap) / row_height)))
    page_count = max(1, ceil(total / page_size))
    page = min(max(0, page), page_count - 1)
    count = min(page_size, max(0, total - page * page_size))
    panel_height = min(height - 2 * margin, 2 * gap + count * row_height + (34 * unit if page_count > 1 else 0.))
    left = min(max(margin, point[0] + 18 * unit), max(margin, width - margin - panel_width))
    desired_top = point[1] + 18 * unit
    if desired_top + panel_height > height - margin:
        desired_top = point[1] - 18 * unit - panel_height
    top = min(max(margin, desired_top), max(margin, height - margin - panel_height))
    positions = [(left, top), (point[0] - 18 * unit - panel_width, top),
                 (left, point[1] - 18 * unit - panel_height)]
    for obstacle in obstacles:
        positions.extend(((obstacle[0] - gap - panel_width, top), (obstacle[2] + gap, top),
                          (left, obstacle[1] - gap - panel_height), (left, obstacle[3] + gap)))
    for candidate_left, candidate_top in positions:
        candidate_left = min(max(margin, candidate_left), max(margin, width - margin - panel_width))
        candidate_top = min(max(margin, candidate_top), max(margin, height - margin - panel_height))
        candidate = (candidate_left, candidate_top, candidate_left + panel_width, candidate_top + panel_height)
        if not any(overlaps(candidate, obstacle) for obstacle in obstacles):
            left, top = candidate_left, candidate_top
            break
    rows = tuple((left + gap, top + gap + index * row_height,
                  left + panel_width - gap, top + gap + (index + 1) * row_height) for index in range(count))
    nav_top = top + gap + count * row_height
    half = (panel_width - 3 * gap) * .5
    previous = (left + gap, nav_top, left + gap + half, nav_top + 30 * unit) if page > 0 else None
    next_rect = (left + 2 * gap + half, nav_top, left + panel_width - gap,
                 nav_top + 30 * unit) if page + 1 < page_count else None
    return ClusterPage((left, top, left + panel_width, top + panel_height), rows,
                       previous, next_rect, page, page_count, page * page_size)


def inside(position: tuple[float, float], rect: Rect) -> bool:
    return rect[0] <= position[0] <= rect[2] and rect[1] <= position[1] <= rect[3]


def overlaps(first: Rect, second: Rect) -> bool:
    return not (first[2] <= second[0] or first[0] >= second[2]
                or first[3] <= second[1] or first[1] >= second[3])
