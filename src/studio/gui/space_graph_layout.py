"""Pure creative-space filtering and graph geometry; no Blender or GUI state."""
from __future__ import annotations

import math


NODE_SIZE = (190.0, 144.0)
MIN_ZOOM, MAX_ZOOM = .35, 1.8


def filter_space_cards(cards, query="", group_id="", media_kind=""):
    query = str(query).strip().casefold()
    return tuple(card for card in cards
                 if (not query or query in card.name.casefold())
                 and (not group_id or (getattr(card, "group_id", "") or "__ungrouped__") == group_id)
                 and (not media_kind or dict(getattr(card, "media_counts", ())).get(media_kind, 0) > 0))


def graph_positions(cards):
    """Respect saved positions, including intentional overlap, under filtering."""
    result = {}
    for index, card in enumerate(cards):
        raw = getattr(card, "position", None)
        try:
            point = (float(raw[0]), float(raw[1]))
            if not all(math.isfinite(value) for value in point):
                raise ValueError
        except (TypeError, ValueError, IndexError):
            point = ((index % 4) * 240.0, (index // 4) * 196.0)
        result[card.id] = point
    return result


def screen_rect(position, origin, pan, zoom, unit=1.0):
    scale = max(.0001, zoom * unit)
    return (origin[0] + pan[0] + position[0] * scale,
            origin[1] + pan[1] + position[1] * scale,
            NODE_SIZE[0] * scale, NODE_SIZE[1] * scale)


def zoom_at(zoom, pan, origin, pointer, wheel, unit=1.0):
    """Zoom around the pointer, keeping the world point beneath it fixed."""
    updated = min(MAX_ZOOM, max(MIN_ZOOM, zoom * (1.15 ** wheel)))
    ratio = updated / max(zoom, .0001)
    point = (pointer[0] - origin[0], pointer[1] - origin[1])
    return updated, (point[0] - (point[0] - pan[0]) * ratio,
                     point[1] - (point[1] - pan[1]) * ratio)


def fit_graph(positions, size, unit=1.0):
    if not positions:
        return 1.0, (24 * unit, 24 * unit)
    xs, ys = zip(*positions.values())
    width = max(xs) - min(xs) + NODE_SIZE[0]
    height = max(ys) - min(ys) + NODE_SIZE[1]
    zoom = min(1.0, max(MIN_ZOOM, min(max(1, size[0] - 48 * unit) / (width * unit),
                                     max(1, size[1] - 48 * unit) / (height * unit))))
    return zoom, ((size[0] - width * zoom * unit) * .5 - min(xs) * zoom * unit,
                  (size[1] - height * zoom * unit) * .5 - min(ys) * zoom * unit)


def relation_segment(source, target):
    """Connect facing horizontal edges, including a deterministic back edge."""
    sx, sy, sw, sh = source
    tx, ty, tw, th = target
    forward = tx + tw * .5 >= sx + sw * .5
    return ((sx + sw if forward else sx, sy + sh * .5),
            (tx if forward else tx + tw, ty + th * .5))


def point_segment_distance(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    denom = dx * dx + dy * dy
    t = min(1.0, max(0.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / denom)) if denom else 0
    return math.hypot(point[0] - start[0] - t * dx, point[1] - start[1] - t * dy)
