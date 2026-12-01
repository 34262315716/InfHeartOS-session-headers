"""Pure geometry and timing for the Agent's marks in the viewport.

The presenter (``component/agent_presence.py``) owns Blender access and ImGui
drawing; everything here is arithmetic on rectangles, points and clocks, so it
can be tested without Blender. Rectangles are ``(x, y, width, height)`` in the
host region's top-left coordinate space.
"""
from __future__ import annotations

from math import hypot, isfinite


Rect = tuple[float, float, float, float]
Point = tuple[float, float]
Color = tuple[float, float, float, float]

# One color per kind of agent action (see agent/visibility/actions.py).
# Status colors stay with the theme; these name what the Agent is doing.
ACTION_COLORS: dict[str, Color] = {
    "think": (.62, .66, .71, 1.), "see": (.31, .82, .77, 1.), "read": (.50, .70, 1., 1.),
    "edit": (.37, .83, .60, 1.), "gen": (.66, .55, 1., 1.), "control": (1., .54, .24, 1.),
    "point": (.17, .52, .89, 1.),
}


def action_color(token: str) -> Color:
    return ACTION_COLORS.get(token, ACTION_COLORS["think"])


def with_alpha(color: Color, alpha: float) -> Color:
    return (color[0], color[1], color[2], color[3] * max(0., min(1., alpha)))


def contains(rect: Rect, point: Point) -> bool:
    x, y, width, height = rect
    return x <= point[0] <= x + width and y <= point[1] <= y + height


def inset(rect: Rect, amount: float) -> Rect:
    x, y, width, height = rect
    amount = min(amount, width * .5, height * .5)
    return x + amount, y + amount, width - 2 * amount, height - 2 * amount


def mark_alpha(started_at: float, ended_at: float, now: float, *, linger: float,
               rise: float = .12, fade: float = .25, reduced: bool = False) -> float:
    """Ease in while a mark runs; after it ends, hold for ``linger`` minus the fade."""
    if not all(isfinite(value) for value in (started_at, ended_at, now)):
        return 0.
    if reduced:
        return 1. if not ended_at or now - ended_at <= linger else 0.
    alpha = min(1., max(0., (now - started_at) / rise)) if rise > 0 else 1.
    if ended_at:
        remaining = linger - (now - ended_at)
        alpha *= max(0., min(1., remaining / fade)) if fade > 0 else (1. if remaining > 0 else 0.)
    return alpha


def dwell_alpha(started_at: float, until: float, now: float, *, rise: float = .12, fade: float = .4,
                reduced: bool = False) -> float:
    """Ease in from the start; fade out over the last ``fade`` seconds before ``until`` (0 while running)."""
    if not all(isfinite(value) for value in (started_at, until, now)):
        return 0.
    if until and now >= until:
        return 0.
    if reduced:
        return 1.
    alpha = min(1., max(0., (now - started_at) / rise)) if rise > 0 else 1.
    if until and fade > 0:
        alpha *= max(0., min(1., (until - now) / fade))
    return alpha


def bounds(points: tuple[Point, ...], pad: float = 0.) -> Rect | None:
    """The rectangle around projected points; ``None`` when nothing is visible."""
    finite = [point for point in points if point is not None and all(isfinite(value) for value in point)]
    if not finite:
        return None
    xs, ys = zip(*finite)
    left, top, right, bottom = min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad
    return (left, top, right - left, bottom - top) if right > left and bottom > top else None


def clip(rect: Rect | None, safe: Rect) -> Rect | None:
    if rect is None:
        return None
    x, y, width, height = rect
    sx, sy, sw, sh = safe
    left, top = max(x, sx), max(y, sy)
    right, bottom = min(x + width, sx + sw), min(y + height, sy + sh)
    return (left, top, right - left, bottom - top) if right > left and bottom > top else None


def banner_rect(size: tuple[float, float], safe: Rect, below: Rect | None, gap: float) -> Rect:
    """A centered banner under the island (or at the top of the safe area)."""
    width, height = size
    sx, sy, sw, sh = safe
    width = min(width, sw)
    top = below[1] + below[3] + gap if below is not None else sy + gap
    top = max(sy, min(top, sy + sh - height))
    center = below[0] + below[2] * .5 if below is not None else sx + sw * .5
    left = max(sx, min(center - width * .5, sx + sw - width))
    return left, top, width, height


def overlap(first: Rect, second: Rect) -> float:
    """The area two rectangles share."""
    width = min(first[0] + first[2], second[0] + second[2]) - max(first[0], second[0])
    height = min(first[1] + first[3], second[1] + second[3]) - max(first[1], second[1])
    return width * height if width > 0 and height > 0 else 0.


def coach_rect(anchor: Rect | None, size: tuple[float, float], safe: Rect, gap: float) -> Rect:
    """A card beside its target and inside the safe area, never on top of the target when avoidable.

    Of the right, left, below and above placements, those covering the least of
    the target compete; the one whose edge is nearest the target wins (ties in
    that order), so clamping into the safe area never pushes the card away.
    Without a target the card sits top right.
    """
    sx, sy, sw, sh = safe
    width, height = min(size[0], sw), min(size[1], sh)

    def clamp(left: float, top: float) -> Rect:
        return (max(sx, min(left, sx + sw - width)), max(sy, min(top, sy + sh - height)), width, height)

    if anchor is None:
        return clamp(sx + sw - width - gap, sy + gap)
    ax, ay, aw, ah = anchor
    middle = (ax + aw * .5, ay + ah * .5)
    sides = (clamp(ax + aw + gap, middle[1] - height * .5), clamp(ax - gap - width, middle[1] - height * .5),
             clamp(middle[0] - width * .5, ay + ah + gap), clamp(middle[0] - width * .5, ay - gap - height))
    def distance(rect: Rect) -> float:
        dx = max(0., rect[0] - (ax + aw), ax - (rect[0] + rect[2]))
        dy = max(0., rect[1] - (ay + ah), ay - (rect[1] + rect[3]))
        return hypot(dx, dy)

    least = min(overlap(rect, anchor) for rect in sides)
    return min((rect for rect in sides if overlap(rect, anchor) == least), key=distance)


def coach_rect_clear_of(anchor: Rect | None, size: tuple[float, float], safe: Rect, gap: float,
                        bar: Rect | None) -> Rect:
    """``coach_rect`` that leaves ``bar`` (docked at the bottom) readable: the card goes above it when it fits."""
    card = coach_rect(anchor, size, safe, gap)
    if bar is None or not overlap(card, bar):
        return card
    room = bar[1] - gap * .5 - safe[1]
    if room < size[1]:
        return card
    return coach_rect(anchor, size, (safe[0], safe[1], safe[2], room), gap)


def keep_clear(point: Point, box: Rect, rects: tuple[Rect, ...], safe: Rect, gap: float) -> Point:
    """``point`` moved the least so that ``box`` around it (offset and size) covers none of ``rects``.

    The spots tried are the point itself and, for each rectangle, just above, below, left and right
    of it; ``box`` must stay inside ``safe``. Without such a spot the point stays where it is.
    """
    def fits(spot: Point) -> bool:
        left, top = spot[0] + box[0], spot[1] + box[1]
        inside = (left >= safe[0] and top >= safe[1] and left + box[2] <= safe[0] + safe[2]
                  and top + box[3] <= safe[1] + safe[3])
        return inside and not any(overlap((left, top, box[2], box[3]), rect) for rect in rects)

    if fits(point):
        return point
    spots = []
    for x, y, width, height in rects:
        spots += [(point[0], y - gap - box[1] - box[3]), (point[0], y + height + gap - box[1]),
                  (x - gap - box[0] - box[2], point[1]), (x + width + gap - box[0], point[1])]
    fitting = [spot for spot in spots if fits(spot)]
    if not fitting:
        return point
    return min(fitting, key=lambda spot: (spot[0] - point[0]) ** 2 + (spot[1] - point[1]) ** 2)


def cursor_shape(tip: Point, size: float) -> tuple[Point, ...]:
    """An arrow pointer with its tip at ``tip``; ``size`` is its height."""
    x, y = tip
    scale = size / 24.
    shape = ((0., 0.), (0., 18.), (5., 13.5), (8.5, 20.5), (11.5, 19.), (8., 12.), (14.5, 12.))
    return tuple((x + px * scale, y + py * scale) for px, py in shape)


def ripple(started_at: float, now: float, *, duration: float = .7,
           reduced: bool = False) -> tuple[tuple[float, float], ...]:
    """Two expanding rings after a click: (radius factor 0..1, alpha)."""
    elapsed = now - started_at
    if elapsed < 0 or elapsed > duration:
        return ()
    if reduced:
        return ((.55, .8),)
    rings = []
    for delay in (0., .18):
        local = (elapsed - delay) / max(.01, duration - delay)
        if 0. <= local <= 1.:
            rings.append((.25 + .75 * local, (1. - local) * .9))
    return tuple(rings)


def countdown_fraction(until: float, now: float, seconds: float) -> float:
    """1 at the start of a countdown, 0 when it ends."""
    if not until or seconds <= 0:
        return 0.
    return max(0., min(1., (until - now) / seconds))


def window_to_region(point: Point, frame: Rect, window_size: tuple[float, float],
                     region: Rect) -> Point | None:
    """Map a point in a window's desktop frame (top-left, points) into a region.

    ``window_size`` is Blender's window client size in pixels and ``region`` its
    rectangle in window pixels with a bottom-left origin, as bpy reports them.
    Aligning to the frame's bottom edge sidesteps the title bar (see the
    computer-use skill's Blender reference). Returns region top-left pixels.
    """
    fx, fy, fw, fh = frame
    width, height = window_size
    rx, ry, rw, rh = region
    if fw <= 0 or fh <= 0 or width <= 0 or height <= 0:
        return None
    ratio = width / fw
    px = (point[0]) * ratio
    py_from_bottom = (fh - point[1]) * ratio
    x, y = px - rx, (ry + rh) - py_from_bottom
    if not (-1 <= x <= rw + 1 and -1 <= y <= rh + 1):
        return None
    return x, y
