"""Pure placement and bounded wrapping for the transient commentary bubble."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .window_bounds import ViewportSafeRect

Rect = tuple[float, float, float, float]
Point = tuple[float, float]


def training_bubble_widths(available: float, nominal: float, unit: float) -> tuple[float, ...]:
    """Try narrower teaching cards without reducing text or control sizes."""
    limit = available - 16 * unit
    return tuple(dict.fromkeys(min(width, limit) for width in
                 (nominal, 300 * unit, 260 * unit, 220 * unit)
                 if min(width, limit) >= 210 * unit))


def overlaps(a: Rect, b: Rect, gap: float = 0.0) -> bool:
    return (a[0] < b[0] + b[2] + gap and a[0] + a[2] + gap > b[0]
            and a[1] < b[1] + b[3] + gap and a[1] + a[3] + gap > b[1])


def fits(rect: Rect, safe: ViewportSafeRect) -> bool:
    return (rect[2] > 0 and rect[3] > 0 and safe.x_min <= rect[0]
            and safe.y_min <= rect[1] and rect[0] + rect[2] <= safe.x_max
            and rect[1] + rect[3] <= safe.y_max)


def entry_position(safe: ViewportSafeRect, island: Rect | None,
                   side: float | Point, gap: float, obstacles: Sequence[Rect] = (),
                   *, preferred: Point | None = None) -> Rect | None:
    width, height = side if isinstance(side, tuple) else (side, side)
    candidates = (preferred,) if preferred is not None else ()
    if island:
        x, y, w, h = island
        candidates += ((x + w + gap, y), (x - width - gap, y),
                       (x + w - width, y + h + gap))
    else:
        candidates += ((safe.x_max - width - gap, safe.y_min + gap),)
    candidates += ((safe.x_min + gap, safe.y_min + gap),)
    # The last result can become read while its commentary is still speaking.
    # Without an island both top corners may be occupied by permanent controls;
    # try the upper free rows instead of hiding the whole completed sentence.
    upper_limit = safe.y_min + (safe.y_max - safe.y_min) * .5
    rows = sorted({value[1] + value[3] + gap for value in obstacles if value
                   and safe.y_min <= value[1] + value[3] + gap < upper_limit})
    candidates += tuple((x, y) for y in rows
                        for x in (safe.x_max - width - gap, safe.x_min + gap))
    for x, y in candidates:
        rect = (x, y, width, height)
        if fits(rect, safe) and not any(overlaps(rect, value, gap * .25) for value in obstacles if value):
            return rect
    return None


def bubble_position(safe: ViewportSafeRect, entry: Rect | None, size: Point,
                    gap: float, obstacles: Sequence[Rect] = (),
                    preferred: Point | None = None) -> Rect | None:
    """Keep a spoken line stable; never reserve or dock at the viewport bottom."""
    w, h = size
    if entry is None or w <= 0 or h <= 0 or w > safe.x_max-safe.x_min or h > safe.y_max-safe.y_min:
        return None
    ex, ey, ew, eh = entry
    blockers = tuple(value for value in obstacles if value) + (entry,)
    candidates: list[Point] = []
    if preferred is not None:
        rect = (*preferred, w, h)
        if fits(rect, safe) and not any(overlaps(rect, value, gap * .25) for value in blockers):
            return rect
    candidates.extend(((ex + ew - w, ey + eh + gap), (ex, ey + eh + gap),
                       (ex + ew + gap, ey), (ex - w - gap, ey)))
    # An alignment bar can start below the entry yet cross the bubble's body.
    # Search obstacle boundaries, including stacked bars, instead of checking
    # only obstacles intersecting the entry row. These are cached UI rectangles,
    # never scene objects. Prefer upper free space and keep a valid prior position.
    origins = (ex + ew - w, ex, safe.x_min, safe.x_max - w,
               *(value[0] - w - gap for value in blockers),
               *(value[0] + value[2] + gap for value in blockers))
    columns = tuple(dict.fromkeys(max(safe.x_min, min(x, safe.x_max-w)) for x in origins))
    rows = sorted({ey + eh + gap, safe.y_min,
                   *(value[1] + value[3] + gap for value in blockers)})
    candidates.extend((x, y) for y in rows for x in columns)
    for x, y in candidates:
        rect = (x, y, w, h)
        if fits(rect, safe) and not any(overlaps(rect, value, gap * .25) for value in blockers):
            return rect
    return None


def wrap_lines(text: str, width: float, measure: Callable[[str], float],
               *, limit: int = 3) -> tuple[tuple[str, ...], bool]:
    """Wrap CJK and Latin with the actual selected face; bound very long input."""
    text = " ".join(str(text or "").split())[:600]
    if not text or width <= 0:
        return (), bool(text)
    lines, rest = [], text
    while rest and len(lines) < limit:
        if measure(rest) <= width:
            lines.append(rest)
            rest = ""
            break
        lo, hi = 1, len(rest)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if measure(rest[:mid]) <= width:
                lo = mid
            else:
                hi = mid - 1
        count = max(1, lo)
        if len(lines) < limit - 1:
            space = rest.rfind(" ", 0, count + 1)
            if space > count // 2:
                count = space
        lines.append(rest[:count].rstrip())
        rest = rest[count:].lstrip()
    if rest and lines:
        last = lines[-1]
        while last and measure(last + "…") > width:
            last = last[:-1]
        lines[-1] = last + "…"
    return tuple(lines), bool(rest)
