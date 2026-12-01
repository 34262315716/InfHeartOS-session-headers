"""Pure viewport geometry for the space entry, board portal and card picker."""
from __future__ import annotations


def _overlap(a, b):
    return (max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
            * max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])))


def _clamp(rect, safe):
    x, y, width, height = rect
    left, top, right, bottom = safe
    width, height = min(width, right - left), min(height, bottom - top)
    return (min(max(x, left), right - width), min(max(y, top), bottom - height), width, height)


def _choose(candidates, safe, obstacles, *, require_clear=False):
    best, score = None, float("inf")
    for candidate in candidates:
        rect = _clamp(candidate, safe)
        if rect[2] <= 0 or rect[3] <= 0:
            continue
        overlap = sum(_overlap(rect, blocker) for blocker in obstacles if blocker)
        if overlap == 0:
            return rect
        if overlap < score:
            best, score = rect, overlap
    return None if require_clear else best


def space_entry_rect(safe, map_rects=(), *, obstacles=(), unit=1.0):
    """Anchor navigation to the content's upper left, independent of minimaps."""
    left, top, right, bottom = safe
    if right <= left or bottom <= top:
        return None
    gap = 10 * unit
    inset_x, inset_y = min(gap, (right - left) * .25), min(gap, (bottom - top) * .25)
    inner = (left + inset_x, top + inset_y, right - inset_x, bottom - inset_y)
    left, top, right, bottom = inner
    width, height = min(280 * unit, right - left), min(54 * unit, bottom - top)
    blockers = tuple(rect for rect in (*map_rects, *obstacles) if rect)
    # Try clear positions along the top row before moving below an occupied
    # toolbar. Stable geometry and ordering avoid feedback from minimap motion.
    xs, ys = {left}, {top}
    for x, y, w, h in blockers:
        if left <= x + w + gap <= right - width:
            xs.add(x + w + gap)
        if left <= x - width - gap <= right - width:
            xs.add(x - width - gap)
        if top <= y + h + gap <= bottom - height:
            ys.add(y + h + gap)
    candidates = ((x, y, width, height) for y in sorted(ys) for x in sorted(xs))
    separated = tuple((x - gap, y - gap, w + 2 * gap, h + 2 * gap) for x, y, w, h in blockers)
    return _choose(candidates, inner, separated)


def portal_badge_rect(safe, anchor, *, obstacles=(), unit=1.0):
    """A portal gets its own target and never covers the existing drag handle."""
    if anchor is None:
        return None
    lo, hi = anchor
    gap, height = 10 * unit, 46 * unit
    width = min(248 * unit, safe[2] - safe[0])
    center = (lo[0] + hi[0]) * .5
    candidates = ((hi[0] + gap, (lo[1] + hi[1] - height) * .5, width, height),
                  (lo[0] - width - gap, (lo[1] + hi[1] - height) * .5, width, height),
                  (center - width * .5, hi[1] + gap, width, height),
                  (center - width * .5, lo[1] - height - gap, width, height))
    original = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
    return _choose(candidates, safe, (original, *obstacles), require_clear=True)


def space_popup_rect(safe, anchor, *, unit=1.0, expanded=False):
    left, top, right, bottom = safe
    if expanded:
        width, height = min(1020 * unit, right - left), min(700 * unit, bottom - top)
        if anchor:
            below = anchor[1] + anchor[3] + 10 * unit
            available = bottom - below
            if available >= min(320 * unit, height):
                return _clamp((anchor[0], below, width, min(height, available)), safe)
        return _clamp((left + (right - left - width) * .5,
                       top + (bottom - top - height) * .5, width, height), safe)
    width, height, gap = min(560 * unit, right - left), min(540 * unit, bottom - top), 10 * unit
    x, y = (anchor[0], anchor[1] - height - gap) if anchor else (left, top)
    if y < top and anchor:
        y = anchor[1] + anchor[3] + gap
    return _clamp((x, y, width, height), safe)


def space_card_grid(width, *, unit=1.0):
    gap = 12 * unit
    columns = 2 if width >= 420 * unit else 1
    return columns, max(1.0, (width - gap * (columns - 1)) / columns), 178 * unit, gap


def space_browser_geometry(width: float, height: float, selected: bool, *, unit: float = 1.0) -> tuple[float, float, float]:
    """Reserve wide inspectors before selection; narrow inspectors use a separate page."""
    details = 300 * unit if width >= 780 * unit else 0.0
    footer = 50 * unit if selected and not details else 0.0
    return max(1.0, width - details - (12 * unit if details else 0.0)), max(1.0, height - footer), details


def space_canvas_bands(height: float, *, unit: float = 1.0) -> tuple[float, float]:
    """Keep tool targets outside node hit areas, hiding optional bands on short viewports."""
    return 0.0, 56 * unit if height >= 70 * unit else 0.0


def space_filter_rows(width: float, *, relations: bool, unit: float = 1.0) -> tuple[tuple[tuple[str, float], ...], ...]:
    """Allocate complete ordered rows; search expands before filters become narrow."""
    width = max(1.0, width)
    gap = 10 * unit
    # Leave room for the default English labels as well as the dropdown arrow.
    minimum = 180 * unit
    filters = (("group", minimum), ("type", minimum))
    if relations:
        filters += (("relations", minimum),)
    filter_total = sum(size for _key, size in filters) + gap * len(filters)
    if width >= 180 * unit + filter_total:
        return ((("search", width - filter_total), *filters),)
    rows = [(('search', width),)]
    columns = min(len(filters), max(1, int((width + gap) / (minimum + gap))))
    for offset in range(0, len(filters), columns):
        items = filters[offset:offset + columns]
        item_width = max(1.0, (width - gap * (len(items) - 1)) / len(items))
        rows.append(tuple((key, item_width) for key, _size in items))
    return tuple(rows)


def space_overlay_bounds(scene: tuple[float, float, float, float],
                         viewport: tuple[float, float, float, float], *,
                         header_bottom: float | None = None, unit: float = 1.0) -> tuple[float, float, float, float]:
    """Let the map overlay business panels when the scene strip cannot contain it.

    Native editor chrome remains outside ``viewport``. Reserve the OS header
    when it leaves a usable map; a very short viewport uses its entire height
    and the map's own close/back controls remain available.
    """
    left, top, right, bottom = scene
    available_top = max(top, header_bottom) if header_bottom is not None else top
    needs_overlay = right - left < 600 * unit or bottom - available_top < 360 * unit
    if needs_overlay:
        left, top, right, bottom = viewport
        inset = min(8 * unit, max(0.0, right - left) * .02, max(0.0, bottom - top) * .02)
        left, top, right, bottom = left + inset, top + inset, right - inset, bottom - inset
    if header_bottom is not None:
        reserved = min(bottom, max(top, header_bottom))
        if not needs_overlay or bottom - reserved >= 360 * unit:
            top = reserved
    return left, top, right, bottom
