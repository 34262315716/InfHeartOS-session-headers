"""Pure placement for card guidance, keeping raised cards and panels unobscured."""
from __future__ import annotations


def overlaps(a, b):
    return bool(a and b and a[0] < b[0] + b[2] and a[0] + a[2] > b[0]
                and a[1] < b[1] + b[3] and a[1] + a[3] > b[1])


def rect_envelope(rects):
    """Return the complete occupied envelope, including lifted card extents."""
    rects = tuple(rect for rect in rects if rect and rect[2] > 0 and rect[3] > 0)
    if not rects:
        return None
    left, top = min(rect[0] for rect in rects), min(rect[1] for rect in rects)
    right, bottom = max(rect[0] + rect[2] for rect in rects), max(rect[1] + rect[3] for rect in rects)
    return left, top, right - left, bottom - top


def context_content_bounds(safe, footer, *, unit=1.):
    """Reserve the stable control bar before the hand or task layout is built."""
    x0, y0, x1, y1 = map(float, safe)
    return x0, y0, x1, max(y0, min(y1, footer[1] - 8 * unit)) if footer else y1


def card_ui_envelope(owner, context_ui=None):
    """Shared anchor for feedback and results above the entire card interface."""
    context_ui = context_ui or getattr(owner, "_context_ui", None)
    layout = getattr(owner, "_layout", None)
    return rect_envelope((getattr(owner, "hand_rect", None),
                          getattr(owner, "confirmation_rect", None),
                          getattr(owner, "task_bar_rect", None),
                          *getattr(layout, "expanded_cards", ()),
                          *getattr(context_ui, "rects", ())))


def context_control_layout(footer, *, unit=1., result_count=0, library_label_width=54.):
    """Keep pool, result access, collapse and hide reachable in a single footer row."""
    if footer is None:
        return {}, False
    x, y, width, height = footer
    gap = 3 * unit
    compact = width < 340 * unit
    pool_w = 34 * unit if compact else min(104 * unit, max(54 * unit, library_label_width))
    count_label = str(result_count) if result_count < 100 else "99+"
    result_w = ((30 if compact else 52 + 9 * len(count_label)) * unit) if result_count else 0.
    collapse_w = hide_w = 28 * unit
    gaps = 7 if result_count else 6
    tab_w = max(1., (width - pool_w - collapse_w - hide_w - result_w - gaps * gap) / 2)
    sizes = (("deck", tab_w), ("context", tab_w), ("library", pool_w))
    if result_count:
        sizes += (("results", result_w),)
    # Collapse keeps the footer; hide turns the whole card surface off.
    sizes += (("collapse", collapse_w), ("hide", hide_w))
    rects, left = {}, x + gap
    for key, item_width in sizes:
        rects[key] = (left, y + gap, item_width, max(1., height - 2 * gap))
        left += item_width + gap
    return rects, compact


def feedback_rect(safe, *, anchor=None, obstacles=(), unit=1., width=420., height=66.):
    """Prefer directly above the whole hand, then search genuine free space.

    Return None when no safe space exists; never cover an input control merely
    to keep a transient notice on screen. The caller can retain it until space
    becomes available.
    """
    x0, y0, x1, y1 = map(float, safe)
    margin, gap = 10 * unit, 10 * unit
    width = min(width * unit, x1 - x0 - 2 * margin)
    height *= unit
    if width < 100 * unit or y1 - y0 < height + 2 * margin:
        return None
    blockers = tuple(rect for rect in obstacles if rect and rect[2] > 0 and rect[3] > 0)
    center = anchor[0] + anchor[2] / 2 if anchor else (x0 + x1) / 2
    preferred_x = min(max(center - width / 2, x0 + margin), x1 - margin - width)
    preferred_y = (anchor[1] - gap - height) if anchor else y1 - margin - height
    ys = [preferred_y, y0 + margin, y1 - margin - height]
    xs = [preferred_x, x0 + margin, x1 - margin - width]
    for rect in blockers:
        ys.extend((rect[1] - gap - height, rect[1] + rect[3] + gap))
        xs.extend((rect[0] - gap - width, rect[0] + rect[2] + gap))
    candidates = []
    for y in dict.fromkeys(ys):
        for x in dict.fromkeys(xs):
            rect = (x, y, width, height)
            if x < x0 + margin or y < y0 + margin or x + width > x1 - margin or y + height > y1 - margin:
                continue
            if any(overlaps(rect, obstacle) for obstacle in blockers):
                continue
            candidates.append(rect)
    return min(candidates, key=lambda rect: abs(rect[1] - preferred_y) * 2 + abs(rect[0] - preferred_x)) if candidates else None


def context_panel_layout(safe: tuple[float, float, float, float], *,
                         anchor: tuple[float, float, float, float] | None = None,
                         unit: float = 1., rows: int = 0, destinations: bool = False,
                         min_tile_width: float = 0., scrollable: bool = False) -> tuple:
    """A fixed bottom control bar with content opening upward.

    ``anchor`` is an independent obstacle (for example the role bar), never
    the hand whose layout is derived from this footer. Moving an unrelated
    role bar does not recenter this footer or move it away from the bottom.
    Expanded content independently clears that obstacle above the footer;
    callers must draw the two rectangles as separate native windows so the
    intervening space remains available to the role bar and viewport.
    """
    x0, y0, x1, y1 = map(float, safe)
    pad, gap, header_h = 10 * unit, 8 * unit, 36 * unit
    width = min(580 * unit, x1 - x0 - 2 * pad)
    if width < 190 * unit or y1 - y0 < header_h + 2 * pad:
        return None, None, ()
    x = (x0 + x1 - width) / 2
    bottom = y1 - pad
    baseline = (x, bottom - header_h, width, header_h)
    if overlaps(baseline, anchor):
        if anchor[1] - gap - header_h < y0 + pad:
            return None, None, ()
        bottom = anchor[1] - gap
    columns = min(4 if destinations else 3, max(1, int(width // (120 * unit))))
    if min_tile_width > 0:
        columns = min(columns, max(1, int((width + gap) // (min_tile_width + gap))))
    count = min(max(0, int(rows)), 4 if destinations else 6)
    row_count = (count + columns - 1) // columns
    row_h = (50 if destinations else 66) * unit
    header_y = bottom - header_h
    panel_bottom = header_y - gap
    # Leave room for full rows at the original text/control scale. If the
    # independent hero bar covers content (but not the footer), open above it.
    capacity_rows = max(0, int((panel_bottom - y0 - pad - 34 * unit) // (row_h + gap)))
    visible_rows = min(row_count, capacity_rows)
    full_height = row_count * (row_h + gap) + (34 * unit if count else 0.)
    requested_h = (min(full_height, max(0., panel_bottom - y0 - pad)) if scrollable
                   else visible_rows * (row_h + gap) + (34 * unit if visible_rows else 0.))
    if row_count and overlaps((x, panel_bottom - requested_h, width, requested_h), anchor):
        panel_bottom = anchor[1] - gap
    capacity_rows = max(0, int((panel_bottom - y0 - pad - 34 * unit) // (row_h + gap)))
    visible_rows = min(row_count, capacity_rows)
    if not scrollable:
        count = min(count, visible_rows * columns)
    panel_h = (min(full_height, max(0., panel_bottom - y0 - pad)) if scrollable
               else visible_rows * (row_h + gap) + (34 * unit if count and visible_rows else 0.))
    header = (x, header_y, width, header_h)
    panel = (x, panel_bottom - panel_h, width, panel_h) if count and panel_h > 31 * unit else None
    tiles = ()
    if panel:
        scrollbar = 12 * unit if scrollable and panel_h < full_height else 0.
        tile_w = (width - scrollbar - gap * (columns - 1)) / columns
        tiles = tuple((x + (i % columns) * (tile_w + gap), panel[1] + 30 * unit + (i // columns) * (row_h + gap),
                       tile_w, row_h) for i in range(count))
    return header, panel, tiles


def asset_context_panel_layout(safe: tuple[float, float, float, float], *,
                               obstacles: tuple[tuple[float, float, float, float], ...] = (),
                               unit: float = 1.0, rows: int = 6) -> tuple:
    """Fit the whole asset/card surface in actual free space between drag docks.

    Splitting the safe rectangle keeps existing windows authoritative. A narrow
    host may expose fewer cards, but its collection tile remains the last fully
    visible cell and no background target leaks through a toolbox window.
    """
    regions = (tuple(map(float, safe)),)
    gap = 10 * unit
    for x, y, width, height in obstacles:
        left, top, right, bottom = x - gap, y - gap, x + width + gap, y + height + gap
        remaining = []
        for x0, y0, x1, y1 in regions:
            if right <= x0 or left >= x1 or bottom <= y0 or top >= y1:
                remaining.append((x0, y0, x1, y1))
                continue
            remaining.extend((
                (x0, y0, min(x1, left), y1), (max(x0, right), y0, x1, y1),
                (x0, y0, x1, min(y1, top)), (x0, max(y0, bottom), x1, y1),
            ))
        regions = tuple(region for region in remaining if region[2] - region[0] >= 210 * unit
                        and region[3] - region[1] >= 160 * unit)
    candidates = []
    for region in regions:
        geometry = context_panel_layout(region, unit=unit, rows=rows)
        if geometry[2]:
            envelope = rect_envelope(geometry[:2])
            candidates.append((len(geometry[2]), envelope[2], -envelope[1], geometry))
    return max(candidates, key=lambda entry: entry[:3])[3] if candidates else (None, None, ())
