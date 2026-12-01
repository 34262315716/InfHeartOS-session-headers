"""Stable, bounded dock geometry for a frozen asset drag session."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class DropDock:
    rect: tuple[float, float, float, float]
    slots: tuple[tuple[float, float, float, float], ...]


@dataclass(frozen=True)
class DropZoneLayout:
    quick: DropDock | None = None
    tools: DropDock | None = None

    @property
    def rects(self):
        return tuple(dock.rect for dock in (self.quick, self.tools) if dock is not None)


def _intersects(a, b):
    return a[0] < b[0] + b[2] and a[0] + a[2] > b[0] and a[1] < b[1] + b[3] and a[1] + a[3] > b[1]


def drop_zone_layout(safe, quick_count, tool_count, *, role_rect=None, island_rect=None, unit=1.0):
    """Return bottom actions and right tools without covering the role toolbar.

    Narrow canvases wrap cards before reducing their height. On very short
    canvases cards become ordinary 40px rows; the label's font never shrinks.
    Geometry depends only on the canvas, toolbar and frozen option counts.
    """
    unit = max(float(unit), 1e-6)
    x0, y0, x1, y1 = map(float, safe)
    margin = 10 * unit
    x0, y0, x1, y1 = x0 + margin, y0 + margin, x1 - margin, y1 - margin
    width, height = x1 - x0, y1 - y0
    quick_count, tool_count = max(0, min(4, int(quick_count))), max(0, min(4, int(tool_count)))
    if width < 100 * unit or height < 70 * unit or not (quick_count or tool_count):
        return DropZoneLayout()
    gap, pad, header = 8 * unit, 10 * unit, 28 * unit
    min_card, max_card = 128 * unit, 158 * unit
    columns = max(1, int((width - pad * 2 + gap) // (min_card + gap)))
    if columns < 2 and width >= pad * 2 + 224 * unit + gap:
        columns = 2
    q_cols = min(max(1, quick_count), columns)
    q_rows = ceil(quick_count / q_cols) if quick_count else 0
    q_width = min(width, pad * 2 + q_cols * max_card + max(0, q_cols - 1) * gap)
    q_x = x0 + (width - q_width) * .5

    # A floating toolbar can be moved away from the bottom. Reserve above it
    # only when it intersects the dock's intended bottom band.
    bottom = y1
    q_preferred_h = pad * 2 + header + q_rows * 88 * unit + max(0, q_rows - 1) * gap if q_rows else 0
    if role_rect and q_rows:
        expanded = (role_rect[0] - gap, role_rect[1] - gap, role_rect[2] + gap * 2, role_rect[3] + gap * 2)
        candidate = (q_x, y1 - q_preferred_h, q_width, q_preferred_h)
        if _intersects(candidate, expanded):
            above = role_rect[1] - gap
            below = role_rect[1] + role_rect[3] + gap
            if above - y0 >= y1 - below:
                bottom = max(y0, min(y1, above))
            else:
                y0 = min(y1, max(y0, below))
    height = bottom - y0
    if height < 70 * unit:
        return DropZoneLayout()

    # Prefer the recognisable vertical right rail. A short canvas uses a
    # compact grid at the right edge above the bottom action dock.
    t_cols = 1
    t_rows = tool_count
    t_preferred_h = pad * 2 + header + t_rows * 88 * unit + max(0, t_rows - 1) * gap if t_rows else 0
    if q_preferred_h + t_preferred_h + gap > height and tool_count:
        t_cols = min(tool_count, columns)
        t_rows = ceil(tool_count / t_cols)
    rows = q_rows + t_rows
    non_card_height = (pad * 2 + header) * bool(q_rows) + (pad * 2 + header) * bool(t_rows)
    non_card_height += gap * (max(0, q_rows - 1) + max(0, t_rows - 1) + bool(q_rows and t_rows))
    card_h = min(88 * unit, (height - non_card_height) / max(rows, 1))
    if card_h < 40 * unit:
        # An impossibly small host must not create invisible drop targets.
        return DropZoneLayout()
    q_height = pad * 2 + header + q_rows * card_h + max(0, q_rows - 1) * gap if q_rows else 0
    q_y = bottom - q_height

    def dock(x, y, w, count, cols, slot_height=card_h):
        row_count = ceil(count / cols)
        h = pad * 2 + header + row_count * slot_height + max(0, row_count - 1) * gap
        slot_width = (w - pad * 2 - (cols - 1) * gap) / cols
        slots = tuple((x + pad + (i % cols) * (slot_width + gap),
                       y + pad + header + (i // cols) * (slot_height + gap),
                       slot_width, slot_height) for i in range(count))
        return DropDock((x, y, w, h), slots)

    quick = dock(q_x, q_y, q_width, quick_count, q_cols) if quick_count else None
    tool = None
    if tool_count:
        t_width = min(width, pad * 2 + t_cols * max_card + (t_cols - 1) * gap)
        t_height = pad * 2 + header + t_rows * card_h + max(0, t_rows - 1) * gap
        available_bottom = q_y - gap if quick else bottom
        t_y = y0 + max(0, available_bottom - y0 - t_height) * .5
        tool = dock(x1 - t_width, t_y, t_width, tool_count, t_cols)
        if island_rect and island_rect[2] > 0 and island_rect[3] > 0:
            expanded = (island_rect[0] - gap, island_rect[1] - gap,
                        island_rect[2] + gap * 2, island_rect[3] + gap * 2)
            if _intersects(tool.rect, expanded):
                # Preserve the bottom dock and role reservation. Only the tool
                # rail moves below the island; shorten or wrap its cards when
                # the central workbench column cannot fit the full-height rail.
                lower = (max(y0, expanded[1] + expanded[3]), available_bottom)
                upper = (y0, min(available_bottom, expanded[1]))
                if lower[1] - lower[0] >= t_height:
                    interval = lower
                elif upper[1] - upper[0] >= t_height:
                    interval = upper
                else:
                    interval = max((lower, upper), key=lambda span: span[1] - span[0])
                remaining = max(0, interval[1] - interval[0])
                tool_card_h = min(card_h, (remaining - pad * 2 - header - (t_rows - 1) * gap) / t_rows)
                if tool_card_h < 40 * unit:
                    # Compact text rows can drop their decorative icon and
                    # fit more columns without reducing text or target height.
                    compact_columns = max(columns, int((width - pad * 2 + gap) // (72 * unit + gap)))
                    t_cols = min(tool_count, compact_columns)
                    t_rows = ceil(tool_count / t_cols)
                    t_width = min(width, pad * 2 + t_cols * max_card + (t_cols - 1) * gap)
                    tool_card_h = min(card_h, (remaining - pad * 2 - header - (t_rows - 1) * gap) / t_rows)
                tool = (dock(x1 - t_width, interval[0], t_width, tool_count, t_cols, tool_card_h)
                        if tool_card_h >= 40 * unit else None)
                if tool is None and quick is not None:
                    # The quick dock may have consumed room which both groups
                    # need. Only after the independent rail fails, reflow both
                    # groups as text rows in one island-free vertical interval.
                    compact_columns = max(columns, int((width - pad * 2 + gap) // (72 * unit + gap)))
                    shared_q_cols = min(quick_count, compact_columns)
                    shared_t_cols = min(tool_count, compact_columns)
                    shared_q_rows = ceil(quick_count / shared_q_cols)
                    shared_t_rows = ceil(tool_count / shared_t_cols)
                    fixed_height = 2 * (pad * 2 + header) + gap * (shared_q_rows + shared_t_rows - 1)
                    # The docks enter 12 logical pixels above their final
                    # position. Reserve that travel below the island as well.
                    clearance = max(gap, 12 * unit)
                    top_floor = max(y0, float(safe[1]) + 12 * unit)
                    intervals = (
                        (max(top_floor, island_rect[1] + island_rect[3] + clearance), bottom),
                        (top_floor, min(bottom, island_rect[1] - gap)),
                    )
                    for top, end in sorted(intervals, key=lambda span: span[1] - span[0], reverse=True):
                        shared_height = min(card_h, (end - top - fixed_height) / (shared_q_rows + shared_t_rows))
                        if shared_height < 40 * unit:
                            continue
                        shared_q_width = min(width, pad * 2 + shared_q_cols * max_card + (shared_q_cols - 1) * gap)
                        shared_t_width = min(width, pad * 2 + shared_t_cols * max_card + (shared_t_cols - 1) * gap)
                        shared_q_height = pad * 2 + header + shared_q_rows * shared_height + (shared_q_rows - 1) * gap
                        candidate_quick = dock(x0 + (width - shared_q_width) * .5,
                                               end - shared_q_height, shared_q_width,
                                               quick_count, shared_q_cols, shared_height)
                        candidate_tool = dock(x1 - shared_t_width, top, shared_t_width,
                                              tool_count, shared_t_cols, shared_height)
                        if any(_intersects((candidate.rect[0], candidate.rect[1] - 12 * unit,
                                            candidate.rect[2], candidate.rect[3] + 12 * unit), obstacle)
                               for candidate in (candidate_quick, candidate_tool)
                               for obstacle in (island_rect, role_rect) if obstacle):
                            continue
                        quick, tool = candidate_quick, candidate_tool
                        break
    return DropZoneLayout(quick, tool)
