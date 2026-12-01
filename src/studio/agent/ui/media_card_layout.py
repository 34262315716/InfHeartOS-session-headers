"""Pure geometry and selection for composer and transcript media cards."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class MediaGrid:
    columns: int
    rows: int
    width: float
    card_width: float
    card_height: float
    preview_height: float
    gap: float
    height: float


@dataclass(frozen=True)
class MediaPreviewLayout:
    rects: tuple
    width: float
    height: float


def media_preview_layout(specs, width, *, align_right=False):
    """Pack bounded previews at their actual aspect ratio without cropping."""
    width = max(1.0, float(width))
    gap, rects, row, x, y, row_height = 10.0, [], [], 0.0, 0.0, 0.0

    def finish_row():
        occupied = x - gap
        offset = max(0.0, width - occupied) if align_right else 0.0
        rects.extend(((left + offset, y), (left + offset + w, y + h)) for left, w, h in row)

    for kind, source_w, source_h in specs:
        source_w, source_h = float(source_w or 0), float(source_h or 0)
        ratio = source_w / source_h if (source_w > 0 and source_h > 0
                and math.isfinite(source_w) and math.isfinite(source_h)) else {
                    "video": 16 / 9, "audio": 3.2, "group": 4 / 3}.get(kind, 1.0)
        # Audio is a transport surface rather than an image-shaped cover.
        if kind == "audio":
            ratio = 3.2
        limit_w, limit_h = min(320.0, width), 100.0 if kind == "audio" else 240.0
        padding = min(18.0 if kind == "group" else 6.0, limit_w * .1)
        inner_w = min(max(.1, limit_w - padding), max(.1, limit_h - padding) * ratio)
        inner_h = inner_w / ratio
        # Extreme panoramas still need room for selection and playback; the
        # fitted artwork retains its ratio inside this small minimum hit area.
        minimum = min(48.0, width)
        w, h = max(minimum, inner_w + padding), max(minimum, inner_h + padding)
        if row and x + w > width + .001:
            finish_row()
            y += row_height + gap
            row, x, row_height = [], 0.0, 0.0
        row.append((x, w, h))
        x += w + gap
        row_height = max(row_height, h)
    if row:
        finish_row()
    return MediaPreviewLayout(tuple(rects), width, y + row_height)


def media_grid(count, width, *, compact=False, actions=True, line_height=24.0, action_height=32.0,
               preview_only=False):
    """Keep typography fixed; spend narrow widths on more rows, never clipping items."""
    width = max(1.0, float(width))
    if compact:
        # Draft attachments are small fixed tiles, including when there is only
        # one item. The full row width remains available as an attachment target.
        gap, side = 8.0, min(56.0, width)
        columns = min(max(1, int(count)), max(1, int((width + gap) // (side + gap))))
        rows = math.ceil(max(0, count) / columns)
        return MediaGrid(columns, rows, width, side, side, side, gap,
                         rows * (side + gap) - gap if rows else 0.0)
    gap = 10.0
    preferred = 220.0
    columns = max(1, int((width + gap) // (preferred + gap)))
    columns = min(columns, max(1, int(count)))
    card_width = max(1.0, (width - gap * (columns - 1)) / columns)
    preview = min(172.0, max(64.0, card_width * .64))
    card_height = preview if preview_only else preview + max(18.0, line_height) * 2 + 18.0
    if actions and not preview_only:
        card_height += max(1.0, float(action_height)) + 6.0
    rows = math.ceil(max(0, count) / columns)
    return MediaGrid(columns, rows, width, card_width, card_height, preview, gap,
                     rows * (card_height + gap) - gap if rows else 0.0)


def attachment_key(block):
    return str(getattr(block, "attachment_id", "") or getattr(block, "id", "")
               or getattr(block, "path", "") or getattr(block, "uid", ""))


def select_media(ordered, selected, anchor, key, *, ctrl=False, shift=False):
    """Shift-click is range selection; the shared drag controller owns Shift-drag grouping."""
    ordered = tuple(ordered)
    selected.intersection_update(ordered)
    if shift and anchor in ordered and key in ordered:
        a, b = sorted((ordered.index(anchor), ordered.index(key)))
        if not ctrl:
            selected.clear()
        selected.update(ordered[a:b + 1])
        return anchor
    if ctrl:
        if key in selected:
            selected.remove(key)
        else:
            selected.add(key)
    elif key not in selected:
        selected.clear()
        selected.add(key)
    return key


def format_time(seconds):
    try:
        seconds = float(seconds)
    except (ValueError, TypeError):
        seconds = 0.0
    seconds = int(max(0.0, seconds)) if math.isfinite(seconds) else 0
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"


def format_bytes(value):
    value = max(0.0, float(value or 0))
    for suffix in ("B", "KB", "MB", "GB"):
        if value < 1024 or suffix == "GB":
            return f"{value:.0f} {suffix}" if suffix == "B" else f"{value:.1f} {suffix}"
        value /= 1024


def waveform_display_levels(samples):
    """Fit real peaks to the preview height without changing audio gain or metadata."""
    levels = tuple(max(0.0, float(value)) if math.isfinite(float(value)) else 0.0 for value in samples)
    peak = max(levels, default=0.0)
    return tuple(value / peak for value in levels) if peak > 0 else levels
