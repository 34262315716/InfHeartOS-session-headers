"""One deterministic top row for spaces, activity and OS controls.

Geometry never depends on previously drawn floating windows.  Narrow views
drop labels first, then move secondary actions into one overflow control.
"""
from __future__ import annotations

from math import isfinite


HEADER_TITLE_SIZE = 18.75
HEADER_HEIGHT = 48.0
HEADER_ROUNDING = 14.0
HEADER_CONTROL_SIZE = 40.0
HEADER_CONTROL_PADDING = 4.0
HEADER_CONTROL_GAP = 4.0
# Space between a leading slot (the minimized image editor) and the controls, split by a vertical line.
HEADER_DIVIDER_SPAN = 13.0
# Three compact slots, their gaps, and the outside margins retain navigation.
HEADER_MIN_LANE_WIDTH = HEADER_HEIGHT * 3 + 8 * 2 + 10 * 2


def header_unit(screen_scale):
    try:
        scale = float(screen_scale)
    except (ValueError, TypeError):
        scale = .5
    if not isfinite(scale) or scale <= 0:
        scale = .5
    return max(1.0, scale / .5) / scale


def os_header_layout(safe, screen_scale=.5, *, component_count=3, label_widths=(), leading=0):
    """Return non-overlapping slots in one row, including extreme narrowness.

    ``label_widths`` holds each control's measured label extent. Labels are the
    first detail to go: they appear only while the activity keeps its text.
    ``leading`` square slots sit inside the controls frame before a divider;
    ``leading_width`` is their span including the divider, kept even on overflow.
    """
    unit = header_unit(screen_scale)
    left, top, right, bottom = safe.x_min, safe.y_min, safe.x_max, safe.y_max
    width, available_h = max(0.0, right-left), max(0.0, bottom-top)
    margin = min(10 * unit, width * .04, available_h * .04)
    x, y = left + margin, top + margin
    width = max(0.0, width - margin * 2)
    height = min(HEADER_HEIGHT * unit, max(0.0, available_h - margin * 2))
    gap, side = 8 * unit, HEADER_HEIGHT * unit
    leading_w = (leading * HEADER_CONTROL_SIZE + max(0, leading-1) * HEADER_CONTROL_GAP
                 + HEADER_DIVIDER_SPAN) * unit if leading > 0 else 0.0
    controls_w = (HEADER_CONTROL_PADDING * 2 + component_count * HEADER_CONTROL_SIZE
                  + (component_count-1) * HEADER_CONTROL_GAP) * unit + leading_w
    square = HEADER_CONTROL_SIZE * unit
    result = dict(unit=unit, height=height, title_size=HEADER_TITLE_SIZE,
                  rounding=HEADER_ROUNDING * unit, row=(x,y,width,height),
                  control_size=square, control_padding=HEADER_CONTROL_PADDING * unit,
                  control_gap=HEADER_CONTROL_GAP * unit,
                  spaces=None, activity=None, controls=None, overflow=False,
                  space_label=False, activity_label=False,
                  control_labels=False, control_widths=(square,) * component_count,
                  leading_width=leading_w)
    if width <= 0 or height <= 0:
        return result
    labels = tuple(max(0.0, float(value)) for value in label_widths)
    if labels and len(labels) == component_count:
        labeled_w = controls_w + sum(labels)
        free = width - labeled_w - gap * 2
        if free - min(240 * unit, max(side, free * .38)) >= 230 * unit:
            controls_w = labeled_w
            result['control_labels'] = True
            result['control_widths'] = tuple(square + value for value in labels)
    # First collapse labels, then replace OS actions with an overflow button.
    if width < side * 2 + controls_w + gap * 2:
        controls_w = min(side + leading_w, width)
        result['overflow'] = True
    if width < side * 3 + gap * 2 and result['overflow']:
        result['controls'] = (x + width-controls_w, y, controls_w, height)
        return result
    free = width - controls_w - gap * 2
    space_w = min(240 * unit, max(side, free * .38))
    activity_w = min(440 * unit, free-space_w)
    result['spaces'] = (x,y,space_w,height)
    result['activity'] = (x + space_w + gap + (free-space_w-activity_w)*.5,y,activity_w,height)
    result['controls'] = (x + width-controls_w,y,controls_w,height)
    result['space_label'] = space_w >= 150 * unit
    result['activity_label'] = activity_w >= 230 * unit
    return result


def narrow_activity_rect(layout, safe):
    """Without a row slot, activity is a small entry just below the row.

    It takes the scene's leading column, so other leading-column surfaces
    follow it as they follow the spaces control.
    """
    unit = layout['unit']
    side = min(48 * unit, safe.width, safe.height)
    row = layout['row']
    y = min(max(row[1] + row[3] + 8 * unit, safe.y_min), max(safe.y_min, safe.y_max - side))
    return safe.x_min, y, side, side


def expanded_activity_rect(layout, safe, *, width=440.0):
    """Compact summaries expand below the row; they never displace siblings."""
    slot = layout['activity'] or layout['controls']
    unit = layout['unit']
    actual = min(width * unit, max(1.0, safe.width))
    x = min(max(slot[0] + (slot[2]-actual) * .5, safe.x_min), safe.x_max-actual)
    y = max(safe.y_min, slot[1] + slot[3] + 8 * unit)
    return x, y, actual
