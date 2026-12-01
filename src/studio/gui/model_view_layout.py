"""Model preview chrome geometry, shared by the overlay and the notices that keep clear of it.

Rectangles are canvas-local ``(x, y, width, height)`` in pixels; ``unit`` is
the UI scale. Preview notices (``place_notice``) sit centered above the surface
controls and never cover the rails, the cover menu or the top rows.
"""
from __future__ import annotations

from collections.abc import Callable

Rect = tuple[float, float, float, float]
NOTICE_GAP = 8.0


def dock_width(width: float, unit: float) -> float:
    return min(342 * unit, max(194 * unit, width - 78 * unit))


def dock_height(width: float, unit: float) -> float:
    """The shading dock wraps to two rows when it cannot take its full width."""
    return (80 if dock_width(width, unit) < 342 * unit else 46) * unit


def surface_top(size: tuple[float, float], unit: float) -> float:
    """Top of the surface controls, 42 units above the dock."""
    return size[1] - dock_height(size[0], unit) - 54 * unit


def tool_rail_heights(size: tuple[float, float], unit: float) -> tuple[float, float]:
    """Drawn and visible heights of the right tool rail."""
    dock = dock_height(size[0], unit)
    drawn = min(270 * unit, max(204 * unit, size[1] - dock - 86 * unit))
    return drawn, min(drawn, max(40 * unit, size[1] - dock - 22 * unit))


def tool_rail_rect(size: tuple[float, float], unit: float) -> Rect:
    return size[0] - 52 * unit, 64 * unit, 40 * unit, tool_rail_heights(size, unit)[1]


def cover_menu_rect(size: tuple[float, float], unit: float) -> Rect:
    return size[0] - 92 * unit, 64 * unit, 32 * unit, 32 * unit


def quality_rail_rect(size: tuple[float, float], unit: float) -> Rect:
    return 12 * unit, 60 * unit, 44 * unit, min(196 * unit, max(80 * unit, size[1] - 208 * unit))


def notice_widths(width: float, unit: float) -> tuple[float, ...]:
    """Card widths to try, widest first: across the canvas, between the rails, clear of the cover menu."""
    return tuple(dict.fromkeys(min(360 * unit, max(180 * unit, width - inset * unit)) for inset in (32, 124, 200)))


def notice_origin(size: tuple[float, float], width: float, height: float, unit: float) -> tuple[float, float] | None:
    """Top-left of a centered card 12 units above the surface controls; None where it would cover chrome.

    The card keeps 12 units inside the canvas sides. Its top stays 54 units
    below the canvas top, under the status row and topology, and 8 units below
    the quality rail, tool rail or cover menu it overlaps horizontally.
    """
    left = (size[0] - width) / 2
    top = surface_top(size, unit) - 12 * unit - height
    if left < 12 * unit:
        return None
    limit = 54 * unit
    for x, y, w, h in (quality_rail_rect(size, unit), tool_rail_rect(size, unit), cover_menu_rect(size, unit)):
        if left < x + w and x < left + width:
            limit = max(limit, y + h + NOTICE_GAP * unit)
    return None if top < limit else (left, top)


def place_notice(size: tuple[float, float], unit: float, height_for: Callable[[float], float]) -> Rect | None:
    """The widest card that fits, ``height_for`` giving its height at a width; None when none does."""
    for width in notice_widths(size[0], unit):
        height = height_for(width)
        origin = notice_origin(size, width, height, unit)
        if origin is not None:
            return *origin, width, height
    return None
