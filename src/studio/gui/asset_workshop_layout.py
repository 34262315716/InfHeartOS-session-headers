"""Pure geometry for the compact sidebar asset workshop targets."""
from __future__ import annotations

from dataclasses import dataclass


# The footer is sized for the sidebar's current font contract so captions do
# not get clipped when the UI scale changes.
WORKSHOP_HEADER_HEIGHT = 36.0


@dataclass(frozen=True)
class WorkshopLayout:
    """Screen-relative rectangles for the workshop header and action cards."""

    header: tuple[float, float, float, float]
    cards: tuple[tuple[float, float, float, float], ...]
    height: float


def asset_workshop_layout(
    origin: tuple[float, float],
    width: float,
    *,
    divider_offset: float,
    expanded: bool = True,
    unit: float = 1.0,
    compact: bool = False,
    text_height: float = 16.0,
) -> WorkshopLayout:
    """Return a bounded lower group layout without depending on Blender/UI state.

    ``origin`` is the sidebar content origin.  The header is always present;
    cards are intentionally compact so the rail remains usable on short
    viewports.  Consumers can use ``height`` when sizing their host window.
    """
    x, y = float(origin[0]), float(origin[1]) + float(divider_offset)
    width = max(1.0, float(width))
    unit = max(0.01, float(unit))
    header_h = WORKSHOP_HEADER_HEIGHT * unit
    gap = 10.0 * unit
    # Give icons a square face and captions their own footer below it.
    card_h = width if compact else width + 18.0 * unit + max(0.0, text_height)
    header = (x, y, width, header_h)
    cards: tuple[tuple[float, float, float, float], ...]
    if expanded:
        top = y + header_h + gap
        cards = (
            (x, top, width, card_h),
            (x, top + card_h + gap, width, card_h),
        )
        height = header_h + gap + card_h * 2.0 + gap
    else:
        cards = ()
        height = header_h
    return WorkshopLayout(header, cards, height)
