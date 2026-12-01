"""The part card on hover: the shared media preview, sized for a marker's part.

Markers, their cards, discovery rows and chat @references all show it. The
image is large enough to read the part, and keeps to the side it was asked for
by shrinking before the shared preview moves it across.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from .display_scale import ui_unit
from .hover_media import draw_media_hover
from .hover_media_types import HoverMedia
from .window_bounds import get_viewport_safe_rect

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from .tooltip import HoverRect


# The part card's image in design pixels: 360 on its long edge, shrunk to no less than 240 to stay
# on the preferred side, and a small crop enlarged at most twice so it is not blurred.
PART_PREVIEW_EDGE = 360.0
PART_PREVIEW_MIN = 240.0
PART_PREVIEW_UPSCALE = 2.0
# The card is at least this wide, so its title, description and source line read whole.
PART_CARD_MIN_WIDTH = 300.0
# The shared preview tooltip's gap to its anchor and its padding, in raw ImGui units.
_HOVER_GAP = 16.0
_HOVER_PADDING = 12.0


def draw_part_hover(app: AIStudio, media: HoverMedia, *, anchor: HoverRect, preferred: str = "RIGHT") -> bool:
    """The part card with its large image, beside ``anchor``.

    On the left or right, the image shrinks (to no less than its minimum) to
    stay on the preferred side; only when even that does not fit does the
    shared preview move it to the other side.
    """
    unit = ui_unit(app.screen_scale)
    edge = PART_PREVIEW_EDGE * unit
    if preferred in ("LEFT", "RIGHT"):
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
        space = anchor.min[0] - safe.x_min if preferred == "LEFT" else safe.x_max - anchor.max[0]
        room = min(space - _HOVER_GAP, safe.width * .7) - 2 * _HOVER_PADDING
        if room >= PART_PREVIEW_MIN * unit:
            edge = min(edge, room)
    return draw_media_hover(app, media, anchor=anchor, preferred=preferred, edge=edge,
                            min_width=min(PART_CARD_MIN_WIDTH * unit, edge + 2 * _HOVER_PADDING),
                            max_upscale=PART_PREVIEW_UPSCALE)


__all__ = ["PART_PREVIEW_EDGE", "draw_part_hover"]
