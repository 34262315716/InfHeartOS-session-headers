"""Translate Blender scroll events into Dear ImGui wheel units."""

from typing import Protocol


class ScrollEvent(Protocol):
    type: str
    mouse_x: int
    mouse_y: int
    mouse_prev_x: int
    mouse_prev_y: int


def scroll_delta(event: ScrollEvent, screen_scale: float) -> tuple[float, float]:
    """Preserve both axes and fractional motion, including OS momentum events.

    Blender's Cocoa backend supplies backing-pixel deltas, already respecting
    natural scrolling. wm_event_add_trackpad stores them in xy - prev_xy and
    flips Cocoa's Y axis. Restore Cocoa's Y sign while preserving X, matching
    ImGui's Cocoa backend without inverting the user's scroll direction. Use its
    0.01 precise-scroll factor after converting to our logical UI coordinates.
    Pinch (TRACKPADZOOM) is deliberately not a list-scrolling event.
    """
    if event.type == "TRACKPADPAN":
        factor = 0.01 / max(screen_scale, 1e-6)
        return (
            (event.mouse_x - event.mouse_prev_x) * factor,
            (event.mouse_prev_y - event.mouse_y) * factor,
        )
    return {
        "WHEELUPMOUSE": (0.0, 1.0),
        "WHEELDOWNMOUSE": (0.0, -1.0),
        "WHEELLEFTMOUSE": (-1.0, 0.0),
        "WHEELRIGHTMOUSE": (1.0, 0.0),
    }.get(event.type, (0.0, 0.0))
