"""The stretch handles' state: whether a stretch drag runs, and what a corner drag does by default.

The selection's corner, edge and face handles show with the selection; there is
no separate even-scale handle and no Alt reveal (Alt scales about the centre
during a drag). A running stretch drag hides the ring and the raise arrow so
only the handles answer.
"""
from __future__ import annotations

from . import get_pref

_STATE = {"dragging": False}


def corners_even() -> bool:
    """Whether a corner drag scales evenly unless Shift is held (the default), or stretches freely."""
    return get_pref().bas_corner_drag != "FREE"


def shown() -> bool:
    """The stretch handles always show with the selection."""
    return True


def exclusive() -> bool:
    """Whether the stretch handles show alone, hiding the ring and the raise arrow: while a stretch drag runs."""
    return _STATE["dragging"]


def set_dragging(value: bool) -> None:
    _STATE["dragging"] = bool(value)


def reset() -> None:
    _STATE["dragging"] = False
