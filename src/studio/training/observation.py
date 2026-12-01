"""Frame-local observation hooks used by the offline journey coach.

The training view never infers success from a click. Hosts publish the actual
control rectangles and semantic events from the draw path; the controller then
decides whether the current step may advance. These helpers deliberately
degrade to no-ops for test hosts and older Studio shells.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from ..component.training_journey import JourneyController


Rect = tuple[float, float, float, float]


def _journey(app: "AIStudio") -> "JourneyController | None":
    try:
        center = app.__dict__.get("training_center")
        return center.__dict__.get("journey") if center is not None else None
    except AttributeError:
        return None


def begin_frame(app: "AIStudio") -> None:
    journey = _journey(app)
    if journey is not None:
        journey.begin_frame()


def anchor(app: "AIStudio", key: str, rect: Rect | None) -> None:
    if rect is None:
        return
    journey = _journey(app)
    if journey is not None:
        try:
            journey.observe_anchor(str(key), tuple(float(value) for value in rect))
        except (TypeError, ValueError):
            return


def event(app: "AIStudio", name: str) -> None:
    journey = _journey(app)
    if journey is not None:
        journey.observe_event(str(name))


def consume_generation_submit(app: "AIStudio") -> bool:
    """Let a journey simulation consume its submit gesture without charging.

    A false return preserves the existing generation service path exactly.
    """
    journey = _journey(app)
    return bool(journey.consume_generation_submit()) if journey is not None else False
