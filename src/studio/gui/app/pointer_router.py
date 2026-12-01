from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class PointerOwner(Enum):
    IMGUI = "imgui"
    BLENDER = "blender"

    @property
    def pass_through(self) -> bool:
        return self is PointerOwner.BLENDER


@dataclass(frozen=True)
class PointerButtonRoute:
    owner: PointerOwner
    started: bool = False
    ended: bool = False
    reset_imgui_mouse: bool = False

    @property
    def pass_through(self) -> bool:
        return self.owner.pass_through


class PointerGestureRouter:
    """Keep every pointer release with the owner chosen on its press."""

    BUTTON_TYPES = frozenset(
        {
            "LEFTMOUSE",
            "RIGHTMOUSE",
            "MIDDLEMOUSE",
            "BUTTON4MOUSE",
            "BUTTON5MOUSE",
        }
    )

    def __init__(self) -> None:
        self._button_owners: dict[str, PointerOwner] = {}

    def route_button(
        self,
        event_type: str,
        event_value: str,
        *,
        hit_imgui: bool,
    ) -> PointerButtonRoute | None:
        if event_type not in self.BUTTON_TYPES:
            return None
        if event_value == "PRESS":
            owner = PointerOwner.IMGUI if hit_imgui else PointerOwner.BLENDER
            # The area modal has one pointer gesture owner. Any fresh button
            # press replaces captures whose release was lost, including a
            # stale capture from a different mouse button.
            reset_imgui_mouse = PointerOwner.IMGUI in self._button_owners.values()
            self._button_owners.clear()
            self._button_owners[event_type] = owner
            return PointerButtonRoute(
                owner,
                started=True,
                reset_imgui_mouse=reset_imgui_mouse,
            )
        if event_value == "RELEASE":
            owner = self._button_owners.pop(event_type, None)
            if owner is None:
                owner = PointerOwner.IMGUI if hit_imgui else PointerOwner.BLENDER
            return PointerButtonRoute(owner, ended=True)
        return None

    def active_owner(self) -> PointerOwner | None:
        if not self._button_owners:
            return None
        if PointerOwner.IMGUI in self._button_owners.values():
            return PointerOwner.IMGUI
        return PointerOwner.BLENDER

    def clear(self) -> None:
        self._button_owners.clear()

    def owner_for_button(self, event_type: str) -> PointerOwner | None:
        return self._button_owners.get(event_type)
