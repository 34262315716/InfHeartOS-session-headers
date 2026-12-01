"""Recognize explicit viewport projection choices without owning navigation."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bpy.types import Context, Event, KeyMapItem


PROJECTION_OPERATORS = frozenset({
    "view3d.view_axis", "view3d.view_camera", "view3d.view_persportho",
})
NAVIGATION_EVENTS = frozenset({
    "WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELINMOUSE", "WHEELOUTMOUSE",
    "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE", "MOUSESMARTZOOM", "NDOF_MOTION",
})


def _matches(item: KeyMapItem, event: Event) -> bool:
    # The Studio may wrap Event to translate region coordinates, so the native
    # KeyMapItems.match_event RNA method cannot accept every routed event.
    if not item.active or item.type != event.type or item.value not in {"ANY", event.value}:
        return False
    if item.key_modifier != "NONE":
        return False
    return item.any or all(required == -1 or bool(required) == actual for required, actual in (
        (item.shift, event.shift), (item.ctrl, event.ctrl),
        (item.alt, event.alt), (item.oskey, event.oskey),
    ))


def explicit_projection_event(context: Context, event: Event) -> bool:
    """Respect the active user keymap instead of assuming the default keys."""
    if event.value not in {"PRESS", "RELEASE", "CLICK", "DOUBLE_CLICK"}:
        return False
    try:
        config = context.window_manager.keyconfigs.user
        keymap = config.keymaps.get("3D View") if config is not None else None
    except AttributeError:
        return False
    if keymap is None:
        return False
    return any(item.idname in PROJECTION_OPERATORS and _matches(item, event)
               for item in keymap.keymap_items)


def interrupts_focus(event: Event) -> bool:
    return event.type in NAVIGATION_EVENTS or (
        event.type in {"LEFTMOUSE", "MIDDLEMOUSE", "RIGHTMOUSE"} and event.value == "PRESS"
    )
