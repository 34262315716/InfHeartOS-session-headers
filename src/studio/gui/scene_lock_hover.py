"""Name the locked object under the pointer: a dashed box around it and a note in the keys strip.

Locked objects let clicks and drags through (``transform_tool/pick.py``), so
without a word the scene would just seem not to respond. While the transform
tool waits, the object the pointer rests on is outlined and the keys strip says
it is locked, that a right-click unlocks it and what a drag does instead. A
press clears the note until the pointer moves again, and nothing is said while another modal (a box
selection, a move) runs; ray casts are throttled.
"""
from __future__ import annotations

import time
from types import SimpleNamespace
from typing import TYPE_CHECKING

from mathutils import Vector

from ...i18n import _T
from ...transform_tool.pick import sweep_under_cursor
from ...utils import scene_hud
from ...utils.object_lock import is_locked, locked_top
from ...utils.scene_tools import AUTO_TOOLS, active_tool_id
from .scene_drop_landing import object_box_edges

if TYPE_CHECKING:
    import bpy

    from ..panels.app import AIStudio

HOVER_CHECK_INTERVAL = 0.08
OWNER = "lock-hover"
# The Studio's own modal always runs; any other (a box selection, a move, a view drag) owns the pointer.
_STUDIO_MODAL = "bas.open_ai_studio"
_GEOMETRY = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME"})
_BOX_EDGES = ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def lock_box_edges(obj: bpy.types.Object) -> tuple[tuple[Vector, Vector], ...]:
    """World edges around a locked branch: one object's own box, or the box around all its parts."""
    parts = [part for part in (obj, *obj.children_recursive) if part.type in _GEOMETRY]
    if not parts:
        parts = [obj]
    if len(parts) == 1:
        return object_box_edges(parts[0])
    points = [part.matrix_world @ Vector(corner) for part in parts for corner in part.bound_box]
    low = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
    high = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
    corners = [Vector((high.x if index & 1 else low.x, high.y if index & 2 else low.y, high.z if index & 4 else low.z))
               for index in range(8)]
    return tuple((corners[a], corners[b]) for a, b in _BOX_EDGES)


def _busy(window: bpy.types.Window | None) -> bool:
    for operator in getattr(window, "modal_operators", ()):
        try:
            identifier = str(operator.bl_idname or operator.bl_rna.identifier)
        except (AttributeError, ReferenceError):
            continue
        if identifier.lower().replace("_ot_", ".", 1) != _STUDIO_MODAL:
            return True
    return False


class SceneLockHover:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.locked_name = ""
        self.target_name = ""
        self._pending: tuple[int, int] | None = None
        self._last_check = 0.0

    def observe(self, context: bpy.types.Context, event: bpy.types.Event, ui_blocked: bool) -> None:
        """Called by the Studio's modal for every viewport event."""
        kind = event.type
        if kind in {"LEFTMOUSE", "MIDDLEMOUSE"} and event.value == "PRESS":
            self.clear()
            return
        if kind not in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            return
        if ui_blocked:
            self.clear()
            return
        self._pending = (int(event.mouse_x), int(event.mouse_y))

    def refresh(self, context: bpy.types.Context) -> None:
        """Called each Studio frame: resolve the latest pointer once the interval allows."""
        if self.locked_name and _busy(getattr(context, "window", None)):
            # A drag that started over the lock (box selection, a move) hides the note at once.
            self.clear()
            return
        pending = self._pending
        if pending is None:
            return
        now = time.monotonic()
        if now - self._last_check < HOVER_CHECK_INTERVAL:
            return
        self._pending = None
        self._last_check = now
        try:
            self._resolve(context, pending)
        except (AttributeError, ReferenceError, RuntimeError):
            self.clear()

    def locked_object(self, context: bpy.types.Context) -> bpy.types.Object | None:
        if not self.locked_name:
            return None
        obj = context.view_layer.objects.get(self.locked_name)
        return obj if obj is not None and is_locked(obj) else None

    def clear(self) -> None:
        self._pending = None
        if self.locked_name:
            self.locked_name = self.target_name = ""
            scene_hud.clear(None, OWNER)

    def _resolve(self, context: bpy.types.Context, mouse: tuple[int, int]) -> None:
        area, region = context.area, context.region
        if area is None or area.type != "VIEW_3D" or region is None or context.mode != "OBJECT":
            self.clear()
            return
        tool = active_tool_id(context)
        key = area.as_pointer()
        if (tool not in AUTO_TOOLS or _busy(context.window)
                or any(hud.owner != OWNER and (hud.keys or hud.owner.startswith("place-hover"))
                       for hud in scene_hud.current(key))):
            # A gesture in progress, another tool's keys or a handle's hint own the pointer.
            self.clear()
            return
        x, y = mouse[0] - region.x, mouse[1] - region.y
        if not (0 <= x < region.width and 0 <= y < region.height):
            self.clear()
            return
        event = SimpleNamespace(mouse_x=mouse[0], mouse_y=mouse[1], mouse_region_x=x, mouse_region_y=y)
        first, target = sweep_under_cursor(context, event)
        if first is None or not is_locked(first):
            self.clear()
            return
        locked = locked_top(first)
        self.locked_name, self.target_name = locked.name, target.name if target is not None else ""
        drag = _T("Move “{name}”").format(name=target.name) if target is not None else _T("Box select")
        keys = (scene_hud.HudKey((), _T("“{name}” is locked").format(name=locked.name),
                                 icon="image_edit_layer_lock", tone="warning"),
                scene_hud.HudKey((_T("Right-click"),), _T("Unlock")),
                scene_hud.HudKey((_T("Drag"),), drag))
        scene_hud.publish(context, scene_hud.SceneHud(OWNER, key, keys, tool=tool), status=False)
