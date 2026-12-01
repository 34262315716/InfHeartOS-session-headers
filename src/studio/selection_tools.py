"""Choose a viewport tool when a Studio selection changes, outside drawing."""

from __future__ import annotations

from time import monotonic

import bpy

from ..logger import logger
from ..utils.board_material_compat import ensure_object_board_materials, ensure_scene_board_materials
from ..utils.canvas_type import CANVAS_TYPE_NONE, get_canvas_type
from ..utils.scene_tools import AUTO_TOOLS, PLACE_TOOL, TRANSFORM_TOOL, active_tool_id, tool_for_selection

__all__ = ("PLACE_TOOL", "TRANSFORM_TOOL", "SelectionToolController", "tool_for_selection")

_POINTER_BUTTONS = frozenset({"LEFTMOUSE", "MIDDLEMOUSE", "RIGHTMOUSE"})
# A resident UI operator is not itself evidence of an active gesture. Use
# Blender's interaction/scene-edit flags, with fallbacks for our unflagged tools
# and native transforms/selection. This also permits third-party UI backends.
_INTERACTIVE_FLAGS = frozenset({
    "BLOCKING", "GRAB_CURSOR", "GRAB_CURSOR_X", "GRAB_CURSOR_Y", "UNDO", "UNDO_GROUPED",
})
_INTERACTIVE_OPERATORS = frozenset({
    "bas.transform_pro_translate", "bas.show_place_axis", "bas.scatter_brush",
    "bas.move_object", "bas.rotate_object", "bas.scale_object",
    "view3d.select_box", "view3d.select_circle", "view3d.select_lasso",
})


def _has_other_modal(window):
    for operator in window.modal_operators:
        if _INTERACTIVE_FLAGS.intersection(getattr(operator, "bl_options", ())):
            return True
        identifier = getattr(operator, "bl_idname", "")
        if not identifier:
            identifier = getattr(getattr(operator, "bl_rna", None), "identifier", "")
        identifier = identifier.lower().replace("_ot_", ".", 1)
        if identifier.startswith("transform.") or identifier in _INTERACTIVE_OPERATORS:
            return True
    return False


class SelectionToolController:
    """One owner, driven by the existing Studio modal's main-thread timer.

    Every selection uses BAS Transform: a drag slides, Ctrl places. The
    controller sets it on Studio entry in place of Blender's built-in default
    tools and of the legacy BAS Place tool; a tool the user picks during the
    session (scatter, a native tool) stays until they pick BAS Transform again.
    No handlers/timers survive the Studio session.
    """

    INTERVAL = 0.1

    def __init__(self, app):
        self.app = app
        self._selection = None
        # The object-mode tool seen at the last check; None until the first
        # check after Studio entry.
        self._tool: str | None = None
        self._held = False
        self._material_scene = None
        self._next_check = 0.0
        self._buttons = set()
        self._modal_buttons = set()
        self._had_modal = False
        self._reported_error = False

    def close(self):
        self.app = None
        self.suspend()

    def suspend(self) -> None:
        """Release gestures while retaining the host for interface reopening."""
        self._selection = None
        self._tool = None
        self._material_scene = None
        self._buttons.clear()
        self._modal_buttons.clear()

    def observe_event(self, event):
        event_type = event.type
        if event_type == "WINDOW_DEACTIVATE":
            self._buttons.clear()
            self._modal_buttons.clear()
            return
        # type_prev/value_prev can still describe the *previous click* while
        # this button is held. Only an actual RELEASE ends this press here;
        # native modal completion is handled separately in tick().
        if event_type in _POINTER_BUTTONS:
            if event.value in {"PRESS", "DOUBLE_CLICK"}:
                # A new press must not be released by an older modal ending.
                self._modal_buttons.discard(event_type)
                self._buttons.add(event_type)
            elif event.value == "RELEASE":
                self._buttons.discard(event_type)
                self._modal_buttons.discard(event_type)

    def tick(self):
        app = self.app
        if app is None or app.should_exit() or app.is_closed():
            return
        host = getattr(app, "_host_resolution", None)
        if host is None:
            return
        try:
            # FakeContext caches active_object/view_layer. Read Blender's live
            # selection in this Studio's host even for events over the Outliner.
            window, area, region = host.window, host.area, host.region
            if (window.screen != host.screen or area.type != "VIEW_3D"
                    or area not in tuple(window.screen.areas)
                    or region not in tuple(area.regions)):
                return
            busy = _has_other_modal(window)
            # Native modals can consume RELEASE, but Blender always passes
            # TIMER events. Observe every tick, including between selection
            # checks, so a short drag cannot leave a stale press behind.
            if busy:
                self._modal_buttons.update(self._buttons)
            elif self._had_modal:
                self._buttons.difference_update(self._modal_buttons)
                self._modal_buttons.clear()
            self._had_modal = busy
            if busy or self._buttons:
                return
            if getattr(getattr(app, "asset_drag", None), "payload", None) is not None:
                return
            now = monotonic()
            if now < self._next_check:
                return
            self._next_check = now + self.INTERVAL
            with bpy.context.temp_override(window=window, area=area, region=region):
                context = bpy.context
                if context.mode != "OBJECT":
                    # The object-mode tool persists through other modes, and
                    # so does a choice the user made for it.
                    self._selection = None
                    return
                # One scene scan on Studio entry/space changes, never per draw.
                # Newly imported legacy boards are checked on selection below.
                if self._material_scene != context.scene:
                    ensure_scene_board_materials(context.scene)
                    self._material_scene = context.scene
                active = active_tool_id(context)
                if active != self._tool:
                    if active in AUTO_TOOLS:
                        self._held = False
                    elif self._tool is not None:
                        # Picked during this session: scatter or a native tool.
                        self._held = True
                    else:
                        # Entry: Blender's default tools yield, add-on tools stay.
                        self._held = not active.startswith("builtin.")
                    self._tool = active
                objects = tuple(context.selected_objects)
                signature = (
                    context.workspace.as_pointer(), context.scene.as_pointer(),
                    context.view_layer.as_pointer(),
                    tuple(sorted((obj.as_pointer(), obj.type, get_canvas_type(obj)) for obj in objects)),
                )
                if signature == self._selection:
                    return
                for obj in objects:
                    ensure_object_board_materials(obj)
                if any(get_canvas_type(obj) != CANVAS_TYPE_NONE for obj in objects):
                    from ..utils.board_display import ensure_board_preview
                    # Selecting a canvas intentionally prepares its texture
                    # preview; board-mode entry uses the preservation variant.
                    ensure_board_preview(context)
                if not self._held:
                    desired = tool_for_selection(objects)
                    if active != desired:
                        result = bpy.ops.wm.tool_set_by_id(name=desired)
                        if "FINISHED" not in result:
                            return
                        self._tool = desired
                self._selection = signature
                self._reported_error = False
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            # Host transitions and modal teardown can briefly invalidate RNA.
            # Leave the selection pending, but never flood the per-event log.
            if not self._reported_error:
                logger.debug("Cannot apply the Studio selection tool", exc_info=True)
                self._reported_error = True
