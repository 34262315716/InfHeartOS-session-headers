"""The selection's box and its scale handles in BAS Transform (``bas.stretch_object``).

A gizmo group of its own: its tweak keymap must accept Alt (which scales about
the centre) and Shift, and Blender's generic gizmo keymaps bind the tweak with
every modifier but Alt. Giving the main handle group (``place_tool/gzg.py``)
such a keymap changed how its handles answer the pointer, so these live here.
The box and its corner, edge and face handles show with the selection, beside
the ring and the raise arrow; a handle on top of those gives way. A corner
scales evenly by default (``bas_corner_drag``); there is no separate
even-scale handle.
"""
from __future__ import annotations

import math

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Matrix

from .custom_gizmo import BAS_GT_box_outline, BAS_GT_stretch_handle
from .gzg import MAIN_HANDLES
from .stretch import modifier_hint
from .stretch_box import selection_box, stretchable
from ..i18n import _T
from ..utils import handle_screen, scene_hud, stretch_state
from ..utils.board_mode import is_board_view
from ..utils.handle_layout import (StretchHandle, beside_main_handles, handle_visible, keep_stretch_handles,
                                   stretch_handles, stretched_sides)
from ..utils.scene_tools import AUTO_TOOLS, TRANSFORM_TOOL

_KEYMAP_NAME = "BAS Stretch Handles"
_HOVER_OWNER = "place-hover-stretch"
# This group's name in ``utils/handle_screen.py``.
_SCREEN_OWNER = "stretch"
_AXIS_NAMES = ("width", "depth", "height")


def stretch_title(handle: StretchHandle) -> str:
    """What dragging ``handle`` does, for its hover caption."""
    if handle.kind == "corner":
        return _T("Drag to scale evenly") if stretch_state.corners_even() else _T("Drag to stretch freely")
    if handle.kind == "face":
        return _T("Drag to stretch the {axis}").format(axis=_T(_AXIS_NAMES[handle.axes[0]]))
    first, second = handle.axes
    return _T("Drag to stretch the {first} and {second}").format(first=_T(_AXIS_NAMES[first]),
                                                                 second=_T(_AXIS_NAMES[second]))


class BAS_GZG_stretch(bpy.types.GizmoGroup):
    bl_idname = "BAS_GZG_stretch"
    bl_label = "BAS Stretch Handles"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def setup_keymap(cls, keyconfig: bpy.types.KeyConfig) -> bpy.types.KeyMap:
        """Blender's gizmo tweak (a drag) with any modifier, Alt included."""
        keymap = keyconfig.keymaps.new(name=_KEYMAP_NAME, space_type="EMPTY", region_type="WINDOW")
        if not keymap.keymap_items:
            keymap.keymap_items.new("gizmogroup.gizmo_tweak", "LEFTMOUSE", "CLICK_DRAG", any=True)
        return keymap

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.object
        if obj is None or obj.mode != "OBJECT" or not obj.select_get():
            cls._clear_hover(context)
            return False
        tool = context.workspace.tools.from_space_view3d_mode("OBJECT", create=False)
        if tool is not None and tool.idname in AUTO_TOOLS and not is_board_view(context.region_data) \
                and stretchable(context):
            return True
        cls._clear_hover(context)
        return False

    @staticmethod
    def _clear_hover(context: bpy.types.Context) -> None:
        """The group stops drawing, so it can no longer clear its hover caption or its handles' boxes itself."""
        area = context.area
        if area is not None:
            scene_hud.clear(None, f"{_HOVER_OWNER}:{area.as_pointer()}")
            handle_screen.clear(area.as_pointer(), _SCREEN_OWNER)

    def setup(self, context: bpy.types.Context) -> None:
        self.box_gz = self.gizmos.new(BAS_GT_box_outline.bl_idname)
        self.box_gz.use_draw_modal = True
        self.handles: list[tuple[StretchHandle, bpy.types.Gizmo]] = []
        for handle in stretch_handles():
            gizmo = self.gizmos.new(BAS_GT_stretch_handle.bl_idname)
            gizmo.kind = handle.kind
            gizmo.use_draw_modal = True
            # The Studio names the handle beside it (``_publish_hover``); Blender's operator tooltip would repeat it.
            gizmo.use_tooltip = False
            gizmo.target_set_operator("bas.stretch_object").sides = handle.sides
            gizmo.hide = True
            self.handles.append((handle, gizmo))

    def draw_prepare(self, context: bpy.types.Context) -> None:
        self._layout(context)
        self._publish_hover(context)

    def _layout(self, context: bpy.types.Context) -> None:
        """Draw the box and lay out the handles: only on faces the view sees; corners, then faces, then edges
        keep 16 px apart; a box under 90 px on screen keeps only corners, under 45 px none
        (``utils/handle_layout.keep_stretch_handles``)."""
        objects = stretchable(context)
        box = selection_box(objects) if objects else None
        region, rv3d = context.region, context.region_data
        reveal = stretch_state.shown()
        shown: set[int] = set()
        if box is not None and region is not None and rv3d is not None:
            faces_seen = box.faces_seen(rv3d)
            self.box_gz.corners = box.corners()
            self.box_gz.faces_seen = faces_seen
            self.box_gz.strong = reveal
            if reveal:
                shown = self._shown_handles(context, box, faces_seen)
        if self.box_gz.hide != (box is None):
            self.box_gz.hide = box is None
        # Set each handle's visibility once: hiding the hovered one even for a moment drops its highlight.
        for index, (_handle, gizmo) in enumerate(self.handles):
            hide = index not in shown
            if gizmo.hide != hide:
                gizmo.hide = hide
        self._publish_screen(context, shown)

    def _publish_screen(self, context: bpy.types.Context, shown: set[int]) -> None:
        """Tell the Studio where the shown stretch handles are, so its surfaces leave them reachable."""
        area, region, rv3d = context.area, context.region, context.region_data
        if area is None or region is None or rv3d is None:
            return
        reach = handle_screen.REACH * context.preferences.system.ui_scale
        boxes = []
        for index in shown:
            point = location_3d_to_region_2d(region, rv3d, self.handles[index][1].matrix_basis.translation)
            if point is not None:
                boxes.append(handle_screen.box_around(((point.x, point.y),), reach))
        handle_screen.publish(area.as_pointer(), _SCREEN_OWNER, boxes)

    def _shown_handles(self, context: bpy.types.Context, box, faces_seen: dict[tuple[int, int], bool]) -> set[int]:
        region, rv3d = context.region, context.region_data
        projected = [location_3d_to_region_2d(region, rv3d, corner) for corner in self.box_gz.corners]
        visible = [point for point in projected if point is not None]
        if not visible:
            return set()
        xs, ys = [point.x for point in visible], [point.y for point in visible]
        span = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        flat = box.flat
        candidates = []
        for index, (handle, gizmo) in enumerate(self.handles):
            if not any(stretched_sides(handle, flat)) or not handle_visible(handle, faces_seen, flat):
                continue
            point = box.handle_point(handle)
            gizmo.matrix_basis = Matrix.Translation(point)
            if handle.kind == "edge":
                gizmo.along = box.axes[next(axis for axis in range(3) if not handle.sides[axis])]
            screen = location_3d_to_region_2d(region, rv3d, point)
            if screen is not None:
                candidates.append((index, handle.kind, (screen.x, screen.y)))
        scale = context.preferences.system.ui_scale
        main = MAIN_HANDLES.get(region.as_pointer()) if not stretch_state.exclusive() else None
        if main is not None:
            # The ring and the arrow show too; a handle on top of them gives way.
            candidates = beside_main_handles(candidates, main.top, main.ring, main.arrow, scale=scale)
        return set(keep_stretch_handles(candidates, span, scale=scale))

    def _publish_hover(self, context: bpy.types.Context) -> None:
        """Name the hovered handle's stretch beside it; the Studio draws the words."""
        area, region, rv3d = context.area, context.region, context.region_data
        if area is None or region is None or rv3d is None:
            return
        key = area.as_pointer()
        owner = f"{_HOVER_OWNER}:{key}"
        hovered = next(((handle, gizmo) for handle, gizmo in self.handles if gizmo.is_highlight and not gizmo.hide),
                       None)
        dragging = any(hud.owner == "place" for hud in scene_hud.current(key))
        point = (location_3d_to_region_2d(region, rv3d, hovered[1].matrix_basis.translation)
                 if hovered is not None and not dragging else None)
        if point is None:
            scene_hud.clear(None, owner)
            return
        caption = scene_hud.HudCaption(stretch_title(hovered[0]), detail=modifier_hint(hovered[0].kind == "corner"))
        scene_hud.publish(context, scene_hud.SceneHud(
            owner, key, caption=caption, pointer=(int(region.x + point.x), int(region.y + point.y)),
            tool=TRANSFORM_TOOL), status=False)


classes = (BAS_GZG_stretch,)

register, unregister = bpy.utils.register_classes_factory(classes)
