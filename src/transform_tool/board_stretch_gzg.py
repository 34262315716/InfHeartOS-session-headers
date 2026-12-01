"""Board mode's scale handles: corner squares and edge bars on the selection's rectangle (``bas.board_snap_stretch``).

They show with the selection. A gizmo group of its own, so its tweak keymap can
accept Alt (Blender's generic gizmo keymaps bind every modifier but Alt), which
scales about the centre. The frame is flat, so there are no face handles;
models and point clouds get the same frame as boards
(``board_drag.frame_objects``) and keep their depth when stretched, or scale it
when the drag keeps the ratio. A corner keeps the ratio by default
(``bas_corner_drag``); every corner and edge is the same kind of handle.
"""
from __future__ import annotations

import math

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Matrix, Vector

from ..i18n import _T
from ..place_tool.custom_gizmo import BAS_GT_stretch_handle
from ..place_tool.stretch import modifier_hint
from ..utils import handle_screen, scene_hud, stretch_state
from ..utils.handle_layout import STRETCH_CORNERS_ONLY, STRETCH_NONE
from ..utils.scene_tools import TRANSFORM_TOOL, active_tool_id
from .board_drag import board_frame_applies, board_rect, frame_depth, frame_holds_solids, frame_objects
from .board_snap import union

_KEYMAP_NAME = "BAS Board Stretch Handles"
_HOVER_OWNER = "place-hover-board-stretch"
# This group's name in ``utils/handle_screen.py``.
_SCREEN_OWNER = "board-stretch"
# (x side, z side): -1 left / bottom, +1 right / top, 0 the axis an edge bar does not stretch.
_SIDES = ((-1, -1), (1, -1), (1, 1), (-1, 1), (1, 0), (-1, 0), (0, 1), (0, -1))


def board_stretch_title(sides: tuple[int, int]) -> str:
    if all(sides):
        return _T("Drag to scale evenly") if stretch_state.corners_even() else _T("Drag to stretch freely")
    return _T("Drag to stretch the {axis}").format(axis=_T("width" if sides[0] else "height"))


class BAS_GZG_board_stretch(bpy.types.GizmoGroup):
    bl_idname = "BAS_GZG_board_stretch"
    bl_label = "Board Stretch Handles"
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
        if active_tool_id(context) == TRANSFORM_TOOL and board_frame_applies(context):
            return True
        # The group stops drawing, so it can no longer clear its hover caption or its handles' boxes itself.
        area = context.area
        if area is not None:
            scene_hud.clear(None, f"{_HOVER_OWNER}:{area.as_pointer()}")
            handle_screen.clear(area.as_pointer(), _SCREEN_OWNER)
        return False

    def setup(self, context: bpy.types.Context) -> None:
        self.handles: list[tuple[tuple[int, int], bpy.types.Gizmo]] = []
        for sides in _SIDES:
            gizmo = self.gizmos.new(BAS_GT_stretch_handle.bl_idname)
            gizmo.kind = "corner" if all(sides) else "edge"
            # An edge bar runs along its edge: a side edge (x side) runs along Z, a top or bottom edge along X.
            gizmo.along = Vector((0.0, 0.0, 1.0)) if sides[0] else Vector((1.0, 0.0, 0.0))
            gizmo.use_draw_modal = True
            # The Studio names the handle beside it (``_publish_hover``); Blender's operator tooltip would repeat it.
            gizmo.use_tooltip = False
            gizmo.target_set_operator("bas.board_snap_stretch").sides = sides
            gizmo.hide = True
            self.handles.append((sides, gizmo))

    def draw_prepare(self, context: bpy.types.Context) -> None:
        self._layout(context)
        self._publish_hover(context)

    def _layout(self, context: bpy.types.Context) -> None:
        selected = frame_objects(context.selected_objects)
        region, rv3d = context.region, context.region_data
        shown: set[int] = set()
        if selected and region is not None and rv3d is not None and stretch_state.shown():
            rect = union("selection", [board_rect(obj) for obj in selected])
            depth = frame_depth(selected)
            corners = [location_3d_to_region_2d(region, rv3d, Vector((x, depth, z)))
                       for x in (rect.left, rect.right) for z in (rect.bottom, rect.top)]
            visible = [point for point in corners if point is not None]
            span = (math.hypot(max(p.x for p in visible) - min(p.x for p in visible),
                               max(p.y for p in visible) - min(p.y for p in visible)) if visible else 0.0)
            scale = context.preferences.system.ui_scale
            for index, (sides, gizmo) in enumerate(self.handles):
                x = rect.center_x + sides[0] * rect.width * .5
                z = rect.center_z + sides[1] * rect.height * .5
                gizmo.matrix_basis = Matrix.Translation((x, depth, z))
                if span < STRETCH_NONE * scale or (span < STRETCH_CORNERS_ONLY * scale and not all(sides)):
                    continue
                shown.add(index)
        # Set each handle's visibility once: hiding the hovered one even for a moment drops its highlight.
        for index, (_sides, gizmo) in enumerate(self.handles):
            hide = index not in shown
            if gizmo.hide != hide:
                gizmo.hide = hide
        area = context.area
        if area is not None and region is not None and rv3d is not None:
            reach = handle_screen.REACH * context.preferences.system.ui_scale
            points = [location_3d_to_region_2d(region, rv3d, self.handles[index][1].matrix_basis.translation)
                      for index in shown]
            handle_screen.publish(area.as_pointer(), _SCREEN_OWNER,
                                  [handle_screen.box_around(((point.x, point.y),), reach)
                                   for point in points if point is not None])

    def _publish_hover(self, context: bpy.types.Context) -> None:
        area, region, rv3d = context.area, context.region, context.region_data
        if area is None or region is None or rv3d is None:
            return
        key = area.as_pointer()
        owner = f"{_HOVER_OWNER}:{key}"
        hovered = next(((sides, gizmo) for sides, gizmo in self.handles if gizmo.is_highlight and not gizmo.hide),
                       None)
        dragging = any(hud.owner == "board-snap" for hud in scene_hud.current(key))
        point = (location_3d_to_region_2d(region, rv3d, hovered[1].matrix_basis.translation)
                 if hovered is not None and not dragging else None)
        if point is None:
            scene_hud.clear(None, owner)
            return
        detail = modifier_hint(all(hovered[0]))
        caption = scene_hud.HudCaption(board_stretch_title(hovered[0]), detail=detail)
        scene_hud.publish(context, scene_hud.SceneHud(
            owner, key, caption=caption, pointer=(int(region.x + point.x), int(region.y + point.y)),
            tool=TRANSFORM_TOOL), status=False)


classes = (BAS_GZG_board_stretch,)

register, unregister = bpy.utils.register_classes_factory(classes)
