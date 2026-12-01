from dataclasses import dataclass
from itertools import product
import math

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Matrix, Vector

from ._runtime import ALIGN_OBJ, ALIGN_OBJS, SCENE_OBJS
from ..i18n import _T
from ..utils import get_pref, handle_screen, scene_hud
from ..utils.get_gz_matrix import local_matrix, up_rotation
from ..utils.board_mode import is_board_view
from ..utils.corner_handle import arrow_frame, world_per_pixel
from ..utils.handle_layout import raise_arrow
from ..utils.scene_tools import AUTO_TOOLS, TRANSFORM_TOOL
from .utils.gz import GizmoInfo
from .custom_gizmo import BAS_GT_raise_arrow
from ..utils import stretch_state
from .utils.obj_bbox import AlignObjects, C_OBJECT_TYPE_HAS_BBOX, cached_accurate_align_object

@dataclass(frozen=True)
class MainHandles:
    """Where the ring and the raise arrow are on screen (region pixels) at the last redraw."""
    top: tuple[float, float]
    ring: tuple[tuple[float, float], ...]
    arrow: tuple[tuple[float, float], tuple[float, float]] | None


# Per region pointer; ``place_tool/stretch_gzg.py`` reads it.
MAIN_HANDLES: dict[int, MainHandles] = {}
# This group's name in ``utils/handle_screen.py``.
_SCREEN_OWNER = "place"
# The rotate ring's arc (``gizmo_shapes`` "gz_shape_ROTATE"): its mid radius and ends, in gizmo units and degrees.
_RING_RADIUS = .94
_RING_ARC = (-175.0, -5.0)


class BAS_GZG_place_tool(bpy.types.GizmoGroup):
    bl_label = "BAS Place Tool Widget"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    set_axis_gzs = {}

    @classmethod
    def poll(cls, context):
        if cls._poll(context):
            return True
        # The group stops drawing, so it can no longer clear what it published.
        if context.area is not None:
            handle_screen.clear(context.area.as_pointer(), _SCREEN_OWNER)
        return False

    @staticmethod
    def _poll(context) -> bool:
        obj = context.object
        if not obj:
            return False
        if obj.mode != "OBJECT":
            return False
        tool = context.workspace.tools.from_space_view3d_mode("OBJECT", create=False)
        if not tool or getattr(tool, "idname", "") not in AUTO_TOOLS:
            return False
        # Board mode has its own frame (``transform_tool/board_handle.py``, ``board_stretch_gzg.py``).
        if is_board_view(context.region_data):
            return False
        return bool(obj.select_get() and obj.type in C_OBJECT_TYPE_HAS_BBOX)

    def setup(self, context):
        self.add_rotate_gz(context)
        self.add_raise_gz(context)
        self.correct_gz_loc(context)
        self.add_set_axis_gz(context)

        self.refresh(context)

    def remove_set_axis_gz(self):
        if len(self.set_axis_gzs) == 0:
            return
        for gz in self.set_axis_gzs:
            self.gizmos.remove(gz)
        self.set_axis_gzs.clear()

    def add_set_axis_gz(self, context):
        if len(self.set_axis_gzs) != 0:
            return

        prefs = get_pref().bas_place_tool_prefs
        gzObject = GizmoInfo(
            scale_basis=prefs.gz.scale_basis,
            color=prefs.bbox.color[:3],
        )

        def add_axis_gz(axis, invert):
            gz = gzObject.set_up(self, "GIZMO_GT_arrow_3d")
            prop = gz.target_set_operator("bas.set_place_axis")
            prop.axis = axis
            prop.invert_axis = invert
            pref = get_pref()
            gz.alpha = getattr(pref, "bas_place_tool_gizmo_alpha", 0.5)
            return gz

        from .tool import resolve_place_axis
        prop = context.scene.bas_place_tool
        exist_axis, exist_invert = resolve_place_axis(context)

        set_axis_gzs = {}
        for axis, invert in product(["X", "Y", "Z"], [False, True]):
            gz = add_axis_gz(axis, invert)
            pref = get_pref()
            gz.alpha = getattr(pref, "bas_place_tool_gizmo_alpha", 0.5)
            gz.color_highlight = gz.color
            if axis == exist_axis and invert == exist_invert:
                gz.color_highlight = gz.color = list(i * 1.3 for i in gz.color)
            set_axis_gzs[(axis, invert)] = gz

        self.set_axis_gzs = set_axis_gzs
        self.update_set_axis_gizmo_matrix(context)

    def add_rotate_gz(self, context):
        prefs = get_pref().bas_place_tool_prefs
        color = prefs.gz.color
        gzObject = GizmoInfo(
            scale_basis=prefs.gz.scale_basis,
            color=color,
            color_highlight=color,
        )

        self.rotate_gz = gzObject.set_up(self, "BAS_GT_custom_rotate_z_3d")
        pref = get_pref()
        self.rotate_gz.alpha = getattr(pref, "bas_place_tool_gizmo_alpha", 0.5)
        prop = self.rotate_gz.target_set_operator("bas.rotate_object", index=0)
        prop.axis = "Z"

    def add_raise_gz(self, context):
        """An arrow on the selection's up face, along its up axis, in the rotate ring's colour: drag it to move
        along that axis (Ctrl snaps); Alt+click picks the axis (``bas.show_place_axis``)."""
        prefs = get_pref().bas_place_tool_prefs
        gzObject = GizmoInfo(
            scale_basis=prefs.gz.scale_basis,
            color=prefs.gz.color,
            color_highlight=prefs.gz.color,
        )
        self.raise_gz = gzObject.set_up(self, BAS_GT_raise_arrow.bl_idname)
        self.raise_gz.alpha = getattr(get_pref(), "bas_place_tool_gizmo_alpha", 0.5)
        prop = self.raise_gz.target_set_operator("bas.transform_pro_translate", index=0)
        prop.axis = "Z"
        prop.panel_constraint = False
        prop.along_up = True

    def correct_gz_loc(self, context):
        """每帧按当前变换重算枢轴，避免旋转/缩放后仍用旧的 SCENE_OBJS / ALIGN_OBJS 导致下次移动抽搐。"""
        if not hasattr(self, "rotate_gz"):
            return

        from .tool import resolve_place_axis
        ob = context.object
        axis, invert = resolve_place_axis(context, ob)

        self.rotate_gz.matrix_basis = ob.matrix_world.normalized()
        if hasattr(self, "raise_gz"):
            self.raise_gz.matrix_basis = Matrix.Translation(ob.matrix_world.translation)

        sel = [o for o in context.selected_objects if o.type in C_OBJECT_TYPE_HAS_BBOX]
        if not sel:
            return

        try:
            # +Z turned onto the up axis: the ring lies across it and the raise arrow points along it.
            q = up_rotation(context, ob)

            if len(sel) == 1:
                obj_A = cached_accurate_align_object(sel[0])
                SCENE_OBJS[sel[0].name] = obj_A
                ALIGN_OBJ["active_name"] = sel[0].name

                pos = obj_A.get_axis_center(axis, not invert, is_local=False)
                mx = Matrix.LocRotScale(pos, q, Vector((1, 1, 1)))
                self.rotate_gz.matrix_basis = mx
            else:
                objs = [cached_accurate_align_object(o) for o in sel]
                objs_A = AlignObjects(objs)
                ALIGN_OBJ["active_name"] = ob.name
                for a in objs:
                    SCENE_OBJS[a.obj.name] = a

                pos = objs_A.get_axis_center(axis, not invert)
                mx = Matrix.LocRotScale(pos, q, Vector((1, 1, 1)))
                self.rotate_gz.matrix_basis = mx

                ALIGN_OBJS["bbox_pts"] = objs_A.get_bbox_pts()
                ALIGN_OBJS["center"] = objs_A.get_bbox_center()
                ALIGN_OBJS["top"] = pos
                ALIGN_OBJS["bottom"] = objs_A.get_axis_center(axis, invert)
                ALIGN_OBJS["size"] = objs_A.size
            if hasattr(self, "raise_gz"):
                # The raise arrow stands on the up face and points along the up axis (``BAS_GT_raise_arrow``).
                self.raise_gz.matrix_basis = mx
            self._publish_main(context, mx)

        except ReferenceError:
            pass

    def _publish_main(self, context, frame: Matrix) -> None:
        """Record where the ring and the raise arrow are on screen; the stretch handles keep clear of them."""
        region, rv3d = context.region, context.region_data
        top = frame.translation
        top_2d = location_3d_to_region_2d(region, rv3d, top) if region is not None and rv3d is not None else None
        if top_2d is None:
            return
        preferences = context.preferences
        ui_scale = preferences.system.ui_scale
        # World units per gizmo unit at the top: Blender draws 3D gizmos at a constant screen size.
        unit = (world_per_pixel(context, top) * ui_scale * preferences.view.gizmo_size
                * get_pref().bas_place_tool_prefs.gz.scale_basis)

        def project(point: Vector) -> tuple[float, float] | None:
            projected = location_3d_to_region_2d(region, rv3d, point)
            return (projected.x, projected.y) if projected is not None else None

        steps = 24
        arc = [math.radians(_RING_ARC[0] + (_RING_ARC[1] - _RING_ARC[0]) * index / steps) for index in range(steps + 1)]
        ring = [project(frame @ (Vector((math.cos(angle), math.sin(angle), 0.0)) * _RING_RADIUS * unit))
                for angle in arc]
        ring = [point for point in ring if point is not None]
        frame_2d = arrow_frame(context, top, frame.to_3x3() @ Vector((0.0, 0.0, 1.0)))
        arrow = raise_arrow(*frame_2d, ui_scale)[:2] if frame_2d is not None else None
        MAIN_HANDLES[region.as_pointer()] = MainHandles((top_2d.x, top_2d.y), tuple(ring), arrow)

    def _publish_screen(self, context) -> None:
        """Tell the Studio where the shown ring and arrow are, so its surfaces leave them reachable."""
        area, region = context.area, context.region
        if area is None or region is None:
            return
        main = MAIN_HANDLES.get(region.as_pointer())
        shown = []
        if main is not None:
            reach = handle_screen.REACH * context.preferences.system.ui_scale
            if not self.rotate_gz.hide and main.ring:
                shown.append(handle_screen.box_around(main.ring, reach))
            if main.arrow is not None and hasattr(self, "raise_gz") and not self.raise_gz.hide:
                shown.append(handle_screen.box_around(main.arrow, reach))
        handle_screen.publish(area.as_pointer(), _SCREEN_OWNER, [box for box in shown if box is not None])

    def refresh(self, context):
        if not hasattr(self, "rotate_gz"):
            return

        prop = context.scene.bas_place_tool

        axis_gzs = getattr(self, "set_axis_gzs", None)
        if axis_gzs:
            for gz in axis_gzs.values():
                gz.hide = not prop.setting_axis

        if context.object:
            self.correct_gz_loc(context)

        self.update_set_axis_gizmo_matrix(context)

        # A running stretch leaves only the box's handles (``place_tool/stretch_gzg.py``).
        stretching = stretch_state.exclusive()
        if hasattr(self, "raise_gz"):
            self.raise_gz.hide = prop.setting_axis or stretching
        self.rotate_gz.hide = prop.setting_axis or stretching or [
            o.type for o in context.selected_objects
        ] == ["LIGHT"]

    def draw_prepare(self, context):
        self.refresh(context)
        self._publish_screen(context)
        self._publish_hover(context)

    def _publish_hover(self, context):
        """Name what the hovered handle does beside it; the Studio draws the words."""
        area, region, rv3d = context.area, context.region, context.region_data
        if area is None or region is None or rv3d is None or not hasattr(self, "rotate_gz"):
            return
        key = area.as_pointer()
        owner = f"place-hover:{key}"
        handles = [(self.rotate_gz, _T("Drag to rotate"), _T("Shift+drag duplicates first"))]
        if hasattr(self, "raise_gz"):
            handles.append((self.raise_gz, _T("Drag to raise or lower"), _T("Shift+drag duplicates first")))
        hovered = next(((gizmo, title, detail) for gizmo, title, detail in handles
                        if gizmo.is_highlight and not gizmo.hide), None)
        dragging = any(hud.owner == "place" for hud in scene_hud.current(key))
        point = (location_3d_to_region_2d(region, rv3d, hovered[0].matrix_basis.translation)
                 if hovered is not None and not dragging else None)
        if point is None:
            scene_hud.clear(None, owner)
            return
        caption = scene_hud.HudCaption(hovered[1], detail=hovered[2])
        scene_hud.publish(context, scene_hud.SceneHud(
            owner, key, caption=caption, pointer=(int(region.x + point.x), int(region.y + point.y)),
            tool=TRANSFORM_TOOL), status=False)

    def invoke_prepare(self, context, gizmo):
        self.refresh(context)

    def update_set_axis_gizmo_matrix(self, context):
        axis_gzs = getattr(self, "set_axis_gzs", None)
        if not axis_gzs or not context.object:
            return

        sel = [o for o in context.selected_objects if o.type in C_OBJECT_TYPE_HAS_BBOX]
        if len(sel) > 1 and ALIGN_OBJS.get("center") is not None:
            pos = ALIGN_OBJS["center"]
        else:
            active_name = ALIGN_OBJ.get("active_name")
            obj_A = SCENE_OBJS.get(active_name) if active_name else None
            if obj_A:
                try:
                    pos = obj_A.get_bbox_center(is_local=False)
                except ReferenceError:
                    return
            else:
                pos = context.object.matrix_world.translation

        x, y, z, xD, yD, zD = local_matrix(context.object, reverse_zD=True)

        for (axis, invert), gz in axis_gzs.items():
            if axis == "X":
                q = x if not invert else xD
            elif axis == "Y":
                q = y if not invert else yD
            elif axis == "Z":
                q = z if not invert else zD
            else:
                q = z

            scale = Vector((2, 2, 2))

            mx = Matrix.LocRotScale(pos, q, scale)
            gz.matrix_basis = mx


classes = (BAS_GZG_place_tool,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in classes:
        bpy.utils.unregister_class(cls)


def update_gzg_pref(self, context):
    unregister()
    register()
