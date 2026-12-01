import math

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Euler, Matrix, Vector

from ..property.transform_tool_props import bas_transform_pro_props
from ..utils.get_gz_matrix import get_matrix, view_matrix
from ..utils.get_gz_position import get_position
from .gz import GizmoInfo


def get_color(axis):
    ui = bpy.context.preferences.themes[0].user_interface

    axis_x = ui.axis_x[:3]
    axis_y = ui.axis_y[:3]
    axis_z = ui.axis_z[:3]

    if axis == "X":
        color = axis_x
    elif axis == "Y":
        color = axis_y
    else:
        color = axis_z

    return color, color


def get_mx(axis):
    mXW, mYW, mZW, mX_d, mY_d, mZ_d = get_matrix()
    if axis == "X":
        return mXW
    elif axis == "Y":
        return mYW
    else:
        return mZW


class MoveGizmo:
    move_view_gizmo = None
    move_gizmos = {}
    move_plane_gizmos = {}

    def add_move_view_gizmo(self, context):
        tp = bas_transform_pro_props(context)
        circle = getattr(tp, "transform_gizmo_circle_size", 0.2) if tp else 0.2
        alpha = getattr(tp, "bas_tf_gizmo_alpha", 0.5) if tp else 0.5
        color = color_highlight = (0.9, 0.9, 0.9)

        gizmo = GizmoInfo(
            scale_basis=circle,
            color=color,
            color_highlight=color_highlight,
            use_draw_modal=False,
            use_event_handle_all=False,
        ).set_up(self, "GIZMO_GT_dial_3d")
        gizmo.line_width = 2
        prop = gizmo.target_set_operator("bas.transform_pro_translate", index=0)
        prop.panel_constraint = False
        prop.axis = "VIEW"
        gizmo.alpha = alpha
        self.move_view_gizmo = gizmo

    def add_move_plane_gizmo(self, axis, context):
        tp = bas_transform_pro_props(context)
        alpha = getattr(tp, "bas_tf_gizmo_alpha", 0.5) if tp else 0.5
        color, color_highlight = get_color(axis)

        gizmo = GizmoInfo(
            scale_basis=0.28,
            color=color,
            color_highlight=color_highlight,
            use_draw_modal=False,
            use_event_handle_all=False,
        )
        gz = gizmo.set_up(self, "BAS_GT_custom_move_plane_3d")
        gz.align_view = True
        gz.alpha = alpha

        prop = gz.target_set_operator("bas.transform_pro_translate", index=0)
        prop.axis = axis
        prop.panel_constraint = True

        self.move_plane_gizmos[axis] = gz

    def add_move_gizmo(self, axis, context):
        color, color_highlight = get_color(axis)
        tp = bas_transform_pro_props(context)
        arrow_len = getattr(tp, "transform_gizmo_arrow_length", 0.8) if tp else 0.8
        alpha = getattr(tp, "bas_tf_gizmo_alpha", 0.5) if tp else 0.5

        gizmo = GizmoInfo(
            scale_basis=1,
            color=color,
            color_highlight=color_highlight,
            use_draw_modal=False,
            use_event_handle_all=False,
        )

        gz = gizmo.set_up(self, "GIZMO_GT_arrow_3d")
        gz.line_width = 2
        gz.length = arrow_len
        gz.alpha = alpha

        prop = gz.target_set_operator("bas.transform_pro_translate", index=0)
        prop.panel_constraint = False
        prop.axis = axis

        self.move_gizmos[axis] = gz

    def update_gizmos_matrix(self, context):
        loc = get_position()

        tp = bas_transform_pro_props(context)
        circle = getattr(tp, "transform_gizmo_circle_size", 0.2) if tp else 0.2
        arrow_off = getattr(tp, "transform_gizmo_arrow_offset", 0.15) if tp else 0.15

        for axis, gz in self.move_gizmos.items():

            matrix = get_mx(axis)
            gz.matrix_basis = matrix

            distance = (
                context.space_data.region_3d.view_distance
                * circle
                * arrow_off
            )
            gz.matrix_offset = Matrix.Translation(Vector((0, 0, distance)))

            gz.matrix_basis.translation = loc

        for axis, gz in self.move_plane_gizmos.items():
            gz.matrix_basis = get_mx(axis)
            off = 2
            if axis == "X":
                mx_offset = Matrix.Translation(Vector((-off, off, 0.0)))
            elif axis == "Y":
                mx_offset = Matrix.Translation(Vector((off, -off, 0.0)))
            else:
                mx_offset = Matrix.Translation(Vector((-off, off, 0.0)))

            gz.matrix_offset = mx_offset
            gz.matrix_basis.translation = loc

    def update_gizmos_alpha_and_hide(self, context):
        orient_slots = context.scene.transform_orientation_slots[0].type
        tp = bas_transform_pro_props(context)
        ga = getattr(tp, "bas_tf_gizmo_alpha", 0.5) if tp else 0.5

        if orient_slots == "VIEW":
            for axis, gizmo in self.move_plane_gizmos.items():
                gizmo.hide = axis != "Z"
                gizmo.alpha = ga

            for axis, gizmo in self.move_gizmos.items():
                gizmo.hide = axis == "Z"
                gizmo.alpha = ga
        else:
            region = context.region
            region_3d = context.space_data.region_3d
            view_distance = context.space_data.region_3d.view_distance

            hide_distance = 10
            alpha_distance = 20

            angle = math.radians(90)
            angle_45 = math.radians(45)
            axis_items = {
                "X": Euler((-angle, -angle_45, 0), "YXZ"),
                "Y": Euler((angle, 0, angle_45)),
                "Z": Euler((-angle, 0, angle_45)),
            }
            for axis, gizmo in self.move_plane_gizmos.items():
                matrix = gizmo.matrix_basis
                origin_point = matrix @ Vector()
                rot_matrix = axis_items[axis].to_matrix().to_4x4()
                axis_point = matrix @ (rot_matrix @ Vector((0, 0, view_distance * 0.1)))

                a = location_3d_to_region_2d(region, region_3d, origin_point)
                b = location_3d_to_region_2d(region, region_3d, axis_point)
                if a and b:
                    distance = (a - b).length

                    gizmo.hide = distance < hide_distance
                    if distance < alpha_distance:
                        factor = (distance - hide_distance) / hide_distance
                        gizmo.alpha = ga * factor
                    else:
                        gizmo.alpha = ga

            for axis, gizmo in self.move_gizmos.items():
                matrix = gizmo.matrix_basis
                origin_point = matrix @ Vector()
                axis_point = matrix @ Vector((0, 0, view_distance * 0.1))

                a = location_3d_to_region_2d(region, region_3d, origin_point)
                b = location_3d_to_region_2d(region, region_3d, axis_point)
                if a and b:
                    distance = (a - b).length

                    gizmo.hide = distance < hide_distance
                    if distance < alpha_distance:
                        factor = (distance - hide_distance) / hide_distance
                        gizmo.alpha = ga * factor
                        axis_s = ["X", "Y", "Z"]
                        axis_s.remove(axis)
                        for ax in axis_s:
                            pz = self.move_plane_gizmos[ax]
                            pz.hide = gizmo.hide
                            pz.alpha = gizmo.alpha
                    else:
                        gizmo.alpha = ga

    def update_view_move_gizmo_matrix(self, context):
        res = view_matrix(context)
        q = res[2]

        loc = get_position()

        gizmo = self.move_view_gizmo

        gizmo.matrix_basis = Matrix.LocRotScale(Vector((0, 0, 0)), q, Vector((1, 1, 1)))
        gizmo.matrix_basis.translation = loc


class BAS_GZG_transform_pro(bpy.types.GizmoGroup, MoveGizmo):
    bl_idname = "BAS_GZG_transform_pro"
    bl_label = "Transform Pro"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        obj = context.object
        if not obj:
            return False
        if len(context.selected_objects) == 0:
            return False

        if obj.mode not in {"OBJECT", "EDIT"}:
            return False
        tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
        if not tool or tool.idname != "bas.transform_pro":
            return False

        tp = bas_transform_pro_props(context)
        if tp and not getattr(tp, "transform_gizmo_show", True):
            return False

        return True

    def setup(self, context):
        self.move_gizmos = {}
        self.move_plane_gizmos = {}

        self.add_move_view_gizmo(context)
        self.add_move_gizmo("X", context)
        self.add_move_gizmo("Y", context)
        self.add_move_gizmo("Z", context)

        self.add_move_plane_gizmo("X", context)
        self.add_move_plane_gizmo("Y", context)
        self.add_move_plane_gizmo("Z", context)

        self.refresh(context)

    def draw_prepare(self, context):
        self.refresh(context)

    def refresh(self, context):
        if getattr(context, "region_data", None) is None:
            return
        self.update_gizmos_matrix(context)
        self.update_view_move_gizmo_matrix(context)
        self.update_gizmos_alpha_and_hide(context)


classes = (BAS_GZG_transform_pro,)

register, unregister = bpy.utils.register_classes_factory(classes)


def update_gzg_pref(self, context):
    try:
        unregister()
    except Exception:
        pass

    register()
