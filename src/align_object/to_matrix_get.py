"""组合位置/旋转/缩放矩阵（自 MP7 object_ways/to_matrix.get_matrix）。"""
import bpy
from mathutils import Euler, Matrix, Vector

from .math_matrix import location_to_matrix, rotation_to_matrix, scale_to_matrix


def get_matrix(
    ops: bpy.types.Operator,
    obj_matrix: Matrix,
    to: Matrix,
) -> Matrix:
    lo, ro, so = obj_matrix.decompose()

    lx, ly, lz = lo
    rx, ry, rz = ro.to_euler("XYZ")
    sx, sy, sz = so

    loc_t, rot_t, sc_t = to.decompose()
    tx, ty, tz = loc_t
    rot_x, rot_y, rot_z = rot_t.to_euler("XYZ")
    tsx, tsy, tsz = sc_t

    if ops.align_location:
        x = "X" in ops.align_location_axis
        y = "Y" in ops.align_location_axis
        z = "Z" in ops.align_location_axis
        loc = location_to_matrix(
            Vector(
                (
                    tx if x else lx,
                    ty if y else ly,
                    tz if z else lz,
                )
            )
        )
    else:
        loc = location_to_matrix(lo)

    if ops.align_rotation:
        x = "X" in ops.align_rotation_axis
        y = "Y" in ops.align_rotation_axis
        z = "Z" in ops.align_rotation_axis
        rot = rotation_to_matrix(
            Euler(
                (
                    rot_x if x else rx,
                    rot_y if y else ry,
                    rot_z if z else rz,
                ),
                "XYZ",
            )
        )
    else:
        rot = rotation_to_matrix(ro.to_euler("XYZ"))

    if ops.align_scale:
        x = "X" in ops.align_scale_axis
        y = "Y" in ops.align_scale_axis
        z = "Z" in ops.align_scale_axis

        scale = scale_to_matrix(
            Vector(
                (
                    tsx if x else sx,
                    tsy if y else sy,
                    tsz if z else sz,
                )
            )
        )
    else:
        scale = scale_to_matrix(so)
    return loc @ rot @ scale
