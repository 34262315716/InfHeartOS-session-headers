from __future__ import annotations

import bpy

from .view_axis import screen_relevant_direction_3d_axis


def get_center_align_by_view_ops_kwargs(context: bpy.types.Context, horizontal: bool) -> dict:
    """按视图方向预设 bas.align_object 居中对齐参数（移植 MP7 draw_center_align）。"""
    (x, _), (y, _) = screen_relevant_direction_3d_axis(context)
    # 水平居中沿屏幕 x 轴，垂直居中沿屏幕 y 轴（与左/右、上/下对齐组一致）
    axis_letter = x[-1] if horizontal else y[-1]
    return {
        "align_mode": "ALIGN",
        "align_location": True,
        "align_x_method": "CENTER",
        "align_y_method": "CENTER",
        "align_z_method": "CENTER",
        "align_location_axis": {axis_letter},
    }
