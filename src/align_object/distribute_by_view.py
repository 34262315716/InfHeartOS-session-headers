from __future__ import annotations

import bpy

from .view_axis import screen_relevant_direction_3d_axis

_AXIS_INDEX = {"X": "0", "Y": "1", "Z": "2"}


def _axis_letter(axis_name: str) -> str:
    return axis_name[-1]


def can_distribute_by_view(context: bpy.types.Context) -> bool:
    return len(context.selected_objects) >= 2


def get_distribute_by_view_ops_kwargs(context: bpy.types.Context, horizontal: bool) -> dict:
    """按视图方向预设 bas.align_object（DISTRIBUTION）参数，供工具栏 invoke。"""
    if len(context.selected_objects) < 2:
        return {}

    x_axis, y_axis = screen_relevant_direction_3d_axis(context)
    axis_tuple = y_axis if horizontal else x_axis
    axis_letter = _axis_letter(axis_tuple[0])
    sort_axis = _AXIS_INDEX.get(axis_letter, "0")

    return {
        "align_mode": "DISTRIBUTION",
        "distribution_sorted_axis": sort_axis,
        "distribution_mode": "FIXED",
        "distribution_adjustment_value": 1.0,
        "align_location_axis": {axis_letter},
    }
