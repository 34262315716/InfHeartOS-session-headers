"""按视图方向紧凑排布选中物体（无间隔）。"""
from __future__ import annotations

import math

import bpy
from bpy.props import EnumProperty

from ..i18n import OPS_TCTX
from .measure import Measure, MeasureObjects
from .view_axis import screen_relevant_direction_3d_axis

_AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}

_PACK_MODE_ITEMS = (
    ("ROW", "Horizontal Pack", "Pack tightly along screen horizontal axis"),
    ("COLUMN", "Vertical Pack", "Pack tightly along screen vertical axis"),
    ("GRID", "Grid Pack", "Pack into a near-square grid with no gaps"),
)

_CROSS_AXIS_ALIGN_ITEMS = (
    ("TOP_LEFT", "Top Left", "Align to the top-left of the selection bounds in screen space"),
    ("NONE", "None", "Skip cross-axis alignment"),
    ("MIN", "Min", "Align to Min Point"),
    ("CENTER", "Center", "Center Align"),
    ("MAX", "Max", "Align to Max Point"),
)

_OPS_ENUM_KW = {"translation_context": OPS_TCTX}


def _axis_letter(axis_name: str) -> str:
    return axis_name[-1]


def _move_min_on_axis(obj: bpy.types.Object, measure: Measure, axis_idx: int, target_min: float) -> None:
    delta = target_min - measure.min[axis_idx]
    if delta != 0.0:
        obj.location[axis_idx] += delta


def _move_max_on_axis(obj: bpy.types.Object, measure: Measure, axis_idx: int, target_max: float) -> None:
    delta = target_max - measure.max[axis_idx]
    if delta != 0.0:
        obj.location[axis_idx] += delta


def _pack_along_axis(
    items: list[Measure],
    axis_idx: int,
    *,
    positive: bool,
    start_coord: float,
    context: bpy.types.Context,
) -> None:
    cursor = start_coord
    for item in items:
        obj = context.scene.objects[item.name]
        if positive:
            _move_min_on_axis(obj, item, axis_idx, cursor)
            cursor += item.dimensions[axis_idx]
        else:
            _move_max_on_axis(obj, item, axis_idx, cursor)
            cursor -= item.dimensions[axis_idx]
        context.view_layer.update()


def _sort_items_by_axis(items: list[Measure], axis_idx: int, *, ascending: bool) -> list[Measure]:
    return sorted(items, key=lambda m: m.center[axis_idx], reverse=not ascending)


def _align_items_on_axis(
    items: list[Measure],
    measures: MeasureObjects,
    axis_idx: int,
    method: str,
    context: bpy.types.Context,
    *,
    top_left_use_max: bool,
) -> None:
    if method == "NONE":
        return

    if method == "TOP_LEFT":
        target = measures.max[axis_idx] if top_left_use_max else measures.min[axis_idx]
        for item in items:
            obj = context.scene.objects[item.name]
            if top_left_use_max:
                _move_max_on_axis(obj, item, axis_idx, target)
            else:
                _move_min_on_axis(obj, item, axis_idx, target)
            context.view_layer.update()
        return

    loc_items = (measures.min, measures.center, measures.max)
    item_locs = ("MIN", "CENTER", "MAX")
    target = loc_items[item_locs.index(method)][axis_idx]

    for item in items:
        obj = context.scene.objects[item.name]
        from_coord = (item.min, item.center, item.max)[item_locs.index(method)][axis_idx]
        delta = target - from_coord
        if delta != 0.0:
            obj.location[axis_idx] += delta
            context.view_layer.update()


def _align_depth_to_active(
    context: bpy.types.Context,
    depth_idx: int,
) -> None:
    context.view_layer.update()
    dep = context.evaluated_depsgraph_get()
    dep_objs = [obj.evaluated_get(dep) for obj in context.selected_objects]
    measures = MeasureObjects(dep_objs)
    names = [m.name for m in measures]
    if context.active_object and context.active_object.name in names:
        active_name = context.active_object.name
    else:
        active_name = names[0]

    active_center = next(m.center[depth_idx] for m in measures if m.name == active_name)

    for item in measures:
        obj = context.scene.objects[item.name]
        delta = active_center - item.center[depth_idx]
        if delta != 0.0:
            obj.location[depth_idx] += delta
            context.view_layer.update()


class BAS_OT_pack_object(bpy.types.Operator):
    """按视图方向紧凑排布选中画板物体（无间隔）。"""

    bl_idname = "bas.pack_object"
    bl_label = "Pack Objects by View"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    pack_mode: EnumProperty(
        name="Pack Mode",
        items=_PACK_MODE_ITEMS,
        **_OPS_ENUM_KW,
    )

    cross_axis_align: EnumProperty(
        name="Cross Axis Align",
        description="Align objects on the perpendicular screen axis before packing in a row or column",
        items=_CROSS_AXIS_ALIGN_ITEMS,
        default="TOP_LEFT",
        **_OPS_ENUM_KW,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if len(context.selected_objects) < 2:
            return False
        area = context.area
        if area is None or area.type != "VIEW_3D":
            return False
        space = context.space_data
        if space is None or getattr(space, "region_3d", None) is None:
            return False
        return True

    def invoke(self, context: bpy.types.Context, event):
        del event
        bpy.ops.ed.undo_push(message="Push Undo")
        return self.execute(context)

    def draw(self, context):
        del context
        layout = self.layout
        col = layout.column(align=True)
        col.prop(self, "pack_mode", expand=True)
        if self.pack_mode in {"ROW", "COLUMN"}:
            layout.separator()
            layout.row(align=True).prop(self, "cross_axis_align", expand=True)

    def execute(self, context: bpy.types.Context):
        context.view_layer.update()

        dep = context.evaluated_depsgraph_get()
        dep_objs = [obj.evaluated_get(dep) for obj in context.selected_objects]
        measures = MeasureObjects(dep_objs)
        items = list(measures)

        if len(items) < 2:
            self.report({"WARNING"}, "紧凑排布需要至少选择两个物体")
            return {"CANCELLED"}

        (x, _), (y, _) = screen_relevant_direction_3d_axis(context)
        hx = _axis_letter(x)
        vy = _axis_letter(y)
        pos_h = not x.startswith("-")
        pos_v = not y.startswith("-")

        depth_letter = ({"X", "Y", "Z"} - {hx, vy}).pop()
        hx_idx = _AXIS_INDEX[hx]
        vy_idx = _AXIS_INDEX[vy]
        depth_idx = _AXIS_INDEX[depth_letter]

        if self.pack_mode == "ROW":
            ordered = _sort_items_by_axis(items, hx_idx, ascending=pos_h)
            _align_items_on_axis(
                ordered, measures, vy_idx, self.cross_axis_align, context,
                top_left_use_max=pos_v,
            )
            start = measures.min[hx_idx] if pos_h else measures.max[hx_idx]
            _pack_along_axis(ordered, hx_idx, positive=pos_h, start_coord=start, context=context)
        elif self.pack_mode == "COLUMN":
            ordered = _sort_items_by_axis(items, vy_idx, ascending=not pos_v)
            _align_items_on_axis(
                ordered, measures, hx_idx, self.cross_axis_align, context,
                top_left_use_max=not pos_h,
            )
            start = measures.max[vy_idx] if pos_v else measures.min[vy_idx]
            _pack_along_axis(ordered, vy_idx, positive=not pos_v, start_coord=start, context=context)
        elif self.pack_mode == "GRID":
            self._pack_grid(items, measures, hx_idx, vy_idx, pos_h, pos_v, context)
        else:
            self.report({"ERROR"}, f"未知模式: {self.pack_mode}")
            return {"CANCELLED"}

        _align_depth_to_active(context, depth_idx)
        context.view_layer.update()
        return {"FINISHED"}

    @staticmethod
    def _pack_grid(
        items: list[Measure],
        measures: MeasureObjects,
        hx_idx: int,
        vy_idx: int,
        pos_h: bool,
        pos_v: bool,
        context: bpy.types.Context,
    ) -> None:
        count = len(items)
        cols = max(1, math.ceil(math.sqrt(count)))

        h_cursor = measures.min[hx_idx] if pos_h else measures.max[hx_idx]
        v_row_top = measures.max[vy_idx] if pos_v else measures.min[vy_idx]

        for row_start in range(0, count, cols):
            row_items = items[row_start : row_start + cols]
            row_h = h_cursor

            for item in row_items:
                obj = context.scene.objects[item.name]
                if pos_h:
                    _move_min_on_axis(obj, item, hx_idx, row_h)
                    row_h += item.dimensions[hx_idx]
                else:
                    _move_max_on_axis(obj, item, hx_idx, row_h)
                    row_h -= item.dimensions[hx_idx]

                if pos_v:
                    _move_max_on_axis(obj, item, vy_idx, v_row_top)
                else:
                    _move_min_on_axis(obj, item, vy_idx, v_row_top)

                context.view_layer.update()

            row_height = max(item.dimensions[vy_idx] for item in row_items)
            if pos_v:
                v_row_top -= row_height
            else:
                v_row_top += row_height
