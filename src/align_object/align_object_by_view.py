import bpy
from types import SimpleNamespace
from bpy.props import EnumProperty

from .to_align import ToAlign
from .view_axis import screen_relevant_direction_3d_axis
from ..i18n import PROP_TCTX, DEFAULT_TCTX


class BAS_OT_object_align_by_view(bpy.types.Operator):
    bl_idname = "bas.object_align_by_view"
    bl_label = "Object Align by View"
    bl_options = {"REGISTER", "UNDO"}

    align_mode: EnumProperty(
        name="Align Mode",
        items=[
            ("Align_Left_Up", "Top Left", ""),
            ("Align_Up", "Up", ""),
            ("Align_Right_Up", "Top Right", ""),
            ("Align_Left", "Left", ""),
            ("Align_Center", "Center", ""),
            ("Align_Right", "Right", ""),
            ("Align_Left_Down", "Bottom Left", ""),
            ("Align_Down", "Down", ""),
            ("Align_Right_Down", "Bottom Right", ""),
        ],
        translation_context=DEFAULT_TCTX,
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.matrix_dict = None

    @classmethod
    def description(cls, context, properties):
        prop = properties.bl_rna.properties.get("align_mode")
        if prop:
            for i in prop.enum_items:
                if i.identifier == properties.align_mode:
                    return i.name
        return cls.bl_label

    @classmethod
    def poll(cls, context):
        if not context.selected_objects:
            return False
        area = context.area
        if area is None or area.type != "VIEW_3D":
            return False
        space = context.space_data
        if space is None or getattr(space, "region_3d", None) is None:
            return False
        return True

    def draw(self, context):
        column = self.layout.column(align=True)
        column.prop(self, "align_mode", expand=True)

    @staticmethod
    def draw_nine_square_box(layout: bpy.types.UILayout, icon_only=True):
        col = layout.column(align=True)

        row = col.row(align=True)
        BAS_OT_object_align_by_view._item_(row, "Align_Left_Up", icon_only)
        BAS_OT_object_align_by_view._item_(row, "Align_Up", icon_only)
        BAS_OT_object_align_by_view._item_(row, "Align_Right_Up", icon_only)

        row = col.row(align=True)
        BAS_OT_object_align_by_view._item_(row, "Align_Left", icon_only)
        BAS_OT_object_align_by_view._item_(row, "Align_Center", icon_only)
        BAS_OT_object_align_by_view._item_(row, "Align_Right", icon_only)

        row = col.row(align=True)
        BAS_OT_object_align_by_view._item_(row, "Align_Left_Down", icon_only)
        BAS_OT_object_align_by_view._item_(row, "Align_Down", icon_only)
        BAS_OT_object_align_by_view._item_(row, "Align_Right_Down", icon_only)

    @staticmethod
    def _item_(layout: bpy.types.UILayout, identifier, icon_only=True):
        layout.operator(
            BAS_OT_object_align_by_view.bl_idname,
            icon="BLANK1",
            text="" if icon_only else identifier.replace("Align_", "").replace("_", " "),
        ).align_mode = identifier

    def invoke(self, context, event):
        del event
        bpy.ops.ed.undo_push(message="Push Undo")
        self.matrix_dict = {
            obj.name: obj.matrix_world.copy() for obj in context.selected_objects
        }
        return self.execute(context)

    def execute(self, context):
        context.view_layer.update()
        for obj in context.selected_objects:
            obj.matrix_world = self.matrix_dict[obj.name]
            context.view_layer.update()
        context.view_layer.update()
        args = self.get_ops_args(context)
        args.pop("align_mode", None)

        # SimpleNamespace 无 RNA 默认；未在 get_ops_args 中出现的轴与 MP7 一致用 CENTER。
        for _k in ("align_x_method", "align_y_method", "align_z_method"):
            if _k not in args:
                args[_k] = "CENTER"

        # 直接调用对齐：部分环境下 bpy.ops.bas.align_object 对自定义 RNA 关键字转换失败。
        align_props = SimpleNamespace(**args)
        ToAlign.align_to_align(align_props, context)

        context.view_layer.update()
        return {"FINISHED"}

    def get_ops_args(self, context):
        (x, x_), (y, y_) = screen_relevant_direction_3d_axis(context)
        axis_items = {
            "Align_Left_Up": {x_, y},
            "Align_Up": {y},
            "Align_Right_Up": {x, y},
            "Align_Left": {x_},
            "Align_Right": {x},
            "Align_Left_Down": {x_, y_},
            "Align_Down": {y_},
            "Align_Right_Down": {x, y},
            "Align_Center": {"X", "Y", "Z"},
        }
        axis = axis_items[self.align_mode]
        args: dict = {"align_mode": "ALIGN"}

        for i in axis:
            value = "MIN" if len(i) >= 2 else "MAX"
            if self.align_mode == "Align_Center":
                value = "CENTER"
            args[f"align_{i[-1].lower()}_method"] = value
        args["align_location_axis"] = {i[-1] for i in axis}
        args["align_location"] = True
        return args
