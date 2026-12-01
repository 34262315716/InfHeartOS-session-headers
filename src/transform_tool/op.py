from math import radians

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatVectorProperty
from mathutils import Quaternion

from ..property.transform_tool_props import bas_transform_pro_props
from ..utils.get_gz_matrix import up_rotation
from ..utils.ime_event import is_ime_event
from .board_drag import board_drag_applies
from ..i18n import PROP_TCTX, DEFAULT_TCTX


class BAS_OT_transform_pro_translate(bpy.types.Operator):
    bl_idname = "bas.transform_pro_translate"
    bl_label = "Transform Pro Translate"
    bl_description = "Transform Pro Translate"

    axis: EnumProperty(
        name="Axis",
        description="Axis",
        items=[
            ("X", "X", "", "", 0),
            ("Y", "Y", "", "", 1),
            ("Z", "Z", "", "", 2),
            ("VIEW", "View", "", "", 3),
        ],
        default="VIEW",
        translation_context=DEFAULT_TCTX,
    )
    panel_constraint: BoolProperty(name="Lock Movement on This Axis", default=False, translation_context=PROP_TCTX)
    # The raise arrow: move along the active object's up axis (Alt+click picks it) instead of world Z.
    along_up: BoolProperty(name="Along the Up Axis", default=False, options={"HIDDEN", "SKIP_SAVE"}, translation_context=PROP_TCTX)
    matrix_basis: FloatVectorProperty(size=(4, 4), subtype="MATRIX")
    move_event_count = None

    @property
    def constraint_axis(self):
        constraint_axis_dict = {
            "X": (True, False, False),
            "Y": (False, True, False),
            "Z": (False, False, True),
            "VIEW": (False, False, False),
        }
        axis_set = constraint_axis_dict[self.axis]
        if self.panel_constraint and axis_set != (True, True, True):
            axis_set = (not axis_set[0], not axis_set[1], not axis_set[2])
        return axis_set

    def get_translate_ops_args(self, context):
        transform_pivot_point = context.scene.tool_settings.transform_pivot_point
        orientation = context.window.scene.transform_orientation_slots[0].type

        trans_args = {
            "mode": "TRANSLATION",
            "release_confirm": True,
            "constraint_axis": self.constraint_axis,
        }

        if transform_pivot_point == "INDIVIDUAL_ORIGINS":
            ...
        else:
            if orientation == "NORMAL":
                if self.axis in ("X", "Y", "Z"):
                    trans_args["orient_axis"] = self.axis
                trans_args["orient_type"] = "NORMAL"
        if self.along_up and context.object is not None:
            # A custom orientation whose Z is the up axis: the drag stays on the line the arrow points along.
            # Several objects move together along the active one's, as the arrow shows.
            trans_args.update(orient_type="GLOBAL", orient_matrix_type="GLOBAL",
                              orient_matrix=up_rotation(context, context.object).to_matrix(),
                              constraint_axis=(False, False, True))
        return trans_args

    def translate(self, context, is_copy_mode=None):
        """is_copy_mode: None (move only) | 'COPY' | 'INSTANCE' (scene duplicate enum)."""
        trans_args = self.get_translate_ops_args(context)

        if is_copy_mode:
            trans_args.pop("mode", None)
            bpy.ops.object.duplicate_move(
                "INVOKE_DEFAULT",
                OBJECT_OT_duplicate={
                    "linked": is_copy_mode == "INSTANCE",
                    "mode": "TRANSLATION",
                },
                TRANSFORM_OT_translate=trans_args,
            )
        else:
            bpy.ops.transform.transform("INVOKE_DEFAULT", **trans_args)

    def translate_mesh_extrude(self, context):
        orientation = context.window.scene.transform_orientation_slots[0].type
        args = {"constraint_axis": self.constraint_axis, "release_confirm": True}
        if orientation == "NORMAL":
            args["orient_type"] = "NORMAL"
        bpy.ops.mesh.extrude_context_move(
            "INVOKE_DEFAULT",
            MESH_OT_extrude_context={"use_normal_flip": False, "mirror": False},
            TRANSFORM_OT_translate=args,
        )

    def scale(self, context, event):
        if self.axis in ("VIEW",):
            context.window.cursor_warp(event.mouse_x + 200, event.mouse_y + 0)
            bpy.ops.mesh.inset("INVOKE_DEFAULT", release_confirm=True, use_even_offset=True)
        else:
            bpy.ops.mesh.extrude_context("EXEC_DEFAULT")
            bpy.ops.transform.resize(
                "INVOKE_DEFAULT", constraint_axis=self.constraint_axis, release_confirm=True
            )

    def move(self, context, event):
        if context.mode == "OBJECT" and self.axis == "VIEW" and board_drag_applies(context):
            # The view-plane handle moves boards with snapping in board mode, like dragging them.
            bpy.ops.bas.board_snap_move("INVOKE_DEFAULT", True, duplicate=bool(event.shift or event.alt))
            return
        if context.mode == "OBJECT":
            dup_mode = None
            if event.shift or event.alt:
                dup_mode = context.scene.bas_transform_pro_tool.duplicate
            self.translate(context, is_copy_mode=dup_mode)
        elif context.mode == "EDIT_MESH":
            if event.shift:
                self.translate_mesh_extrude(context)
            else:
                self.translate(context, is_copy_mode=None)

    def invoke(self, context, event):
        self.move_event_count = 0
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        tp = bas_transform_pro_props(context)
        threshold = int(getattr(tp, "transform_gizmo_move_event_count", 6) if tp else 6)
        if event.value == "RELEASE" and event.type == "LEFTMOUSE":
            bpy.ops.view3d.select("INVOKE_DEFAULT", extend=event.shift, enumerate=event.alt)
            return {"FINISHED"}
        elif event.type == "MOUSEMOVE":
            self.move_event_count += 1
            if self.move_event_count > threshold:
                if context.mode == "EDIT_MESH" and event.ctrl:
                    self.scale(context, event)
                else:
                    self.move(context, event)
                return {"FINISHED"}
        return {"RUNNING_MODAL"}


class BAS_OT_transform_pro_clear_mesh(bpy.types.Operator):
    bl_idname = "bas.transform_pro_clear_mesh"
    bl_label = "Clear mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH"

    def execute(self, context):
        import bmesh

        bm = bmesh.from_edit_mesh(context.object.data)
        bm.free()

        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.intersect(mode="SELECT", separate_mode="CUT", solver="EXACT")
        return {"FINISHED"}


classes = (
    BAS_OT_transform_pro_translate,
    BAS_OT_transform_pro_clear_mesh,
)

register, unregister = bpy.utils.register_classes_factory(classes)
