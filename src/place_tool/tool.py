import bpy
from bpy.props import BoolProperty, EnumProperty, PointerProperty

from ..i18n import PROP_TCTX, DEFAULT_TCTX
from ._compat import poll_bas_place_operators
from .gzg import update_gzg_pref
from ..utils.ime_event import is_ime_event

_translation_context = {}
if bpy.app.version >= (4, 0, 0):
    _translation_context["translation_context"] = PROP_TCTX


_AXIS_ITEMS = [
    ("X", "X", ""),
    ("Y", "Y", ""),
    ("Z", "Z", ""),
]


def resolve_place_axis(context, obj=None):
    """Return (axis, invert_axis) for the given object, honoring scene.use_object_axis."""
    prop = context.scene.bas_place_tool
    if obj is None:
        obj = context.object
    if prop.use_object_axis and obj is not None:
        return obj.bas_place_tool_axis, obj.bas_place_tool_invert_axis
    return prop.axis, prop.invert_axis


class BasPlaceToolSceneProps(bpy.types.PropertyGroup):
    orient: EnumProperty(
        name="Orientation",
        items=[
            ("OBJECT", "Default", "Keep Object Rotation", "ORIENTATION_GLOBAL", 0),
            ("NORMAL", "Surface", "Align the object rotation to the surface normal at the hit point.", "SNAP_NORMAL", 1),
        ],
        default="NORMAL",
        translation_context=PROP_TCTX,
    )

    axis: EnumProperty(
        name="Axis",
        items=[
            ("X", "X", ""),
            ("Y", "Y", ""),
            ("Z", "Z", ""),
        ],
        default="Z",
        update=update_gzg_pref,
        translation_context=PROP_TCTX,
    )
    setting_axis: BoolProperty(name="Set Axis", default=False, translation_context=PROP_TCTX)

    invert_axis: BoolProperty(
        name="Invert Axis", default=False, update=update_gzg_pref, **_translation_context
    )
    use_object_axis: BoolProperty(
        name="Use Object Axis",
        description="Use the per-object up axis instead of the scene axis",
        default=True,
        update=update_gzg_pref,
        translation_context=PROP_TCTX,
    )
    coll_stop: BoolProperty(name="Stop When Intersecting", default=False, translation_context=PROP_TCTX)
    ground_place: BoolProperty(
        name="Limit to Ground",
        description="Prevent objects from going below the ground plane (Z=0)",
        default=False,
        **_translation_context,
    )

    duplicate: EnumProperty(
        name="Duplicate",
        items=[
            ("INSTANCE", "Instance", "Create an Instance of the Active Object"),
            ("COPY", "Object", "Create a Full Copy of the Active Object"),
        ],
        default="INSTANCE",
        translation_context=DEFAULT_TCTX,
    )

    active_bbox_calc_mode: EnumProperty(
        name="Active",
        items=[
            ("ACCURATE", "Final", "Use the object's visible bounding box (slower)"),
            ("FAST", "Base", "Use the basic mesh bounding box (faster)"),
        ],
        default="ACCURATE",
        translation_context=DEFAULT_TCTX,
    )

    other_bbox_calc_mode: EnumProperty(
        name="Scene Objects",
        items=[
            ("ACCURATE", "Final", "Use the object's visible bounding box (slower)"),
            ("FAST", "Base", "Use the basic mesh bounding box (faster)"),
        ],
        default="ACCURATE",
        translation_context=PROP_TCTX,
    )
    build_active_inst: BoolProperty(name="Active Instance Bounding Box", default=True, translation_context=PROP_TCTX)
    build_other_inst: BoolProperty(name="Include Geometry Nodes Instances in the Scene", default=False, translation_context=PROP_TCTX)


class BAS_PT_PlaceToolPanel(bpy.types.Panel):
    """Placement settings of the transform tool's Ctrl drag, opened from its header."""
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_label = "Place"
    bl_idname = "BAS_PT_PlaceTool"

    def draw(self, context):
        layout = self.layout

        prop = context.scene.bas_place_tool

        layout.prop(prop, "orient")
        if prop.orient == "NORMAL":
            layout.prop(prop, "use_object_axis")
            obj = context.object
            if prop.use_object_axis and obj is not None:
                layout.prop(obj, "bas_place_tool_axis", text="Axis")
                layout.prop(obj, "bas_place_tool_invert_axis")
            else:
                layout.prop(prop, "axis")
                layout.prop(prop, "invert_axis")
        layout.prop(prop, "ground_place")
        layout.separator()

        layout.label(text="Performance")
        col = layout.column()
        col.use_property_split = True
        col.use_property_decorate = False

        layout.prop(prop, "other_bbox_calc_mode")
        layout.prop(prop, "build_other_inst")
        layout.separator()

        layout.label(text="Collisions")
        layout.prop(prop, "coll_stop")


class BAS_OT_show_place_axis(bpy.types.Operator):
    bl_idname = "bas.show_place_axis"
    bl_label = "Show Place Axis"
    bl_description = "Show Place Axis"

    @classmethod
    def poll(cls, context):
        return poll_bas_place_operators(context)

    def invoke(self, context, event):
        self.update_gizmo(context)
        context.window_manager.modal_handler_add(self)

        text = bpy.app.translations.pgettext_iface(
            "Right-click or press Esc to cancel axis selection"
        )
        context.workspace.status_text_set(text)
        context.area.header_text_set(text)
        return {"RUNNING_MODAL"}

    @staticmethod
    def update_gizmo(context, switch_show=True):
        if switch_show:
            prop = context.scene.bas_place_tool
            prop.setting_axis = not prop.setting_axis

        update_gzg_pref(None, context)
        context.area.tag_redraw()

    @staticmethod
    def clear_text(context):
        context.workspace.status_text_set(None)
        context.area.header_text_set(None)

    def modal(self, context, event):
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        if not context.scene.bas_place_tool.setting_axis:
            self.update_gizmo(context, False)
            self.clear_text(context)
            return {"FINISHED"}

        if event.type in ("RIGHTMOUSE", "ESC"):
            self.update_gizmo(context, True)
            self.clear_text(context)
            return {"CANCELLED"}

        return {"PASS_THROUGH"}


class BAS_OT_set_place_axis(bpy.types.Operator):
    bl_idname = "bas.set_place_axis"
    bl_label = "Set Place Axis"
    bl_description = "Set Place Axis"

    axis: EnumProperty(
        name="Axis",
        items=[
            ("X", "X", ""),
            ("Y", "Y", ""),
            ("Z", "Z", ""),
        ],
        default="Z",
        translation_context=PROP_TCTX,
    )
    invert_axis: BoolProperty(name="Invert Axis", default=False, translation_context=PROP_TCTX)

    @classmethod
    def poll(cls, context):
        return poll_bas_place_operators(context)

    def invoke(self, context, event):
        prop = context.scene.bas_place_tool
        if prop.use_object_axis and context.object is not None:
            context.object.bas_place_tool_axis = self.axis
            context.object.bas_place_tool_invert_axis = self.invert_axis
        else:
            prop.axis = self.axis
            prop.invert_axis = self.invert_axis
        prop.setting_axis = False
        update_gzg_pref(None, context)
        return {"FINISHED"}


def register():
    bpy.utils.register_class(BasPlaceToolSceneProps)
    bpy.types.Scene.bas_place_tool = PointerProperty(type=BasPlaceToolSceneProps)
    bpy.types.Object.bas_place_tool_rotation = bpy.props.FloatProperty(
        default=0, subtype="ANGLE"
    )
    bpy.types.Object.bas_place_tool_z_offset = bpy.props.FloatProperty(default=0)
    bpy.types.Object.bas_place_tool_axis = bpy.props.EnumProperty(
        name="Axis",
        items=_AXIS_ITEMS,
        default="Z",
        update=update_gzg_pref,
        translation_context=PROP_TCTX,
    )
    bpy.types.Object.bas_place_tool_invert_axis = bpy.props.BoolProperty(
        name="Invert Axis",
        default=False,
        update=update_gzg_pref,
        **_translation_context,
    )

    bpy.utils.register_class(BAS_PT_PlaceToolPanel)
    bpy.utils.register_class(BAS_OT_set_place_axis)
    bpy.utils.register_class(BAS_OT_show_place_axis)


def unregister():
    bpy.utils.unregister_class(BAS_PT_PlaceToolPanel)
    bpy.utils.unregister_class(BAS_OT_set_place_axis)
    bpy.utils.unregister_class(BAS_OT_show_place_axis)
    bpy.utils.unregister_class(BasPlaceToolSceneProps)

    del bpy.types.Scene.bas_place_tool
    del bpy.types.Object.bas_place_tool_rotation
    del bpy.types.Object.bas_place_tool_z_offset
    del bpy.types.Object.bas_place_tool_axis
    del bpy.types.Object.bas_place_tool_invert_axis
