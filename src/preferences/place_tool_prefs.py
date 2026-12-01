import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
)
from bpy.types import PropertyGroup

from ..i18n import PROP_TCTX

_translation_context = {}
if bpy.app.version >= (4, 0, 0):
    _translation_context["translation_context"] = PROP_TCTX


class BasPlaceToolBBoxProps(PropertyGroup):
    offset: FloatProperty(
        name="Geometry Offset",
        default=0.00001,
        min=0.0,
        max=0.001,
        step=1,
        precision=5,
        translation_context=PROP_TCTX,
    )
    width: FloatProperty(name="Width", min=1, max=5, default=2, translation_context=PROP_TCTX)
    coll_alert: BoolProperty(name="Collision Alert", default=False, translation_context=PROP_TCTX)
    color: FloatVectorProperty(
        name="Color", subtype="COLOR", size=4, default=(0.56, 0.57, 1.0, 1.0), max=1, min=0,
        translation_context=PROP_TCTX,
    )
    color_alert: FloatVectorProperty(
        name="Collision",
        subtype="COLOR",
        size=4,
        default=(1.0, 0.0, 0.0, 1.0),
        max=1,
        min=0,
        translation_context=PROP_TCTX,
    )


def _bas_gz_pref_updated(self, context):
    try:
        from ..place_tool import gzg as _bas_gzg

        _bas_gzg.update_gzg_pref(self, context)
    except Exception:
        pass


class BasPlaceToolGizmoProps(PropertyGroup):
    scale_basis: FloatProperty(
        name="Scale", default=0.5, min=0.1, max=2, update=_bas_gz_pref_updated,
        translation_context=PROP_TCTX,
    )
    color: FloatVectorProperty(
        name="Color",
        subtype="COLOR",
        size=3,
        default=(0.48, 0.4, 1),
        max=1,
        min=0,
        update=_bas_gz_pref_updated,
        translation_context=PROP_TCTX,
    )


class BasPlaceToolDisplayPrefs(PropertyGroup):
    bbox: PointerProperty(type=BasPlaceToolBBoxProps)
    gz: PointerProperty(name="Gizmo", type=BasPlaceToolGizmoProps, translation_context=PROP_TCTX)


def bas_place_tool_display_prefs_classes():
    return (
        BasPlaceToolBBoxProps,
        BasPlaceToolGizmoProps,
        BasPlaceToolDisplayPrefs,
    )


class BasPlaceToolAddonPreferenceProps:
    """混入 AddonPreferences：放置工具偏好 RNA(与 BlenderAIStudioPref 组合注册)。"""

    bas_place_tool_prefs: PointerProperty(type=BasPlaceToolDisplayPrefs)

    bas_place_tool_use_event_handle_all: BoolProperty(
        name="Placement Gizmo: Handle All Events",
        default=False,
        **_translation_context,
    )
    bas_place_align_mode: EnumProperty(
        name="Surface Alignment",
        description="How placed objects follow the surface under the pointer",
        items=(
            ("AUTO", "Auto", "Follow model surfaces; stay upright on boards and the ground"),
            ("ALWAYS", "Always", "Follow every surface under the pointer"),
            ("OFF", "Off", "Always stay upright"),
        ),
        default="AUTO",
        **_translation_context,
    )
    bas_transform_snap_surface: BoolProperty(
        name="Snap to Surface",
        description="Dragging an object places it on the surface under the pointer; hold Ctrl to move it instead",
        default=False,
        **_translation_context,
    )
    bas_corner_drag: EnumProperty(
        name="Corner Drag",
        description="What dragging a corner of the selection's box does in BAS Transform; Shift does the other",
        items=(
            ("EVEN", "Keep Ratio", "A corner scales evenly; Shift stretches it freely"),
            ("FREE", "Free Stretch", "A corner stretches freely; Shift scales it evenly"),
        ),
        default="EVEN",
        **_translation_context,
    )
    bas_place_tool_debug_overlay: BoolProperty(
        name="Placement Coordinates",
        description="Show the placement pivot coordinates while placing objects",
        default=False,
        **_translation_context,
    )
    bas_place_tool_gizmo_alpha: FloatProperty(
        name="Placement Gizmo Opacity",
        default=0.5,
        min=0.1,
        max=1,
        **_translation_context,
    )
    bas_pt_event_normal_adsorption_angle: IntProperty(
        name="Snap Angle (General)",
        default=15,
        min=1,
        max=180,
        subtype="ANGLE",
        **_translation_context,
    )
    # Identifiers keep their old names so saved preferences survive; Shift now holds the fine step.
    bas_pt_event_ctrl_adsorption_angle: IntProperty(
        name="Snap Angle (Shift)",
        default=1,
        min=1,
        max=180,
        subtype="ANGLE",
        **_translation_context,
    )
    bas_pt_event_alt_adsorption_angle: IntProperty(
        name="Snap Angle (Alt)",
        default=45,
        min=1,
        max=180,
        subtype="ANGLE",
        **_translation_context,
    )
    bas_pt_event_normal_adsorption_z_offset: FloatProperty(
        name="Z Offset Step (General)",
        default=1.0,
        min=0.01,
        max=180,
        **_translation_context,
    )
    bas_pt_event_ctrl_adsorption_z_offset: FloatProperty(
        name="Z Offset Step (Shift)",
        default=0.1,
        min=0.1,
        max=180,
        **_translation_context,
    )
    bas_pt_event_alt_adsorption_z_offset: FloatProperty(
        name="Z Offset Step (Alt)",
        default=5.0,
        min=0.1,
        max=180,
        **_translation_context,
    )
