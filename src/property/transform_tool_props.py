"""Transform Pro：Scene 级属性（非 AddonPreferences）。"""
from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty

from ..i18n import PROP_TCTX, DEFAULT_TCTX

_translation_context = {}
if bpy.app.version >= (4, 0, 0):
    _translation_context["translation_context"] = PROP_TCTX


def _bas_tf_update_transform(self, context):
    try:
        from ..transform_tool import gzg as _gzg

        _gzg.update_gzg_pref(self, context)
    except Exception:
        pass


def bas_transform_pro_props(context: bpy.types.Context | None = None):
    ctx = context if context is not None else bpy.context
    scene = getattr(ctx, "scene", None)
    if scene is None:
        return None
    return getattr(scene, "bas_transform_pro_tool", None)


class BasTransformProSceneProps(bpy.types.PropertyGroup):
    orient: EnumProperty(
        name="Orientation",
        items=[
            ("OBJECT", "Default", "Keep Object Rotation", "ORIENTATION_GLOBAL", 0),
            ("NORMAL", "Surface", "Align the object rotation to the surface normal at the hit point.", "SNAP_NORMAL", 1),
        ],
        default="NORMAL",
        **_translation_context,
    )

    duplicate: EnumProperty(
        name="Duplicate",
        items=[
            ("INSTANCE", "Instance", "Create an Instance of the Active Object"),
            ("COPY", "Object", "Create a Full Copy of the Active Object"),
        ],
        default="COPY",
        translation_context=DEFAULT_TCTX,
    )

    bas_tf_use_event_handle_all: BoolProperty(
        name="Transform Pro Gizmo: Handle All Events",
        default=False,
        **_translation_context,
    )
    transform_gizmo_circle_size: FloatProperty(
        name="Circle Size",
        default=0.2,
        min=0.1,
        max=10,
        update=_bas_tf_update_transform,
        **_translation_context,
    )
    transform_gizmo_arrow_offset: FloatProperty(
        name="Arrow Offset",
        default=0.15,
        min=0.1,
        max=10,
        update=_bas_tf_update_transform,
        **_translation_context,
    )
    transform_gizmo_arrow_length: FloatProperty(
        name="Arrow Length",
        default=0.8,
        min=0.1,
        max=10,
        update=_bas_tf_update_transform,
        **_translation_context,
    )
    transform_gizmo_move_event_count: IntProperty(
        name="Move Event Count",
        description="Avoid moving during quick selections; increase if needed",
        default=6,
        min=1,
        max=15,
        **_translation_context,
    )
    transform_gizmo_alpha_vary: BoolProperty(
        name="Variable Gizmo Opacity",
        default=True,
        **_translation_context,
    )
    transform_gizmo_show: BoolProperty(
        name="Show Gizmo",
        description="When enabled, Transform Pro gizmo is visible; when disabled, it is hidden",
        default=False,
        update=_bas_tf_update_transform,
        **_translation_context,
    )
    bas_tf_gizmo_alpha: FloatProperty(
        name="Transform Pro Gizmo Opacity",
        default=0.5,
        min=0.1,
        max=1,
        update=_bas_tf_update_transform,
        **_translation_context,
    )
