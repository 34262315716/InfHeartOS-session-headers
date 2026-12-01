import bpy
from bpy.props import FloatProperty, FloatVectorProperty, PointerProperty
from bpy.types import PropertyGroup

from ..i18n import PROP_TCTX

_translation_context = {}
if bpy.app.version >= (4, 0, 0):
    _translation_context["translation_context"] = PROP_TCTX


class BasScatterToolPrefProps(PropertyGroup):
    ring_color: FloatVectorProperty(
        name="Brush Color",
        subtype="COLOR",
        size=4,
        default=(0.2, 0.7, 1.0, 0.9),
        min=0,
        max=1,
        **_translation_context,
    )
    ring_color_erase: FloatVectorProperty(
        name="Erase Color",
        subtype="COLOR",
        size=4,
        default=(1.0, 0.25, 0.2, 0.9),
        min=0,
        max=1,
        **_translation_context,
    )
    ring_width: FloatProperty(
        name="Brush Width",
        default=2.0,
        min=1.0,
        max=10.0,
        **_translation_context,
    )


def bas_scatter_tool_prefs_classes():
    return (BasScatterToolPrefProps,)


class BasScatterToolAddonPreferenceProps:
    """Mixin for BlenderAIStudioPref: scatter brush display prefs."""

    bas_scatter_tool_prefs: PointerProperty(type=BasScatterToolPrefProps)

    def draw_scatter_tool(self, layout):
        column = layout.box().column(align=True)
        column.use_property_split = True
        column.label(text="BAS Scatter", icon="BRUSH_DATA")
        scatter = self.bas_scatter_tool_prefs
        column.prop(scatter, "ring_width")
        column.prop(scatter, "ring_color")
        column.prop(scatter, "ring_color_erase")
