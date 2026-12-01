from __future__ import annotations

import bpy
from ..i18n import PROP_TCTX


class BAS_ColorGradeSession(bpy.types.PropertyGroup):
    """In-memory session state for Colorista color grading window."""

    active: bpy.props.BoolProperty(default=False)

    image_path: bpy.props.StringProperty(default="", subtype="FILE_PATH")

    # Scene 用 PointerProperty(ID)；Window 不是 ID，且 as_pointer() 在 64 位下常超出 RNA Int32，故用字符串保存。
    original_scene:  bpy.props.PointerProperty(type=bpy.types.Scene)
    work_scene: bpy.props.PointerProperty(type=bpy.types.Scene)
    original_window_key: bpy.props.StringProperty(default="")
    session_window_key: bpy.props.StringProperty(default="")


_CLASSES = (BAS_ColorGradeSession,)

register_classes, unregister_classes = bpy.utils.register_classes_factory(_CLASSES)


def register():
    register_classes()
    bpy.types.WindowManager.bas_color_grade_session = bpy.props.PointerProperty(type=BAS_ColorGradeSession)
    bpy.types.Node.ac_expand = bpy.props.BoolProperty(name="Expand", default=True, translation_context=PROP_TCTX)


def unregister():
    if hasattr(bpy.types.Node, "ac_expand"):
        del bpy.types.Node.ac_expand
    del bpy.types.WindowManager.bas_color_grade_session
    unregister_classes()

