import bpy
import importlib

from . import align_internal as _align_internal
from . import align_menu as _align_menu
from . import align_object_by_view as _align_object_by_view
from . import pack_by_view as _pack_by_view
from .match_size import BAS_OT_match_asset_size
from .arrange_operator import BAS_OT_arrange_assets, BAS_OT_adjust_arrangement, register_handlers, unregister_handlers

BAS_OT_align_object = _align_internal.BAS_OT_align_object
BAS_OT_object_align_by_view = _align_object_by_view.BAS_OT_object_align_by_view
BAS_OT_pack_object = _pack_by_view.BAS_OT_pack_object
BAS_MT_object_align_more = _align_menu.BAS_MT_object_align_more


def _safe_unregister_class(cls):
    try:
        bpy.utils.unregister_class(cls)
    except Exception:
        pass


def register():
    global BAS_OT_align_object, BAS_OT_object_align_by_view, BAS_OT_pack_object, BAS_MT_object_align_more
    # 强制模块重载，避免热重载情况下拿到旧 class 对象（同 bl_idname 但 RNA 过期）。
    _align_internal_reloaded = importlib.reload(_align_internal)
    _align_object_by_view_reloaded = importlib.reload(_align_object_by_view)
    _pack_by_view_reloaded = importlib.reload(_pack_by_view)
    _align_menu_reloaded = importlib.reload(_align_menu)

    BAS_OT_align_object = _align_internal_reloaded.BAS_OT_align_object
    BAS_OT_object_align_by_view = _align_object_by_view_reloaded.BAS_OT_object_align_by_view
    BAS_OT_pack_object = _pack_by_view_reloaded.BAS_OT_pack_object
    BAS_MT_object_align_more = _align_menu_reloaded.BAS_MT_object_align_more

    _classes = [
        BAS_OT_align_object,
        BAS_OT_object_align_by_view,
        BAS_OT_pack_object,
        BAS_MT_object_align_more,
        BAS_OT_arrange_assets,
        BAS_OT_adjust_arrangement,
        BAS_OT_match_asset_size,
    ]
    # Blender 热重载时，旧类可能残留（同 bl_idname 但旧 RNA），
    # 先清理再注册，避免出现属性“存在于代码但运行态缺失”。
    for cls in reversed(_classes):
        _safe_unregister_class(cls)
    for cls in _classes:
        bpy.utils.register_class(cls)
    register_handlers()


def unregister():
    unregister_handlers()
    _classes = [
        BAS_OT_align_object,
        BAS_OT_object_align_by_view,
        BAS_OT_pack_object,
        BAS_MT_object_align_more,
        BAS_OT_arrange_assets,
        BAS_OT_adjust_arrangement,
        BAS_OT_match_asset_size,
    ]
    for cls in reversed(_classes):
        _safe_unregister_class(cls)


__all__ = [
    "BAS_MT_object_align_more",
    "BAS_OT_align_object",
    "BAS_OT_object_align_by_view",
    "BAS_OT_pack_object",
    "register",
    "unregister",
]
