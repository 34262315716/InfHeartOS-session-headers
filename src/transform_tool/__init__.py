"""PlaceHelper transform_tool 迁入：独立工作区工具 BAS Transform Pro。"""
from __future__ import annotations

from . import board_drag, custom_gizmos, gzg, mouse_modal, object_lock, op, tool


def register():
    custom_gizmos.register()
    board_drag.register()
    op.register()
    mouse_modal.register_cls()
    object_lock.register()
    gzg.register()
    tool.register()


def unregister():
    tool.unregister()
    gzg.unregister()
    object_lock.unregister()
    mouse_modal.unregister_cls()
    op.unregister()
    board_drag.unregister()
    custom_gizmos.unregister()
