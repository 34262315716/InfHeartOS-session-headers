"""
画板模式检测
"""
from math import cos, radians

import bpy
from mathutils import Vector

from ..i18n import OPS_TCTX
from .board_display import ensure_board_display, ensure_board_preview
from .board_material_compat import ensure_scene_board_materials

# 与 bpy.ops.view3d.view_axis(type="FRONT") 一致：从 -Y 侧朝 +Y 看
_FRONT_WORLD = Vector((0.0, 1.0, 0.0))
_FRONT_DOT_MIN = cos(radians(5.0))
_BOARD_VIEW_STATE: dict[str, object] = {}
_BOARD_TOOL_STATE: dict[str, object] = {}
_BOARD_MODE_ENTERED_MESSAGE = (
    "Board mode enabled. Drag with the middle mouse button to move the view"
)


def _view3d_space(context: bpy.types.Context) -> bpy.types.SpaceView3D | None:
    """The 3D View this context acts on; a context menu runs operators with no ``space_data``."""
    view = context.space_data
    if view is None:
        area = context.area
        view = area.spaces.active if area is not None else None
    return view if isinstance(view, bpy.types.SpaceView3D) else None


def is_front_view(context, max_angle_deg: float = 5.0) -> bool:
    """当前 3D 视口是否约为正视图(视线沿世界 +Y，与 view_axis FRONT 一致)。"""
    view = _view3d_space(context)
    if view is None:
        return False
    rv3d = view.region_3d
    if not rv3d:
        return False
    try:
        # RegionView3D owns a normalized view quaternion, so rotating the unit
        # axis preserves its length. Normalizing again in every overlay/modal
        # query adds avoidable RNA/mathutils work on the viewport hot path.
        look = rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))
    except Exception:
        return False
    threshold = _FRONT_DOT_MIN if max_angle_deg == 5.0 else cos(radians(max_angle_deg))
    return bool(look.dot(_FRONT_WORLD) >= threshold)


def is_board_view(region_3d: bpy.types.RegionView3D | None) -> bool:
    """Board mode from the view alone: rotation locked to the front view."""
    if region_3d is None or not region_3d.lock_rotation:
        return False
    look = region_3d.view_rotation @ Vector((0.0, 0.0, -1.0))
    return bool(look.dot(_FRONT_WORLD) >= _FRONT_DOT_MIN)


def check_board_mode(context) -> bool:
    view = _view3d_space(context)
    if view is not None and view.region_3d:
        return view.region_3d.lock_rotation and is_front_view(context)
    return False


def _get_active_tool_id(context) -> str | None:
    tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
    return getattr(tool, "idname", None) if tool else None


def _save_board_tool_state(context) -> None:
    if "tool_id" not in _BOARD_TOOL_STATE:
        _BOARD_TOOL_STATE["tool_id"] = _get_active_tool_id(context)


def _restore_board_tool_state(context) -> None:
    tool_id = _BOARD_TOOL_STATE.pop("tool_id", None)
    if tool_id:
        try:
            bpy.ops.wm.tool_set_by_id(name=tool_id)
        except Exception:
            pass


def _save_board_view_state(context) -> None:
    view = context.space_data
    if not isinstance(view, bpy.types.SpaceView3D):
        return
    rv3d = view.region_3d
    if not rv3d:
        return
    _BOARD_VIEW_STATE["rotation"] = rv3d.view_rotation.copy()
    _BOARD_VIEW_STATE["location"] = rv3d.view_location.copy()
    _BOARD_VIEW_STATE["distance"] = float(rv3d.view_distance)
    _BOARD_VIEW_STATE["perspective"] = rv3d.view_perspective


def _restore_board_view_state(context) -> None:
    if not _BOARD_VIEW_STATE:
        return
    view = context.space_data
    if not isinstance(view, bpy.types.SpaceView3D):
        return
    rv3d = view.region_3d
    if not rv3d:
        return
    try:
        rv3d.view_rotation = _BOARD_VIEW_STATE["rotation"]
        rv3d.view_location = _BOARD_VIEW_STATE["location"]
        rv3d.view_distance = _BOARD_VIEW_STATE["distance"]
        rv3d.view_perspective = _BOARD_VIEW_STATE["perspective"]
    except Exception:
        # 还原失败时保持静默，避免打断操作
        pass


def _tag_view3d_redraw() -> None:
    wm = bpy.context.window_manager
    for window in wm.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _get_studio_app(context):
    try:
        from ..studio.panels.app import AIStudio

        return AIStudio.get_instance(context)
    except (AttributeError, ImportError, ReferenceError, RuntimeError):
        return None


def _notify_board_mode_entered(context) -> None:
    app = _get_studio_app(context)
    if app is not None:
        app.push_info_message(_BOARD_MODE_ENTERED_MESSAGE)


def enabled_board_mode(context) -> None:
    view = context.space_data
    was_enabled = check_board_mode(context)
    if not was_enabled:
        _save_board_view_state(context)
        _save_board_tool_state(context)
    if view.region_3d:
        view.region_3d.lock_rotation = False
    with context.temp_override():
        bpy.ops.view3d.view_axis(type='FRONT')
    if view.region_3d:
        view.region_3d.lock_rotation = True
    context.scene.render.film_transparent = True
    # Board mode is navigation, not a shading-mode toggle. Keep the user's
    # viewport type; canvas selection owns the separate preview policy.
    # Idempotent scene-level setup; never perform this in a draw callback.
    ensure_board_preview(context, preserve_shading_type=True)
    ensure_scene_board_materials(context.scene)
    try:
        bpy.ops.wm.tool_set_by_id(name="bas.transform_pro")
    except Exception:
        pass
    if not was_enabled:
        _notify_board_mode_entered(context)


def disable_board_mode(context) -> None:
    app = _get_studio_app(context)
    if app is not None:
        app.cancel_board_pan()
    view = context.space_data
    if view.region_3d:
        view.region_3d.lock_rotation = False
    _restore_board_view_state(context)
    _restore_board_tool_state(context)


class BAS_OT_enter_board_mode(bpy.types.Operator):
    bl_idname = "bas.enter_board_mode"
    bl_label = "Enter Board Mode"
    bl_description = "Switch 3D viewport to board mode (front view, locked rotation)"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context):
        enabled_board_mode(context)
        _tag_view3d_redraw()
        return {"FINISHED"}


_classes = (
    BAS_OT_enter_board_mode,
)


def register() -> None:
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_classes):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
