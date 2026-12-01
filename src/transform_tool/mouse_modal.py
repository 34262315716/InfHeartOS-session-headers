from __future__ import annotations

import time
from types import SimpleNamespace

import bpy

from ._compat import poll_bas_transform_pro_mouse
from .board_drag import board_drag_applies
from .pick import hit_geometry_at_cursor, pick_object_under_cursor
from ..utils.ime_event import is_ime_event

MODE_MESH_ONLY = {"MESH"}


def _apply_click_select(context: bpy.types.Context, event: bpy.types.Event) -> None:
    if event.shift:
        bpy.ops.view3d.select("INVOKE_DEFAULT", extend=True)
    else:
        bpy.ops.view3d.select("INVOKE_DEFAULT", deselect_all=True)


def _refresh_transform_pro_gizmo(context: bpy.types.Context) -> None:
    try:
        from . import gzg as _gzg

        _gzg.update_gzg_pref(None, context)
    except Exception:
        pass
    try:
        bpy.ops.wm.redraw_timer(type="DRAW", iterations=1)
    except Exception:
        pass


def _invoke_builtin_select_box(context: bpy.types.Context, event: bpy.types.Event):
    shift = bool(event.shift)
    trials: list[dict] = []
    if shift:
        trials.extend(({"mode": "EXTEND"}, {"mode": "ADD"}, {"extend": True}))
    trials.append({})
    for kw in trials:
        try:
            return bpy.ops.view3d.select_box("INVOKE_DEFAULT", **kw)
        except TypeError:
            continue
    return {"CANCELLED"}


def _invoke_object_drag_transform(context: bpy.types.Context, event: bpy.types.Event):
    if board_drag_applies(context):
        # Board mode: boards snap to each other while dragging (Ctrl holds snapping off).
        return bpy.ops.bas.board_snap_move("INVOKE_DEFAULT", True, duplicate=bool(event.shift or event.alt))
    # Models, boards and lights slide at their height; holding Ctrl places them on the surface under the
    # pointer (``place_tool/op.py``). Shift or Alt duplicates first.
    if not bpy.ops.bas.move_object.poll():
        # Nothing the move can carry (the pick already skips locked objects): let the box select run instead.
        return {"PASS_THROUGH"}
    return bpy.ops.bas.move_object("INVOKE_DEFAULT")


def _target_mode_for(event: bpy.types.Event) -> str | None:
    if event.ctrl and event.shift:
        return None
    if event.ctrl:
        return "TEXTURE_PAINT"
    if event.shift:
        return "SCULPT"
    return "EDIT"


def _activate_canvas_paint_target(obj: bpy.types.Object) -> None:
    """把画板材质中的图像纹理节点设为活动节点, 使纹理绘制直接以画板贴图为画布。"""
    material = getattr(obj, "active_material", None)
    if material is None or not material.use_nodes or material.node_tree is None:
        return
    for node in material.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None:
            material.node_tree.nodes.active = node
            return


class BAS_OT_transform_pro_lmb_click(bpy.types.Operator):
    bl_idname = "bas.transform_pro_lmb_click"
    bl_label = "Transform Pro Click"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return poll_bas_transform_pro_mouse(context)

    def invoke(self, context, event):
        _apply_click_select(context, event)
        return {"FINISHED"}


class BAS_OT_transform_pro_lmb_drag(bpy.types.Operator):
    bl_idname = "bas.transform_pro_lmb_drag"
    bl_label = "Transform Pro Drag"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return poll_bas_transform_pro_mouse(context)

    def invoke(self, context, event):
        emulate_3btn = bool(
            getattr(getattr(context.preferences, "inputs", None), "use_mouse_emulate_3_button", False)
        )
        # Pick where the button went down: a quick flick can leave the object before the drag is recognised.
        region = context.region
        press = SimpleNamespace(mouse_x=event.mouse_prev_press_x, mouse_y=event.mouse_prev_press_y,
                                mouse_region_x=event.mouse_prev_press_x - region.x,
                                mouse_region_y=event.mouse_prev_press_y - region.y)
        obj = pick_object_under_cursor(context, press)
        on_geo = False
        if obj is None:
            on_geo = hit_geometry_at_cursor(context, press)

        if obj is None and event.alt and emulate_3btn:
            return {"PASS_THROUGH"}

        if obj is not None:
            if event.shift:
                obj.select_set(True)
            else:
                if not obj.select_get():
                    bpy.ops.object.select_all(action="DESELECT")
                    obj.select_set(True)
            context.view_layer.objects.active = obj
            res = _invoke_object_drag_transform(context, event)
            self._schedule_gizmo_refresh()
            return res if isinstance(res, set) else {"FINISHED"}

        if not on_geo:
            return _invoke_builtin_select_box(context, event)
        return _invoke_builtin_select_box(context, event)

    @staticmethod
    def _schedule_gizmo_refresh() -> None:
        def _do():
            _refresh_transform_pro_gizmo(bpy.context)
            return None

        try:
            bpy.app.timers.register(_do, first_interval=0.05)
        except Exception:
            pass


_MODE_MODAL_RUNNING = {"on": False}
_DOUBLE_CLICK_MS = 350
_DOUBLE_CLICK_DIST2 = 64


def _find_view3d_area_at(window: bpy.types.Window, x: int, y: int):
    if window is None:
        return None, None
    screen = window.screen
    if screen is None:
        return None, None
    for area in screen.areas:
        if area.type != "VIEW_3D":
            continue
        if not (area.x <= x < area.x + area.width and area.y <= y < area.y + area.height):
            continue
        for region in area.regions:
            if region.type != "WINDOW":
                continue
            if region.x <= x < region.x + region.width and region.y <= y < region.y + region.height:
                return area, region
    return None, None


def _is_blank_for_exit_override(window: bpy.types.Window, area, region, event: bpy.types.Event) -> bool:
    if area is None or region is None:
        return False
    try:
        with bpy.context.temp_override(window=window, area=area, region=region):
            return pick_object_under_cursor(bpy.context, event) is None
    except Exception:
        return False


class BAS_OT_transform_pro_mode_watcher(bpy.types.Operator):
    bl_idname = "bas.transform_pro_mode_watcher"
    bl_label = "Transform Pro Mode Watcher"
    bl_options = {"INTERNAL"}

    def invoke(self, context, event):
        if _MODE_MODAL_RUNNING["on"]:
            return {"CANCELLED"}
        _MODE_MODAL_RUNNING["on"] = True
        self._window = context.window
        self._last_click_ms = 0
        self._last_click_xy = None
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        if context.mode == "OBJECT":
            _MODE_MODAL_RUNNING["on"] = False
            _refresh_transform_pro_gizmo(context)
            return {"FINISHED"}

        if event.type == "LEFTMOUSE" and event.value == "PRESS" and not event.ctrl and not event.shift:
            now_ms = int(time.time() * 1000)
            last_ms = int(getattr(self, "_last_click_ms", 0) or 0)
            last_xy = getattr(self, "_last_click_xy", None)
            cur_xy = (int(getattr(event, "mouse_x", 0)), int(getattr(event, "mouse_y", 0)))
            dist2 = ((cur_xy[0] - last_xy[0]) ** 2 + (cur_xy[1] - last_xy[1]) ** 2) if last_xy else 10**9
            is_double = (now_ms - last_ms) <= _DOUBLE_CLICK_MS and dist2 <= _DOUBLE_CLICK_DIST2
            self._last_click_ms = now_ms
            self._last_click_xy = cur_xy

            if is_double:
                window = getattr(self, "_window", None) or context.window
                area, region = _find_view3d_area_at(window, event.mouse_x, event.mouse_y)
                is_blank = area is not None and _is_blank_for_exit_override(window, area, region, event)
                if is_blank:
                    self._exit_to_object(context, window, area, region)
                    return {"FINISHED"}
        return {"PASS_THROUGH"}

    def _exit_to_object(self, context: bpy.types.Context, window=None, area=None, region=None) -> None:
        try:
            if window is not None and area is not None and region is not None:
                with bpy.context.temp_override(window=window, area=area, region=region):
                    if bpy.context.mode != "OBJECT":
                        bpy.ops.object.mode_set(mode="OBJECT")
            elif context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass
        _MODE_MODAL_RUNNING["on"] = False
        _refresh_transform_pro_gizmo(context)


class BAS_OT_transform_pro_mode_doubleclick(bpy.types.Operator):
    bl_idname = "bas.transform_pro_mode_doubleclick"
    bl_label = "Transform Pro Mode"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return poll_bas_transform_pro_mouse(context)

    def invoke(self, context, event):
        if event.type != "LEFTMOUSE" or event.value != "DOUBLE_CLICK":
            return {"CANCELLED"}
        if event.ctrl and event.shift:
            return {"CANCELLED"}

        target = _target_mode_for(event)
        if target is None:
            return {"CANCELLED"}

        obj = pick_object_under_cursor(context, event)
        if obj is None or obj.type not in MODE_MESH_ONLY:
            return {"CANCELLED"}

        context.view_layer.objects.active = obj
        if not obj.select_get():
            obj.select_set(True)

        # 画板类对象的双击行为: 视频画板进视频编辑, 图像画板/白板进纹理绘制
        if not event.ctrl and not event.shift:
            from ..utils.canvas_type import is_canvas_object, is_video_canvas_object

            if is_video_canvas_object(obj):
                try:
                    bpy.ops.bas.send_video_canvas_to_track(
                        "EXEC_DEFAULT", open_editor=True, skip_existing=True
                    )
                except Exception:
                    return {"CANCELLED"}
                return {"FINISHED"}
            if is_canvas_object(obj):
                target = "TEXTURE_PAINT"
                _activate_canvas_paint_target(obj)

        try:
            bpy.ops.object.mode_set(mode=target)
        except Exception:
            return {"CANCELLED"}

        _refresh_transform_pro_gizmo(context)
        bpy.ops.bas.transform_pro_mode_watcher("INVOKE_DEFAULT")
        return {"FINISHED"}


classes = (
    BAS_OT_transform_pro_lmb_click,
    BAS_OT_transform_pro_lmb_drag,
    BAS_OT_transform_pro_mode_watcher,
    BAS_OT_transform_pro_mode_doubleclick,
)

register_cls, unregister_cls = bpy.utils.register_classes_factory(classes)
