import math
from contextlib import contextmanager

import bpy
from bpy.props import StringProperty, BoolProperty, EnumProperty
from bpy_extras.view3d_utils import location_3d_to_region_2d, region_2d_to_origin_3d, region_2d_to_vector_3d
from mathutils import Vector, Matrix

from ._compat import poll_bas_place_operators
from ._runtime import SCENE_OBJS, ALIGN_OBJ, OVERLAP_OBJ, ALIGN_OBJS
from .draw_bbox import draw_bbox_callback
from .tool import resolve_place_axis
from ..i18n import _T, PROP_TCTX
from ..logger import logger
from ..utils import get_pref, scene_hud
from ..utils.board_mode import check_board_mode
from ..utils.ground_place import clamp_objects_to_ground
from ..utils.move_event import (
    _resolve_view3d_at_event, move_caption, move_keys, placement_caption, placement_keys,
)
from ..utils.placement_alignment import (
    BOARD_CLEARANCE, LEVEL_SINE, SURFACE_BOARD, SURFACE_GROUND, Rest, facing_normal, floor_below, follows_surface,
    half_depth, ray_plane, resolve_rest, slide_normal, surface_kind,
)
from ..utils.scene_tools import TRANSFORM_TOOL
from ..utils.transform_drag import object_alive
from .utils.obj_bbox import AlignObject, AlignObjects, C_OBJECT_TYPE_HAS_BBOX
from .utils.raycast import ray_cast
from ..utils.ime_event import is_ime_event
from ..property.transform_tool_props import bas_transform_pro_props

place_tool_props = lambda: bpy.context.scene.bas_place_tool


def _duplicate_mode() -> str:
    """Shift/Alt-drag copies follow the transform tool's setting: a full copy or a linked instance."""
    props = bas_transform_pro_props(bpy.context)
    return props.duplicate if props is not None else "COPY"


def quantize_object_scale(value: float, base_decimals: int = 3, max_decimals: int = 12) -> float:
    """量化物体 scale：极小值若用 round(..., 3) 会变成 0，导致缩放矩阵奇异、交互卡住。"""
    if value == 0.0:
        return 0.0
    r = round(value, base_decimals)
    if r != 0.0:
        return r
    d = base_decimals
    while d < max_decimals:
        d += 1
        r = round(value, d)
        if r != 0.0:
            return r
    return value


@contextmanager
def exclude_ray_cast(obj_list: list[bpy.types.Object]):
    """光线投射时排除物体"""
    try:
        ori_child_vis = {}
        for obj in obj_list:
            for child in obj.children_recursive:
                if child in obj_list:
                    continue
                ori_child_vis[child] = child.hide_get()
                child.hide_set(True)
            obj.hide_set(True)
        yield  # 执行上下文管理器中的代码(光线投射)
    finally:
        for obj in obj_list:
            obj.hide_set(False)
            obj.select_set(True)

        for child, ori_vis in ori_child_vis.items():
            child.hide_set(ori_vis)


@contextmanager
def store_objs_mx(obj_list: list[bpy.types.Object], restore: bool) -> dict:
    """保存物体的原始矩阵，并将物体的矩阵恢复到原始矩阵"""
    try:
        mx_dict = {}
        for obj in obj_list:
            mx_dict[obj] = obj.matrix_world.copy()
        yield mx_dict  # 执行上下文管理器中的代码
    finally:
        if restore:
            for obj, mx in mx_dict.items():
                obj.matrix_world = mx


@contextmanager
def mouse_offset(op, event, scale=0.01, scale_shift=0.0025):
    try:
        op.mouseDX -= event.mouse_x
        op.mouseDY -= event.mouse_y
        scale_factor = scale_shift if event.shift else scale
        yield op.mouseDX * scale_factor, op.mouseDY * scale_factor
    finally:
        op.mouseDX = event.mouse_x
        op.mouseDY = event.mouse_y


class BVH_Helper:
    """BVH树构建器/碰撞检测器"""
    # state
    overlap = False

    def __init__(self):
        context = bpy.context

        # self.build_act_obj_mode = context.scene.place_tool.active_bbox_calc_mode
        self.build_act_obj_mode = 'ACCURATE'
        self.build_scn_obj_mode = context.scene.bas_place_tool.other_bbox_calc_mode
        self.build_act_inst = True
        self.build_scn_inst = context.scene.bas_place_tool.build_other_inst

    def build_viewlayer_objs(self):
        context = bpy.context

        for obj in context.view_layer.objects:
            if obj.hide_get():  # ignore hide obj
                continue
            elif obj.type not in C_OBJECT_TYPE_HAS_BBOX:  # ignore obj without bbox
                continue
            elif obj in context.object.children_recursive:  # ignore context obj children
                continue

            if obj is context.object:
                obj_A = AlignObject(obj, self.build_act_obj_mode, build_instance=self.build_act_inst)
                SCENE_OBJS[obj.name] = obj_A
                ALIGN_OBJ['active_name'] = obj.name
            else:
                SCENE_OBJS[obj.name] = AlignObject(obj, self.build_scn_obj_mode, build_instance=self.build_scn_inst)

    def is_overlap(self, context, exclude_obj_list=None):
        obj = context.object

        if obj is None:
            return
        elif context.object.type not in C_OBJECT_TYPE_HAS_BBOX:
            return

        active_name = ALIGN_OBJ.get('active_name')
        if not active_name:
            return
        active_align_obj = SCENE_OBJS.get(active_name)
        if not active_align_obj:
            return

        active_align_obj.bvh_tree_update()
        exclude_names = [o.name for o in exclude_obj_list if o is not None] if exclude_obj_list else []

        for obj_name, obj_A in SCENE_OBJS.items():
            if obj_name == active_name:
                continue
            scene_obj = bpy.context.scene.objects.get(obj_name)
            if not scene_obj:
                continue
            if scene_obj in context.object.children_recursive:
                continue
            if obj_name in exclude_names:
                continue
            if active_align_obj.bvh_tree.overlap(obj_A.bvh_tree):
                OVERLAP_OBJ['obj_name'] = obj_name
                return True

        OVERLAP_OBJ.clear()

    def check_objects_overlap(self, context, exclude_obj_list=None):
        if not hasattr(self, 'objs_A'): return

        exclude_names = [o.name for o in exclude_obj_list if o is not None] if exclude_obj_list else []

        for obj_name, obj_A in SCENE_OBJS.items():
            if obj_name in exclude_names:
                continue
            if self.objs_A.bvh_tree.overlap(obj_A.bvh_tree):
                OVERLAP_OBJ['obj_name'] = obj_name
                return True

        OVERLAP_OBJ.clear()

    def clear(self):
        OVERLAP_OBJ.clear()
        SCENE_OBJS.clear()


class ModalBase:
    bl_options = {'REGISTER', 'UNDO'}

    _handle = None  # 绘制
    cursor_modal = None  # 鼠标指针

    old_obj = None  # 原物体
    new_obj = None  # 复制物体

    # 光线投射
    tg_obj = None  # tg_obj: BVHTree.FromObject
    tg_bvh = None

    # 多物体
    ori_mx = {}
    off_cen_mx = {}
    off_bot_mx = {}

    # The drag's running total shown beside the pointer: radians for rotate, a factor for scale.
    initial_amount = 0.0

    # Where a move rests, read by the overlay; rotate and scale drags have none.
    contact = None
    contact_normal = Vector((0, 0, 1))
    pointer_hit = None
    follows = False
    # While sliding, the ring is the shadow below the selection and a dashed drop line joins them.
    contact_shadow = False
    drop_from = None

    @classmethod
    def poll(cls, context):
        if not poll_bas_place_operators(context):
            return False
        return context.object and context.object.select_get()

    # STATE
    # -------------------------------------------------------

    def stop_moving(self, exclude_obj_list=None):
        """物体是否需要停止移动"""
        if exclude_obj_list and len(exclude_obj_list) > 1:
            check = self.bvh_helper.check_objects_overlap
        else:
            check = self.bvh_helper.is_overlap

        return check(bpy.context, exclude_obj_list) and place_tool_props().coll_stop  # 先后顺序

    def invoke(self, context, event):
        self.axis, self.invert_axis = resolve_place_axis(context)

        self.clear_target()

        self.bvh_helper = BVH_Helper()

        self.handle_copy_event(context, event)
        self.init_mouse(event)
        self.init_context_obj(context)

        if context.object and len(context.selected_objects) > 1:
            self.store_muil_obj_info(context)
        else:
            self.selected_objs = [context.object]
        # 预构建
        self.bvh_helper.build_viewlayer_objs()
        self.append_handles()
        # 初始化颜色
        self.bvh_helper.check_objects_overlap(context, self.selected_objs)

        self._area = context.area
        self._start = {obj: obj.matrix_world.copy() for obj in (*self.selected_objs, context.object) if obj}
        self._amount = self.initial_amount
        self._raw_amount = self.initial_amount
        self._publish_hud(context, event)
        return {'RUNNING_MODAL'}

    def _snapped_step(self, change: float, event, *, step: float, scale: bool) -> float:
        """The change to apply for this event: the pointer's, or with Ctrl what reaches the nearest whole step.

        ``change`` is an angle, or a factor when ``scale``; the total shown is ``_amount``.
        """
        if scale:
            self._raw_amount *= change
            target = max(step, round(self._raw_amount / step) * step) if event.ctrl else self._raw_amount
            applied = target / self._amount if abs(self._amount) > 1e-9 else 1.0
        else:
            self._raw_amount += change
            target = round(self._raw_amount / step) * step if event.ctrl else self._raw_amount
            applied = target - self._amount
        self._amount = target
        return applied

    # FINISH
    # -------------------------------------------------------

    def _finish(self, context):
        self.remove_handles()
        scene_hud.clear(context, "place")

    def _held_objects(self) -> tuple[bpy.types.Object | None, ...]:
        """The objects this drag holds from the press to the release."""
        return (*self._start, *self.selected_objs, self.old_obj)

    def _lost_objects(self) -> bool:
        """Whether an object this drag holds was removed under it, by a timer for instance."""
        return any(obj is not None and not object_alive(obj) for obj in self._held_objects())

    def _abandon(self, context):
        """End the drag where it stands once an object it holds was removed: the others stay where they were
        dragged to, and nothing touches the removed one again."""
        logger.info("A drag ended early: an object it held was removed")
        self._finish(context)
        context.view_layer.update()
        return {"FINISHED"}

    def _cancel(self, context):
        """Put everything back; a Shift-duplicate drag removes the copies it made."""
        self._finish(context)
        if self._copies:
            sources, active = self._copy_sources
            for obj in self._copies:
                bpy.data.objects.remove(obj, do_unlink=True)
            for obj in sources:
                obj.select_set(True)
            context.view_layer.objects.active = active
        else:
            for obj, matrix in self._start.items():
                obj.matrix_world = matrix
        context.view_layer.update()
        return {"CANCELLED"}

    def _publish_hud(self, context, event):
        """Rotate and scale drags show their amount beside the pointer."""
        area = self._area
        if area is None:
            return
        caption, keys = self._hud(event)
        scene_hud.publish(context, scene_hud.SceneHud("place", area.as_pointer(), keys, caption,
                                                      (event.mouse_x, event.mouse_y), tool=TRANSFORM_TOOL))

    def _hud(self, event) -> tuple[scene_hud.HudCaption | None, tuple[scene_hud.HudKey, ...]]:
        return None, ()

    # INIT
    # -------------------------------------------------------

    def store_muil_obj_info(self, context):
        """选中多个物体时候，储存其信息"""
        self.ori_mx.clear()
        self.off_cen_mx.clear()
        self.off_bot_mx.clear()

        selected_objs = [obj for obj in context.selected_objects if obj.type in C_OBJECT_TYPE_HAS_BBOX]
        objs = [AlignObject(obj, is_local=False) for obj in selected_objs]
        if len(objs) != 0:

            objs_A = AlignObjects(objs)
            center = objs_A.get_bbox_center()
            if len(selected_objs) == 1:
                bottom = objs[0].get_axis_center(self.axis, self.invert_axis, is_local=False)
                top = objs[0].get_axis_center(self.axis, not self.invert_axis, is_local=False)
            else:
                bottom = objs_A.get_axis_center(self.axis, self.invert_axis)
                top = objs_A.get_axis_center(self.axis, not self.invert_axis)

            self.ori_bbox_pts = objs_A.get_bbox_pts()

            for obj in selected_objs:
                self.ori_mx[obj] = obj.matrix_world.copy()
                self.off_cen_mx[obj] = Matrix.Translation(obj.matrix_world.translation - center)
                self.off_bot_mx[obj] = Matrix.Translation(obj.matrix_world.translation - bottom)

            self.center = center
            self.bottom = bottom
            self.top = top
            self.objs = objs
            self.objs_A = objs_A

            ALIGN_OBJS['bottom'] = bottom
            ALIGN_OBJS['center'] = center
            ALIGN_OBJS['top'] = top
            # 存储到全局用于绘制gz/碰撞盒
            self.off_bbox_pts_mx = [Matrix.Translation(pt - center) for pt in self.ori_bbox_pts]
        else:
            self.bottom = context.object.matrix_world.translation
            selected_objs = [context.object]
        self.selected_objs = selected_objs

    def clear_target(self):
        """清理临时变量"""
        self.tg_obj = None
        self.tg_bvh = None

    def init_mouse(self, event):
        """初始化鼠标"""
        self.mouse_x = event.mouse_x
        self.mouse_y = event.mouse_y
        self.mouseDX = event.mouse_x
        self.mouseDY = event.mouse_y
        # start
        self.startX = event.mouse_x
        self.startY = event.mouse_y

    def init_context_obj(self, context):
        """初始化激活物体"""
        self.new_obj = None
        self.old_obj = context.object

        self.ori_matrix_world = context.object.matrix_world.copy()

    def set_cursor_modal(self, type='MOVE_X'):
        self.cursor_set = True
        bpy.context.window.cursor_set(type)

    def reset_cursor_modal(self):
        bpy.context.window.cursor_set('DEFAULT')
        bpy.context.window.cursor_modal_restore()

    # HANDLE
    # ----------------------------------------------------------------------------------------------

    def append_handles(self):
        # hide outline
        self.ori_show_outline_selected = bpy.context.space_data.overlay.show_outline_selected
        bpy.context.space_data.overlay.show_outline_selected = False

        if self.cursor_modal:
            self.set_cursor_modal(self.cursor_modal)
        # Never pass bpy.context into the draw callback — the reference goes stale and can crash Blender.
        self._handle = bpy.types.SpaceView3D.draw_handler_add(
            draw_bbox_callback, (self,), "WINDOW", "POST_PIXEL"
        )
        # modal
        bpy.context.window_manager.modal_handler_add(self)

    def remove_handles(self):
        # show outline
        bpy.context.space_data.overlay.show_outline_selected = self.ori_show_outline_selected

        self.reset_cursor_modal()

        if hasattr(self, '_handle'):
            bpy.types.SpaceView3D.draw_handler_remove(self._handle, 'WINDOW')

        self._handle = None

        self.bvh_helper.clear()

    # COPY
    # ----------------------------------------------------------------------------------------------

    def copy_obj(self, context):
        # Remember what the drag created so cancelling can remove it again.
        self._copies = []
        self._copy_sources = (tuple(context.selected_objects), context.object)
        if len(context.selected_objects) == 1:
            old_obj = context.object
            new_obj = context.object.copy()

            if _duplicate_mode() == 'COPY' and new_obj.data:
                new_data = old_obj.data.copy()
                new_obj.data = new_data

            context.collection.objects.link(new_obj)
            context.view_layer.objects.active = new_obj

            old_obj.select_set(False)
            new_obj.select_set(True)
            self._copies.append(new_obj)
        elif len(context.selected_objects) > 1:
            for obj in context.selected_objects:
                new_obj = obj.copy()
                if _duplicate_mode() == 'COPY' and new_obj.data:
                    new_data = obj.data.copy()
                    new_obj.data = new_data
                context.collection.objects.link(new_obj)
                if obj is context.object:
                    context.view_layer.objects.active = new_obj
                obj.select_set(False)
                new_obj.select_set(True)
                self._copies.append(new_obj)

    def handle_copy_event(self, context, event):
        self._copies = []
        self._copy_sources = ((), None)
        # Shift or Alt duplicates first, as the transform tool always did.
        if event.shift or event.alt:
            self.copy_obj(context)


class MoveEvent:
    # The turn added during this drag (wheel), shown in the caption.
    _turned = 0.0

    def get_rotate(self) -> float:
        if getattr(self, "old_obj", False):
            return self.old_obj.bas_place_tool_rotation
        return 0

    def set_rotate(self, value) -> None:
        if getattr(self, "old_obj", False):
            self.old_obj.bas_place_tool_rotation = value

    rotate = property(fget=get_rotate, fset=set_rotate)

    def get_z_offset(self) -> float:
        if getattr(self, "old_obj", False):
            return self.old_obj.bas_place_tool_z_offset
        return 0

    def set_z_offset(self, value) -> None:
        if getattr(self, "old_obj", False):
            self.old_obj.bas_place_tool_z_offset = value

    z_offset = property(fget=get_z_offset, fset=set_z_offset)

    def _rotate_snap_90deg_grid(self, wheel_up: bool) -> None:
        step_deg = 90.0
        current_deg = math.degrees(self.rotate)
        n_grid = round(current_deg / step_deg)
        on_grid = math.isclose(current_deg, n_grid * step_deg, rel_tol=0, abs_tol=1e-4)
        if wheel_up:
            new_deg = (
                current_deg + step_deg
                if on_grid
                else math.ceil(current_deg / step_deg) * step_deg
            )
        else:
            new_deg = (
                current_deg - step_deg
                if on_grid
                else math.floor(current_deg / step_deg) * step_deg
            )
        self.rotate = math.radians(new_deg)

    def update_event(self, event: bpy.types.Event):
        if event.type == "D":
            self.z_mode = event.value != "RELEASE"

        if event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            wheel_up = event.type == "WHEELUPMOUSE"

            pref = get_pref()

            # Ctrl switches between moving and placing, so Shift holds the fine steps.
            if self.z_mode:
                value = pref.bas_pt_event_normal_adsorption_z_offset
                if event.shift:
                    value = pref.bas_pt_event_ctrl_adsorption_z_offset
                elif event.alt:
                    value = pref.bas_pt_event_alt_adsorption_z_offset
            else:
                value = pref.bas_pt_event_normal_adsorption_angle
                if event.shift and event.alt:
                    before = self.rotate
                    self._rotate_snap_90deg_grid(wheel_up)
                    self._turned += self.rotate - before
                    return
                elif event.shift:
                    value = pref.bas_pt_event_ctrl_adsorption_angle
                elif event.alt:
                    value = pref.bas_pt_event_alt_adsorption_angle

            value = value if wheel_up else -value

            if self.z_mode:
                self.update_z_offset(value)
            else:
                self.update_rotate(value)

    def update_z_offset(self, value):
        self.z_offset += value * 0.1

    def update_rotate(self, value):
        self.rotate += math.radians(value)
        self._turned += math.radians(value)


class BAS_OT_move_object(ModalBase, MoveEvent, bpy.types.Operator):
    """Move: slide at the current height; hold Ctrl to place on the surface under the pointer"""
    bl_idname = "bas.move_object"
    bl_label = "Move"

    cursor_modal = 'SCROLL_XY'

    ori_mx = {}
    off_cen_mx = {}

    axis: EnumProperty(name='Axis', items=[('X', 'X', 'X'), ('Y', 'Y', 'Y'), ('Z', 'Z', 'Z')], default='Z', translation_context=PROP_TCTX)
    invert_axis: BoolProperty(name='Invert Axis', default=False, translation_context=PROP_TCTX)
    z_mode = None

    def invoke(self, context, event):
        self.axis, self.invert_axis = resolve_place_axis(context)

        self.clear_target()

        self.handle_copy_event(context, event)

        self.bvh_helper = BVH_Helper()

        self.init_mouse(event)
        self.init_context_obj(context)

        self.store_muil_obj_info(context)

        self._init_pivot_state(context)
        # 预构建
        self.bvh_helper.build_viewlayer_objs()
        self.append_handles()
        # 初始化颜色
        self.bvh_helper.is_overlap(context, self.selected_objs)

        self.z_mode = False
        # Alignment follows the preference; C flips it for this drag only.
        self.align_mode = get_pref().bas_place_align_mode
        self.align_flip = False
        self._board_mode = check_board_mode(context)
        self._area = context.area
        self.contact = None
        self.contact_normal = Vector((0, 0, 1))
        self.pointer_hit = None
        self.follows = False
        self.surface = SURFACE_GROUND
        self.surface_name = ""
        self._start = {obj: obj.matrix_world.copy() for obj in self._objects_to_rigid_move(context)}
        self._start_rotate, self._start_offset = self.rotate, self.z_offset
        # A plain drag slides; Ctrl places (the "Snap to Surface" preference swaps the two).
        self._magnet = bool(get_pref().bas_transform_snap_surface)
        self._mode = ""
        self._turned = 0.0
        self._height = 0.0
        self._level = False
        self._enter_mode(context, event, self._wanted_mode(event))
        self._publish_hud(context, event)
        return {'RUNNING_MODAL'}

    # SLIDE / PLACE
    # -------------------------------------------------------

    def _wanted_mode(self, event) -> str:
        ctrl = event.value != "RELEASE" if event.type in {"LEFT_CTRL", "RIGHT_CTRL"} else bool(event.ctrl)
        return "place" if ctrl != self._magnet else "slide"

    def _axis_vector(self) -> Vector:
        value = -1.0 if self.invert_axis else 1.0
        return Vector((value if self.axis == "X" else 0.0, value if self.axis == "Y" else 0.0,
                       value if self.axis == "Z" else 0.0))

    def _current_yaw(self) -> float:
        """The selection's turn about its up axis, measured the way placing applies ``rotate``."""
        rotation = self._pivot_mx.to_3x3().normalized()
        axis = self._axis_vector()
        align = axis.rotation_difference(rotation @ axis).to_matrix()
        residual = align.inverted() @ rotation
        start = axis.orthogonal().normalized()
        turned = residual @ start
        return math.atan2(axis.dot(start.cross(turned)), start.dot(turned))

    def _pointer_ray(self, context, event) -> tuple[Vector, Vector, Vector]:
        """The pointer's ray (origin, direction) and the view direction."""
        region, mouse_pos, rv3d = _resolve_view3d_at_event(context, event)
        origin = region_2d_to_origin_3d(region, rv3d, mouse_pos)
        direction = region_2d_to_vector_3d(region, rv3d, mouse_pos)
        return origin, direction, rv3d.view_rotation @ Vector((0.0, 0.0, -1.0))

    def _enter_mode(self, context, event, mode: str) -> None:
        """Start sliding or placing from where the selection is now, so switching never jumps."""
        self._mode = mode
        self._bases = {obj: obj.matrix_world.copy() for obj in self._objects_to_rigid_move(context)}
        self._pivot_base = self._pivot_mx.copy()
        self.contact_shadow = mode == "slide"
        if mode == "place":
            self.drop_from = None
            if place_tool_props().orient == "NORMAL":
                # Placing sets the turn about the up axis from ``rotate``: keep the selection's own.
                self.rotate = self._current_yaw()
            return
        origin, direction, view = self._pointer_ray(context, event)
        normal = slide_normal(view)
        self._level = abs(view.z) < LEVEL_SINE
        point = self._pivot_mx.translation.copy()
        self._slide = (point, normal, ray_plane(origin, direction, point, normal))
        self._lift = 0.0
        self._slide_contact(context)

    def _slide_move(self, context, event) -> None:
        """Move the selection with the pointer in the slide plane, keeping its height and turn."""
        point, normal, grab = self._slide
        origin, direction, _view = self._pointer_ray(context, event)
        hit = ray_plane(origin, direction, point, normal)
        if hit is None:
            return
        if grab is None:
            # The press point was off the plane (beyond the horizon): start from here.
            self._slide = (point, normal, hit)
            return
        shift = Matrix.Translation(hit - grab + Vector((0.0, 0.0, self._lift)))
        movers = list(self._bases)
        for obj, base in self._bases.items():
            obj.matrix_world = shift @ base
        self._pivot_mx = shift @ self._pivot_base
        if place_tool_props().ground_place:
            lift = clamp_objects_to_ground(movers)
            if lift:
                self._pivot_mx.translation.z += lift
        context.view_layer.update()
        self._slide_contact(context)

    def _slide_contact(self, context) -> None:
        """The overlay's shadow ring: the first surface straight below the selection."""
        pivot = self._pivot_mx.translation.copy()
        with exclude_ray_cast(self.selected_objs):
            floor = floor_below(context, pivot)
        below = Vector((pivot.x, pivot.y, floor.z if floor is not None else min(pivot.z, 0.0)))
        self.contact, self.contact_normal = below, Vector((0.0, 0.0, 1.0))
        self.follows, self.pointer_hit = False, None
        self._height = max(0.0, pivot.z - below.z)
        self.drop_from = pivot if self._height > 0.005 else None

    def _slide_wheel(self, context, event) -> None:
        """Wheel turns the sliding selection about its up axis; D with the wheel raises it."""
        wheel_up = event.type == "WHEELUPMOUSE"
        pref = get_pref()
        if self.z_mode:
            value = pref.bas_pt_event_normal_adsorption_z_offset
            if event.shift:
                value = pref.bas_pt_event_ctrl_adsorption_z_offset
            elif event.alt:
                value = pref.bas_pt_event_alt_adsorption_z_offset
            self._lift += (value if wheel_up else -value) * 0.1
            return
        value = pref.bas_pt_event_normal_adsorption_angle
        if event.shift:
            value = pref.bas_pt_event_ctrl_adsorption_angle
        elif event.alt:
            value = pref.bas_pt_event_alt_adsorption_angle
        angle = math.radians(value if wheel_up else -value)
        axis = (self._pivot_mx.to_3x3().normalized() @ self._axis_vector()).normalized()
        rotation = Matrix.Rotation(angle, 4, axis)
        # The slide adds its offset to the poses it started from, so each pose turns about its own pivot:
        # the current one about where the selection is, the starting one about where it started. Turning
        # the starting poses about the current pivot would swing them around it, and the next pointer
        # move would carry the selection away from its spot.
        now, start = self._pivot_mx.translation.copy(), self._pivot_base.translation.copy()
        turn_now = Matrix.Translation(now) @ rotation @ Matrix.Translation(-now)
        turn_start = Matrix.Translation(start) @ rotation @ Matrix.Translation(-start)
        for obj in list(self._bases):
            obj.matrix_world = turn_now @ obj.matrix_world
            self._bases[obj] = turn_start @ self._bases[obj]
        self._pivot_mx = turn_now @ self._pivot_mx
        self._pivot_base = turn_start @ self._pivot_base
        self._turned += angle
        context.view_layer.update()

    def _pivot_base_translation_world(self) -> Vector:
        """与旧版 TMP_PARENT 一致：底点沿世界轴减去 bbox 缝隙偏移。"""
        offset = get_pref().bas_place_tool_prefs.bbox.offset
        if self.invert_axis:
            offset = -offset
        p = self.bottom.copy()
        i = {"X": 0, "Y": 1, "Z": 2}[self.axis]
        p[i] -= offset
        return p

    def _init_pivot_state(self, context):
        """无临时 Empty：用枢轴世界矩阵表达刚体位移。
        必须用 decompose 的旋转分量：to_3x3() 含缩放，会导致 delta 非正交、多物体被放大/压扁。
        """
        p = self._pivot_base_translation_world()
        _loc, quat, _sca = context.object.matrix_world.decompose()
        r3 = quat.to_matrix()
        r4 = r3.to_4x4()
        self._locked_rot_4 = r4.copy()
        self._pivot_rot_prev = r3.copy()
        self._pivot_mx = Matrix.Translation(p) @ r4

    def _objects_to_rigid_move(self, context):
        """仅移动选区根物体；子物体随父级变换。激活物体不在选区内时一并参与(与旧 CHILD_OF 行为一致)。

        Every selected root moves, cameras and empties included: only models measure the selection's box.
        """
        selected = [*self.selected_objs, *(o for o in context.selected_objects if o not in self.selected_objs)]
        sel_set = set(selected)
        movers = [o for o in selected if o.parent not in sel_set]
        act = context.object
        if act and act not in sel_set:
            p = act.parent
            if p not in sel_set:
                movers.append(act)
        return movers

    def _compute_pivot_matrix(self, context, world_loc: Vector, normal: Vector) -> Matrix:
        i = {"X": 0, "Y": 1, "Z": 2}[self.axis]
        sign = -1 if self.invert_axis else 1
        z_off = Vector((0, 0, 0))
        z_off[i] = self.z_offset * sign
        if place_tool_props().orient != "NORMAL":
            return (
                Matrix.Translation(world_loc)
                @ self._locked_rot_4
                @ Matrix.Translation(z_off)
            )
        r3 = self._pivot_rotation_3x3(normal)
        return Matrix.Translation(world_loc) @ r3.to_4x4() @ Matrix.Translation(z_off)

    def _pivot_rotation_3x3(self, normal: Vector):
        """对齐法向与扭转角；更新 self._pivot_rot_prev(替代对临时 Empty 的 clear_rotate)。"""
        v = -1 if self.invert_axis else 1
        if self.axis == "Z":
            z = Vector((0, 0, v))
        elif self.axis == "Y":
            z = Vector((0, v, 0))
        else:
            z = Vector((v, 0, 0))

        self.rotate_clear = self._pivot_rot_prev.to_quaternion()

        for a in ["x", "y", "z"]:
            if a == self.axis.lower():
                continue

            if self.invert_axis:
                if a == "z":
                    setattr(self.rotate_clear, "x", math.radians(180))
                    setattr(self.rotate_clear, "y", math.radians(0))

            setattr(self.rotate_clear, a, 0)

        self.rotate_clear = self.rotate_clear.to_matrix()
        try:
            offset_q = z.rotation_difference(normal)
        except Exception:
            offset_q = Vector((0, 0, 1)).rotation_difference(z)

        z_rot = offset_q.to_matrix()

        zq = z_rot.to_quaternion()
        v = -1 if self.invert_axis else 1
        match self.axis:
            case "X":
                axis = zq @ Vector((v, 0, 0))
            case "Y":
                axis = zq @ Vector((0, v, 0))
            case "Z":
                axis = zq @ Vector((0, 0, v))
            case _:
                axis = zq @ Vector((0, 0, v))

        mouse_rot = Matrix.Rotation(self.rotate, 4, axis)
        rot = mouse_rot.to_3x3() @ z_rot
        self._pivot_rot_prev = rot.copy()
        return rot

    def modal(self, context, event):
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        if self._lost_objects():
            return self._abandon(context)
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            return self._cancel(context)
        mode = self._wanted_mode(event)
        if mode != self._mode:
            # Ctrl pressed or released mid-drag: continue from here in the other mode.
            self._enter_mode(context, event, mode)
        if self._mode == "slide" and event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            self._slide_wheel(context, event)
        elif self._mode == "slide" and event.type == "D":
            self.z_mode = event.value != "RELEASE"
        else:
            self.update_event(event)

        if event.type == "C" and event.value == "RELEASE":
            self.align_flip = not self.align_flip
        if event.type == "G" and event.value == "RELEASE":
            prop = context.scene.bas_place_tool
            prop.ground_place = not prop.ground_place
        if event.type == "R" and event.value == "RELEASE" and self._mode == "place":
            self.rotate = 0
            self.z_offset = 0
            self._turned = 0.0
        if event.type == "Z" and event.value == "RELEASE":
            self.z_offset = 0

        if event.type in {"MOUSEMOVE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "R", "Z", "D", "C", "G",
                          "LEFT_CTRL", "RIGHT_CTRL"}:
            if self._mode == "place":
                self.handle_multi_obj(context, event)
            else:
                self._slide_move(context, event)
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self.tg_obj = None
            for o in self.selected_objs:
                o.select_set(True)
            context.view_layer.objects.active = self.old_obj
            self._finish(context)
            return {"FINISHED"}

        self._publish_hud(context, event)
        return {"RUNNING_MODAL"}

    def _cancel(self, context):
        if not self._copies:
            self.rotate, self.z_offset = self._start_rotate, self._start_offset
        return super()._cancel(context)

    def _held_objects(self) -> tuple[bpy.types.Object | None, ...]:
        return (*super()._held_objects(), *self._bases)

    def _resolve_rest(self, context, result, target_obj, view_point, world_loc, normal, location) -> Rest:
        """Where the selection rests for this pointer ray (selection hidden by the caller)."""
        self.tg_obj = target_obj if result else None
        if not result:
            self.follows, self.surface, self.surface_name = False, SURFACE_GROUND, ""
            return Rest(world_loc, Vector((0, 0, 1)), False, SURFACE_GROUND)
        target = target_obj.original
        kind = surface_kind(target)
        follows = follows_surface(self.align_mode, kind, flipped=self.align_flip)
        direction = (location - view_point).normalized()
        floor = None
        if kind == SURFACE_BOARD and not follows and not self._board_mode:
            floor = floor_below(context, location + facing_normal(normal, direction) * BOARD_CLEARANCE * 2)
        rest = resolve_rest(kind, follows, location, normal, direction, floor=floor, board_mode=self._board_mode)
        self.follows, self.surface, self.surface_name = rest.follows, rest.kind, target.name
        return rest

    def handle_multi_obj(self, context, event):
        self.bvh_helper.is_overlap(context)

        ground_enabled = place_tool_props().ground_place

        with exclude_ray_cast(self.selected_objs):
            result, target_obj, view_point, world_loc, normal, location, matrix = ray_cast(
                context, event
            )
            rest = self._resolve_rest(context, result, target_obj, view_point, world_loc, normal, location)
            self.normal = rest.normal
            world_loc = rest.location
            if rest.push is not None:
                # Stand in front of the board instead of half inside it.
                points = self.objs_A.get_bbox_pts() if hasattr(self, "objs_A") else [world_loc]
                world_loc = world_loc + rest.push * (half_depth(points, rest.push) + BOARD_CLEARANCE)
            self.contact, self.contact_normal = world_loc.copy(), rest.normal.copy()
            self.pointer_hit = location.copy() if result and rest.push is not None else None

            movers = self._objects_to_rigid_move(context)
            with store_objs_mx(
                movers, self.stop_moving(exclude_obj_list=[self.tg_obj])
            ):
                p_new = self._compute_pivot_matrix(context, world_loc, self.normal)
                delta = p_new @ self._pivot_mx.inverted()
                for obj in movers:
                    obj.matrix_world = delta @ obj.matrix_world
                self._pivot_mx = p_new
                if ground_enabled:
                    delta_z = clamp_objects_to_ground(movers)
                    if delta_z:
                        self._pivot_mx.translation.z += delta_z
                if hasattr(self, "objs_A"):
                    self.objs_A.bvh_tree_update()
                    offset_mx = Matrix.Translation(world_loc - self.center)
                    ALIGN_OBJS["bbox_pts"] = self.objs_A.get_bbox_pts()
                    ALIGN_OBJS["top"] = offset_mx @ self.top
                    ALIGN_OBJS["center"] = offset_mx @ self.top
                    ALIGN_OBJS["bottom"] = self._pivot_mx.translation.copy()
                    ALIGN_OBJS["size"] = self.objs_A.size
                context.view_layer.update()

    def _publish_hud(self, context, event):
        """What the drag will do, beside the pointer, and the keys it accepts."""
        area = self._area
        if area is None:
            return
        ground = place_tool_props().ground_place
        ctrl_active = self._wanted_mode(event) != ("place" if self._magnet else "slide")
        switch = _T("Move") if self._magnet else _T("Place")
        if self._mode == "slide":
            caption = move_caption(self._height, self._turned, level=self._level)
            keys = move_keys(ctrl=switch, ctrl_active=ctrl_active, z_mode=bool(self.z_mode))
        else:
            caption = placement_caption(self.surface, self.surface_name, self.follows,
                                        board_front=self.pointer_hit is not None, board_mode=self._board_mode,
                                        flipped=self.align_flip, rotation=self._turned, offset=self.z_offset,
                                        above_ground=ground)
            keys = placement_keys(z_mode=bool(self.z_mode), flipped=self.align_flip, above_ground=ground,
                                  ctrl=switch, ctrl_active=ctrl_active)
        scene_hud.publish(context, scene_hud.SceneHud("place", area.as_pointer(), keys, caption,
                                                      (event.mouse_x, event.mouse_y), tool=TRANSFORM_TOOL))


class BAS_OT_rotate_object(ModalBase, bpy.types.Operator):
    """Rotate\nShift: Duplicate\nAlt: Set Axis"""
    bl_idname = "bas.rotate_object"
    bl_label = 'Rotate'

    cursor_modal = 'SCROLL_X'

    obj_name: StringProperty(name='Object Name', translation_context=PROP_TCTX)
    axis: EnumProperty(items=[('X', 'X', 'X'), ('Y', 'Y', 'Y'), ('Z', 'Z', 'Z')], translation_context=PROP_TCTX)
    invert_axis: BoolProperty(name='Invert Axis', default=False, translation_context=PROP_TCTX)

    precision = 3

    def handle_obj(self, context, event):
        self.bvh_helper.is_overlap(context)

        with mouse_offset(self, event) as (offset_x, offset_y):
            offset = offset_x

        if event.alt:
            offset *= 4
        # Ctrl snaps the turn to the wheel's angle step (15 degrees by default).
        angle = self._snapped_step(-offset, event, scale=False,
                                   step=math.radians(get_pref().bas_pt_event_normal_adsorption_angle))
        _axis = {'X': 0, 'Y': 1, 'Z': 2}[self.axis]

        obj_name = ALIGN_OBJ.get('active_name')
        if not obj_name:
            return
        obj_A = SCENE_OBJS.get(obj_name)
        if not obj_A:
            return

        pivot = obj_A.get_bbox_center(is_local=False)
        # get rotate axis

        call = obj_A.size[_axis] != 0
        # if call is False and context.object.type == "LIGHT":
        #     obj_A = ALIGN_OBJ["active"] = AlignObject(context.object,
        #                                               "ACCURATE", True)
        #     pivot = obj_A.get_bbox_center(is_local=False)
        #     z = pivot - obj_A.get_axis_center(self.axis, self.invert_axis, is_local=False)
        if call:
            z = pivot - obj_A.get_axis_center(self.axis, self.invert_axis, is_local=False)
        else:
            if self.axis == 'Z':
                pt = obj_A.mx @ Vector((obj_A.min_x, obj_A.min_y, 0))
                pt1 = obj_A.mx @ Vector((obj_A.min_x, obj_A.max_y, 0))
                pt2 = obj_A.mx @ Vector((obj_A.max_x, obj_A.max_y, 0))

            elif self.axis == 'Y':
                pt = obj_A.mx @ Vector((obj_A.min_x, 0, obj_A.min_z))
                pt1 = obj_A.mx @ Vector((obj_A.min_x, 0, obj_A.max_z))
                pt2 = obj_A.mx @ Vector((obj_A.max_x, 0, obj_A.max_z))
            else:
                pt = obj_A.mx @ Vector((0, obj_A.min_y, obj_A.min_z))
                pt1 = obj_A.mx @ Vector((0, obj_A.min_y, obj_A.max_z))
                pt2 = obj_A.mx @ Vector((0, obj_A.max_y, obj_A.max_z))

            v1 = pt1 - pt  # 垂直于x轴的向量
            v2 = pt2 - pt  # 垂直于x轴的向量
            z = -v1.cross(v2)  # 垂直于x轴的向量

        rot = Matrix.Rotation(angle, 4, z)
        rot_matrix = (
                Matrix.Translation(pivot) @
                Matrix.Diagonal(Vector((1,) * 3)).to_4x4() @
                rot @
                Matrix.Translation(-pivot)
        )
        with store_objs_mx([context.object], self.stop_moving()):
            context.object.matrix_world = rot_matrix @ context.object.matrix_world
            context.object.rotation_euler = [round(r, self.precision) for r in context.object.rotation_euler]

    def handle_multi_obj(self, context, event):
        with mouse_offset(self, event) as (offset_x, offset_y):
            offset = offset_x

        if event.alt:
            offset *= 4
        angle = self._snapped_step(-offset, event, scale=False,
                                   step=math.radians(get_pref().bas_pt_event_normal_adsorption_angle))
        z = Vector((0, 0, 1))
        pivot = self.bottom
        rot_matrix = (
                Matrix.Translation(pivot) @
                Matrix.Diagonal(Vector((1,) * 3)).to_4x4() @
                Matrix.Rotation(angle, 4, z) @
                Matrix.Translation(-pivot)
        )

        with store_objs_mx(self.selected_objs,
                           self.stop_moving(exclude_obj_list=[self.tg_obj] + self.selected_objs)):
            for obj in self.selected_objs:
                obj.matrix_world = rot_matrix @ obj.matrix_world
                obj.rotation_euler = [round(r, self.precision) for r in obj.rotation_euler]
            self.objs_A.bvh_tree_update()

        ALIGN_OBJS['top'] = rot_matrix @ ALIGN_OBJS['top']
        ALIGN_OBJS['center'] = rot_matrix @ self.center
        ALIGN_OBJS['bottom'] = rot_matrix @ self.bottom
        ALIGN_OBJS['bbox_pts'] = self.objs_A.get_bbox_pts()
        ALIGN_OBJS['size'] = self.objs_A.size

    def modal(self, context, event):
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        if self._lost_objects():
            return self._abandon(context)
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            return self._cancel(context)
        if event.type == 'MOUSEMOVE':
            if context.object and len(context.selected_objects) == 1:
                self.handle_obj(context, event)
            elif context.object and len(context.selected_objects) > 1:
                self.handle_multi_obj(context, event)

        elif event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            self._finish(context)
            return {'FINISHED'}

        self._publish_hud(context, event)
        return {'RUNNING_MODAL'}

    def _hud(self, event):
        degrees = math.degrees(self._amount)
        caption = scene_hud.HudCaption(_T("Rotate {angle}°").format(angle=f"{degrees:+.0f}" if round(degrees) else "0"))
        keys = (
            scene_hud.HudKey(("Shift",), _T("Fine"), active=event.shift),
            scene_hud.HudKey(("Ctrl",), _T("Snap"), active=event.ctrl),
            scene_hud.HudKey(("Alt",), _T("Faster"), active=event.alt),
            scene_hud.HudKey(("Esc",), _T("Cancel")),
        )
        return caption, keys


class BAS_OT_scale_object(ModalBase, bpy.types.Operator):
    """Scale\nShift: Duplicate\nAlt: Set Axis"""
    bl_idname = "bas.scale_object"
    bl_label = 'Scale'
    bl_options = {'REGISTER', 'UNDO'}

    cursor_modal = 'SCROLL_XY'
    precision = 3
    initial_amount = 1.0
    # Below this many pixels from the pivot (UI scale 1) the ratio would jump; distances are clamped to it.
    min_reach = 12.0

    def invoke(self, context, event):
        result = super().invoke(context, event)
        # The handle sits on a top corner and the selection scales about its bottom centre: pulling the handle
        # away from that point on screen grows it, pushing toward it shrinks it.
        pivot = self._pivot(context)
        projected = (location_3d_to_region_2d(context.region, context.region_data, pivot)
                     if pivot is not None and context.region_data is not None else None)
        self._pivot_2d = Vector((projected.x, projected.y)) if projected is not None else None
        self._reach = self._distance(context, event)
        return result

    def _pivot(self, context):
        """The point the drag scales about: the bottom centre, as ``handle_obj`` and ``handle_multi_obj`` use it."""
        if len(context.selected_objects) > 1:
            return self.bottom
        obj_A = SCENE_OBJS.get(ALIGN_OBJ.get('active_name') or "")
        return obj_A.get_axis_center(self.axis, self.invert_axis, is_local=False) if obj_A else None

    def _distance(self, context, event) -> float:
        floor = self.min_reach * context.preferences.system.ui_scale
        if self._pivot_2d is None:
            return floor
        return max(floor, (Vector((event.mouse_region_x, event.mouse_region_y)) - self._pivot_2d).length)

    def _radial_change(self, context, event) -> float:
        """This event's factor: the change in the pointer's distance from the pivot (Shift halves it)."""
        reach = self._distance(context, event)
        change = reach / self._reach
        self._reach = reach
        return change ** 0.5 if event.shift else change

    def handle_obj(self, context, event):
        self.bvh_helper.is_overlap(context)
        change = self._radial_change(context, event)

        obj_name = ALIGN_OBJ.get('active_name')
        if not obj_name:
            return
        self.obj_A = SCENE_OBJS.get(obj_name)
        if not self.obj_A:
            return

        # Ctrl snaps the size to whole tenths.
        offset = self._snapped_step(change, event, step=0.1, scale=True)

        scale_factor = Vector((offset,) * 3)
        pivot = self.obj_A.get_axis_center(self.axis, self.invert_axis, is_local=False)
        scale_matrix = (
                Matrix.Translation(pivot) @
                Matrix.Diagonal(scale_factor).to_4x4() @
                Matrix.Translation(-pivot)
        )

        with store_objs_mx([self.obj_A.obj], self.stop_moving()):
            context.object.matrix_world = scale_matrix @ context.object.matrix_world
            context.object.scale = [
                quantize_object_scale(s, self.precision) for s in context.object.scale
            ]

    def handle_multi_obj(self, context, event):
        change = self._radial_change(context, event)

        obj_name = ALIGN_OBJ.get('active_name')
        if not obj_name:
            return
        self.obj_A = SCENE_OBJS.get(obj_name)
        if not self.obj_A:
            return

        # Ctrl snaps the size to whole tenths.
        offset = self._snapped_step(change, event, step=0.1, scale=True)
        scale_factor = Vector((offset,) * 3)
        pivot = self.bottom

        scale_matrix = (
                Matrix.Translation(pivot) @
                Matrix.Diagonal(scale_factor).to_4x4() @
                Matrix.Translation(-pivot)
        )

        with store_objs_mx(self.selected_objs, self.stop_moving(exclude_obj_list=[self.tg_obj] + self.selected_objs)):
            for obj in self.selected_objs:
                obj.matrix_world = scale_matrix @ obj.matrix_world
                obj.scale = [
                    quantize_object_scale(s, self.precision) for s in obj.scale
                ]
            self.objs_A.bvh_tree_update()

        ALIGN_OBJS['top'] = scale_matrix @ ALIGN_OBJS['top']
        ALIGN_OBJS['center'] = scale_matrix @ self.center
        ALIGN_OBJS['bottom'] = scale_matrix @ self.bottom
        ALIGN_OBJS['bbox_pts'] = self.objs_A.get_bbox_pts()
        ALIGN_OBJS['size'] = self.objs_A.size

    def modal(self, context, event):
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        if self._lost_objects():
            return self._abandon(context)
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            return self._cancel(context)
        if event.type == 'MOUSEMOVE':
            if context.object and len(context.selected_objects) == 1:
                self.handle_obj(context, event)
            elif context.object and len(context.selected_objects) > 1:
                self.handle_multi_obj(context, event)

        elif event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            self._finish(context)
            return {'FINISHED'}

        self._publish_hud(context, event)
        return {'RUNNING_MODAL'}

    def _hud(self, event):
        percent = round(self._amount * 100)
        caption = scene_hud.HudCaption(_T("Scale {percent}%").format(percent=percent))
        keys = (
            scene_hud.HudKey(("Shift",), _T("Fine"), active=event.shift),
            scene_hud.HudKey(("Ctrl",), _T("Snap"), active=event.ctrl),
            scene_hud.HudKey(("Esc",), _T("Cancel")),
        )
        return caption, keys


classes = (
    BAS_OT_move_object,
    BAS_OT_rotate_object,
    BAS_OT_scale_object,
)

register, unregister = bpy.utils.register_classes_factory(classes)
