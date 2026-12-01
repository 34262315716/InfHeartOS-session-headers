import math

import bpy
import gpu
from bpy_extras.view3d_utils import (
    region_2d_to_location_3d,
    region_2d_to_origin_3d,
    region_2d_to_vector_3d,
)
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from . import get_pref, scene_hud
from .board_mode import check_board_mode
from .ground_place import clamp_objects_to_ground
from .point_pick import nearer_than_ray, pick_point
from .placement_alignment import (
    BOARD_CLEARANCE, SURFACE_BOARD, SURFACE_GROUND, Rest, facing_normal, floor_below, follows_surface,
    ground_point, half_depth, resolve_rest, surface_kind,
)
from ..i18n import _T


def _find_view3d_area_at(window: bpy.types.Window | None, x: int, y: int):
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


def _view3d_region_3d(area: bpy.types.Area | None):
    if area is None or area.type != "VIEW_3D":
        return None
    space = area.spaces.active
    if space is None or space.type != "VIEW_3D":
        return None
    return space.region_3d


def _resolve_view3d_at_event(context: bpy.types.Context, event: bpy.types.Event):
    """Resolve VIEW_3D WINDOW region + region_3d from mouse (imgui 触发时 context.space_data 可能不是视口)."""
    window = getattr(context, "window", None)
    area, region = _find_view3d_area_at(window, event.mouse_x, event.mouse_y)
    if area is not None and region is not None:
        rv3d = _view3d_region_3d(area)
        if rv3d is not None:
            mouse_pos = (event.mouse_x - region.x, event.mouse_y - region.y)
            return region, mouse_pos, rv3d

    area = getattr(context, "area", None)
    if area and area.type == "VIEW_3D":
        win = next((r for r in area.regions if r.type == "WINDOW"), None)
        rv3d = _view3d_region_3d(area)
        if win is not None and rv3d is not None:
            mouse_pos = (event.mouse_x - win.x, event.mouse_y - win.y)
            return win, mouse_pos, rv3d

    region = context.region
    rv3d = getattr(getattr(context, "space_data", None), "region_3d", None)
    return region, (event.mouse_region_x, event.mouse_region_y), rv3d


def _view3d_window_region_mouse(context: bpy.types.Context, event: bpy.types.Event):
    """3D 视口用 WINDOW 子区域 + 与之一致的鼠标坐标(避免 execute 进 modal 时 context.region 为 header 等导致 mouse_region 与投影 region 不一致)。"""
    region, mouse_pos, _rv3d = _resolve_view3d_at_event(context, event)
    return region, mouse_pos


def ray_cast(context, event):
    region, mouse_pos, rv3d = _resolve_view3d_at_event(context, event)
    if region is None or rv3d is None:
        return False, Vector(), Vector((0, 0, 1)), None, Vector()

    depsgraph = context.view_layer.depsgraph

    view_origin = region_2d_to_origin_3d(region, rv3d, mouse_pos)
    view_dir = region_2d_to_vector_3d(region, rv3d, mouse_pos)
    # Empty space lands on the ground where the ray meets it, as "Drop to the ground" says; above the
    # horizon (and in level views) it stays in the view.
    world_loc = ground_point(view_origin, view_dir) or region_2d_to_location_3d(region, rv3d, mouse_pos, view_dir)

    result, location, normal, _index, obj, _matrix = context.scene.ray_cast(
        depsgraph, view_origin, view_dir
    )
    # The scene ray never hits point clouds: a cloud point in front of its hit wins, standing things upright.
    point = pick_point(context, region, rv3d, tuple(mouse_pos))
    if nearer_than_ray(point, result, location if result else None, view_origin, view_dir):
        return True, point.location.copy(), Vector((0, 0, 1)), point.obj, world_loc
    return result, location, normal, obj, world_loc


_CURSOR_COLOR = (0.56, 0.57, 1.0, 0.95)
_HUD_OWNER = "import-place"


def placement_caption(surface: str, name: str, follows: bool, *, board_front: bool, board_mode: bool,
                      flipped: bool, rotation: float, offset: float, above_ground: bool) -> scene_hud.HudCaption:
    """The pointer caption shared by the place tool and import-and-place drags."""
    if surface == SURFACE_GROUND or not name:
        title = _T("Drop to the ground")
    elif board_front:
        title = (_T("In front of “{name}”") if board_mode else _T("On the floor in front of “{name}”")).format(name=name)
    elif follows:
        title = (_T("Stick to “{name}”") if surface == SURFACE_BOARD else _T("Follow “{name}”")).format(name=name)
    else:
        title = _T("Put on “{name}”").format(name=name)
    details = []
    if flipped:
        details.append(_T("C: this drag only"))
    degrees = round(math.degrees(rotation))
    if degrees:
        details.append(_T("Rotated {angle}°").format(angle=degrees))
    if abs(offset) > 1e-6:
        details.append((_T("Raised {distance} m") if offset > 0 else _T("Lowered {distance} m"))
                       .format(distance=f"{abs(offset):.2f}"))
    if above_ground:
        details.append(_T("Kept above the ground"))
    return scene_hud.HudCaption(title, _T("Follows surface") if follows else _T("Stay upright"),
                                "accent" if follows else "neutral", " · ".join(details))


def placement_keys(*, z_mode: bool, flipped: bool, above_ground: bool, ctrl: str = "",
                   ctrl_active: bool = False) -> tuple[scene_hud.HudKey, ...]:
    """Keys of a placing drag; ``ctrl`` names what holding Ctrl switches to (the transform tool's drag)."""
    keys = (
        scene_hud.HudKey((_T("Wheel"),), _T("Rotate")),
        scene_hud.HudKey(("D", _T("Wheel")), _T("Raise"), active=z_mode),
        scene_hud.HudKey(("C",), _T("Flip alignment"), active=flipped),
        scene_hud.HudKey(("G",), _T("Above ground"), active=above_ground),
    )
    if ctrl:
        return (scene_hud.HudKey(("Ctrl",), ctrl, active=ctrl_active), *keys, scene_hud.HudKey(("Esc",), _T("Cancel")))
    return (*keys, scene_hud.HudKey(("R",), _T("Reset")), scene_hud.HudKey(("Esc",), _T("Cancel")))


def move_caption(height: float, turned: float, *, level: bool) -> scene_hud.HudCaption:
    """The pointer caption of a plain drag: it slides at its height, or facing a nearly level view."""
    details = []
    if height > 0.005:
        details.append(_T("{distance} m above the ground").format(distance=f"{height:.2f}"))
    degrees = round(math.degrees(turned))
    if degrees:
        details.append(_T("Rotated {angle}°").format(angle=degrees))
    return scene_hud.HudCaption(_T("Move"), _T("Facing the view") if level else _T("Keep height"), "neutral",
                                " · ".join(details), tone="neutral")


def move_keys(*, ctrl: str, ctrl_active: bool, z_mode: bool) -> tuple[scene_hud.HudKey, ...]:
    """Keys of a plain drag; ``ctrl`` names what holding Ctrl switches to."""
    return (
        scene_hud.HudKey(("Ctrl",), ctrl, active=ctrl_active),
        scene_hud.HudKey((_T("Wheel"),), _T("Rotate")),
        scene_hud.HudKey(("D", _T("Wheel")), _T("Raise"), active=z_mode),
        scene_hud.HudKey(("Esc",), _T("Cancel")),
    )


_CURSOR_CIRCLE_SEGMENTS = 32


def _object_ground_rect(obj: bpy.types.Object) -> list[Vector] | None:
    """物体世界空间 AABB 底面的四个角点(放置光标的黄色底框)。"""
    try:
        corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    except (AttributeError, ReferenceError):
        return None
    if not corners:
        return None
    min_x = min(c.x for c in corners)
    max_x = max(c.x for c in corners)
    min_y = min(c.y for c in corners)
    max_y = max(c.y for c in corners)
    min_z = min(c.z for c in corners)
    if max_x - min_x < 1e-9 and max_y - min_y < 1e-9:
        return None
    return [
        Vector((min_x, min_y, min_z)),
        Vector((max_x, min_y, min_z)),
        Vector((max_x, max_y, min_z)),
        Vector((min_x, max_y, min_z)),
    ]


def _placement_circle(center: Vector, normal: Vector, radius: float) -> list[Vector]:
    """放置点处与表面对齐的圆环顶点。"""
    axis = normal.normalized() if normal.length_squared > 1e-12 else Vector((0, 0, 1))
    rotation = Vector((0, 0, 1)).rotation_difference(axis).to_matrix()
    points = []
    for i in range(_CURSOR_CIRCLE_SEGMENTS):
        angle = (i / _CURSOR_CIRCLE_SEGMENTS) * math.tau
        local = Vector((math.cos(angle) * radius, math.sin(angle) * radius, 0.0))
        points.append(center + rotation @ local)
    return points


def _has_bas_place_props(obj):
    return hasattr(obj, "bas_place_tool_rotation") and hasattr(
        obj, "bas_place_tool_z_offset"
    )


def _has_ph_place_props(obj):
    return hasattr(obj, "place_tool_rotation") and hasattr(obj, "place_tool_z_offset")


class MoveEvent:
    """滚轮旋转/Z偏移 mixin。"""

    NORMAL_ANGLE_STEP = 15
    CTRL_ANGLE_STEP = 5
    ALT_ANGLE_STEP = 1

    NORMAL_Z_STEP = 0.1
    CTRL_Z_STEP = 0.01
    ALT_Z_STEP = 0.001

    z_mode = False

    def _init_alignment(self, context: bpy.types.Context) -> None:
        """Alignment follows the preference; C flips it for this drag only."""
        self._align_flip = False
        self._board_mode = check_board_mode(context)
        self._hud_area = getattr(context, "area", None)
        self._surface, self._surface_name, self._follows, self._pointer_hit = SURFACE_GROUND, "", False, None

    def _resolve_rest(self, context: bpy.types.Context, event: bpy.types.Event,
                      hidden: tuple[bpy.types.Object, ...]) -> Rest:
        """Where the dragged objects rest for this pointer ray, with ``hidden`` excluded from it."""
        for obj in hidden:
            obj.hide_set(True)
        try:
            hit, location, normal, target, world_loc = ray_cast(context, event)
            self._pointer_hit = None
            if not hit:
                self._surface, self._surface_name, self._follows = SURFACE_GROUND, "", False
                return Rest(world_loc, Vector((0, 0, 1)), False, SURFACE_GROUND)
            target = target.original if target is not None else None
            kind = surface_kind(target)
            follows = follows_surface(get_pref().bas_place_align_mode, kind, flipped=self._align_flip)
            region, mouse_pos, rv3d = _resolve_view3d_at_event(context, event)
            direction = region_2d_to_vector_3d(region, rv3d, mouse_pos)
            floor = None
            if kind == SURFACE_BOARD and not follows and not self._board_mode:
                floor = floor_below(context, location + facing_normal(normal, direction) * BOARD_CLEARANCE * 2)
            rest = resolve_rest(kind, follows, location, normal, direction, floor=floor, board_mode=self._board_mode)
            self._surface, self._follows = rest.kind, rest.follows
            self._surface_name = target.name if target is not None else ""
            if rest.push is not None:
                self._pointer_hit = location.copy()
            return rest
        finally:
            for obj in hidden:
                obj.hide_set(False)
                obj.select_set(True)

    @staticmethod
    def _pushed(rest: Rest, location: Vector, objects: tuple[bpy.types.Object, ...]) -> Vector:
        """Move an upright object out in front of the board under the pointer."""
        if rest.push is None:
            return location
        corners = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
        return location + rest.push * (half_depth(corners, rest.push) + BOARD_CLEARANCE)

    @staticmethod
    def _tool_ground_place(context: bpy.types.Context):
        scene = getattr(context, "scene", None)
        if not scene:
            return None
        tool_prop = getattr(scene, "bas_place_tool", None)
        if tool_prop is None or not hasattr(tool_prop, "ground_place"):
            return None
        return bool(tool_prop.ground_place)

    def _get_ground_place(self) -> bool:
        context = getattr(bpy, "context", None)
        if context is not None:
            tool_value = self._tool_ground_place(context)
            if tool_value is not None:
                return tool_value
        return bool(getattr(self, "ground_place", False))

    def _set_ground_place(self, value: bool) -> None:
        enabled = bool(value)
        self.ground_place = enabled
        context = getattr(bpy, "context", None)
        if context is not None:
            scene = getattr(context, "scene", None)
            tool_prop = getattr(scene, "bas_place_tool", None) if scene else None
            if tool_prop is not None and hasattr(tool_prop, "ground_place"):
                tool_prop.ground_place = enabled

    @property
    def _rotate(self):
        obj = getattr(self, "obj", None)
        if not obj:
            return 0.0
        if _has_bas_place_props(obj):
            return obj.bas_place_tool_rotation
        if _has_ph_place_props(obj):
            return obj.place_tool_rotation
        return obj.blender_ai_studio_property.image_plane_rotation

    @_rotate.setter
    def _rotate(self, value):
        obj = getattr(self, "obj", None)
        if not obj:
            return
        if _has_bas_place_props(obj):
            obj.bas_place_tool_rotation = value
        elif _has_ph_place_props(obj):
            obj.place_tool_rotation = value
        obj.blender_ai_studio_property.image_plane_rotation = value

    @property
    def _z_offset(self):
        obj = getattr(self, "obj", None)
        if not obj:
            return 0.0
        if _has_bas_place_props(obj):
            return obj.bas_place_tool_z_offset
        if _has_ph_place_props(obj):
            return obj.place_tool_z_offset
        return obj.blender_ai_studio_property.image_plane_z_offset

    @_z_offset.setter
    def _z_offset(self, value):
        obj = getattr(self, "obj", None)
        if not obj:
            return
        if _has_bas_place_props(obj):
            obj.bas_place_tool_z_offset = value
        elif _has_ph_place_props(obj):
            obj.place_tool_z_offset = value
        obj.blender_ai_studio_property.image_plane_z_offset = value

    def _rotate_snap_90deg_grid(self, wheel_up: bool) -> None:
        step_deg = 90.0
        current_deg = math.degrees(self._rotate)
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
        self._rotate = math.radians(new_deg)

    def update_event(self, event: bpy.types.Event):
        if event.type == "D":
            self.z_mode = event.value != "RELEASE"

        if event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            wheel_up = event.type == "WHEELUPMOUSE"
            if event.ctrl and event.alt and not self.z_mode:
                self._rotate_snap_90deg_grid(wheel_up)
                return

            if self.z_mode:
                step = self.NORMAL_Z_STEP
                if event.ctrl:
                    step = self.CTRL_Z_STEP
                elif event.alt:
                    step = self.ALT_Z_STEP
            else:
                step = self.NORMAL_ANGLE_STEP
                if event.ctrl:
                    step = self.CTRL_ANGLE_STEP
                elif event.alt:
                    step = self.ALT_ANGLE_STEP

            value = step if wheel_up else -step
            if self.z_mode:
                self._z_offset += value
            else:
                self._rotate += math.radians(value)

    def start_drag(self, context, obj) -> bool:
        """进入拖拽跟随。返回 False 表示当前上下文无法进入 modal(如 redo/后台执行)。"""
        self.obj = obj
        self.ori_matrix = obj.matrix_world.copy()
        self.ori_rotate = self._rotate
        self.ori_z_offset = self._z_offset
        self._init_alignment(context)
        self.z_mode = False
        self._cursor_hit_center = None
        self._cursor_hit_normal = Vector((0, 0, 1))
        self._cursor_draw_handler = None

        # redo 面板/Timer 等上下文没有 window, 不能进入 modal 拖拽
        window = getattr(context, "window", None)
        if window is None:
            return False
        try:
            context.window_manager.modal_handler_add(self)
        except Exception:
            return False
        window.cursor_set("SCROLL_XY")
        self._add_cursor_handler()
        return True

    def drag_modal(self, context, event):
        self.update_event(event)

        if event.type == "R" and event.value == "RELEASE":
            self._rotate = 0.0
        if event.type == "Z" and event.value == "RELEASE":
            self._z_offset = 0.0
        if event.type == "C" and event.value == "RELEASE":
            self._align_flip = not self._align_flip
        if event.type == "G" and event.value == "RELEASE":
            self._set_ground_place(not self._get_ground_place())

        if event.type in {"MOUSEMOVE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "R", "Z", "D", "C", "G"}:
            self.apply_move(context, event)

        if event.type == "LEFTMOUSE" and event.value in {"PRESS", "RELEASE"}:
            self.finish_drag(context)
            return {"FINISHED"}

        self.publish_hud(context, event)
        return None

    def apply_move(self, context, event):
        ground_enabled = self._get_ground_place()

        rest = self._resolve_rest(context, event, (self.obj,))
        base_loc = self._pushed(rest, rest.location, (self.obj,))
        surface_normal = rest.normal

        self._cursor_hit_center = base_loc.copy()
        self._cursor_hit_normal = surface_normal.copy()

        up = Vector((0, 0, 1))
        align_quat = up.rotation_difference(surface_normal)
        align_axis = align_quat @ up
        mouse_rot = Matrix.Rotation(self._rotate, 4, align_axis)
        base_rot = (mouse_rot.to_3x3() @ align_quat.to_matrix()).to_euler()
        ori_euler = self.ori_matrix.to_euler()
        self.obj.rotation_euler = (base_rot.x + ori_euler.x, base_rot.y, base_rot.z)
        self.obj.location = base_loc + surface_normal * self._z_offset

        if ground_enabled:
            clamp_objects_to_ground([self.obj])

    def publish_hud(self, context, event):
        """What the drag will do, beside the pointer, and the keys it accepts."""
        area = getattr(self, "_hud_area", None)
        if area is None:
            return
        caption = placement_caption(self._surface, self._surface_name, self._follows,
                                    board_front=self._pointer_hit is not None, board_mode=self._board_mode,
                                    flipped=self._align_flip, rotation=self._rotate, offset=self._z_offset,
                                    above_ground=self._get_ground_place())
        keys = placement_keys(z_mode=bool(self.z_mode), flipped=self._align_flip,
                              above_ground=self._get_ground_place())
        scene_hud.publish(context, scene_hud.SceneHud(_HUD_OWNER, area.as_pointer(), keys, caption,
                                                      (event.mouse_x, event.mouse_y)))

    # ------------------------------------------------------------------
    # 放置光标绘制(POST_VIEW): 物体底框 + 放置点对齐表面的圆环
    # ------------------------------------------------------------------

    def _add_cursor_handler(self):
        if getattr(self, "_cursor_draw_handler", None) is not None:
            return
        self._cursor_draw_handler = bpy.types.SpaceView3D.draw_handler_add(
            self._draw_placement_cursor, (), "WINDOW", "POST_VIEW"
        )

    def _remove_cursor_handler(self):
        handler = getattr(self, "_cursor_draw_handler", None)
        if handler is None:
            return
        self._cursor_draw_handler = None
        try:
            bpy.types.SpaceView3D.draw_handler_remove(handler, "WINDOW")
        except Exception:
            pass

    def _draw_placement_cursor(self):
        obj = getattr(self, "obj", None)
        if obj is None:
            return
        rect = _object_ground_rect(obj)
        center = getattr(self, "_cursor_hit_center", None)
        if rect is None and center is None:
            return

        lines: list[Vector] = []
        if rect is not None:
            for i in range(4):
                lines.append(rect[i])
                lines.append(rect[(i + 1) % 4])
        if center is not None:
            normal = getattr(self, "_cursor_hit_normal", None) or Vector((0, 0, 1))
            radius = 0.12
            if rect is not None:
                diag = (rect[2] - rect[0]).length
                radius = max(0.06, min(0.5, diag * 0.08))
            circle = _placement_circle(center, normal, radius)
            for i in range(len(circle)):
                lines.append(circle[i])
                lines.append(circle[(i + 1) % len(circle)])

        if not lines:
            return
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        batch = batch_for_shader(shader, "LINES", {"pos": [tuple(v) for v in lines]})
        gpu.state.blend_set("ALPHA")
        gpu.state.line_width_set(2.0)
        gpu.state.depth_test_set("NONE")
        shader.bind()
        shader.uniform_float("color", _CURSOR_COLOR)
        batch.draw(shader)
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")

    def finish_drag(self, context):
        self._remove_cursor_handler()
        scene_hud.clear(context, _HUD_OWNER)
        window = getattr(context, "window", None)
        if window is not None:
            window.cursor_set("DEFAULT")
        area = getattr(context, "area", None)
        if area is not None:
            area.tag_redraw()

    def cancel(self, context):
        """Blender 强制中止 modal(如关闭窗口)时清理光标与绘制句柄。"""
        self.finish_drag(context)

    def restore_drag(self, context):
        self.obj.matrix_world = self.ori_matrix
        self._rotate = self.ori_rotate
        self._z_offset = self.ori_z_offset
        self.finish_drag(context)
