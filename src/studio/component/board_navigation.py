"""
画板模式导航小地图：slimgui 圆角 HUD，显示画布物体剪影与当前视口区域。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import bpy
from bpy.app.handlers import persistent
from bpy_extras.view3d_utils import region_2d_to_location_3d
from mathutils import Vector

from .tool_bar import resolve_tool_bar_theme
from ..gui.app.renderer import imgui
from ..gui.app.themes import get_theme, state
from ..gui.controls import icon_button_style
from ..gui.paint import draw_smooth_rect, draw_smooth_rect_filled, stroke_layers
from ..gui.texture import TexturePool
from ..gui.tooltip import (
    BLENDER_TOOLTIP_DELAY_MS,
    HoverRect,
    clear_hover_delay,
    draw_text_tooltip,
)
from ..gui.widgets import CustomWidgets
from ..gui.window_bounds import get_viewport_safe_rect, tool_panel_layout
from ...i18n import _T
from ...utils import get_pref
from ...utils.board_mode import check_board_mode
from ...utils.canvas_type import is_canvas_object

# 布局尺寸（整体 ×0.8；宽度相关再 ×1.2，取整）
_MAP_WIDTH = 329
_TOOLBAR_BTN_H = 60
_NAV_PANEL_PAD = 8
_MAP_TOOLBAR_GAP = 10
_NAV_DEFAULT_INSET = 10
_NAV_BTN_ROUNDING_SCALE = 0.6
_NAV_THUMB_RADIUS_SCALE = 2.0
_BOUNDS_PAD = 0.12
_ZOOM_MIN = 0.01
_ZOOM_MAX = 10000.0
_ZOOM_STEP = 0.9
_MAP_DRAG_THRESHOLD = 3
_NAV_ACCENT_MAP = (42 / 255, 130 / 255, 228 / 255, 1.0)  # #2A82E4
_NAV_ACCENT_FIT = (255 / 255, 141 / 255, 26 / 255, 1.0)  # #FF8D1A
_NAV_SLIDER_TRACK_L = (0.55, 0.55, 0.55, 1.0)
_NAV_SLIDER_TRACK_R = (0.30, 0.30, 0.30, 1.0)
_NAV_SLIDER_GRAB = (1.0, 1.0, 1.0, 1.0)
_NAV_CTRL_GAP = 5
_NAV_SLIDER_MIN_W = 72
_NAV_TRACK_INSET = 5
_NAV_SLIDER_INNER_SCALE = 0.9
_NAV_ICON_MAP = "navigation/minimap"
_NAV_ICON_FIT = "navigation/fit"
_NAV_CONTROL_MAP = 0
_NAV_CONTROL_SLIDER = 1
_NAV_CONTROL_FIT = 2
_NAV_CONTROL_MAP_SURFACE = 3
_NAV_TOOLTIP_KEYS = ("board_navigation:map", "board_navigation:fit")


_BOARD_NAV_SCENE_REVISION = 0
_BOARD_NAV_WATCHED_IDS: set[int] = set()


def _board_nav_id_pointer(value) -> int:
    try:
        return int(value.as_pointer()) if value is not None else 0
    except (AttributeError, ReferenceError, RuntimeError):
        return 0


@persistent
def _board_nav_depsgraph_update(_scene, _depsgraph) -> None:
    """Invalidate only for canvas IDs or collection membership changes."""
    global _BOARD_NAV_SCENE_REVISION
    try:
        updates = _depsgraph.updates
    except (AttributeError, ReferenceError, RuntimeError):
        _BOARD_NAV_SCENE_REVISION += 1
        return
    for update in updates:
        updated_id = getattr(update, "id", None)
        original = getattr(updated_id, "original", updated_id)
        if isinstance(original, bpy.types.Collection):
            _BOARD_NAV_SCENE_REVISION += 1
            return
        pointer = _board_nav_id_pointer(original)
        if pointer in _BOARD_NAV_WATCHED_IDS:
            _BOARD_NAV_SCENE_REVISION += 1
            return
        if isinstance(original, bpy.types.Object) and is_canvas_object(original):
            _BOARD_NAV_SCENE_REVISION += 1
            return


def register_board_navigation_cache() -> None:
    global _BOARD_NAV_SCENE_REVISION
    _BOARD_NAV_SCENE_REVISION += 1
    handlers = bpy.app.handlers.depsgraph_update_post
    if _board_nav_depsgraph_update not in handlers:
        handlers.append(_board_nav_depsgraph_update)


def unregister_board_navigation_cache() -> None:
    global _BOARD_NAV_SCENE_REVISION
    handlers = bpy.app.handlers.depsgraph_update_post
    while _board_nav_depsgraph_update in handlers:
        handlers.remove(_board_nav_depsgraph_update)
    _BOARD_NAV_WATCHED_IDS.clear()
    _BOARD_NAV_SCENE_REVISION += 1


@dataclass(frozen=True)
class _BoardNavSliderThumb:
    x: float
    y: float
    radius: float


def _board_nav_dist_to_t(dist: float) -> float:
    dist = max(_ZOOM_MIN, min(_ZOOM_MAX, float(dist)))
    lo = math.log(_ZOOM_MIN)
    hi = math.log(_ZOOM_MAX)
    return (math.log(dist) - lo) / max(hi - lo, 1e-12)


def _board_nav_t_to_dist(t: float) -> float:
    t = max(0.0, min(1.0, float(t)))
    lo = math.log(_ZOOM_MIN)
    hi = math.log(_ZOOM_MAX)
    return math.exp(lo + t * (hi - lo))


def _is_draw_image_object(obj: bpy.types.Object) -> bool:
    return is_canvas_object(obj)


def _passes_local_view(context: bpy.types.Context, obj: bpy.types.Object) -> bool:
    space = context.space_data
    if not isinstance(space, bpy.types.SpaceView3D):
        return True
    if not getattr(space, "local_view", None):
        return True
    try:
        return obj.local_view_get(space)
    except Exception:
        return True


def _object_visible_in_viewport(context: bpy.types.Context, obj: bpy.types.Object) -> bool:
    view_layer = context.view_layer
    if view_layer is None:
        return False
    try:
        if obj.hide_get(view_layer=view_layer):
            return False
    except TypeError:
        if obj.hide_get():
            return False
    return _passes_local_view(context, obj)


@dataclass
class XZRect:
    x_min: float = 0.0
    x_max: float = 1.0
    z_min: float = 0.0
    z_max: float = 1.0

    @property
    def width(self) -> float:
        return max(self.x_max - self.x_min, 1e-6)

    @property
    def height(self) -> float:
        return max(self.z_max - self.z_min, 1e-6)

    @property
    def center_x(self) -> float:
        return (self.x_min + self.x_max) * 0.5

    @property
    def center_z(self) -> float:
        return (self.z_min + self.z_max) * 0.5

    def union(self, other: XZRect) -> XZRect:
        return XZRect(
            min(self.x_min, other.x_min),
            max(self.x_max, other.x_max),
            min(self.z_min, other.z_min),
            max(self.z_max, other.z_max),
        )

    def padded(self, frac: float) -> XZRect:
        pw = self.width * frac
        ph = self.height * frac
        return XZRect(
            self.x_min - pw,
            self.x_max + pw,
            self.z_min - ph,
            self.z_max + ph,
        )


def _object_xz_aabb(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    depsgraph=None,
) -> XZRect | None:
    if depsgraph is None:
        depsgraph = context.evaluated_depsgraph_get()
    obj_eval = obj.evaluated_get(depsgraph)
    mx = obj_eval.matrix_world
    xs, zs = [], []
    mesh = getattr(obj_eval, "data", None)
    vertices = getattr(mesh, "vertices", ()) if mesh is not None else ()
    # Imported canvas planes are quads, so their four real vertices are
    # cheaper and tighter than eight bound-box corners. Subdivided/deformed
    # canvases use the constant-size evaluated bound box instead.
    if vertices and len(vertices) <= 8:
        for vert in vertices:
            w = mx @ vert.co
            xs.append(w.x)
            zs.append(w.z)
    if not xs:
        bbox = getattr(obj_eval, "bound_box", None)
        if bbox:
            for corner in bbox:
                w = mx @ Vector(corner)
                xs.append(w.x)
                zs.append(w.z)
    if not xs:
        return None
    return XZRect(min(xs), max(xs), min(zs), max(zs))


def _viewport_xz_rect_from_ortho(
    region: bpy.types.Region,
    rv3d: bpy.types.RegionView3D,
) -> XZRect:
    dist = max(float(rv3d.view_distance), 1e-6)
    half_h = dist * 0.5
    half_w = half_h * (region.width / max(region.height, 1))
    loc = rv3d.view_location
    return XZRect(
        loc.x - half_w,
        loc.x + half_w,
        loc.z - half_h,
        loc.z + half_h,
    )


def _viewport_xz_rect(
    region: bpy.types.Region,
    rv3d: bpy.types.RegionView3D,
) -> XZRect | None:
    if rv3d.view_perspective == "ORTHO":
        return _viewport_xz_rect_from_ortho(region, rv3d)

    ref = rv3d.view_location.copy()
    corners = (
        (0, 0),
        (region.width, 0),
        (region.width, region.height),
        (0, region.height),
    )
    xs, zs = [], []
    for co in corners:
        pt = region_2d_to_location_3d(region, rv3d, co, ref)
        if pt is not None:
            xs.append(pt.x)
            zs.append(pt.z)
    if len(xs) >= 2:
        rect = XZRect(min(xs), max(xs), min(zs), max(zs))
        if rect.width > 1e-6 and rect.height > 1e-6:
            return rect

    return _viewport_xz_rect_from_ortho(region, rv3d)


def _iter_canvas_objects(context: bpy.types.Context):
    try:
        candidates = context.visible_objects
    except (AttributeError, TypeError):
        candidates = None

    if candidates is not None:
        for obj in candidates:
            if not _is_draw_image_object(obj):
                continue
            if not _object_visible_in_viewport(context, obj):
                continue
            yield obj
        return

    for obj in context.scene.objects:
        if not _is_draw_image_object(obj):
            continue
        if not _object_visible_in_viewport(context, obj):
            continue
        yield obj


def _canvas_objects_bounds(context: bpy.types.Context) -> XZRect | None:
    bounds: XZRect | None = None
    depsgraph = context.evaluated_depsgraph_get()
    for obj in _iter_canvas_objects(context):
        rect = _object_xz_aabb(context, obj, depsgraph)
        if rect is None:
            continue
        bounds = rect if bounds is None else bounds.union(rect)
    return bounds


class BoardNavMapper:
    """世界 XZ 坐标与地图像素区域互转。"""

    def __init__(self) -> None:
        self.world = XZRect()
        self.content_x = 0.0
        self.content_y = 0.0
        self.content_w = 0.0
        self.content_h = 0.0
        self.draw_x = 0.0
        self.draw_y = 0.0
        self.draw_w = 0.0
        self.draw_h = 0.0
        self.object_rects: list[XZRect] = []
        self.viewport_rect: XZRect | None = None
        self.object_screen_rects: tuple[tuple[float, float, float, float], ...] = ()
        self.viewport_screen_rect: tuple[float, float, float, float] | None = None
        self._layout_key: tuple[object, ...] | None = None
        self._viewport_input_key: tuple[object, ...] | None = None

    def update(
        self,
        context: bpy.types.Context,
        content_x: float,
        content_y: float,
        content_w: float,
        content_h: float,
        object_rects: tuple[XZRect, ...],
        object_bounds: XZRect | None,
        canvas_revision: int,
    ) -> None:
        self.content_x = content_x
        self.content_y = content_y
        self.content_w = max(content_w, 1.0)
        self.content_h = max(content_h, 1.0)
        region = context.region
        rv3d = context.space_data.region_3d if context.space_data else None
        if region is None or rv3d is None:
            return

        if rv3d.view_perspective == "ORTHO":
            loc = rv3d.view_location
            viewport_input_key = (
                "ORTHO",
                int(region.width),
                int(region.height),
                float(rv3d.view_distance),
                float(loc.x),
                float(loc.z),
            )
        else:
            viewport_input_key = None
        if (
            viewport_input_key is not None
            and viewport_input_key == self._viewport_input_key
        ):
            viewport_rect = self.viewport_rect
        else:
            viewport_rect = _viewport_xz_rect(region, rv3d)
            self._viewport_input_key = viewport_input_key
        viewport_key = (
            viewport_rect.x_min,
            viewport_rect.x_max,
            viewport_rect.z_min,
            viewport_rect.z_max,
        ) if viewport_rect is not None else None
        layout_key = (
            canvas_revision,
            viewport_key,
            self.content_x,
            self.content_y,
            self.content_w,
            self.content_h,
        )
        if layout_key == self._layout_key:
            return
        self._layout_key = layout_key
        self.object_rects = list(object_rects)
        self.viewport_rect = viewport_rect
        bounds = object_bounds
        if self.viewport_rect is not None:
            bounds = (
                self.viewport_rect
                if bounds is None
                else bounds.union(self.viewport_rect)
            )

        if bounds is None:
            loc = rv3d.view_location
            bounds = XZRect(loc.x - 1.0, loc.x + 1.0, loc.z - 1.0, loc.z + 1.0)

        self.world = bounds.padded(_BOUNDS_PAD)

        world_aspect = self.world.width / self.world.height
        content_aspect = self.content_w / self.content_h
        if world_aspect >= content_aspect:
            self.draw_w = self.content_w
            self.draw_h = self.content_w / world_aspect
            self.draw_x = self.content_x
            self.draw_y = self.content_y + (self.content_h - self.draw_h) * 0.5
        else:
            self.draw_h = self.content_h
            self.draw_w = self.content_h * world_aspect
            self.draw_x = self.content_x + (self.content_w - self.draw_w) * 0.5
            self.draw_y = self.content_y

        self.object_screen_rects = tuple(
            self.map_size_for_rect(rect)
            for rect in self.object_rects
        )
        self.viewport_screen_rect = (
            self.map_size_for_rect(self.viewport_rect)
            if self.viewport_rect is not None
            else None
        )

    def world_to_map(self, x: float, z: float) -> tuple[float, float]:
        u = (x - self.world.x_min) / self.world.width
        v = (z - self.world.z_min) / self.world.height
        px = self.draw_x + u * self.draw_w
        py = self.draw_y + (1.0 - v) * self.draw_h
        return px, py

    def map_to_world(self, px: float, py: float) -> tuple[float, float]:
        u = (px - self.draw_x) / max(self.draw_w, 1e-6)
        v = 1.0 - (py - self.draw_y) / max(self.draw_h, 1e-6)
        x = self.world.x_min + u * self.world.width
        z = self.world.z_min + v * self.world.height
        return x, z

    def map_size_for_rect(self, rect: XZRect) -> tuple[float, float, float, float]:
        x0, y0 = self.world_to_map(rect.x_min, rect.z_min)
        x1, y1 = self.world_to_map(rect.x_max, rect.z_max)
        left = min(x0, x1)
        top = min(y0, y1)
        return left, top, abs(x1 - x0), abs(y1 - y0)

    def map_delta_to_world(self, dx: float, dy: float) -> tuple[float, float]:
        scale_x = self.world.width / max(self.draw_w, 1e-6)
        scale_z = self.world.height / max(self.draw_h, 1e-6)
        return dx * scale_x, -dy * scale_z

    def apply_pan(self, context: bpy.types.Context, dx: float, dy: float) -> None:
        rv3d = context.space_data.region_3d
        if rv3d is None:
            return
        wx, wz = self.map_delta_to_world(dx, dy)
        loc = rv3d.view_location.copy()
        loc.x += wx
        loc.z += wz
        rv3d.view_location = loc

    def apply_click(self, context: bpy.types.Context, px: float, py: float) -> None:
        rv3d = context.space_data.region_3d
        if rv3d is None:
            return
        wx, wz = self.map_to_world(px, py)
        loc = rv3d.view_location.copy()
        loc.x += wx - loc.x
        loc.z += wz - loc.z
        rv3d.view_location = loc


class BoardNavigation:
    def _ensure_board_nav_state(self) -> None:
        if hasattr(self, "_board_nav_mapper"):
            return
        register_board_navigation_cache()
        self._board_nav_mapper = BoardNavMapper()
        self._board_nav_ref_distance: float | None = None
        self._board_nav_wheel_applied = False
        self._board_nav_map_dragged = False
        self._board_nav_map_panel_visible = True
        self._board_nav_pressed_control = -1
        self._board_nav_hovered_sound_item = -1
        self._board_nav_tooltip_control = -1
        self._board_nav_surface_rects: tuple[tuple[float, float, float, float], ...] = ()
        self._board_nav_canvas_key: tuple[int, int] | None = None
        self._board_nav_canvas_rects: tuple[XZRect, ...] = ()
        self._board_nav_canvas_bounds: XZRect | None = None
        self._board_nav_canvas_revision = -1
        self._board_nav_visual_key: int | None = None
        self._board_nav_visual_cache: dict[str, object] = {}
        self._board_nav_safe_key: tuple[float, float, float] | None = None
        self._board_nav_safe_rect = None
        self._board_nav_layout_key = None
        self._board_nav_layout_cache = None
        self._board_nav_mode_ptr = 0
        self._board_nav_mode_rotation = None
        self._board_nav_mode_lock = False
        self._board_nav_mode_result = False
        self._board_pan_active = False
        self._board_pan_area_ptr = 0
        self._board_pan_last_mouse = (0.0, 0.0)

    def cancel_board_pan(self) -> None:
        self._ensure_board_nav_state()
        self._board_pan_active = False
        self._board_pan_area_ptr = 0

    @staticmethod
    def _board_nav_rna_pointer(value) -> int:
        try:
            return int(value.as_pointer()) if value is not None else 0
        except (AttributeError, ReferenceError, RuntimeError):
            return 0

    def _board_nav_canvas_snapshot(
        self,
        context: bpy.types.Context,
    ) -> tuple[tuple[XZRect, ...], XZRect | None, int]:
        space = getattr(context, "space_data", None)
        cache_key = (
            _BOARD_NAV_SCENE_REVISION,
            self._board_nav_rna_pointer(getattr(context, "scene", None)),
            self._board_nav_rna_pointer(getattr(context, "view_layer", None)),
            self._board_nav_rna_pointer(space),
        )
        if cache_key == self._board_nav_canvas_key:
            return (
                self._board_nav_canvas_rects,
                self._board_nav_canvas_bounds,
                self._board_nav_canvas_revision,
            )

        depsgraph = context.evaluated_depsgraph_get()
        rects: list[XZRect] = []
        bounds: XZRect | None = None
        for obj in _iter_canvas_objects(context):
            object_pointer = _board_nav_id_pointer(obj)
            if object_pointer:
                _BOARD_NAV_WATCHED_IDS.add(object_pointer)
            data_pointer = _board_nav_id_pointer(getattr(obj, "data", None))
            if data_pointer:
                _BOARD_NAV_WATCHED_IDS.add(data_pointer)
            rect = _object_xz_aabb(context, obj, depsgraph)
            if rect is None:
                continue
            rects.append(rect)
            bounds = rect if bounds is None else bounds.union(rect)
        self._board_nav_canvas_key = cache_key
        self._board_nav_canvas_rects = tuple(rects)
        self._board_nav_canvas_bounds = bounds
        self._board_nav_canvas_revision += 1
        return self._board_nav_canvas_rects, bounds, self._board_nav_canvas_revision

    def _board_nav_check_mode(self, context: bpy.types.Context) -> bool:
        space = getattr(context, "space_data", None)
        rv3d = getattr(space, "region_3d", None)
        if rv3d is None:
            return False
        locked = bool(rv3d.lock_rotation)
        rv3d_ptr = self._board_nav_rna_pointer(rv3d)
        rotation = rv3d.view_rotation
        if (
            rv3d_ptr == self._board_nav_mode_ptr
            and locked == self._board_nav_mode_lock
            and self._board_nav_mode_rotation is not None
            and rotation == self._board_nav_mode_rotation
        ):
            return self._board_nav_mode_result
        result = bool(locked and check_board_mode(context))
        self._board_nav_mode_ptr = rv3d_ptr
        self._board_nav_mode_rotation = rotation.copy()
        self._board_nav_mode_lock = locked
        self._board_nav_mode_result = result
        return result

    @staticmethod
    def _board_pan_has_modifier(event: bpy.types.Event) -> bool:
        return bool(event.shift or event.ctrl or event.alt or event.oskey)

    def handle_board_pan_event(
        self,
        context: bpy.types.Context,
        event: bpy.types.Event,
        *,
        ui_blocked: bool,
    ) -> bool:
        """Handle an area-scoped middle-mouse pan while board mode is active."""
        self._ensure_board_nav_state()
        event_type = event.type

        if event_type == "WINDOW_DEACTIVATE":
            was_active = self._board_pan_active
            self.cancel_board_pan()
            return was_active

        area = getattr(context, "area", None)
        region = getattr(context, "region", None)
        space = getattr(context, "space_data", None)
        rv3d = getattr(space, "region_3d", None)
        try:
            area_ptr = area.as_pointer() if area is not None else 0
        except (AttributeError, ReferenceError, RuntimeError):
            area_ptr = 0

        valid_context = bool(
            area is not None
            and area.type == "VIEW_3D"
            and region is not None
            and region.type == "WINDOW"
            and rv3d is not None
            and self._board_nav_check_mode(context)
        )

        if self._board_pan_active and (
            not valid_context or area_ptr != self._board_pan_area_ptr
        ):
            self.cancel_board_pan()
            return False

        if not self._board_pan_active:
            if not (
                valid_context
                and not ui_blocked
                and event_type == "MIDDLEMOUSE"
                and event.value == "PRESS"
                and not self._board_pan_has_modifier(event)
            ):
                return False
            self._board_pan_active = True
            self._board_pan_area_ptr = area_ptr
            self._board_pan_last_mouse = (
                float(event.mouse_region_x),
                float(event.mouse_region_y),
            )
            return True

        if event_type == "MIDDLEMOUSE" and event.value == "RELEASE":
            self.cancel_board_pan()
            return True

        if event_type not in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            return False

        current_mouse = (
            float(event.mouse_region_x),
            float(event.mouse_region_y),
        )
        previous_mouse = self._board_pan_last_mouse
        self._board_pan_last_mouse = current_mouse
        if current_mouse == previous_mouse:
            return True

        depth = rv3d.view_location.copy()
        previous_world = region_2d_to_location_3d(
            region, rv3d, previous_mouse, depth
        )
        current_world = region_2d_to_location_3d(
            region, rv3d, current_mouse, depth
        )
        if previous_world is None or current_world is None:
            self.cancel_board_pan()
            return True
        rv3d.view_location += previous_world - current_world
        region.tag_redraw()
        return True

    def _board_nav_should_show(self, context: bpy.types.Context) -> bool:
        return bool(
            # Resolve preferences per call: a cached struct dangles once the
            # add-on is disabled and reading it crashes Blender.
            get_pref().show_board_navigation
            and self._board_nav_check_mode(context)
            and context.area
            and context.area.type == "VIEW_3D"
            and not self.is_closed()
        )

    def _board_nav_studio_panel_rect(self) -> tuple[float, float, float, float]:
        """与 StudioShell 一致的主面板位置与尺寸（优先用本帧实际窗口矩形）。"""
        shell = self.studio_shell
        win_rect = getattr(shell, "win_rect", None)
        if win_rect is not None and win_rect[2] > 0.0 and win_rect[3] > 0.0:
            return win_rect
        margins = self.panel_margins
        return tool_panel_layout(
            self,
            panel_width=shell._width,
            margin_top=margins.margin_top,
            margin_bottom=margins.margin_bottom,
            min_height=shell._min_height,
        )

    @staticmethod
    def _board_nav_snap(value: float, screen_scale: float) -> float:
        scale = max(screen_scale, 1.0)
        return round(value * scale) / scale

    def _board_nav_anchor_bottom(self) -> float:
        """主面板窗口底边（与 StudioShell _win_rect 一致）。"""
        _panel_x, panel_y, _panel_w, panel_h = self._board_nav_studio_panel_rect()
        return panel_y + panel_h

    def _board_nav_win_x(self, win_w: float) -> float:
        panel_x, _panel_y, panel_w, _panel_h = self._board_nav_studio_panel_rect()
        x = self._board_nav_snap(
            panel_x + panel_w + _NAV_DEFAULT_INSET,
            self.screen_scale,
        )
        return self._board_nav_clamp_x(x, win_w)

    def _board_nav_clamp_x(self, x: float, win_w: float) -> float:
        safe = get_viewport_safe_rect(
            self.screen_width, self.screen_height, self.screen_scale, area_origin=True
        ) if (
            (self.screen_width, self.screen_height, self.screen_scale)
            != self._board_nav_safe_key
        ) else self._board_nav_safe_rect
        if safe is not self._board_nav_safe_rect:
            self._board_nav_safe_key = (
                self.screen_width,
                self.screen_height,
                self.screen_scale,
            )
            self._board_nav_safe_rect = safe
        max_x = max(safe.x_min, safe.x_max - win_w)
        return min(max(x, safe.x_min), max_x)

    def _board_nav_clamp_distance(self, dist: float) -> float:
        return max(_ZOOM_MIN, min(_ZOOM_MAX, dist))

    def _board_nav_on_fit(self, context: bpy.types.Context) -> None:
        region = context.region
        rv3d = context.space_data.region_3d
        if region is None or rv3d is None:
            return

        bounds = _canvas_objects_bounds(context)
        if bounds is None:
            return

        bounds = bounds.padded(_BOUNDS_PAD)
        aspect = max(region.width, 1) / max(region.height, 1)
        dist = max(bounds.height, bounds.width / aspect) * 1.1

        loc = rv3d.view_location.copy()
        loc.x = bounds.center_x
        loc.z = bounds.center_z
        rv3d.view_location = loc
        rv3d.view_distance = self._board_nav_clamp_distance(dist)
        self._board_nav_ref_distance = float(rv3d.view_distance)

    def _board_nav_toggle_map_panel(self) -> None:
        self._ensure_board_nav_state()
        self._board_nav_map_panel_visible = not self._board_nav_map_panel_visible

    @staticmethod
    def _board_nav_play_drag_sound_if_moving() -> None:
        io = imgui.get_io()
        if abs(io.mouse_delta[0]) + abs(io.mouse_delta[1]) > 0.0:
            CustomWidgets.sm.play_slider_drag()

    @staticmethod
    def _board_nav_button_stroke():
        return get_theme().controls.buttons.default.stroke

    @staticmethod
    def _board_nav_control_normal_fill():
        """默认背景与平铺枚举项 normal 一致 (palette.surface)。"""
        return get_theme().palette.surface

    @staticmethod
    def _board_nav_icon_button_style(
        accent: tuple[float, float, float, float],
        *,
        rounding: float,
        selected: bool = False,
    ):
        normal = accent if selected else BoardNavigation._board_nav_control_normal_fill()
        fill = state(normal, accent)
        stroke = BoardNavigation._board_nav_button_stroke()
        return icon_button_style(
            fill,
            state((1.0, 1.0, 1.0, 1.0)),
            rounding=rounding,
            strokes=stroke_layers(stroke),
        )

    @staticmethod
    def _board_nav_pick_color(color, state_index: int):
        if hasattr(color, "normal"):
            if state_index == 2:
                return color.pressed
            if state_index == 1:
                return color.hovered
            return color.normal
        return color

    def _board_nav_resolve_visuals(self, theme) -> dict[str, object]:
        cache_key = id(theme)
        if cache_key == self._board_nav_visual_key:
            return self._board_nav_visual_cache

        tb_theme = resolve_tool_bar_theme(theme)
        rounding = theme.radius.control * _NAV_BTN_ROUNDING_SCALE
        unselected = self._board_nav_icon_button_style(
            _NAV_ACCENT_MAP,
            rounding=rounding,
            selected=False,
        )
        selected = self._board_nav_icon_button_style(
            _NAV_ACCENT_MAP,
            rounding=rounding,
            selected=True,
        )
        fit = self._board_nav_icon_button_style(
            _NAV_ACCENT_FIT,
            rounding=rounding,
            selected=False,
        )
        slider = icon_button_style(
            state(self._board_nav_control_normal_fill()),
            state((1.0, 1.0, 1.0, 1.0)),
            rounding=rounding,
            strokes=stroke_layers(self._board_nav_button_stroke()),
        )

        def packed_box(style):
            states = []
            for state_index in range(3):
                layers = tuple(
                    (
                        imgui.get_color_u32(self._board_nav_pick_color(color, state_index)),
                        float(width),
                    )
                    for color, width in style.box.strokes
                )
                states.append(
                    (
                        layers,
                        imgui.get_color_u32(
                            self._board_nav_pick_color(style.box.fill, state_index)
                        ),
                        imgui.get_color_u32(
                            self._board_nav_pick_color(style.icon_tint, state_index)
                        ),
                    )
                )
            return tuple(states)

        colors = theme.palette
        visuals = {
            "border": float(tb_theme.border_thickness),
            "window_rounding": float(theme.radius.window),
            "button_rounding": float(rounding),
            "chrome": (
                imgui.get_color_u32(tb_theme.border_outer),
                imgui.get_color_u32(tb_theme.border_inner),
                imgui.get_color_u32(tb_theme.content_bg),
            ),
            "button": packed_box(unselected),
            "button_selected": packed_box(selected),
            "fit_button": packed_box(fit),
            "slider": packed_box(slider),
            "map_bg": imgui.get_color_u32(colors.input_area_bg),
            "object": imgui.get_color_u32(colors.text_muted),
            "viewport_fill": imgui.get_color_u32((*colors.text[:3], 0.01)),
            "viewport_border": imgui.get_color_u32((*colors.text[:3], 0.085)),
            "track_left": imgui.get_color_u32(_NAV_SLIDER_TRACK_L),
            "track_right": imgui.get_color_u32(_NAV_SLIDER_TRACK_R),
            "thumb": imgui.get_color_u32(_NAV_SLIDER_GRAB),
        }
        self._board_nav_visual_key = cache_key
        self._board_nav_visual_cache = visuals
        return visuals

    @staticmethod
    def _board_nav_draw_panel_chrome_raw(
        dl,
        rect: tuple[float, float, float, float],
        visuals: dict[str, object],
        border: float,
        rounding: float,
    ) -> None:
        x, y, width, height = rect
        pmin = (x, y)
        pmax = (x + width, y + height)
        outer, _inner, content = visuals["chrome"]
        draw_smooth_rect_filled(dl, pmin, pmax, outer, rounding, target="controls")
        inset = border * 2.0
        draw_smooth_rect_filled(
            dl,
            (x + inset, y + inset),
            (x + width - inset, y + height - inset),
            content,
            max(0.0, rounding - inset),
            target="controls",
        )

    @staticmethod
    def _board_nav_draw_raw_box(
        dl,
        rect: tuple[float, float, float, float],
        packed_state,
        rounding: float,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        x, y, width, height = rect
        layers, fill, _icon_tint = packed_state
        inset = 0.0
        for color, thickness in layers:
            draw_smooth_rect_filled(
                dl,
                (x + inset, y + inset),
                (x + width - inset, y + height - inset),
                color,
                max(0.0, rounding - inset),
                target="controls",
            )
            inset += thickness
        draw_smooth_rect_filled(
            dl,
            (x + inset, y + inset),
            (x + width - inset, y + height - inset),
            fill,
            max(0.0, rounding - inset),
            target="controls",
        )
        return (x + inset, y + inset), (x + width - inset, y + height - inset)

    @staticmethod
    def _board_nav_draw_icon_raw(dl, rect_min, rect_max, texture_id: int, tint: int) -> None:
        width = rect_max[0] - rect_min[0]
        height = rect_max[1] - rect_min[1]
        icon_size = min(width, height) * 0.55
        icon_x = rect_min[0] + (width - icon_size) * 0.5
        icon_y = rect_min[1] + (height - icon_size) * 0.5
        dl.add_image(
            texture_id,
            (icon_x, icon_y),
            (icon_x + icon_size, icon_y + icon_size),
            col=tint,
        )

    def _board_nav_set_slider_from_mouse(
        self,
        rv3d: bpy.types.RegionView3D,
        mouse_x: float,
        track_min_x: float,
        track_width: float,
    ) -> None:
        new_t = max(0.0, min(1.0, (mouse_x - track_min_x) / track_width))
        new_dist = self._board_nav_clamp_distance(_board_nav_t_to_dist(new_t))
        if abs(new_dist - float(rv3d.view_distance)) > 1e-6:
            rv3d.view_distance = new_dist
            self._board_nav_play_drag_sound_if_moving()

    def _board_nav_update_interaction(
        self,
        context: bpy.types.Context,
        rv3d: bpy.types.RegionView3D,
        control_rects: tuple[tuple[float, float, float, float], ...],
        map_rect: tuple[float, float, float, float] | None,
        track_min_x: float,
        track_width: float,
        area,
        *,
        bar_rect,
        map_panel_rect,
    ) -> int:
        # Transparent native windows own input for the background-drawn HUD.
        # NoBringToFrontOnFocus keeps them below ordinary Studio windows even
        # when navigation is created later or clicked. Native items arbitrate
        # hover, ActiveId and release; no geometric mouse hit test is needed.
        flags = (
            imgui.WindowFlags.NO_DECORATION
            | imgui.WindowFlags.NO_MOVE
            | imgui.WindowFlags.NO_SAVED_SETTINGS
            | imgui.WindowFlags.NO_BACKGROUND
            | imgui.WindowFlags.NO_FOCUS_ON_APPEARING
            | imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS
            | imgui.WindowFlags.NO_NAV
            | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
        )
        hovered = -1
        self._board_nav_pressed_control = -1
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        imgui.push_style_var(imgui.StyleVar.WINDOW_MIN_SIZE, (1.0, 1.0))
        try:
            surfaces = (("##BoardNavigationBar", bar_rect, tuple(enumerate(control_rects))),)
            if map_rect is not None and map_panel_rect is not None:
                surfaces += (("##BoardNavigationMap", map_panel_rect,
                              ((_NAV_CONTROL_MAP_SURFACE, map_rect),)),)
            for name, bounds, controls in surfaces:
                x, y, width, height = bounds
                imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
                imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
                visible = imgui.begin(name, False, flags)[0]
                try:
                    if not visible:
                        continue
                    for index, rect in controls:
                        x, y, width, height = rect
                        imgui.set_cursor_screen_pos((x, y))
                        clicked = imgui.invisible_button(str(index), (width, height))
                        item_hovered = imgui.is_item_hovered()
                        active = imgui.is_item_active()
                        activated = imgui.is_item_activated()
                        if item_hovered:
                            hovered = index
                        if active:
                            self._board_nav_pressed_control = index
                        if index == _NAV_CONTROL_SLIDER and active:
                            self._board_nav_set_slider_from_mouse(
                                rv3d, imgui.get_mouse_pos()[0], track_min_x, track_width
                            )
                        elif index == _NAV_CONTROL_MAP_SURFACE:
                            if activated:
                                self._board_nav_map_dragged = False
                            if active and not activated:
                                if imgui.is_mouse_dragging(imgui.MouseButton.LEFT, _MAP_DRAG_THRESHOLD):
                                    self._board_nav_map_dragged = True
                                dx, dy = imgui.get_io().mouse_delta
                                if abs(dx) + abs(dy) > 1e-4:
                                    self._board_nav_play_drag_sound_if_moving()
                                    self._board_nav_mapper.apply_pan(context, dx, dy)
                            if item_hovered:
                                wheel = self.io.mouse_wheel
                                if abs(wheel) > 1e-4:
                                    old_dist = float(rv3d.view_distance)
                                    new_dist = self._board_nav_clamp_distance(old_dist * (_ZOOM_STEP ** wheel))
                                    if abs(new_dist - old_dist) > 1e-6:
                                        rv3d.view_distance = new_dist
                                        CustomWidgets.sm.play_click()
                                        self._board_nav_wheel_applied = True
                        if clicked:
                            if index == _NAV_CONTROL_MAP:
                                CustomWidgets._play_widget_sound("button", "click")
                                self._board_nav_toggle_map_panel()
                            elif index == _NAV_CONTROL_FIT:
                                CustomWidgets._play_widget_sound("button", "click")
                                self._board_nav_on_fit(context)
                            elif index == _NAV_CONTROL_MAP_SURFACE and not self._board_nav_map_dragged:
                                CustomWidgets._play_widget_sound("button", "click")
                                self._board_nav_mapper.apply_click(context, *imgui.get_mouse_pos())
                finally:
                    imgui.end()
        finally:
            imgui.pop_style_var(3)

        previous_sound_item = self._board_nav_hovered_sound_item
        if hovered < 0:
            sound_item = -1
        elif previous_sound_item >= 0 and previous_sound_item % 8 == hovered:
            sound_item = previous_sound_item
        else:
            sound_item = self._board_nav_rna_pointer(area) * 8 + hovered
        if sound_item != previous_sound_item:
            if self._board_nav_hovered_sound_item >= 0:
                CustomWidgets.sm.clear_hover(self._board_nav_hovered_sound_item)
            self._board_nav_hovered_sound_item = sound_item
            if sound_item >= 0:
                CustomWidgets._play_widget_sound(
                    "button", "hover", sound_key="board_navigation", item_id=sound_item
                )
        return hovered

    def _board_nav_draw_tooltip(
        self,
        hovered: int,
        control_rects: tuple[tuple[float, float, float, float], ...],
        safe_rect,
    ) -> None:
        tooltip_control = (
            0 if hovered == _NAV_CONTROL_MAP else 1 if hovered == _NAV_CONTROL_FIT else -1
        )
        if tooltip_control != self._board_nav_tooltip_control:
            if self._board_nav_tooltip_control >= 0:
                clear_hover_delay(
                    self, _NAV_TOOLTIP_KEYS[self._board_nav_tooltip_control]
                )
            self._board_nav_tooltip_control = tooltip_control
        if tooltip_control < 0:
            return
        control_index = _NAV_CONTROL_MAP if tooltip_control == 0 else _NAV_CONTROL_FIT
        x, y, width, height = control_rects[control_index]
        title = (
            _T("Hide Minimap") if self._board_nav_map_panel_visible else _T("Show Minimap")
        ) if tooltip_control == 0 else _T("Fit All Boards")
        draw_text_tooltip(
            self,
            title,
            anchor=HoverRect((x, y), (x + width, y + height)),
            safe_rect=safe_rect,
            preferred="BELOW",
            hover_key=_NAV_TOOLTIP_KEYS[tooltip_control],
            hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
            hovered=True,
            auto_width=True,
        )

    def _board_nav_consume_wheel(self, event: bpy.types.Event | None) -> bool:
        """返回 True 表示应拦截事件（不 pass through）。"""
        self._ensure_board_nav_state()
        if not self._board_nav_should_show(self.context):
            return False
        if self._board_nav_wheel_applied:
            self._board_nav_wheel_applied = False
            if event and event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
                return True
        return False

    def _board_nav_layout(self, region, theme, visuals):
        """Resolve stable navigation geometry only when its layout inputs change."""
        panel_rect = self._board_nav_studio_panel_rect()
        screen_width = self.screen_width
        screen_height = self.screen_height
        screen_scale = self.screen_scale
        map_visible = self._board_nav_map_panel_visible
        border = visuals["border"]
        key = (
            int(region.width),
            int(region.height),
            screen_width,
            screen_height,
            screen_scale,
            panel_rect,
            map_visible,
            border,
            float(theme.radius.window),
            float(theme.radius.control),
            self._board_nav_visual_key,
        )
        if key == self._board_nav_layout_key:
            return self._board_nav_layout_cache

        aspect = max(region.width, 1) / max(region.height, 1)
        chrome_inset = border * 2.0
        panel_pad = _NAV_PANEL_PAD
        map_w = _MAP_WIDTH
        map_h = map_w / aspect
        map_body_w = map_w + panel_pad * 2.0
        map_win_w = map_body_w + chrome_inset * 2.0
        map_win_h = map_h + panel_pad * 2.0 + chrome_inset * 2.0
        bar_win_h = _TOOLBAR_BTN_H + panel_pad * 2.0 + chrome_inset * 2.0

        safe = get_viewport_safe_rect(
            screen_width, screen_height, screen_scale, area_origin=True
        )
        panel_x, panel_y, panel_w, panel_h = panel_rect
        win_x = self._board_nav_snap(
            panel_x + panel_w + _NAV_DEFAULT_INSET, screen_scale
        )
        win_x = min(max(win_x, safe.x_min), max(safe.x_min, safe.x_max - map_win_w))
        bar_y = self._board_nav_snap(panel_y + panel_h - bar_win_h, screen_scale)
        bar_rect = (win_x, bar_y, map_win_w, bar_win_h)
        map_panel_rect = (
            (win_x, bar_y - _MAP_TOOLBAR_GAP - map_win_h, map_win_w, map_win_h)
            if map_visible
            else None
        )

        body_x = win_x + chrome_inset
        body_y = bar_y + chrome_inset
        btn_size = _TOOLBAR_BTN_H
        slider_w = max(
            _NAV_SLIDER_MIN_W,
            map_body_w - panel_pad * 2.0 - btn_size * 2.0 - _NAV_CTRL_GAP * 2.0,
        )
        control_y = body_y + panel_pad
        map_button_rect = (body_x + panel_pad, control_y, btn_size, btn_size)
        slider_rect = (
            map_button_rect[0] + btn_size + _NAV_CTRL_GAP,
            control_y,
            slider_w,
            btn_size,
        )
        fit_button_rect = (
            slider_rect[0] + slider_w + _NAV_CTRL_GAP,
            control_y,
            btn_size,
            btn_size,
        )
        control_rects = (map_button_rect, slider_rect, fit_button_rect)

        button_style = visuals["button"]
        content_inset = sum(width for _color, width in button_style[0][0])
        inner_x = slider_rect[0] + content_inset
        inner_y = slider_rect[1] + content_inset
        inner_w = max(1.0, slider_rect[2] - content_inset * 2.0)
        inner_h = max(1.0, slider_rect[3] - content_inset * 2.0)
        scaled_w = inner_w * _NAV_SLIDER_INNER_SCALE
        scaled_h = inner_h * _NAV_SLIDER_INNER_SCALE
        slider_inner_x = inner_x + (inner_w - scaled_w) * 0.5
        slider_inner_y = inner_y + (inner_h - scaled_h) * 0.5
        track_inset = min(_NAV_TRACK_INSET, max(4.0, scaled_h * 0.1))
        track_h = max(4.0, scaled_h * 0.28)
        track_min_x = slider_inner_x + track_inset
        track_width = max(scaled_w - track_inset * 2.0, 1e-6)
        track_cy = slider_inner_y + scaled_h * 0.5
        map_content_rect = (
            (
                map_panel_rect[0] + chrome_inset + panel_pad,
                map_panel_rect[1] + chrome_inset + panel_pad,
                map_w,
                map_h,
            )
            if map_panel_rect is not None
            else None
        )
        layout = (
            safe,
            chrome_inset,
            bar_rect,
            map_panel_rect,
            control_rects,
            map_content_rect,
            track_min_x,
            track_width,
            track_cy,
            track_h,
        )
        self._board_nav_layout_key = key
        self._board_nav_layout_cache = layout
        self._board_nav_safe_key = (screen_width, screen_height, screen_scale)
        self._board_nav_safe_rect = safe
        return layout

    def draw_board_navigation(self) -> None:
        self._ensure_board_nav_state()
        context = self.context
        if not self._board_nav_should_show(context):
            self._board_nav_surface_rects = ()
            return

        region = context.region
        rv3d = context.space_data.region_3d if context.space_data else None
        if region is None or rv3d is None:
            self._board_nav_surface_rects = ()
            return

        if self._board_nav_ref_distance is None:
            self._board_nav_ref_distance = float(rv3d.view_distance)

        theme = get_theme()
        visuals = self._board_nav_resolve_visuals(theme)
        (
            safe,
            chrome_inset,
            bar_rect,
            map_panel_rect,
            control_rects,
            map_content_rect,
            track_min_x,
            track_width,
            track_cy,
            track_h,
        ) = self._board_nav_layout(region, theme, visuals)
        self._board_nav_surface_rects = (
            (bar_rect,) if map_panel_rect is None else (bar_rect, map_panel_rect)
        )

        # Keep the navigation over Blender's viewport but below regular ImGui
        # windows, popups, and delayed tooltips.
        dl = imgui.get_background_draw_list()
        self._board_nav_draw_panel_chrome_raw(
            dl, bar_rect, visuals, visuals["border"], visuals["window_rounding"]
        )
        map_button_rect, slider_rect, fit_button_rect = control_rects
        if map_panel_rect is not None:
            rects, bounds, revision = self._board_nav_canvas_snapshot(context)
            self._board_nav_mapper.update(
                context,
                map_content_rect[0],
                map_content_rect[1],
                map_content_rect[2],
                map_content_rect[3],
                rects,
                bounds,
                revision,
            )

        hovered = self._board_nav_update_interaction(
            context,
            rv3d,
            control_rects,
            map_content_rect,
            track_min_x,
            track_width,
            context.area,
            bar_rect=bar_rect,
            map_panel_rect=map_panel_rect,
        )
        btn_rounding = visuals["button_rounding"]
        icon_ids = (
            TexturePool.get_tex_id(_NAV_ICON_MAP),
            TexturePool.get_tex_id(_NAV_ICON_FIT),
        )
        for index, (rect, texture_id) in enumerate(
            ((map_button_rect, icon_ids[0]), (fit_button_rect, icon_ids[1]))
        ):
            control_index = _NAV_CONTROL_MAP if index == 0 else _NAV_CONTROL_FIT
            state_index = (
                2
                if self._board_nav_pressed_control == control_index and hovered == control_index
                else 1
                if hovered == control_index
                else 0
            )
            if control_index == _NAV_CONTROL_MAP:
                styles = (
                    visuals["button_selected"]
                    if self._board_nav_map_panel_visible
                    else visuals["button"]
                )
            else:
                styles = visuals["fit_button"]
            content_min, content_max = self._board_nav_draw_raw_box(
                dl, rect, styles[state_index], btn_rounding
            )
            self._board_nav_draw_icon_raw(
                dl,
                content_min,
                content_max,
                texture_id,
                styles[state_index][2],
            )

        slider_state = (
            2
            if self._board_nav_pressed_control == _NAV_CONTROL_SLIDER
            else 1
            if hovered == _NAV_CONTROL_SLIDER
            else 0
        )
        self._board_nav_draw_raw_box(
            dl, slider_rect, visuals["slider"][slider_state], btn_rounding
        )
        track_y0 = track_cy - track_h * 0.5
        track_y1 = track_cy + track_h * 0.5
        track_rounding = min(track_h * 0.5, btn_rounding)
        new_t = _board_nav_dist_to_t(float(rv3d.view_distance))
        thumb_x = track_min_x + track_width * new_t
        draw_smooth_rect_filled(
            dl,
            (track_min_x, track_y0),
            (track_min_x + track_width, track_y1),
            visuals["track_right"],
            track_rounding,
            target="controls",
        )
        if thumb_x > track_min_x:
            draw_smooth_rect_filled(
                dl,
                (track_min_x, track_y0),
                (thumb_x, track_y1),
                visuals["track_left"],
                track_rounding,
                target="controls",
            )
        thumb_radius = max(4.0, track_rounding * 0.92) * _NAV_THUMB_RADIUS_SCALE
        if hovered == _NAV_CONTROL_SLIDER or self._board_nav_pressed_control == _NAV_CONTROL_SLIDER:
            thumb_radius *= 1.1
        dl.add_circle_filled((thumb_x, track_cy), thumb_radius, visuals["thumb"])

        if map_panel_rect is not None and map_content_rect is not None:
            self._board_nav_draw_panel_chrome_raw(
                dl,
                map_panel_rect,
                visuals,
                visuals["border"],
                visuals["window_rounding"],
            )
            mx, my, mw, mh = map_content_rect
            draw_smooth_rect_filled(
                dl,
                (mx, my),
                (mx + mw, my + mh),
                visuals["map_bg"],
                max(4.0, visuals["window_rounding"] - chrome_inset - 4.0),
                target="controls",
            )
            vp_screen = self._board_nav_mapper.viewport_screen_rect
            if vp_screen is not None:
                vx, vy, vw, vh = vp_screen
                if vw > 0.5 and vh > 0.5:
                    draw_smooth_rect_filled(
                        dl,
                        (vx, vy),
                        (vx + vw, vy + vh),
                        visuals["viewport_fill"],
                        2.0,
                        target="controls",
                    )
            for rx, ry, rw, rh in self._board_nav_mapper.object_screen_rects:
                if rw > 0.5 and rh > 0.5:
                    dl.add_rect_filled(
                        (rx, ry), (rx + rw, ry + rh), visuals["object"]
                    )
            if vp_screen is not None:
                vx, vy, vw, vh = vp_screen
                if vw > 0.5 and vh > 0.5:
                    draw_smooth_rect(
                        dl,
                        (vx, vy),
                        (vx + vw, vy + vh),
                        visuals["viewport_border"],
                        2.0,
                        1.5,
                        target="controls",
                    )

        if hovered in {_NAV_CONTROL_MAP, _NAV_CONTROL_FIT} or self._board_nav_tooltip_control >= 0:
            self._board_nav_draw_tooltip(hovered, control_rects, safe)
