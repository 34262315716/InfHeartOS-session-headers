from __future__ import annotations

import gc
import re
import time
import traceback
from collections.abc import Callable
from functools import cache
from math import radians
from pathlib import Path
from platform import system
from queue import Empty, Queue
from uuid import uuid4

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .animation import AnimationSystem
from .native_palette import native_theme_colors
from .event import (
    BLENDER_DIGIT_KEY_NAMES,
    BLENDER_LETTER_KEY_NAMES,
    Event,
    EventSnapshotState,
    forward_imgui_key_event,
    is_keyboard_event,
)
from .keyboard_router import KeyboardGestureRouter, set_drawing_keyboard_owner
from .mouse_cursor import BASE_CURSOR_NAMES, CursorFrame, MouseCursorBridge
from .pointer_router import PointerGestureRouter, PointerOwner
from .scroll_input import scroll_delta
from .. import frame_stats
from ..preview_performance import TimerPacing
from ..texture import TexturePool
from ..scene_drop_jobs import active_scene_drop
from ....align_object.arrangement_runtime import is_adjusting, monitor_context
from ....align_object import arrangement_motion, arrangement_runtime
from .renderer import Renderer as ImguiRenderer, imgui
from ...profiler import Profiler, ProfilerOverlay
from ...profiler import scope_begin, scope_end, frame_begin, frame_end
from ....i18n import begin_frame_translation_state, end_frame_translation_state
from ....logger import logger, DEBUG
from ....utils import get_pref
from .....External.input_method_hook import input_manager


# Startup state (modules, registries, theme and texture caches) is long-lived.
# Freezing it once the UI has warmed up keeps it out of full collections, which
# otherwise scan the whole heap and stall a frame for tens of milliseconds.
_GC_FREEZE_AFTER_FRAMES = 240
# Where ImGui keeps the places of the windows it remembers (dialogs, the gallery, the theme editor); legacy location.
IMGUI_INI = Path(__file__).parent / "imgui.ini"
# A remembered window's section in the ImGui settings (header and lines), and the lines keeping its place.
_INI_WINDOW = re.compile(r"^\[Window\]\[.+\]$(?:\n(?!\[).*)*", re.MULTILINE)
_INI_WINDOW_PLACE = re.compile(r"^(?:Pos|Collapsed)=.*\n?", re.MULTILINE)
# Where ImGui puts a window it knows nothing about.
_WINDOW_HOME = "Pos=60,60\n"
# The largest float32: Dear ImGui's position for an absent mouse is (-FLT_MAX, -FLT_MAX).
_FLT_MAX = 3.4028234663852886e38
# These operators own mouse motion and confirmation before Studio's modal.
_NATIVE_PLACEMENT_OPERATORS = frozenset({
    "bas.import_and_drag_image", "bas.import_and_drag_video", "bas.import_and_drag_model", "bas.import_and_drag_splat",
})

# Previously installed SlimGUI builds may lack this optional AA hook. Resolve
# the capability once; errors raised by an available hook must still propagate.
_SET_INITIAL_FRINGE_SCALE: Callable[[float], None] | None = getattr(imgui, "set_initial_fringe_scale", None)


@cache
def _window_cursor_names() -> frozenset[str]:
    """当前 Blender 版本 ``Window.cursor_set`` 接受的光标名 (如新版才有的 HAND_POINT)。"""
    try:
        parameter = bpy.types.Window.bl_rna.functions["cursor_set"].parameters["cursor"]
        return frozenset(parameter.enum_items.keys())
    except (AttributeError, KeyError):
        return BASE_CURSOR_NAMES


class FakeContext:
    def __init__(self, context: bpy.types.Context):
        self.region_data = context.region_data
        self.region = context.region
        self.space_data = context.space_data
        self.window = context.window
        self.window_manager = context.window_manager
        self.screen = context.screen
        self.scene = context.scene
        self.view_layer = context.view_layer
        self.area = context.area
        self.active_object = context.active_object
        self._context = context

    def refresh_rna_pointers(self, context: bpy.types.Context | None = None) -> None:
        """Re-bind scene/view_layer/active_object; undo can replace these ID blocks."""
        ctx = context or bpy.context
        self._context = ctx
        self.scene = ctx.scene
        self.view_layer = ctx.view_layer
        self.active_object = ctx.active_object

    def __getattr__(self, item):
        if item not in self.__dict__:
            return self._context.__getattribute__(item)
        return self.__getattribute__(item)


class ImguiFrameWrapper:
    io: imgui.IO

    def __init__(self, app: "App"):
        self.app = app
        self.io = app.io
        self._colors = []
        self._ids = []

    def begin_frame(self):
        if self.app._forget_window_places:
            self.app._forget_window_places = False
            _move_windows_home()
        self.app.font_manager.ensure_locale()
        imgui.get_style().font_scale_main = get_pref().ui_text_scale_percent / 100.0
        imgui.new_frame()

    def push_id(self, _id):
        imgui.push_id(_id)
        self._ids.append(_id)

    def push_style_color(self, color_name, color):
        imgui.push_style_color(color_name, color)
        self._colors.append(color_name)

    def end_frame(self):
        for _ in self._ids:
            imgui.pop_id()
        imgui.pop_style_color(len(self._colors))

    def render(self):
        imgui.render()


def window_settings_at_home(ini: str) -> str:
    """The ``[Window]`` sections of ImGui settings ``ini``, each at ImGui's default place and expanded. The other
    lines (size) are kept: reloading a section replaces its whole entry."""
    sections = (_INI_WINDOW_PLACE.sub("", section.rstrip("\n") + "\n") for section in _INI_WINDOW.findall(ini))
    return "".join(section.replace("\n", "\n" + _WINDOW_HOME, 1) + "\n" for section in sections)


def _move_windows_home() -> None:
    """Put every window the current ImGui context remembers (open now or only known from the ini) back at ImGui's
    default place, expanded; open windows take it at once, and the next save writes it."""
    settings = window_settings_at_home(imgui.save_ini_settings_to_memory())
    if settings:
        imgui.load_ini_settings_from_memory(settings)


class App:
    io: imgui.IO
    _ime_owner = None
    _keyboard_owners: dict[int, App] = {}
    _profiler_managed = False
    _gc_frozen = False
    # Set while the pointer is over a native region drawn above this canvas.
    _pointer_outside = False
    # Set by forget_window_places; the next frame moves the remembered ImGui windows home.
    _forget_window_places = False

    # 3D 空间绘制类型 (使用 rv3d 视图/投影矩阵); 其余 (POST_PIXEL/BACKDROP) 走 2D 像素路径
    _3D_DRAW_TYPES = frozenset({"POST_VIEW", "PRE_VIEW"})
    # space 类型 -> 支持的 draw type; 未列出的 space 视为 2D 编辑器, 仅支持 POST_PIXEL
    _SPACE_DRAW_TYPES = {
        bpy.types.SpaceView3D: frozenset({"POST_PIXEL", "POST_VIEW", "PRE_VIEW"}),
        bpy.types.SpaceNodeEditor: frozenset({"POST_PIXEL", "BACKDROP"}),
    }
    _DEFAULT_DRAW_TYPES = frozenset({"POST_PIXEL"})

    @classmethod
    def supported_draw_types(cls, space: type) -> frozenset[str]:
        for space_type, draw_types in cls._SPACE_DRAW_TYPES.items():
            if issubclass(space, space_type):
                return draw_types
        return cls._DEFAULT_DRAW_TYPES

    def __init__(
        self,
        rtype="WINDOW",
        dtype="POST_PIXEL",
        space: bpy.types.Space = bpy.types.SpaceView3D,
        plane_matrix_provider: Callable[[], Matrix] | None = None,
        depth_test=False,
    ):
        supported = self.supported_draw_types(space)
        if dtype not in supported:
            raise ValueError(
                f"Draw type {dtype!r} is not supported by {space.__name__}, "
                f"supported: {sorted(supported)}"
            )
        # 3D 模式下 imgui 画布平面中心矩阵的提供者, 默认为画布物体包围盒中心
        self.plane_matrix_provider = plane_matrix_provider or self.calc_objs_center

        # 默认设置当前上下文
        self.context: bpy.types.Context | FakeContext | None = FakeContext(bpy.context)
        self._id = uuid4().hex
        self._gui_time = None

        self.event_queue: Queue[Event] = Queue()
        self._event_snapshot_state = EventSnapshotState()
        self._pointer_router = PointerGestureRouter()
        self._left_pointer_press_alt = False
        self._pointer_pressure = 1.0
        self.ime_buffer = Queue()

        logger.debug(f"Creating app {self._id}")

        self.backend = ImguiRenderer()
        self.backend.depth_test = depth_test
        self.animation_system = AnimationSystem.get_instance()

        logger.debug("App Backend created")
        logger.debug(f"backend\t{self.backend}")

        self.io = self.backend.io
        self.io.ini_filename = IMGUI_INI.as_posix()
        self.io.display_framebuffer_scale = 3, 3
        self.io.config_error_recovery_enable_assert = False
        self.io.config_error_recovery_enable_debug_log = False
        self.io.config_error_recovery_enable_tooltip = True
        # Blender 数字按钮语义: 单击(未超过拖动阈值就释放)直接进入文本输入,
        # 拖动超过阈值才开始改值 (与 do_but_NUM 的 click -> TEXT_EDITING 一致)。
        self.io.config_drag_click_to_input_text = True
        self.font_manager = self.backend.font_manager
        self.rtype = rtype
        self.dtype = dtype

        logger.debug(f"\tRegionType: {self.rtype}, DrawType: {self.dtype}")

        self.space: bpy.types.Space = space
        # Draw handlers are registered on the Space type and may survive a
        # temporary Screen/Area replacement (for example screen_full_area).
        # Resolve the owning Area at draw time instead of retaining an RNA
        # proxy in the callback arguments.
        self.handler = space.draw_handler_add(self.draw, (), rtype, dtype)

        logger.debug(f"Created App {self._id} with handler {self.handler}")

        self.callbacks: dict[Callable, bpy.types.Area] = {}

        self.any_window_hovered = False
        self.any_item_hovered = False
        self.item_hovered = False
        self._cursor_bridge = MouseCursorBridge(_window_cursor_names())
        # Set only while draw callbacks run; frame-stable layout geometry keys on it.
        self.layout_frame: int | None = None
        self._layout_frame_serial = 0

        self.any_window_focused = False
        self.any_item_focused = False
        self.item_focused = False
        self.host_window_active = True
        self._keyboard_capture_suspended = False
        self._keyboard_router = KeyboardGestureRouter()
        self._text_keyboard_id = 0
        self._keyboard_focus_pending = 0
        self._window_switch_resume_id = 0
        self._keyboard_window_key = int(bpy.context.window.as_pointer())

        self._should_exit = False
        self._is_closed = False

        self.style = imgui.get_style()
        self.screen_width = bpy.context.region.width
        self.screen_height = bpy.context.region.height

        self.M = Matrix.Identity(4)
        self.V = Matrix.Identity(4)
        self.P = Matrix.Identity(4)

        self.key_map = {
            "TAB": imgui.Key.KEY_TAB,
            "LEFT_ARROW": imgui.Key.KEY_LEFT_ARROW,
            "RIGHT_ARROW": imgui.Key.KEY_RIGHT_ARROW,
            "UP_ARROW": imgui.Key.KEY_UP_ARROW,
            "DOWN_ARROW": imgui.Key.KEY_DOWN_ARROW,
            "PAGE_UP": imgui.Key.KEY_PAGE_UP,
            "PAGE_DOWN": imgui.Key.KEY_PAGE_DOWN,
            "HOME": imgui.Key.KEY_HOME,
            "END": imgui.Key.KEY_END,
            "INSERT": imgui.Key.KEY_INSERT,
            "DEL": imgui.Key.KEY_DELETE,
            "BACK_SPACE": imgui.Key.KEY_BACKSPACE,
            "SPACE": imgui.Key.KEY_SPACE,
            "RET": imgui.Key.KEY_ENTER,
            "NUMPAD_ENTER": imgui.Key.KEY_KEYPAD_ENTER,
            "ESC": imgui.Key.KEY_ESCAPE,
            "LEFT_CTRL": imgui.Key.KEY_LEFT_CTRL,
            "RIGHT_CTRL": imgui.Key.KEY_RIGHT_CTRL,
            "LEFT_ALT": imgui.Key.KEY_LEFT_ALT,
            "RIGHT_ALT": imgui.Key.KEY_RIGHT_ALT,
            "LEFT_SHIFT": imgui.Key.KEY_LEFT_SHIFT,
            "RIGHT_SHIFT": imgui.Key.KEY_RIGHT_SHIFT,
            "OSKEY": imgui.Key.KEY_LEFT_SUPER,
        }
        self.key_map.update(
            {
                blender_key: getattr(imgui.Key, imgui_key)
                for blender_key, imgui_key in (*BLENDER_LETTER_KEY_NAMES, *BLENDER_DIGIT_KEY_NAMES)
            }
        )

        logger.debug(f"Creating App {self._id} with style {self.style}")
        logger.debug(f"App {self._id} created")

        self._enable_profiler_overlay = False
        self._profiler = Profiler.get()
        self._last_profile_session = None
        # Profiling allocates a record tree for every instrumented draw scope.
        # Keep it dormant in normal UI operation; the overlay/cProfile paths
        # opt in immediately before a frame instead.
        self._profiler_overlay = ProfilerOverlay()
        self._profiler_overlay.visible = False  # 默认隐藏，可通过 debug 面板开启

        self._ime_data_cb: Callable[[imgui.Viewport | None, "imgui.PlatformImeData"], None] | None = None
        # 最近一次 imgui 上报的输入光标 (imgui 逻辑坐标 x, y, 行高), 用于就地绘制组字串
        self._ime_caret: tuple[float, float, float] | None = None
        self._ime_preedit_drawn = ""
        # 编辑器本帧上报的组字串屏幕矩形 [(min, max), ...], 用于画下划线
        self._ime_preedit_rects: list = []
        # 组字开始时的 (输入框 id, raw 光标); 光标移动即中断组字
        self._ime_anchor: tuple[int, int] | None = None
        self._register_ime_position_hook()
        self._scheduled_actions: list[Callable] = []
        self.timer_pacing = TimerPacing()

    @property
    def is_3d_mode(self):
        """POST_VIEW/PRE_VIEW 为 3D 模式 (画布平面放在世界空间); POST_PIXEL/BACKDROP 为 2D 像素模式"""
        return self.dtype in self._3D_DRAW_TYPES

    @property
    def depth_test(self):
        """3D 模式下 UI 是否被场景物体遮挡 (只读深度, 不写入)"""
        return self.backend.depth_test

    @depth_test.setter
    def depth_test(self, value):
        self.backend.depth_test = value

    @property
    def screen_scale(self):
        return 1

    @property
    def screen_width(self):
        return self.io.display_size[0]

    @screen_width.setter
    def screen_width(self, value):
        self.io.display_size = value, self.screen_height

    @property
    def screen_height(self):
        return self.io.display_size[1]

    @screen_height.setter
    def screen_height(self, value):
        self.io.display_size = self.screen_width, value

    def resize(self, width, height):
        self.io.display_size = width, height

    def draw_call_add(self, cb):
        self.callbacks[cb] = None

    def draw_call_remove(self, cb):
        self.callbacks.pop(cb, None)

    def should_exit(self):
        return self._should_exit

    def is_closed(self):
        return self._is_closed

    def forget_window_places(self) -> None:
        """Move the ImGui windows this app remembers back to their default places, before its next frame."""
        self._forget_window_places = True
        self._tag_host_redraw()

    def schedule_action(self, callback: Callable) -> None:
        """Run *callback(context)* on the next Studio modal TIMER.

        ImGui menu clicks happen inside the View3D draw callback. RNA writes
        and ``wm.window_new`` are refused there. The resident modal TIMER has
        a live ``context.window``, unlike ``bpy.app.timers``.
        """
        jobs = getattr(self, "_scheduled_actions", None)
        if jobs is None:
            self._scheduled_actions = []
            jobs = self._scheduled_actions
        jobs.append(callback)
        self._tag_host_redraw()

    def training_action_blocker(self) -> tuple[str, str, bool] | None:
        """Describe the current transaction without changing or releasing it."""
        drop = active_scene_drop()
        if drop is not None:
            return ("scene_import", drop.id, drop.close is not None)
        if is_adjusting():
            return ("arrangement", str(id(arrangement_runtime._adjustment)),
                    arrangement_runtime._cancel_pending is not None)
        return None

    def cancel_training_action_blocker(self, expected: tuple[str, str, bool]) -> bool:
        """Cancel the captured owner from a modal TIMER, between mutation steps."""
        if self.training_action_blocker() != expected:
            return False
        if expected[0] == "scene_import":
            drop = active_scene_drop()
            if drop is None or drop.id != expected[1] or drop.close is None:
                raise RuntimeError("The scene import has no cancellation owner. Save your project and reopen it.")
            drop.cancel_requested = True
            drop.close()
            if drop.status == "rollback_failed":
                raise RuntimeError("Scene import rollback failed. Save your project and reopen it.")
        else:
            cancel = arrangement_runtime._cancel_pending
            if cancel is None:
                raise RuntimeError("The numeric adjustment has no cancellation owner. Save your project and reopen it.")
            cancel()
        if self.training_action_blocker() == expected:
            raise RuntimeError("The current operation has not finished cancelling. Training is still waiting at a safe boundary.")
        return True

    def bind_training_action_cancel_rect(self, expected: tuple[str, str, bool],
                                         rect: tuple[float, float, float, float]) -> None:
        """Let the import modal recognize the visible training cancellation button."""
        drop = active_scene_drop()
        if drop is None or expected[0] != "scene_import" or drop.id != expected[1]:
            return
        if drop.close is None or not expected[2]:
            # A draw may still hold the preceding TIMER's cancellable snapshot
            # after the native modal owner has already finished its rollback.
            drop.cancel_rect = None
            return
        region = self.context.region
        if region is None:
            return
        x, y, width, height = rect
        scale = self.screen_scale
        drop.cancel_rect = (region.x + x * scale,
                            region.y + region.height - 1 - (y + height) * scale,
                            region.x + (x + width) * scale,
                            region.y + region.height - 1 - y * scale)

    def drain_scheduled_actions(self, context=None) -> None:
        if context is not None:
            monitor_context(context)
        jobs = getattr(self, "_scheduled_actions", None)
        if not jobs:
            return
        self._scheduled_actions = []
        for index, job in enumerate(jobs):
            if arrangement_motion.running():
                # An arrangement is landing (a third of a second); its undo step comes first.
                self._scheduled_actions[0:0] = jobs[index:]
                return
            if active_scene_drop() is not None or is_adjusting():
                # Other scene mutations resume after this undoable batch ends.
                self._scheduled_actions[0:0] = jobs[index:]
                return
            try:
                job(context)
            except TypeError:
                job()
            except Exception:
                logger.exception("Scheduled studio action failed")

    def run_frame_actions(self, context: bpy.types.Context | None = None) -> None:
        """A fast TIMER between full passes: run queued work, a moving preview's next frame, and redraw."""
        self.drain_scheduled_actions(context)
        self._tag_host_redraw()

    def _tag_host_redraw(self) -> None:
        """Ask the owning WINDOW region to drop the last overlay frame."""
        resolution = getattr(self, "_host_resolution", None)
        region = getattr(resolution, "region", None)
        if region is None:
            region = getattr(getattr(self, "context", None), "region", None)
        try:
            if region is not None:
                region.tag_redraw()
                return
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            pass
        area = getattr(resolution, "area", None)
        if area is None:
            area = getattr(getattr(self, "context", None), "area", None)
        try:
            if area is not None:
                area.tag_redraw()
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            pass

    def _detach_draw_handler(self) -> None:
        """Stop Studio from painting; safe to call more than once."""
        self.callbacks.clear()
        handler = self.handler
        if handler is None:
            return
        try:
            self.space.draw_handler_remove(handler, self.rtype)
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            pass
        self.handler = None

    def request_close(self, *, detach_handler: bool = False) -> None:
        """Hide the overlay now; leave imgui/GPU teardown to ``shutdown()``.

        ``detach_handler`` must stay false when called from a live draw
        callback. The owner modal still runs ``shutdown()`` on its next event.
        """
        if self._is_closed:
            return
        self._should_exit = True
        if detach_handler:
            self._detach_draw_handler()
        self._tag_host_redraw()

    def queue_shoutdown(self):
        self.request_close(detach_handler=False)

    def shutdown(self):
        """关闭imgui: 清理所有回调, 关闭imgui上下文"""
        if self._is_closed:
            return
        from ..widgets import CustomWidgets

        CustomWidgets.cancel_number_drag()
        self._release_mouse_cursor()
        getattr(self, "_scheduled_actions", []).clear()
        self._pointer_router.clear()
        self.release_keyboard_focus(keep_pinned=False)
        self._keyboard_router.clear()
        self.release_ime_owner()
        self._should_exit = True
        self._detach_draw_handler()
        self._tag_host_redraw()
        self.backend.shutdown()
        self._is_closed = True

    def _update_hovered_status(self):
        """必须在imgui.new_frame()之后调用, 否则会崩溃"""
        flags = 0
        flags |= imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM
        flags |= imgui.HoveredFlags.ANY_WINDOW

        self.any_window_hovered = imgui.is_window_hovered(flags)
        self.any_item_hovered = imgui.is_any_item_hovered()
        self.item_hovered = imgui.is_item_hovered()

    def _update_focused_status(self):
        """必须在imgui.new_frame()之后调用, 否则会崩溃"""
        self.any_window_focused = imgui.is_window_focused(imgui.FocusedFlags.ANY_WINDOW)
        self.any_item_focused = imgui.is_any_item_focused()
        self.item_focused = imgui.is_item_focused()

    def update_window_status(self):
        self._update_hovered_status()
        self._update_focused_status()

    def update_animation(self):
        self.animation_system.update()

    def any_hovered(self):
        overlay_manager = getattr(self, "overlay_manager", None)
        overlay_hovered = bool(
            overlay_manager is not None
            and overlay_manager.hit_test(tuple(self.io.mouse_pos))
        )
        return (
            overlay_hovered
            or self.any_window_hovered
            or self.any_item_hovered
            or self.item_hovered
        )

    def any_focused(self):
        return self.any_window_focused or self.any_item_focused or self.item_focused

    def is_mouse_dragging(self):
        return imgui.is_mouse_dragging(imgui.MouseButton.LEFT) or imgui.is_mouse_dragging(imgui.MouseButton.RIGHT) or imgui.is_mouse_dragging(imgui.MouseButton.MIDDLE)

    def want_events(self):
        return self.io.want_capture_keyboard or self.io.want_capture_mouse or self.io.want_text_input

    def cancel_text_input_session(self, *, keep_pinned: bool = True) -> None:
        """Hook for applications that own a higher-level text input session."""

    def text_input_session_hit_test(self, event: "bpy.types.Event") -> bool:
        """Whether the event is over the high-level text workflow geometry."""
        return False

    def ui_surface_hit_test(self, event: "bpy.types.Event") -> bool:
        """Whether published application-window geometry contains the event."""
        return False

    def event_ui_blocked(
        self,
        event: "bpy.types.Event",
        *,
        text_session_hit: bool | None = None,
    ) -> bool:
        """Resolve one pointer-blocking result for viewport and modal routing."""
        if not self._is_pointer_event(event):
            return False
        if text_session_hit is None:
            text_session_hit = self.text_input_session_hit_test(event)
        overlay_manager = getattr(self, "overlay_manager", None)
        native_popup_open = bool(
            overlay_manager is not None
            and getattr(overlay_manager, "native_popup_open", False)
        )
        return bool(
            text_session_hit
            or native_popup_open
            or self.ui_surface_hit_test(event)
            # The Picker blocker snapshot is authoritative for its own
            # surface, but concurrent Studio windows still need their native
            # ImGui hover state to prevent Blender event pass-through.
            or self.any_hovered()
        )

    def cancel_numeric_temp_input(self) -> None:
        """Synchronously release a numeric TempInput owned by this UI."""
        from ..widgets import CustomWidgets

        CustomWidgets.cancel_number_temp_input()

    def release_keyboard_focus(self, *, keep_pinned: bool = True) -> None:
        """Synchronously stop routing keyboard input into this ImGui app."""
        self.backend.ensure_ctx()
        self.cancel_text_input_session(keep_pinned=keep_pinned)
        self.cancel_numeric_temp_input()
        self._keyboard_capture_suspended = True
        self._text_keyboard_id = 0
        self._keyboard_focus_pending = 0
        self._window_switch_resume_id = 0
        if App._keyboard_owners.get(self._keyboard_window_key) is self:
            App._keyboard_owners.pop(self._keyboard_window_key, None)
        self.io.add_focus_event(False)
        self.io.clear_input_keys()
        while not self.ime_buffer.empty():
            self.ime_buffer.get_nowait()
        self.release_ime_owner()

    def pause_keyboard_for_window_switch(self) -> None:
        """Host window lost OS focus: stop native routing, keep the active editor.

        Blender reports WINDOW_DEACTIVATE but no activation event, so an editor
        that kept its ImGui active id is resumed by
        ``resume_keyboard_after_window_switch`` instead of needing a new click.
        """
        self.backend.ensure_ctx()
        active = int(imgui.get_active_id())
        if (self._keyboard_capture_suspended
                or App._keyboard_owners.get(self._keyboard_window_key) is not self
                or not active
                or not (self.io.want_text_input or active == self._text_keyboard_id)):
            self.release_keyboard_focus()
            return
        self._keyboard_capture_suspended = True
        self._keyboard_focus_pending = 0
        self._window_switch_resume_id = active
        self.io.clear_input_keys()
        while not self.ime_buffer.empty():
            self.ime_buffer.get_nowait()
        self.release_ime_owner()

    def resume_keyboard_after_window_switch(self) -> bool:
        """Give the paused editor its keyboard and IME back after refocus."""
        resume_id = self._window_switch_resume_id
        if not resume_id:
            return False
        self._window_switch_resume_id = 0
        self.backend.ensure_ctx()
        if int(imgui.get_active_id()) != resume_id:
            return False
        self.restore_keyboard_focus()
        self.claim_ime_owner()
        self._text_keyboard_id = resume_id
        self._tag_host_redraw()
        return True

    def tick_window_switch_resume(self) -> None:
        if self._window_switch_resume_id and input_manager.host_window_active():
            self.resume_keyboard_after_window_switch()

    def restore_keyboard_focus(self) -> None:
        """Allow a new pointer press inside the UI to acquire keyboard input."""
        self._window_switch_resume_id = 0
        previous = App._keyboard_owners.get(self._keyboard_window_key)
        if previous is not None and previous is not self:
            previous.release_keyboard_focus()
        self.backend.ensure_ctx()
        App._keyboard_owners[self._keyboard_window_key] = self
        if not self._keyboard_capture_suspended:
            return
        self._keyboard_capture_suspended = False
        self.io.add_focus_event(True)

    def request_keyboard_focus(self) -> None:
        """Pair a programmatic InputText focus request with native routing."""
        self.restore_keyboard_focus()
        self.claim_ime_owner()
        self._keyboard_focus_pending = 2

    def publish_text_keyboard(self) -> None:
        """Called immediately after a shared input reports active editing."""
        self.restore_keyboard_focus()
        self._text_keyboard_id = int(imgui.get_active_id())
        self._keyboard_focus_pending = 0

    def owns_text_keyboard(self) -> bool:
        if (self._keyboard_capture_suspended
                or App._keyboard_owners.get(self._keyboard_window_key) is not self):
            return False
        self.backend.ensure_ctx()
        active = int(imgui.get_active_id())
        return bool(self._keyboard_focus_pending or (
            active and (self.io.want_text_input or active == self._text_keyboard_id)))

    def route_text_keyboard_event(self, event: bpy.types.Event) -> bool:
        """Run before scene tools; capture the complete text key gesture."""
        if not is_keyboard_event(event):
            return False
        if self._window_switch_resume_id:
            # Blender only delivers keys to a focused window: proof of return.
            self.resume_keyboard_after_window_switch()
        return self._keyboard_router.route(event.type, event.value,
                                           capture=self.owns_text_keyboard() or self.owns_modal_keyboard(),
                                           repeat=event.is_repeat)

    def owns_modal_keyboard(self) -> bool:
        """Native popup navigation owns keys, ordinary window hover does not."""
        overlay = getattr(self, "overlay_manager", None)
        return bool(not self._keyboard_capture_suspended
                    and App._keyboard_owners.get(self._keyboard_window_key) is self
                    and overlay is not None and overlay.native_popup_open
                    and self.io.want_capture_keyboard)

    def owns_keyboard_event(self, event: bpy.types.Event) -> bool:
        return (is_keyboard_event(event)
                and (self.owns_text_keyboard() or self.owns_modal_keyboard()
                     or self._keyboard_router.owns(event.type)))

    def _sync_text_keyboard(self) -> None:
        active = int(imgui.get_active_id())
        if not self._keyboard_capture_suspended and self.io.want_text_input and active:
            self.publish_text_keyboard()
        elif active != self._text_keyboard_id:
            self._text_keyboard_id = 0
        self._keyboard_focus_pending = max(0, self._keyboard_focus_pending - 1)

    def reset_pointer_input(self) -> None:
        """Drop stale ImGui mouse state and queued button edges."""
        self.io.clear_input_mouse()
        self._left_pointer_press_alt = False
        self._pointer_pressure = 1.0
        retained_events = []
        while True:
            try:
                queued = self.event_queue.get_nowait()
            except Empty:
                break
            if queued.type not in PointerGestureRouter.BUTTON_TYPES:
                retained_events.append(queued)
        for queued in retained_events:
            self.event_queue.put(queued)

    def claim_ime_owner(self):
        App._ime_owner = self

    def release_ime_owner(self):
        if App._ime_owner is self:
            App._ime_owner = None
        input_manager.release(self)

    def is_ime_owner(self):
        return App._ime_owner is self

    @staticmethod
    def _is_pointer_event(event: "bpy.types.Event"):
        return event.type in {
            "LEFTMOUSE",
            "RIGHTMOUSE",
            "MIDDLEMOUSE",
            "BUTTON4MOUSE",
            "BUTTON5MOUSE",
            "MOUSEMOVE",
            "INBETWEEN_MOUSEMOVE",
            "WHEELUPMOUSE",
            "WHEELDOWNMOUSE",
            "WHEELLEFTMOUSE",
            "WHEELRIGHTMOUSE",
            "TRACKPADPAN",
            "TRACKPADZOOM",
        }

    @staticmethod
    def _is_pointer_press_event(event: "bpy.types.Event"):
        return event.value == "PRESS" and event.type in {
            "LEFTMOUSE",
            "RIGHTMOUSE",
            "MIDDLEMOUSE",
            "BUTTON4MOUSE",
            "BUTTON5MOUSE",
        }

    def should_pass_event(
        self,
        event: "bpy.types.Event | None" = None,
        *,
        ui_blocked: bool | None = None,
        text_session_hit: bool | None = None,
    ):
        self.backend.ensure_ctx()
        if event is None:
            return False
        pointer_event = self._is_pointer_event(event)
        if text_session_hit is None:
            text_session_hit = bool(
                pointer_event and self.text_input_session_hit_test(event)
            )
        if ui_blocked is None:
            ui_blocked = self.event_ui_blocked(
                event,
                text_session_hit=text_session_hit,
            )
        button_route = self._pointer_router.route_button(
            event.type,
            event.value,
            hit_imgui=ui_blocked,
        )
        if button_route is not None:
            if button_route.reset_imgui_mouse:
                self.reset_pointer_input()
            if button_route.started and not button_route.pass_through:
                self.restore_keyboard_focus()
                if not text_session_hit:
                    # The clicked ImGui control keeps its complete gesture but
                    # ends an unrelated prompt editing session immediately.
                    self.cancel_text_input_session()
            elif button_route.started:
                self.release_keyboard_focus()
            return button_route.pass_through

        active_owner = self._pointer_router.active_owner()
        if pointer_event and active_owner is not None:
            return active_owner.pass_through
        if self._keyboard_capture_suspended and not pointer_event:
            return True
        if pointer_event:
            # Button edges are routed above; motion and wheel events must use
            # the same event-position blocker snapshot as viewport routing.
            # ``any_hovered`` can still describe the previous IO position when
            # a fresh Blender event arrives before the next ImGui frame.
            if ui_blocked:
                # A viewport gesture may have suspended normal keyboard
                # capture. Pointer events over a Studio surface still belong
                # to ImGui, especially wheel events for scrolling children;
                # never let the suspension state turn them into viewport input.
                # Mouse routing is independent from keyboard focus, so merely
                # hovering a panel must not reactivate keyboard input.
                return False
            if self._keyboard_capture_suspended:
                return True
            if self.want_events():
                return True
            self.io.clear_input_mouse()
            return True
        # A hovered window (WantCaptureMouse) is never a keyboard owner.
        # Text input is routed before viewport tools; explicit history/popup
        # shortcuts remain in the application's override.
        if is_keyboard_event(event):
            return not self.route_text_keyboard_event(event)
        return True

    def resolve_draw_area(self, context: bpy.types.Context) -> bpy.types.Area | None:
        """Return the live Area owned by this app for the current draw context.

        The base application remains strictly bound to the Area captured by
        ``FakeContext``.  Stateful applications that support Blender's
        fullscreen Screen replacement may override this method and rebind
        their semantic host before returning the current Area.
        """
        area = getattr(context, "area", None)
        if area is None or self.context is None:
            return None
        try:
            return area if self.context.area == area else None
        except (AttributeError, ReferenceError, RuntimeError):
            return None

    def _refresh_context_before_draw(self, context: bpy.types.Context) -> None:
        """Refresh the lightweight FakeContext bindings for ordinary Apps."""
        if isinstance(self.context, FakeContext):
            self.context.refresh_rna_pointers(context)

    def _refresh_frame_metrics(self) -> None:
        """Refresh values that are stable for one complete ImGui frame."""

    def _sync_profiler_state(self) -> None:
        """Enable frame instrumentation only while a profiler UI is active."""
        profiler = self._profiler
        try:
            pref = get_pref()
            overlay_requested = bool(pref.enable_profiler_overlay)
            self.backend.set_gpu_batch_cache_enabled(
                getattr(pref, "enable_gpu_batch_cache", True)
            )
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            overlay_requested = bool(self._enable_profiler_overlay)
        self._enable_profiler_overlay = overlay_requested
        requested = overlay_requested or profiler.cprofile_active
        # 计数器只服务 Realtime 页签的绘制量展示; cProfile 采样时必须关闭,
        # 否则计数开销会污染被测帧。
        frame_stats.set_enabled(overlay_requested and not profiler.cprofile_active)
        if requested:
            if not profiler.enabled:
                profiler.enable()
            App._profiler_managed = True
        elif App._profiler_managed:
            if profiler.enabled:
                profiler.disable()
            App._profiler_managed = False

    def draw(self):
        if self._should_exit or self._is_closed:
            return
        try:
            area = self.resolve_draw_area(bpy.context)
        except (AttributeError, ReferenceError, RuntimeError):
            return
        if area is None:
            return
        sampling_at_start = False
        try:
            self._sync_profiler_state()
            sampling_at_start = self._profiler.begin_cprofile_frame()
            frame_begin(f"app_draw:{self._id}")
            if frame_stats.ENABLED:
                frame_stats.begin_frame()
            self._draw_ex(area)
        except (ReferenceError, RuntimeError):
            self.shutdown()
        except Exception:
            traceback.print_exc()
        finally:
            self._last_profile_session = frame_end()
            if sampling_at_start:
                self._profiler.end_cprofile_frame()
        if not App._gc_frozen and self._layout_frame_serial >= _GC_FREEZE_AFTER_FRAMES:
            App._gc_frozen = True
            gc.freeze()

    def _draw_ex(self, area):
        if not self.context:
            return
        if self.backend._ctx is None:
            # The renderer was torn down (shutdown) while the draw handler is
            # still registered; any ImGui call now would hit a null context.
            return
        self._refresh_context_before_draw(bpy.context)
        self._refresh_frame_metrics()
        self.backend.ensure_ctx()
        TexturePool.begin_frame()

        frame = ImguiFrameWrapper(self)

        #  ------------------------------------帧开始------------------------------------
        # 0. 输入必须在 NewFrame 前入队，当前帧才能看到最新鼠标、按键和 delta_time。
        # IME 文本结果仅消费队列；want_text_input/status 在下面 draw_callbacks 之后处理，
        # 因为 io.want_text_input 只在 NewFrame 更新, 不能直接代表本帧 ActiveId=#InputText 是否已就绪。
        scope_begin("poll_ime_early")
        self.poll_ime_early()
        scope_end()
        scope_begin("process_inputs")
        self.process_inputs()
        scope_end()

        frame.begin_frame()
        for color_name, color in native_theme_colors():
            frame.push_style_color(color_name, color)
        self._set_hdpi_settings()
        self.backend.begin()

        # 1. 窗口ID
        frame.push_id(self._id)
        self.disable_nav_windowing()

        # 3. 窗口状态更新
        scope_begin("update_window_status")
        self.update_window_status()
        scope_end()
        scope_begin("update_animation")
        self.update_animation()
        scope_end()

        # 4. 绘制回调
        self._draw_prepare()

        # Frame preparation can run shared services (animations, textures) or
        # tear down another Studio, which may leave a different ImGui context
        # current. Re-bind ours before touching per-context frame state.
        self.backend.ensure_ctx()
        self._set_error_recovery_state()
        _draw_error = False
        overlay_manager = getattr(self, "overlay_manager", None)
        if overlay_manager is not None:
            overlay_manager.begin_frame()
        self._layout_frame_serial += 1
        self.layout_frame = self._layout_frame_serial
        try:
            scope_begin("draw_callbacks")
            begin_frame_translation_state()
            set_drawing_keyboard_owner(self)
            _draw_error = self._draw_callbacks(area)
            if overlay_manager is not None:
                if _draw_error:
                    overlay_manager.abort_frame()
                else:
                    overlay_manager.flush()
        finally:
            end_frame_translation_state()
            self.layout_frame = None
            set_drawing_keyboard_owner(None)
            self._sync_text_keyboard()
            if (
                overlay_manager is not None
                and overlay_manager.frame_active
            ):
                overlay_manager.abort_frame()
            scope_end()
            self._try_recover_error_recovery_state(_draw_error)
            if _draw_error:
                from ..widgets import CustomWidgets

                CustomWidgets.cancel_number_drag()

        TexturePool.end_frame()
        skip_present = bool(self._should_exit or self._is_closed)
        video_preview = getattr(self, "video_preview", None)
        if video_preview is not None and not skip_present:
            video_preview.finish_frame()

        if not skip_present:
            self._draw_ime_preedit()
            scope_begin("poll_ime_status")
            self.refresh_ime_status()
            scope_end()

        if self.backend._ctx is None:
            # A draw callback shut this Studio down mid-frame; its context is gone.
            return
        self.backend.ensure_ctx()
        # 1. 变换更新
        self.backend.set_mvp_matrix(self.M, self.V, self.P)

        self.backend.end()
        frame.end_frame()
        # ------------------------------------帧结束------------------------------------

        # self.debug_mouse()
        scope_begin("frame_render")

        scope_begin("render")
        frame.render()
        scope_end()

        if skip_present:
            scope_end()
            return

        self._sync_mouse_cursor()

        scope_begin("poll_ime_post_render")
        self.poll_ime_post_render()
        scope_end()

        scope_begin("backend_render")
        self.backend.render(imgui.get_draw_data())
        scope_end()

        scope_end()

    def _sync_mouse_cursor(self) -> None:
        """把本帧 ImGui 请求的光标同步到宿主窗口 (须在 imgui.render() 之后)。"""
        try:
            window = self.context.window
            if window is None:
                return
            if self._native_placement_active():
                # Drop our old cursor ownership without applying DEFAULT over
                # the placement cursor, including a modal started this frame.
                self._cursor_bridge.release(window.as_pointer())
                return
            frame = CursorFrame(
                window_key=window.as_pointer(),
                cursor=imgui.get_mouse_cursor().name,
                hovered=self.any_hovered() or self.io.want_capture_mouse,
                pointer=(float(self.io.mouse_pos[0]), float(self.io.mouse_pos[1])),
            )
            cursor = self._cursor_bridge.next_cursor(frame)
            if cursor is not None:
                window.cursor_set(cursor)
        except (AttributeError, ReferenceError, RuntimeError):
            return

    def _release_mouse_cursor(self) -> None:
        """关闭时交还窗口光标, 避免残留本 App 设置的光标。"""
        try:
            window = self.context.window if self.context else None
            if window is None:
                return
            cursor = self._cursor_bridge.release(window.as_pointer())
            if cursor is not None:
                window.cursor_set(cursor)
        except (AttributeError, ReferenceError, RuntimeError):
            return

    def _set_hdpi_settings(self) -> None:
        if _SET_INITIAL_FRINGE_SCALE is not None:
            _SET_INITIAL_FRINGE_SCALE(1.0 / max(self.screen_scale, 1e-6))
        s = self.screen_scale
        style = imgui.get_style()
        style.circle_tessellation_max_error = 0.30 / s   # 默认 0.30
        style.curve_tessellation_tol = 1.25 / s          # 默认 1.25

    def _set_error_recovery_state(self):
        try:
            self._recovery_state = imgui.error_recovery_store_state()
        except Exception:
            pass

    def _try_recover_error_recovery_state(self, draw_error: bool):
        try:
            if draw_error:
                # ``try_to_recover_state`` owns and frees the snapshot by
                # default.  There is no second free in this method, so keep
                # the default to avoid leaking the handle.
                imgui.error_recovery_try_to_recover_state(self._recovery_state)
            else:
                imgui.error_recovery_free_state(self._recovery_state)
        except Exception:
            pass
        finally:
            self._recovery_state = None

    def _draw_prepare(self):
        self.update_gpu_matrix()

    def report_draw_error(self, message: str) -> None:
        logger.error("Draw callback failed: %s", message)

    def _draw_callbacks(self, area) -> bool:
        """返回 True 表示有异常发生, 需要恢复 imgui 状态"""
        invalid_callback = []
        has_error = False
        for cb in self.callbacks:
            # Keep each callback isolated.  A translation/other draw error can
            # interrupt code between PushID/PopID (or Begin/End); without
            # restoring the ImGui stacks here, the next callback inherits the
            # leaked ID and eventually triggers ``Missing PopID()``.
            callback_recovery = None
            try:
                callback_recovery = imgui.error_recovery_store_state()
            except Exception:
                pass
            try:
                cb(area)
            except ReferenceError:
                invalid_callback.append(cb)
                if callback_recovery is not None:
                    try:
                        imgui.error_recovery_try_to_recover_state(
                            callback_recovery, free_handle=False
                        )
                    except Exception:
                        pass
            except Exception:
                has_error = True
                if callback_recovery is not None:
                    try:
                        imgui.error_recovery_try_to_recover_state(
                            callback_recovery, free_handle=False
                        )
                    except Exception:
                        pass
                # logger.error("Draw callback %r raised an exception", cb, exc_info=True)
                # 收集错误摘要用于 toast 显示
                tb_lines = traceback.format_exc().strip().splitlines()
                # 提取: 最后的异常行 + 最后的代码位置
                error_line = tb_lines[-1] if tb_lines else "Unknown error"
                # 找最后一个 File "..." 行作为位置信息
                loc_line = ""
                code_line = ""
                for i in range(len(tb_lines) - 1, -1, -1):
                    stripped = tb_lines[i].strip()
                    if stripped.startswith("File "):
                        loc_line = stripped
                        if i + 1 < len(tb_lines) and not tb_lines[i + 1].strip().startswith(("File ", "Traceback")):
                            code_line = tb_lines[i + 1].strip()
                        break
                short_msg = f"{loc_line}\n  {code_line}\n{error_line}" if loc_line else error_line
                # 完整堆栈必须落日志; 按错误签名去重, 持续性绘制错误
                # 不会每帧刷屏, 新错误(或恢复后复发)会重新记录。
                if short_msg != getattr(self, "_last_draw_error_key", None):
                    self._last_draw_error_key = short_msg
                    logger.error("Draw callback %r raised an exception", cb, exc_info=True)
                self.report_draw_error(short_msg)
            finally:
                if callback_recovery is not None:
                    try:
                        imgui.error_recovery_free_state(callback_recovery)
                    except Exception:
                        pass
                overlay_manager = getattr(self, "overlay_manager", None)
                if overlay_manager is not None:
                    end_callback = getattr(overlay_manager, "end_callback", None)
                    if callable(end_callback):
                        end_callback()
        for cb in invalid_callback:
            self.draw_call_remove(cb)
        if not has_error:
            self._last_draw_error_key = None
        return has_error

    def debug_mouse(self):
        if not DEBUG:
            return
        draw_list = imgui.get_foreground_draw_list()
        draw_list.add_circle_filled(self.io.mouse_pos, 2, imgui.get_color_u32((0, 1, 0, 1)))

    def disable_nav_windowing(self):
        if self.io.config_mac_osx_behaviors:
            nav_windowing_key_next = imgui.Key.MOD_SUPER | imgui.Key.KEY_TAB
            nav_windowing_key_prev = imgui.Key.MOD_SUPER | imgui.Key.MOD_SHIFT | imgui.Key.KEY_TAB
        else:
            nav_windowing_key_next = imgui.Key.MOD_CTRL | imgui.Key.KEY_TAB
            nav_windowing_key_prev = imgui.Key.MOD_CTRL | imgui.Key.MOD_SHIFT | imgui.Key.KEY_TAB
        imgui.shortcut(nav_windowing_key_next, imgui.InputFlags.ROUTE_GLOBAL)
        imgui.shortcut(nav_windowing_key_prev, imgui.InputFlags.ROUTE_GLOBAL)

    def poll_ime_early(self):
        """仅在 new_frame 后立即拉取上一帧 commit 的 IME 文本; 与 status 解耦。"""
        self.refresh_ime_result()

    def poll_ime_post_render(self):
        """imgui.render()/EndFrame() 已执行; 用 input_manager 内的最后已知位置再
        刷一次平台 IME 矩形, 弥补两类已知漏帧:
        (1) imgui PlatformImeData memcmp 相等时本帧不再回调 set_ime_data_fn,
            子窗口被拖动后光标位置已变但结构体内含未变 padding/旧值;
        (2) 部分 Windows IMM 在第一下组字时仍用上一帧 RECT, 需在 EndFrame 之后
            再 ImmSetCompositionWindow 一次。
        """
        if not input_manager.is_owned_by(self):
            return
        input_manager.repush_last_position()

    def refresh_ime_result(self):
        if not input_manager.is_owned_by(self):
            return
        res_str = input_manager.get_result_string()
        if res_str:
            self.ime_buffer.put(res_str)

    def refresh_ime_status(self):
        if self.io.want_text_input and self.is_ime_owner():
            input_manager.acquire(self)
            input_manager.tick_steady_state()
        else:
            input_manager.release(self)

    def _current_ime_preedit(self) -> str:
        if input_manager.is_owned_by(self) and self.io.want_text_input:
            return input_manager.get_composition_string() or ""
        return ""

    def tick_ime_preedit(self) -> None:
        """由常驻 modal 的 TIMER 调用。组字期间按键被输入法吞掉, Blender 收不到
        事件就不会重绘, 必须在这里发现组字串变化并主动请求重绘。"""
        try:
            if self._current_ime_preedit() != self._ime_preedit_drawn:
                self._tag_host_redraw()
        except Exception:
            pass

    def ime_preedit_text(self, input_id: int) -> str:
        """当前正在组字的拼音; 仅对持有键盘焦点的输入框 (ActiveId == input_id) 返回。

        编辑器把它作为只显示、不入 raw 的片段插入原生输入框, 由输入框负责占位和折行。
        """
        if not input_id or int(imgui.get_active_id()) != int(input_id):
            return ""
        return self._current_ime_preedit()

    def note_ime_caret(self, input_id: int, cursor_raw: int, preedit: str) -> None:
        """编辑器每帧上报: 组字时用户把光标移到了别处 (点击/方向键), 就中断本次组字。

        与常见编辑器一致: 只有"光标位置改变"或"退出输入状态"才中断, 点候选框选字不算。
        """
        anchor = self._ime_anchor
        if not preedit:
            self._ime_anchor = None
            return
        if anchor is None or anchor[0] != input_id:
            self._ime_anchor = (input_id, cursor_raw)
            return
        if anchor[1] != cursor_raw:
            self._ime_anchor = None
            input_manager.cancel_composition()
            self._tag_host_redraw()

    def publish_ime_preedit_rects(self, rects) -> None:
        """编辑器在绘制输入框后上报组字串所在的屏幕矩形 (与本帧文字同一套几何)。"""
        self._ime_preedit_rects = list(rects or ())

    def _draw_ime_preedit(self) -> None:
        """给输入框内的组字串 (拼音) 画下划线。

        拼音本身由编辑器作为显示片段插入原生输入框 (见 ime_preedit_text)。下划线
        用编辑器本帧上报的矩形, 不用上一帧的 IME 光标位置, 否则输入时会先偏左再跳回。
        """
        preedit = self._current_ime_preedit()
        self._ime_preedit_drawn = preedit
        rects, self._ime_preedit_rects = self._ime_preedit_rects, []
        if not preedit or not rects:
            return
        try:
            dl = imgui.get_foreground_draw_list()
            text_col = imgui.get_color_u32(imgui.get_style_color_vec4(imgui.Col.TEXT))
            for (x0, _y0), (x1, y1) in rects:
                dl.add_line((x0, y1 - 1.0), (x1, y1 - 1.0), text_col, 1.0)
        except Exception:
            pass

    def is_ime_enabled(self):
        return input_manager.is_owned_by(self) and input_manager.is_composing()

    def _register_ime_position_hook(self):
        """订阅 platform_io.Platform_SetImeDataFn; EndFrame 时推送光标/行高。"""
        try:
            plat_io = imgui.get_platform_io()
        except Exception:
            return
        self._ime_data_cb = self._on_imgui_ime_data
        try:
            plat_io.platform_set_ime_data_fn = self._ime_data_cb
        except Exception:
            self._ime_data_cb = None

    def _on_imgui_ime_data(
        self, _viewport: imgui.Viewport | None,
        data: "imgui.PlatformImeData",
    ) -> None:
        """Dear ImGui EndFrame() 调用; WantVisible=false 时不要早退, 清空缓存以防拖窗后陈旧 RECT。"""
        region = bpy.context.region
        if region is None:
            return

        if not self.is_ime_owner() or not bool(data.want_visible):
            return

        try:
            ip = data.input_pos
            x, y = float(ip[0]), float(ip[1])
            line_h = float(data.input_line_height) or 16.0
            self._ime_caret = (x, y, line_h)
            if self.is_3d_mode:
                pos = self._ime_pos_3d_to_region(region, x, y, line_h)
                if pos is None:
                    return
                sx, sy, lh = pos
            else:
                scale = float(self.screen_scale) or 1.0
                sx, sy, lh = x * scale, y * scale, line_h * scale
            rx, ry, rh = int(region.x), int(region.y), int(region.height)
            input_manager.acquire(self)
            input_manager.set_composition_imgui_position(sx, sy, lh, rx, ry, rh)
        except Exception:
            pass

    def _ime_pos_3d_to_region(self, region, x, y, line_h):
        """3D 模式: imgui 画布坐标 -> 世界坐标(经 M) -> region 像素。
        返回 (sx, sy, lh), 语义与 2D 路径一致 (y 向下, 原点在 region 左上);
        画布在视口外(投影失败)时返回 None。
        """
        from bpy_extras.view3d_utils import location_3d_to_region_2d

        rv3d = self.context.region_data
        top = location_3d_to_region_2d(region, rv3d, self.M @ Vector((x, y, 0)))
        bottom = location_3d_to_region_2d(region, rv3d, self.M @ Vector((x, y + line_h, 0)))
        if top is None or bottom is None:
            return None
        sx = float(top.x)
        # location_3d_to_region_2d 的 y 原点在 region 左下(向上), 转为向下
        sy = float(region.height - top.y)
        lh = max(1.0, (top - bottom).length)
        return sx, sy, lh

    def seed_event_state(self, event: "bpy.types.Event") -> None:
        self._event_snapshot_state.seed(event)

    def push_event(self, event: "bpy.types.Event"):
        if event.type == "LEFTMOUSE":
            from ..widgets import CustomWidgets

            if event.value == "PRESS":
                CustomWidgets.set_number_drag_cursor_origin(
                    getattr(bpy.context, "window", None),
                    event.mouse_x,
                    event.mouse_y,
                )
        snapshot = self._event_snapshot_state.capture(event)
        if self._is_pointer_press_event(snapshot):
            self.claim_ime_owner()
        if self._is_pointer_event(snapshot):
            self._pointer_outside = False
        self.event_queue.put(snapshot)

    def holds_pointer_gesture(self) -> bool:
        """Whether a press that started on a Studio surface still owns the pointer."""
        return self._pointer_router.active_owner() is PointerOwner.IMGUI

    def scene_pointer_down(self) -> bool:
        """Whether the left button is down on the scene itself: a press Blender owns, not Studio's surfaces.

        Studio clears Dear ImGui's mouse state for such a press, so ImGui never sees it held."""
        return self._pointer_router.owner_for_button("LEFTMOUSE") is PointerOwner.BLENDER

    def yield_pointer(self, event: "bpy.types.Event") -> None:
        """Give one pointer event to a native region Blender draws above this canvas.

        Studio surfaces below lose their hover; a press keeps its release with
        Blender and ends Studio keyboard input.
        """
        route = self._pointer_router.route_button(event.type, event.value, hit_imgui=False)
        if route is not None and route.reset_imgui_mouse:
            self.reset_pointer_input()
        if route is not None and route.started:
            self.release_keyboard_focus()
        self._pointer_outside = True

    def _native_placement_active(self) -> bool:
        window = self.context.window
        return window is not None and any(
            operator.bl_idname.lower().replace("_ot_", ".", 1) in _NATIVE_PLACEMENT_OPERATORS
            for operator in window.modal_operators
        )

    def process_inputs(self) -> None:
        """
        事件同步
        """
        native_pointer = self._native_placement_active()
        if native_pointer:
            # Placement consumes motion before Studio receives it. A frozen
            # card position would hover any UI that moves underneath it.
            self.reset_pointer_input()
            self._pointer_router.clear()
        while not self.event_queue.empty():
            event = self.event_queue.get()
            if native_pointer and self._is_pointer_event(event):
                continue
            self.poll_event(event)
        if self._pointer_outside or native_pointer:
            # Dear ImGui reads -FLT_MAX as "no mouse": nothing below stays hovered.
            self._pointer_outside = False
            self.io.add_mouse_pos_event(-_FLT_MAX, -_FLT_MAX)

        current_time = time.time()
        delta_time = (current_time - self._gui_time) if self._gui_time else 1.0 / 60.0

        if delta_time <= 0.0:
            delta_time = 1.0 / 1000.0
        self.io.delta_time = delta_time
        self._gui_time = current_time

    def observe_host_activity(self, event: "Event") -> None:
        """Track Blender focus without depending on an active text editor."""
        if event.type == "WINDOW_DEACTIVATE":
            self.host_window_active = False
        elif event.type in {"WINDOW_ACTIVATE", "MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "LEFTMOUSE",
                            "MIDDLEMOUSE", "RIGHTMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"} or is_keyboard_event(event):
            # Blender can resume native input without WINDOW_ACTIVATE.
            self.host_window_active = True

    def poll_event(self, event: "Event"):
        if event.type == "WINDOW_DEACTIVATE":
            from ..widgets import CustomWidgets

            CustomWidgets.cancel_number_drag()
            self._pointer_router.clear()
            self._keyboard_router.clear()
            self._left_pointer_press_alt = False
            if not self._window_switch_resume_id:
                self.io.add_focus_event(False)
        elif event.type == "WINDOW_ACTIVATE":
            self.io.add_focus_event(True)
        # Blender pointer snapshots carry the modifiers that were active at
        # that exact edge. Queue them before the button event so Dear ImGui's
        # click observes Alt/Ctrl/Shift even when several native events are
        # drained into one frame.
        self.poll_key_event(event)
        self.poll_mouse_event(event)
        self.poll_input_event(event)

    def left_pointer_press_alt(self) -> bool:
        """Return Blender's Alt snapshot for the latest native left press."""
        return self._left_pointer_press_alt

    def pointer_pressure(self) -> float:
        """Return the pen pressure of the latest left press or pointer move; a mouse reports 1."""
        return self._pointer_pressure

    def poll_mouse_event(self, event: "bpy.types.Event") -> None:
        is_press = event.value == "PRESS"
        mpos = None
        if event.type in {
            "LEFTMOUSE",
            "RIGHTMOUSE",
            "MIDDLEMOUSE",
            "MOUSEMOVE",
            "INBETWEEN_MOUSEMOVE",
            "WHEELUPMOUSE",
            "WHEELDOWNMOUSE",
            "WHEELLEFTMOUSE",
            "WHEELRIGHTMOUSE",
            "TRACKPADPAN",
        }:
            mpos = self.event_region_mouse_position(event)
        # 鼠标
        if event.type == "LEFTMOUSE":
            if mpos is not None:
                self.update_mouse_pos(mpos)
            if is_press:
                self._left_pointer_press_alt = bool(event.alt)
                self._pointer_pressure = min(1.0, max(0.0, float(event.pressure)))
            self.io.add_mouse_button_event(imgui.MouseButton.LEFT, is_press)
        elif event.type == "RIGHTMOUSE":
            if mpos is not None:
                self.update_mouse_pos(mpos)
            self.io.add_mouse_button_event(imgui.MouseButton.RIGHT, is_press)
        elif event.type == "MIDDLEMOUSE":
            if mpos is not None:
                self.update_mouse_pos(mpos)
            self.io.add_mouse_button_event(imgui.MouseButton.MIDDLE, is_press)
        elif event.type in {
            "WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELLEFTMOUSE",
            "WHEELRIGHTMOUSE", "TRACKPADPAN",
        }:
            # A gesture can arrive without a preceding MOUSEMOVE. Position must
            # be queued first so the hovered child receives this scroll.
            if mpos is not None:
                self.update_mouse_pos(mpos)
            wheel_x, wheel_y = scroll_delta(event, self.screen_scale)
            if wheel_x or wheel_y:
                self.io.add_mouse_wheel_event(wheel_x, wheel_y)
        elif event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            if mpos is not None:
                self.update_mouse_pos(mpos)
            self._pointer_pressure = min(1.0, max(0.0, float(event.pressure)))

    def poll_key_event(self, event: "bpy.types.Event"):
        if self._keyboard_capture_suspended:
            return
        if self.is_ime_enabled():
            self.io.clear_input_keys()
            return
        forward_imgui_key_event(
            self.io,
            self.key_map,
            event,
            mod_ctrl=imgui.Key.MOD_CTRL,
            mod_shift=imgui.Key.MOD_SHIFT,
            mod_alt=imgui.Key.MOD_ALT,
            mod_super=imgui.Key.MOD_SUPER,
        )

    def poll_input_event(self, event: "bpy.types.Event"):
        if self._keyboard_capture_suspended:
            return
        if system() in ("Windows", "Darwin") and self.io.want_text_input:
            if self.ime_buffer.qsize() == 0:
                return
            text = self.ime_buffer.get()
            self.io.add_input_characters_utf8(text)
        elif event.unicode and 0 < (char := ord(event.unicode)) < 0x10000:
            self.io.add_input_character(char)

    def event_region_mouse_position(
        self,
        event: "bpy.types.Event",
    ) -> tuple[float, float] | None:
        """Resolve an event against the region that owns this ImGui app."""
        try:
            region = self.context.region
            return (
                float(event.mouse_x) - float(region.x),
                float(event.mouse_y) - float(region.y),
            )
        except (
            AttributeError,
            ReferenceError,
            RuntimeError,
            TypeError,
            ValueError,
        ):
            try:
                return float(event.mouse_region_x), float(event.mouse_region_y)
            except (AttributeError, TypeError, ValueError):
                return None

    def event_imgui_mouse_position(
        self,
        event: "bpy.types.Event",
    ) -> tuple[float, float] | None:
        """Convert an event to the same coordinates fed into ImGui IO."""
        position = self.event_region_mouse_position(event)
        if position is None:
            return None
        return self.region_to_imgui_position(position)

    def region_to_imgui_position(
        self,
        position: tuple[float, float],
    ) -> tuple[float, float]:
        return self._imgui_mouse_position(float(position[0]), float(position[1]))

    def _imgui_mouse_position(
        self,
        mouse_region_x: float,
        mouse_region_y: float,
    ) -> tuple[float, float]:
        if self.rtype != "WINDOW":
            height = float(self.screen_height)
        else:
            try:
                height = float(self.context.region.height)
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                height = float(self.screen_height)
        return mouse_region_x, height - 1.0 - mouse_region_y

    def update_mouse_pos(self, mpos: tuple[float, float]):
        converted = self.region_to_imgui_position(mpos)
        self.io.add_mouse_pos_event(*converted)

        # 2D 模式 (POST_PIXEL/BACKDROP) 直接使用像素坐标; 3D 模式需继续做射线求交
        if not self.is_3d_mode:
            return
        # 鼠标转换到3D空间
        from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
        from mathutils.geometry import intersect_line_plane

        region = bpy.context.region
        rv3d = bpy.context.region_data

        # 1. 获取鼠标往屏幕内延伸的射线
        origin = region_2d_to_origin_3d(region, rv3d, mpos)
        direction = region_2d_to_vector_3d(region, rv3d, mpos)

        # 2. 获取射线与平面矩阵的交点
        inv_y = Matrix(
            (
                (1, +0, 0, 0),
                (0, -1, 0, 0),
                (0, +0, 1, 0),
                (0, +0, 0, 1),
            )
        )
        m = self.M @ inv_y @ Matrix.Translation(Vector((0, -self.screen_height, 0)))

        # 定义XY平面 (Z=0)
        plane_point = m @ Vector((0, 0, 0))
        plane_normal = (m.to_3x3() @ Vector((0, 0, 1))).normalized()
        intersection = intersect_line_plane(origin, origin + direction, plane_point, plane_normal)
        if intersection:
            intersection = m.inverted() @ intersection
            self.io.add_mouse_pos_event(intersection[0], max(0, self.screen_height - intersection[1]))
        else:
            print("no intersection")

    def calc_objs_center(self):
        objs =  bpy.context.selected_objects

        M = Matrix.Identity(4)
        verts = []
        for o in objs:
            for v in o.bound_box:
                verts.append(o.matrix_world @ Vector(v))
        if verts:
            verts = np.array(verts)
            center = Vector(verts.sum(axis=0) / len(verts))
            M = Matrix.Translation(center)
        return M

    def update_gpu_matrix(self):
        """
        此函数涉及调用 area 和 region_data, 因此XR模式下不能在draw中调用
        会导致ACCESS_VIOLATION
        """
        if self.is_3d_mode:
            # POST_VIEW/PRE_VIEW: 画布平面放在世界空间, 使用视口的视图/投影矩阵
            rv3d = self.context.region_data
            self.V = rv3d.view_matrix
            self.P = rv3d.window_matrix
        else:
            # POST_PIXEL/BACKDROP: 像素正交投影, 不访问 region_data (2D 编辑器没有 rv3d)
            w, h = bpy.context.area.width, bpy.context.area.height
            self.V = Matrix.Identity(4)
            self.P = Matrix(
                (
                    (2 / w, 0, 0, -1),
                    (0, 2 / h, 0, -1),
                    (0, 0, 1, 0),
                    (0, 0, 0, 1),
                )
            )

        M = self.plane_matrix_provider()

        # Y轴反转
        inv_y = Matrix(
            (
                (1, +0, 0, 0),
                (0, -1, 0, 0),
                (0, +0, 1, 0),
                (0, +0, 0, 1),
            )
        )
        # 增量变换
        del_scl = Matrix.Scale(1 / 500, 4)
        del_rot = Matrix.Rotation(radians(90), 4, "X")
        del_trans = Matrix.Translation(Vector((-self.screen_width, self.screen_height, 0)) * 0.5)
        self.M = M @ del_scl @ del_rot @ del_trans @ inv_y

    def blender_to_imgui_pos(self, pos: Vector):
        return self.M.inverted() @ pos


class AppHud(App):
    def __init__(self, *args, **kwargs):
        from ..display_scale import DisplayScaleState

        super().__init__(*args, **kwargs)
        self._screen_scale_cache = self._read_screen_scale()
        self._display_scale_state = DisplayScaleState(self._screen_scale_cache)
        self.update_gpu_matrix()

    @staticmethod
    def _read_screen_scale() -> float:
        from ..display_scale import resolve_display_scale

        return resolve_display_scale(bpy.context.preferences, get_pref())

    @property
    def screen_scale(self):
        cached = getattr(self, "_screen_scale_cache", None)
        return cached if cached is not None else self._read_screen_scale()

    def _refresh_frame_metrics(self) -> None:
        from ..display_scale import DisplayScaleState

        state = getattr(self, "_display_scale_state", None)
        if state is None:
            state = self._display_scale_state = DisplayScaleState(self.screen_scale)
        old_scale = self.screen_scale
        old_height = self.screen_height
        mouse = tuple(self.io.mouse_pos)
        # IO belongs to this App's context; do not query the global ImGui
        # context here, before ensure_ctx() has switched to this viewport.
        router = getattr(self, "_pointer_router", None)
        active_owner = getattr(router, "active_owner", lambda: None)()
        drag = getattr(self, "asset_drag", None)
        # A queued press already owns its gesture before NewFrame updates IO.
        # External drops also retain a frozen destination after button release.
        interacting = (bool(self.io.want_text_input) or any(self.io.mouse_down)
                       or active_owner is not None or getattr(drag, "payload", None) is not None)
        changed = state.update(self._read_screen_scale(), interacting=interacting)
        self._screen_scale_cache = state.value
        # NewFrame and queued input must see the new logical viewport in this
        # same frame, including the first draw and a native window resize.
        self.update_gpu_matrix()
        if (changed or self.screen_height != old_height) and not self.is_3d_mode:
            if all(abs(value) < 1e8 for value in mouse):
                pixel_position = (mouse[0] * old_scale, (old_height - mouse[1]) * old_scale)
                self.io.add_mouse_pos_event(*self.region_to_imgui_position(pixel_position))
            self.backend.invalidate_geometry_cache()

    def _draw_prepare(self):
        # Hud metrics/matrices were prepared before NewFrame and event input.
        pass

    def region_to_imgui_position(
        self,
        position: tuple[float, float],
    ) -> tuple[float, float]:
        # HDPI 仿射映射仅对 2D 像素模式成立; 3D 模式走基类坐标转换
        if self.is_3d_mode:
            return super().region_to_imgui_position(position)
        # POST_PIXEL uses a fixed scale + Y flip. Avoid allocating and
        # inverting a Matrix for every high-frequency pointer hit-test.
        scale = max(float(self.screen_scale), 1e-6)
        return (
            float(position[0]) / scale,
            float(self.screen_height) - float(position[1]) / scale,
        )

    def update_gpu_matrix(self):
        """
        此函数涉及调用 area 和 region_data, 因此XR模式下不能在draw中调用
        会导致ACCESS_VIOLATION
        """
        if self.is_3d_mode:
            super().update_gpu_matrix()
            return
        region = bpy.context.region
        w, h = region.width, region.height
        self.screen_width = w / self.screen_scale
        self.screen_height = h / self.screen_scale
        # Preserve fractional DPI: rounding this to an integer gives the font
        # rasterizer a different pixel density from geometry and pointer input.
        self.io.display_framebuffer_scale = self.screen_scale, self.screen_scale

        self.P = Matrix(
            (
                (2 / w, 0, 0, -1),
                (0, 2 / h, 0, -1),
                (0, 0, 1, 0),
                (0, 0, 0, 1),
            )
        )
        self.V = Matrix.Identity(4)
        self.M = Matrix(
            (
                (1 * self.screen_scale, 0, 0, 0),
                (0, -1 * self.screen_scale, 0, h),
                (0, 0, 1, 0),
                (0, 0, 0, 1),
            )
        )
