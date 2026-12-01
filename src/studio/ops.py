from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING, Callable
from uuid import uuid4

import bpy
from bpy_extras.io_utils import ImportHelper, ExportHelper

from ..i18n import OPS_TCTX, _T
from .component.demo_actions import BAS_OT_demo_step
from ..logger import logger
from ..utils.ime_event import is_ime_event
from .gui.host_context import capture_studio_host
from .gui.preview_performance import TimerPacing
from .gui.widgets import CustomWidgets

if TYPE_CHECKING:
    from .panels.app import AIStudio


_ACTION_ZONE_EVENT_TYPES = frozenset(
    {
        "ACTIONZONE_AREA",
        "ACTIONZONE_REGION",
        "ACTIONZONE_REGION_QUAD",
        "ACTIONZONE_FULLSCREEN",
    }
)

_POINTER_MOTION_EVENT_TYPES = frozenset({"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"})
_REGION_VISIBILITY_PROPERTIES = {
    "TOOLS": "show_region_toolbar",
    "UI": "show_region_ui",
    "HEADER": "show_region_header",
}

_AI_STUDIO_TOGGLE_KEY = "ACCENT_GRAVE"
# Kept as a source-compatible alias for older test/integration helpers.  The
# shortcut now controls the complete AI Studio surface, not its settings.
_SETTINGS_TOGGLE_KEY = _AI_STUDIO_TOGGLE_KEY


def is_ai_studio_toggle_event(event) -> bool:
    """Return whether an event is the physical Alt+~ shortcut."""
    return bool(
        getattr(event, "type", None) == _AI_STUDIO_TOGGLE_KEY
        and getattr(event, "value", None) == "PRESS"
        and getattr(event, "alt", False)
        # Blender's ACCENT_GRAVE is the physical key users refer to as ``~``
        # in the shortcut label; do not require Shift so it works across
        # keyboard layouts.
        and not getattr(event, "shift", False)
        and not getattr(event, "ctrl", False)
        and not getattr(event, "oskey", False)
    )


def is_settings_toggle_event(event) -> bool:
    """Compatibility alias for integrations using the old helper name."""
    return is_ai_studio_toggle_event(event)


def toggle_settings_panel(context) -> bool:
    """Toggle the Studio settings surface belonging to the active 3D View."""
    from .panels.app import AIStudio

    area = getattr(context, "area", None)
    if area is None or getattr(area, "type", None) != "VIEW_3D":
        return False

    try:
        area_key = area.as_pointer()
    except (AttributeError, ReferenceError, TypeError, ValueError):
        area_key = id(area)
    app = AIStudio.CACHED_APP.get(area_key)
    if app is None:
        app = AIStudio.get_instance()
    if app is None or app.is_closed():
        return False
    settings_panel = getattr(app, "settings_panel", None)
    if settings_panel is None:
        return False
    settings_panel.toggle_unified()
    try:
        area.tag_redraw()
    except (AttributeError, ReferenceError, RuntimeError):
        pass
    return True


@dataclass
class _RegionToggleGesture:
    region_type: str
    rect: tuple[float, float, float, float]
    window_key: int
    area_key: int
    space_key: int
    start_x: float
    start_y: float
    drag_threshold: float
    dragged: bool = False


class _RegionEventProxy:
    """Expose one Blender event in the resolved host Region coordinates."""

    __slots__ = ("_event", "mouse_region_x", "mouse_region_y")

    def __init__(self, event, region):
        self._event = event
        self.mouse_region_x = float(event.mouse_x) - float(region.x)
        self.mouse_region_y = float(event.mouse_y) - float(region.y)

    def __getattr__(self, name):
        return getattr(self._event, name)


def check_is_ime_event(event: bpy.types.Event) -> bool:
    """Blender未将其内部输入法事件代码包含在公开的RNA枚举中, 避免控制台一直报错。"""
    return is_ime_event(event)


# Set once this module unregisters; a reload builds a fresh module with False.
_ADDON_UNLOADED = False


def _keep_modal_alive(
    modal: Callable[["AIStudioEntry", bpy.types.Context, bpy.types.Event], set[str]],
) -> Callable[["AIStudioEntry", bpy.types.Context, bpy.types.Event], set[str]]:
    """Keep the resident Studio modal registered when one event fails.

    Blender silently drops a modal handler whose ``modal`` raises, without
    calling ``cancel``: Studio would keep drawing but never receive input
    again. Each distinct failure is logged once and the event passes through.
    Blender validates ``modal``'s positional argument count, so the wrapper
    keeps the explicit signature.
    """

    def guarded(self: "AIStudioEntry", context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if _ADDON_UNLOADED:
            # A modal can outlive the disable (e.g. a host missing from
            # ``entry_pool``). Its RNA types and preferences are gone, so it
            # must end without reading any add-on state.
            try:
                self._remove_timer(context)
            except Exception:
                pass
            return {"FINISHED"}
        try:
            return modal(self, context, event)
        except Exception as exc:
            signature = f"{type(exc).__name__}: {exc}"
            if signature != self.__dict__.get("_last_modal_error"):
                self._last_modal_error = signature
                logger.exception("Studio modal event handling failed")
            return {"PASS_THROUGH"}

    guarded.__name__ = modal.__name__
    guarded.__doc__ = modal.__doc__
    return guarded


class AIStudioEntry(bpy.types.Operator):
    bl_idname = "bas.open_ai_studio"
    bl_description = "Open InfHeartOS"
    bl_translation_context = OPS_TCTX
    bl_label = "InfHeartOS Entry"
    entry_pool: dict = {}

    def _remove_timer(self, context) -> None:
        timer = getattr(self, "_timer", None)
        if timer is not None:
            try:
                context.window_manager.event_timer_remove(timer)
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                # Blender may tear down the WindowManager before an operator
                # receives its final cancel callback.
                pass
            self._timer = None

    def _replace_timer(self, context: bpy.types.Context, interval: float) -> None:
        """Run the TIMER at ``interval``; if Blender refuses the new one, the current one keeps running."""
        if context.window is None:
            return
        try:
            timer = context.window_manager.event_timer_add(interval, window=context.window)
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            return
        self._remove_timer(context)
        self._timer, self._timer_interval = timer, interval

    def _remove_pool_entry(self) -> None:
        """Remove this entry without evicting a newer operator for the Area."""
        origin_key = getattr(self, "_origin_area_key", 0)
        app = getattr(self, "app", None)
        if origin_key and self.entry_pool.get(origin_key) is app:
            self.entry_pool.pop(origin_key, None)

    @staticmethod
    def _toggle_app_interface(app: "AIStudio | None") -> None:
        """Toggle all Studio UI while keeping the owning viewport session alive."""
        if app is None:
            return
        is_closed = getattr(app, "is_closed", None)
        try:
            if callable(is_closed) and bool(is_closed()):
                return
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            return
        toggle_interface = getattr(app, "toggle_interface", None)
        try:
            if callable(toggle_interface):
                toggle_interface()
                return
            request_close = getattr(app, "request_close", None)
            if callable(request_close):
                request_close(detach_handler=True)
                return
            shutdown = getattr(app, "shutdown", None)
            if callable(shutdown):
                shutdown()
        except Exception:
            logger.exception("Studio interface toggle failed")

    @classmethod
    def interface_is_visible(cls, context: bpy.types.Context) -> bool:
        app = cls.entry_pool.get(cls._rna_pointer(context.area))
        if app is not None and not app.is_closed():
            return app.interface_visible
        return any(
            not candidate.is_closed() and candidate.interface_visible
            and candidate.is_owned_context(context)
            for candidate in cls.entry_pool.values()
        )

    @classmethod
    def description(cls, context: bpy.types.Context, properties: bpy.types.OperatorProperties) -> str:
        if cls.interface_is_visible(context):
            return _T("Close InfHeartOS", OPS_TCTX)
        return _T("Open InfHeartOS", OPS_TCTX)

    def _release_area_bound_input(self, *, window_switch: bool = False) -> None:
        """Discard input state which cannot survive an Area/Screen replacement."""
        self._region_toggle_gesture = None
        CustomWidgets.cancel_number_drag()
        app = getattr(self, "app", None)
        if app is None:
            return
        cards = getattr(app, "action_cards", None)
        if cards is not None:
            cards.cancel_drag()
        local_references = getattr(app, "local_references", None)
        if local_references is not None:
            local_references.cancel_pointer_gesture()
        pause_keyboard = getattr(app, "pause_keyboard_for_window_switch", None)
        release_keyboard_focus = getattr(app, "release_keyboard_focus", None)
        if window_switch and callable(pause_keyboard):
            # Alt+Tab keeps the typing editor active so returning resumes it.
            pause_keyboard()
        elif callable(release_keyboard_focus):
            release_keyboard_focus()
        reset_pointer_input = getattr(app, "reset_pointer_input", None)
        if callable(reset_pointer_input):
            reset_pointer_input()

    def _host_window_is_live(self, context) -> bool:
        """Whether Blender still owns the Window that started this operator."""
        host_key = getattr(self, "_host_window_key", 0)
        # The modal normally runs in its owner Window. Pointer validation is
        # enough on this hot path; enumerate all windows only after context
        # has actually moved to another Window or lost its Window binding.
        if host_key and self._rna_pointer(getattr(context, "window", None)) == host_key:
            return True
        windows = getattr(getattr(context, "window_manager", None), "windows", None)
        if windows is None:
            # Lightweight test doubles and hot-reload bridges may not expose
            # the global window collection; the normal owner checks still run.
            return True
        try:
            return any(self._rna_pointer(window) == host_key for window in windows)
        except (ReferenceError, RuntimeError, TypeError):
            return False

    @staticmethod
    def _event_in_region(event, region) -> bool:
        try:
            x = float(event.mouse_x)
            y = float(event.mouse_y)
            return bool(
                float(region.x) <= x < float(region.x + region.width)
                and float(region.y) <= y < float(region.y + region.height)
            )
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            return False

    @staticmethod
    def _event_for_region(event, region):
        try:
            context_matches = (
                float(event.mouse_region_x) == float(event.mouse_x) - float(region.x)
                and float(event.mouse_region_y) == float(event.mouse_y) - float(region.y)
            )
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            context_matches = False
        return event if context_matches else _RegionEventProxy(event, region)

    def _event_in_sampling_canvas(
        self,
        context: "bpy.types.Context",
        event: "bpy.types.Event",
        region: "bpy.types.Region",
    ) -> bool:
        """Resolve the exposed canvas, including overlapping native regions."""
        if not self._event_in_region(event, region):
            return False
        resolution = getattr(self.app, "_host_resolution", None)
        area = getattr(resolution, "area", None)
        if area is None:
            area = getattr(self, "_current_area", getattr(self, "area", None))
        if area is None:
            return False
        try:
            regions = list(area.regions)
            # Temporary native popovers are not necessarily in Area.regions.
            current = context.region
            if current is not None and current.type != "WINDOW":
                regions.append(current)
            for candidate in regions:
                if candidate.type == "WINDOW" or candidate.width <= 1 or candidate.height <= 1:
                    continue
                if self._event_in_region(event, candidate):
                    return False
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            # Never sample against an unresolved/removed native region.
            return False
        return True

    def _cancel_local_reference_outside_host(self, event, region) -> bool:
        """Modal context can stay in View3D after the pointer left its region."""
        app = self.app
        sampler = getattr(app, "local_references", None)
        if (sampler is None or not sampler.owns_pointer_gesture or region is None
                or not app._is_pointer_event(event) or self._event_in_region(event, region)):
            return False
        sampler.cancel_pointer_gesture()
        # The boundary router retains the sampler's matching release. Clear
        # the ImGui press immediately so no canceled drag survives a redraw.
        app.reset_pointer_input()
        return True

    def _route_local_reference_boundary(
        self,
        context: "bpy.types.Context",
        event: "bpy.types.Event",
        region: "bpy.types.Region | None",
        *,
        owns_context: bool,
    ) -> set[str] | None:
        """Keep native controls and canceled sampler releases with their owner."""
        app = self.app
        sampler = getattr(app, "local_references", None)
        if sampler is None or not app._is_pointer_event(event):
            return None
        if event.type == "MIDDLEMOUSE" and event.value == "RELEASE":
            # Native navigation can finish over another region before the
            # sampler sees the release through handle_viewport_event().
            sampler.end_navigation()
        button = event.type in {"LEFTMOUSE", "RIGHTMOUSE", "MIDDLEMOUSE", "BUTTON4MOUSE", "BUTTON5MOUSE"}
        if button and event.value == "PRESS":
            # A new physical press recovers from a release lost on deactivation.
            self._local_reference_native_button = None
            if event.type == "LEFTMOUSE" and sampler.owns_scene_release:
                sampler.clear_scene_release()
                sampler.cancel_pointer_gesture()
                app.reset_pointer_input()

        native_button = getattr(self, "_local_reference_native_button", None)
        if native_button is not None:
            if event.type == native_button and event.value == "RELEASE":
                self._local_reference_native_button = None
                sampler.clear_sampling_cursor()
                return {"PASS_THROUGH"}
            if event.type in _POINTER_MOTION_EVENT_TYPES:
                sampler.clear_sampling_cursor()
                return {"PASS_THROUGH"}

        if not (sampler.scene_picking or sampler.owns_pointer_gesture or sampler.owns_scene_release):
            return None
        in_canvas = bool(owns_context and region is not None
                         and self._event_in_sampling_canvas(context, event, region))
        if not in_canvas:
            sampler.clear_sampling_cursor()
        if not in_canvas and sampler.owns_pointer_gesture:
            if not self._cancel_local_reference_outside_host(event, region):
                sampler.cancel_pointer_gesture()
                app.reset_pointer_input()
        if (event.type == "LEFTMOUSE" and event.value == "RELEASE"
                and sampler.owns_scene_release and not sampler.owns_pointer_gesture):
            # Blender never received this press. Its release must not operate
            # a header button, select an object, or reach another editor.
            sampler.clear_scene_release()
            app.reset_pointer_input()
            return {"RUNNING_MODAL"}
        if not sampler.scene_picking or in_canvas:
            return None
        if button and event.value == "PRESS":
            self._local_reference_native_button = event.type
            app.release_keyboard_focus()
        return {"PASS_THROUGH"}

    def _sync_host_context(self, context, event=None) -> bool:
        """Refresh the app's dynamic host and report whether this event is ours.

        ``screen_full_area`` replaces the old Area with one on a temporary
        Screen.  The Studio owns that replacement, but must never claim an
        unrelated editor or another Blender Window.
        """
        app = getattr(self, "app", None)
        if app is None or app.is_closed():
            return False
        window = getattr(context, "window", None)
        host_window_key = getattr(self, "_host_window_key", 0)
        if host_window_key and self._rna_pointer(window) != host_window_key:
            return False

        refresh_host_context = getattr(app, "refresh_host_context", None)
        if callable(refresh_host_context):
            try:
                owned = bool(refresh_host_context(context))
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                owned = False
        else:
            # Kept only while an older AIStudio implementation is loaded
            # during add-on reload; the fullscreen-capable implementation
            # supplies is_owned_context().
            owned = getattr(context, "area", None) == getattr(self, "area", None)

        if not owned:
            if getattr(self, "_context_owned", False):
                self._release_area_bound_input()
            self._context_owned = False
            return False

        resolution = getattr(app, "_host_resolution", None)
        current_area = getattr(resolution, "area", None)
        current_region = getattr(resolution, "region", None)
        if current_area is None or current_region is None:
            self._context_owned = False
            return False

        # Blender can keep a resident modal alive across screen_full_area() but
        # deliver its events with context.area/context.region unset.  The
        # fullscreen Screen has one verified Studio host, so it remains safe to
        # own those events.  On a normal multi-editor Screen, only pointer
        # events actually inside this app's WINDOW region may use the fallback.
        if getattr(context, "area", None) is None and not resolution.fullscreen:
            if event is None or not app._is_pointer_event(event):
                keyboard_owned = bool(event is not None and app.owns_keyboard_event(event))
                if getattr(event, "type", None) != "TIMER" and not keyboard_owned:
                    self._context_owned = False
                    return False
            elif not self._event_in_region(event, current_region):
                self._context_owned = False
                return False

        current_key = self._rna_pointer(current_area)
        previous_key = getattr(self, "_current_area_key", 0)
        if previous_key and current_key != previous_key:
            self._release_area_bound_input()
        self._current_area = current_area
        self._current_area_key = current_key
        self._context_owned = True
        return True

    @staticmethod
    def _has_pointer_modifiers(event) -> bool:
        if any(
            bool(getattr(event, name, False))
            for name in ("shift", "ctrl", "alt", "oskey")
        ):
            return True
        return getattr(event, "key_modifier", "NONE") not in {None, 0, "", "NONE"}

    @staticmethod
    def _rna_pointer(value) -> int:
        if value is None:
            return 0
        try:
            return int(value.as_pointer())
        except AttributeError:
            # Pure-Python test doubles have no RNA identity.  Blender RNA
            # failures must not be replaced with a long-lived Python address.
            return id(value)
        except (ReferenceError, RuntimeError, TypeError, ValueError):
            return 0

    @staticmethod
    def _drag_threshold(context, event) -> float:
        preferences = getattr(context, "preferences", None)
        inputs = getattr(preferences, "inputs", None)
        system = getattr(preferences, "system", None)
        threshold_name = (
            "drag_threshold_tablet"
            if bool(getattr(event, "is_tablet", False))
            else "drag_threshold_mouse"
        )
        try:
            threshold = float(getattr(inputs, threshold_name, 3.0))
        except (TypeError, ValueError):
            threshold = 3.0
        try:
            ui_scale = float(getattr(system, "ui_scale", 1.0))
        except (TypeError, ValueError):
            ui_scale = 1.0
        return max(1.0, threshold * max(ui_scale, 0.01))

    def _begin_region_toggle_gesture(self, context, event, target) -> None:
        region_type, rect = target
        area = getattr(self, "_current_area", getattr(self, "area", None))
        spaces = getattr(area, "spaces", None)
        space = getattr(spaces, "active", None)
        self._region_toggle_gesture = _RegionToggleGesture(
            region_type=region_type,
            rect=rect,
            window_key=self._rna_pointer(getattr(context, "window", None)),
            area_key=self._rna_pointer(area),
            space_key=self._rna_pointer(space),
            start_x=float(event.mouse_x),
            start_y=float(event.mouse_y),
            drag_threshold=self._drag_threshold(context, event),
        )

    def _expand_hidden_region(
        self,
        region_type: str,
        area_key: int,
        space_key: int,
    ) -> bool:
        property_name = _REGION_VISIBILITY_PROPERTIES.get(region_type)
        area = getattr(self, "_current_area", getattr(self, "area", None))
        if property_name is None or area is None:
            return False
        try:
            if area.as_pointer() != area_key:
                return False
            spaces = getattr(area, "spaces", None)
            space = getattr(spaces, "active", None)
            if (
                space is None
                or self._rna_pointer(space) != space_key
                or not hasattr(space, property_name)
            ):
                return False
            if not bool(getattr(space, property_name)):
                setattr(space, property_name, True)
                from .gui.viewport_regions import invalidate_hidden_region_toggle_cache

                invalidate_hidden_region_toggle_cache(area)
            area.tag_redraw()
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            return False
        return True

    def _handle_region_toggle_gesture(self, context, event):
        gesture = getattr(self, "_region_toggle_gesture", None)
        if gesture is None:
            return None

        if event.type == "WINDOW_DEACTIVATE":
            self._region_toggle_gesture = None
            return None

        if event.type == "TIMER":
            return None

        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            # Recover from a release lost before Blender delivered a focus
            # transition; the current press may start a fresh gesture below.
            self._region_toggle_gesture = None
            return None

        if event.type in _POINTER_MOTION_EVENT_TYPES:
            dx = float(event.mouse_x) - gesture.start_x
            dy = float(event.mouse_y) - gesture.start_y
            if abs(dx) + abs(dy) > gesture.drag_threshold:
                gesture.dragged = True
            return {"RUNNING_MODAL"}

        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._region_toggle_gesture = None
            return {"RUNNING_MODAL"}

        if event.type != "LEFTMOUSE" or event.value != "RELEASE":
            return {"RUNNING_MODAL"}

        self._region_toggle_gesture = None
        release_x = float(event.mouse_x)
        release_y = float(event.mouse_y)
        dx = release_x - gesture.start_x
        dy = release_y - gesture.start_y
        dragged = gesture.dragged or abs(dx) + abs(dy) > gesture.drag_threshold
        x1, y1, x2, y2 = gesture.rect
        inside_pressed_tab = x1 <= release_x <= x2 and y1 <= release_y <= y2
        area = getattr(context, "area", None)
        window = getattr(context, "window", None)
        spaces = getattr(area, "spaces", None)
        space = getattr(spaces, "active", None)
        same_owner = (
            self._rna_pointer(window) == gesture.window_key
            and self._rna_pointer(area) == gesture.area_key
            and self._rna_pointer(space) == gesture.space_key
        )
        target = self.app.native_region_toggle_target(context, event) if same_owner else None
        same_target = target is not None and target[0] == gesture.region_type
        if not dragged and inside_pressed_tab and same_target:
            self._expand_hidden_region(
                gesture.region_type,
                gesture.area_key,
                gesture.space_key,
            )
        return {"RUNNING_MODAL"}

    def invoke(self, context, event):
        from .studio import AIStudio

        origin_key = self._rna_pointer(getattr(context, "area", None))
        pooled = self.entry_pool.get(origin_key) if origin_key else None
        if pooled is not None:
            self._toggle_app_interface(pooled)
            return {"FINISHED"}
        # A fullscreen Area has a different pointer, while the resident modal
        # remains indexed by its normal-screen origin.  Do not create a second
        # app during the short interval between shutdown and that modal's next
        # cleanup event.
        for pooled_app in tuple(self.entry_pool.values()):
            owns_context = getattr(pooled_app, "is_owned_context", None)
            try:
                owned = callable(owns_context) and bool(owns_context(context))
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                owned = False
            if owned:
                self._toggle_app_interface(pooled_app)
                return {"FINISHED"}
        resolve_for_context = getattr(AIStudio, "resolve_for_context", None)
        if callable(resolve_for_context):
            try:
                existing = resolve_for_context(context)
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                existing = None
            if existing is not None:
                self._toggle_app_interface(existing)
                return {"FINISHED"}

        host = capture_studio_host(context)
        if host is None:
            message = "InfHeartOS could not resolve the active View3D host"
            logger.error(message)
            self.report({"ERROR"}, message)
            return {"CANCELLED"}

        self.area = context.area
        self._origin_area_key = self._rna_pointer(self.area)
        self._current_area = self.area
        self._current_area_key = self._origin_area_key
        self._host_window_key = self._rna_pointer(getattr(context, "window", None))
        self._context_owned = True
        self.app = AIStudio(host=host)
        self._origin_area_key = self.app._origin_area_key
        self._region_toggle_gesture = None
        self.app.seed_event_state(event)
        self.app.draw_call_add(self.app.handler_draw)
        self.entry_pool[self._origin_area_key] = self.app

        self._timer_interval = TimerPacing.BASE
        self._timer = context.window_manager.event_timer_add(self._timer_interval, window=context.window)
        context.window_manager.modal_handler_add(self)

        return {"RUNNING_MODAL"}

    @_keep_modal_alive
    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        app = getattr(self, "app", None)
        if app is None:
            self._remove_timer(context)
            self._remove_pool_entry()
            return {"FINISHED"}
        host_window_is_live = getattr(self, "_host_window_is_live", None)
        if callable(host_window_is_live) and not host_window_is_live(context):
            release_area_bound_input = getattr(self, "_release_area_bound_input", None)
            if callable(release_area_bound_input):
                release_area_bound_input()
            app.shutdown()
            self._remove_timer(context)
            self._remove_pool_entry()
            return {"FINISHED"}
        # Hide teardown frees GPU textures and media; never run it inside the
        # draw callback where the exit transition completes.
        finish_pending_hide = getattr(app, "finish_pending_interface_hide", None)
        if callable(finish_pending_hide):
            try:
                finish_pending_hide()
            except Exception:
                logger.exception("Deferred Studio interface hide failed")
        if check_is_ime_event(event):
            # These internal codes have no public Event.type RNA identifier.
            # Filter before host/selection/pointer helpers read that property;
            # catching a Python exception later cannot suppress RNA warnings.
            if app.should_exit():
                app.shutdown()
            if app.is_closed():
                self._region_toggle_gesture = None
                self._remove_pool_entry()
                self._remove_timer(context)
                return {"FINISHED"}
            sync_host_context = getattr(self, "_sync_host_context", None)
            owns_context = (
                sync_host_context(context, None)
                if callable(sync_host_context)
                else getattr(context, "area", None) == getattr(self, "area", None)
            )
            if owns_context and app.__dict__.get("interface_visible", True):
                app.poll_ime_early()
            return {"PASS_THROUGH"}
        if event.type == "TIMER":
            # A moving preview renders on fast TIMERs; between full passes they only run its next frame.
            interval, full = app.timer_pacing.tick(monotonic())
            if interval != self._timer_interval:
                self._replace_timer(context, interval)
            if not full and not (app.should_exit() or app.is_closed()):
                app.run_frame_actions(app.context or context)
                return {"PASS_THROUGH"}
        # Observe before area guards: deactivation can arrive without a Region,
        # and refocusing another Blender editor still resumes this host window.
        observe_host_activity = getattr(app, "observe_host_activity", None)
        if callable(observe_host_activity):
            observe_host_activity(event)
        if event.type == "WINDOW_DEACTIVATE":
            release_area_bound_input = getattr(self, "_release_area_bound_input", None)
            if callable(release_area_bound_input):
                release_area_bound_input(window_switch=True)
            else:
                CustomWidgets.cancel_number_drag()
                release_keyboard_focus = getattr(app, "release_keyboard_focus", None)
                if callable(release_keyboard_focus):
                    release_keyboard_focus()
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            # This must precede the area guard: a hidden numeric scrub can end
            # after the pointer has crossed into another Blender editor.
            CustomWidgets.release_number_drag_cursor(
                getattr(context, "window", None),
                event.mouse_prev_press_x,
                event.mouse_prev_press_y,
            )
        sync_host_context = getattr(self, "_sync_host_context", None)
        if callable(sync_host_context):
            owns_context = sync_host_context(context, event)
        else:
            owns_context = getattr(context, "area", None) == getattr(self, "area", None)
            if not owns_context and app._is_pointer_press_event(event):
                release_keyboard_focus = getattr(app, "release_keyboard_focus", None)
                if callable(release_keyboard_focus):
                    release_keyboard_focus()
        if app.should_exit():
            app.shutdown()
        if app.is_closed():
            self._region_toggle_gesture = None
            self._remove_pool_entry()
            self._remove_timer(context)
            return {"FINISHED"}
        interface_visible = app.__dict__.get("interface_visible", True)
        if event.type == "TIMER" and interface_visible:
            tick_ime_preedit = getattr(app, "tick_ime_preedit", None)
            if callable(tick_ime_preedit):
                tick_ime_preedit()
            tick_window_switch_resume = getattr(app, "tick_window_switch_resume", None)
            if callable(tick_window_switch_resume):
                tick_window_switch_resume()
            training = app.__dict__.get("training_center")
            if training is not None:
                try:
                    if context.window == app.context.window:
                        training.tick_editor_transition()
                except (ReferenceError, RuntimeError) as error:
                    training.record_error(str(error))
        if "_host_resolution" in app.__dict__ and app._host_resolution is None:
            # Host discovery has invalidated the Area/Region bindings. Keep
            # the resident session available for workspace/fullscreen return,
            # but do not run callbacks against a deleted or hidden host.
            return {"PASS_THROUGH"}
        selection_tools = getattr(app, "selection_tools", None)
        if selection_tools is not None and interface_visible:
            selection_tools.observe_event(event)
        scene_focus = getattr(app, "scene_focus", None)
        if scene_focus is not None and getattr(event, "type", None) == "WINDOW_DEACTIVATE":
            scene_focus.cancel()
        if getattr(event, "type", None) == "TIMER":
            # Each service is isolated: an exception escaping ``modal`` makes
            # Blender drop this handler, leaving a Studio that draws but never
            # receives input again.
            host_context = getattr(app, "context", None) or context
            services: list[tuple[str, Callable[[], None]]] = []
            for name in ("inbox_window", "feedback_window", "announcements_window", "update_window"):
                window = app.__dict__.get(name)
                if window is not None:
                    services.append((name, window.tick))
            drain = getattr(app, "drain_scheduled_actions", None)
            if callable(drain):
                # A window-level modal can receive TIMER events while
                # ``context.area`` points at another editor.  Scheduled Studio
                # work still belongs to the resolved View3D host (model/group
                # thumbnails in particular need its RegionView3D).
                services.append(("scheduled_actions", lambda: drain(host_context)))
            spaces = getattr(app, "spaces", None)
            if spaces is not None:
                services.append(("spaces", spaces.tick))
            if selection_tools is not None and interface_visible:
                services.append(("selection_tools", selection_tools.tick))
            if scene_focus is not None and interface_visible:
                services.append(("scene_focus", lambda: scene_focus.tick(host_context)))
            services.append(("asset_focus", lambda: app.asset_focus.tick(app.context)))
            services.append(("focus_discovery", lambda: app.focus_discovery.tick(app.context)))
            placeholders = app.__dict__.get("generation_placeholders")
            if placeholders is not None:
                # Follow generating tasks and land finished results where their placeholders stand.
                services.append(("generation_placeholders", placeholders.tick))
            cards = getattr(app, "action_cards", None)
            if cards is not None:
                services.append(("action_cards", cards.poll))
            if not interface_visible:
                services.append(("hidden_interface", app.tick_hidden_interface))
            for label, tick in services:
                try:
                    tick()
                except Exception:
                    logger.exception("Studio timer service failed: %s", label)
        if not interface_visible:
            self._region_toggle_gesture = None
            # The regular Blender keymap reopens the resident interface. All
            # other input, including IME and drops, belongs to Blender here.
            return {"PASS_THROUGH"}
        resolution = getattr(app, "_host_resolution", None)
        current_region = getattr(resolution, "region", None)
        sampler_route = self._route_local_reference_boundary(
            context, event, current_region, owns_context=owns_context,
        )
        if sampler_route is not None:
            return sampler_route
        if not owns_context:
            # A release in another Blender editor must not leave a sampler
            # press armed for the next unrelated click in the viewport.
            local_references = getattr(app, "local_references", None)
            if local_references is not None and event.type != "TIMER":
                local_references.cancel_pointer_gesture()
            return {"PASS_THROUGH"}
        event_context = getattr(app, "context", context)
        if current_region is not None:
            event = self._event_for_region(event, current_region)
            try:
                current_region.tag_redraw()
            except (AttributeError, ReferenceError, RuntimeError):
                release_area_bound_input = getattr(self, "_release_area_bound_input", None)
                if callable(release_area_bound_input):
                    release_area_bound_input()
                return {"PASS_THROUGH"}
        # During add-on reload a compatible App implementation can still own
        # this context without exposing the newer HostResolution yet. Keep its
        # event pipeline alive, but never fall back to redrawing the whole Area.

        if event.type in {"", "DROP"}:
            # Native OS drops reach modal handlers before Blender's FileHandler
            # dispatch. EVT_DROP is absent from Event.type's RNA enum in current
            # Blender, so Python exposes it as "". Unknown internal events must
            # never be consumed by an ImGui surface or a region-toggle gesture.
            app.poll_ime_early()
            if event.type == "DROP" or event.value == "RELEASE":
                # A native importer chooser invokes our operator later using
                # the menu-click event. Keep the original window-space drop
                # point, with its host identity, until that operator consumes it.
                app._native_asset_drop_anchor = (
                    self._rna_pointer(getattr(context, "window", None)),
                    self._rna_pointer(getattr(resolution, "area", context.area)),
                    (int(event.mouse_x), int(event.mouse_y)),
                    monotonic(),
                    bool(getattr(event, "shift", False)),
                    bool(getattr(event, "alt", False)),
                )
            return {"PASS_THROUGH"}

        gesture_result = self._handle_region_toggle_gesture(event_context, event)
        if gesture_result is not None:
            return gesture_result

        # The active AI Studio modal consumes most keyboard events before
        # Blender's regular keymap dispatch. Handle the same shortcut here so
        # Alt+~ closes the interface even when an inner control has focus.
        # Opening is handled by the registered entry operator.
        if (is_ai_studio_toggle_event(event)
                and not bool(getattr(getattr(app, "customization_wizard", None), "visible", False))):
            try:
                app.toggle_interface()
            except Exception:
                logger.exception("Studio interface toggle failed")
            return {"RUNNING_MODAL"}
        # 在 modal 中拉取 IME 结果（不依赖 draw 刷新）
        app.poll_ime_early()

        # Editing owns keys before scene sampling and overlay Escape handlers.
        # Keep key-up with the same owner even if Enter/Escape ended editing.
        local_references = getattr(app, "local_references", None)
        if (local_references is not None and local_references.owns_pointer_gesture
                and event.type == "ESC" and event.value == "PRESS"):
            local_references.cancel_pointer_gesture()
            app.push_event(event)
            return {"RUNNING_MODAL"}
        if app.route_text_keyboard_event(event):
            app.push_event(event)
            return {"RUNNING_MODAL"}

        if (event.value == "PRESS" and event.type in {"G", "R", "S", "TAB", "X", "DEL"}
                and local_references is not None and local_references.scene_picking
                and not local_references.owns_pointer_gesture
                and not app.owns_text_keyboard()
                and not app.overlay_manager.native_popup_active
                and current_region is not None
                and self._event_in_sampling_canvas(context, event, current_region)):
            # Hand off before Blender starts a transform/mode/delete operator;
            # its confirming click must not become the next sample. Text and
            # popup key ownership was resolved above. Shading and navigation
            # shortcuts keep continuous sampling armed.
            local_references.stop_picking()
            app.release_keyboard_focus()
            return {"PASS_THROUGH"}

        # Blender's internal action-zone events are not ImGui input.
        if event.type in _ACTION_ZONE_EVENT_TYPES:
            return {"PASS_THROUGH"}

        # Blender draws its floating redo panel over this canvas, so the pointer
        # there belongs to Blender unless a Studio gesture still holds it.
        native_overlay_at = getattr(app, "native_overlay_at", None)
        if callable(native_overlay_at) and native_overlay_at(event) and not app.holds_pointer_gesture():
            app.yield_pointer(event)
            return {"PASS_THROUGH"}

        # Cards own their complete gesture before scene selection, placement,
        # or UI blockers can receive its release. Navigation still passes on.
        cards = getattr(app, "action_cards", None)
        if cards is not None and cards.handle_event(event):
            # Paging consumes its scroll completely; queuing it as well would
            # move a hovered ImGui parent from the same gesture.
            if event.type not in {"WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELLEFTMOUSE",
                                  "WHEELRIGHTMOUSE", "TRACKPADPAN"}:
                app.push_event(event)
            return {"RUNNING_MODAL"}
        if cards is not None and cards.dragging and (
            event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELINMOUSE", "WHEELOUTMOUSE",
                           "WHEELLEFTMOUSE", "WHEELRIGHTMOUSE",
                           "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE", "MOUSESMARTZOOM", "NDOF_MOTION"}
            or (cards.navigating and event.type in _POINTER_MOTION_EVENT_TYPES)
        ):
            # A card preview follows the pointer without claiming the user's
            # middle-button camera gesture or feeding its wheel into ImGui.
            return {"PASS_THROUGH"}

        # Wheel input over a published Studio surface belongs exclusively to
        # ImGui. Resolve this before Blender's native region-toggle routing so
        # a scrollable overlay cannot also zoom or scroll the viewport below.
        if event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELLEFTMOUSE",
                          "WHEELRIGHTMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            ui_surface_hit_test = getattr(app, "ui_surface_hit_test", None)
            asset_drag = getattr(app, "asset_drag", None)
            # An asset dragged over the scene turns with the wheel instead of zooming the view.
            if asset_drag is not None and asset_drag.handle_scene_wheel(
                    event, ui_blocked=callable(ui_surface_hit_test) and ui_surface_hit_test(event)):
                return {"RUNNING_MODAL"}
            if callable(ui_surface_hit_test) and ui_surface_hit_test(event):
                app.push_event(event)
                return {"RUNNING_MODAL"}

        target = app.native_region_toggle_target(event_context, event)
        in_region_toggle = target is not None or app.is_native_region_toggle_event(
            event_context, event
        )
        if in_region_toggle and event.type == "LEFTMOUSE":
            if (
                target is not None
                and event.value == "PRESS"
                and not self._has_pointer_modifiers(event)
            ):
                self._begin_region_toggle_gesture(event_context, event, target)
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}

        pointer_event = app._is_pointer_event(event)
        text_session_hit = False
        ui_blocked = False
        if pointer_event:
            text_session_hit = bool(app.text_input_session_hit_test(event))
            ui_blocked = app.event_ui_blocked(
                event,
                text_session_hit=text_session_hit,
            )

        if app.handle_viewport_event(
            event_context,
            event,
            ui_blocked=ui_blocked,
        ):
            app.push_event(event)
            return {"RUNNING_MODAL"}
        if in_region_toggle or app.should_pass_event(
            event,
            ui_blocked=ui_blocked,
            text_session_hit=text_session_hit,
        ):
            if event.type in _POINTER_MOTION_EVENT_TYPES or event.type in {
                "TIMER",
                "WINDOW_DEACTIVATE",
            }:
                # Pointer motion and non-keyboard maintenance events preserve
                # the existing modal pipeline. A passed-through wheel must not
                # also enter ImGui, otherwise both the viewport and a hovered
                # ImGui window scroll from the same Blender event.
                app.push_event(event)
            return {"PASS_THROUGH"}
        app.push_event(event)
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        self._release_area_bound_input()
        self._remove_timer(context)
        self._remove_pool_entry()
        app = getattr(self, "app", None)
        if app is not None and not app.is_closed():
            app.shutdown()

    @classmethod
    def close_all(cls):
        """关闭所有的窗口
        避免出现在显示窗口时关闭插件bug
        """
        seen = set()
        for app in tuple(cls.entry_pool.values()):
            app_key = id(app)
            if app_key in seen:
                continue
            seen.add(app_key)
            app.shutdown()
        cls.entry_pool.clear()


class FileCallbackRegistry:
    """管理文件选择回调的注册表"""

    _registry = {}
    _freeze = False
    _lock = Lock()

    @classmethod
    def register_callback(cls, callback, *args, **kwargs):
        """注册回调并返回唯一ID"""
        if cls.is_frozen():
            return ""
        callback_id = str(uuid4())
        cls._registry[callback_id] = {"callback": callback, "args": args, "kwargs": kwargs}
        return callback_id

    @classmethod
    def execute_callback(cls, callback_id, filepath):
        """执行注册的回调"""
        if callback_id in cls._registry:
            data = cls._registry.pop(callback_id)  # 执行后移除
            callback = data["callback"]
            args = data["args"]
            kwargs = data["kwargs"]
            return callback(filepath, *args, **kwargs)
        return None

    @classmethod
    def unregister_callback(cls, callback_id):
        if callback_id:
            cls._registry.pop(callback_id, None)

    @classmethod
    def is_frozen(cls):
        with cls._lock:
            return cls._freeze

    @classmethod
    def lock(cls):
        with cls._lock:
            cls._freeze = True

    @classmethod
    def unlock(cls):
        with cls._lock:
            cls._freeze = False


def _finish_file_selection(operator, read_selection):
    """Deliver once and surface an expired receiver or a failed import."""
    FileCallbackRegistry.unlock()
    if operator.callback_id not in FileCallbackRegistry._registry:
        operator.report({"ERROR"}, _T("File selection is no longer available"))
        return {"CANCELLED"}
    try:
        selection = read_selection()
        if not selection:
            raise ValueError(_T("No file or directory was selected"))
        FileCallbackRegistry.execute_callback(operator.callback_id, selection)
    except Exception as error:
        FileCallbackRegistry.unregister_callback(operator.callback_id)
        logger.exception("File selection callback failed")
        operator.report({"ERROR"}, str(error))
        return {"CANCELLED"}
    return {"FINISHED"}


def _selected_file_paths(operator):
    paths = []
    directory = bpy.path.abspath(operator.directory) if operator.directory.strip() else ""
    for file in operator.files:
        if file.name:
            if not directory and operator.filepath:
                full_path = Path(bpy.path.abspath(operator.filepath))
                if full_path.is_absolute():
                    directory = str(full_path.parent)
            if not directory:
                raise ValueError(_T("No file or directory was selected"))
            paths.append(Path(directory).joinpath(file.name).as_posix())
    # Confirming a typed filename can populate filepath without files.
    if not paths and operator.filepath:
        paths.append(Path(bpy.path.abspath(operator.filepath)).as_posix())
    return paths


class FileImporter(bpy.types.Operator, ImportHelper):
    bl_idname = "bas.file_importer"
    bl_label = "Import File"
    bl_translation_context = OPS_TCTX

    filter_glob: bpy.props.StringProperty(default="*.png;*.jpg;*.jpeg;", options={"HIDDEN"})
    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    callback_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    # 定义一个用于多文件选择的集合属性
    files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"})
    # 用于存放所选文件夹路径的属性
    directory: bpy.props.StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        FileCallbackRegistry.lock()
        try:
            context.window_manager.fileselect_add(self)
        except Exception:
            self.cancel(context)
            raise
        return {"RUNNING_MODAL"}

    def cancel(self, context: bpy.types.Context) -> None:
        FileCallbackRegistry.unlock()
        FileCallbackRegistry.unregister_callback(self.callback_id)

    def execute(self, context):
        return _finish_file_selection(self, lambda: _selected_file_paths(self))


class DirectorySelector(bpy.types.Operator):
    """目录选择对话框; 结果经 FileCallbackRegistry 回调(与 FileImporter 同模式)。"""

    bl_idname = "bas.directory_selector"
    bl_label = "Select Directory"
    bl_translation_context = OPS_TCTX

    directory: bpy.props.StringProperty(subtype="DIR_PATH")
    filter_folder: bpy.props.BoolProperty(default=True, options={"HIDDEN"})
    callback_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        FileCallbackRegistry.lock()
        try:
            context.window_manager.fileselect_add(self)
        except Exception:
            self.cancel(context)
            raise
        return {"RUNNING_MODAL"}

    def cancel(self, context: bpy.types.Context) -> None:
        FileCallbackRegistry.unlock()
        FileCallbackRegistry.unregister_callback(self.callback_id)

    def execute(self, context):
        # Path('') is '.', which would silently bind an unintended directory.
        return _finish_file_selection(
            self, lambda: Path(bpy.path.abspath(self.directory)).as_posix() if self.directory.strip() else ""
        )


class FileExporter(bpy.types.Operator, ExportHelper):
    bl_idname = "bas.file_exporter"
    bl_label = "Export File"
    bl_translation_context = OPS_TCTX

    filename_ext: bpy.props.StringProperty(default=".png", options={"HIDDEN", "SKIP_SAVE"})
    batch_export: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})

    filter_glob: bpy.props.StringProperty(default="*.png;*.jpg;*.jpeg;", options={"HIDDEN"})
    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    directory: bpy.props.StringProperty(subtype="DIR_PATH")
    callback_id: bpy.props.StringProperty(options={"HIDDEN"})

    def cancel(self, context: bpy.types.Context) -> None:
        FileCallbackRegistry.unregister_callback(self.callback_id)

    def execute(self, context):
        path = Path(self.filepath).as_posix()
        if self.batch_export:
            path = Path(self.directory).as_posix()
        FileCallbackRegistry.execute_callback(self.callback_id, path)
        return {"FINISHED"}


class BAS_OT_toggle_settings(bpy.types.Operator):
    """Open or close the InfHeartOS settings center."""

    bl_idname = "bas.toggle_settings"
    bl_label = "Toggle Settings"
    bl_description = "Open or close the InfHeartOS settings center"
    bl_translation_context = OPS_TCTX

    @classmethod
    def poll(cls, context):
        area = getattr(context, "area", None)
        return getattr(area, "type", None) == "VIEW_3D"

    def execute(self, context):
        if not toggle_settings_panel(context):
            return {"CANCELLED"}
        return {"FINISHED"}


clss = [
    AIStudioEntry,
    FileImporter,
    DirectorySelector,
    FileExporter,
    BAS_OT_toggle_settings,
    BAS_OT_demo_step,
]

reg, unreg = bpy.utils.register_classes_factory(clss)


def register():
    reg()


def unregister():
    global _ADDON_UNLOADED
    _ADDON_UNLOADED = True
    AIStudioEntry.close_all()
    unreg()
