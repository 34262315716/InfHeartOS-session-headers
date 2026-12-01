"""Safe ownership of Blender's temporary fullscreen screen.

Changing ``screen_full_area`` replaces the active Area.  Running that operator
inside Studio's resident modal handler leaves Blender finishing the handler
with a stale region; Blender 5.2 can then crash while presenting operator
reports.  This controller performs the transition from a one-shot application
timer, after the originating window-manager event has completely unwound.
"""
from __future__ import annotations

from collections.abc import Callable
from time import monotonic

import bpy

from ...logger import logger


class ImageEditFullscreen:
    """Reconcile one image editor's desired fullscreen state outside modal UI."""

    def __init__(
        self,
        on_layout_changed: Callable[[], None],
        host_area: Callable[[bpy.types.Window], bpy.types.Area | None] | None = None,
    ) -> None:
        self._on_layout_changed = on_layout_changed
        # A shared layout may hold several View3D areas.  Toggling any area
        # other than the Studio host swaps the Window to a Screen that no
        # longer contains the host, which makes the whole Studio vanish.
        self._host_area = host_area
        self._window_pointer = 0
        self._desired = False
        self._owns_fullscreen = False
        self._using_preexisting_fullscreen = False
        self._using_current_viewport = False
        # ``Screen.show_fullscreen`` is true for both Blender's ordinary
        # maximized-area state and its panel-free Focus Mode.  Keep the
        # original state so entering from a maximized viewport can temporarily
        # leave it, enter Focus Mode, and restore it on close.
        self._restore_maximized = False
        self._transition = ""
        self._timer_registered = False
        self._deadline = 0.0
        self._attempts = 0
        self.error = ""

    @property
    def ready(self) -> bool:
        """The requested viewport transition has finished without an error."""
        return (self._desired and not self._timer_registered and not self._transition
                and not self.error and (self.focus_active or self._using_current_viewport))

    @property
    def wants_fullscreen(self) -> bool:
        """Fullscreen was requested and not yet released, whether or not it has finished."""
        return self._desired

    @property
    def owns_fullscreen(self) -> bool:
        return self._owns_fullscreen

    @property
    def focus_active(self) -> bool:
        return self._owns_fullscreen or self._using_preexisting_fullscreen

    @property
    def automatic_fullscreen_available(self) -> bool:
        """Whether this host can safely replace the editor's native screen."""
        # On Blender 5.0, screen_full_area can corrupt Python memory while
        # ordinary Python workers run: ED_area_exit reads the Python context
        # dict mid screen change (crash in PyDict_GetItem, seen on macOS and
        # Windows 5.0.1). This also reproduces without the add-on, from an
        # application timer. Keep its existing viewport instead of attempting
        # a native transition; the editor already uses safe bounds.
        return bpy.app.version[:2] != (5, 0)

    def request_enter(self, window: bpy.types.Window | None) -> None:
        if window is None:
            self.error = "The image editor has no active Blender window"
            return
        if self._desired and not self.error and (self._timer_registered or self.ready):
            return
        self._window_pointer = int(window.as_pointer())
        self._desired = True
        self._begin_transition()
        self._schedule()

    def request_exit(self) -> None:
        if not self._desired and self._timer_registered and not self.error:
            return
        self._desired = False
        self._begin_transition()
        if (self.focus_active or self._using_current_viewport or self._timer_registered
                or self._transition or self._restore_maximized):
            self._schedule()
        else:
            self._window_pointer = 0

    def _begin_transition(self) -> None:
        self.error = ""
        self._deadline = monotonic() + 5.0
        self._attempts = 0

    def _schedule(self) -> None:
        if self._timer_registered:
            return
        self._timer_registered = True
        try:
            bpy.app.timers.register(self._reconcile, first_interval=0.05)
        except (RuntimeError, ValueError) as error:
            self._timer_registered = False
            self.error = str(error)

    def _reconcile(self) -> None:
        self._timer_registered = False
        self._attempts += 1
        if self._attempts > 100 or monotonic() >= self._deadline:
            self.error = "The image editor window did not finish switching within 5 seconds. Retry or pause practice."
            logger.warning(self.error)
            return None
        window = self._resolve_window()
        if window is None:
            if self._desired:
                self.error = "The image editor's Blender window is no longer available"
            self._owns_fullscreen = False
            self._using_preexisting_fullscreen = False
            self._using_current_viewport = False
            self._transition = ""
            self._restore_maximized = False
            self._window_pointer = 0
            return None

        try:
            screen = window.screen
            area = self._host_area(window) if self._host_area is not None else self._view3d_area(window)
            mode = self._screen_mode(screen, area)
        except (AttributeError, ReferenceError, RuntimeError) as error:
            self.error = "The image editor viewport is unavailable: " + str(error)
            self._owns_fullscreen = False
            self._using_preexisting_fullscreen = False
            self._using_current_viewport = False
            self._transition = ""
            self._restore_maximized = False
            self._window_pointer = 0
            return None

        if not self.automatic_fullscreen_available:
            was_active = self._using_current_viewport
            self._using_current_viewport = self._desired
            self._using_preexisting_fullscreen = self._desired and mode == "focus"
            self._owns_fullscreen = False
            self._restore_maximized = False
            self._transition = ""
            if not self._desired:
                self._window_pointer = 0
            if was_active != self._using_current_viewport:
                self._on_layout_changed()
            return None

        if self._desired:
            if mode == "focus":
                if not self._owns_fullscreen and not self._using_preexisting_fullscreen:
                    self._using_preexisting_fullscreen = True
                    self._on_layout_changed()
                self._transition = ""
                return None
            if mode == "maximized":
                if not self._owns_fullscreen:
                    self._restore_maximized = True
                if self._transition != "leave_maximized":
                    if not self._toggle(window, screen, area, use_hide_panels=False):
                        return None
                    self._transition = "leave_maximized"
                    self._on_layout_changed()
                self._schedule()
                return None
            if mode != "normal":
                self._schedule()
                return None
            if not self._toggle(window, screen, area, use_hide_panels=True):
                return None
            self._owns_fullscreen = True
            self._using_preexisting_fullscreen = False
            self._transition = ""
            self._on_layout_changed()
            return None

        if mode == "unknown":
            self._schedule()
            return None

        # Closing while the controller is still unwinding a maximized area
        # must not accidentally enter Focus Mode.  Restore the user's prior
        # state only after the temporary Focus Mode has been left.
        if self._transition == "leave_maximized" and mode == "maximized":
            self._transition = ""
            self._restore_maximized = False
            self._owns_fullscreen = False
            self._window_pointer = 0
            return None
        if self._transition == "leave_maximized" and mode == "normal":
            if not self._toggle(window, screen, area, use_hide_panels=False):
                return None
            self._transition = ""
            self._restore_maximized = False
            self._window_pointer = 0
            self._on_layout_changed()
            return None
        if mode == "focus" and self._owns_fullscreen:
            if not self._toggle(window, screen, area, use_hide_panels=True):
                return None
            self._owns_fullscreen = False
            self._transition = "restore_maximized" if self._restore_maximized else "exit_focus"
            self._on_layout_changed()
            self._schedule()
            return None
        if self._transition == "restore_maximized" and mode == "normal":
            if not self._toggle(window, screen, area, use_hide_panels=False):
                return None
            self._transition = ""
            self._restore_maximized = False
            self._window_pointer = 0
            self._on_layout_changed()
            return None
        if mode == "focus" and self._using_preexisting_fullscreen:
            self._using_preexisting_fullscreen = False
            self._transition = ""
            self._window_pointer = 0
            self._on_layout_changed()
            return None
        if mode in {"normal", "maximized"}:
            self._owns_fullscreen = False
            self._using_preexisting_fullscreen = False
            self._transition = ""
            self._restore_maximized = False
            self._window_pointer = 0
        return None

    @staticmethod
    def _screen_mode(screen: bpy.types.Screen, area: bpy.types.Area | None) -> str:
        """Classify Blender's two ``show_fullscreen`` states.

        Blender intentionally exposes both ``SCREENMAXIMIZED`` and
        ``SCREENFULL`` through the same read-only RNA boolean.  Focus Mode
        hides the area header/tool/sidebar regions, which gives us a stable
        public-RNA discriminator without depending on Blender internals.
        """
        try:
            if not bool(screen.show_fullscreen):
                return "normal"
        except (AttributeError, ReferenceError, RuntimeError):
            return "unknown"
        if area is None:
            return "unknown"
        try:
            hidden_types = {"TOOLS", "UI", "HEADER", "FOOTER", "NAV_BAR", "EXECUTE", "ASSET_SHELF"}
            regions = tuple(area.regions)
            if regions and all(
                region.type not in hidden_types
                or (int(region.width) <= 1 and int(region.height) <= 1)
                for region in regions
            ):
                return "focus"
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            # Lightweight test doubles and older Blender versions do not
            # expose region metadata; preserve their pre-existing fullscreen
            # behavior rather than claiming ownership.
            return "focus"
        return "maximized"

    def _toggle(
        self,
        window: bpy.types.Window,
        screen: bpy.types.Screen,
        area: bpy.types.Area | None,
        *,
        use_hide_panels: bool,
    ) -> bool:
        if area is None:
            self.error = "Cannot open the image editor: no 3D viewport is available"
            logger.warning("Cannot change image-edit fullscreen: no View3D area")
            return False
        try:
            with bpy.context.temp_override(window=window, screen=screen, area=area):
                result = bpy.ops.screen.screen_full_area(use_hide_panels=use_hide_panels)
            if "FINISHED" not in result:
                self.error = "Blender refused to switch the image editor window. Retry or pause practice."
                logger.warning("Image-edit fullscreen operator returned %s", result)
                return False
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError) as error:
            self.error = "Cannot switch the image editor window: " + str(error)
            logger.warning("Cannot change image-edit fullscreen: %s", error)
            return False
        return True

    def _resolve_window(self) -> bpy.types.Window | None:
        pointer = self._window_pointer
        if not pointer:
            return None
        try:
            windows = bpy.context.window_manager.windows
        except (AttributeError, ReferenceError, RuntimeError):
            return None
        for window in windows:
            try:
                if int(window.as_pointer()) == pointer:
                    return window
            except (AttributeError, ReferenceError, RuntimeError):
                continue
        return None

    @staticmethod
    def _view3d_area(window: bpy.types.Window) -> bpy.types.Area | None:
        try:
            areas = window.screen.areas
        except (AttributeError, ReferenceError, RuntimeError):
            return None
        for area in areas:
            try:
                if area.type == "VIEW_3D":
                    return area
            except (AttributeError, ReferenceError, RuntimeError):
                continue
        return None
