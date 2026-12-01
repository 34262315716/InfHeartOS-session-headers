"""The point cloud preview in the asset viewer: the model preview's camera, tiers and chrome for a splat.

A splat opens here, not in the model preview: placing it imports the whole
point cloud, while the preview needs only its centres and colours.
``SplatRenderer`` (``gui/splat_render.py``) reads at most the quality's budget
of points (``splat_points.point_budget``: Low shows the cover, Medium 120 000,
High 500 000, Ultra all) and draws them into an offscreen target on the modal
action queue, as the model preview renders (Blender 5.2 locks its GPU viewport
during POST_PIXEL); the finished texture is composited each frame. Dragging
orbits, the middle or right button (or Shift with the left) pans, the wheel
zooms and a double-click resets; the turntable turns the camera. The asset
viewer draws the shared chrome around it
(``model_view_controls.draw_model_preview_overlay`` with ``points``) and the
quality rail.
"""
from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path
import time

import bpy
from mathutils import Euler, Vector
from slimgui import imgui

from ..core.splat_conversion import SplatConversionError, splat_point_count
from ...logger import logger
from .model_view_controls import draw_preview_backdrop
from .model_view_state import ModelViewState
from .preview_performance import PreviewFrameStats
from .splat_points import PICK_REACH, on_cloud, point_budget
from .splat_render import SplatRenderer
from .texture import TexturePool
from .widgets import CustomWidgets

_BUTTONS = imgui.ButtonFlags.MOUSE_BUTTON_LEFT | imgui.ButtonFlags.MOUSE_BUTTON_MIDDLE | imgui.ButtonFlags.MOUSE_BUTTON_RIGHT


class SplatPreview:
    def __init__(self) -> None:
        self.path = ""
        self.error = ""
        self.loading = False
        self.settings = ModelViewState()
        self.stats = PreviewFrameStats()
        self.renderer = SplatRenderer()
        self.visible = False
        self._total = 0
        self._limit = -1
        self._texture_id = 0
        self._token: tuple | None = None
        self._pending = False
        self._generation = 0
        self._serial = self._presented = 0
        self._last_tick = 0.0

    @property
    def loaded(self) -> bool:
        return self.renderer.loaded

    @property
    def total(self) -> int:
        """The points in the file (0 until it is read)."""
        return self._total

    @property
    def points(self) -> int:
        """The points read for drawing."""
        return self.renderer.count

    @property
    def shown(self) -> int:
        """The points the current quality draws; 0 at Low, which shows the cover."""
        return point_budget(self.settings.quality, self._total)

    def request(self, path: str) -> None:
        """Show the splat at ``path``; reading happens on the next draw's action."""
        if path == self.path and (self.loaded or self.loading or self.error):
            return
        self.clear()
        self.path = path

    def clear(self) -> None:
        self._generation += 1
        self._free_target()
        self.renderer.release()
        self.path = self.error = ""
        self.loading = self._pending = False
        self._token = None
        self._total, self._limit = 0, -1
        self.settings = ModelViewState()
        self.stats = PreviewFrameStats()

    def reset_view(self) -> None:
        self.settings.reset_view()

    def _load(self, generation: int, quality: str) -> None:
        if generation != self._generation or not self.path:
            return
        try:
            self._total = splat_point_count(Path(self.path))
            limit = point_budget(quality, self._total)
            if limit:
                self.renderer.load(Path(self.path), limit)
            self._limit = limit
            self._token = None
        except (OSError, SplatConversionError) as error:
            self.error = str(error)
        finally:
            self.loading = False

    def draw(self, ident: str, size: tuple[float, float], *,
             schedule: Callable[[Callable[[bpy.types.Context], None]], None], visible: bool = True,
             input_enabled: bool = True, pace: Callable[[float], None] | None = None) -> None:
        """``pace(now)`` runs on every frame the preview moves, asking for new frames at the display's rate."""
        lo = imgui.get_cursor_screen_pos()
        state = self.settings
        draw_preview_backdrop(lo, size, state.background)
        CustomWidgets.invisible_button(ident, size, play_sound=False, flags=_BUTTONS)
        io, now = imgui.get_io(), time.monotonic()
        interacting = False
        if input_enabled and imgui.is_item_hovered() and io.mouse_wheel:
            interacting = True
            wheel = -io.mouse_wheel if bpy.context.preferences.inputs.invert_mouse_zoom else io.mouse_wheel
            state.zoom(wheel)
        if input_enabled and imgui.is_item_active():
            if imgui.is_mouse_dragging(imgui.MouseButton.LEFT) and not io.key_shift:
                interacting = True
                state.rotate(*io.mouse_delta)
            if (imgui.is_mouse_dragging(imgui.MouseButton.MIDDLE) or imgui.is_mouse_dragging(imgui.MouseButton.RIGHT)
                    or (io.key_shift and imgui.is_mouse_dragging(imgui.MouseButton.LEFT))):
                interacting = True
                # Pans as the model preview does: the target slides in the view plane.
                rotation = Euler((math.pi / 2 - state.pitch, 0, state.yaw), "XYZ").to_matrix()
                delta = rotation @ Vector((-io.mouse_delta[0], io.mouse_delta[1], 0)) * (state.distance / max(1, size[1]))
                state.target = tuple(Vector(state.target) + delta)
        if input_enabled and imgui.is_item_hovered() and imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT):
            self.reset_view()
        self.visible = visible
        live = state.quality != "low"
        animated = live and state.orbit
        self.stats.visible(now, visible and self.loaded and live and (animated or interacting))
        if pace is not None and self.stats.active:
            pace(now)
        if self._serial != self._presented:
            self._presented = self._serial
            self.stats.presented(now)
        if animated and visible and not interacting:
            state.advance(now - self._last_tick, active=True)
        self._last_tick = now
        # Read the file once it is shown live, and again when the quality asks for another number of points.
        stale = not self.loaded or (self._total and self._limit != point_budget(state.quality, self._total))
        if self.path and live and stale and not self.loading and not self.error:
            self.loading = True
            generation, quality = self._generation, state.quality
            schedule(lambda _context: self._load(generation, quality))
        scale = bpy.context.preferences.system.ui_scale
        width, height = max(1, round(size[0] * scale)), max(1, round(size[1] * scale))
        token = (size, width, height, tuple(state.encode().items()), self._generation, self._limit)
        if visible and live and self.loaded and not self._pending and token != self._token:
            self._pending = True
            generation = self._generation

            def render(_context: bpy.types.Context) -> None:
                try:
                    if generation == self._generation and self.loaded:
                        self.renderer.render(state, size, width, height, scale)
                        self._publish_texture()
                        self._token = token
                        self._serial += 1
                except Exception as error:
                    self.error = str(error)
                    logger.exception("Splat preview failed")
                finally:
                    if generation == self._generation:
                        self._pending = False
            schedule(render)
        if self._texture_id and self.loaded and live:
            imgui.get_window_draw_list().add_image(self._texture_id, lo, (lo[0] + size[0], lo[1] + size[1]),
                                                   (0, 1), (1, 0))

    def background_at(self, point: tuple[float, float], size: tuple[float, float]) -> bool:
        """Whether ``point`` (canvas pixels) misses the cloud: no drawn point within reach of it."""
        if not self.loaded:
            return True
        reach = PICK_REACH * bpy.context.preferences.system.ui_scale
        return not on_cloud(self.renderer.project(self.settings, size), point, reach)

    def save_cover(self, path: Path, size: tuple[float, float], *, long_edge: int = 1024) -> None:
        """The view on screen, still and on its backdrop, as a PNG cover at ``long_edge`` pixels."""
        state = ModelViewState.decode(self.settings.encode())
        state.orbit = False
        self.renderer.save_cover(state, path, size, long_edge, bpy.context.preferences.system.ui_scale)

    def _publish_texture(self) -> None:
        texture = self.renderer.target.texture_color
        if id(texture) != self._texture_id:
            TexturePool.TEXTURE_ID_MAP.pop(self._texture_id, None)
            self._texture_id = id(texture)
            TexturePool.TEXTURE_ID_MAP[self._texture_id] = texture

    def _free_target(self) -> None:
        if self._texture_id:
            TexturePool.TEXTURE_ID_MAP.pop(self._texture_id, None)
            self._texture_id = 0
        self.renderer.free_target()
