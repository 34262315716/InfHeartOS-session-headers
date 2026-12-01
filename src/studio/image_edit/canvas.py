"""Image-local gestures and cached alpha-mask previews for the editor."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from time import monotonic
from typing import Callable, Literal, TYPE_CHECKING
from uuid import uuid4
from weakref import ref, ReferenceType

import numpy as np
from slimgui import imgui

from ...logger import logger
from ...i18n import _T
from ..gui.display_scale import ui_unit
from ..gui.texture import TexturePool
from ..gui.app.themes import get_theme
from ..gui.tooltip import draw_text_tooltip
from ..gui.widgets import mouse_hovering_rect
from .brush_smoothing import StrokeSmoother
from .layers import DEFAULT_BRUSH_RADIUS, EditSession, MaskLayer, Stroke
from .stroke_rasterizer import DEFAULT_BRUSH_HARDNESS
from .mask_preview import MaskPreview, RGBAImageTexture, TiledMaskPreview
from .rasterize import rasterize_layer
from .magic_wand import MagicWand, WandSettings
from .canvas_note import CanvasNote
from .lifted_layers import LiftedLayerTextures
from .native_pixels import (
    CHECKER_TEXELS, CHECKER_TEXTURE, NATIVE_ZOOM_THRESHOLD, NativePixelWindow, PixelMode, draw_pixel_grid,
    visible_image_rect,
)
from .canvas_overlay import (
    CURSOR_HALO_COLOR as _CURSOR_HALO_COLOR, BrushQuickAdjust, brush_hud_rows, draw_brush_hud,
    draw_contrast_circle, draw_contrast_line,
)
from .view_state import ImageEditorViewState
from .vector_path import BezierAnchor, BezierSubpath, PathRecord

if TYPE_CHECKING:
    from .lifted_layers import LiftTexels
    from .pixel_layers import PixelElement
    from ..panels.app import AIStudio
    from .elements_panel import ElementsPanel
    from .brush_settings import BrushSettings

# Photoshop reaches 0.15%-12800%; 1% keeps huge images navigable and 64x
# makes single pixels comfortably editable.
_MIN_ZOOM = 0.01
_MAX_ZOOM = 64.0
_WHEEL_STEP = 1.15
_STROKE_LABEL_SEGMENTS = 24
# Texel edge of GPU-drawn drag layers: native texels where exact pixels show.
_LIFT_EDGE_SMOOTH = 2048
_LIFT_EDGE_PIXELS = 4096
# Draw-list channels while drag layers are lifted: backdrop, the layers, overlays.
_LIFT_CHANNEL = 1
_LIFT_CHANNEL_ABOVE = 2
_IMAGE_MISSING_COLOR = (0.16, 0.16, 0.17, 1.0)
_IMAGE_BORDER_COLOR = (0.35, 0.35, 0.35, 1.0)
_CURSOR_COLOR = (1.0, 1.0, 1.0, 1.0)
# Photoshop's path/anchor blue.
_PATH_COLOR = (0.0, 0.47, 1.0, 1.0)
_TEXT_COLOR = (1.0, 1.0, 1.0, 1.0)
_INVERSE_CURSOR_COLOR = (1.0, 0.42, 0.34, 1.0)
_WAND_QUEUE_LIMIT = 32
_WAND_CHECKPOINT_ATTEMPTS = 3
_WAND_CHECKPOINT_RETRY_SECONDS = 0.5
_MIN_BRUSH_RADIUS = 0.001
_MAX_BRUSH_RADIUS = 0.5
_PATH_HIT_RADIUS = 8.0
_PATH_DRAG_THRESHOLD = 2.0
_PATH_PREVIEW_MAX_EDGE = 1024


@dataclass(frozen=True)
class _PathTarget:
    layer_id: str
    subpath: int
    anchor: int
    part: Literal["anchor", "in", "out", "new"]


@dataclass(frozen=True)
class _PathGesture:
    target: _PathTarget
    before: PathRecord
    before_feather: float
    start_mouse: tuple[float, float]


@dataclass(frozen=True)
class _WandIntent:
    session: ReferenceType[EditSession]
    image_key: tuple[str, int, int]
    layer_id: str
    point: tuple[float, float]
    erase: bool
    settings: WandSettings
    lifecycle_version: int
    brush_version: int
    undo_group: str


@dataclass(frozen=True)
class _WandTarget:
    session: ReferenceType[EditSession]
    image_key: tuple[str, int, int]
    layer_id: str
    point: tuple[float, float]
    erase: bool
    history: tuple[str, ...]
    history_version: int
    undo_group: str


def _pack_color(color: tuple[float, float, float, float], alpha: float = 1.0) -> int:
    r, g, b, a = color
    aa = max(0, min(255, int(a * alpha * 255.0)))
    bb = max(0, min(255, int(b * 255.0)))
    gg = max(0, min(255, int(g * 255.0)))
    rr = max(0, min(255, int(r * 255.0)))
    return (aa << 24) | (bb << 16) | (gg << 8) | rr


_DARK_BACKING = _pack_color((0.13, 0.13, 0.14, 1.0))
_LIGHT_BACKING = _pack_color((0.82, 0.82, 0.83, 1.0))


class EditCanvas:
    """Interactive image canvas owning zoom/pan and stroke input."""

    def __init__(self) -> None:
        self.zoom = 1.0
        self.pan = (0.0, 0.0)
        self._fitted_signature: tuple[str, int, int] | None = None
        self._viewport: tuple[float, float, float, float] | None = None
        self._auto_fit = True
        self._tex_path = ""
        self._tex_id = 0
        self._stroke: Stroke | None = None
        self._stroke_layer: MaskLayer | None = None
        self._stroke_erase = False
        self._stroke_button = -1
        self._stroke_smoother = StrokeSmoother()
        self._path_gesture: _PathGesture | None = None
        self._path_selected: _PathTarget | None = None
        self._pan_origin = (0.0, 0.0)
        self._pan_start = (0.0, 0.0)
        self._panning = False
        self._pan_button = imgui.MouseButton.MIDDLE
        self._brush_quick = BrushQuickAdjust()
        # Path drags only; region coverage draws through ``_mask_tiles``.
        self._previews: dict[str, MaskPreview] = {}
        self._mask_tiles: dict[str, tuple[MaskLayer, TiledMaskPreview, int]] = {}
        self._workspace_preview = RGBAImageTexture()
        self._lifted_textures = LiftedLayerTextures()
        # (image_origin, image_max, nearest) of a backdrop the lifted layers belong over.
        self._lift_slot: tuple[tuple[float, float], tuple[float, float], bool] | None = None
        self._committed_preview: RGBAImageTexture | None = None
        self._committed_preview_path = ""
        self._committed_preview_size = (0, 0)
        self._native_preview_key = ""
        self._label_centers: dict[str, tuple[int, tuple[float, float]]] = {}
        self._canvas_center = (0.0, 0.0)
        self._pending_view_state: ImageEditorViewState | None = None
        self.tool = "brush"
        self.background_mode = "checker"
        # "pixels" shows exact, unfiltered pixels once zoomed to 100% or more.
        self.pixel_mode: PixelMode = "pixels"
        self.native_pixels: Callable[[], tuple[str, np.ndarray] | None] | None = None
        # (document point, document radius) -> whether a brush ring sits on bright pixels.
        self.ring_on_light: Callable[[tuple[float, float], float], bool] | None = None
        self._native_window = NativePixelWindow()
        # The exact-pixel window belongs to one displayed session; a result preview must not inherit it.
        self._native_session: EditSession | None = None
        self.wand_settings: WandSettings = WandSettings(tolerance=24)
        self.selection_error = ""
        self._wand = MagicWand()
        self.note = CanvasNote()
        self._wand_target: _WandTarget | None = None
        self._wand_queue: deque[_WandIntent] = deque()
        self._wand_drag_layer_id = ""
        self._wand_drag_erase = False
        self._wand_drag_group = ""
        self._wand_history_group = ""
        self._wand_history_released = False
        self._wand_checkpoint_attempts = 0
        self._wand_next_checkpoint_at = 0.0

    @property
    def wand_busy(self) -> bool:
        return self._wand.busy or self._wand_target is not None or bool(self._wand_queue)

    @property
    def wand_history_pending(self) -> bool:
        return bool(self._wand_history_group)

    @property
    def wand_checkpoint_failed(self) -> bool:
        return self.wand_history_pending and self._wand_checkpoint_attempts >= _WAND_CHECKPOINT_ATTEMPTS

    def retry_wand_checkpoint(self) -> None:
        if self.wand_history_pending and self._wand_history_released:
            self._wand_checkpoint_attempts = 0
            self._wand_next_checkpoint_at = 0.0

    @property
    def path_gesture_active(self) -> bool:
        return self._path_gesture is not None

    def draw_image_backing(self, draw_list: imgui.DrawList, low: tuple[float, float],
                           high: tuple[float, float], unit: float = 1.0) -> None:
        """Paint the visible tiles as a few checker-texture quads clipped to the viewport.

        Tile (column, row) is light when ``column + row`` is even. One quad
        spans up to ``CHECKER_TEXELS - 1`` tiles per axis, so even 800% zoom
        costs a handful of draw commands.
        """
        draw_list.add_rect_filled(low, high, _LIGHT_BACKING if self.background_mode == "light" else _DARK_BACKING)
        if self.background_mode != "checker" or self._viewport is None:
            return
        vx, vy, vw, vh = self._viewport
        x0, y0 = max(low[0], vx), max(low[1], vy)
        x1, y1 = min(high[0], vx + vw), min(high[1], vy + vh)
        if x1 <= x0 or y1 <= y0:
            return
        texture_id = CHECKER_TEXTURE.texture_id()
        if not texture_id:
            return
        tile = max(12.0, 20.0 * unit)
        first_column, end_column = math.floor((x0 - low[0]) / tile), math.ceil((x1 - low[0]) / tile)
        first_row, end_row = math.floor((y0 - low[1]) / tile), math.ceil((y1 - low[1]) / tile)
        # Odd starting parity shifts u by one texel, so the block needs one spare column.
        block = CHECKER_TEXELS - 1
        scale = 1.0 / CHECKER_TEXELS
        draw_list.push_clip_rect((x0, y0), (x1, y1), True)
        for row in range(first_row, end_row, block):
            rows = min(block, end_row - row)
            for column in range(first_column, end_column, block):
                columns = min(block, end_column - column)
                parity = (column + row) % 2
                draw_list.add_image(texture_id, (low[0] + column * tile, low[1] + row * tile),
                                    (low[0] + (column + columns) * tile, low[1] + (row + rows) * tile),
                                    (parity * scale, 0.0), ((parity + columns) * scale, rows * scale))
        draw_list.pop_clip_rect()

    def invalidate_fit(self) -> None:
        self._fitted_signature = None
        self._auto_fit = True

    def refresh_image_source(self, session: EditSession) -> None:
        """Invalidate source pixels without changing zoom or pan."""
        self._tex_id = 0
        self._tex_path = ""
        if self._fitted_signature is not None:
            self._fitted_signature = (
                session.image_path,
                session.image_width,
                session.image_height,
            )

    def capture_view_state(self, session: EditSession) -> ImageEditorViewState:
        """Capture a fit-relative zoom and the image point at canvas center."""
        if session.image_width <= 0 or session.image_height <= 0 or self._viewport is None:
            return ImageEditorViewState(1.0, (0.5, 0.5))
        display = self._display_size(session)
        focus = (
            (self._canvas_center[0] - self.pan[0]) / max(display[0], 1e-6),
            (self._canvas_center[1] - self.pan[1]) / max(display[1], 1e-6),
        )
        return ImageEditorViewState(self.zoom_relative_to_fit(session), focus)

    def zoom_relative_to_fit(self, session: EditSession) -> float:
        """Return the toolbar zoom value as a multiplier of the fit view.

        ``EditCanvas.zoom`` is the image-to-screen scale, while the local
        canvas stores its zoom as a multiplier on top of its fit scale.  Keep
        that implementation detail out of the shared toolbar and handoff
        code: both editors expose the same fit-relative value (1.0 means
        ``Fit``).
        """
        if self._pending_view_state is not None:
            return max(_MIN_ZOOM, min(_MAX_ZOOM, self._pending_view_state.zoom))
        if session.image_width <= 0 or session.image_height <= 0:
            return 1.0
        return self.zoom / self._fit_zoom(session)

    def restore_view_state(self, view_state: ImageEditorViewState) -> None:
        """Apply a saved view after the new editor has measured its canvas."""
        self._pending_view_state = view_state

    def reset(self, *, keep_display: bool = False) -> None:
        """Drop gestures and caches; ``keep_display`` retains the last shown frame.

        A document sync (commit, undo, redo) keeps the previous pixels on
        screen until the new frame is resident instead of flashing a blank
        file-texture placeholder or the smooth proxy for a frame.
        """
        if not keep_display:
            self._native_window.close()
            self._native_session = None
            self._clear_committed_preview()
        self._native_preview_key = ""
        self._wand.reset()
        self.note.reset()
        self._wand_target = None
        self._wand_queue.clear()
        self._reset_wand_drag()
        self._wand_history_group = ""
        self._wand_history_released = False
        self._wand_checkpoint_attempts = 0
        self._wand_next_checkpoint_at = 0.0
        self.selection_error = ""
        for preview in self._previews.values():
            preview.close()
        self._previews.clear()
        for _layer, tiles, _revision in self._mask_tiles.values():
            tiles.close()
        self._mask_tiles.clear()
        self._workspace_preview.close()
        self._lifted_textures.close()
        self._label_centers.clear()
        self._stroke = None
        self._stroke_layer = None
        self._stroke_button = -1
        self._stroke_smoother.reset()
        self._path_gesture = None
        self._path_selected = None
        self._panning = False
        self._brush_quick.end()
        self._tex_id = 0
        self._tex_path = ""
        self._pending_view_state = None
        self.invalidate_fit()
        self._viewport = None

    def _clear_committed_preview(self) -> None:
        if self._committed_preview is not None:
            self._committed_preview.close()
        self._committed_preview = None
        self._committed_preview_path = ""

    @property
    def committed_preview_path(self) -> str:
        """Frame path whose in-memory display pixels the canvas currently owns."""
        return self._committed_preview_path if self._committed_preview is not None else ""

    def retain_committed_preview(self, preview: RGBAImageTexture, path: str, size: tuple[int, int]) -> None:
        """Show finished pixels for ``path`` (``size`` image pixels) until another frame is displayed."""
        self._clear_committed_preview()
        self._committed_preview = preview
        self._committed_preview_path = path
        self._committed_preview_size = size

    def undo(self, session: EditSession) -> bool:
        if self._stroke is not None or self.path_gesture_active:
            return False
        previous_image = (session.image_path, session.image_width, session.image_height)
        undone, undo_group = session.undo_with_group()
        if undo_group:
            self._cancel_wand_group(session, undo_group)
        if undone and previous_image != (session.image_path, session.image_width, session.image_height):
            self.refresh_image_source(session)
        return undone

    def redo(self, session: EditSession) -> bool:
        if self._stroke is not None or self.path_gesture_active:
            return False
        previous_image = (session.image_path, session.image_width, session.image_height)
        redone = session.redo()
        if redone and previous_image != (session.image_path, session.image_width, session.image_height):
            self.refresh_image_source(session)
        return redone

    def zoom_at_center(self, session: EditSession, factor: float) -> None:
        if self._stroke is None and not self.path_gesture_active:
            self._zoom_at(session, self._canvas_center, factor)

    def draw(
        self,
        app: AIStudio,
        session: EditSession,
        *,
        brush_radius: float,
        brush_strength: float = 1.0,
        brush_hardness: float = DEFAULT_BRUSH_HARDNESS,
        brush_smoothing: BrushSettings | None = None,
        request_new_layer: Callable[[str], MaskLayer | None],
        set_brush_radius: Callable[[float], None],
        set_brush_hardness: Callable[[float], None] | None = None,
        undo: Callable[[], bool] | None = None,
        redo: Callable[[], bool] | None = None,
        before_gesture: Callable[[], bool] | None = None,
        after_gesture: Callable[[], bool] | None = None,
        workspace: ElementsPanel | None = None,
        path_session: EditSession | None = None,
    ) -> None:
        """Draw the canvas inside the current window at full available size.

        With ``path_session`` the pen edits that session's work path instead of
        the AI regions, which stay hidden while it is drawn.
        """
        self._apply_wand_result(session)
        self._flush_wand_checkpoints(after_gesture)
        io = imgui.get_io()
        avail = imgui.get_content_region_avail()
        imgui.set_next_item_allow_overlap()
        imgui.invisible_button("##ImageEditCanvas", (max(avail[0], 1.0), max(avail[1], 1.0)))
        origin = tuple(imgui.get_item_rect_min())
        size = (avail[0], avail[1])
        self._canvas_center = (origin[0] + size[0] * 0.5, origin[1] + size[1] * 0.5)
        hovered = imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
        self._fit_once(session, origin, size)

        display = self._display_size(session)
        mouse = (io.mouse_pos[0], io.mouse_pos[1])
        note_rect = self.note.rect
        over_note = note_rect is not None and (
            note_rect[0] <= mouse[0] <= note_rect[0] + note_rect[2]
            and note_rect[1] <= mouse[1] <= note_rect[1] + note_rect[3]
        )
        canvas_hovered = hovered and not over_note
        workspace_mode = workspace is not None and workspace.canvas_mode is not None
        workspace_gesture = workspace is not None and workspace.canvas_gesture_active

        if not workspace_mode:
            brush_radius, brush_hardness = self._handle_brush_resize(
                session, canvas_hovered, mouse, brush_radius, brush_hardness,
                set_brush_radius, set_brush_hardness,
            )
        else:
            self._brush_quick.end()

        if (canvas_hovered and io.mouse_wheel != 0.0 and self._stroke is None
                and not self.path_gesture_active and not workspace_gesture):
            self._zoom_at(session, mouse, _WHEEL_STEP ** max(-50.0, min(50.0, io.mouse_wheel)))
        # A modal dialog above the canvas (canvas size, local matte) owns Ctrl+Z while it is open.
        if ((io.key_ctrl or io.key_super) and not io.want_text_input
                and self._stroke is None and not self.path_gesture_active and not workspace_gesture
                and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)):
            if imgui.is_key_pressed(imgui.Key.KEY_Z, False):
                if io.key_shift:
                    redo() if redo is not None else self.redo(session)
                else:
                    undo() if undo is not None else self.undo(session)
            elif imgui.is_key_pressed(imgui.Key.KEY_Y, False):
                redo() if redo is not None else self.redo(session)
        # Zoom changes both geometry and input mapping in this same frame.
        display = self._display_size(session)

        draw_list = imgui.get_window_draw_list()
        backing = imgui.get_color_u32(get_theme().palette.bg_base)
        draw_list.add_rect_filled(origin, (origin[0] + size[0], origin[1] + size[1]), backing)
        image_origin = (self.pan[0], self.pan[1])
        image_max = (image_origin[0] + display[0], image_origin[1] + display[1])
        tex_id = self._display_image_tex_id(session.image_path, (session.image_width, session.image_height))
        preview_pixels = workspace.canvas_preview_rgba if workspace is not None else None
        lifted = None
        lift_edge = _LIFT_EDGE_PIXELS if self._shows_native_pixels() else _LIFT_EDGE_SMOOTH
        if preview_pixels is not None and workspace is not None:
            tex_id = self._workspace_preview.texture_rgba(preview_pixels, workspace.canvas_preview_revision)
            lifted = workspace.canvas_lifted_layers(lift_edge)
        else:
            self._workspace_preview.close()
        self._lift_slot = None
        if lifted is None:
            self._lifted_textures.close()
        else:
            # The layers get their own channel, filled after this frame's input
            # so they move with the transform frame drawn above them.
            draw_list.channels_split(3)
        # An RGBA preview replaces the composite. Draw a neutral backing so an
        # old pixel layer cannot show through newly transparent preview pixels.
        self.draw_image_backing(draw_list, image_origin, image_max, ui_unit(app.screen_scale))
        if tex_id:
            draw_list.add_image(tex_id, image_origin, image_max)
        if preview_pixels is None:
            self._draw_native_pixels(draw_list, session, image_origin, ui_unit(app.screen_scale))
        elif workspace is not None and not self._draw_native_preview(
                draw_list, session, workspace, image_origin, ui_unit(app.screen_scale), lift=lifted is not None):
            if lifted is not None:
                self._lift_slot = (image_origin, image_max, False)
        if lifted is not None:
            draw_list.channels_set_current(_LIFT_CHANNEL_ABOVE)
        draw_list.add_rect(image_origin, image_max, _pack_color(_IMAGE_BORDER_COLOR))

        work_path = self.tool == "pen" and path_session is not None
        pen_session = path_session if path_session is not None and work_path else session
        if self.tool != "view" and not work_path and not workspace_mode:
            self._render_layers(draw_list, session, display)
        if self.tool == "pen" and not workspace_mode:
            self._render_path_overlay(
                draw_list, pen_session, display, unit=ui_unit(app.screen_scale),
            )
        active = session.active_layer
        cached = self._label_centers.get(active.id) if active is not None else None
        anchor = self._to_screen(cached[1], display) if cached is not None else None
        captured = self.note.draw(
            app, session, anchor, (origin, (origin[0] + size[0], origin[1] + size[1])),
            visible=(
                not workspace_mode
                and self.tool == "brush"
                and active is not None
                and active.visible
                and active.has_coverage(session.image_width, session.image_height)
                and self._stroke is None
                and not self.wand_history_pending
            ),
            unit=ui_unit(app.screen_scale),
        )
        label_hit = self._hovered_layer_label(
            session,
            display,
            enabled=canvas_hovered and not captured and not workspace_mode and not work_path,
        )
        if label_hit is not None:
            label_layer, label_min, label_max = label_hit
            draw_text_tooltip(
                app,
                _T("Middle-click to switch the active layer"),
                auto_width=True,
                anchor=(label_min, label_max),
                hover_key=f"image-edit:layer-label:{label_layer.id}",
            )
        space_pan = not io.want_text_input and imgui.is_key_down(imgui.Key.KEY_SPACE)
        if (
            canvas_hovered
            and not captured
            and self._stroke is None
            and (imgui.is_mouse_clicked(imgui.MouseButton.MIDDLE)
                 or (space_pan and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)))
        ):
            if label_hit is not None and not space_pan:
                self._panning = False
                if not self.wand_history_pending:
                    session.select_layer(label_hit[0].id)
            else:
                self._auto_fit = False
                self._panning = True
                self._pan_button = imgui.MouseButton.LEFT if space_pan else imgui.MouseButton.MIDDLE
                self._pan_origin = self.pan
                self._pan_start = mouse
        if self._panning:
            if imgui.is_mouse_down(self._pan_button):
                self.pan = (
                    self._pan_origin[0] + mouse[0] - self._pan_start[0],
                    self._pan_origin[1] + mouse[1] - self._pan_start[1],
                )
            else:
                self._panning = False
        if not workspace_mode and self.tool not in ("pen", "view"):
            self._draw_shortcut_hint(draw_list, origin, size)
        press_alt = app.left_pointer_press_alt() or bool(io.key_alt)
        if workspace_mode and workspace is not None:
            self._handle_workspace_input(
                workspace, session, canvas_hovered and not captured,
                mouse, display, unit=ui_unit(app.screen_scale))
            workspace.draw_canvas_overlay(draw_list, self.pan, display, ui_unit(app.screen_scale))
        elif self.tool == "pen":
            self._handle_pen_input(
                pen_session,
                hovered and not captured,
                mouse,
                display,
                request_new_layer,
                press_alt=press_alt,
                unit=ui_unit(app.screen_scale),
                before_gesture=before_gesture,
                after_gesture=after_gesture,
            )
        elif self.tool != "view":
            self._handle_stroke_input(
                session,
                hovered and not captured and not self._brush_quick.active,
                mouse,
                display,
                brush_radius,
                brush_strength,
                brush_hardness,
                request_new_layer,
                press_alt=press_alt,
                smoothing=brush_smoothing,
                before_gesture=before_gesture,
                after_gesture=after_gesture,
            )
        if lifted is not None and workspace is not None:
            self._finish_lift(draw_list, workspace, lifted, lift_edge)
        if not workspace_mode:
            if self._brush_quick.active:
                imgui.set_mouse_cursor(imgui.MouseCursor.NONE)
                base = float(min(session.image_width, session.image_height)) or 1.0
                on_light = False
                if self.ring_on_light is not None:
                    center = self._to_normal(self._brush_quick.center, display)
                    on_light = self.ring_on_light(
                        (center[0] * session.image_width, center[1] * session.image_height),
                        max(brush_radius * base, 1.0),
                    )
                draw_brush_hud(draw_list, self._brush_quick.center, max(brush_radius * base, 1.0) * self.zoom,
                               brush_hud_rows(_T, brush_radius * base * 2.0, brush_hardness, brush_strength),
                               lambda text: imgui.calc_text_size(text)[0], imgui.get_text_line_height(),
                               hardness=brush_hardness, opacity=brush_strength, tip_rgb=_CURSOR_COLOR[:3],
                               on_light=on_light)
            else:
                self._render_tool_cursor(draw_list, session, display, mouse, hovered and not captured, brush_radius,
                                         unit=1.0 / max(float(app.screen_scale), 1e-6))
        self._flush_wand_checkpoints(after_gesture)

    def _handle_workspace_input(
        self, workspace: ElementsPanel, session: EditSession, hovered: bool,
        mouse: tuple[float, float], display: tuple[float, float], *, unit: float,
    ) -> None:
        io = imgui.get_io()
        if self._panning or io.want_text_input:
            workspace.cancel_canvas_gesture()
            return
        normal = self._to_normal(mouse, display)
        point = normal[0] * session.image_width, normal[1] * session.image_height
        # Transform grips may extend beyond the image. Selection and guide
        # creation must start on image pixels, then can drag beyond its edge.
        if workspace.canvas_mode != "transform":
            hovered = hovered and 0 <= normal[0] <= 1 and 0 <= normal[1] <= 1
        dx = dy = 0
        if imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS) and not workspace.canvas_gesture_active:
            dx = int(imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW, True)) - int(
                imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW, True))
            dy = int(imgui.is_key_pressed(imgui.Key.KEY_DOWN_ARROW, True)) - int(
                imgui.is_key_pressed(imgui.Key.KEY_UP_ARROW, True))
        workspace.handle_canvas_input(
            session, point, hovered=hovered,
            pressed=imgui.is_mouse_clicked(imgui.MouseButton.LEFT),
            down=imgui.is_mouse_down(imgui.MouseButton.LEFT),
            escape=imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False),
            shift=bool(io.key_shift), radius=7.0 * unit * session.image_width / max(display[0], 1.0),
            nudge=(dx, dy), delete=hovered and imgui.is_key_pressed(imgui.Key.KEY_DELETE, False),
            double=imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT))

    def _handle_brush_resize(
        self,
        session: EditSession,
        hovered: bool,
        mouse: tuple[float, float],
        brush_radius: float,
        brush_hardness: float,
        set_brush_radius: Callable[[float], None],
        set_brush_hardness: Callable[[float], None] | None,
    ) -> tuple[float, float]:
        """Alt + right-drag: horizontal sets size, vertical sets hardness."""
        io = imgui.get_io()
        quick = self._brush_quick
        if self.tool != "brush" or self._stroke is not None:
            quick.end()
            return brush_radius, brush_hardness
        if not quick.active:
            if (hovered and io.key_alt and not io.want_text_input
                    and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT)):
                quick.begin(mouse, brush_radius, brush_hardness)
            return brush_radius, brush_hardness
        if not imgui.is_mouse_down(imgui.MouseButton.RIGHT):
            quick.end()
            return brush_radius, brush_hardness
        # The region brush radius is a fraction of the image's shorter edge.
        base = float(min(session.image_width, session.image_height)) or 1.0
        radius, hardness = quick.update(mouse, base * self.zoom, (_MIN_BRUSH_RADIUS, _MAX_BRUSH_RADIUS))
        set_brush_radius(radius)
        if set_brush_hardness is None:
            return radius, brush_hardness
        set_brush_hardness(hardness)
        return radius, hardness

    @staticmethod
    def _draw_shortcut_hint(
        draw_list: imgui.DrawList,
        origin: tuple[float, float],
        size: tuple[float, float],
        hint_text: str | None = None,
    ) -> None:
        if hint_text is not None:
            text = hint_text
        else:
            modifier = "Cmd" if imgui.get_io().config_mac_osx_behaviors else "Ctrl"
            text = _T(
                "Alt + right-drag: size / hardness · Alt: inverse · Cmd: new layer · MMB: pan · Wheel: zoom"
                if modifier == "Cmd"
                else "Alt + right-drag: size / hardness · Alt: inverse · Ctrl: new layer · MMB: pan · Wheel: zoom"
            )
        padding = 12.0
        text_size = imgui.calc_text_size(text)
        pmin = (origin[0] + padding, origin[1] + size[1] - text_size[1] - padding)
        theme = get_theme()
        backdrop = (*theme.palette.bg_base[:3], 0.88)
        draw_list.add_rect_filled(
            (pmin[0] - 7.0, pmin[1] - 4.0),
            (pmin[0] + text_size[0] + 7.0, pmin[1] + text_size[1] + 4.0),
            imgui.get_color_u32(backdrop),
            4.0,
        )
        # A quiet reference, not content: muted so it never competes with the image.
        draw_list.add_text(pmin, imgui.get_color_u32(theme.palette.text_muted), text)

    def _handle_stroke_input(
        self,
        session: EditSession,
        hovered: bool,
        mouse: tuple[float, float],
        display: tuple[float, float],
        brush_radius: float,
        brush_strength: float,
        brush_hardness: float,
        request_new_layer: Callable[[str], MaskLayer | None],
        *,
        press_alt: bool,
        smoothing: BrushSettings | None = None,
        before_gesture: Callable[[], bool] | None = None,
        after_gesture: Callable[[], bool] | None = None,
    ) -> None:
        io = imgui.get_io()
        if self._stroke is not None:
            button = self._stroke_button
            image_size = (float(session.image_width), float(session.image_height))
            if imgui.is_mouse_down(button):
                normal = self._to_normal(mouse, display)
                if hovered:
                    # Smoothing runs in image pixels so its string length tracks the zoom.
                    tip = self._stroke_smoother.update(
                        (normal[0] * image_size[0], normal[1] * image_size[1]), io.delta_time, self.zoom)
                    if tip is not None:
                        self._extend_stroke(tip, image_size)
            else:
                normal = self._to_normal(mouse, display)
                landing = self._stroke_smoother.finish((normal[0] * image_size[0], normal[1] * image_size[1]))
                if landing is not None:
                    self._extend_stroke(landing, image_size)
                self._stroke_smoother.reset()
                self._stroke = None
                self._stroke_layer = None
                self._stroke_button = -1
                if after_gesture is not None:
                    after_gesture()
            return

        if self.tool == "magic_wand":
            self._handle_wand_input(
                session,
                hovered,
                mouse,
                display,
                request_new_layer,
                press_alt=press_alt,
                before_gesture=before_gesture,
                after_gesture=after_gesture,
            )
            return
        self._reset_wand_drag()
        if not hovered or self._panning:
            return
        u, v = self._to_normal(mouse, display)
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return
        ctrl = bool(io.key_ctrl or io.key_super)
        if imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
            if before_gesture is not None and not before_gesture():
                return
            if ctrl:
                layer = request_new_layer("")
            else:
                layer = session.active_layer
                if layer is None:
                    layer = request_new_layer("")
            if layer is not None and layer.visible:
                self._begin_stroke(
                    layer,
                    mouse,
                    display,
                    brush_radius,
                    strength=brush_strength,
                    hardness=brush_hardness,
                    erase=press_alt,
                )
                self._stroke_smoother = (StrokeSmoother() if smoothing is None
                                         else StrokeSmoother.from_brush(smoothing))
                self._stroke_smoother.begin((u * session.image_width, v * session.image_height))

    def _extend_stroke(self, tip: tuple[float, float], image_size: tuple[float, float]) -> None:
        stroke = self._stroke
        if stroke is None:
            return
        u, v = tip[0] / max(image_size[0], 1.0), tip[1] / max(image_size[1], 1.0)
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return
        previous = stroke.points[-1]
        # Suppress stationary samples: erasing must not depend on frame rate.
        if abs(u - previous[0]) + abs(v - previous[1]) > 1e-6:
            stroke.add_point(u, v)

    def _handle_pen_input(
        self,
        session: EditSession,
        hovered: bool,
        mouse: tuple[float, float],
        display: tuple[float, float],
        request_new_layer: Callable[[str], MaskLayer | None],
        *,
        press_alt: bool,
        unit: float,
        before_gesture: Callable[[], bool] | None = None,
        after_gesture: Callable[[], bool] | None = None,
    ) -> None:
        io = imgui.get_io()
        gesture = self._path_gesture
        if gesture is not None:
            layer = next((item for item in session.layers if item.id == gesture.target.layer_id), None)
            if layer is None:
                self._path_gesture = None
                return
            if not io.want_text_input and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False):
                layer.restore_path(gesture.before, gesture.before_feather)
                self._path_gesture = None
                self._path_selected = None
                return
            if imgui.is_mouse_down(imgui.MouseButton.LEFT):
                self._update_path_drag(layer, gesture, mouse, display)
            else:
                changed = session.commit_path_edit(layer.id, gesture.before, gesture.before_feather)
                self._path_gesture = None
                if changed and after_gesture is not None:
                    after_gesture()
            return

        layer = session.active_layer
        if not io.want_text_input and layer is not None:
            if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False):
                open_index = self._open_subpath_index(layer)
                if open_index is not None:
                    if before_gesture is not None and not before_gesture():
                        return
                    before = layer.vector_path.to_record()
                    del layer.vector_path.subpaths[open_index]
                    layer.path_changed()
                    if session.commit_path_edit(layer.id, before, layer.path_feather_pixels) and after_gesture is not None:
                        after_gesture()
                self._path_selected = None
                return
            if imgui.is_key_pressed(imgui.Key.KEY_ENTER, False):
                open_index = self._open_subpath_index(layer)
                if open_index is not None and len(layer.vector_path.subpaths[open_index].anchors) >= 3:
                    if before_gesture is not None and not before_gesture():
                        return
                    before = layer.vector_path.to_record()
                    layer.vector_path.subpaths[open_index].close()
                    layer.path_changed()
                    if session.commit_path_edit(layer.id, before, layer.path_feather_pixels) and after_gesture is not None:
                        after_gesture()
                return
            if (imgui.is_key_pressed(imgui.Key.KEY_DELETE, False)
                    or imgui.is_key_pressed(imgui.Key.KEY_BACKSPACE, False)):
                if before_gesture is not None and not before_gesture():
                    return
                if self._delete_selected_path_anchor(session, layer) and after_gesture is not None:
                    after_gesture()
                return

        if not hovered or self._panning or not imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
            return
        normal = self._to_normal(mouse, display)
        create_layer = bool(io.key_ctrl or io.key_super)
        if (create_layer or layer is None) and not (0.0 <= normal[0] <= 1.0 and 0.0 <= normal[1] <= 1.0):
            return
        if before_gesture is not None and not before_gesture():
            return
        if create_layer or layer is None:
            layer = request_new_layer("")
        if layer is None or not layer.visible:
            return
        new_subpath = press_alt or bool(io.key_shift)
        open_subpath = self._open_subpath_index(layer)
        if not new_subpath and not create_layer:
            hit = self._path_target_hit(layer, mouse, display, unit, subpath_filter=open_subpath)
            if hit is not None:
                subpath = layer.vector_path.subpaths[hit.subpath]
                if (hit.part == "anchor" and hit.anchor == 0 and not subpath.closed
                        and len(subpath.anchors) >= 3):
                    before = layer.vector_path.to_record()
                    subpath.close()
                    layer.path_changed()
                    if session.commit_path_edit(layer.id, before, layer.path_feather_pixels) and after_gesture is not None:
                        after_gesture()
                    self._path_selected = hit
                    return
                self._path_selected = hit
                self._path_gesture = _PathGesture(
                    hit, layer.vector_path.to_record(), layer.path_feather_pixels, mouse,
                )
                return

        if not (0.0 <= normal[0] <= 1.0 and 0.0 <= normal[1] <= 1.0):
            return
        if not new_subpath and not create_layer and open_subpath is None:
            segment = self._path_segment_hit(layer, mouse, display, unit)
            if segment is not None:
                subpath_index, segment_index, t = segment
                before = layer.vector_path.to_record()
                anchor_index = layer.vector_path.subpaths[subpath_index].insert_anchor(segment_index, t)
                layer.path_changed()
                target = _PathTarget(layer.id, subpath_index, anchor_index, "anchor")
                self._path_selected = target
                self._path_gesture = _PathGesture(target, before, layer.path_feather_pixels, mouse)
                return

        before = layer.vector_path.to_record()
        subpath_index = None if new_subpath else open_subpath
        if subpath_index is None:
            subpath_index = len(layer.vector_path.subpaths)
            layer.vector_path.subpaths.append(
                BezierSubpath(operation="subtract" if press_alt else "add")
            )
        subpath = layer.vector_path.subpaths[subpath_index]
        subpath.add_anchor(BezierAnchor(normal))
        layer.path_changed()
        target = _PathTarget(layer.id, subpath_index, len(subpath.anchors) - 1, "new")
        self._path_selected = target
        self._path_gesture = _PathGesture(target, before, layer.path_feather_pixels, mouse)

    def _open_subpath_index(self, layer: MaskLayer) -> int | None:
        target = self._path_selected
        if (target is not None and target.layer_id == layer.id
                and 0 <= target.subpath < len(layer.vector_path.subpaths)
                and not layer.vector_path.subpaths[target.subpath].closed):
            return target.subpath
        return next((index for index in range(len(layer.vector_path.subpaths) - 1, -1, -1)
                     if not layer.vector_path.subpaths[index].closed), None)

    def _update_path_drag(
        self,
        layer: MaskLayer,
        gesture: _PathGesture,
        mouse: tuple[float, float],
        display: tuple[float, float],
    ) -> None:
        target = gesture.target
        subpath = layer.vector_path.subpaths[target.subpath]
        point = self._to_normal(mouse, display)
        anchor = subpath.anchors[target.anchor]
        if target.part == "new":
            distance = (mouse[0] - gesture.start_mouse[0]) ** 2 + (mouse[1] - gesture.start_mouse[1]) ** 2
            if distance < _PATH_DRAG_THRESHOLD ** 2:
                return
            opposite = (2 * anchor.position[0] - point[0], 2 * anchor.position[1] - point[1])
            next_anchor = BezierAnchor(anchor.position, opposite, point)
            if next_anchor != anchor:
                subpath.anchors[target.anchor] = next_anchor
                layer.path_changed()
        elif target.part == "anchor":
            clamped = (max(0.0, min(1.0, point[0])), max(0.0, min(1.0, point[1])))
            if clamped != anchor.position:
                subpath.move_anchor(target.anchor, clamped)
                layer.path_changed()
        else:
            current = anchor.handle_in if target.part == "in" else anchor.handle_out
            if point != current:
                subpath.set_handle(target.anchor, target.part, point)
                layer.path_changed()

    def _delete_selected_path_anchor(self, session: EditSession, layer: MaskLayer) -> bool:
        target = self._path_selected
        if target is None or target.layer_id != layer.id:
            return False
        if not 0 <= target.subpath < len(layer.vector_path.subpaths):
            self._path_selected = None
            return False
        subpath = layer.vector_path.subpaths[target.subpath]
        if not 0 <= target.anchor < len(subpath.anchors):
            self._path_selected = None
            return False
        before = layer.vector_path.to_record()
        if subpath.closed and len(subpath.anchors) == 3:
            subpath.closed = False
        subpath.delete_anchor(target.anchor)
        if not subpath.anchors:
            del layer.vector_path.subpaths[target.subpath]
        layer.path_changed()
        changed = session.commit_path_edit(layer.id, before, layer.path_feather_pixels)
        self._path_selected = None
        return changed

    def _path_target_hit(
        self,
        layer: MaskLayer,
        mouse: tuple[float, float],
        display: tuple[float, float],
        unit: float,
        *,
        subpath_filter: int | None = None,
    ) -> _PathTarget | None:
        radius_squared = (_PATH_HIT_RADIUS * unit) ** 2
        for subpath_index in range(len(layer.vector_path.subpaths) - 1, -1, -1):
            if subpath_filter is not None and subpath_index != subpath_filter:
                continue
            subpath = layer.vector_path.subpaths[subpath_index]
            for anchor_index in range(len(subpath.anchors) - 1, -1, -1):
                center = self._to_screen(subpath.anchors[anchor_index].position, display)
                if (mouse[0] - center[0]) ** 2 + (mouse[1] - center[1]) ** 2 <= radius_squared * 0.36:
                    return _PathTarget(layer.id, subpath_index, anchor_index, "anchor")
        for subpath_index in range(len(layer.vector_path.subpaths) - 1, -1, -1):
            if subpath_filter is not None and subpath_index != subpath_filter:
                continue
            subpath = layer.vector_path.subpaths[subpath_index]
            for anchor_index in range(len(subpath.anchors) - 1, -1, -1):
                anchor = subpath.anchors[anchor_index]
                for part, point in (("in", anchor.handle_in), ("out", anchor.handle_out), ("anchor", anchor.position)):
                    if point is None:
                        continue
                    center = self._to_screen(point, display)
                    if (mouse[0] - center[0]) ** 2 + (mouse[1] - center[1]) ** 2 <= radius_squared:
                        return _PathTarget(layer.id, subpath_index, anchor_index, part)
        return None

    def _path_segment_hit(
        self,
        layer: MaskLayer,
        mouse: tuple[float, float],
        display: tuple[float, float],
        unit: float,
    ) -> tuple[int, int, float] | None:
        best = (_PATH_HIT_RADIUS * unit) ** 2
        result: tuple[int, int, float] | None = None
        for subpath_index, subpath in enumerate(layer.vector_path.subpaths):
            count = len(subpath.anchors) if subpath.closed else len(subpath.anchors) - 1
            for segment in range(max(0, count)):
                for sample in range(1, 32):
                    t = sample / 32.0
                    center = self._to_screen(subpath.point_at(segment, t), display)
                    distance = (mouse[0] - center[0]) ** 2 + (mouse[1] - center[1]) ** 2
                    if distance < best:
                        best = distance
                        result = subpath_index, segment, t
        return result

    def _handle_wand_input(
        self,
        session: EditSession,
        hovered: bool,
        mouse: tuple[float, float],
        display: tuple[float, float],
        request_new_layer: Callable[[str], MaskLayer | None],
        *,
        press_alt: bool,
        before_gesture: Callable[[], bool] | None = None,
        after_gesture: Callable[[], bool] | None = None,
    ) -> None:
        if self._panning:
            self._reset_wand_drag()
            return
        io = imgui.get_io()
        left_down = imgui.is_mouse_down(imgui.MouseButton.LEFT)
        if not left_down:
            self._reset_wand_drag()
        if not hovered:
            return
        point = self._to_normal(mouse, display)
        if not (0.0 <= point[0] <= 1.0 and 0.0 <= point[1] <= 1.0):
            return
        if imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
            if self._wand_history_group:
                self.selection_error = _T("Processing")
                return
            if before_gesture is not None and not before_gesture():
                return
            undo_group = uuid4().hex
            layer = request_new_layer(undo_group) if (io.key_ctrl or io.key_super) else session.active_layer
            if layer is None:
                layer = request_new_layer(undo_group)
            if layer is None or not layer.visible:
                self._reset_wand_drag()
                return
            if not session.begin_selection_gesture(layer.id, undo_group):
                self._reset_wand_drag()
                return
            self._wand_drag_layer_id = layer.id
            self._wand_drag_erase = press_alt
            self._wand_drag_group = undo_group
            if after_gesture is not None:
                self._wand_history_group = undo_group
                self._wand_history_released = False
                self._wand_checkpoint_attempts = 0
                self._wand_next_checkpoint_at = 0.0
            # One selection per click: re-sampling every drag step queued a
            # full-image fill per pointer move and stuttered on large images.
            self._queue_selection(
                session,
                layer.id,
                point,
                erase=self._wand_drag_erase,
                undo_group=undo_group,
            )

    def _reset_wand_drag(self) -> None:
        if self._wand_drag_group and self._wand_drag_group == self._wand_history_group:
            self._wand_history_released = True
        self._wand_drag_layer_id = ""
        self._wand_drag_erase = False
        self._wand_drag_group = ""

    def _flush_wand_checkpoints(self, after_gesture: Callable[[], bool] | None) -> None:
        group = self._wand_history_group
        if (not group or not self._wand_history_released
                or (self._wand_target is not None and self._wand_target.undo_group == group)
                or any(intent.undo_group == group for intent in self._wand_queue)
                or after_gesture is None
                or self._wand_checkpoint_attempts >= _WAND_CHECKPOINT_ATTEMPTS
                or monotonic() < self._wand_next_checkpoint_at):
            return
        self._wand_history_group = ""
        committed = False
        try:
            committed = after_gesture()
        finally:
            if not committed:
                self._wand_history_group = group
        if committed:
            self._wand_history_released = False
            self._wand_checkpoint_attempts = 0
            self._wand_next_checkpoint_at = 0.0
            if self.selection_error == _T("Processing"):
                self.selection_error = ""
        else:
            self._wand_checkpoint_attempts += 1
            self._wand_next_checkpoint_at = monotonic() + _WAND_CHECKPOINT_RETRY_SECONDS

    def _queue_selection(
        self,
        session: EditSession,
        layer_id: str,
        point: tuple[float, float],
        *,
        erase: bool,
        undo_group: str = "",
    ) -> None:
        image_key = (session.image_path, session.image_width, session.image_height)
        layer = next((item for item in session.layers if item.id == layer_id), None)
        if layer is None:
            return
        intent = _WandIntent(
            ref(session),
            image_key,
            layer_id,
            point,
            erase,
            self.wand_settings,
            layer.lifecycle_version,
            layer.brush_version,
            undo_group,
        )
        if self._wand_queue and self._wand_queue[-1] == intent:
            return
        if len(self._wand_queue) >= _WAND_QUEUE_LIMIT:
            # Preserve responsiveness during a long drag without allowing an
            # unbounded worker backlog. The latest pointer location is more
            # useful than the oldest not-yet-started intermediate sample.
            self._wand_queue.popleft()
        self._wand_queue.append(intent)
        self.selection_error = ""
        self._start_next_selection(session)

    def _start_next_selection(self, session: EditSession) -> None:
        if self._wand_target is not None or self._wand.busy:
            return
        while self._wand_queue:
            intent = self._wand_queue.popleft()
            current_image_key = (session.image_path, session.image_width, session.image_height)
            if intent.session() is not session or intent.image_key != current_image_key:
                continue
            layer = next((item for item in session.layers if item.id == intent.layer_id), None)
            if (
                layer is None
                or layer.lifecycle_version != intent.lifecycle_version
                or layer.brush_version != intent.brush_version
                or (intent.undo_group and not session.is_selection_gesture_live(intent.undo_group))
            ):
                continue
            if not self._wand.request(session.image_path, intent.point, intent.settings):
                self._wand_queue.appendleft(intent)
                return
            history = tuple(stroke.cache_id for stroke in layer.strokes)
            self._wand_target = _WandTarget(
                intent.session,
                intent.image_key,
                layer.id,
                intent.point,
                intent.erase,
                history,
                layer.history_version,
                intent.undo_group,
            )
            return

    def _apply_wand_result(self, session: EditSession) -> None:
        try:
            mask = self._wand.take_result()
        except Exception as error:
            logger.exception("Image-edit magic wand failed")
            self.selection_error = _T(str(error))
            self._wand_target = None
            self._start_next_selection(session)
            return
        if mask is None:
            return
        target = self._wand_target
        self._wand_target = None
        if target is None:
            self._start_next_selection(session)
            return
        current_image_key = (session.image_path, session.image_width, session.image_height)
        if (
            target.session() is session
            and target.image_key == current_image_key
            and (not target.undo_group or session.is_selection_gesture_live(target.undo_group))
        ):
            for layer in session.layers:
                if (layer.id == target.layer_id and layer.history_version == target.history_version
                        and tuple(s.cache_id for s in layer.strokes) == target.history):
                    layer.add_selection(
                        mask,
                        target.point,
                        erase=target.erase,
                        undo_group=target.undo_group,
                    )
                    break
        self._start_next_selection(session)

    def _cancel_wand_group(self, session: EditSession, undo_group: str) -> None:
        self._wand_queue = deque(
            intent for intent in self._wand_queue if intent.undo_group != undo_group
        )
        if self._wand_drag_group == undo_group:
            self._reset_wand_drag()
        target = self._wand_target
        if target is not None and target.undo_group == undo_group:
            self._wand.reset()
            self._wand_target = None
        if self._wand_history_group == undo_group:
            self._wand_history_group = ""
            self._wand_history_released = False
            self._wand_checkpoint_attempts = 0
            self._wand_next_checkpoint_at = 0.0
        self._start_next_selection(session)

    def _begin_stroke(
        self,
        layer: MaskLayer,
        mouse: tuple[float, float],
        display: tuple[float, float],
        brush_radius: float,
        *,
        strength: float,
        hardness: float,
        erase: bool,
    ) -> None:
        normal = self._to_normal(mouse, display)
        self._stroke = layer.begin_stroke(
            normal[0],
            normal[1],
            brush_radius,
            erase,
            strength=strength,
            hardness=hardness,
        )
        self._stroke_layer = layer
        self._stroke_erase = erase
        self._stroke_button = imgui.MouseButton.LEFT

    def _display_image_tex_id(self, path: str, size: tuple[int, int]) -> int:
        # Keep the committed display proxy for its frame: the live preview was
        # area-averaged on the same grid, while the file texture is resized
        # with a different filter and would visibly soften or shift on swap.
        preview = self._committed_preview
        if preview is not None:
            if path == self._committed_preview_path and preview.texture_id:
                return preview.texture_id
            fresh = self._image_tex_id(path) if path else 0
            if fresh or self._committed_preview_size != size or not preview.texture_id:
                self._clear_committed_preview()
                return fresh
            # A new frame of the same size is still decoding: keep the previous
            # pixels rather than a blank placeholder.
            return preview.texture_id
        return self._image_tex_id(path) if path else 0

    def _image_tex_id(self, path: str) -> int:
        """Resolve the source image texture without re-triggering uploads.

        ``get_cached_tex_id`` only touches the LRU, so calling it every frame
        keeps the texture resident; requesting a decode every frame instead
        lets the pool evict and re-upload it, which reads as flicker while
        zooming.
        """
        if path != self._tex_path:
            self._tex_path = path
            self._tex_id = 0
        cached = TexturePool.get_cached_tex_id(path)
        if cached is not None and not TexturePool.is_placeholder_tex_id(cached):
            self._tex_id = cached
            return cached
        if self._tex_id:
            # The retained id was evicted; fall through and re-request.
            self._tex_id = 0
        tex_id = TexturePool.get_tex_id_async(path)
        if not TexturePool.is_placeholder_tex_id(tex_id):
            self._tex_id = tex_id
        return self._tex_id

    def _fit_once(self, session: EditSession, origin: tuple[float, float], size: tuple[float, float]) -> None:
        if session.image_width <= 0 or session.image_height <= 0:
            return
        signature = (session.image_path, session.image_width, session.image_height)
        viewport = (*origin, *size)
        previous = self._viewport
        changed = previous is None or any(abs(a - b) > 0.5 for a, b in zip(viewport, previous))
        if signature == self._fitted_signature and not changed:
            return
        self._viewport = viewport
        if signature == self._fitted_signature and not self._auto_fit and previous is not None:
            # Pan uses screen coordinates. Preserve the user's position
            # relative to the canvas when fullscreen/layout moves its origin.
            self.pan = (
                self.pan[0] + origin[0] - previous[0] + (size[0] - previous[2]) * 0.5,
                self.pan[1] + origin[1] - previous[1] + (size[1] - previous[3]) * 0.5,
            )
            return
        fit_zoom = self._fit_zoom(session)
        view_state = self._pending_view_state
        self._pending_view_state = None
        self.zoom = fit_zoom
        if view_state is not None:
            self.zoom = max(_MIN_ZOOM, fit_zoom * view_state.zoom)
        display = self._display_size(session)
        center = (origin[0] + size[0] * 0.5, origin[1] + size[1] * 0.5)
        if view_state is None:
            self.pan = (
                center[0] - display[0] * 0.5,
                center[1] - display[1] * 0.5,
            )
        else:
            self.pan = (
                center[0] - view_state.focus[0] * display[0],
                center[1] - view_state.focus[1] * display[1],
            )
            self._auto_fit = False
        self._fitted_signature = signature

    def _draw_native_pixels(self, draw_list: imgui.DrawList, session: EditSession,
                            image_origin: tuple[float, float], unit: float = 1.0) -> None:
        """Overlay exact pixels over the filtered proxy when zoomed in."""
        if session is not self._native_session:
            self._native_session = session
            self._native_window.close()
        if (self.pixel_mode != "pixels" or self.zoom < NATIVE_ZOOM_THRESHOLD or self._viewport is None
                or self.native_pixels is None):
            self._native_window.close()
            return
        size = (session.image_width, session.image_height)
        visible = visible_image_rect(self._viewport, image_origin, self.zoom, size)
        if visible[2] <= visible[0] or visible[3] <= visible[1]:
            return
        source = self.native_pixels()
        if source is not None:
            key, pixels = source
            if (pixels.shape[1], pixels.shape[0]) != size:
                self._native_window.close()
                return
            self._native_window.update(key, pixels, visible)
        elif self._native_window.image_size != size:
            self._native_window.close()
            return
        # Otherwise the new composite is still on the worker: keep the exact
        # pixels of the previous frame instead of dropping to the smooth proxy.
        self._present_native_window(draw_list, image_origin, size, visible, unit)

    def _shows_native_pixels(self) -> bool:
        return self.pixel_mode == "pixels" and self.zoom >= NATIVE_ZOOM_THRESHOLD and self._viewport is not None

    def _finish_lift(self, draw_list: imgui.DrawList, workspace: ElementsPanel,
                     lifted: tuple[tuple[PixelElement, LiftTexels], ...], edge: int) -> None:
        """Blend a transform drag's lifted layers over their backdrop, then merge the channels.

        The layers take this frame's pointer, like the transform frame. A
        release or Escape during input ends the lift, but the backdrop drawn
        this frame still lacks the layer, so its last placement is drawn.
        """
        slot, self._lift_slot = self._lift_slot, None
        if slot is not None:
            image_origin, image_max, nearest = slot
            draw_list.channels_set_current(_LIFT_CHANNEL)
            self._lifted_textures.draw(draw_list, workspace.canvas_lifted_layers(edge) or lifted, image_origin,
                                       self.zoom, (image_origin, image_max), nearest=nearest)
        draw_list.channels_merge()

    def _present_native_window(self, draw_list: imgui.DrawList, image_origin: tuple[float, float],
                               size: tuple[int, int], visible: tuple[int, int, int, int], unit: float,
                               *, lift: bool = False) -> None:
        if self._viewport is None:
            return
        covered = self._native_window.screen_rect(image_origin, self.zoom)
        if covered is not None:
            # The window holds the full composite, so it must blend over the
            # backing, not over the filtered proxy already drawn beneath it:
            # stacking two semi-transparent copies made soft edges look
            # narrower than the single-blend live stroke preview.
            image_max = (image_origin[0] + size[0] * self.zoom, image_origin[1] + size[1] * self.zoom)
            draw_list.push_clip_rect(covered[0], covered[1], True)
            try:
                self.draw_image_backing(draw_list, image_origin, image_max, unit)
            finally:
                draw_list.pop_clip_rect()
        self._native_window.draw(draw_list, image_origin, self.zoom)
        if lift:
            self._lift_slot = (image_origin, (image_origin[0] + size[0] * self.zoom,
                                              image_origin[1] + size[1] * self.zoom), True)
            draw_list.channels_set_current(_LIFT_CHANNEL_ABOVE)
        draw_pixel_grid(draw_list, self._viewport, image_origin, self.zoom, visible)

    def _draw_native_preview(self, draw_list: imgui.DrawList, session: EditSession, workspace: ElementsPanel,
                             image_origin: tuple[float, float], unit: float, *, lift: bool = False) -> bool:
        """Exact pixels of a layer-drag preview, so pixel mode survives the gesture.

        The region renders on the panel's preview worker; until it lands the
        window keeps the last exact pixels instead of blocking the frame.
        With ``lift``, the lifted layers' slot opens over a region of the
        preview's own state, never over an older window that may still
        contain them. Returns whether a window covers the view, so the caller
        opens the slot over the proxy otherwise.
        """
        if not self._shows_native_pixels():
            self._native_preview_key = ""
            workspace.canvas_preview_region(None)
            return False
        size = (session.image_width, session.image_height)
        visible = visible_image_rect(self._viewport, image_origin, self.zoom, size)
        if visible[2] <= visible[0] or visible[3] <= visible[1]:
            workspace.canvas_preview_region(None)
            return False
        region = workspace.canvas_preview_region(visible)
        if region is not None:
            rect, pixels, revision = region
            key = f"preview-{revision}-{rect}"
            if key != self._native_preview_key:
                self._native_window.upload_region(key, pixels, rect, size)
                self._native_preview_key = key
        elif self._native_window.image_size != size:
            return False
        self._present_native_window(draw_list, image_origin, size, visible, unit,
                                    lift=lift and region is not None)
        return True

    def _fit_zoom(self, session: EditSession) -> float:
        """Return the image scale used by ``Fit`` for the current viewport."""
        if session.image_width <= 0 or session.image_height <= 0 or self._viewport is None:
            return 1.0
        _, _, width, height = self._viewport
        return max(
            _MIN_ZOOM,
            min(width / session.image_width, height / session.image_height) * 0.94,
        )

    def _display_size(self, session: EditSession) -> tuple[float, float]:
        if session.image_width <= 0 or session.image_height <= 0:
            return (1.0, 1.0)
        return (session.image_width * self.zoom, session.image_height * self.zoom)

    def _to_normal(self, mouse: tuple[float, float], display: tuple[float, float]) -> tuple[float, float]:
        u = (mouse[0] - self.pan[0]) / max(display[0], 1e-6)
        v = (mouse[1] - self.pan[1]) / max(display[1], 1e-6)
        return (u, v)

    def _to_screen(self, point: tuple[float, float], display: tuple[float, float]) -> tuple[float, float]:
        return (
            self.pan[0] + point[0] * display[0],
            self.pan[1] + point[1] * display[1],
        )

    def _zoom_at(
        self,
        session: EditSession,
        mouse: tuple[float, float],
        factor: float,
    ) -> None:
        self._auto_fit = False
        display = self._display_size(session)
        ratio_x = (mouse[0] - self.pan[0]) / max(display[0], 1e-6)
        ratio_y = (mouse[1] - self.pan[1]) / max(display[1], 1e-6)
        self.zoom = max(_MIN_ZOOM, min(_MAX_ZOOM, self.zoom * factor))
        new_display = self._display_size(session)
        self.pan = (mouse[0] - ratio_x * new_display[0], mouse[1] - ratio_y * new_display[1])

    def _render_layers(
        self,
        draw_list: imgui.DrawList,
        session: EditSession,
        display: tuple[float, float],
    ) -> None:
        for identifier in tuple(self._previews):
            if not any(layer.id == identifier for layer in session.layers):
                self._previews.pop(identifier).close()
                self._label_centers.pop(identifier, None)
        for identifier in tuple(self._mask_tiles):
            if not any(layer.id == identifier for layer in session.layers):
                self._mask_tiles.pop(identifier)[1].close()
                self._label_centers.pop(identifier, None)
        lo = self.pan
        hi = (lo[0] + display[0], lo[1] + display[1])
        draw_list.push_clip_rect(lo, hi, True)
        try:
            for layer in session.layers:
                if not layer.visible:
                    continue
                path_drag = self._path_gesture is not None and self._path_gesture.target.layer_id == layer.id
                if path_drag:
                    ratio = min(1.0, _PATH_PREVIEW_MAX_EDGE / max(session.image_width, session.image_height, 1))
                    preview_width = max(1, round(session.image_width * ratio))
                    preview_height = max(1, round(session.image_height * ratio))
                    mask = rasterize_layer(
                        layer, preview_width, preview_height, path_feather_scale=ratio,
                    )
                    if not mask.any():
                        continue
                elif not layer.has_coverage(session.image_width, session.image_height):
                    continue
                color = _pack_color(layer.color, 0.62)
                if path_drag:
                    preview = self._previews.get(layer.id)
                    if preview is None:
                        preview = self._previews[layer.id] = MaskPreview()
                    tex_id = preview.texture_mask(mask, layer.history_version)
                    draw_list.add_image(tex_id, lo, hi, (0.0, 0.0), (1.0, 1.0), color)
                else:
                    self._mask_tiles_for(layer, session).draw(draw_list, lo, hi, color)
                self._render_layer_label(draw_list, session, layer, display)
        finally:
            draw_list.pop_clip_rect()

    def _mask_tiles_for(self, layer: MaskLayer, session: EditSession) -> TiledMaskPreview:
        """Region coverage tiles; a live stroke re-uploads only what it touched."""
        mask = layer.mask(session.image_width, session.image_height)
        entry = self._mask_tiles.get(layer.id)
        if entry is None or entry[0] is not layer:
            if entry is not None:
                entry[1].close()
            entry = self._mask_tiles[layer.id] = (layer, TiledMaskPreview(), -1)
        source, tiles, revision = entry
        if revision != layer.mask_revision:
            rebuilt, dirty = layer.take_mask_changes()
            # A fresh preview has no pixels yet and always uploads everything.
            tiles.update(mask, rebuilt or revision < 0, dirty)
            self._mask_tiles[layer.id] = (source, tiles, layer.mask_revision)
        return tiles

    def _trace_subpath(self, draw_list: imgui.DrawList, subpath: BezierSubpath,
                       display: tuple[float, float]) -> None:
        draw_list.path_clear()
        draw_list.path_line_to(self._to_screen(subpath.anchors[0].position, display))
        count = len(subpath.anchors) if subpath.closed else len(subpath.anchors) - 1
        for segment in range(max(0, count)):
            start = subpath.anchors[segment]
            end = subpath.anchors[(segment + 1) % len(subpath.anchors)]
            if start.handle_out is None and end.handle_in is None:
                draw_list.path_line_to(self._to_screen(end.position, display))
            else:
                draw_list.path_bezier_cubic_curve_to(
                    self._to_screen(start.handle_out or start.position, display),
                    self._to_screen(end.handle_in or end.position, display),
                    self._to_screen(end.position, display),
                    20,
                )

    def _render_path_overlay(
        self,
        draw_list: imgui.DrawList,
        session: EditSession,
        display: tuple[float, float],
        *,
        unit: float,
    ) -> None:
        layer = session.active_layer
        if layer is None or not layer.visible:
            return
        for subpath_index, subpath in enumerate(layer.vector_path.subpaths):
            if not subpath.anchors:
                continue
            color = _pack_color(_INVERSE_CURSOR_COLOR if subpath.operation == "subtract" else _PATH_COLOR)
            # Halo first, then the colored path: visible on white and on dark.
            width = max(1.5, 2.0 * unit)
            for stroke_color, stroke_width in ((_pack_color(_CURSOR_HALO_COLOR), width + 2.0), (color, width)):
                self._trace_subpath(draw_list, subpath, display)
                draw_list.path_stroke(stroke_color, imgui.DrawFlags.NONE, stroke_width)
            for anchor_index, anchor in enumerate(subpath.anchors):
                center = self._to_screen(anchor.position, display)
                selected = self._path_selected is not None and (
                    self._path_selected.layer_id == layer.id
                    and self._path_selected.subpath == subpath_index
                    and self._path_selected.anchor == anchor_index
                )
                radius = (5.5 if selected else 4.0) * unit
                for handle in (anchor.handle_in, anchor.handle_out):
                    if handle is None:
                        continue
                    handle_center = self._to_screen(handle, display)
                    draw_list.add_line(center, handle_center, color, max(1.0, unit))
                    draw_list.add_circle_filled(handle_center, 3.0 * unit, _pack_color(_IMAGE_MISSING_COLOR), 12)
                    draw_list.add_circle(handle_center, 3.0 * unit, color, 12, max(1.0, unit))
                draw_list.add_circle_filled(center, radius, _pack_color(_IMAGE_MISSING_COLOR), 16)
                draw_list.add_circle(center, radius, color, 16, max(1.0, 1.5 * unit))

    def _render_layer_label(
        self,
        draw_list: imgui.DrawList,
        session: EditSession,
        layer: MaskLayer,
        display: tuple[float, float],
    ) -> None:
        cached = self._label_centers.get(layer.id)
        if cached is None or cached[0] != layer.mask_revision:
            points = [point for stroke in layer.strokes if not stroke.erase
                      for point in stroke.points[::max(1, len(stroke.points) // 64)]]
            points.extend(
                anchor.position for subpath in layer.vector_path.subpaths
                if subpath.closed and subpath.operation == "add"
                for anchor in subpath.anchors
            )
            if not points:
                return
            normal = (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))
            cached = self._label_centers[layer.id] = (layer.mask_revision, normal)
        center = self._to_screen(cached[1], display)
        radius = max(11.0, self.zoom * 14.0)
        draw_list.add_circle_filled(center, radius, _pack_color(layer.color, 0.95), _STROKE_LABEL_SEGMENTS)
        text = str(session.region_number(layer))
        text_size = imgui.calc_text_size(text)
        draw_list.add_text(
            (center[0] - text_size[0] * 0.5, center[1] - text_size[1] * 0.5),
            _pack_color(_TEXT_COLOR),
            text,
        )

    def _hovered_layer_label(
        self,
        session: EditSession,
        display: tuple[float, float],
        *,
        enabled: bool,
    ) -> tuple[MaskLayer, tuple[float, float], tuple[float, float]] | None:
        """Return the topmost visible number badge under the pointer."""
        if not enabled:
            return None
        radius = max(11.0, self.zoom * 14.0)
        mouse = imgui.get_io().mouse_pos
        image_min = self.pan
        image_max = (self.pan[0] + display[0], self.pan[1] + display[1])
        if not mouse_hovering_rect(image_min, image_max):
            return None
        for layer in reversed(session.layers):
            if not layer.visible or not layer.has_coverage(session.image_width, session.image_height):
                continue
            cached = self._label_centers.get(layer.id)
            if cached is None or cached[0] != layer.mask_revision:
                continue
            center = self._to_screen(cached[1], display)
            pmin = (center[0] - radius, center[1] - radius)
            pmax = (center[0] + radius, center[1] + radius)
            if not mouse_hovering_rect(pmin, pmax):
                continue
            if (mouse[0] - center[0]) ** 2 + (mouse[1] - center[1]) ** 2 <= radius ** 2:
                return (layer, pmin, pmax)
        return None

    def _render_tool_cursor(
        self,
        draw_list: imgui.DrawList,
        session: EditSession,
        display: tuple[float, float],
        mouse: tuple[float, float],
        hovered: bool,
        brush_radius: float,
        *,
        unit: float = 1.0,
    ) -> None:
        tip = self._stroke_smoother.tip
        if self._stroke is not None and self._stroke_smoother.active and tip is not None:
            # Smoothing: the ring trails the cursor on its string.
            base = float(min(session.image_width, session.image_height)) or 1.0
            ring = self._to_screen((tip[0] / max(session.image_width, 1), tip[1] / max(session.image_height, 1)),
                                   display)
            draw_contrast_line(draw_list, ring, mouse)
            draw_contrast_circle(draw_list, ring, max(brush_radius * base, 1.0) * self.zoom)
            draw_contrast_circle(draw_list, mouse, max(2.0, 2.0 * unit))
            return
        if self.tool == "view" or not hovered or self._stroke is not None or self.path_gesture_active:
            return
        imgui.set_mouse_cursor(imgui.MouseCursor.NONE)
        erase = bool(imgui.get_io().key_alt)
        color = _pack_color(_INVERSE_CURSOR_COLOR if erase else _CURSOR_COLOR)
        if self.tool == "magic_wand":
            # Sample a small disc under the glyph, like the brush ring.
            on_light = False
            if not erase and self.ring_on_light is not None:
                point = self._to_normal(mouse, display)
                on_light = self.ring_on_light(
                    (point[0] * session.image_width, point[1] * session.image_height),
                    max(1.0, 8.0 * unit / max(self.zoom, 1e-6)),
                )
            self._render_wand_cursor(draw_list, mouse, color, erase, unit, on_light=on_light)
            return
        halo = _pack_color(_CURSOR_HALO_COLOR)
        if self.tool == "pen":
            reach = max(5.0, 6.0 * unit)
            pen = _pack_color(_INVERSE_CURSOR_COLOR if erase else _PATH_COLOR)
            for line_color, width in ((halo, 3.5), (pen, 1.5)):
                draw_list.add_line((mouse[0] - reach, mouse[1]), (mouse[0] + reach, mouse[1]), line_color, width)
                draw_list.add_line((mouse[0], mouse[1] - reach), (mouse[0], mouse[1] + reach), line_color, width)
            return
        base = float(min(session.image_width, session.image_height)) or 1.0
        radius = max(brush_radius * base, 1.0) * self.zoom
        on_light = False
        if not erase and self.ring_on_light is not None:
            point = self._to_normal(mouse, display)
            on_light = self.ring_on_light(
                (point[0] * session.image_width, point[1] * session.image_height),
                max(brush_radius * base, 1.0),
            )
        draw_contrast_circle(draw_list, mouse, radius, color, on_light=on_light)

    @staticmethod
    def _render_wand_cursor(
        draw_list: imgui.DrawList,
        mouse: tuple[float, float],
        color: int,
        erase: bool,
        unit: float,
        *,
        on_light: bool = False,
    ) -> None:
        x, y = mouse
        halo = _pack_color(_CURSOR_HALO_COLOR)
        if on_light and color == _pack_color(_CURSOR_COLOR):
            color, halo = _pack_color((0.0, 0.0, 0.0, 1.0)), _pack_color((1.0, 1.0, 1.0, 0.85))
        badge = (x + 8.0 * unit, y + 7.0 * unit)
        lines = [
            ((x - 7.0 * unit, y + 8.0 * unit), (x + 4.0 * unit, y - 3.0 * unit), 2.0 * unit),
            ((x + unit, y - 7.0 * unit), (x + unit, y + unit), 1.5 * unit),
            ((x - 3.0 * unit, y - 3.0 * unit), (x + 5.0 * unit, y - 3.0 * unit), 1.5 * unit),
            ((badge[0] - 2.5 * unit, badge[1]), (badge[0] + 2.5 * unit, badge[1]), 1.5 * unit),
        ]
        if not erase:
            lines.append(((badge[0], badge[1] - 2.5 * unit), (badge[0], badge[1] + 2.5 * unit), 1.5 * unit))
        # Halo pass first so the glyph reads on any pixels.
        for stroke_color, extra in ((halo, 2.0 * unit), (color, 0.0)):
            for start, end, width in lines:
                draw_list.add_line(start, end, stroke_color, width + extra)
            draw_list.add_circle(badge, 5.0 * unit, stroke_color, 16, 1.5 * unit + extra)
