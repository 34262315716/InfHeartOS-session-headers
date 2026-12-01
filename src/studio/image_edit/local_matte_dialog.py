"""Modal background removal: model choice, live edge refinement and a Keep/Remove brush.

The chosen model runs once on a background thread at the work resolution
(at most 2048 px). Contrast, edge shift, feather and brush strokes are then
re-applied live to a preview of at most 1024 px with the same numpy code that
Apply runs at full size on the pixel worker, so the committed matte matches
what the dialog showed. Zoomed past the preview's resolution, the visible area
is refined again at display resolution on a thread. Recompute bakes the brush
strokes into the work matte, re-estimated from image colour.
"""
from __future__ import annotations

import math
import threading
from time import monotonic
from typing import TYPE_CHECKING, Literal

import gpu
import numpy as np
from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ..gui.app.themes import Theme, get_theme
from ..gui.components.download_progress import DownloadProgressSpec, DownloadTone, format_size
from ..gui.controls import Button, Drag, TextButtonStyle, decorated_control_metrics, drag_style, text_button_style
from ..gui.paint import stroke_layers
from ..gui.panel_header import PanelHeaderState, draw_panel_header
from ..gui.texture import ImageData, TexturePool
from ..gui.tooltip import draw_item_tooltip
from .document_elements import DocumentElements
from .editor_surface import IMAGE_EDITOR_HEADER_ICON
from .local_ai.catalog import MODELS, Artifact
from .local_ai.matte_refine import (
    MAX_FEATHER, MAX_SHIFT, BrushStroke, MatteAdjust, adjust_alpha, apply_strokes, box_reduce_rgba,
    reduce_rgba, resize_alpha, sample_alpha_region,
)
from .local_ai.service import matte_work_alpha, recomputed_work_alpha
from .local_ai_card import ProgressCard
from .native_pixels import NATIVE_ZOOM_THRESHOLD, draw_pixel_grid, visible_image_rect

if TYPE_CHECKING:
    from .editor_ui import ImageEditModeUI
    from .local_ai_ui import LocalAITools

ViewMode = Literal["result", "mask"]
# (model id, matte version, adjust, strokes version, view): everything a refined matte depends on.
EditKey = tuple[str, int, MatteAdjust, int, ViewMode]
# (edit, reduction factor, source rect x0, y0, x1, y1) of a display-resolution detail texture.
DetailKey = tuple[EditKey, int, tuple[int, int, int, int]]
Strokes = tuple[BrushStroke, ...]

_POPUP_ID = "##LocalMatteDialog"
_PREVIEW_EDGE = 1024
_REBUILD_INTERVAL = 1.0 / 30.0
# Pan and zoom settle this long before the visible area is refined at display resolution.
_DETAIL_SETTLE = 0.12
_MIN_ZOOM = 0.08
_MAX_ZOOM = 16.0
# Large images still zoom far enough to inspect single pixels, matching the canvas pixel grid.
_MAX_PIXEL_SCALE = 32.0
_WHEEL_STEP = 1.15
_BRUSH_STEP = 1.2
# (model id, short description); the catalog owns labels and download sizes.
_MATTE_MODELS = (
    ("birefnet_lite", "Fast, good for most subjects"),
    ("ben2", "Finer hair and soft edges, slower"),
)


class LocalMatteDialog:
    """Owns one refinement session: frozen input, per-model mattes, edits and the preview texture."""

    def __init__(self, editor: ImageEditModeUI, tools: LocalAITools) -> None:
        self._editor = editor
        self._tools = tools
        self._visible = False
        self._session = 0
        self._header_state = PanelHeaderState()
        self._card = ProgressCard()
        self._elements: DocumentElements | None = None
        self._target = ""
        self._original: np.ndarray | None = None
        self._width = 0
        self._height = 0
        # Written once by the preparing thread; the factor is stored before the pixels.
        self._preview: np.ndarray | None = None
        self._factor = 1
        self._raw: dict[str, np.ndarray] = {}
        self._preview_raw: dict[str, np.ndarray] = {}
        self._analyzing = ""
        self._error = ""
        self._missing: dict[str, tuple[Artifact, ...]] = {}
        self._download_seen: tuple[str, bool] = ("", False)
        self.adjust = MatteAdjust()
        self.strokes: Strokes = ()
        self._strokes_version = 0
        self._stroke_points: list[tuple[float, float]] = []
        self._stroke_keep = True
        self.keep = True
        self.brush_size = 32.0
        self.view: ViewMode = "result"
        # Recompute bakes strokes into the work matte; each entry restores one bake.
        self._matte_version = 0
        self._baked: list[tuple[str, np.ndarray, Strokes]] = []
        self._recomputing = False
        # Written by the recompute thread: (model id, raw it started from, baked strokes, new raw).
        self._pending_bake: tuple[str, np.ndarray, Strokes, np.ndarray] | None = None
        self._adjusted_key: tuple[str, int, MatteAdjust] | None = None
        self._adjusted: np.ndarray | None = None
        self._stroked_key: tuple[str, int, MatteAdjust, int] | None = None
        self._stroked: np.ndarray | None = None
        self._texture_id = 0
        self._texture_key: tuple[EditKey, int, bool] | None = None
        self._texture_at = 0.0
        # Nearest sampling last applied to the preview / detail texture (None: not yet).
        self._texture_nearest: bool | None = None
        self._detail_nearest: bool | None = None
        self._retired: list[int] = []
        # The visible area refined at display resolution once the preview is too coarse.
        self._detail_id = 0
        self._detail_key: DetailKey | None = None
        self._detail_cover = (0, 0)
        self._detail_requested: DetailKey | None = None
        self._detail_busy = False
        self._detail_pending: tuple[DetailKey, np.ndarray] | None = None
        self._view_state = (0.0, (0.0, 0.0))
        self._view_changed_at = 0.0
        self._fit_size = (0.0, 0.0)
        self._fit_origin = (0.0, 0.0)
        self._scale = 1.0
        self._origin = (0.0, 0.0)
        self._panning = False
        self._pan_start = (0.0, 0.0)
        self._pan_origin = (0.0, 0.0)
        self.canvas_rect = (0.0, 0.0, 0.0, 0.0)
        self._style_theme: Theme | None = None
        self._primary_style: TextButtonStyle | None = None
        self._contrast_control = Drag(drag_style(), "##LocalMatteContrast")
        self._shift_control = Drag(drag_style(), "##LocalMatteShift")
        self._feather_control = Drag(drag_style(), "##LocalMatteFeather")
        self._brush_control = Drag(drag_style(), "##LocalMatteBrushSize")

    @property
    def visible(self) -> bool:
        return self._visible

    @property
    def ready(self) -> bool:
        return self._tools.matte_model in self._raw and self._preview is not None

    # --- lifecycle -----------------------------------------------------------------

    def open(self, elements: DocumentElements, target: str, original: np.ndarray) -> None:
        self.close()
        self._session += 1
        self._visible = True
        self._elements = elements
        self._target = target
        self._original = original
        self._height, self._width = original.shape[:2]
        self._error = ""
        self._missing.clear()
        self.adjust = MatteAdjust()
        self.strokes = ()
        self._strokes_version += 1
        self._stroke_points = []
        self.view = "result"
        self.brush_size = float(max(4, round(max(self._width, self._height) * 0.05)))
        self._fit_size = (0.0, 0.0)
        session = self._session

        def prepare() -> None:
            preview, factor = reduce_rgba(original, _PREVIEW_EDGE)
            if session == self._session:
                self._factor = factor
                self._preview = preview
                self._editor.app._tag_host_redraw()

        threading.Thread(target=prepare, name="local-matte-preview", daemon=True).start()

    def close(self) -> None:
        """Forget the session; a running inference finishes on its thread and is discarded."""
        self._visible = False
        self._session += 1
        self._elements = None
        self._original = None
        self._preview = None
        self._raw = {}
        self._preview_raw = {}
        self._analyzing = ""
        self._baked = []
        self._recomputing = False
        self._pending_bake = None
        self._adjusted = self._stroked = None
        self._adjusted_key = self._stroked_key = None
        self._texture_key = None
        self._panning = False
        self._stroke_points = []
        if self._texture_id:
            self._retired.append(self._texture_id)
            self._texture_id = 0
        self._drop_detail()
        self._detail_requested = None
        self._detail_busy = False
        self._detail_pending = None

    def _drop_detail(self) -> None:
        if self._detail_id:
            self._retired.append(self._detail_id)
            self._detail_id = 0
        self._detail_key = None

    def release_textures(self) -> None:
        for texture_id in self._retired:
            TexturePool.pop_tex(texture_id)
        self._retired.clear()

    # --- drawing -------------------------------------------------------------------

    def draw(self, unit: float) -> None:
        # Textures retired last frame may still have been referenced by its draw data.
        self.release_textures()
        if not self._visible and not imgui.is_popup_open(_POPUP_ID):
            return
        if self._visible and not imgui.is_popup_open(_POPUP_ID):
            imgui.open_popup(_POPUP_ID, imgui.PopupFlags.NO_REOPEN)
        theme = get_theme()
        display = imgui.get_io().display_size
        size = (min(1480.0 * unit, display[0] * 0.94), min(980.0 * unit, display[1] * 0.94))
        imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
        imgui.set_next_window_pos((display[0] * 0.5, display[1] * 0.5), imgui.Cond.ALWAYS, (0.5, 0.5))
        flags = (imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_TITLE_BAR
                 | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_MOVE
                 | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (14.0 * unit, 12.0 * unit))
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.window)
        imgui.push_style_color(imgui.Col.POPUP_BG, theme.palette.bg_base)
        imgui.push_style_color(imgui.Col.MODAL_WINDOW_DIM_BG, theme.palette.modal_dim)
        try:
            opened = imgui.begin_popup_modal(_POPUP_ID, False, flags)[0]
            if opened:
                try:
                    if self._visible:
                        self._draw_contents(unit)
                    if not self._visible:
                        imgui.close_current_popup()
                finally:
                    imgui.end_popup()
        finally:
            imgui.pop_style_color(2)
            imgui.pop_style_var(2)

    def _draw_contents(self, unit: float) -> None:
        self._sync_models()
        header = draw_panel_header(self._editor.app.font_manager, self._header_state, "##LocalMatteHeader",
                                   _T("Remove Background (Local Model)"), IMAGE_EDITOR_HEADER_ICON,
                                   compact=True)
        if header.closed:
            self.close()
            return
        self._handle_keys()
        if not self._visible:
            return
        self._adopt_recompute()
        available_width, available_height = imgui.get_content_region_avail()
        spacing = imgui.get_style().item_spacing
        body_height = max(1.0, available_height)
        inspector_width = min(340.0 * unit, max(1.0, available_width * 0.34))
        canvas_width = max(1.0, available_width - inspector_width - spacing[0])
        theme = get_theme()
        imgui.push_style_color(imgui.Col.CHILD_BG, theme.palette.surface)
        imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, theme.radius.card)
        try:
            if imgui.begin_child("##LocalMatteCanvasHost", (canvas_width, body_height), imgui.ChildFlags.NONE,
                                 imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE):
                self._draw_canvas(unit)
            imgui.end_child()
            imgui.same_line()
            if imgui.begin_child("##LocalMatteInspector", (inspector_width, body_height),
                                 imgui.ChildFlags.BORDERS | imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                                 imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE):
                self._draw_inspector_frame(unit)
            imgui.end_child()
        finally:
            imgui.pop_style_var()
            imgui.pop_style_color()

    def _draw_inspector_frame(self, unit: float) -> None:
        """Scrolling settings above Cancel / Apply pinned to the inspector's bottom."""
        spacing = imgui.get_style().item_spacing[1]
        footer_height = spacing + self._footer_button_height(unit)
        body_height = max(1.0, imgui.get_content_region_avail()[1] - footer_height - spacing)
        imgui.push_style_color(imgui.Col.CHILD_BG, (0.0, 0.0, 0.0, 0.0))
        try:
            if imgui.begin_child("##LocalMatteInspectorBody", (0.0, body_height)):
                self._draw_inspector(unit)
            imgui.end_child()
        finally:
            imgui.pop_style_color()
        self._draw_footer(unit)

    def _handle_keys(self) -> None:
        io = imgui.get_io()
        if io.want_text_input or self._stroke_points:
            return
        if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False):
            self.close()
        elif (io.key_ctrl or io.key_super) and imgui.is_key_pressed(imgui.Key.KEY_Z, False):
            self.undo_stroke()
        elif imgui.is_key_pressed(imgui.Key.KEY_LEFT_BRACKET):
            self.brush_size = max(1.0, self.brush_size / _BRUSH_STEP)
        elif imgui.is_key_pressed(imgui.Key.KEY_RIGHT_BRACKET):
            self.brush_size = min(self._max_brush(), self.brush_size * _BRUSH_STEP)

    def _draw_canvas(self, unit: float) -> None:
        available = imgui.get_content_region_avail()
        size = (max(available[0], 1.0), max(available[1], 1.0))
        imgui.invisible_button("##LocalMatteCanvas", size)
        origin = tuple(imgui.get_item_rect_min())
        self.canvas_rect = (origin[0], origin[1], size[0], size[1])
        hovered = imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
        io = imgui.get_io()
        mouse = (float(io.mouse_pos[0]), float(io.mouse_pos[1]))
        self._fit(origin, size)
        if hovered and io.mouse_wheel != 0.0 and not self._panning:
            self._zoom_at(mouse, _WHEEL_STEP ** max(-50.0, min(50.0, io.mouse_wheel)))
        if hovered and imgui.is_mouse_clicked(imgui.MouseButton.MIDDLE):
            self._panning = True
            self._pan_start = mouse
            self._pan_origin = self._origin
        if self._panning:
            if imgui.is_mouse_down(imgui.MouseButton.MIDDLE):
                self._origin = (self._pan_origin[0] + mouse[0] - self._pan_start[0],
                                self._pan_origin[1] + mouse[1] - self._pan_start[1])
            else:
                self._panning = False
        self._paint(hovered, mouse, io.key_alt)
        self._ensure_texture()
        self._update_detail(origin, size)
        theme = get_theme()
        draw_list = imgui.get_window_draw_list()
        canvas_max = (origin[0] + size[0], origin[1] + size[1])
        image_min = self._origin
        image_max = (image_min[0] + self._width * self._scale, image_min[1] + self._height * self._scale)
        draw_list.push_clip_rect(origin, canvas_max, True)
        self._draw_checkerboard(draw_list, image_min, image_max, origin, canvas_max, unit)
        preview = self._preview
        if self._texture_id and preview is not None:
            # The box-reduced preview may cover a partial block past the right/bottom edge.
            uv_max = (self._width / (preview.shape[1] * self._factor), self._height / (preview.shape[0] * self._factor))
            sharp = self._shows_pixels()
            # A reduced preview has no exact pixels; the detail texture replaces it once settled.
            self._texture_nearest = _sync_nearest(self._texture_id, sharp and self._factor == 1,
                                                  self._texture_nearest)
            draw_list.add_image(self._texture_id, image_min, image_max, (0.0, 0.0), uv_max)
            self._draw_detail(draw_list, image_min, image_max, origin, canvas_max, unit)
            if sharp:
                viewport = (origin[0], origin[1], size[0], size[1])
                draw_pixel_grid(draw_list, viewport, image_min, self._scale,
                                visible_image_rect(viewport, image_min, self._scale, (self._width, self._height)))
        draw_list.add_rect(image_min, image_max, imgui.get_color_u32(theme.palette.border))
        if hovered and self.ready and not self._panning:
            radius = max(1.0, self.brush_size * 0.5 * self._scale)
            draw_list.add_circle(mouse, radius + 1.0, imgui.get_color_u32((0.0, 0.0, 0.0, 0.6)), 0, 2.0)
            draw_list.add_circle(mouse, radius, imgui.get_color_u32((1.0, 1.0, 1.0, 0.9)), 0, 1.0)
            sign = "+" if self.keep != io.key_alt else "-"
            draw_list.add_text((mouse[0] + radius * 0.7 + 4.0 * unit, mouse[1] + radius * 0.7),
                               imgui.get_color_u32(theme.palette.text), sign)
        status = _T("Preparing preview…") if preview is None else (
            _T("Analyzing on this computer…") if self._analyzing else (
                _T("Recomputing edges…") if self._recomputing else ""))
        if status:
            self._draw_pill(draw_list, status, (origin[0] + size[0] * 0.5, origin[1] + size[1] * 0.5), unit,
                            centered=True)
        hint = _T("LMB: paint  ·  Alt: invert  ·  [ ]: brush size  ·  MMB: pan  ·  Wheel: zoom")
        text_height = imgui.calc_text_size(hint)[1]
        self._draw_pill(draw_list, hint, (origin[0] + 10.0 * unit, canvas_max[1] - text_height - 10.0 * unit), unit)
        draw_list.pop_clip_rect()

    @staticmethod
    def _draw_pill(draw_list: imgui.DrawList, text: str, position: tuple[float, float], unit: float,
                   *, centered: bool = False) -> None:
        theme = get_theme()
        width, height = imgui.calc_text_size(text)
        x, y = (position[0] - width * 0.5, position[1] - height * 0.5) if centered else position
        draw_list.add_rect_filled((x - 6.0 * unit, y - 4.0 * unit), (x + width + 6.0 * unit, y + height + 4.0 * unit),
                                  imgui.get_color_u32((*theme.palette.bg_base[:3], 0.88)), 4.0 * unit)
        draw_list.add_text((x, y), imgui.get_color_u32(theme.palette.text), text)

    @staticmethod
    def _draw_checkerboard(draw_list: imgui.DrawList, low: tuple[float, float], high: tuple[float, float],
                           clip_min: tuple[float, float], clip_max: tuple[float, float], unit: float) -> None:
        theme = get_theme()
        light = imgui.get_color_u32(theme.palette.surface_raised)
        dark = imgui.get_color_u32(theme.palette.surface)
        draw_list.add_rect_filled(low, high, dark)
        tile = 12.0 * unit
        start_x = low[0] + max(0, math.floor((clip_min[0] - low[0]) / tile)) * tile
        start_y = low[1] + max(0, math.floor((clip_min[1] - low[1]) / tile)) * tile
        end_x = min(high[0], clip_max[0])
        end_y = min(high[1], clip_max[1])
        y = start_y
        while y < end_y:
            row = round((y - low[1]) / tile)
            x = start_x + (tile if (round((start_x - low[0]) / tile) + row) % 2 else 0.0)
            while x < end_x:
                draw_list.add_rect_filled((x, y), (min(x + tile, high[0]), min(y + tile, high[1])), light)
                x += tile * 2.0
            y += tile

    def _draw_inspector(self, unit: float) -> None:
        editor = self._editor
        control_height = decorated_control_metrics()[0]
        imgui.text(_T("Model"))
        for model_id, description in _MATTE_MODELS:
            spec = MODELS[model_id]
            missing = self._missing_for(model_id)
            if self._button(spec.label, f"##LocalMatteModel-{model_id}", -1.0,
                            selected=self._tools.matte_model == model_id):
                self._select_model(model_id)
            availability = _T("Download {size}").format(size=format_size(sum(item.size for item in missing))) \
                if missing else _T("Installed")
            draw_item_tooltip(editor.app, spec.label, (_T(description), availability),
                              hover_key=f"image-edit:local-matte-{model_id}")
            imgui.text_disabled(f"{_T(description)} · {availability}")
        imgui.spacing()
        self._draw_status(unit)
        imgui.separator()
        imgui.text(_T("View"))
        half = max(1.0, (imgui.get_content_region_avail()[0] - imgui.get_style().item_spacing[0]) * 0.5)
        if self._button(_T("Result"), "##LocalMatteViewResult", half, selected=self.view == "result"):
            self.view = "result"
        imgui.same_line()
        if self._button(_T("Mask"), "##LocalMatteViewMask", half, selected=self.view == "mask"):
            self.view = "mask"
        imgui.spacing()
        imgui.text(_T("Edge"))
        imgui.text_disabled(_T("Contrast"))
        changed, value = self._contrast_control.size(-1.0, control_height).range(0.0, 100.0).speed(0.5) \
            .fmt("%.0f%%").render(self.adjust.contrast)
        if changed:
            self.adjust = MatteAdjust(float(value), self.adjust.shift, self.adjust.feather)
        imgui.text_disabled(_T("Shift Edge"))
        changed, value = self._shift_control.size(-1.0, control_height).range(-MAX_SHIFT, MAX_SHIFT).speed(0.25) \
            .fmt("%.0f px").render(self.adjust.shift)
        if changed:
            self.adjust = MatteAdjust(self.adjust.contrast, float(round(value)), self.adjust.feather)
        imgui.text_disabled(_T("Feather"))
        changed, value = self._feather_control.size(-1.0, control_height).range(0.0, MAX_FEATHER).speed(0.25) \
            .fmt("%.1f px").render(self.adjust.feather)
        if changed:
            self.adjust = MatteAdjust(self.adjust.contrast, self.adjust.shift, float(value))
        imgui.spacing()
        imgui.text(_T("Brush"))
        if self._button(_T("Keep"), "##LocalMatteKeep", half, selected=self.keep):
            self.keep = True
        imgui.same_line()
        if self._button(_T("Remove"), "##LocalMatteRemove", half, selected=not self.keep):
            self.keep = False
        imgui.text_disabled(_T("Brush Size"))
        changed, value = self._brush_control.size(-1.0, control_height).range(1.0, self._max_brush()).speed(1.0) \
            .fmt("%.0f px").render(self.brush_size)
        if changed:
            self.brush_size = float(value)
        imgui.begin_disabled(not self.strokes or not self.ready or self._recomputing or bool(self._stroke_points))
        try:
            if self._button(_T("Recompute"), "##LocalMatteRecompute", -1.0):
                self.recompute()
        finally:
            imgui.end_disabled()
        draw_item_tooltip(editor.app, _T("Recompute"),
                          (_T("Re-estimate the painted areas from image colors so their edges follow the subject."),),
                          hover_key="image-edit:local-matte-recompute")
        baked = self._has_bake()
        imgui.begin_disabled((not self.strokes and not baked) or self._recomputing)
        try:
            if self._button(_T("Undo Stroke"), "##LocalMatteUndoStroke", half):
                self.undo_stroke()
        finally:
            imgui.end_disabled()
        imgui.same_line()
        imgui.begin_disabled((not self.strokes and not baked and self.adjust.identity) or self._recomputing)
        try:
            if self._button(_T("Reset"), "##LocalMatteReset", half):
                self.reset()
        finally:
            imgui.end_disabled()
        draw_item_tooltip(editor.app, _T("Reset"), (_T("Clear brush strokes and edge adjustments."),),
                          hover_key="image-edit:local-matte-reset")

    def _draw_status(self, unit: float) -> None:
        tools = self._tools
        service = tools.service
        model_id = tools.matte_model
        snapshot = service.downloads.snapshot()
        missing = self._missing_for(model_id)
        if snapshot.active:
            self._card.draw(unit, tools.download_spec(snapshot), "download")
            if self._button(_T("Cancel Download"), "##LocalMatteCancelDownload", -1.0):
                service.downloads.cancel()
            self._editor._redraw_after(_REBUILD_INTERVAL)
        elif snapshot.phase == "failed":
            self._card.draw(unit, DownloadProgressSpec(_T("Download failed"), snapshot.error, snapshot.fraction,
                                                       DownloadTone.DANGER), "failed")
            if self._button(_T("Retry Download"), "##LocalMatteRetryDownload", -1.0):
                tools.start_download(model_id)
        elif missing:
            imgui.text_wrapped(_T("This model is downloaded once and then runs offline."))
            label = _T("Download {size}").format(size=format_size(sum(item.size for item in missing)))
            if self._button(label, "##LocalMatteDownload", -1.0, primary=True):
                tools.start_download(model_id)
        elif self._error:
            self._card.draw(unit, DownloadProgressSpec(_T("Background removal failed"), self._error, None,
                                                       DownloadTone.DANGER), "error")
            if self._button(_T("Retry"), "##LocalMatteRetry", -1.0):
                self._error = ""
        elif self._analyzing:
            self._card.draw(unit, DownloadProgressSpec(_T("Analyzing on this computer…"), MODELS[model_id].label,
                                                       None), "analyzing")
            self._editor._redraw_after(_REBUILD_INTERVAL)

    def _footer_button_height(self, unit: float) -> float:
        return max(36.0 * unit, decorated_control_metrics()[0])

    def _draw_footer(self, unit: float) -> None:
        theme = get_theme()
        available = imgui.get_content_region_avail()[0]
        height = self._footer_button_height(unit)
        origin = imgui.get_cursor_screen_pos()
        imgui.get_window_draw_list().add_line(origin, (origin[0] + available, origin[1]),
                                              imgui.get_color_u32(theme.palette.border),
                                              max(1.0, theme.spacing.divider_thickness))
        imgui.set_cursor_screen_pos((origin[0], origin[1] + imgui.get_style().item_spacing[1]))
        width = max(1.0, (available - imgui.get_style().item_spacing[0]) * 0.5)
        if self._button(_T("Cancel"), "##LocalMatteCancel", width, height=height):
            self.close()
            return
        imgui.same_line()
        imgui.begin_disabled(not self.ready or bool(self._stroke_points) or self._recomputing)
        try:
            if self._button(_T("Apply"), "##LocalMatteApply", width, height=height, primary=True):
                self.apply()
        finally:
            imgui.end_disabled()

    def _button(self, label: str, identifier: str, width: float, *, height: float = 0.0,
                selected: bool = False, primary: bool = False) -> bool:
        style = self._primary_button_style() if primary else self._editor._secondary_button_style(selected=selected)
        return Button(style, identifier).size(width, height or decorated_control_metrics()[0]).render(label)

    def _primary_button_style(self) -> TextButtonStyle:
        theme = get_theme()
        if self._style_theme is not theme or self._primary_style is None:
            primary = theme.controls.buttons.primary
            self._primary_style = text_button_style(primary.fill, primary.label, strokes=stroke_layers(primary.stroke))
            self._style_theme = theme
        return self._primary_style

    # --- editing -------------------------------------------------------------------

    def undo_stroke(self) -> None:
        """Drop the last stroke; with none left, undo the last Recompute of this model."""
        if self.strokes:
            self.strokes = self.strokes[:-1]
            self._strokes_version += 1
            return
        model_id = self._tools.matte_model
        for index in range(len(self._baked) - 1, -1, -1):
            if self._baked[index][0] == model_id:
                _, raw, strokes = self._baked.pop(index)
                self._restore_raw(model_id, raw)
                self.strokes = strokes
                self._strokes_version += 1
                return

    def reset(self) -> None:
        model_id = self._tools.matte_model
        bakes = [entry for entry in self._baked if entry[0] == model_id]
        if bakes:
            self._restore_raw(model_id, bakes[0][1])
            self._baked = [entry for entry in self._baked if entry[0] != model_id]
        self.adjust = MatteAdjust()
        self.strokes = ()
        self._strokes_version += 1

    def recompute(self) -> None:
        """Bake the strokes into the model's matte, re-estimated from image colour, on a thread."""
        model_id = self._tools.matte_model
        raw = self._raw.get(model_id)
        original = self._original
        strokes = self.strokes
        if raw is None or original is None or not strokes or self._recomputing:
            return
        session = self._session
        self._recomputing = True

        def run() -> None:
            try:
                alpha = recomputed_work_alpha(original, raw, strokes)
            except (ValueError, MemoryError) as error:
                logger.warning("Matte recompute failed: %s", error)
                alpha = None
            if session == self._session:
                if alpha is not None:
                    self._pending_bake = (model_id, raw, strokes, alpha)
                self._recomputing = False
                self._editor.app._tag_host_redraw()

        threading.Thread(target=run, name="local-matte-recompute", daemon=True).start()

    def _adopt_recompute(self) -> None:
        """Main thread: swap in a finished bake unless the matte or its strokes moved on meanwhile."""
        pending = self._pending_bake
        if pending is None:
            return
        self._pending_bake = None
        model_id, raw, strokes, alpha = pending
        if self._raw.get(model_id) is not raw or self.strokes[:len(strokes)] != strokes:
            return
        self._baked.append((model_id, raw, strokes))
        self._restore_raw(model_id, alpha)
        # Strokes painted while it ran stay live on top of the baked matte.
        self.strokes = self.strokes[len(strokes):]
        self._strokes_version += 1

    def _restore_raw(self, model_id: str, raw: np.ndarray) -> None:
        self._raw[model_id] = raw
        self._preview_raw.pop(model_id, None)
        self._matte_version += 1

    def _has_bake(self) -> bool:
        model_id = self._tools.matte_model
        return any(entry[0] == model_id for entry in self._baked)

    def apply(self) -> None:
        raw = self._raw.get(self._tools.matte_model)
        elements, original = self._elements, self._original
        if raw is None or elements is None or original is None:
            return
        self._tools.commit_matte(elements, self._target, original, raw, self.adjust, self.strokes)
        self.close()

    def _select_model(self, model_id: str) -> None:
        if self._tools.matte_model == model_id:
            return
        self._tools.matte_model = model_id
        self._error = ""

    def _max_brush(self) -> float:
        return float(max(16, max(self._width, self._height) // 2))

    def _paint(self, hovered: bool, mouse: tuple[float, float], invert: bool) -> None:
        if not self.ready or self._panning:
            return
        point = ((mouse[0] - self._origin[0]) / self._scale, (mouse[1] - self._origin[1]) / self._scale)
        if not self._stroke_points:
            if hovered and imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
                self._stroke_keep = self.keep != invert
                self._stroke_points = [point]
            return
        last = self._stroke_points[-1]
        if math.hypot(point[0] - last[0], point[1] - last[1]) >= max(0.5, self.brush_size * 0.05):
            self._stroke_points.append(point)
        if not imgui.is_mouse_down(imgui.MouseButton.LEFT):
            self.strokes = self.strokes + (self._current_stroke(),)
            self._strokes_version += 1
            self._stroke_points = []

    def _current_stroke(self) -> BrushStroke:
        return BrushStroke(self._stroke_keep, self.brush_size * 0.5, tuple(self._stroke_points))

    # --- models and preview ----------------------------------------------------------

    def _missing_for(self, model_id: str) -> tuple[Artifact, ...]:
        missing = self._missing.get(model_id)
        if missing is None:
            missing = self._missing[model_id] = self._tools.service.missing(model_id)
        return missing

    def _sync_models(self) -> None:
        """Re-stat the components after each download transition, then analyze the chosen model."""
        service = self._tools.service
        snapshot = service.downloads.snapshot()
        seen = (snapshot.phase, snapshot.active)
        if seen != self._download_seen:
            self._download_seen = seen
            self._missing.clear()
        model_id = self._tools.matte_model
        if (snapshot.active or self._analyzing or self._error or model_id in self._raw
                or self._original is None or self._missing_for(model_id)):
            return
        self._start_analysis(model_id)

    def _start_analysis(self, model_id: str) -> None:
        original = self._original
        if original is None:
            return
        service = self._tools.service
        session = self._session
        self._analyzing = model_id

        def run() -> None:
            try:
                alpha = matte_work_alpha(service, original, model_id)
            except Exception as error:  # The runtime and model raise their own types; show any of them.
                logger.warning("Local background removal failed: %s", error)
                if session == self._session:
                    self._error = str(error) or type(error).__name__
                    self._analyzing = ""
            else:
                if session == self._session:
                    self._raw[model_id] = alpha
                    self._analyzing = ""
            self._editor.app._tag_host_redraw()

        threading.Thread(target=run, name="local-matte", daemon=True).start()

    def _display_alpha(self) -> np.ndarray | None:
        model_id = self._tools.matte_model
        raw = self._raw.get(model_id)
        preview = self._preview
        if raw is None or preview is None:
            return None
        base = self._preview_raw.get(model_id)
        if base is None:
            base = self._preview_raw[model_id] = resize_alpha(raw, preview.shape[1], preview.shape[0])
        scale = 1.0 / self._factor
        adjusted_key = (model_id, self._matte_version, self.adjust)
        if self._adjusted_key != adjusted_key or self._adjusted is None:
            self._adjusted = adjust_alpha(base, self.adjust, scale)
            self._adjusted_key = adjusted_key
        stroked_key = (model_id, self._matte_version, self.adjust, self._strokes_version)
        if self._stroked_key != stroked_key or self._stroked is None:
            self._stroked = apply_strokes(self._adjusted, self.strokes, scale)
            self._stroked_key = stroked_key
        if self._stroke_points:
            return apply_strokes(self._stroked, (self._current_stroke(),), scale)
        return self._stroked

    def _edit_key(self) -> EditKey:
        return (self._tools.matte_model, self._matte_version, self.adjust, self._strokes_version, self.view)

    def _ensure_texture(self) -> None:
        preview = self._preview
        if preview is None:
            return
        key = (self._edit_key(), len(self._stroke_points), self._tools.matte_model in self._raw)
        if key == self._texture_key and self._texture_id:
            return
        now = monotonic()
        if self._texture_id and now - self._texture_at < _REBUILD_INTERVAL:
            self._editor._redraw_after(_REBUILD_INTERVAL)
            return
        pixels = _compose(preview, self._display_alpha(), self.view)
        texture = TexturePool.create_texture_from_data(ImageData(
            img_path=f"local-matte-preview:{id(self)}", raw_path="", pixels=pixels,
            width=int(preview.shape[1]), height=int(preview.shape[0]), channels=4, success=True))
        if self._texture_id:
            self._retired.append(self._texture_id)
        self._texture_id = TexturePool.push_tex(texture)
        self._texture_nearest = None
        self._texture_key = key
        self._texture_at = now

    # --- display-resolution detail ---------------------------------------------------

    def _update_detail(self, origin: tuple[float, float], size: tuple[float, float]) -> None:
        """Refine the visible area at display resolution once zoom outgrows the preview."""
        now = monotonic()
        view = (self._scale, self._origin)
        if view != self._view_state:
            self._view_state = view
            self._view_changed_at = now
        self._adopt_detail()
        if self._stroke_points:
            return
        target = self._detail_target(origin, size)
        if target is None:
            self._drop_detail()
            return
        if target == self._detail_key or (self._detail_busy and target == self._detail_requested):
            return
        if self._detail_busy or now - self._view_changed_at < _DETAIL_SETTLE:
            self._editor._redraw_after(_DETAIL_SETTLE)
            return
        self._start_detail(target)

    def _detail_target(self, origin: tuple[float, float], size: tuple[float, float]) -> DetailKey | None:
        if self._factor <= 1 or not self.ready or self._scale <= 0.0:
            return None
        factor = max(1, int(math.floor(1.0 / self._scale)))
        if factor >= self._factor:
            return None
        left = (origin[0] - self._origin[0]) / self._scale
        top = (origin[1] - self._origin[1]) / self._scale
        x0 = max(0, int(math.floor(left / factor)) * factor)
        y0 = max(0, int(math.floor(top / factor)) * factor)
        x1 = min(self._width, int(math.ceil((left + size[0] / self._scale) / factor)) * factor)
        y1 = min(self._height, int(math.ceil((top + size[1] / self._scale) / factor)) * factor)
        if x1 <= x0 or y1 <= y0:
            return None
        return self._edit_key(), factor, (x0, y0, x1, y1)

    def _start_detail(self, target: DetailKey) -> None:
        edit, factor, rect = target
        raw = self._raw.get(edit[0])
        original = self._original
        if raw is None or original is None:
            return
        adjust, strokes, view = self.adjust, self.strokes, self.view
        session = self._session
        self._detail_busy = True
        self._detail_requested = target

        def run() -> None:
            try:
                pixels = _detail_pixels(original, raw, factor, rect, adjust, strokes, view)
            except (ValueError, MemoryError) as error:
                logger.warning("Matte detail preview failed: %s", error)
                pixels = None
            if session == self._session:
                if pixels is not None:
                    self._detail_pending = (target, pixels)
                self._detail_busy = False
                self._editor.app._tag_host_redraw()

        threading.Thread(target=run, name="local-matte-detail", daemon=True).start()

    def _adopt_detail(self) -> None:
        pending = self._detail_pending
        if pending is None:
            return
        self._detail_pending = None
        target, pixels = pending
        texture = TexturePool.create_texture_from_data(ImageData(
            img_path=f"local-matte-detail:{id(self)}", raw_path="", pixels=pixels,
            width=int(pixels.shape[1]), height=int(pixels.shape[0]), channels=4, success=True))
        self._drop_detail()
        self._detail_id = TexturePool.push_tex(texture)
        self._detail_nearest = None
        self._detail_key = target
        factor = target[1]
        self._detail_cover = (int(pixels.shape[1]) * factor, int(pixels.shape[0]) * factor)

    def _draw_detail(self, draw_list: imgui.DrawList, image_min: tuple[float, float],
                     image_max: tuple[float, float], clip_min: tuple[float, float],
                     clip_max: tuple[float, float], unit: float) -> None:
        """Overlay the detail texture where it matches the current edits; pan keeps the old one."""
        key = self._detail_key
        if not self._detail_id or key is None or self._stroke_points or key[0] != self._edit_key():
            return
        x0, y0, x1, y1 = key[2]
        scale = self._scale
        low = (image_min[0] + x0 * scale, image_min[1] + y0 * scale)
        high = (image_min[0] + x1 * scale, image_min[1] + y1 * scale)
        clip_low = (max(low[0], clip_min[0]), max(low[1], clip_min[1]))
        clip_high = (min(high[0], clip_max[0]), min(high[1], clip_max[1]))
        if clip_high[0] <= clip_low[0] or clip_high[1] <= clip_low[1]:
            return
        draw_list.push_clip_rect(clip_low, clip_high, True)
        try:
            if self.view == "result":
                self._draw_checkerboard(draw_list, image_min, image_max, clip_low, clip_high, unit)
            # The last block may run past the image edge; show only its in-image part.
            uv_max = ((x1 - x0) / max(1, self._detail_cover[0]), (y1 - y0) / max(1, self._detail_cover[1]))
            self._detail_nearest = _sync_nearest(self._detail_id, key[1] == 1 and self._shows_pixels(),
                                                 self._detail_nearest)
            draw_list.add_image(self._detail_id, low, high, (0.0, 0.0), uv_max)
        finally:
            draw_list.pop_clip_rect()

    # --- view ----------------------------------------------------------------------

    def _shows_pixels(self) -> bool:
        """Exact pixels past 1:1, following the editor's Show Pixels / Smooth Preview choice."""
        return self._editor.canvas.pixel_mode == "pixels" and self._scale >= NATIVE_ZOOM_THRESHOLD

    def _fit(self, origin: tuple[float, float], size: tuple[float, float]) -> None:
        if self._width <= 0 or self._height <= 0:
            return
        if self._fit_size == size:
            # The modal settles its position after the first frames and can be moved;
            # the image keeps its place on the canvas rather than on the screen.
            dx, dy = origin[0] - self._fit_origin[0], origin[1] - self._fit_origin[1]
            if dx or dy:
                self._fit_origin = origin
                self._origin = (self._origin[0] + dx, self._origin[1] + dy)
                self._pan_origin = (self._pan_origin[0] + dx, self._pan_origin[1] + dy)
            return
        self._fit_size = size
        self._fit_origin = origin
        self._scale = min(size[0] / self._width, size[1] / self._height) * 0.94
        self._origin = (origin[0] + (size[0] - self._width * self._scale) * 0.5,
                        origin[1] + (size[1] - self._height * self._scale) * 0.5)

    def _zoom_at(self, anchor: tuple[float, float], factor: float) -> None:
        fit = min(self._fit_size[0] / max(1, self._width), self._fit_size[1] / max(1, self._height))
        scale = max(fit * _MIN_ZOOM, min(max(fit * _MAX_ZOOM, _MAX_PIXEL_SCALE), self._scale * factor))
        ratio = scale / self._scale
        self._origin = (anchor[0] - (anchor[0] - self._origin[0]) * ratio,
                        anchor[1] - (anchor[1] - self._origin[1]) * ratio)
        self._scale = scale


def _sync_nearest(texture_id: int, nearest: bool, applied: bool | None) -> bool | None:
    """Switch a texture between nearest and linear sampling; returns the state now applied."""
    if applied is nearest:
        return applied
    texture = TexturePool.TEXTURE_ID_MAP.get(texture_id)
    # Blender 5.0 lacks filter_mode; its textures already sample nearest.
    if not isinstance(texture, gpu.types.GPUTexture) or not hasattr(texture, "filter_mode"):
        return applied
    texture.filter_mode(not nearest)
    return nearest


def _compose(rgba: np.ndarray, alpha: np.ndarray | None, view: ViewMode) -> np.ndarray:
    """Float RGBA texture pixels: the cut-out result, or the matte as gray."""
    if alpha is not None and view == "mask":
        pixels = np.empty(rgba.shape[:2] + (4,), dtype=np.float32)
        pixels[..., :3] = alpha[..., None]
        pixels[..., 3] = 1.0
        return pixels
    pixels = rgba.astype(np.float32) / 255.0
    if alpha is not None:
        np.minimum(pixels[..., 3], alpha, out=pixels[..., 3])
    return pixels


def _detail_pixels(original: np.ndarray, raw: np.ndarray, factor: int, rect: tuple[int, int, int, int],
                   adjust: MatteAdjust, strokes: Strokes, view: ViewMode) -> np.ndarray:
    """Background thread: the refined result of the source ``rect`` reduced by ``factor``.

    The crop is refined with a margin wide enough for shift and feather to see
    past its edges, so it matches the whole image refined at the same scale.
    """
    height, width = original.shape[:2]
    x0, y0, x1, y1 = rect
    reach = math.ceil(abs(adjust.shift) + adjust.feather)
    margin = (-(-reach // factor) + 2) * factor
    left, top = max(0, x0 - margin), max(0, y0 - margin)
    right, bottom = min(width, x1 + margin), min(height, y1 + margin)
    pixels = box_reduce_rgba(original[top:bottom, left:right], factor)
    rows, cols = pixels.shape[:2]
    scale = 1.0 / factor
    alpha = sample_alpha_region(raw, (width, height), left, top, cols * factor, rows * factor, cols, rows)
    alpha = apply_strokes(adjust_alpha(alpha, adjust, scale), strokes, scale, (float(left), float(top)))
    row0, col0 = (y0 - top) // factor, (x0 - left) // factor
    row1, col1 = row0 + -(-(y1 - y0) // factor), col0 + -(-(x1 - x0) // factor)
    return _compose(pixels[row0:row1, col0:col1], alpha[row0:row1, col0:col1], view)
