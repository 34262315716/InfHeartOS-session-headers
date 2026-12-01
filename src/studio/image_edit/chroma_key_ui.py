"""Immediate-mode chroma-key editor hosted by the Studio viewport."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import bpy
import numpy as np
from slimgui import imgui

from ...chroma_key.matting import apply_chroma_key_rgba, estimate_key_color_rgba
from ...chroma_key.result import commit_chroma_key_result, output_path_for
from ...i18n import _T
from ...logger import logger
from ...utils.image_processor import ImageProcessor
from ..gui.panel_header import PanelHeaderState, draw_panel_header
from ..gui.app.themes import Theme, get_theme
from ..gui.controls import Button, Drag, TextButtonStyle, decorated_control_metrics, drag_style, text_button_style
from ..gui.paint import stroke_layers
from ..gui.texture import ImageData, TexturePool
from ..gui.tooltip import draw_item_tooltip
from .editor_surface import ImageEditorSurface, begin_image_editor_inspector
from .options_row import color_bar3

if TYPE_CHECKING:
    from ..panels.app import AIStudio


_WINDOW_ID = "##ChromaKeyEditMode"
_OWNER = "image:chroma-key-mode"
_MIN_ZOOM = 0.08
_MAX_ZOOM = 8.0
_WHEEL_STEP = 1.15


class ChromaKeyModeUI(ImageEditorSurface):
    """Interactive, local chroma-key editor using the shared ImGui shell."""

    # Failures surface as bottom-centre toasts so they never reflow the dialog.
    _error_message = ""
    _error_toast = ""

    @property
    def _error(self) -> str:
        return self._error_message

    @_error.setter
    def _error(self, message: str) -> None:
        self._error_message = message
        self._error_toast = message

    def __init__(self, app: "AIStudio") -> None:
        super().__init__(app, _WINDOW_ID, _OWNER)
        self._header_state = PanelHeaderState()
        self.image_path = ""
        self.width = 0
        self.height = 0
        self._source_pixels: np.ndarray | None = None
        self._preview_pixels: np.ndarray | None = None
        self.key_color = (0.0, 1.0, 0.0)
        self.tolerance = 0.25
        self.falloff = 0.08
        self._replace_image = False
        self._task_id = ""
        self._reference_index = -1
        self._pick_mode = False
        self._show_source = False
        self._error = ""
        self._canvas_center = (0.0, 0.0)
        self._canvas_origin = (0.0, 0.0)
        self._canvas_size = (0.0, 0.0)
        self._image_origin = (0.0, 0.0)
        self._display_size = (0.0, 0.0)
        self._fit_scale = 1.0
        self._zoom = 1.0
        self._pan = (0.0, 0.0)
        self._fit_signature: tuple[int, int, int, int] | None = None
        self._panning = False
        self._pan_origin = (0.0, 0.0)
        self._pan_start = (0.0, 0.0)
        self._preview_signature: tuple[tuple[float, float, float], float, float] | None = None
        self._preview_texture_id = 0
        self._style_theme: Theme | None = None
        self._primary_style: TextButtonStyle | None = None
        self._secondary_style: TextButtonStyle | None = None
        self._selected_style: TextButtonStyle | None = None
        self._tolerance_control = Drag(drag_style(), "##ChromaKeyTolerance")
        self._falloff_control = Drag(drag_style(), "##ChromaKeyFalloff")

    # ------------------------------------------------------------------
    # lifecycle

    def invalidate_layout(self) -> None:
        self._fit_signature = None

    def open(
        self,
        image_path: str,
        *,
        task_id: str = "",
        reference_index: int = -1,
        replace_image: bool = False,
    ) -> None:
        path = Path(image_path)
        if not path.is_file():
            raise ValueError(_T("The selected image cannot be opened locally"))
        pixels = ImageProcessor._load_rgba_array(path.as_posix())
        if pixels is None or pixels.ndim != 3 or pixels.shape[2] != 4:
            raise ValueError(_T("The selected image cannot be opened locally"))
        if self.app.image_edit.visible:
            self.app.image_edit.close(immediate=True)
        if self.app.local_references.visible:
            self.app.local_references.close()
        self.image_path = path.as_posix()
        self.width = int(pixels.shape[1])
        self.height = int(pixels.shape[0])
        self._source_pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
        self._preview_pixels = None
        self.key_color = estimate_key_color_rgba(self._source_pixels)
        self.tolerance = 0.25
        self.falloff = 0.08
        self._replace_image = bool(replace_image)
        self._task_id = task_id
        self._reference_index = int(reference_index)
        self._pick_mode = False
        self._show_source = False
        self._error = ""
        self._preview_signature = None
        self._preview_texture_id = 0
        self._zoom = 1.0
        self._pan = (0.0, 0.0)
        self._fit_signature = None
        self._panning = False
        self.activate_surface()

    def close(self, *, immediate: bool = False) -> None:
        self.close_surface(immediate=immediate)

    def finish_surface_close(self, _context: bpy.types.Context | None = None) -> None:
        self._source_pixels = None
        self._preview_pixels = None
        if self._preview_texture_id:
            TexturePool.pop_tex(self._preview_texture_id)
        self._preview_texture_id = 0
        self.image_path = ""
        self.width = 0
        self.height = 0
        super().finish_surface_close(_context)

    # ------------------------------------------------------------------
    # drawing

    def draw(self) -> None:
        self.draw_surface(self._draw_window)

    def _draw_window(self, unit: float) -> None:
        self._ensure_styles()
        self._draw_header(unit)
        if self._error_toast:
            self.app.push_error_message(self._error_toast)
            self._error_toast = ""
        self._draw_body(unit)
        self._draw_footer(unit)

    def _draw_header(self, unit: float) -> None:
        origin = tuple(imgui.get_cursor_screen_pos())
        available = imgui.get_content_region_avail()[0]
        title = f"{_T('Chroma Key')}  ·  {Path(self.image_path).name}"
        header = draw_panel_header(
            self.app.font_manager, self._header_state, "##ChromaKeyHeader",
            title, "panels/sidebar/canvas", unit=unit,
        )
        if header.closed:
            self.close()
        self.layout_rects["header"] = (origin[0], origin[1], available, header.title_rect[3])
        self.layout_rects["close"] = header.close_rect

    def _draw_body(self, unit: float) -> None:
        available_width, available_height = imgui.get_content_region_avail()
        gap = imgui.get_style().item_spacing[0]
        footer_height = max(58.0 * unit, decorated_control_metrics()[0] * 1.6)
        body_height = max(1.0, available_height - footer_height - gap)
        canvas_min_width = min(180.0 * unit, max(1.0, available_width * 0.30))
        inspector_width = min(332.0 * unit, max(250.0 * unit, available_width * 0.30),
                              max(1.0, available_width - canvas_min_width - gap))
        canvas_width = max(1.0, available_width - inspector_width - gap)
        origin = imgui.get_cursor_screen_pos()
        self.layout_rects["canvas"] = (origin[0], origin[1], canvas_width, body_height)
        self.layout_rects["inspector"] = (origin[0] + canvas_width + gap, origin[1], inspector_width, body_height)
        if imgui.begin_child(
            "##ChromaKeyCanvasHost",
            (canvas_width, body_height),
            imgui.ChildFlags.BORDERS | imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
            imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE,
        ):
            self._draw_canvas(unit)
        imgui.end_child()
        imgui.same_line()
        theme = get_theme()
        imgui.push_style_color(imgui.Col.CHILD_BG, theme.palette.surface)
        imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, theme.radius.card)
        try:
            if begin_image_editor_inspector(
                "##ChromaKeyInspector",
                (inspector_width, body_height),
                unit,
            ):
                self._draw_inspector(unit)
            imgui.end_child()
        finally:
            imgui.pop_style_var()
            imgui.pop_style_color()
        imgui.set_cursor_screen_pos((origin[0], origin[1] + body_height))

    def _draw_canvas(self, unit: float) -> None:
        available = imgui.get_content_region_avail()
        imgui.invisible_button("##ChromaKeyCanvas", (max(available[0], 1.0), max(available[1], 1.0)))
        origin = tuple(imgui.get_item_rect_min())
        size = (max(available[0], 1.0), max(available[1], 1.0))
        self._canvas_origin = origin
        self._canvas_size = size
        self._canvas_center = (origin[0] + size[0] * 0.5, origin[1] + size[1] * 0.5)
        hovered = imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
        self._fit_once(origin, size)
        io = imgui.get_io()
        mouse = (float(io.mouse_pos[0]), float(io.mouse_pos[1]))
        if hovered and io.mouse_wheel != 0.0 and not self._panning:
            self._zoom_at_center(_WHEEL_STEP ** max(-50.0, min(50.0, io.mouse_wheel)))
        if hovered and imgui.is_mouse_clicked(imgui.MouseButton.MIDDLE):
            self._panning = True
            self._pan_origin = self._pan
            self._pan_start = mouse
            self._fit_signature = None
        if self._panning:
            if imgui.is_mouse_down(imgui.MouseButton.MIDDLE):
                self._pan = (
                    self._pan_origin[0] + mouse[0] - self._pan_start[0],
                    self._pan_origin[1] + mouse[1] - self._pan_start[1],
                )
            else:
                self._panning = False
        self._image_origin = self._pan
        self._ensure_preview()
        draw_list = imgui.get_window_draw_list()
        theme = get_theme()
        canvas_max = (origin[0] + size[0], origin[1] + size[1])
        draw_list.add_rect_filled(origin, canvas_max, imgui.get_color_u32(theme.palette.bg_base))
        image_origin = self._image_origin
        image_max = (image_origin[0] + self._display_size[0], image_origin[1] + self._display_size[1])
        draw_list.push_clip_rect(origin, canvas_max, True)
        self._draw_checkerboard(draw_list, image_origin, image_max,
                                1.0 / max(float(self.app.screen_scale), 1e-6))
        texture_id = self._source_texture_id() if self._show_source else self._preview_texture_id
        if texture_id:
            draw_list.add_image(texture_id, image_origin, image_max)
        draw_list.add_rect(image_origin, image_max, imgui.get_color_u32(theme.palette.border))
        draw_list.pop_clip_rect()
        if hovered and self._pick_mode and imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
            self._pick_at(mouse)
        hint = _T("Click the image to sample a color") if self._pick_mode else _T("MMB: pan  ·  Wheel: zoom")
        text_size = imgui.calc_text_size(hint)
        padding = 10.0 * unit
        hint_min = (origin[0] + padding, origin[1] + size[1] - text_size[1] - padding)
        draw_list.add_rect_filled(
            (hint_min[0] - 6.0 * unit, hint_min[1] - 4.0 * unit),
            (hint_min[0] + text_size[0] + 6.0 * unit, hint_min[1] + text_size[1] + 4.0 * unit),
            imgui.get_color_u32((*theme.palette.bg_base[:3], 0.88)),
            4.0 * unit,
        )
        draw_list.add_text(hint_min, imgui.get_color_u32(theme.palette.text), hint)

    def _draw_checkerboard(self, draw_list: imgui.DrawList, low: tuple[float, float], high: tuple[float, float], unit: float) -> None:
        tile = max(16.0 * unit, 32.0 * unit)
        theme = get_theme()
        light = imgui.get_color_u32(theme.palette.surface_raised)
        dark = imgui.get_color_u32(theme.palette.surface)
        x = low[0]
        column = 0
        while x < high[0]:
            y = low[1]
            row = 0
            while y < high[1]:
                color = light if (column + row) % 2 == 0 else dark
                draw_list.add_rect_filled((x, y), (min(x + tile, high[0]), min(y + tile, high[1])), color)
                y += tile
                row += 1
            x += tile
            column += 1

    def _draw_inspector(self, unit: float) -> None:
        imgui.text(_T("Chroma Key"))
        imgui.text_disabled(Path(self.image_path).name)
        imgui.text_disabled(f"{self.width} × {self.height} px")
        imgui.spacing()
        key = self.key_color
        _enabled, changed, color = color_bar3("##ChromaKeyColor", _T("Key Color"), (key[0], key[1], key[2]))
        if changed:
            self.key_color = tuple(float(max(0.0, min(1.0, value))) for value in color)
            self._preview_signature = None
        if Button(self._secondary_button_style(), "##ChromaKeyPickColor").size(-1.0, decorated_control_metrics()[0]).render(
            _T("Pick from image") if not self._pick_mode else _T("Picking…")
        ):
            self._pick_mode = not self._pick_mode
        draw_item_tooltip(
            self.app,
            _T("Pick Key Color"),
            (_T("Click a background pixel in the preview."),),
            hover_key="chroma-key:pick",
        )
        imgui.spacing()
        imgui.text(_T("Tolerance"))
        changed, value = self._tolerance_control.size(-1.0, decorated_control_metrics()[0]).range(0.0, 1.0).speed(0.005).fmt("%.3f").render(self.tolerance)
        if changed:
            self.tolerance = float(value)
            self._preview_signature = None
        imgui.text(_T("Feather"))
        changed, value = self._falloff_control.size(-1.0, decorated_control_metrics()[0]).range(0.0, 1.0).speed(0.005).fmt("%.3f").render(self.falloff)
        if changed:
            self.falloff = float(value)
            self._preview_signature = None
        imgui.spacing()
        imgui.text(_T("Preview"))
        width = imgui.get_content_region_avail()[0]
        gap = imgui.get_style().item_spacing[0]
        button_width = max(1.0, (width - gap) * 0.5)
        if Button(self._secondary_button_style(selected=not self._show_source), "##ChromaKeyPreview").size(button_width, decorated_control_metrics()[0]).render(_T("Result")):
            self._show_source = False
        imgui.same_line()
        if Button(self._secondary_button_style(selected=self._show_source), "##ChromaKeyOriginal").size(button_width, decorated_control_metrics()[0]).render(_T("Original")):
            self._show_source = True

    def _draw_footer(self, unit: float) -> None:
        theme = get_theme()
        available = imgui.get_content_region_avail()[0]
        height = max(46.0 * unit, decorated_control_metrics()[0])
        origin = imgui.get_cursor_screen_pos()
        imgui.get_window_draw_list().add_line(
            (origin[0], origin[1]),
            (origin[0] + available, origin[1]),
            imgui.get_color_u32(theme.palette.border),
            max(1.0, theme.spacing.divider_thickness),
        )
        imgui.set_cursor_screen_pos((origin[0], origin[1] + imgui.get_style().item_spacing[1]))
        button_width = max(1.0, (available - imgui.get_style().item_spacing[0]) * 0.5)
        if Button(self._secondary_button_style(), "##ChromaKeyCancel").size(button_width, height).render(_T("Cancel")):
            self.close()
        imgui.same_line()
        if Button(self._primary_button_style(), "##ChromaKeyApply").size(button_width, height).render(_T("Apply Chroma Key")):
            self._apply()

    # ------------------------------------------------------------------
    # preview and canvas helpers

    def _ensure_preview(self) -> None:
        source = self._source_pixels
        if source is None:
            return
        signature = (self.key_color, float(self.tolerance), float(self.falloff))
        if self._preview_signature == signature and self._preview_pixels is not None:
            return
        try:
            preview = apply_chroma_key_rgba(
                source,
                self.key_color,
                tolerance=self.tolerance,
                falloff=self.falloff,
            )
        except (TypeError, ValueError) as error:
            self._error = str(error)
            return
        self._preview_pixels = preview
        self._preview_signature = signature
        texture_pixels = preview
        texture_limit = 2048
        if max(self.width, self.height) > texture_limit:
            stride = int(np.ceil(max(self.width, self.height) / texture_limit))
            texture_pixels = np.ascontiguousarray(preview[::stride, ::stride])
        data = ImageData(
            img_path=f"chroma-key-preview:{id(self)}",
            raw_path="",
            pixels=texture_pixels.astype(np.float32) / 255.0,
            width=int(texture_pixels.shape[1]),
            height=int(texture_pixels.shape[0]),
            channels=4,
            success=True,
        )
        texture = TexturePool.create_texture_from_data(data)
        if self._preview_texture_id:
            TexturePool.pop_tex(self._preview_texture_id)
        self._preview_texture_id = TexturePool.push_tex(texture)
        self._error = ""

    def _source_texture_id(self) -> int:
        return TexturePool.get_tex_id(self.image_path) if self.image_path else 0

    def _fit_once(self, origin: tuple[float, float], size: tuple[float, float]) -> None:
        signature = (self.width, self.height, int(round(size[0])), int(round(size[1])))
        if self._fit_signature == signature and self._display_size != (0.0, 0.0):
            self._display_size = (self.width * self._fit_scale * self._zoom, self.height * self._fit_scale * self._zoom)
            return
        self._fit_signature = signature
        self._zoom = 1.0
        self._fit_scale = min(size[0] / max(1, self.width), size[1] / max(1, self.height))
        self._display_size = (max(1.0, self.width * self._fit_scale), max(1.0, self.height * self._fit_scale))
        self._image_origin = (
            origin[0] + (size[0] - self._display_size[0]) * 0.5,
            origin[1] + (size[1] - self._display_size[1]) * 0.5,
        )
        self._pan = self._image_origin

    def _zoom_at_center(self, factor: float) -> None:
        old_zoom = self._zoom
        self._zoom = max(_MIN_ZOOM, min(_MAX_ZOOM, old_zoom * factor))
        if abs(self._zoom - old_zoom) <= 1e-6:
            return
        center = self._canvas_center
        ratio = self._zoom / old_zoom
        self._pan = (
            center[0] - (center[0] - self._pan[0]) * ratio,
            center[1] - (center[1] - self._pan[1]) * ratio,
        )
        self._display_size = (self.width * self._fit_scale * self._zoom, self.height * self._fit_scale * self._zoom)
        self._image_origin = self._pan

    def _pick_at(self, mouse: tuple[float, float]) -> None:
        if self._source_pixels is None:
            return
        width, height = self._display_size
        if width <= 0.0 or height <= 0.0:
            return
        nx = (mouse[0] - self._image_origin[0]) / width
        ny = (mouse[1] - self._image_origin[1]) / height
        if not 0.0 <= nx <= 1.0 or not 0.0 <= ny <= 1.0:
            return
        x = min(self.width - 1, max(0, int(nx * self.width)))
        y = min(self.height - 1, max(0, int(ny * self.height)))
        self.key_color = tuple(float(value) / 255.0 for value in self._source_pixels[y, x, :3])
        self._pick_mode = False
        self._preview_signature = None

    # ------------------------------------------------------------------
    # actions and style cache

    def _apply(self) -> None:
        if self._source_pixels is None or self._preview_pixels is None:
            self._error = _T("The source image is unavailable")
            return
        try:
            output = output_path_for(self.image_path)
            if not ImageProcessor._save_rgba_array(output.as_posix(), self._preview_pixels):
                raise OSError(_T("The chroma-key result could not be written"))
            commit_chroma_key_result(
                self.image_path,
                output,
                replace_image=self._replace_image,
                task_id=self._task_id,
                reference_index=self._reference_index,
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            logger.warning("chroma-key result commit failed: %s", error)
            self._error = str(error)
            return
        self.app.push_success_message(_T("Chroma key applied"))
        self.close(immediate=True)

    def _ensure_styles(self) -> None:
        theme = get_theme()
        if self._style_theme is theme:
            return
        primary = theme.controls.buttons.primary
        secondary = theme.controls.buttons.secondary
        selected = theme.controls.buttons.selected
        self._primary_style = text_button_style(primary.fill, primary.label, strokes=stroke_layers(primary.stroke))
        self._secondary_style = text_button_style(secondary.fill, secondary.label, strokes=stroke_layers(secondary.stroke))
        self._selected_style = text_button_style(selected.fill, selected.label, strokes=stroke_layers(selected.stroke))
        self._style_theme = theme

    def _primary_button_style(self) -> TextButtonStyle:
        self._ensure_styles()
        if self._primary_style is None:
            raise RuntimeError("Chroma-key primary style is unavailable")
        return self._primary_style

    def _secondary_button_style(self, *, selected: bool = False) -> TextButtonStyle:
        self._ensure_styles()
        if self._secondary_style is None:
            raise RuntimeError("Chroma-key secondary style is unavailable")
        if selected and self._selected_style is not None:
            return self._selected_style
        return self._secondary_style
