"""Photoshop-style options bar: the active tool's name and its inline settings."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from slimgui import imgui

from ...i18n import _T
from ..gui.app.themes import get_theme
from .options_row import OptionsRow
from .workspace_tools import WORKSPACE_TOOLS

if TYPE_CHECKING:
    from .editor_ui import ImageEditModeUI

_TOOL_LABELS = {tool.key: tool.label for tool in WORKSPACE_TOOLS}


class ToolOptions(ABC):
    """The inline settings one workspace tool shows after its name."""

    @abstractmethod
    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        ...


class PixelBrushOptions(ToolOptions):
    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        mode = editor.draw_pixel_target_options(row)
        editor.draw_brush_options(row, "pixel:", dynamics=True, symmetry=True)
        editor._pixel_tools.draw_options_bar(row, mode)


class AdjustOptions(ToolOptions):
    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        editor._pixel_tools.draw_options_bar(row, "adjust")


class FillOptions(ToolOptions):
    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        editor._pixel_tools.draw_options_bar(row, "fill")


class GradientOptions(ToolOptions):
    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        editor._pixel_tools.draw_options_bar(row, "fill", variant="gradient")


class ShapeOptions(ToolOptions):
    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        editor._pixel_tools.draw_options_bar(row, "fill", variant="shape")


class AIOptions(ToolOptions):
    """The AI tool paints the regions an AI edit repaints."""

    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        editor.draw_brush_options(row, "brush:", trailing=editor.feather_options_width(row))
        editor.draw_feather_options(row)


def _draw_to_ai_mask(editor: ImageEditModeUI, row: OptionsRow) -> None:
    row.group()
    imgui.begin_disabled(not editor._selection_tool.selection.active or editor.training_offline)
    try:
        if row.button("##SelectionToAIMask", _T("To AI Mask"), key="selection:to_ai_mask"):
            editor._schedule_action("selection-to-ai-mask", editor._selection_to_ai_mask)
    finally:
        imgui.end_disabled()


class PenOptions(ToolOptions):
    """The pen draws a work path that becomes a selection or a filled pixel layer."""

    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        frame = editor.selection_frame()
        editor._selection_tool.draw_options_bar(row, "pen", frame)
        row.group()
        imgui.begin_disabled(frame is None or editor.canvas.path_gesture_active
                             or editor._work_path_region() is None)
        try:
            if row.button("##PenMakeSelection", _T("Make Selection"), key="pen:make_selection"):
                editor._work_path_to_selection()
            if row.button("##PenRasterize", _T("Rasterize"), key="pen:rasterize"):
                editor._fill_work_path()
        finally:
            imgui.end_disabled()
        imgui.begin_disabled(frame is None or editor.canvas.path_gesture_active or not editor._work_path_drawable()
                             or editor._pixel_tools.commit_pending or editor.pen_edits_vector_layer())
        try:
            if row.button("##PenAddVectorLayer", _T("Add Vector Layer"), key="pen:add_vector_layer"):
                editor._add_work_path_vector_layer()
        finally:
            imgui.end_disabled()
        imgui.begin_disabled(editor.canvas.path_gesture_active)
        try:
            if row.button("##PenClearPath", _T("Clear Path"), key="pen:clear"):
                editor._clear_work_path()
        finally:
            imgui.end_disabled()
        _draw_to_ai_mask(editor, row)


class WandOptions(ToolOptions):
    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        editor.draw_wand_options(row)
        editor._selection_tool.draw_options_bar(row, "wand", editor.selection_frame())
        _draw_to_ai_mask(editor, row)


class MarqueeOptions(ToolOptions):
    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        editor._selection_tool.draw_options_bar(row, "marquee", editor.selection_frame())
        _draw_to_ai_mask(editor, row)


class LassoOptions(ToolOptions):
    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        editor._selection_tool.draw_options_bar(row, "lasso", editor.selection_frame())
        _draw_to_ai_mask(editor, row)


class TextOptions(ToolOptions):
    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        editor.draw_text_options(row)


class CropOptions(ToolOptions):
    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        editor.draw_crop_options(row)


class TransformOptions(ToolOptions):
    def draw(self, editor: ImageEditModeUI, row: OptionsRow) -> None:
        if editor.document is not None:
            editor._elements_panel.draw_transform_options(editor.document, row)


_TOOL_OPTIONS: dict[str, ToolOptions] = {
    "transform": TransformOptions(),
    "pixel_brush": PixelBrushOptions(),
    "adjust": AdjustOptions(),
    "fill": FillOptions(),
    "gradient": GradientOptions(),
    "shape": ShapeOptions(),
    "ai": AIOptions(),
    "pen": PenOptions(),
    "wand": WandOptions(),
    "marquee": MarqueeOptions(),
    "lasso": LassoOptions(),
    "text": TextOptions(),
    "crop": CropOptions(),
}


def tool_options_row_height(unit: float) -> float:
    return round(max(imgui.get_font_size() + 8.0 * unit, 24.0 * unit))


def draw_tool_options_bar(editor: ImageEditModeUI, origin: tuple[float, float], width: float, unit: float) -> float:
    """Draw the bar at ``origin`` and return its height."""
    row_height = tool_options_row_height(unit)
    padding_y = 3.0 * unit
    height = row_height + 2.0 * padding_y
    editor.layout_rects["tool_options"] = (origin[0], origin[1], width, height)
    imgui.set_cursor_screen_pos(origin)
    theme = get_theme()
    imgui.push_style_color(imgui.Col.CHILD_BG, theme.palette.surface)
    imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, theme.radius.panel)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (8.0 * unit, padding_y))
    imgui.push_style_var(imgui.StyleVar.FRAME_PADDING,
                         (imgui.get_style().frame_padding[0], max(0.0, (row_height - imgui.get_font_size()) * 0.5)))
    try:
        visible = imgui.begin_child("##ImageEditToolOptions", (width, height),
                                    imgui.ChildFlags.BORDERS | imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                                    imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        try:
            editor.feather_in_bar = False
            if visible:
                _draw_contents(editor, OptionsRow(row_height, unit, editor.layout_rects))
        finally:
            imgui.end_child()
    finally:
        imgui.pop_style_var(3)
        imgui.pop_style_color()
    return height


def _draw_contents(editor: ImageEditModeUI, row: OptionsRow) -> None:
    row.label(_T(_TOOL_LABELS.get(editor._selected_rail_tool(), "Properties")))
    if editor._preview_session is not None:
        return
    options = _TOOL_OPTIONS.get(editor._workspace_tool)
    if options is not None:
        options.draw(editor, row)
