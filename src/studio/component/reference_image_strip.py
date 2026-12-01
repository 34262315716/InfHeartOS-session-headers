"""A reference-image grid drawn like image generation's reference list.

The box, grid geometry and tool tiles match ``AssetListDescriptorBase``:
thumbnails with a top-right close button and hover preview, an add cell that
opens the file importer, the paste/history tools as full-size tool tiles, and
the box as an asset-drag drop target. The owner keeps the paths and decides
what to keep.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ...utils import get_pref, get_temp_folder
from ...utils.clipboard import read_clipboard, save_clipboard_image
from ..descriptors.asset_list import _calc_asset_grid, hover_preview_allowed, reference_cell_label
from ..descriptors.images import AppHelperDraw
from ..descriptors.media_tool_ui import IconToolCell, draw_icon_tool_grid
from ..descriptors.reference_cell import (
    draw_reference_close_icon,
    reference_close_button,
    render_reference_add_cell,
    render_reference_image_cell,
)
from ..gui.app.themes import get_theme
from ..gui.asset_drag import current_asset_payload
from ..gui.asset_drag_payload import AssetDragPayload, iter_asset_leaves, material_cover_payload
from ..gui.controls import Box, ImageCell
from ..gui.paint import BoxStyle, draw_ellipsized_text
from ..gui.texture import TexturePool
from ..gui.tooltip import HoverRect, draw_item_tooltip, request_item_tooltip
from ..gui.widgets import mouse_hovering_rect
from ..ops import FileCallbackRegistry
from .asset_picker import AssetPicker

if TYPE_CHECKING:
    from ..panels.app import AIStudio

_IMAGE_FILTER_GLOB = "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.tga;*.exr;*.hdr;"
_PICKER_CONFIRM = "Import references"


@dataclass(frozen=True)
class ReferenceBoxRects:
    """Screen rects of a drawn reference layout: the images box and the whole area with tools."""
    images_min: tuple[float, float]
    images_max: tuple[float, float]
    area_max: tuple[float, float]


def draw_reference_box(
    ident: str,
    draw_grid: Callable[[float], None],
    draw_tools: Callable[[], None],
) -> ReferenceBoxRects:
    """Image generation's reference layout: the images box, then the tool tiles below it.

    Mirrors ``AssetListDescriptorBase.display_content`` plus the media toolbar
    drawn after it: the images sit in their own surface box (card rounding,
    item-gap padding, grows with its content, no border) and the tool tiles
    follow in a separate box below.
    """
    theme = get_theme()
    gap = theme.spacing.item_spacing[0]
    imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (gap, gap))
    try:
        with Box(BoxStyle(max(theme.radius.control_inner, theme.radius.card), theme.palette.surface), ident):
            draw_grid(imgui.get_content_region_avail()[0])
    finally:
        imgui.pop_style_var()
    lo = imgui.get_item_rect_min()
    images_hi = imgui.get_item_rect_max()
    draw_tools()
    tools_hi = imgui.get_item_rect_max()
    return ReferenceBoxRects((lo[0], lo[1]), (images_hi[0], images_hi[1]),
                             (max(images_hi[0], tools_hi[0]), max(images_hi[1], tools_hi[1])))


def draw_reference_tools(
    cells: tuple[IconToolCell, ...],
    id_prefix: str,
    on_click: Callable[[int], None],
    on_hover: Callable[[int], None],
) -> None:
    """The reference list's tool tiles at image generation's size and rounding."""
    draw_icon_tool_grid(cells, id_prefix=id_prefix, rounding=get_theme().radius.control_inner,
                        on_click=on_click, on_hover=on_hover)


@dataclass(frozen=True)
class ReferenceStripHooks:
    """The owner's state: current paths, the model's upload limit and the edits it accepts."""
    paths: Callable[[], tuple[str, ...]]
    limit: Callable[[], int]
    add: Callable[[tuple[str, ...]], None]
    remove: Callable[[str], None]
    report: Callable[[str], None]
    visible: Callable[[], bool]


class ReferenceImageStrip:
    def __init__(self, app: AIStudio, ident: str, hooks: ReferenceStripHooks) -> None:
        self.app = app
        self._ident = ident
        self._hooks = hooks
        self._cell = ImageCell(f"##{ident}Grid")
        self._paste_tool = IconToolCell(f"{ident}-paste", "media/paste")
        self._history_tool = IconToolCell(f"{ident}-history", "media/history_import")
        self._tools = (self._paste_tool, self._history_tool)
        self._picker: AssetPicker | None = None

    # -- drawing -------------------------------------------------------------

    def draw(self, label: str) -> None:
        """The reference box with its grid and tools, at the full available width."""
        has_add = self._has_room()
        rects = draw_reference_box(f"##{self._ident}Box", self._draw_grid, self._draw_tools)
        payload = current_asset_payload(self.app)
        if payload is not None:
            accepts = has_add and any(
                item.media_kind == "image" and item.video_frame < 0
                for item in iter_asset_leaves(material_cover_payload(payload)))
            self.app.asset_drag.register_target(
                f"{self._ident}:references", rects.images_min, rects.area_max, label, self._drop_payload, accepts=accepts,
                priority=35, freeze=lambda: self._hooks.visible, materials=True,
            )
        self._draw_picker(label)

    def close(self) -> None:
        picker, self._picker = self._picker, None
        if picker is not None:
            picker.close()
            self.app.asset_library_ui.end_quick_library_session()

    def _has_room(self) -> bool:
        return len(self._hooks.paths()) < self._hooks.limit()

    def _grid_layout(self, width: float, has_add: bool) -> tuple[int, float, float, float]:
        """``(columns, cell, column gap, height)`` in the generators' reference grid geometry."""
        gap = get_theme().spacing.item_spacing[0]
        count = len(self._hooks.paths()) + int(has_add)
        preferred = min(float(get_pref().reference_asset_cell_size), width)
        columns, cell_size, column_gap = _calc_asset_grid(width, count, gap, preferred)
        rows = (count + columns - 1) // columns if columns else 0
        return columns, cell_size, column_gap, rows * cell_size + max(0, rows - 1) * gap

    def _draw_grid(self, available_width: float) -> None:
        paths = self._hooks.paths()
        limit = self._hooks.limit()
        has_add = len(paths) < limit
        columns, cell_size, column_gap, content_height = self._grid_layout(available_width, has_add)
        gap = get_theme().spacing.item_spacing[0]
        origin = imgui.get_cursor_screen_pos()
        imgui.push_style_var(imgui.StyleVar.CELL_PADDING, (gap, gap))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, 0.0))
        try:
            for index in range(len(paths) + int(has_add)):
                imgui.set_cursor_screen_pos((origin[0] + (index % columns) * (cell_size + column_gap),
                                             origin[1] + (index // columns) * (cell_size + gap)))
                imgui.push_id(f"##{self._ident}Reference{index}")
                try:
                    if index < len(paths):
                        self._draw_thumbnail(paths[index], index, cell_size)
                    else:
                        self._draw_add_cell(cell_size)
                finally:
                    imgui.pop_id()
        finally:
            imgui.pop_style_var(2)
        if has_add:
            imgui.set_cursor_screen_pos((origin[0], origin[1] + content_height))
            imgui.dummy((0.0, 0.0))
            return
        imgui.set_cursor_screen_pos((origin[0], origin[1] + content_height + imgui.get_style().item_spacing[1]))
        text = _T("Reference limit reached") if limit > 0 else _T("This model does not accept reference images")
        start = imgui.get_cursor_screen_pos()
        height = imgui.get_text_line_height()
        imgui.dummy((max(1.0, available_width), height))
        truncated = draw_ellipsized_text(
            imgui.get_window_draw_list(), start, (start[0] + available_width, start[1] + height),
            text, get_theme().palette.text_disabled, align=(0.0, 0.5))
        if truncated and imgui.is_item_hovered():
            request_item_tooltip(text)

    def _draw_thumbnail(self, path: str, index: int, size: float) -> None:
        theme = get_theme()
        pref = get_pref()
        texture_id = TexturePool.get_tex_id(path)
        label = reference_cell_label(Path(path).stem, size, show_names=pref.show_reference_asset_names,
                                     shortcut_active=False)
        imgui.begin_group()
        result = render_reference_image_cell(self.app, self._cell, texture_id, size, label, theme,
                                             fit_mode=pref.reference_thumbnail_display_mode)
        is_hovered = not result.active and mouse_hovering_rect(result.pmin, result.pmax)
        dragging = current_asset_payload(self.app) is not None
        close = reference_close_button(f"##{self._ident}Remove", enabled=not dragging)
        if close.clicked:
            self._hooks.remove(path)
        close_hovered = close.pmin is not None and mouse_hovering_rect(close.pmin, close.pmax)
        if not dragging and is_hovered and hover_preview_allowed():
            texture = TexturePool.get_tex(texture_id)
            AppHelperDraw.draw_image_preview_tooltip(
                self.app,
                texture_id,
                Path(path).name,
                details=f"{texture.width}x{texture.height}" if texture is not None else "",
                button_id=f"##{self._ident}Preview{index}",
                anchor=HoverRect(result.pmin, result.pmax),
                preferred="BELOW",
                hover_key=f"{self._ident}:reference:{path}",
                hover_delay_ms=0.0,
            )
        if is_hovered or close_hovered:
            draw_reference_close_icon(close, theme)
        imgui.end_group()

    def _draw_add_cell(self, size: float) -> None:
        label = reference_cell_label(_T("Add"), size, show_names=get_pref().show_reference_asset_names,
                                     shortcut_active=False)
        if render_reference_add_cell(self.app, self._cell, size, label, get_theme()).clicked:
            # Operators cannot open from inside the draw callback.
            self.app.schedule_action(lambda _context: self._open_file_picker())

    def _draw_tools(self) -> None:
        imgui.begin_disabled(not self._has_room())
        imgui.begin_group()
        try:
            draw_reference_tools(
                self._tools,
                f"{self._ident}Tools",
                lambda index: self._run_tool(self._tools[index]),
                lambda index: self._draw_tool_tip(self._tools[index]),
            )
        finally:
            imgui.end_group()
            imgui.end_disabled()

    def _draw_tool_tip(self, tool: IconToolCell) -> None:
        if tool is self._paste_tool:
            title, tip = _T("Paste Image"), _T("Paste the clipboard image as a reference")
        else:
            title, tip = _T("Import from History"), _T("Pick images from the history and asset library")
        draw_item_tooltip(self.app, title, (tip,), hover_key=f"{self._ident}:{tool.key}")

    # -- sources -------------------------------------------------------------

    def _run_tool(self, tool: IconToolCell) -> None:
        if tool is self._paste_tool:
            self.app.schedule_action(lambda _context: self._paste())
        elif self._picker is None:
            picker = AssetPicker(self.app, confirm_label=_PICKER_CONFIRM, draggable=True, focus=True)
            picker.accepted = ("image",)
            self._picker = picker

    def _paste(self) -> None:
        content = read_clipboard()
        paths = list(content.image_file_paths) if content.kind == "image" else []
        if content.kind == "image" and not paths and content.image_bytes:
            folder = get_temp_folder(prefix=f"{self._ident}_reference")
            saved = save_clipboard_image(content, folder, prefix=f"{self._ident}_reference")
            paths = [saved] if saved else []
        if not paths:
            self._hooks.report(_T("Clipboard has no image"))
            return
        self._receive(paths)

    def _open_file_picker(self) -> None:
        if not self._has_room():
            self._hooks.report(_T("Reference limit reached"))
            return
        callback_id = FileCallbackRegistry.register_callback(self._receive)
        if not callback_id:
            self._hooks.report(_T("The file picker is busy. Close it and try again."))
            return
        try:
            bpy.ops.bas.file_importer("INVOKE_DEFAULT", callback_id=callback_id, filter_glob=_IMAGE_FILTER_GLOB)
        except (RuntimeError, TypeError, ValueError) as error:
            FileCallbackRegistry.unregister_callback(callback_id)
            logger.warning("Cannot open the %s reference picker: %s", self._ident, error)
            self._hooks.report(_T(str(error)))

    def _draw_picker(self, label: str) -> None:
        picker = self._picker
        if picker is None:
            return
        payload = picker.draw()
        if payload is None and not picker.cancelled:
            return
        self.close()
        if payload is not None:
            self.app.asset_drag.resolve_for_drop(payload, self._receive_payload, label=label,
                                                 valid=self._hooks.visible)

    def _drop_payload(self, payload: AssetDragPayload) -> bool:
        accepted = self._receive_payload(payload)
        if accepted:
            self.close()
        return accepted

    def _receive_payload(self, payload: AssetDragPayload) -> bool:
        paths = [item.path for item in iter_asset_leaves(material_cover_payload(payload))
                 if item.media_kind == "image" and item.path and item.video_frame < 0]
        if not paths:
            self._hooks.report(_T("No image in the selection"))
            return False
        self._receive(paths)
        return True

    def _receive(self, paths: list[str]) -> None:
        """New, distinct paths within the limit; a selection past the limit is refused whole."""
        if not self._hooks.visible():
            return
        known = set(self._hooks.paths())
        additions = tuple(dict.fromkeys(path for path in paths if path and path not in known))
        if not additions:
            return
        if len(known) + len(additions) > self._hooks.limit():
            self._hooks.report(_T("Reference limit reached"))
            return
        self._hooks.add(additions)
