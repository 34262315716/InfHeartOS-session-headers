"""Canvas rulers and draggable guides for the image workspace."""
from __future__ import annotations

import math

from slimgui import imgui

from .snapping import SNAP_DISTANCE, Frame, GuideAxis, Guides, Point, SnapPoint

Rect = tuple[float, float, float, float]

_RULER_SIZE = 16.0
_GUIDE_GRIP = 4.0
_GUIDE_COLOR = 0xFFFFD000
_GUIDE_ACTIVE_COLOR = 0xFFFFFF60
_MAJOR_STEPS = (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000, 20000, 50000)


def major_step(scale: float, min_spacing: float) -> int:
    """Smallest round document step whose screen spacing reaches ``min_spacing``."""
    for step in _MAJOR_STEPS:
        if step * scale >= min_spacing:
            return step
    return _MAJOR_STEPS[-1]


def minor_divisions(step: int) -> int:
    return 5 if step % 5 == 0 and step >= 5 else 2 if step % 2 == 0 else 1


class CanvasRulers:
    """Rulers along the canvas viewport; drag from them to place guides, Ctrl+drag a guide to move it."""

    def __init__(self) -> None:
        self.guides = Guides()
        self.show_rulers = False
        self.snap_enabled = True
        self.show_guides = True
        self._document_id: str | None = None
        self._drag: tuple[GuideAxis, int] | None = None

    @property
    def dragging(self) -> bool:
        return self._drag is not None

    def sync_document(self, document_id: str) -> None:
        """Guides belong to one document and are not saved with it."""
        if document_id != self._document_id:
            self._document_id = document_id
            self._drag = None
            self.guides.clear()

    def clear(self) -> None:
        self._drag = None
        self.guides.clear()

    def ruler_size(self, unit: float) -> float:
        return _RULER_SIZE * unit if self.show_rulers else 0.0

    def snapper(self, frame: Frame, scale: float) -> SnapPoint | None:
        """Snap in document pixels with a constant on-screen distance; ``scale`` is screen px per document px."""
        if not self.snap_enabled or scale <= 0.0:
            return None
        guides = self.guides if self.show_guides else Guides()
        threshold = SNAP_DISTANCE / scale
        return lambda point: guides.snap(point, frame, threshold)

    def draw(self, viewport: Rect, origin: Point, scale: float, unit: float) -> None:
        """Guides, rulers and guide grips over the canvas; call after the canvas tools have drawn."""
        if scale <= 0.0:
            return
        io = imgui.get_io()
        mouse = (float(io.mouse_pos[0]), float(io.mouse_pos[1]))
        document = ((mouse[0] - origin[0]) / scale, (mouse[1] - origin[1]) / scale)
        self._update_drag(viewport, mouse, document, unit)
        if self.show_guides:
            self._draw_guides(viewport, origin, scale)
            self._draw_grips(viewport, origin, scale, unit, ctrl=bool(io.key_ctrl or io.key_super))
        if self.show_rulers:
            self._draw_rulers(viewport, origin, scale, unit, document)

    def _update_drag(self, viewport: Rect, mouse: Point, document: Point, unit: float) -> None:
        drag = self._drag
        if drag is None:
            return
        axis, index = drag
        if index >= len(self.guides.positions(axis)):
            self._drag = None
            return
        imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_EW if axis == "vertical" else imgui.MouseCursor.RESIZE_NS)
        if imgui.is_mouse_down(imgui.MouseButton.LEFT):
            self.guides.move(axis, index, document[0] if axis == "vertical" else document[1])
            return
        self._drag = None
        ruler = self.ruler_size(unit)
        inside = (viewport[0] + ruler <= mouse[0] < viewport[0] + viewport[2]
                  and viewport[1] + ruler <= mouse[1] < viewport[1] + viewport[3])
        if not inside:
            self.guides.remove(axis, index)

    def _draw_guides(self, viewport: Rect, origin: Point, scale: float) -> None:
        draw_list = imgui.get_window_draw_list()
        x0, y0, x1, y1 = viewport[0], viewport[1], viewport[0] + viewport[2], viewport[1] + viewport[3]
        draw_list.push_clip_rect((x0, y0), (x1, y1), True)
        try:
            for axis in ("vertical", "horizontal"):
                for index, value in enumerate(self.guides.positions(axis)):
                    color = _GUIDE_ACTIVE_COLOR if self._drag == (axis, index) else _GUIDE_COLOR
                    if axis == "vertical":
                        x = math.floor(origin[0] + value * scale) + 0.5
                        draw_list.add_line((x, y0), (x, y1), color, 1.0)
                    else:
                        y = math.floor(origin[1] + value * scale) + 0.5
                        draw_list.add_line((x0, y), (x1, y), color, 1.0)
        finally:
            draw_list.pop_clip_rect()

    def _draw_grips(self, viewport: Rect, origin: Point, scale: float, unit: float, *, ctrl: bool) -> None:
        # Grip children only exist while Ctrl is held so plain clicks still reach the active tool.
        if not ctrl or self._drag is not None:
            return
        grip = _GUIDE_GRIP * unit
        ruler = self.ruler_size(unit)
        left, top = viewport[0] + ruler, viewport[1] + ruler
        right, bottom = viewport[0] + viewport[2], viewport[1] + viewport[3]
        for axis in ("vertical", "horizontal"):
            for index, value in enumerate(self.guides.positions(axis)):
                if axis == "vertical":
                    x = origin[0] + value * scale
                    if not left <= x < right:
                        continue
                    rect = (x - grip, top, grip * 2.0, bottom - top)
                else:
                    y = origin[1] + value * scale
                    if not top <= y < bottom:
                        continue
                    rect = (left, y - grip, right - left, grip * 2.0)
                if self._grip(f"##WorkspaceGuide{axis}{index}", rect, axis):
                    self._drag = (axis, index)

    @staticmethod
    def _grip(ident: str, rect: Rect, axis: GuideAxis) -> bool:
        if rect[2] <= 0.0 or rect[3] <= 0.0:
            return False
        imgui.set_cursor_screen_pos(rect[:2])
        activated = False
        if imgui.begin_child(ident, rect[2:], imgui.ChildFlags.NONE,
                             imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_BACKGROUND):
            imgui.invisible_button(ident + "Button", rect[2:])
            if imgui.is_item_hovered():
                imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_EW if axis == "vertical"
                                       else imgui.MouseCursor.RESIZE_NS)
            activated = imgui.is_item_activated()
        imgui.end_child()
        return activated

    def _draw_rulers(self, viewport: Rect, origin: Point, scale: float, unit: float, document: Point) -> None:
        size = _RULER_SIZE * unit
        x, y, width, height = viewport
        top = (x + size, y, width - size, size)
        left = (x, y + size, size, height - size)
        background = imgui.get_color_u32(imgui.Col.FRAME_BG)
        tick = imgui.get_color_u32(imgui.Col.TEXT_DISABLED)
        text = imgui.get_color_u32(imgui.Col.TEXT_DISABLED)
        draw_list = imgui.get_window_draw_list()
        draw_list.add_rect_filled((x, y), (x + size, y + size), background)
        font_size = max(1.0, 9.0 * unit)
        step = major_step(scale, 56.0 * unit)
        divisions = minor_divisions(step)
        for axis, rect in (("horizontal", top), ("vertical", left)):
            if rect[2] <= 0.0 or rect[3] <= 0.0:
                continue
            imgui.set_cursor_screen_pos(rect[:2])
            if imgui.begin_child("##WorkspaceRuler" + axis, rect[2:], imgui.ChildFlags.NONE,
                                 imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_BACKGROUND):
                imgui.invisible_button("##WorkspaceRulerButton" + axis, rect[2:])
                if imgui.is_item_activated():
                    index = self.guides.add(axis, document[1] if axis == "horizontal" else document[0])
                    if index is not None:
                        self._drag = (axis, index)
                ruler_list = imgui.get_window_draw_list()
                ruler_list.add_rect_filled(rect[:2], (rect[0] + rect[2], rect[1] + rect[3]), background)
                self._draw_ticks(ruler_list, axis, rect, origin, scale, step, divisions, size,
                                 tick, text, font_size, document)
            imgui.end_child()

    @staticmethod
    def _draw_ticks(draw_list: imgui.DrawList, axis: GuideAxis, rect: Rect, origin: Point, scale: float,
                    step: int, divisions: int, size: float, tick: int, text: int, font_size: float,
                    document: Point) -> None:
        horizontal = axis == "horizontal"
        start, length = (rect[0], rect[2]) if horizontal else (rect[1], rect[3])
        base = origin[0] if horizontal else origin[1]
        edge = rect[1] + size if horizontal else rect[0] + size
        minor = step / divisions
        first = math.floor((start - base) / scale / minor)
        last = math.ceil((start + length - base) / scale / minor)
        font = imgui.get_font()
        for count in range(first, last + 1):
            value = count * minor
            position = math.floor(base + value * scale) + 0.5
            if not start <= position < start + length:
                continue
            major = count % divisions == 0
            depth = size * (0.75 if major else 0.3)
            if horizontal:
                draw_list.add_line((position, edge - depth), (position, edge), tick, 1.0)
                if major:
                    draw_list.add_text(font, font_size, (position + 2.0, rect[1]), text, str(round(value)))
            else:
                draw_list.add_line((edge - depth, position), (edge, position), tick, 1.0)
                if major:
                    for offset, digit in enumerate(str(round(value))):
                        draw_list.add_text(font, font_size, (rect[0] + 1.0, position + 1.0 + offset * font_size * 0.9),
                                           text, digit)
        mouse = (document[0] if horizontal else document[1]) * scale + base
        if start <= mouse < start + length:
            low = (mouse, rect[1]) if horizontal else (rect[0], mouse)
            high = (mouse, edge) if horizontal else (edge, mouse)
            draw_list.add_line(low, high, imgui.get_color_u32(imgui.Col.TEXT), 1.0)
