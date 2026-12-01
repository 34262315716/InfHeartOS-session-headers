"""Photoshop-style layer rows shared by the image editor and the component gallery."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TYPE_CHECKING

from slimgui import imgui

from ....i18n import _T
from ..app.style_scopes import push_text_input
from ..app.themes import get_theme
from ..app.themes.scheme import Color, state
from ..controls import IconButton, icon_button_style
from ..material_symbols import material_icon
from ..paint import draw_centered_icon, draw_ellipsized_text, draw_visibility_eye
from ..tooltip import request_item_tooltip

if TYPE_CHECKING:
    from ..app.themes import Theme
    from ..controls import IconButtonStyle


LayerEventKind = Literal["select", "toggle_visible", "toggle_expanded", "toggle_locked", "select_mask", "rename",
                         "context", "reorder"]


@dataclass(frozen=True)
class LayerRow:
    """One visible row; ``visible=None`` hides the eye (Photoshop's background)."""

    key: str
    name: str
    thumbnail: int | None = None
    thumbnail_size: tuple[int, int] = (1, 1)
    mask_thumbnail: int | None = None
    mask_enabled: bool = True
    visible: bool | None = True
    locked: bool = False
    selected: bool = False
    mask_target: bool = False
    depth: int = 0
    group: bool = False
    expanded: bool = True
    renamable: bool = True
    lockable: bool = True
    draggable: bool = True


@dataclass(frozen=True)
class LayerEvent:
    """``reorder`` drops ``key`` above ``target`` (below it when ``below``)."""

    key: str
    kind: LayerEventKind
    shift: bool = False
    text: str = ""
    target: str = ""
    below: bool = False


@dataclass(frozen=True)
class LayerAction:
    key: str
    icon: str
    tooltip: str
    enabled: bool = True


@dataclass(frozen=True)
class _Colors:
    list_bg: Color
    row_hover: Color
    row_selected: Color
    divider: Color
    text: Color
    text_muted: Color
    target: Color
    drop: Color
    checker_light: Color
    checker_dark: Color
    mask_disabled: Color


def _visibility_tint(visible: bool, over_eye: bool, colors: _Colors) -> Color:
    """Hidden layers keep a dimmed eye so the toggle stays discoverable."""
    if visible:
        return colors.text
    return (*colors.text_muted[:3], 0.8 if over_eye else 0.3)


class LayerList:
    """Rows and the bottom action bar return events only; the caller owns layers.

    ``identifier`` must be stable per owner. Rows are listed top-most first.
    """

    def __init__(self, identifier: str) -> None:
        self.identifier = identifier
        self._theme: Theme | None = None
        self._colors: _Colors | None = None
        self._action_style: IconButtonStyle | None = None
        self._renaming = ""
        self._rename_text = ""
        self._rename_focus = False
        self._rename_wait = 0
        self._drag_key = ""
        self._row_spans: list[tuple[str, float, float]] = []

    @property
    def renaming(self) -> str:
        return self._renaming

    def begin_rename(self, key: str, name: str) -> None:
        self._renaming, self._rename_text, self._rename_focus = key, name, True
        self._rename_wait = 0

    def _resolve(self) -> _Colors:
        theme = get_theme()
        if theme is not self._theme or self._colors is None:
            palette = theme.palette
            self._theme = theme
            self._colors = _Colors(
                list_bg=palette.input_area_bg,
                row_hover=palette.surface_hovered,
                row_selected=(*palette.accent[:3], 0.32),
                divider=palette.divider,
                text=palette.text,
                text_muted=palette.text_muted,
                target=palette.text,
                drop=palette.accent,
                checker_light=(0.78, 0.78, 0.78, 1.0),
                checker_dark=(0.58, 0.58, 0.58, 1.0),
                mask_disabled=(*palette.input_area_bg[:3], 0.68),
            )
            self._action_style = icon_button_style(
                state((0.0, 0.0, 0.0, 0.0), palette.surface_hovered),
                state(palette.text_muted, palette.text, disabled=palette.text_disabled),
                rounding=theme.radius.control_inner,
            )
        return self._colors

    def render(self, rows: Sequence[LayerRow], unit: float, height: float) -> LayerEvent | None:
        colors = self._resolve()
        event: LayerEvent | None = None
        if self._renaming and all(row.key != self._renaming for row in rows):
            self._renaming = ""
        if self._drag_key and all(row.key != self._drag_key for row in rows):
            self._drag_key = ""
        self._row_spans.clear()
        imgui.push_style_color(imgui.Col.CHILD_BG, colors.list_bg)
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, 0.0))
        try:
            visible = imgui.begin_child("##" + self.identifier + "Rows", (0.0, height), imgui.ChildFlags.NONE)
            try:
                if visible:
                    dl = imgui.get_window_draw_list()
                    width = max(1.0, imgui.get_content_region_avail()[0])
                    for row in rows:
                        result = self._row(dl, row, unit, width, colors)
                        if result is not None:
                            event = result
                    # Each row ends with a cursor move to its unrounded bottom; with
                    # a fractional row height (UI size below 100%) the last one lands
                    # a fraction of a pixel past the content ImGui recorded, and
                    # end_child reports it. An item settles it without moving rows.
                    imgui.dummy((0.0, 0.0))
                    if self._drag_key:
                        dropped = self._drag(dl, unit, width, colors)
                        if dropped is not None:
                            event = dropped
            finally:
                imgui.end_child()
        finally:
            imgui.pop_style_var()
            imgui.pop_style_color()
        return event

    def _drop_target(self, mouse_y: float) -> tuple[str, bool] | None:
        spans = self._row_spans
        if not spans:
            return None
        for key, top, bottom in spans:
            if mouse_y < bottom:
                return key, mouse_y >= (top + bottom) * 0.5
        return spans[-1][0], True

    def _drag(self, dl: imgui.DrawList, unit: float, width: float, colors: _Colors) -> LayerEvent | None:
        """Insertion line while dragging; the release emits ``reorder``."""
        mouse_y = imgui.get_io().mouse_pos[1]
        target = self._drop_target(mouse_y)
        if not imgui.is_mouse_down(imgui.MouseButton.LEFT):
            key, self._drag_key = self._drag_key, ""
            if target is None or target[0] == key:
                return None
            return LayerEvent(key, "reorder", target=target[0], below=target[1])
        window_min = imgui.get_window_pos()
        window_height = imgui.get_window_height()
        edge = 20.0 * unit
        if mouse_y < window_min[1] + edge:
            imgui.set_scroll_y(max(0.0, imgui.get_scroll_y() - 8.0 * unit))
        elif mouse_y > window_min[1] + window_height - edge:
            imgui.set_scroll_y(min(imgui.get_scroll_max_y(), imgui.get_scroll_y() + 8.0 * unit))
        if target is None or target[0] == self._drag_key:
            return None
        span = next(span for span in self._row_spans if span[0] == target[0])
        y = span[2] if target[1] else span[1]
        left = imgui.get_window_pos()[0]
        dl.add_line((left, y), (left + width, y), imgui.get_color_u32(colors.drop), max(2.0, 2.0 * unit))
        return None

    def _row(self, dl: imgui.DrawList, row: LayerRow, unit: float, width: float,
             colors: _Colors) -> LayerEvent | None:
        height = 40.0 * unit
        imgui.push_id("row:" + row.key)
        try:
            pmin = imgui.get_cursor_screen_pos()
            pmax = (pmin[0] + width, pmin[1] + height)
            imgui.set_next_item_allow_overlap()
            imgui.invisible_button("##LayerRow", (width, height))
            hovered = imgui.is_item_hovered()
            left = imgui.is_item_clicked(imgui.MouseButton.LEFT)
            right = imgui.is_item_clicked(imgui.MouseButton.RIGHT)
            double = left and imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT)
            self._row_spans.append((row.key, pmin[1], pmax[1]))
            if (row.draggable and not self._drag_key and self._renaming != row.key and imgui.is_item_active()
                    and imgui.is_mouse_dragging(imgui.MouseButton.LEFT, 6.0 * unit)):
                self._drag_key = row.key

            eye_max = pmin[0] + 28.0 * unit
            lock = (pmax[0] - 26.0 * unit, pmax[0] - 2.0 * unit) if row.lockable else None
            x = eye_max + 6.0 * unit + row.depth * 16.0 * unit
            chevron: tuple[float, float] | None = None
            if row.group:
                chevron = (x, x + 16.0 * unit)
                x += 18.0 * unit
            thumb = (x, x + 32.0 * unit)
            x += 36.0 * unit
            mask: tuple[float, float] | None = None
            if row.mask_thumbnail is not None:
                mask = (x, x + 32.0 * unit)
                x += 36.0 * unit
            name_min = x + 4.0 * unit
            name_max = max(name_min, (lock[0] if lock is not None else pmax[0] - 8.0 * unit) - 2.0 * unit)

            if row.selected:
                dl.add_rect_filled(pmin, pmax, imgui.get_color_u32(colors.row_selected))
            elif hovered or self._drag_key == row.key:
                dl.add_rect_filled(pmin, pmax, imgui.get_color_u32(colors.row_hover))
            divider = imgui.get_color_u32(colors.divider)
            dl.add_line((pmin[0], pmax[1] - 0.5), (pmax[0], pmax[1] - 0.5), divider)
            dl.add_line((eye_max, pmin[1]), (eye_max, pmax[1]), divider)
            mouse_x = imgui.get_io().mouse_pos[0]
            if row.visible is not None:
                tint = _visibility_tint(row.visible, hovered and mouse_x < eye_max, colors)
                draw_visibility_eye(dl, pmin, (eye_max, pmax[1]), row.visible, tint, 22.0 * unit)
            if chevron is not None:
                icon = material_icon("expand" if row.expanded else "image_edit_layer_collapsed")
                draw_centered_icon(dl, (chevron[0], pmin[1]), (chevron[1], pmax[1]), icon,
                                   (16.0 * unit, 16.0 * unit), colors.text_muted)
            frame_min = (thumb[0], pmin[1] + 4.0 * unit)
            frame_max = (thumb[1], pmax[1] - 4.0 * unit)
            if row.group:
                draw_centered_icon(dl, frame_min, frame_max, material_icon("groups"),
                                   (22.0 * unit, 22.0 * unit), colors.text_muted)
            else:
                self._thumbnail(dl, frame_min, frame_max, row.thumbnail, row.thumbnail_size, unit, colors)
                if row.selected and not row.mask_target:
                    self._target(dl, frame_min, frame_max, colors)
            if mask is not None:
                mask_min = (mask[0], frame_min[1])
                mask_max = (mask[1], frame_max[1])
                self._thumbnail(dl, mask_min, mask_max, row.mask_thumbnail, row.thumbnail_size, unit, colors)
                if not row.mask_enabled:
                    # A disabled mask stays editable but reads as inactive: washed out under the list surface.
                    dl.add_rect_filled(mask_min, mask_max, imgui.get_color_u32(colors.mask_disabled))
                if row.selected and row.mask_target:
                    self._target(dl, mask_min, mask_max, colors)

            event: LayerEvent | None = None
            if self._renaming == row.key:
                event = self._rename_input(row, (name_min, pmin[1]), (name_max, pmax[1]))
            else:
                truncated = draw_ellipsized_text(dl, (name_min, pmin[1]), (name_max, pmax[1]), row.name,
                                                 colors.text)
                if truncated and hovered:
                    request_item_tooltip(row.name)
            if lock is not None:
                over_lock = hovered and lock[0] <= mouse_x < lock[1]
                if row.locked:
                    tint = colors.text
                elif over_lock:
                    tint = (*colors.text_muted[:3], 0.8)
                else:
                    tint = (*colors.text_muted[:3], 0.3)
                draw_centered_icon(dl, (lock[0], pmin[1]), (lock[1], pmax[1]),
                                   material_icon("image_edit_layer_lock"), (15.0 * unit, 15.0 * unit), tint)
                if over_lock:
                    request_item_tooltip(_T("Unlock layer") if row.locked else _T("Lock layer"))

            if left:
                mouse = mouse_x
                if row.visible is not None and mouse < eye_max:
                    event = LayerEvent(row.key, "toggle_visible")
                elif lock is not None and lock[0] <= mouse < lock[1]:
                    event = LayerEvent(row.key, "toggle_locked")
                elif chevron is not None and chevron[0] - 2.0 * unit <= mouse < chevron[1]:
                    event = LayerEvent(row.key, "toggle_expanded")
                elif mask is not None and mask[0] <= mouse < mask[1]:
                    event = LayerEvent(row.key, "select_mask")
                else:
                    event = LayerEvent(row.key, "select", shift=imgui.get_io().key_shift)
                    if double and row.renamable and mouse >= name_min:
                        self.begin_rename(row.key, row.name)
            elif right:
                event = LayerEvent(row.key, "context")
            imgui.set_cursor_screen_pos((pmin[0], pmax[1]))
            return event
        finally:
            imgui.pop_id()

    def _rename_input(self, row: LayerRow, pmin: tuple[float, float],
                      pmax: tuple[float, float]) -> LayerEvent | None:
        if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False):
            self._renaming = ""
            return None
        enter = (imgui.is_key_pressed(imgui.Key.KEY_ENTER, False)
                 or imgui.is_key_pressed(imgui.Key.KEY_KEYPAD_ENTER, False))
        frame_height = imgui.get_frame_height()
        imgui.set_cursor_screen_pos((pmin[0], pmin[1] + (pmax[1] - pmin[1] - frame_height) * 0.5))
        imgui.set_next_item_width(max(1.0, pmax[0] - pmin[0]))
        if self._rename_focus:
            imgui.set_keyboard_focus_here()
        scope = push_text_input(focused=True)
        try:
            changed, value = imgui.input_text("##LayerRename", self._rename_text, imgui.InputTextFlags.AUTO_SELECT_ALL)
        finally:
            scope.pop()
        if changed:
            self._rename_text = value
        if self._rename_focus:
            # Keyboard focus lands a frame or two after the request.
            if not imgui.is_item_active():
                self._rename_wait += 1
                if self._rename_wait > 4:
                    self._renaming = ""
                return None
            self._rename_focus = False
        if enter or not imgui.is_item_active():
            self._renaming = ""
            text = self._rename_text.strip()
            if text and text != row.name:
                return LayerEvent(row.key, "rename", text=text)
        return None

    @staticmethod
    def _thumbnail(dl: imgui.DrawList, pmin: tuple[float, float], pmax: tuple[float, float],
                   texture: int | None, size: tuple[int, int], unit: float, colors: _Colors) -> None:
        cell = (pmax[0] - pmin[0]) / 4.0
        light = imgui.get_color_u32(colors.checker_light)
        dark = imgui.get_color_u32(colors.checker_dark)
        rows = max(1, int((pmax[1] - pmin[1]) / max(1.0, cell) + 0.999))
        for gy in range(rows):
            y0 = pmin[1] + gy * cell
            y1 = min(pmax[1], y0 + cell)
            for gx in range(4):
                x0 = pmin[0] + gx * cell
                dl.add_rect_filled((x0, y0), (x0 + cell, y1), light if (gx + gy) % 2 == 0 else dark)
        if texture is not None:
            box_w = pmax[0] - pmin[0]
            box_h = pmax[1] - pmin[1]
            aspect = max(1, size[0]) / max(1, size[1])
            draw_w, draw_h = (box_w, box_w / aspect) if aspect >= box_w / box_h else (box_h * aspect, box_h)
            x0 = pmin[0] + (box_w - draw_w) * 0.5
            y0 = pmin[1] + (box_h - draw_h) * 0.5
            dl.add_image(texture, (x0, y0), (x0 + draw_w, y0 + draw_h))
        dl.add_rect(pmin, pmax, imgui.get_color_u32(colors.divider), thickness=max(1.0, unit))

    @staticmethod
    def _target(dl: imgui.DrawList, pmin: tuple[float, float], pmax: tuple[float, float], colors: _Colors) -> None:
        dl.add_rect((pmin[0] - 2.0, pmin[1] - 2.0), (pmax[0] + 2.0, pmax[1] + 2.0),
                    imgui.get_color_u32(colors.target), thickness=1.5)

    def render_actions(self, actions: Sequence[LayerAction], unit: float) -> str | None:
        """Right-aligned icon bar under the list; returns the clicked action key."""
        self._resolve()
        style = self._action_style
        assert style is not None
        size = 28.0 * unit
        gap = 2.0 * unit
        total = len(actions) * size + max(0, len(actions) - 1) * gap
        start = imgui.get_cursor_pos()[0] + max(0.0, imgui.get_content_region_avail()[0] - total)
        clicked: str | None = None
        for index, action in enumerate(actions):
            if index:
                imgui.same_line(0.0, gap)
            else:
                imgui.set_cursor_pos_x(start)
            imgui.begin_disabled(not action.enabled)
            try:
                if IconButton(style, "##" + self.identifier + action.key).size(size, size).icon_size(
                        18.0 * unit).render(action.icon):
                    clicked = action.key
            finally:
                imgui.end_disabled()
            if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
                request_item_tooltip(_T(action.tooltip))
        return clicked
