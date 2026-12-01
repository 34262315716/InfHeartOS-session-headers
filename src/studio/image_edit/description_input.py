"""Shared prompt-style multiline input for image-edit descriptions."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from slimgui import imgui

from ..agent.ui.attachment_mentions import AttachmentMentionEditor
from ..gui.app.style_scopes import push_text_input
from ..gui.app.themes import Theme, get_theme
from ..gui.paint import draw_ellipsized_text
from .reference_mentions import reference_mention_items

if TYPE_CHECKING:
    from ..panels.app import AIStudio


_STYLE_THEME: Theme | None = None
_STYLE_RADIUS = 0.0
_STYLE_PADDING = (0.0, 0.0)
_STYLE_HINT_COLOR = (0.0, 0.0, 0.0, 0.0)
_EDITORS: dict[str, AttachmentMentionEditor] = {}
_HEIGHTS: dict[str, float] = {}
_DRAG_START_Y: dict[str, float] = {}
_DRAG_START_HEIGHT: dict[str, float] = {}
_DRAGGING: set[str] = set()
_PENDING_VALUES: dict[str, str] = {}
_GRIP_DESIGN_WIDTH = 19.6522216796875


def reset_description_inputs() -> None:
    _EDITORS.clear()
    _HEIGHTS.clear()
    _DRAG_START_Y.clear()
    _DRAG_START_HEIGHT.clear()
    _DRAGGING.clear()
    _PENDING_VALUES.clear()


def forget_description_inputs(idents: tuple[str, ...]) -> None:
    """Drop the editor state of fields that will not be drawn again."""
    for ident in idents:
        _EDITORS.pop(ident, None)
        _HEIGHTS.pop(ident, None)
        _DRAG_START_Y.pop(ident, None)
        _DRAG_START_HEIGHT.pop(ident, None)
        _DRAGGING.discard(ident)
        _PENDING_VALUES.pop(ident, None)


def description_input_height(ident: str, default: float) -> float:
    return max(default, _HEIGHTS.get(ident, default))


def description_input_rect(ident: str) -> tuple[float, float, float, float]:
    lower, upper = _EDITORS[ident].input_rect
    return lower[0], lower[1], upper[0] - lower[0], upper[1] - lower[1]


def _description_style() -> tuple[float, tuple[float, float], tuple[float, float, float, float]]:
    global _STYLE_HINT_COLOR, _STYLE_PADDING, _STYLE_RADIUS, _STYLE_THEME
    theme = get_theme()
    if theme is not _STYLE_THEME:
        _STYLE_THEME = theme
        _STYLE_RADIUS = theme.radius.control_inner
        _STYLE_PADDING = theme.spacing.card_padding
        _STYLE_HINT_COLOR = theme.palette.text_muted
    return _STYLE_RADIUS, _STYLE_PADDING, _STYLE_HINT_COLOR


def draw_description_input(
    app: "AIStudio",
    ident: str,
    value: str,
    size: tuple[float, float],
    hint: str,
    reference_paths: tuple[str, ...] = (),
    *,
    max_height: float | None = None,
) -> tuple[bool, str]:
    """Draw a resizable generation-style field with @ reference mentions."""
    pending = _PENDING_VALUES.pop(ident, None)
    current = value if pending is None else pending
    height = description_input_height(ident, size[1]) if size[1] > 0.0 else size[1]
    if max_height is not None:
        height = min(height, max(1.0, max_height))
    field_size = (size[0], height)
    scope = push_text_input()
    app.font_manager.push_content_font()
    radius, frame_padding, hint_color = _description_style()
    # The generation prompt receives these values from its panel-body scope.
    # Push them here because the exclusive editor is hosted by the shell scope.
    imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, radius)
    imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, frame_padding)
    try:
        editor = _EDITORS.setdefault(ident, AttachmentMentionEditor())
        updated, _consumed = editor.draw_input(
            ident,
            current,
            reference_mention_items(reference_paths),
            field_size,
            imgui.InputTextFlags.WORD_WRAP,
            ime_active=app.is_ime_enabled(),
            app=app,
            source_list_id="image-edit-references",
        )
        pmin = tuple(imgui.get_item_rect_min())
        pmax = tuple(imgui.get_item_rect_max())
        moved = editor.finish_input(ident, app=app)
        if moved is not None:
            updated = moved
        editor.draw_picker(
            app,
            lambda selected: _PENDING_VALUES.__setitem__(ident, selected),
            ident,
        )
        if not current and not imgui.is_item_active():
            padding = imgui.get_style().frame_padding
            draw_ellipsized_text(
                imgui.get_window_draw_list(),
                (pmin[0] + padding[0], pmin[1] + padding[1]),
                (pmax[0] - padding[0], pmax[1] - padding[1]),
                hint,
                hint_color,
                align=(0.0, 0.0),
            )
        _draw_resize_grip(ident, height, pmin, pmax)
        return str(updated) != value, str(updated)
    finally:
        imgui.pop_style_var(2)
        app.font_manager.pop_font()
        scope.pop()


def _corner_bezier_k(interior_degrees: float) -> float:
    sweep = math.radians(180.0 - interior_degrees)
    return (4.0 / 3.0) * math.tan(sweep / 4.0) / (2.0 * math.sin(sweep * 0.5))


def _corner_handles(
    p0: tuple[float, float],
    p3: tuple[float, float],
    t0: tuple[float, float],
    t3: tuple[float, float],
    interior_degrees: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    chord = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
    handle = chord * _corner_bezier_k(interior_degrees)
    n0 = math.hypot(t0[0], t0[1]) or 1.0
    n3 = math.hypot(t3[0], t3[1]) or 1.0
    return (
        (p0[0] + t0[0] / n0 * handle, p0[1] + t0[1] / n0 * handle),
        (p3[0] - t3[0] / n3 * handle, p3[1] - t3[1] / n3 * handle),
    )


def _draw_resize_grip(
    ident: str,
    height: float,
    clip_min: tuple[float, float],
    clip_max: tuple[float, float],
) -> None:
    size = 24.0
    margin = 6.0
    right = round(max(clip_min[0] + size, min(clip_max[0] - margin, clip_max[0])))
    bottom = round(max(clip_min[1] + size, min(clip_max[1] - margin, clip_max[1])))
    left = right - size
    top = bottom - size
    mouse_x, mouse_y = imgui.get_mouse_pos()
    hovered = left <= mouse_x <= right and top <= mouse_y <= bottom
    if hovered:
        imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_NWSE)
    if hovered and imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
        _DRAGGING.add(ident)
        _DRAG_START_Y[ident] = mouse_y
        _DRAG_START_HEIGHT[ident] = height
    dragging = ident in _DRAGGING
    if dragging:
        if imgui.is_mouse_down(imgui.MouseButton.LEFT):
            _HEIGHTS[ident] = max(72.0, _DRAG_START_HEIGHT[ident] + mouse_y - _DRAG_START_Y[ident])
        else:
            _DRAGGING.discard(ident)

    colors = get_theme().controls.text_input.resize_grip
    color = colors.pressed if dragging else colors.hovered if hovered else colors.normal
    radius = size * (2.0 / _GRIP_DESIGN_WIDTH)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    length = radius * (math.sqrt(2.0) + 1.0)
    p_top_right_radius = (right, bottom - size + length)
    p_top_right_handle = (right - length * inv_sqrt2, bottom - size + length * inv_sqrt2)
    p_bottom_right_radius = (right, bottom - radius)
    p_bottom_right_bottom = (right - radius, bottom)
    p_bottom_left_bottom = (right - size + length, bottom)
    p_bottom_left_handle = (right - size + length * inv_sqrt2, bottom - length * inv_sqrt2)
    top_handles = _corner_handles(
        p_top_right_handle, p_top_right_radius, (1.0, -1.0), (0.0, 1.0), 45.0,
    )
    corner_handles = _corner_handles(
        p_bottom_right_radius, p_bottom_right_bottom, (0.0, 1.0), (-1.0, 0.0), 90.0,
    )
    left_handles = _corner_handles(
        p_bottom_left_bottom, p_bottom_left_handle, (-1.0, 0.0), (1.0, -1.0), 45.0,
    )
    draw_list = imgui.get_window_draw_list()
    draw_list.path_clear()
    draw_list.path_line_to(p_top_right_handle)
    draw_list.path_bezier_cubic_curve_to(*top_handles, p_top_right_radius, 16)
    draw_list.path_line_to(p_bottom_right_radius)
    draw_list.path_bezier_cubic_curve_to(*corner_handles, p_bottom_right_bottom, 16)
    draw_list.path_line_to(p_bottom_left_bottom)
    draw_list.path_bezier_cubic_curve_to(*left_handles, p_bottom_left_handle, 16)
    draw_list.path_line_to(p_top_right_handle)
    draw_list.path_fill_convex(imgui.get_color_u32(color))
