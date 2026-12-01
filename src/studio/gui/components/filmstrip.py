"""Virtualized preview navigation; owners retain media and asset drag actions."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from slimgui import imgui

from ..app.themes.asset_browser import asset_browser_colors
from ..filmstrip_state import FilmstripState


@dataclass(frozen=True)
class FilmstripCell:
    index: int
    minimum: tuple[float, float]
    maximum: tuple[float, float]
    hovered: bool
    preview_allowed: bool
    asset_drag_allowed: bool


@dataclass(frozen=True)
class FilmstripResult:
    selected: int | None
    hovered: int | None
    preload: tuple[int, ...]


def draw_filmstrip(identifier: str, keys: Sequence[str], selected: str, width: float,
                   state: FilmstripState, draw_cell: Callable[[FilmstripCell], None], *,
                   unit: float = 1.0, blocked: bool = False) -> FilmstripResult:
    """56-unit dock. Wheel/MMB pan; left drag on a tile belongs to the owner.

    draw_cell runs with the native tile item current, so existing drag/drop
    registration remains valid. Only visible cells are rendered; preload
    contains at most two neighbors on either side, at lower decode priority.
    """
    origin = tuple(imgui.get_cursor_screen_pos())
    index = keys.index(selected) if selected in keys else -1
    state.layout(len(keys), width / unit, selected, index)
    io, now = imgui.get_io(), imgui.get_time()
    colors = asset_browser_colors()
    chosen = hovered_index = None
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, 0.0))
    imgui.begin_child(identifier, (width, state.height * unit), window_flags=(
        imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
        | imgui.WindowFlags.NO_SAVED_SETTINGS))
    try:
        # Popup ownership must win even during a captured pan.
        popup = imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID)
        if blocked or popup or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
            state.release()
        window_hovered = not blocked and not popup and imgui.is_window_hovered(
            imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
        if state.pan_button >= 0:
            if imgui.is_mouse_down(imgui.MouseButton(state.pan_button)):
                state.pan(io.mouse_pos[0] / unit, now)
            else:
                state.release()
        if window_hovered and state.pan_button < 0 and not any(io.mouse_down[:3]):
            wheel = io.mouse_wheel_h or io.mouse_wheel
            if wheel:
                state.move(state.offset - wheel * 48.0, now)
        moving = state.pan_button >= 0 or now - state.last_motion < .18
        visible = state.visible()
        indices = sorted(set(visible) | ({state.pan_index} if 0 <= state.pan_index < len(keys) else set()))
        draw = imgui.get_window_draw_list()
        flags = imgui.ButtonFlags.MOUSE_BUTTON_LEFT | imgui.ButtonFlags.MOUSE_BUTTON_MIDDLE

        def capture(cell_index: int, gap: bool) -> None:
            if blocked or popup:
                return
            if imgui.is_item_hovered():
                imgui.set_item_key_owner(imgui.Key.KEY_MOUSE_WHEEL_X)
                imgui.set_item_key_owner(imgui.Key.KEY_MOUSE_WHEEL_Y)
            if imgui.is_item_clicked(imgui.MouseButton.MIDDLE):
                state.begin_pan(int(imgui.MouseButton.MIDDLE), cell_index, gap, io.mouse_pos[0] / unit, now)
            elif gap and imgui.is_item_clicked(imgui.MouseButton.LEFT):
                state.begin_pan(int(imgui.MouseButton.LEFT), cell_index, gap, io.mouse_pos[0] / unit, now)

        for cell_index in indices:
            x = origin[0] + (cell_index * state.pitch - state.offset) * unit
            imgui.set_cursor_screen_pos((x, origin[1]))
            clicked = imgui.invisible_button("##FilmstripCell:" + keys[cell_index], (state.cell_width * unit, 48 * unit), flags)
            capture(cell_index, False)
            hovered = not blocked and not popup and imgui.is_item_hovered()
            lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
            if cell_index in visible:
                if hovered:
                    hovered_index = cell_index
                    draw.add_rect_filled(lo, hi, imgui.get_color_u32(colors["hover"]), 4 * unit)
                if clicked and imgui.is_mouse_released(imgui.MouseButton.LEFT) and not blocked:
                    chosen = cell_index
                draw_cell(FilmstripCell(cell_index, lo, hi, hovered,
                    hovered and not moving and state.pan_button < 0 and not any(io.mouse_down[:3]),
                    not blocked and not popup and state.pan_button < 0 and not imgui.is_mouse_down(imgui.MouseButton.MIDDLE)))
                if keys[cell_index] == selected:
                    draw.add_rect(lo, hi, imgui.get_color_u32(colors["accent"]), 4 * unit, thickness=2 * unit)
            # Left-button panning lives only in gaps, never on asset tiles.
            imgui.set_cursor_screen_pos((x + state.cell_width * unit, origin[1]))
            imgui.invisible_button("##FilmstripGap:" + keys[cell_index], ((state.pitch - state.cell_width) * unit, 48 * unit), flags)
            capture(cell_index, True)
        imgui.set_cursor_screen_pos((origin[0], origin[1] + 48 * unit))
        imgui.invisible_button("##FilmstripTrack", (width, 8 * unit), flags)
        capture(-1, True)
        if len(keys) * state.pitch < state.width:
            end = max(0.0, len(keys) * state.pitch)
            imgui.set_cursor_screen_pos((origin[0] + end * unit, origin[1]))
            imgui.invisible_button("##FilmstripEmpty", ((state.width - end) * unit, 48 * unit), flags)
            capture(-1, True)
        # A quiet edge fade exposes clipped neighbors without permanent labels.
        solid = imgui.get_color_u32(colors["preview_dock"])
        clear = imgui.get_color_u32((*colors["preview_dock"][:3], 0.0))
        if state.offset > 0:
            draw.add_rect_filled_multi_color(origin, (origin[0] + 8 * unit, origin[1] + 48 * unit), solid, clear, clear, solid)
        if state.offset < state.maximum:
            draw.add_rect_filled_multi_color((origin[0] + width - 8 * unit, origin[1]),
                (origin[0] + width, origin[1] + 48 * unit), clear, solid, solid, clear)
        preload = tuple(i for i in state.visible(2) if i not in visible)
    finally:
        imgui.end_child()
        imgui.pop_style_var(2)
    return FilmstripResult(chosen, hovered_index, preload)
