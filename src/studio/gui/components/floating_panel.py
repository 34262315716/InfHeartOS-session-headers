"""The shell shared by panels that float over the canvas: title bar, drag, docks, menus and placement.

A floating panel's owner resolves where the window goes (see
``component/floating_panel_frame.py``) and draws its body; this module draws
the title bar and reports what was clicked and how far the title was dragged.
Sizes are design pixels (multiplied by ``unit``): the title reads at 18 px and
menu rows at 16 px at the 0.5 design scale.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import hypot
from typing import TYPE_CHECKING

from slimgui import imgui

from ....i18n import _T
from ...audio.sound_manager import SoundManager
from ..control_glyphs import draw_control_glyph
from ..paint import WidgetState, draw_smooth_rect, draw_smooth_rect_filled, paint_box
from ..scene_surfaces import (control_icon_button, draw_framed_surface, draw_scene_icon, scene_button,
                              scene_button_width, scene_label, scene_label_width, surface_visuals)
from ..tooltip import request_item_tooltip
from .loading_spinner import draw_loading_spinner

if TYPE_CHECKING:
    from ..app.themes import Theme


Point = tuple[float, float]
Rect = tuple[Point, Point]
Bounds = tuple[float, float, float, float]

PANEL_WIDTH = 420.0
# Narrowest a panel gets to stay beside the rail; below it the panel moves instead.
PANEL_MIN_WIDTH = 340.0
# Collapsed in place, a panel is its title bar with a status.
COLLAPSED_HEIGHT = 52.0
# The expanded title bar.
HEADER_HEIGHT = 54.0
# A dragged panel snaps to a dock whose edge is this close.
SNAP_DISTANCE = 24.0
# Moving the pointer this far on the title bar starts a drag rather than a click.
_DRAG_START = 3.0
_HEADER_BUTTON = 34.0
_TITLE_SIZE = 18.0
_STATUS_SIZE = 16.0
_DETAIL_SIZE = 14.0
_MENU_LABEL_SIZE = 16.0
_LINE = 1.45
_MENU_ROW = 40.0
# A menu row with a second line, such as a switch that explains its scope.
_MENU_DETAIL_ROW = 56.0
# A menu slider: its label line, the slider line under it and the padding below.
_MENU_SLIDER_LINE = 30.0
_MENU_SLIDER_ROW = _MENU_ROW + _MENU_SLIDER_LINE + 6.0
_SLIDER_TRACK = 6.0
_SLIDER_KNOB = 16.0
_SLIDER_RESET = 28.0
_SLIDER_MIN_TRACK = 160.0
_MENU_POPUP = "##FloatingPanelMenu"


@dataclass(frozen=True)
class PanelThumb:
    """A texture crop: ``uv`` is the normalized source rectangle, ``aspect`` its pixel width / height."""
    texture: int
    uv: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    aspect: float = 1.0


@dataclass(frozen=True)
class PanelMenuItem:
    """A menu row; an empty key draws a separator, ``toggled`` adds a switch and ``detail`` a second line."""
    key: str
    label: str = ""
    icon: str = ""
    toggled: bool | None = None
    danger: bool = False
    enabled: bool = True
    detail: str = ""


@dataclass(frozen=True)
class HeaderButton:
    """A title-bar button left of ⋯; ``icon`` is a texture, otherwise ``symbol`` is a control glyph."""
    key: str
    symbol: str = ""
    icon: str = ""
    selected: bool = False
    tip: str = ""


@dataclass(frozen=True)
class FloatingHeader:
    """What the title bar shows: an icon box (or a thumbnail), the title, extra buttons and the ⋯ menu.

    Collapsed, the bar is the whole panel and shows the status (an optional
    spinner, ``collapsed_title`` and a muted ``collapsed_detail``) instead of
    the title.
    """
    title: str
    icon: str = "material_symbols/auto_awesome"
    thumb: PanelThumb | None = None
    # A count badge on the thumbnail, for several objects.
    count: int = 0
    buttons: tuple[HeaderButton, ...] = ()
    menu: tuple[PanelMenuItem, ...] = ()
    collapsed: bool = False
    collapsed_title: str = ""
    collapsed_detail: str = ""
    collapsed_busy: bool = False
    # The title glows toward the accent when the panel's subject changes, fading from 1 to 0.
    flash: float = 0.0


@dataclass
class FloatingPanelState:
    """Per-panel title-bar state the owner keeps between frames: where it was pressed and whether that is a drag."""
    drag_press: Point | None = None
    dragging: bool = False


@dataclass
class FloatingHeaderResult:
    """``action`` names what was clicked ("close", "collapse", "expand", "menu", "reset_place" or a button key).

    While the title bar is dragged, ``drag_delta`` is the pointer's travel
    since the press; ``drag_released`` marks the frame the drag ends.
    """
    action: str = ""
    key: str = ""
    lead_hovered: bool = False
    dragging: bool = False
    drag_released: bool = False
    drag_delta: Point = (0.0, 0.0)


def header_height(collapsed: bool, *, unit: float = 1.0) -> float:
    return (COLLAPSED_HEIGHT if collapsed else HEADER_HEIGHT) * unit


def _line(size: float, unit: float) -> float:
    return size * _LINE * unit


def overlaps(rect: Rect, other: Rect | None) -> bool:
    return bool(other is not None and rect[0][0] < other[1][0] and other[0][0] < rect[1][0]
                and rect[0][1] < other[1][1] and other[0][1] < rect[1][1])


# ------------------------------------------------------------------ placement

def panel_beside(width: float, height: float, anchor: Rect | None, side: str, rail: Rect | None,
                 safe: Bounds, *, gap: float, top: float, min_width: float,
                 avoid: Rect | None = None) -> tuple[Point, float]:
    """Where a panel goes beside the rail and how wide it is: ``((x, y), width)``.

    Preferred: beside the rail on its outer side, narrowing down to
    ``min_width`` to fit, top-aligned with the rail (left-aligned with the
    button for a horizontal rail). Otherwise the first of below or above the
    rail, beyond ``avoid`` (the selection) or the rail's inner side that covers
    neither the rail nor the selection, else the one covering the least. A
    window anchor without a rail (the preview sampler) is treated as the rail.
    Without either the panel sits at the right edge, ``top`` below the top.
    """
    x_min, y_min, x_max, y_max = safe
    min_width = min(min_width, width)
    candidates: list[tuple[float, float, float]] = []

    def clamp(value: float, low: float, high: float) -> float:
        return min(max(value, low), max(low, high))

    def left_of(edge: float, y: float) -> None:
        span = min(width, edge - gap - x_min)
        if span >= min_width:
            candidates.append((edge - gap - span, clamp(y, y_min, y_max - height), span))

    def right_of(edge: float, y: float) -> None:
        span = min(width, x_max - edge - gap)
        if span >= min_width:
            candidates.append((edge + gap, clamp(y, y_min, y_max - height), span))

    def below(edge: float, x: float) -> None:
        if edge + gap + height <= y_max:
            candidates.append((clamp(x, x_min, x_max - width), edge + gap, width))

    def above(edge: float, x: float) -> None:
        if edge - gap - height >= y_min:
            candidates.append((clamp(x, x_min, x_max - width), edge - gap - height, width))

    blocker = rail if rail is not None else anchor
    if blocker is not None:
        (bx0, by0), (bx1, by1) = blocker
        ax0 = anchor[0][0] if anchor is not None else bx0
        if side in {"LEFT", "RIGHT"}:
            outer, inner = (left_of, right_of) if side == "LEFT" else (right_of, left_of)
            outer(bx0 if side == "LEFT" else bx1, by0)
            # Below or above, extending towards the outer side.
            x = bx1 - width if side == "LEFT" else bx0
            below(by1, x)
            above(by0, x)
            if avoid is not None:
                inner(avoid[1][0] if side == "LEFT" else avoid[0][0], by0)
            inner(bx1 if side == "LEFT" else bx0, by0)
        else:
            outer, inner = (above, below) if side == "ABOVE" else (below, above)
            outer(by0 if side == "ABOVE" else by1, ax0)
            y = by1 - height if side == "ABOVE" else by0
            right_of(bx1, y)
            left_of(bx0, y)
            if avoid is not None:
                inner(avoid[1][1] if side == "ABOVE" else avoid[0][1], ax0)
            inner(by1 if side == "ABOVE" else by0, ax0)
    best: tuple[int, float, float, float] | None = None
    for x, y, span in candidates:
        rect = ((x, y), (x + span, y + height))
        score = 2 * overlaps(rect, blocker) + overlaps(rect, avoid)
        if best is None or score < best[0]:
            best = (score, x, y, span)
        if score == 0:
            break
    if best is not None:
        return (best[1], best[2]), best[3]
    span = min(width, x_max - x_min)
    return (max(x_min, x_max - span), min(y_min + top, max(y_min, y_max - height))), span


def panel_clamp(position: Point, size: tuple[float, float], safe: Bounds, *, margin: float) -> Point:
    """``position`` moved just enough to keep the whole panel ``margin`` inside the canvas."""
    x_min, y_min, x_max, y_max = safe
    width, height = size
    x = min(max(position[0], x_min + margin), max(x_min + margin, x_max - margin - width))
    y = min(max(position[1], y_min + margin), max(y_min + margin, y_max - margin - height))
    return x, y


def panel_over(size: tuple[float, float], workbench: Rect | None, safe: Bounds, *, margin: float,
               top: float) -> Point:
    """The workbench layout's default place: over the asset workbench.

    Right- and top-aligned with the workbench, which it covers while it is
    open; when the workbench is collapsed, at the canvas's right edge with its
    top at ``top``.
    """
    if workbench is not None:
        position = (workbench[1][0] - size[0], workbench[0][1])
    else:
        position = (safe[2] - margin - size[0], top)
    return panel_clamp(position, size, safe, margin=margin)


def panel_clear_of(position: Point, size: tuple[float, float], others: tuple[Rect, ...], safe: Bounds, *,
                   gap: float) -> Point:
    """``position`` moved below (or else above) other panels it would cover, when there is room.

    Used for a default place only; a place the user chose is kept as it is.
    """
    width, height = size
    rect = (position, (position[0] + width, position[1] + height))
    covered = tuple(other for other in others if overlaps(rect, other))
    if not covered:
        return position
    below = max(other[1][1] for other in covered) + gap
    if below + height <= safe[3]:
        return position[0], below
    above = min(other[0][1] for other in covered) - gap - height
    if above >= safe[1]:
        return position[0], above
    return position


@dataclass(frozen=True)
class PanelDock:
    """Where a dragged panel can snap: ``kind`` is "right", "left" or "rail".

    ``x`` is the panel's left edge there; a rail dock also fixes ``y``.
    ``label`` says what releasing there does.
    """
    kind: str
    x: float
    y: float | None = None
    label: str = ""


def panel_dock_at(position: Point, docks: tuple[PanelDock, ...], *, snap: float,
                  reach: float) -> PanelDock | None:
    """The dock a panel at ``position`` snaps to: its edge within ``snap`` of the dock's.

    A rail dock also needs the panel's top within ``reach`` of the rail's.
    The last matching dock wins, so list the most specific one last.
    """
    found = None
    for dock in docks:
        if abs(position[0] - dock.x) <= snap and (dock.y is None or abs(position[1] - dock.y) <= reach):
            found = dock
    return found


# ------------------------------------------------------------------ thumbnails

def cover_uv(thumb: PanelThumb, box_aspect: float) -> tuple[Point, Point]:
    """The part of ``thumb`` that fills a box of ``box_aspect`` without distortion, centred."""
    x0, y0, x1, y1 = thumb.uv
    aspect = max(thumb.aspect, 1e-6)
    if aspect > box_aspect:
        keep = (x1 - x0) * box_aspect / aspect
        middle = (x0 + x1) * .5
        x0, x1 = middle - keep * .5, middle + keep * .5
    else:
        keep = (y1 - y0) * aspect / max(box_aspect, 1e-6)
        middle = (y0 + y1) * .5
        y0, y1 = middle - keep * .5, middle + keep * .5
    return (x0, y0), (x1, y1)


def draw_thumb(dl: imgui.DrawList, lo: Point, hi: Point, thumb: PanelThumb | None, unit: float, visuals: dict, *,
               icon: str = "material_symbols/image", rounding: float = 7.0) -> None:
    """A cropped thumbnail in a dark rounded box; without a texture, ``icon`` stands in."""
    radius = rounding * unit
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((0.02, 0.02, 0.03, 1.0)), radius, target="controls")
    if thumb is None:
        side = min(20 * unit, (hi[1] - lo[1]) * .6)
        draw_scene_icon(dl, lo, hi, icon, (side, side), visuals["muted"])
    else:
        uv0, uv1 = cover_uv(thumb, (hi[0] - lo[0]) / max(1e-6, hi[1] - lo[1]))
        # The style alpha applies, so the thumbnail fades with the panel.
        dl.add_image_rounded(thumb.texture, lo, hi, uv0, uv1, imgui.get_color_u32((1.0, 1.0, 1.0, 1.0)), radius)
    draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(visuals["border"]), radius, max(1.0, unit), target="controls")


def draw_count_badge(dl: imgui.DrawList, corner: Point, count: int, unit: float, visuals: dict) -> None:
    """A light pill with the count, its centre at ``corner``; 100 and more read 99+."""
    label = str(count) if count < 100 else "99+"
    width = max(18 * unit, scene_label_width(label, unit=unit, size=12) + 10 * unit)
    lo = (corner[0] - width * .5, corner[1] - 9 * unit)
    hi = (corner[0] + width * .5, corner[1] + 9 * unit)
    draw_smooth_rect_filled(dl, (lo[0] - 2 * unit, lo[1] - 2 * unit), (hi[0] + 2 * unit, hi[1] + 2 * unit),
                            imgui.get_color_u32(visuals["outer"]), 11 * unit, target="controls")
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(visuals["text"]), 9 * unit, target="controls")
    scene_label(dl, lo, hi, label, unit=unit, size=12, color=visuals["outer"], align=(.5, .5))


# ------------------------------------------------------------------ menus

def _draw_switch(dl: imgui.DrawList, lo: Point, hi: Point, on: bool, unit: float, visuals: dict) -> None:
    width, height = 32 * unit, 18 * unit
    x, y = hi[0] - 14 * unit - width, (lo[1] + hi[1] - height) * .5
    draw_switch(dl, (x, y), on, unit, visuals)


def draw_switch(dl: imgui.DrawList, lo: Point, on: bool, unit: float, visuals: dict) -> None:
    """A 32 x 18 switch with its top-left at ``lo``."""
    width, height = 32 * unit, 18 * unit
    x, y = lo
    fill = visuals["accent"] if on else visuals["border"]
    draw_smooth_rect_filled(dl, (x, y), (x + width, y + height), imgui.get_color_u32(fill), height * .5,
                            target="controls")
    knob = (x + (width - height * .5 if on else height * .5), y + height * .5)
    dl.add_circle_filled(knob, height * .5 - 2 * unit, imgui.get_color_u32(visuals["text"]))


def switch_menu_row_size(label: str, detail: str = "", *, unit: float = 1.0, icon: bool = True) -> tuple[float, float]:
    """Width and height of ``draw_switch_menu_row`` for this text."""
    text = max(scene_label_width(label, unit=unit, size=_MENU_LABEL_SIZE),
               scene_label_width(detail, unit=unit, size=_DETAIL_SIZE) if detail else 0.0)
    width = (16 + (38 if icon else 0) + 14 + 46 + 14) * unit + text
    return width, (_MENU_DETAIL_ROW if detail else _MENU_ROW) * unit


def draw_switch_menu_row(ident: str, label: str, detail: str, on: bool, *, width: float, unit: float = 1.0,
                         icon: str = "", enabled: bool = True) -> bool:
    """A popup menu row with a switch; ``detail`` adds a muted second line under the label.

    Shared by the floating panels' menus and the object rail's Local
    recognition menu, which show the same global switch.
    """
    visuals = surface_visuals()
    height = (_MENU_DETAIL_ROW if detail else _MENU_ROW) * unit
    imgui.begin_disabled(not enabled)
    try:
        clicked = imgui.invisible_button(ident, (width, height))
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
        dl = imgui.get_window_draw_list()
        paint_box(dl, lo, hi, visuals["row_box"], WidgetState(hovered=hovered and enabled, active=active and enabled))
        tint = visuals["text"] if enabled else visuals["disabled"]
        left = lo[0] + 16 * unit
        if icon:
            draw_scene_icon(dl, (left, lo[1]), (left + 26 * unit, hi[1]), icon, (24 * unit, 24 * unit), tint)
            left += 38 * unit
        right = hi[0] - (14 + 46) * unit
        if detail:
            title = _line(_MENU_LABEL_SIZE, unit)
            top = (lo[1] + hi[1] - title - _line(_DETAIL_SIZE, unit)) * .5
            scene_label(dl, (left, top), (right, top + title), label, unit=unit, size=_MENU_LABEL_SIZE, color=tint)
            scene_label(dl, (left, top + title), (right, top + title + _line(_DETAIL_SIZE, unit)), detail,
                        unit=unit, size=_DETAIL_SIZE, color=visuals["muted"])
        else:
            scene_label(dl, (left, lo[1]), (right, hi[1]), label, unit=unit, size=_MENU_LABEL_SIZE, color=tint)
        _draw_switch(dl, lo, hi, on, unit, visuals)
        return bool(clicked and enabled)
    finally:
        imgui.end_disabled()


def draw_menu_separator(width: float, unit: float = 1.0) -> None:
    """A thin line between groups of menu rows, 3 units tall."""
    lo = imgui.get_cursor_screen_pos()
    imgui.get_window_draw_list().add_line((lo[0] + 6 * unit, lo[1] + unit), (lo[0] + width - 6 * unit, lo[1] + unit),
                                          imgui.get_color_u32(surface_visuals()["border"]), max(1.0, unit))
    imgui.dummy((width, 3 * unit))


def menu_slider_row_size(label: str, value_text: str, *, unit: float = 1.0, icon: bool = True) -> tuple[float, float]:
    """Width and height of ``draw_menu_slider_row`` for this label and its widest value text."""
    text = (scene_label_width(label, unit=unit, size=_MENU_LABEL_SIZE) + 16 * unit
            + scene_label_width(value_text, unit=unit, size=_MENU_LABEL_SIZE))
    track = (_SLIDER_MIN_TRACK + 10 + _SLIDER_RESET) * unit
    width = (16 + (38 if icon else 0) + 14) * unit + max(text, track)
    return width, _MENU_SLIDER_ROW * unit


def draw_menu_slider_row(ident: str, label: str, value: float, *, minimum: float, maximum: float, default: float,
                         width: float, unit: float = 1.0, icon: str = "", value_format: str = "{:.0f} px",
                         step: float = 1.0, reset_tip: str = "", rects: dict[str, Rect] | None = None) -> float | None:
    """A popup menu row: the label and value over a slider and a reset button.

    Returns the new value while it changes, otherwise None. Pressing the
    track jumps to that point and dragging follows the pointer in ``step``
    increments; reset returns ``default`` and is disabled at the default.
    ``rects`` receives the slider and reset hit areas as ``ident`` and
    ``ident:reset``. Shared by the object rail's menu and the selection
    toolbar's spacing menu.
    """
    visuals = surface_visuals()
    dl = imgui.get_window_draw_list()
    origin = tuple(imgui.get_cursor_screen_pos())
    height, label_line, slider_line = _MENU_SLIDER_ROW * unit, _MENU_ROW * unit, _MENU_SLIDER_LINE * unit
    left = origin[0] + 16 * unit
    icon_left = left
    if icon:
        left += 38 * unit
    right = origin[0] + width - 14 * unit
    reset_size, knob = _SLIDER_RESET * unit, _SLIDER_KNOB * unit
    track_lo, track_hi = left, max(left + unit, right - reset_size - 10 * unit)
    line_top = origin[1] + label_line
    cy = line_top + slider_line * .5
    span = max(maximum - minimum, 1e-6)

    imgui.set_cursor_screen_pos((track_lo - knob * .5, line_top))
    imgui.invisible_button(ident, (track_hi - track_lo + knob, slider_line))
    if rects is not None:
        rects[ident] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
    hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
    changed: float | None = None
    if active:
        fraction = min(1.0, max(0.0, (imgui.get_io().mouse_pos[0] - track_lo) / (track_hi - track_lo)))
        stepped = minimum + round(fraction * span / step) * step
        candidate = min(maximum, max(minimum, stepped))
        if abs(candidate - value) > 1e-6:
            changed = candidate
            sound = SoundManager.get_instance()
            if imgui.is_item_activated():
                sound.play_ui_sound("button", "click", sound_key="switch")
            else:
                sound.play_slider_drag()
    elif hovered:
        SoundManager.get_instance().play_ui_sound("button", "hover", item_id=imgui.get_item_id())

    at_default = abs(value - default) < 1e-6
    imgui.set_cursor_screen_pos((right - reset_size, cy - reset_size * .5))
    imgui.begin_disabled(at_default)
    try:
        reset = imgui.invisible_button(ident + ":reset", (reset_size, reset_size))
        reset_lo, reset_hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        if rects is not None:
            rects[ident + ":reset"] = (reset_lo, reset_hi)
        reset_state = WidgetState(hovered=imgui.is_item_hovered() and not at_default,
                                  active=imgui.is_item_active() and not at_default)
        paint_box(dl, reset_lo, reset_hi, visuals["tile_box"], reset_state)
        draw_scene_icon(dl, reset_lo, reset_hi, "material_symbols/restart_alt", (18 * unit, 18 * unit),
                        visuals["disabled"] if at_default else visuals["text"])
    finally:
        imgui.end_disabled()
    if reset_tip and imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
        request_item_tooltip(reset_tip)
    if reset and not at_default:
        changed = default
        SoundManager.get_instance().play_ui_sound("button", "click", sound_key="switch")

    shown = value if changed is None else changed
    if icon:
        draw_scene_icon(dl, (icon_left, origin[1]), (icon_left + 26 * unit, origin[1] + label_line), icon,
                        (24 * unit, 24 * unit), visuals["text"])
    text = value_format.format(shown)
    text_width = scene_label_width(text, unit=unit, size=_MENU_LABEL_SIZE)
    scene_label(dl, (left, origin[1]), (right - text_width - 16 * unit, origin[1] + label_line), label, unit=unit,
                size=_MENU_LABEL_SIZE, color=visuals["text"])
    scene_label(dl, (right - text_width, origin[1]), (right, origin[1] + label_line), text, unit=unit,
                size=_MENU_LABEL_SIZE, color=visuals["muted"], align=(1.0, .5))
    radius = _SLIDER_TRACK * .5 * unit
    knob_x = track_lo + (shown - minimum) / span * (track_hi - track_lo)
    draw_smooth_rect_filled(dl, (track_lo, cy - radius), (track_hi, cy + radius), imgui.get_color_u32(visuals["border"]),
                            radius, target="controls")
    if knob_x > track_lo + unit:
        draw_smooth_rect_filled(dl, (track_lo, cy - radius), (knob_x, cy + radius),
                                imgui.get_color_u32(visuals["accent"]), radius, target="controls")
    grown = 1.12 if hovered or active else 1.0
    dl.add_circle_filled((knob_x, cy), knob * .5 * grown + unit, imgui.get_color_u32(visuals["outer"]))
    dl.add_circle_filled((knob_x, cy), knob * .5 * grown, imgui.get_color_u32(visuals["text"]))

    imgui.set_cursor_screen_pos(origin)
    imgui.dummy((width, height))
    return changed


def _menu_row_height(item: PanelMenuItem, unit: float) -> float:
    return (_MENU_DETAIL_ROW if item.detail else _MENU_ROW) * unit


def draw_panel_menu(popup: str, items: tuple[PanelMenuItem, ...], anchor: Rect, unit: float,
                    rects: dict[str, Rect], prefix: str) -> str:
    """A native popup aligned under ``anchor``'s right edge; returns the chosen key.

    Each row's rectangle is published in ``rects`` as ``prefix:key``.
    """
    if not items or not imgui.is_popup_open(popup):
        return ""
    pad, gap = 6 * unit, 4 * unit
    rows = [item for item in items if item.key]
    separators = len(items) - len(rows)
    width = max(switch_menu_row_size(item.label, item.detail, unit=unit, icon=bool(item.icon))[0]
                if item.toggled is not None
                else scene_button_width(item.label, unit=unit, label_size=_MENU_LABEL_SIZE, icon=bool(item.icon))
                for item in rows)
    height = (sum(_menu_row_height(item, unit) for item in rows) + max(0, len(items) - 1) * gap
              + separators * 3 * unit + 2 * pad)
    display = imgui.get_io().display_size
    x = min(max(0.0, anchor[1][0] - width - 2 * pad), max(0.0, display[0] - width - 2 * pad))
    y = anchor[1][1] + 6 * unit
    if y + height > display[1]:
        y = max(0.0, anchor[0][1] - 6 * unit - height)
    imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
    imgui.set_next_window_size((width + 2 * pad, height), imgui.Cond.ALWAYS)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (pad, pad))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (gap, gap))
    chosen = ""
    try:
        if not imgui.begin_popup(popup, imgui.WindowFlags.NO_BACKGROUND):
            return ""
        try:
            wx, wy = imgui.get_window_pos()
            ww, wh = imgui.get_window_size()
            draw_framed_surface(imgui.get_window_draw_list(), (wx, wy), (wx + ww, wy + wh), unit=unit,
                                rounding=12 * unit)
            for item in items:
                if not item.key:
                    draw_menu_separator(width, unit)
                    continue
                if item.toggled is not None:
                    clicked = draw_switch_menu_row(popup + ":" + item.key, item.label, item.detail, item.toggled,
                                                   width=width, unit=unit, icon=item.icon, enabled=item.enabled)
                else:
                    clicked = scene_button(popup + ":" + item.key, item.label, icon=item.icon, kind="row",
                                           size=(width, _MENU_ROW * unit), unit=unit, label_size=_MENU_LABEL_SIZE,
                                           danger=item.danger, enabled=item.enabled)
                if clicked:
                    chosen = item.key
                rects[prefix + ":" + item.key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if chosen or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                imgui.close_current_popup()
        finally:
            imgui.end_popup()
    finally:
        imgui.pop_style_var(2)
    return chosen


# ------------------------------------------------------------------ title bar

def _drag_handle(ident: str, state: FloatingPanelState, result: FloatingHeaderResult, origin: Point, top: float,
                 height: float, right: float, unit: float, rects: dict[str, Rect]) -> bool:
    """The title bar left of the buttons moves the panel; the owner applies the reported travel.

    Returns whether the handle is hovered or held, which lights the grip.
    """
    imgui.set_cursor_screen_pos((origin[0], top))
    imgui.invisible_button(ident + ":drag", (max(1.0, right - origin[0]), height))
    rects["drag"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
    hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
    if hovered or active:
        imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_ALL)
    if hovered and not active:
        request_item_tooltip(_T("Drag to move · double-click to put it back"))
    mouse = tuple(imgui.get_mouse_pos())
    if imgui.is_item_activated():
        state.drag_press, state.dragging = mouse, False
    if state.drag_press is not None and (active or imgui.is_item_deactivated()):
        delta = (mouse[0] - state.drag_press[0], mouse[1] - state.drag_press[1])
        if not state.dragging and hypot(*delta) >= _DRAG_START * unit:
            state.dragging = True
        if state.dragging:
            result.dragging, result.drag_delta = True, delta
    if imgui.is_item_deactivated():
        result.drag_released = state.dragging
        state.drag_press, state.dragging = None, False
    if hovered and imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT) and not result.action:
        result.action = "reset_place"
    return hovered or active


def _collapsed_status(dl: imgui.DrawList, header: FloatingHeader, left: float, right: float, middle: float,
                      unit: float, visuals: dict, theme: Theme | None) -> None:
    """The collapsed bar's status: an optional spinner, the status, then a muted detail."""
    x = left
    if header.collapsed_busy:
        draw_loading_spinner(dl, (x, middle - 10 * unit), (x + 20 * unit, middle + 10 * unit), unit=unit, theme=theme)
        x += 28 * unit
    title = header.collapsed_title or header.title
    width = min(scene_label_width(title, unit=unit, size=_STATUS_SIZE), max(1.0, right - x))
    scene_label(dl, (x, middle - 13 * unit), (x + width + 1, middle + 13 * unit), title, unit=unit,
                size=_STATUS_SIZE, color=visuals["text"])
    x += width + 8 * unit
    if header.collapsed_detail and right - x > 24 * unit:
        scene_label(dl, (x, middle - 12 * unit), (right, middle + 12 * unit), header.collapsed_detail, unit=unit,
                    size=_DETAIL_SIZE, color=visuals["muted"])


def draw_floating_header(ident: str, header: FloatingHeader, state: FloatingPanelState, *, origin: Point,
                         width: float, unit: float, theme: Theme | None, rects: dict[str, Rect],
                         lead_drag: Callable[[], None] | None = None,
                         menu_popup: str = _MENU_POPUP) -> FloatingHeaderResult:
    """Grip, icon box or thumbnail, title (or the collapsed status), extra buttons, then ⋯, collapse and close.

    Everything left of the buttons is the drag handle; a double-click there
    asks the owner to put the panel back in its default place. With
    ``lead_drag`` the thumbnail or icon box is its own item, submitted before
    the handle so it takes the pointer, and the hook runs right after it (the
    owner makes it a drag source). Each control's rectangle is published in
    ``rects``.
    """
    visuals = surface_visuals(theme)
    dl = imgui.get_window_draw_list()
    result = FloatingHeaderResult()

    def act(action: str, key: str = "") -> None:
        if not result.action:
            result.action, result.key = action, key

    def record(key: str) -> None:
        rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    top = origin[1]
    height = header_height(header.collapsed, unit=unit)
    left = origin[0]
    button = _HEADER_BUTTON * unit
    button_top = top + (height - button) * .5
    right = left + width - 10 * unit
    imgui.set_cursor_screen_pos((right - button, button_top))
    if control_icon_button(ident + ":close", "close", size=button, unit=unit):
        act("close")
    record("close")
    right -= button + 4 * unit
    imgui.set_cursor_screen_pos((right - button, button_top))
    collapse = "expand" if header.collapsed else "collapse"
    if control_icon_button(ident + ":" + collapse, "chevron_up" if header.collapsed else "chevron_down",
                           size=button, unit=unit):
        act(collapse)
    record(collapse)
    if imgui.is_item_hovered():
        request_item_tooltip(_T("Expand the panel") if header.collapsed else _T("Collapse the panel"))
    right -= button + 4 * unit
    if header.menu:
        imgui.set_cursor_screen_pos((right - button, button_top))
        open_menu = imgui.is_popup_open(menu_popup)
        if control_icon_button(ident + ":menu", "more", size=button, unit=unit, selected=open_menu):
            imgui.open_popup(menu_popup)
        record("menu")
        anchor = rects["menu"]
        right -= button + 4 * unit
        chosen = draw_panel_menu(menu_popup, header.menu, anchor, unit, rects, "menu")
        if chosen:
            act("menu", chosen)
    for extra in reversed(header.buttons):
        imgui.set_cursor_screen_pos((right - button, button_top))
        if control_icon_button(ident + ":" + extra.key, extra.symbol, icon=extra.icon, size=button, unit=unit,
                               selected=extra.selected):
            act(extra.key)
        record(extra.key)
        if extra.tip and imgui.is_item_hovered():
            request_item_tooltip(extra.tip)
        right -= button + 4 * unit
    middle = top + height * .5
    box_lo = (left + 28 * unit, middle - 16 * unit)
    box_hi = (box_lo[0] + 32 * unit, box_lo[1] + 32 * unit)
    if lead_drag is not None:
        imgui.set_cursor_screen_pos(box_lo)
        imgui.invisible_button(ident + ":lead", (box_hi[0] - box_lo[0], box_hi[1] - box_lo[1]))
        record("lead")
        result.lead_hovered = imgui.is_item_hovered()
        lead_drag()
    grip_lit = _drag_handle(ident, state, result, origin, top, height, right, unit, rects)
    draw_control_glyph(dl, "drag", (left + 8 * unit, middle - 11 * unit), (left + 22 * unit, middle + 11 * unit),
                       visuals["text"] if grip_lit else visuals["muted"], icon_size=20 * unit)
    if header.thumb is not None:
        draw_thumb(dl, box_lo, box_hi, header.thumb, unit, visuals, rounding=8.0)
        if header.count > 1:
            draw_count_badge(dl, (box_hi[0] - 2 * unit, box_hi[1] - 3 * unit), header.count, unit, visuals)
    else:
        draw_smooth_rect_filled(dl, box_lo, box_hi, imgui.get_color_u32((*visuals["accent"][:3], .24)),
                                9 * unit, target="controls")
        draw_smooth_rect(dl, box_lo, box_hi, imgui.get_color_u32((*visuals["accent"][:3], .8)), 9 * unit,
                         max(1.0, unit), target="controls")
        draw_scene_icon(dl, box_lo, box_hi, header.icon, (18 * unit, 18 * unit), visuals["text"])
    text_left, text_right = box_hi[0] + 10 * unit + (6 * unit if header.count > 1 else 0.0), right - 4 * unit
    if header.collapsed:
        _collapsed_status(dl, header, text_left, text_right, middle, unit, visuals, theme)
    else:
        color = visuals["text"]
        if header.flash > 0.0:
            glow, light = min(1.0, header.flash), tuple(min(1.0, value * .55 + .45) for value in visuals["accent"][:3])
            color = (*(base + (tint - base) * glow for base, tint in zip(color[:3], light)), color[3])
        scene_label(dl, (text_left, top + 10 * unit), (text_right, top + 44 * unit), header.title, unit=unit,
                    size=_TITLE_SIZE, color=color)
    return result


__all__ = ["COLLAPSED_HEIGHT", "FloatingHeader", "FloatingHeaderResult", "FloatingPanelState", "HEADER_HEIGHT",
           "HeaderButton", "PANEL_MIN_WIDTH", "PANEL_WIDTH", "PanelDock", "PanelMenuItem", "PanelThumb",
           "SNAP_DISTANCE", "cover_uv", "draw_count_badge", "draw_floating_header", "draw_panel_menu",
           "draw_switch", "draw_switch_menu_row", "draw_thumb", "header_height", "overlaps", "panel_beside",
           "panel_clamp", "panel_clear_of", "panel_dock_at", "panel_over", "switch_menu_row_size"]
