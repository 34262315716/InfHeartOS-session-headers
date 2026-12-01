"""Where a floating panel sits: its default place, title-bar drags, docks, remembered places and the drag fade.

Each floating panel owner (automatic part discovery, Master Move) keeps one
``FloatingPanelFrame``. The frame resolves the window's position and width each
frame, follows a title-bar drag reported by ``draw_floating_header``, lights
the dock it would snap to and remembers where the user left the panel in each
layout in one add-on preference.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
import json
from math import hypot, isfinite
from typing import TYPE_CHECKING

from slimgui import imgui

from ...i18n import _T
from ...utils import get_pref, mark_preferences_changed
from ..gui import effects_policy
from ..gui.components.floating_panel import (PANEL_MIN_WIDTH, PANEL_WIDTH, SNAP_DISTANCE, FloatingHeaderResult,
                                             PanelDock, panel_beside, panel_clamp, panel_clear_of, panel_dock_at,
                                             panel_over)
from ..gui.paint import draw_smooth_rect, draw_smooth_rect_filled
from ..gui.scene_surfaces import scene_label, scene_label_width, surface_visuals
from ..gui.window_bounds import ViewportSafeRect

if TYPE_CHECKING:
    import bpy

    from ..panels.app import AIStudio


Point = tuple[float, float]
Rect = tuple[Point, Point]
Area = tuple[float, float, float, float]

# A panel keeps this far inside the canvas.
MARGIN = 8.0
# Without anything to sit beside, a panel's top is this far below the canvas top.
TOP = 70.0
# A rail dock catches a dragged panel whose top is this close to the rail's.
RAIL_REACH = 120.0
# During an asset drag a panel fades to this opacity and lets drops through.
_FADED = .14
_FADE_SECONDS = .15
_TIP_SIZE = 14.0
_GUIDE_RAIL_HEIGHT = 300.0
_PLACE_KINDS = frozenset({"right", "left", "rail", "free"})


@dataclass(frozen=True)
class PanelPlace:
    """Where the user left a panel in one layout.

    ``kind`` is "right" or "left" (docked at that canvas edge), "rail" (beside
    the object rail) or "free"; ``x`` and ``y`` are fractions of the canvas,
    and a side dock keeps only ``y``.
    """
    kind: str
    x: float = 0.0
    y: float = 0.0


@dataclass(frozen=True)
class PanelAnchor:
    """What a panel opens beside: ``rect`` on its rail, the rail's outer ``side``, the rail and the selection."""
    rect: Rect | None = None
    side: str = "RIGHT"
    rail: Rect | None = None
    avoid: Rect | None = None


def parse_places(raw: str) -> dict[str, PanelPlace]:
    """The remembered place of each layout, read from the preference; anything invalid is dropped."""
    try:
        data = json.loads(raw) if raw else {}
    except ValueError:
        return {}
    places: dict[str, PanelPlace] = {}
    if not isinstance(data, dict):
        return places
    for layout in ("workbench", "scene"):
        value = data.get(layout)
        if not isinstance(value, dict) or value.get("kind") not in _PLACE_KINDS:
            continue
        x, y = value.get("x", 0.0), value.get("y", 0.0)
        if type(x) not in (int, float) or type(y) not in (int, float) or not isfinite(x) or not isfinite(y):
            continue
        places[layout] = PanelPlace(value["kind"], min(max(float(x), 0.0), 1.0), min(max(float(y), 0.0), 1.0))
    return places


def dump_places(places: dict[str, PanelPlace]) -> str:
    return json.dumps({layout: asdict(place) for layout, place in sorted(places.items())},
                      separators=(",", ":")) if places else ""


def panel_layout(app: AIStudio) -> str:
    """Each layout remembers its own place: "workbench" or "scene"."""
    return "scene" if app.scene_mode else "workbench"


def workbench_rect(app: AIStudio) -> Rect | None:
    rect = app.history_panel.window_rect
    if rect is None or rect[2] <= 0 or rect[3] <= 0:
        return None
    x, y, width, height = rect
    return (x, y), (x + width, y + height)


def home_top(app: AIStudio, safe: ViewportSafeRect, unit: float) -> float:
    """Without the workbench a panel starts below the account bar, or near the canvas top."""
    status = app.user_status_bar.window_rect
    if status is not None and status[3] > 0:
        return status[1] + status[3] + MARGIN * unit
    return safe.y_min + TOP * unit


def panel_area(app: AIStudio, safe: ViewportSafeRect, unit: float) -> Area:
    """Where a panel may be: the canvas less a margin.

    In the workbench layout it reaches the workbench's right edge even where
    the workbench meets the canvas edge, so a panel over it lines up with it.
    """
    margin = MARGIN * unit
    right = safe.x_max - margin
    workbench = workbench_rect(app) if panel_layout(app) == "workbench" else None
    if workbench is not None:
        right = max(right, min(safe.x_max, workbench[1][0]))
    return safe.x_min + margin, safe.y_min + margin, right, safe.y_max - margin


def panel_docks(app: AIStudio, layout: str, width: float, area: Area,
                beside: tuple[Point, float] | None) -> tuple[PanelDock, ...]:
    """Where a dragged panel snaps: the canvas's right and left edges, then beside the rail."""
    workbench = layout == "workbench"
    shell = app.studio_shell
    covers_chat = workbench and shell.win_rect[2] > 0
    docks = [PanelDock("right", area[2] - width,
                       label=_T("Release to dock right, over the Asset Craft Bench") if workbench
                       else _T("Release to dock at the right edge")),
             PanelDock("left", max(area[0], shell.content_left) if covers_chat else area[0],
                       label=_T("Release to dock left, over the chat") if covers_chat
                       else _T("Release to dock at the left edge"))]
    if beside is not None:
        (x, y), _width = beside
        docks.append(PanelDock("rail", x, y, _T("Release to dock beside the object rail")))
    return tuple(docks)


def _dashed_rect(dl: imgui.DrawList, lo: Point, hi: Point, color: int, thickness: float, dash: float,
                 gap: float) -> None:
    corners = (lo, (hi[0], lo[1]), hi, (lo[0], hi[1]))
    for start, end in zip(corners, (*corners[1:], corners[0])):
        length = hypot(end[0] - start[0], end[1] - start[1])
        if length <= 0:
            continue
        dx, dy = (end[0] - start[0]) / length, (end[1] - start[1]) / length
        offset = 0.0
        while offset < length:
            stop = min(length, offset + dash)
            dl.add_line((start[0] + dx * offset, start[1] + dy * offset),
                        (start[0] + dx * stop, start[1] + dy * stop), color, thickness)
            offset += dash + gap


class FloatingPanelFrame:
    """One floating panel's place: resolved each frame, dragged by its title bar, remembered per layout.

    ``preference`` names the add-on string preference holding the remembered
    places as JSON.
    """

    def __init__(self, app: AIStudio, *, preference: str) -> None:
        self.app = app
        self.preference = preference
        # Where the panel was last drawn, kept while the rail it sits beside is hidden.
        self.drawn: tuple[Point, float] | None = None
        # A title-bar drag: where the panel was at the press, where it is now, and the dock it would snap to.
        self.drag_origin: Point | None = None
        self.drag_position: Point | None = None
        self.drag_width = 0.0
        self.hot_dock: PanelDock | None = None
        # Opacity animation (from, to, start time); a panel fades while any asset is dragged.
        self.fade = (1.0, 1.0, 0.0)
        self.fading = False
        self._places_raw: str | None = None
        self._places: dict[str, PanelPlace] = {}

    # ------------------------------------------------------------ memory

    def places(self) -> dict[str, PanelPlace]:
        """Where the user left the panel in each layout; re-read only when the preference changes."""
        raw = getattr(get_pref(), self.preference)
        if raw != self._places_raw:
            self._places_raw, self._places = raw, parse_places(raw)
        return self._places

    def remember_place(self, layout: str, place: PanelPlace | None) -> None:
        """Keep (or, with None, forget) where the panel is in ``layout``; the preference is written on the TIMER."""
        places = dict(self.places())
        if place is None:
            places.pop(layout, None)
        else:
            places[layout] = place
        value = dump_places(places)
        # Until the TIMER writes it, the preference still holds the previous value; this copy wins meanwhile.
        self._places = places
        name = self.preference

        def write(_context: bpy.types.Context | None) -> None:
            setattr(get_pref(), name, value)
            mark_preferences_changed()

        self.app.schedule_action(write)
        self.app._tag_host_redraw()

    def reset_place(self) -> None:
        """Double-click on the title or ⋯ › Back to the default place, in the current layout only."""
        self.cancel_drag()
        self.remember_place(panel_layout(self.app), None)

    def cancel_drag(self) -> None:
        self.drag_origin = self.drag_position = self.hot_dock = None

    # ------------------------------------------------------------ placement

    def resolve(self, height_at: Callable[[float], float], unit: float, safe: ViewportSafeRect,
                anchor: PanelAnchor, *, prefer: PanelAnchor | None = None,
                clear_of: tuple[Rect, ...] = ()) -> tuple[Point, float, float, tuple[PanelDock, ...]]:
        """The panel's position, width and height this frame, and the docks a drag can snap to.

        A drag in progress wins; then the place the user left the panel in this
        layout; then beside ``prefer`` (the preview sampler for discovery);
        then the default: over the asset workbench in the workbench layout and
        beside ``anchor`` on the rail in the scene layout. Only a default place
        moves clear of the ``clear_of`` panels.
        """
        app = self.app
        margin = MARGIN * unit
        area = panel_area(app, safe, unit)
        cap = max(1.0, area[3] - area[1])
        width = max(1.0, min(PANEL_WIDTH * unit, area[2] - area[0]))
        narrow = min(width, PANEL_MIN_WIDTH * unit)
        # Beside an anchor it is placed at its narrowest (tallest) height, so the chosen width always fits.
        tallest = min(height_at(narrow), cap)

        def beside(target: PanelAnchor | None) -> tuple[Point, float] | None:
            if target is None or target.rect is None:
                return None
            return panel_beside(width, tallest, target.rect, target.side, target.rail, area, gap=margin,
                                top=TOP * unit, min_width=narrow, avoid=target.avoid)

        rail = beside(anchor)
        layout = panel_layout(app)
        docks = panel_docks(app, layout, width, area, rail)
        place = self.places().get(layout)
        # Where it was drawn last, for a rail that is hidden (under native popups, without a selection).
        remembered = self.drawn or ((area[2] - width, safe.y_min + TOP * unit), width)
        preferred = beside(prefer)
        default = False
        if self.drag_position is not None:
            position, width = self.drag_position, self.drag_width
        elif place is not None and place.kind == "rail":
            position, width = rail if rail is not None else remembered
        elif place is not None:
            x = next((dock.x for dock in docks if dock.kind == place.kind), safe.x_min + place.x * safe.width)
            position = (x, safe.y_min + place.y * safe.height)
        elif preferred is not None:
            position, width = preferred
        elif layout == "workbench":
            position = panel_over((width, tallest), workbench_rect(app), area, margin=0.0,
                                  top=home_top(app, safe, unit))
            default = True
        else:
            position, width = rail if rail is not None else remembered
            default = True
        height = max(1.0, min(height_at(width), cap))
        position = panel_clamp(position, (width, height), area, margin=0.0)
        if default and clear_of:
            position = panel_clear_of(position, (width, height), clear_of, area, gap=margin)
        self.drawn = (position, width)
        return position, width, height, docks

    def follow_drag(self, result: FloatingHeaderResult, position: Point, width: float, height: float,
                    docks: tuple[PanelDock, ...], safe: ViewportSafeRect, unit: float) -> None:
        """Move the panel with its title bar, light the dock it would snap to and remember where it lands."""
        if not result.dragging:
            return
        if self.drag_origin is None:
            self.drag_origin, self.drag_width = position, width
        target = panel_clamp((self.drag_origin[0] + result.drag_delta[0], self.drag_origin[1] + result.drag_delta[1]),
                             (self.drag_width, height), panel_area(self.app, safe, unit), margin=0.0)
        self.drag_position = target
        self.hot_dock = panel_dock_at(target, docks, snap=SNAP_DISTANCE * unit, reach=RAIL_REACH * unit)
        if not result.drag_released:
            return
        dock, self.hot_dock = self.hot_dock, None
        self.drag_origin = self.drag_position = None
        fraction_y = (target[1] - safe.y_min) / max(1.0, safe.height)
        if dock is None:
            place = PanelPlace("free", (target[0] - safe.x_min) / max(1.0, safe.width), fraction_y)
        elif dock.kind == "rail":
            place = PanelPlace("rail")
        else:
            place = PanelPlace(dock.kind, 0.0, fraction_y)
        self.remember_place(panel_layout(self.app), place)

    def alpha(self) -> float:
        """1, or faded while any asset is dragged so the panel never hides a destination."""
        moving = self.app.asset_drag.moving
        self.fading = moving
        target = _FADED if moving else 1.0
        now = imgui.get_time()
        if effects_policy.reduced_motion():
            self.fade = (target, target, now)
            return target
        start, end, started = self.fade
        progress = min(1.0, max(0.0, (now - started) / _FADE_SECONDS))
        current = start + (end - start) * progress * progress * (3.0 - 2.0 * progress)
        if end != target:
            self.fade = (current, target, now)
        return current

    # ------------------------------------------------------------ drag feedback

    def draw_guides(self, docks: tuple[PanelDock, ...], width: float, safe: ViewportSafeRect, unit: float) -> None:
        """While the panel is dragged, dashed frames show where it can snap; under the panel, over everything else."""
        if self.drag_origin is None:
            return
        visuals = surface_visuals()
        margin = MARGIN * unit
        dl = imgui.get_window_draw_list()
        dl.push_clip_rect((0.0, 0.0), tuple(imgui.get_io().display_size), False)
        try:
            for dock in docks:
                hot = self.hot_dock is not None and self.hot_dock.kind == dock.kind
                color = visuals["success"] if hot else visuals["accent"]
                top = dock.y if dock.y is not None else safe.y_min + margin
                bottom = (min(top + _GUIDE_RAIL_HEIGHT * unit, safe.y_max - margin) if dock.y is not None
                          else safe.y_max - margin)
                lo, hi = (dock.x, top), (dock.x + width, bottom)
                draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((*color[:3], .14 if hot else .1)), 12 * unit,
                                        target="surfaces")
                _dashed_rect(dl, lo, hi, imgui.get_color_u32((*color[:3], .9)), 2 * unit, 8 * unit, 6 * unit)
        finally:
            dl.pop_clip_rect()

    def draw_tip(self, position: Point, safe: ViewportSafeRect, unit: float) -> None:
        """What releasing does, just above the dragged panel."""
        dock = self.hot_dock
        if dock is None or self.drag_origin is None:
            return
        visuals = surface_visuals()
        dl = imgui.get_window_draw_list()
        width = scene_label_width(dock.label, unit=unit, size=_TIP_SIZE) + 20 * unit
        lo = (position[0] + 14 * unit, max(safe.y_min, position[1] - 38 * unit))
        hi = (lo[0] + width, lo[1] + 30 * unit)
        dl.push_clip_rect((0.0, 0.0), tuple(imgui.get_io().display_size), False)
        try:
            draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(visuals["outer"]), 9 * unit, target="surfaces")
            draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(visuals["accent"]), 9 * unit, max(1.0, unit),
                             target="surfaces")
            scene_label(dl, (lo[0] + 10 * unit, lo[1]), (hi[0] - 10 * unit, hi[1]), dock.label, unit=unit,
                        size=_TIP_SIZE, color=visuals["text"])
        finally:
            dl.pop_clip_rect()


__all__ = ["FloatingPanelFrame", "MARGIN", "PanelAnchor", "PanelPlace", "RAIL_REACH", "TOP", "dump_places",
           "home_top", "panel_area", "panel_docks", "panel_layout", "parse_places", "workbench_rect"]
