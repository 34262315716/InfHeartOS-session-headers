"""Draw the guidance viewport tools publish (``utils/scene_hud.py``) inside the scene.

The caption follows the pointer. The shortcut strip sits in the scene's
lower-left corner, scatter's sources above it, and both rise above the
companion bar, cards and rail when those would cover them. Only the source
bar takes input; its geometry joins the Studio's surface hit test. Selection
changes requested from the bar run on the host through ``schedule_action``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from .asset_drag import get_asset_drag
from .components.scene_drop_indicator import (
    SceneDropIndicatorSpec,
    SceneDropIndicatorState,
    SceneLandingSpec,
    draw_scene_drop_indicator,
    draw_scene_landing,
)
from .components.shortcut_strip import ShortcutItem, draw_shortcut_strip, shortcut_strip_size
from .display_scale import ui_unit
from .material_symbols import material_icon
from .paint import draw_centered_icon, draw_smooth_rect_filled
from .scene_drop_feedback import project_scene_drop_location, scene_drop_indicator_obstacles
from .scene_lock_hover import OWNER as LOCK_HOVER_OWNER, SceneLockHover, lock_box_edges
from .scene_surfaces import draw_framed_surface, scene_label, scene_label_width, surface_visuals
from .widgets import mouse_hovering_rect
from .window_bounds import get_scene_content_rect
from ...utils import scene_hud
from ...utils.scene_tools import active_tool_id

if TYPE_CHECKING:
    from ..panels.app import AIStudio

Rect = tuple[tuple[float, float], tuple[float, float]]
Box = tuple[float, float, float, float]

_SOURCE_WINDOW_FLAGS = (
    imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_SCROLLBAR
    | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_NAV
    | imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS | imgui.WindowFlags.NO_BACKGROUND
)
_TEXT = 16.0
_BAR_HEIGHT = 40.0
_CHIP_HEIGHT = 28.0


def lift_above(box: Box, obstacles: list[Box], *, gap: float, top: float) -> Box:
    """Move ``box`` (x0, y0, x1, y1) up until no obstacle overlaps it; keep it if it would leave the top."""
    x0, y0, x1, y1 = box
    height = y1 - y0
    for _attempt in range(len(obstacles) + 1):
        hits = [o for o in obstacles if o[0] < x1 and o[2] > x0 and o[1] < y1 and o[3] > y0]
        if not hits:
            return x0, y0, x1, y1
        y1 = min(o[1] for o in hits) - gap
        y0 = y1 - height
        if y0 < top:
            return box
    return box


def _tone_state(tone: str) -> SceneDropIndicatorState:
    if tone == "danger":
        return SceneDropIndicatorState.BLOCKED
    if tone == "warning":
        return SceneDropIndicatorState.REPLACE
    return SceneDropIndicatorState.CREATE


class SceneToolHud:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.reserved_bottom = 0.0
        self._source_rect: Rect | None = None
        # This frame's geometry, read by native acceptance probes.
        self.strip_rect: Rect | None = None
        self.source_close_rects: dict[str, Rect] = {}
        self.pick_rect: Rect | None = None
        self._area = 0
        # The locked object under the pointer, fed by the Studio's modal (``observe``).
        self.lock_hover = SceneLockHover(app)

    def close(self) -> None:
        self.lock_hover.clear()
        if self._area:
            scene_hud.drop_consumer(self._area)
            self._area = 0
        self._source_rect = None
        self.reserved_bottom = 0.0

    def hit_test(self, position: tuple[float, float]) -> bool:
        rect = self._source_rect
        return bool(rect and rect[0][0] <= position[0] < rect[1][0] and rect[0][1] <= position[1] < rect[1][1])

    def _owns_pointer(self, event: bpy.types.Event) -> bool:
        return bool(self.app.event_ui_blocked(event))

    def _obstacles(self) -> list[Box]:
        """Scene overlays the HUD must not hide behind: cards, drop zones, the rail, the companion bar,
        board mode's navigator and the floating panels beside the selection."""
        boxes = [(x, y, x + w, y + h) for x, y, w, h in scene_drop_indicator_obstacles(self.app)]
        # Board mode's navigator publishes its bar and map once drawn (lazy state on the host).
        boxes += [(x, y, x + w, y + h) for x, y, w, h in self.app.__dict__.get("_board_nav_surface_rects", ())]
        # Floating panels beside the selection: Master Move and the discovery panel it docks next to.
        for name in ("master_move", "focus_discovery"):
            panel = self.app.__dict__.get(name)
            rect = panel.window_rect if panel is not None and panel.visible else None
            if rect is not None:
                boxes.append((rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]))
        role_bar = self.app.__dict__.get("role_command_bar")
        rect = role_bar.window_rect if role_bar is not None else None
        if rect is not None and rect[2] > 0 and rect[3] > 0:
            boxes.append((rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]))
        return boxes

    def _pointer_position(self, pointer: tuple[int, int]) -> tuple[float, float] | None:
        app = self.app
        region = app.context.region
        if region is None:
            return None
        scale = max(float(app.screen_scale), 1e-6)
        return (pointer[0] - region.x) / scale, app.screen_height - (pointer[1] - region.y) / scale

    def draw(self) -> None:
        app = self.app
        self._source_rect = None
        self.strip_rect = None
        self.source_close_rects = {}
        self.pick_rect = None
        self.reserved_bottom = 0.0
        context = app.context
        area = context.area
        if area is None or area.type != "VIEW_3D":
            return
        self._area = area.as_pointer()
        scene_hud.mark_consumer(self._area, self._owns_pointer)
        # An asset drag owns the pointer and draws its own caption; a lock note would only repeat it.
        dragging = get_asset_drag(app).payload is not None
        if dragging:
            self.lock_hover.clear()
        else:
            self.lock_hover.refresh(context)
        huds = scene_hud.current(self._area)
        if not huds:
            return
        tool = active_tool_id(context) if context.mode == "OBJECT" else ""
        huds = tuple(hud for hud in huds if not hud.tool or hud.tool == tool)
        if not huds:
            return
        unit = ui_unit(app.screen_scale)
        safe = get_scene_content_rect(app)
        dl = imgui.get_background_draw_list()
        left = safe.x_min + 12 * unit
        bottom = safe.y_max - 12 * unit
        max_width = max(1.0, safe.width - 24 * unit)
        obstacles = self._obstacles()
        drawn: list[Box] = []
        for hud in huds:
            if hud.keys:
                items = tuple(ShortcutItem(key.keys, key.label, key.active, key.joiner, key.icon, key.tone)
                              for key in hud.keys)
                width, height = shortcut_strip_size(items, max_width=max_width, unit=unit)
                box = lift_above((left, bottom - height, left + width, bottom), obstacles,
                                 gap=8 * unit, top=safe.y_min)
                strip = draw_shortcut_strip(dl, items, (box[0] + box[2]) * .5, box[3], max_width=max_width, unit=unit)
                self.strip_rect = strip
                if strip is not None:
                    drawn.append((strip[0][0], strip[0][1], strip[1][0], strip[1][1]))
                    bottom = strip[0][1] - 8 * unit
            if hud.sources is not None:
                rect = self._draw_sources(hud, left, bottom, max_width, unit, obstacles, safe.y_min)
                if rect is not None:
                    drawn.append((rect[0][0], rect[0][1], rect[1][0], rect[1][1]))
                    bottom = rect[0][1] - 8 * unit
        avoid = [(o[0], o[1], o[2] - o[0], o[3] - o[1]) for o in obstacles + drawn]
        column = (app.screen_width * .5 - 320.0, app.screen_width * .5 + 320.0)
        if any(box[0] < column[1] and box[2] > column[0] for box in drawn):
            # Toasts (centred, up to 640 wide) rise above the strip and sources instead of covering them.
            self.reserved_bottom = max(0.0, app.screen_height - min(box[1] for box in drawn) + 8 * unit)
        # A handle's hover hint goes stale while an asset drag owns the pointer: the drag draws its own caption.
        if not dragging and any(hud.owner == LOCK_HOVER_OWNER for hud in huds):
            self._draw_lock_box(dl, context, unit)
        for hud in huds:
            caption = hud.caption
            if caption is None or hud.pointer is None or (dragging and hud.owner.startswith("place-hover")):
                continue
            position = self._pointer_position(hud.pointer)
            if position is None:
                continue
            spec = SceneDropIndicatorSpec(caption.title, _tone_state(caption.tone), detail=caption.detail,
                                          badge=caption.badge, badge_tone=caption.badge_tone)
            draw_scene_drop_indicator(dl, position, (safe.x_min, safe.y_min), (safe.x_max, safe.y_max), spec,
                                      unit=unit, avoid=tuple(avoid), marker=False)

    def _draw_lock_box(self, dl: imgui.DrawList, context: bpy.types.Context, unit: float) -> None:
        """Outline the locked object under the pointer with a dashed box."""
        obj = self.lock_hover.locked_object(context)
        if obj is None:
            return
        edges = []
        for start, end in lock_box_edges(obj):
            a = project_scene_drop_location(self.app, (start.x, start.y, start.z))
            b = project_scene_drop_location(self.app, (end.x, end.y, end.z))
            if a is not None and b is not None:
                edges.append((a, b))
        if edges:
            draw_scene_landing(dl, SceneLandingSpec(box=tuple(edges), box_dashed=True, tone="neutral"), unit=unit)

    def _draw_sources(self, hud: scene_hud.SceneHud, left: float, bottom: float, max_width: float,
                      unit: float, obstacles: list[Box], top: float) -> Rect | None:
        sources = hud.sources
        visuals = surface_visuals()
        title = sources.hint if not sources.items else ""
        label_width = scene_label_width(title, unit=unit, size=_TEXT) if title else 0.0
        chips = [(item, scene_label_width(item.label, unit=unit, size=_TEXT) + 52 * unit) for item in sources.items]
        pick_width = (scene_label_width(sources.pick_label, unit=unit, size=_TEXT) + 48 * unit
                      if sources.pick_label else 0.0)
        width = 16 * unit + (label_width if title else sum(w for _item, w in chips) + 6 * unit * max(0, len(chips) - 1))
        width = min(max_width, width + 16 * unit + (pick_width + 8 * unit if pick_width else 0.0))
        box = lift_above((left, bottom - _BAR_HEIGHT * unit, left + width, bottom), obstacles, gap=8 * unit, top=top)
        lo, hi = (box[0], box[1]), (box[2], box[3])
        imgui.set_next_window_pos(lo, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, hi[1] - lo[1]), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        removed = ""
        picked = False
        try:
            if imgui.begin("##SceneToolSources", False, _SOURCE_WINDOW_FLAGS)[0]:
                dl = imgui.get_window_draw_list()
                draw_framed_surface(dl, lo, hi, unit=unit, rounding=12 * unit)
                y = lo[1] + (_BAR_HEIGHT - _CHIP_HEIGHT) * .5 * unit
                end = hi[0] - 8 * unit
                if pick_width:
                    pick_lo = (max(lo[0] + 8 * unit, end - pick_width), y)
                    pick_hi = (end, y + _CHIP_HEIGHT * unit)
                    imgui.set_cursor_screen_pos(pick_lo)
                    picked = imgui.invisible_button("##SceneSourcePick", (pick_hi[0] - pick_lo[0], _CHIP_HEIGHT * unit))
                    hovered = mouse_hovering_rect(pick_lo, pick_hi)
                    fill = (visuals["accent"] if sources.picking
                            else visuals["hovered"] if hovered else visuals["raised"])
                    tint = visuals["selected_label"].normal if sources.picking else visuals["text"]
                    draw_smooth_rect_filled(dl, pick_lo, pick_hi, imgui.get_color_u32(fill),
                                            _CHIP_HEIGHT * .5 * unit, target="controls")
                    draw_centered_icon(dl, (pick_lo[0] + 6 * unit, pick_lo[1]), (pick_lo[0] + 30 * unit, pick_hi[1]),
                                       material_icon("scatter_pick"), (18 * unit, 18 * unit), tint)
                    scene_label(dl, (pick_lo[0] + 32 * unit, pick_lo[1]), (pick_hi[0] - 12 * unit, pick_hi[1]),
                                sources.pick_label, unit=unit, size=_TEXT, color=tint)
                    self.pick_rect = (pick_lo, pick_hi)
                    end = pick_lo[0] - 8 * unit
                if title:
                    scene_label(dl, (lo[0] + 16 * unit, lo[1]), (end - 8 * unit, hi[1]), title,
                                unit=unit, size=_TEXT, color=visuals["warning"])
                x = lo[0] + 16 * unit
                for item, chip_width in chips:
                    chip_lo, chip_hi = (x, y), (min(x + chip_width, end), y + _CHIP_HEIGHT * unit)
                    if chip_hi[0] <= chip_lo[0] + 40 * unit:
                        break
                    draw_smooth_rect_filled(dl, chip_lo, chip_hi, imgui.get_color_u32(visuals["raised"]),
                                            _CHIP_HEIGHT * .5 * unit, target="controls")
                    dot = (chip_lo[0] + 14 * unit, (chip_lo[1] + chip_hi[1]) * .5)
                    dl.add_circle_filled(dot, 6 * unit, imgui.get_color_u32((*item.color, 1.0)))
                    scene_label(dl, (chip_lo[0] + 26 * unit, chip_lo[1]), (chip_hi[0] - 26 * unit, chip_hi[1]),
                                item.label, unit=unit, size=_TEXT)
                    close_lo = (chip_hi[0] - 26 * unit, chip_lo[1])
                    imgui.set_cursor_screen_pos(close_lo)
                    if imgui.invisible_button(f"##SceneSourceRemove_{item.name}", (26 * unit, _CHIP_HEIGHT * unit)):
                        removed = item.name
                    self.source_close_rects[item.name] = (close_lo, chip_hi)
                    hovered = mouse_hovering_rect(close_lo, chip_hi)
                    color = visuals["text"] if hovered else visuals["muted"]
                    cx, cy = close_lo[0] + 12 * unit, dot[1]
                    tint = imgui.get_color_u32(color)
                    dl.add_line((cx - 4 * unit, cy - 4 * unit), (cx + 4 * unit, cy + 4 * unit), tint, 1.6 * unit)
                    dl.add_line((cx - 4 * unit, cy + 4 * unit), (cx + 4 * unit, cy - 4 * unit), tint, 1.6 * unit)
                    x = chip_hi[0] + 6 * unit
            imgui.end()
        finally:
            imgui.pop_style_var()
            imgui.pop_style_var()
        self._source_rect = (lo, hi)
        if removed:
            self.app.schedule_action(lambda _context, name=removed: _deselect(name))
        if picked:
            # The tool toggles picking on its next event; it owns the state the bar shows.
            scene_hud.request(hud.owner, "pick")
        return lo, hi


def _deselect(name: str) -> None:
    obj = bpy.context.view_layer.objects.get(name)
    if obj is not None:
        obj.select_set(False)
