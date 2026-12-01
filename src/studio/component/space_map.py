"""Scene spaces and explicit board portals, outside the business panels."""
from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..gui.app.app import App
    from bpy.types import Image

import gpu
from slimgui import imgui

from ..gui.panel_header import PanelHeaderState, draw_panel_header, PanelHeaderAction, draw_header_action_button

from ..gui.app.style_scopes import push_shell_window
from ..gui.app.themes import get_theme
from ..gui.activity_island_motion import Transition
from ..gui.asset_drag import asset_drag_active, current_asset_payload, get_asset_drag
from ..gui.asset_drag_payload import iter_asset_leaves
from ..gui.overlay_manager import OverlayLevel
from ..gui.paint import draw_smooth_rect_filled
from ..gui.space_map_controls import map_button, map_input, map_combo, map_combo_rect
from ..gui.material_symbols import material_icon
from ..spaces.models import SpaceCard
from .. import task_status
from ..gui.scene_surfaces import draw_chip, draw_framed_surface, draw_scene_icon, scene_button, scene_label, surface_visuals, control_icon_button
from ..gui.space_map_layout import (portal_badge_rect, space_card_grid, space_entry_rect, space_popup_rect,
                                    space_browser_geometry, space_canvas_bands, space_overlay_bounds, space_filter_rows)
from ..gui.space_graph_layout import (filter_space_cards, fit_graph, graph_positions, point_segment_distance,
                                     relation_segment, screen_rect, zoom_at)
from ..gui.texture import TexturePool
from ..gui.task_status_text import task_state_text
from ..gui.tooltip import clear_hover_delay, draw_item_tooltip, draw_text_tooltip, prepare_hover_window, request_custom_hover, tooltip_window
from ..gui.widgets import mouse_hovering_rect
from ..audio.sound_manager import SoundManager
from ..gui.window_bounds import get_scene_content_rect, get_viewport_safe_rect
from ..spaces.identity import OBJECT_ID_PROP
from ...i18n import _T
from ...utils import get_pref


_POPUP = "##SpaceMapPicker"
_OWNER = "scene:spaces:"
_ACTIONS = {"navigation/new": "new", "tools/image/close": "close", "context_menu/delete": "delete",
            "context_menu/edit": "edit", "navigation/workflows": "enter", "navigation/minimap": "locate",
            "navigation/fit": "fit", "navigation/settings": "settings", "media/camera": "capture",
            "generation/image": "image"}
_BLUE = (42 / 255, 130 / 255, 228 / 255, 1.0)
_BODY_TEXT = (170 / 255, 176 / 255, 176 / 255, 1.0)


class SpaceMapUI:
    """Drawing only reads the service or queues explicit user requests."""

    def __init__(self, app: "App") -> None:
        self.app = app
        self._header_state = PanelHeaderState()
        self._closed = False
        self._pending_open = False
        self._page = "browse"
        self._manage_id = ""
        self._link_board_id = ""
        self._link_board_name = ""
        self._link_had_portal = False
        self._name = ""
        self._focus_name = False
        self._reset_scroll = False
        self._anchor = None
        self._covers = {}
        self._cover_cards = None
        self._hover_requested = False
        self._foreign_popup = False
        self._relation_filter = ""
        self._focus_current = False
        self._map_popup_owned = False
        self._expanded = False
        self._drag_opened = False
        self._drag_hover_since = None
        self._view = "graph"
        self._search = self._group_filter = self._type_filter = ""
        self._selected_id = ""
        self._detail_tab = "resources"
        self._appearance = Transition(1.0)
        self._reduced_motion = False
        self._window_restore_key = None
        self._zoom, self._pan = 1.0, (24.0, 24.0)
        self._fit_requested = True
        self._node_drag_id = ""
        self._node_drag_position = None
        self._node_moved = False
        self._relation_target = self._relation_name = ""
        self._selected_relation = ""
        self._rename_relation_id = self._rename_relation_label = ""
        self._group_name = self._edit_group_id = ""
        self._panning = False
        self._task_snapshot = None
        self._task_badges = {}
        self._relations_snapshot = None
        self._relation_lanes = {}
        self._filter_snapshot = None
        self._filter_values = None
        self._filtered_cards = ()
        self._graph_snapshot = None
        self._graph_positions = {}
        self._graph_extent = None
        self.entry_rect = self.portal_rect = self.popup_rect = None
        self.control_rects = {}
        self._rail_portal_frame = -1
        self._rail_portal_control = None
        self._rail_portal_hovered = False

    @property
    def rects(self):
        return tuple(rect for rect in (self.entry_rect, self.portal_rect, self.popup_rect) if rect)

    def hit_test(self, position, *, include_portal=True, include_entry=True):
        if self._closed or self._foreign_popup:
            return False
        x, y = position
        rects = (self.entry_rect if include_entry else None,
                 self.portal_rect if include_portal else None, self.popup_rect)
        return any(rect and rect[0] <= x < rect[0] + rect[2] and rect[1] <= y < rect[1] + rect[3]
                   for rect in rects)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._pending_open = False
        self._expanded = False
        self.entry_rect = self.portal_rect = self.popup_rect = None
        self.control_rects.clear()
        clear_hover_delay(self.app, "spaces:cover")
        for _image, texture, texture_id, _size in self._covers.values():
            if TexturePool.get_tex(texture_id) is texture:
                TexturePool.pop_tex(texture_id)
        self._covers.clear()
        self._cover_cards = None
        self._filter_snapshot = self._graph_snapshot = self._task_snapshot = self._relations_snapshot = None
        self._filtered_cards = ()
        self._graph_positions.clear()
        self._task_badges.clear()
        self._relation_lanes.clear()
        overlays = getattr(self.app, "overlay_manager", None)
        if overlays is not None:
            for owner in ("entry", "portal", "popup"):
                overlays.invalidate_owner(_OWNER + owner)

    def _record(self, key: str) -> None:
        self.control_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    def _button(self, key: str, label: str = "", *, icon: str = "", symbol: str = "",
                action: str = "", size: tuple[float, float] = (0, 40), enabled: bool = True,
                selected: bool = False, primary: bool = False, danger: bool = False,
                tip: str = "") -> bool:
        resolved = action or ({"more": "more", "back": "back"}.get(symbol, "")) or _ACTIONS.get(icon, "")
        if key == "entry":
            resolved = "warning" if icon == "common/status/warning" else "graph"
            selected = self._expanded
        clicked = map_button("##SpaceMap:" + key, label, action=resolved, size=size,
                             unit=self._unit, enabled=enabled, selected=selected,
                             primary=primary, danger=danger, redraw=self.app._tag_host_redraw,
                             reduced_motion=self._reduced_motion)
        self._record(key)
        if tip:
            draw_item_tooltip(self.app, tip, hover_key="spaces:" + key, hover_delay_ms=350)
        return clicked

    def _input(self, key: str, value: str, hint: str, width: float = 0) -> tuple[bool, str]:
        changed, result = map_input("##SpaceMap:" + key, value, hint=hint, width=width, unit=self._unit)
        self._record(key)
        return changed, result

    def _card_surface(self, dl: imgui.ImDrawList, rect: tuple[float, float, float, float], *,
                      selected: bool = False, hovered: bool = False, dropping: bool = False) -> None:
        x, y, width, height = rect
        edge, radius = self._unit, min(12 * self._unit, height * .25)
        border = (42 / 255, 130 / 255, 228 / 255, 1) if selected or dropping else (.23, .27, .30, 1)
        body = (.10, .25, .40, 1) if dropping else (.16, .19, .21, 1) if hovered else (.115, .137, .15, 1)
        draw_smooth_rect_filled(dl, (x, y), (x + width, y + height), imgui.get_color_u32(border), radius, target="surfaces")
        draw_smooth_rect_filled(dl, (x + edge, y + edge), (x + width - edge, y + height - edge),
                                imgui.get_color_u32(body), max(0, radius - edge), target="surfaces")

    def _badge(self, dl: imgui.ImDrawList, label: str, rect: tuple[float, float, float, float], *,
               blue: bool = False) -> None:
        x, y, width, height = rect
        fill = (42 / 255, 130 / 255, 228 / 255, 1) if blue else (.16, .21, .25, 1)
        draw_smooth_rect_filled(dl, (x, y), (x + width, y + height), imgui.get_color_u32(fill), 6 * self._unit, target="controls")
        scene_label(dl, (x + 6 * self._unit, y), (x + width - 6 * self._unit, y + height), label,
                    unit=self._unit, size=14, color=(1, 1, 1, 1) if blue else (.78, .85, .89, 1), align=(.5, .5))

    def _accepts_drop(self, card: SpaceCard) -> bool:
        if not asset_drag_active(self.app) or card.current or not card.writable or self.app.spaces.pending:
            return False
        leaves = tuple(iter_asset_leaves(current_asset_payload(self.app)))
        return bool(leaves) and all(item.media_kind in {"image", "video", "model", "group", "splat"}
                                    and item.source != "reference_virtual" for item in leaves)

    def _open(self, page, anchor=None):
        self._page, self._anchor = page, anchor or self.entry_rect
        self._pending_open, self._reset_scroll = True, True
        self._expanded = True
        self._drag_opened = False
        if page == "browse":
            self._link_board_id = ""
        restore = getattr(self.app, "restore_keyboard_focus", None)
        if callable(restore):
            restore()

    def _open_links(self):
        service = self.app.spaces
        self._link_board_id = service.selected_board_id
        self._link_board_name = service.selected_board_name
        self._link_had_portal = service.selected_portal is not None
        self._open("link", self.portal_rect)

    def draw(self):
        self.entry_rect = self.popup_rect = None
        rail_current = self._rail_portal_frame == int(imgui.get_frame_count())
        if not rail_current:
            self.portal_rect = None
        self.control_rects = dict((self._rail_portal_control,)) if rail_current and self._rail_portal_control else {}
        self._hover_requested = False
        app = self.app
        if self._closed or app.is_closed() or app.should_exit() or getattr(app, "spaces", None) is None:
            return
        self._prune_covers(app.spaces.cards)
        native_popup = bool(imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP))
        if not native_popup:
            self._map_popup_owned = False
        self._foreign_popup = native_popup and not self._map_popup_owned
        if self._foreign_popup:
            clear_hover_delay(app, "spaces:cover")
            return
        dragging = asset_drag_active(app)
        self._unit = 1.0 / max(float(app.screen_scale), 1e-6)
        self._safe = get_scene_content_rect(app)
        safe = (self._safe.x_min, self._safe.y_min, self._safe.x_max, self._safe.y_max)
        if self._safe.width <= 0 or self._safe.height <= 0:
            return
        self._visuals = surface_visuals()
        self._reduced_motion = bool(get_pref().activity_island_reduce_motion)
        header_layout = getattr(app, "_os_header_layout", None)
        map_rects = tuple(getattr(app, "_board_nav_surface_rects", ()) or ())
        toolbar = getattr(app, "_scene_asset_handle_rect", None)
        occupied = ((toolbar[0][0], toolbar[0][1], toolbar[1][0] - toolbar[0][0],
                     toolbar[1][1] - toolbar[0][1]),) if toolbar else ()
        obstacles = tuple(rect for rect in (
            getattr(getattr(app, "role_command_bar", None), "window_rect", None),
            getattr(app, "_tool_bar_window_rect", None),
            getattr(app, "_studio_mode_bar_rect", None),
            *occupied,
        ) if rect)
        self.entry_rect = (header_layout["spaces"] if header_layout is not None else
                           space_entry_rect(safe, map_rects, obstacles=obstacles, unit=self._unit))
        if header_layout is not None:
            self._unit = header_layout["unit"]
        if self.entry_rect:
            self._draw_entry()
        # The portal belongs to the selected object's icon rail. It must never
        # acquire a second floating label surface or repel its parent rail.
        if rail_current and self._rail_portal_hovered and not dragging:
            portal = app.spaces.selected_portal
            if portal is not None and portal.valid:
                card = next((item for item in app.spaces.cards if item.id == portal.target_id), None)
                if card is not None:
                    self._preview(card, self._rail_portal_control[1])
        self._draw_popup(safe)
        if self._expanded and not native_popup and imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP):
            # Combos belong to the map. Keep submitting their parent next frame.
            self._map_popup_owned = True
        if not self._hover_requested:
            clear_hover_delay(app, "spaces:cover")

    def _dismiss(self):
        self._expanded = self._pending_open = self._drag_opened = False
        self.popup_rect = None
        self._drag_hover_since = None
        self._node_drag_id = ""
        self._node_drag_position = None
        self._panning = False
        self._hover_requested = False
        self._window_restore_key = None
        clear_hover_delay(self.app, "spaces:cover")

    def _drag_entry(self):
        """OS drops never open a destination that was not already visible."""
        if not asset_drag_active(self.app):
            self._drag_hover_since = None
            return
        controller = get_asset_drag(self.app)
        if getattr(controller, "_external_position", None) is not None:
            return
        x, y, w, h = self.entry_rect
        point = imgui.get_mouse_pos()
        inside = mouse_hovering_rect((x, y), (x + w, y + h), allow_when_blocked_by_active_item=True)
        if not inside:
            self._drag_hover_since = None
            return
        now = imgui.get_time()
        if self._drag_hover_since is None:
            self._drag_hover_since = now
        elif not self._expanded and now - self._drag_hover_since >= .5:
            self._open("browse", self.entry_rect)
            self._drag_opened = True

    def _register_drop(self, key, lo, hi, card=None):
        if not asset_drag_active(self.app):
            return
        controller = get_asset_drag(self.app)
        payload = current_asset_payload(self.app)
        if card is None:
            controller.register_target("space-map:" + key, lo, hi, _T("Drop on a space"),
                                       lambda _payload: False, accepts=False, priority=70)
            return
        leaves = tuple(iter_asset_leaves(payload))
        accepted = bool(leaves) and all(item.media_kind in {"image", "video", "model", "group", "splat"}
                                        and item.source != "reference_virtual" for item in leaves)
        accepted = accepted and not card.current and not self.app.spaces.pending and getattr(card, "writable", True)
        def drop(value, target=card.id):
            result = self.app.spaces.request_transfer(value, target)
            if result is not False:
                self._selected_id = target
                self._drag_opened = False
            return result
        controller.register_target("space-map:card:" + card.id, lo, hi,
                                   _T("Copy assets to space") + ": " + card.name,
                                   drop, accepts=accepted, priority=80)

    @contextmanager
    def _surface(self, name, rect):
        x, y, width, height = rect
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
                 | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_SAVED_SETTINGS
                 | imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLLBAR
                 | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE | imgui.WindowFlags.NO_FOCUS_ON_APPEARING)
        scope = push_shell_window(window_bg=(0, 0, 0, 0), include_table_layout=False)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (6 * self._unit, 6 * self._unit))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0)
        try:
            visible = imgui.begin("##SpaceMap:" + name, False, flags)[0]
            try:
                if visible:
                    draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + width, y + height), unit=self._unit,
                                        **({"rounding": 14 * self._unit} if name == "entry" else {}))
                    overlays = getattr(self.app, "overlay_manager", None)
                    if overlays is not None:
                        overlays.register_current_window(level=OverlayLevel.PINNED, owner=_OWNER + name)
                yield visible
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()

    def _draw_entry(self):
        unit, service = self._unit, self.app.spaces
        layout = getattr(self.app, "_os_header_layout", None)
        compact = layout is not None and not layout["space_label"]
        with self._surface("entry", self.entry_rect) as visible:
            if not visible:
                return
            width, height = self.entry_rect[2] - 12 * unit, self.entry_rect[3] - 12 * unit
            if width <= 0 or height <= 0:
                return
            pending = service.pending
            failed = not pending and service.message_level == "error" and bool(service.message)
            if service.can_go_back and not pending and not compact and width >= 130 * unit:
                if self._button("back", symbol="back", size=(height, height), enabled=not service.pending,
                                tip=_T("Back to space") + ": " + service.back_label):
                    service.request_back()
                imgui.same_line(spacing=4 * unit)
                width -= height + 4 * unit
            cancel_width = min(height, width) if pending else 0
            gap = min(4 * unit, max(0, width - cancel_width)) if pending else 0
            label = service.current_name or _T("Creative spaces")
            browsing = self._expanded and self._page == "browse"
            tip = _T("Close") if browsing else _T("Explore spaces")
            if compact:
                tip += " · " + label
            if pending or failed:
                label = _T("Pending") if pending else _T("The space operation failed")
                tip = _T(service.message) if service.message else label
            entry_width = width - cancel_width - gap
            if entry_width > 0 and self._button("entry", "" if compact else label,
                            icon="common/status/warning" if failed else "navigation/minimap",
                            symbol="" if pending or compact else "up" if self._expanded else "down", size=(entry_width, height), tip=tip):
                # An asset release still belongs to its drop controller. Only
                # an ordinary click toggles browse; subpages return to the map.
                if not asset_drag_active(self.app):
                    if browsing:
                        self._dismiss()
                    else:
                        self._open("browse", self.entry_rect)
            if pending:
                if entry_width > 0:
                    imgui.same_line(spacing=gap)
                if self._button("pending:cancel", icon="tools/image/close", size=(cancel_width, height), tip=_T("Cancel")):
                    service.cancel_pending()
            x, y, w, h = self.entry_rect
            self._register_drop("entry", (x, y), (x + w, y + h))
            self._drag_entry()

    def rail_portal_available(self):
        """Do not use a delayed service snapshot after the selection changes."""
        service = getattr(self.app, "spaces", None)
        selected = tuple(getattr(self.app.context, "selected_objects", ()))
        return bool(not self._closed and service and service.selected_board_id
                    and len(selected) == 1 and selected[0].name == service.selected_board_name
                    and selected[0].get(OBJECT_ID_PROP, "") == service.selected_board_id)

    def draw_rail_portal_entry(self, size):
        if not self.rail_portal_available():
            return
        self._unit = 1.0 / max(float(self.app.screen_scale), 1e-6)
        service, portal = self.app.spaces, self.app.spaces.selected_portal
        linked = portal is not None and portal.valid
        key = "portal:enter" if linked else "portal:link"
        clicked = control_icon_button("##SpaceMap:" + key, "portal", size=size[0],
                                      unit=size[0] / 40.0, selected=linked,
                                      enabled=not service.pending and not asset_drag_active(self.app))
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        self.portal_rect = (*lo, hi[0] - lo[0], hi[1] - lo[1])
        self._rail_portal_frame = int(imgui.get_frame_count())
        self._rail_portal_control = (key, (lo, hi))
        self._rail_portal_hovered = imgui.is_item_hovered()
        self.control_rects[key] = (lo, hi)
        if clicked:
            if linked:
                service.request_enter(portal.target_id)
            else:
                self._open_links()
        if imgui.is_item_clicked(imgui.MouseButton.RIGHT) and not service.pending:
            self._open_links()
        title = portal.target_name if linked else _T("Relink space" if portal else "Link space")
        lines = (_T("Right-click to change linked space"),) if linked else ()
        if portal is not None and not portal.valid:
            lines = (_T("Linked space is unavailable"),)
        draw_item_tooltip(self.app, title, lines, hover_key="spaces:portal:entry", hover_delay_ms=350)

    def _popup_placement(self, safe: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        """Overlay side panels when their remaining scene strip is too narrow."""
        layout = getattr(self.app, "_os_header_layout", None)
        anchor = (self.entry_rect or self._anchor) if self._page == "browse" else self._anchor
        header_bottom = None
        if layout is not None:
            anchor = anchor or layout["controls"]
            row = layout["row"]
            header_bottom = row[1] + row[3] + 8 * self._unit
        available_top = max(safe[1], header_bottom) if header_bottom is not None else safe[1]
        overlay = safe[2] - safe[0] < 600 * self._unit or safe[3] - available_top < 360 * self._unit
        viewport = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, self.app.screen_scale)
        safe = space_overlay_bounds(safe, (viewport.x_min, viewport.y_min, viewport.x_max, viewport.y_max),
                                    header_bottom=header_bottom, unit=self._unit)
        # An overlay uses the available viewport; its anchor must not shrink it
        # back to the tiny scene strip that caused the fallback.
        if overlay:
            anchor = None
        return space_popup_rect(safe, anchor, unit=self._unit, expanded=self._page == "browse")

    @contextmanager
    def _content_density(self) -> Iterator[None]:
        """Inherit the bench body font and size content to its live line scale."""
        navigation_unit = self._unit
        # Renderer.begin supplies the same medium body font used by the bench.
        # Its line scale also owns icons, explicit labels and card geometry.
        self._unit = max(1.0, imgui.get_font_size() / 20.0)
        try:
            yield
        finally:
            self._unit = navigation_unit

    def _draw_popup(self, safe: tuple[float, float, float, float]) -> None:
        if not self._expanded:
            return
        # Fit against the existing viewport/navigation geometry before changing
        # content density. Smaller chrome must not shrink the available canvas.
        rect = self._popup_placement(safe)
        if rect[2] <= 0 or rect[3] <= 0:
            return
        with self._content_density():
            self._draw_popup_window(rect)

    def _draw_popup_window(self, rect: tuple[float, float, float, float]) -> None:
        unit, service = self._unit, self.app.spaces
        opening = self._pending_open
        self._pending_open = False
        dragging = asset_drag_active(self.app)
        now = imgui.get_time()
        if opening:
            self._appearance.retarget(0.0, now, reduced_motion=True)
        self._appearance.retarget(1.0, now, duration=.16, reduced_motion=dragging or self._reduced_motion)
        opacity = self._appearance.sample(now)
        if self._appearance.is_running(now):
            self.app._tag_host_redraw()
        own_menu = self._map_popup_owned and imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)
        if not dragging and not own_menu and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
            self._dismiss()
            return
        restore_key = (self.app.scene_mode, rect)
        if not dragging and not own_menu and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP):
            if opening or self._window_restore_key != restore_key:
                # Restored business panels may focus themselves on appearing.
                # Raise this existing overlay once, never every frame: focused
                # inputs stay usable, native menus keep focus, and active asset
                # drags retain their source item until release.
                imgui.set_next_window_focus()
                self._window_restore_key = restore_key
        imgui.set_next_window_pos(rect[:2], imgui.Cond.ALWAYS)
        imgui.set_next_window_size(rect[2:], imgui.Cond.ALWAYS)
        scope = push_shell_window(window_bg=(0, 0, 0, 0), include_table_layout=False)
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, get_theme().spacing.card_padding)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (12 * unit, 12 * unit))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (10 * unit, 8 * unit))
        imgui.push_style_var(imgui.StyleVar.ALPHA, max(.01, opacity) * imgui.get_style().alpha)
        imgui.push_style_color(imgui.Col.TEXT, _BODY_TEXT)
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
                 | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_SAVED_SETTINGS
                 | imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLLBAR
                 | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        if dragging:
            flags |= imgui.WindowFlags.NO_FOCUS_ON_APPEARING
        try:
            shown = imgui.begin(_POPUP, False, flags)[0]
            try:
                if not shown:
                    return
                self.popup_rect = (*imgui.get_window_pos(), *imgui.get_window_size())
                x, y, width, height = self.popup_rect
                draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + width, y + height), unit=unit)
                overlays = getattr(self.app, "overlay_manager", None)
                if overlays is not None:
                    overlays.register_current_window(level=OverlayLevel.PICKER, owner=_OWNER + "popup")
                self._register_drop("surface", (x, y), (x + width, y + height))
                if not opening and not dragging and not own_menu and imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
                    point = tuple(imgui.get_mouse_pos())
                    if not any(r and r[0] <= point[0] < r[0] + r[2] and r[1] <= point[1] < r[1] + r[3]
                               for r in (self.popup_rect, self.entry_rect, self.portal_rect)):
                        self._dismiss()
                        return
                if self._header():
                    return
                if self._page in {"browse", "link"}:
                    self._filters()
                footer = 38 * unit if service.message else 0
                unlink = 48 * unit if self._page == "link" and self._link_had_portal else 0
                body_height = max(1, imgui.get_content_region_avail()[1] - footer - unlink)
                body_flags = imgui.WindowFlags.NO_BACKGROUND
                if self._page == "browse":
                    # This child only allocates the canvas/inspector columns.
                    # Their own children own scrolling; a second scrollbar here
                    # would change the width budget again on following frames.
                    body_flags |= imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
                elif self._page == "details":
                    body_flags |= imgui.WindowFlags.ALWAYS_VERTICAL_SCROLLBAR
                shown = imgui.begin_child("##SpaceMapBody", (0, body_height), 0, body_flags)
                try:
                    if self._reset_scroll:
                        imgui.set_scroll_y(0)
                        self._reset_scroll = False
                    if shown:
                        if self._page == "create":
                            self._draw_create()
                        elif self._page == "manage":
                            self._draw_manage()
                        elif self._page == "groups":
                            self._draw_groups()
                        elif self._page == "details":
                            card = next((item for item in service.cards if item.id == self._manage_id), None)
                            if card is not None:
                                self._draw_details(card)
                            else:
                                self._page = "browse"
                        elif self._page == "browse":
                            self._draw_browser()
                        else:
                            self._draw_cards()
                finally:
                    imgui.end_child()
                if unlink:
                    if self._button("link:remove", _T("Remove link"), icon="context_menu/delete",
                                    size=(0, 38 * unit), enabled=not service.pending):
                        if service.request_unbind(board_id=self._link_board_id):
                            self._dismiss()
                if footer:
                    lo = tuple(imgui.get_cursor_screen_pos())
                    width = max(1, imgui.get_content_region_avail()[0])
                    imgui.invisible_button("##SpaceMapStatus", (width, 28 * unit))
                    color = self._visuals["warning"] if service.message_level == "error" else self._visuals["muted"]
                    scene_label(imgui.get_window_draw_list(), lo, (lo[0] + width, lo[1] + 28 * unit),
                                _T(service.message), unit=unit, size=16, color=color)
                    draw_item_tooltip(self.app, _T(service.message), hover_key="spaces:status", hover_delay_ms=350)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_color()
            imgui.pop_style_var(4)
            scope.pop()

    def _header(self) -> bool:
        unit = self._unit
        titles = {"browse": "Creative spaces", "link": "Link board to space", "create": "New space",
                  "manage": "Space settings", "groups": "Space groups", "details": "Space details"}
        browsing = self._page == "browse"
        actions = []
        if self._page not in {"browse", "link"}:
            actions.append(PanelHeaderAction("back", material_icon("back"), "Back to map"))
        if browsing:
            actions.append(PanelHeaderAction("more", material_icon("more"), "Map tools"))
        if self._page in {"browse", "link"}:
            actions.append(PanelHeaderAction("new", material_icon("new"), "New space", enabled=not self.app.spaces.pending))
        if self._page == "details":
            actions.append(PanelHeaderAction("settings", material_icon("settings"), "Space settings"))
        result = draw_panel_header(self.app.font_manager, self._header_state, "SpaceMapHeader",
                                   titles[self._page], material_icon("graph"), unit=1.0, actions=tuple(actions),
                                   title_font_size=24.0, icon_scale=.68,
                                   icon_tint=(*self._visuals["muted"][:3], .72))
        for key, rect in {"close": result.close_rect, **result.action_rects}.items():
            x, y, w, h = rect
            self.control_rects["popup:" + key] = ((x, y), (x + w, y + h))
        if result.action == "back":
            self._page = "link" if self._link_board_id else "browse"
            self._reset_scroll = True
        elif result.action == "more":
            imgui.open_popup("##SpaceMapTools")
        elif result.action == "new":
            if browsing:
                self._link_board_id = ""
            self._name, self._focus_name, self._page = _T("New space"), True, "create"
            self._reset_scroll = True
        elif result.action == "settings":
            card = next((item for item in self.app.spaces.cards if item.id == self._manage_id), None)
            if card is not None:
                self._name, self._page = card.name, "manage"
                self._reset_scroll = True
        if result.closed:
            self._dismiss()
            return True
        if browsing:
            self._map_tools()
            width = max(1., imgui.get_content_region_avail()[0])
            tab_width = max(1., min(200 * unit, (width - 8 * unit) * .5))
            for index, (view, action, label) in enumerate((("graph", "graph", "Relationship map"),
                                                         ("cards", "cards", "Space cards"))):
                if index:
                    imgui.same_line(spacing=8 * unit)
                if self._button("view:" + view, _T(label), action=action,
                                size=(tab_width, max(30.0, imgui.get_frame_height())),
                                selected=self._view == view, tip=_T(label)):
                    self._view = view
        return False

    def _map_tools(self) -> None:
        if not imgui.begin_popup("##SpaceMapTools"):
            return
        try:
            width = 248 * self._unit
            if self._button("view:arrange", _T("Auto-arrange"), action="arrange", size=(width, 40 * self._unit),
                            enabled=not self.app.spaces.pending):
                if self.app.spaces.request_arrange():
                    self._fit_requested = True
                imgui.close_current_popup()
            if self._button("groups:open", _T("Space groups"), action="groups", size=(width, 40 * self._unit)):
                self._page, self._reset_scroll = "groups", True
                imgui.close_current_popup()
            if self._button("view:all", _T("Clear filters"), action="clear_filters", size=(width, 40 * self._unit)):
                self._search = self._group_filter = self._type_filter = self._relation_filter = ""
                self._fit_requested = True
                imgui.close_current_popup()
        finally:
            imgui.end_popup()

    def _draw_cards(self):
        unit, service = self._unit, self.app.spaces
        link_mode = self._page == "link"
        if link_mode:
            x, y = imgui.get_cursor_screen_pos()
            width = imgui.get_content_region_avail()[0]
            scene_label(imgui.get_window_draw_list(), (x, y), (x + width, y + 30 * unit),
                        self._link_board_name, unit=unit, size=18, color=self._visuals["muted"])
            imgui.dummy((1, 36 * unit))
        columns, width, height, gap = space_card_grid(imgui.get_content_region_avail()[0], unit=unit)
        origin = tuple(imgui.get_cursor_screen_pos())
        cards = self._visible_cards()
        dl = imgui.get_window_draw_list()
        clip_min, clip_max = dl.get_clip_rect_min(), dl.get_clip_rect_max()
        for index, card in enumerate(cards):
            x = origin[0] + (index % columns) * (width + gap)
            y = origin[1] + (index // columns) * (height + gap)
            if y + height < clip_min[1] or y > clip_max[1]:
                continue
            self._draw_card(card, (x, y, width, height), link_mode)
        rows = (len(cards) + columns - 1) // columns
        imgui.set_cursor_screen_pos((origin[0], origin[1] + rows * (height + gap)))
        imgui.dummy((1, 1))

    def _draw_card(self, card: SpaceCard, rect: tuple[float, float, float, float], link_mode: bool) -> None:
        unit, service = self._unit, self.app.spaces
        x, y, width, height = rect
        enabled = not service.pending and (not card.current or not link_mode)
        imgui.set_cursor_screen_pos((x, y))
        imgui.begin_disabled(not enabled)
        try:
            clicked = imgui.invisible_button("##SpaceCard:" + card.id, (width, height))
            if not imgui.is_item_visible():
                return
            self._record("card:" + card.id)
            hovered = imgui.is_item_hovered()
            if hovered and enabled:
                SoundManager.get_instance().play_ui_sound("button", "hover", item_id=imgui.get_item_id())
            if clicked and enabled:
                SoundManager.get_instance().play_ui_sound("button", "click", sound_key="switch")
            dragging = asset_drag_active(self.app)
            dropping = self._accepts_drop(card) and mouse_hovering_rect(
                (x, y), (x + width, y + height), allow_when_blocked_by_active_item=True)
            dl = imgui.get_window_draw_list()
            self._card_surface(dl, rect, selected=card.id == self._selected_id, hovered=hovered, dropping=dropping)
            cover_height = height - 68 * unit
            self._draw_cover(dl, card.cover, (x + 8 * unit, y + 8 * unit, width - 16 * unit, cover_height - 8 * unit))
            if card.current:
                self._badge(dl, _T("Current"), (x + 14 * unit, y + 14 * unit, 70 * unit, 26 * unit))
            task_rect = (x + width - 88 * unit, y + 14 * unit, 74 * unit, 26 * unit)
            if card.task_count:
                self._badge(dl, str(card.task_count) + " · " + _T("tasks"), task_rect, blue=True)
                self.control_rects["card:tasks:" + card.id] = (task_rect[:2], (task_rect[0] + task_rect[2], task_rect[1] + task_rect[3]))
                self._task_status_tip(card, task_rect)
            scene_label(dl, (x + 14 * unit, y + cover_height + 2 * unit), (x + width - 14 * unit, y + cover_height + 34 * unit),
                        card.name, unit=unit, size=18, color=(1, 1, 1, 1))
            if dropping:
                self._badge(dl, _T("Release to copy"), (x + 12 * unit, y + height - 32 * unit, width - 24 * unit, 26 * unit), blue=True)
            else:
                self._resource_summary(card, (x + 14 * unit, y + height - 31 * unit, width - 28 * unit, 24 * unit))
            if not link_mode and hovered and not dragging:
                self._preview(card, self.control_rects["card:" + card.id])
            self._register_drop(card.id, (x, y), (x + width, y + height), card)
            if clicked and enabled and not dragging:
                if link_mode:
                    if service.request_bind(card.id, board_id=self._link_board_id):
                        self._dismiss()
                else:
                    self._selected_id = card.id
                    if card.task_count and mouse_hovering_rect(task_rect[:2], (task_rect[0] + task_rect[2], task_rect[1] + task_rect[3])):
                        self._detail_tab = "tasks"
            if not link_mode and hovered and not dragging and imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT):
                if service.request_enter(card.id):
                    self._dismiss()
        finally:
            imgui.end_disabled()

    def _resource_summary(self, card: SpaceCard, rect: tuple[float, float, float, float]) -> None:
        x, y, width, height = rect
        unit, dl = self._unit, imgui.get_window_draw_list()
        entries = [(kind, count) for kind, count in card.media_counts if count and kind in {"image", "video", "model"}]
        if not entries:
            scene_label(dl, (x, y), (x + width, y + height), str(card.object_count) + " " + _T("objects"),
                        unit=unit, size=14, color=(170 / 255, 176 / 255, 176 / 255, 1))
            return
        stride = min(72 * unit, width / len(entries))
        for index, (kind, count) in enumerate(entries):
            left = x + index * stride
            draw_scene_icon(dl, (left, y), (left + 22 * unit, y + height), material_icon(kind),
                            (20 * unit, 20 * unit), (.68, .73, .76, 1))
            scene_label(dl, (left + 26 * unit, y), (left + stride - 3 * unit, y + height), str(count),
                        unit=unit, size=14, color=(170 / 255, 176 / 255, 176 / 255, 1))

    def _visible_cards(self):
        cards = self.app.spaces.cards
        values = self._search, self._group_filter, self._type_filter
        if cards is not self._filter_snapshot or values != self._filter_values:
            self._filter_snapshot, self._filter_values = cards, values
            self._filtered_cards = filter_space_cards(cards, *values)
        return self._filtered_cards

    def _combo(self, key: str, value: str, options: list[tuple[str, str]], width: float = 0) -> str:
        keys, labels = zip(*options)
        index = keys.index(value) if value in keys else 0
        changed, selected = map_combo("##SpaceMap:" + key, index, list(labels), width=width, unit=self._unit)
        self._record(key)
        trigger = map_combo_rect("##SpaceMap:" + key)
        if trigger is not None:
            self.control_rects[key] = trigger
        return keys[selected] if changed else keys[index]

    def _filters(self) -> None:
        unit = self._unit
        width = max(1, imgui.get_content_region_avail()[0])
        groups = [("", _T("All groups")), ("__ungrouped__", _T("Ungrouped"))]
        groups.extend((group.id, group.name) for group in self.app.spaces.groups)
        previous = self._group_filter, self._type_filter
        kinds = [("", _T("All asset types")), ("image", _T("Images")), ("video", _T("Videos")),
                 ("model", _T("Models")), ("camera", _T("Cameras"))]
        relations = [("", _T("All connections")), ("portal", _T("Board entry points")),
                     ("transfer", _T("Asset transfers")), ("workflow", _T("Workflow links"))]
        show_relations = self._page == "browse" and self._view == "graph"
        for row in space_filter_rows(width, relations=show_relations, unit=unit):
            for index, (key, item_width) in enumerate(row):
                if index:
                    imgui.same_line(spacing=10 * unit)
                if key == "search":
                    changed, value = self._input("search", self._search, _T("Search spaces"), item_width)
                    if changed:
                        self._search, self._fit_requested = value, True
                elif key == "group":
                    self._group_filter = self._combo("filter:group", self._group_filter, groups, item_width)
                elif key == "type":
                    self._type_filter = self._combo("filter:type", self._type_filter, kinds, item_width)
                else:
                    self._relation_filter = self._combo("filter:relations", self._relation_filter, relations, item_width)
        if previous != (self._group_filter, self._type_filter):
            self._fit_requested = self._reset_scroll = True
        active = []
        if self._search:
            active.append(("query", self._search))
        if self._group_filter:
            active.append(("group", dict(groups).get(self._group_filter, _T("Ungrouped"))))
        if self._type_filter:
            active.append(("type", dict(kinds)[self._type_filter]))
        if show_relations and self._relation_filter:
            active.append(("relations", dict(relations)[self._relation_filter]))
        if active:
            chip_width = max(1, min(210 * unit, (width - (len(active) - 1) * 8 * unit) / len(active)))
            for index, (kind, label) in enumerate(active):
                if index:
                    imgui.same_line(spacing=8 * unit)
                if self._button("filter:clear:" + kind, label, action="close", size=(chip_width, 34 * unit),
                                selected=True, tip=_T("Clear filters") + ": " + label):
                    if kind == "query":
                        self._search = ""
                    elif kind == "group":
                        self._group_filter = ""
                    elif kind == "type":
                        self._type_filter = ""
                    else:
                        self._relation_filter = ""
                    self._fit_requested = self._reset_scroll = True

    def _draw_browser(self) -> None:
        unit = self._unit
        width, height = imgui.get_content_region_avail()
        card = next((item for item in self.app.spaces.cards if item.id == self._selected_id), None)
        # Reserve the inspector before selecting, so double-click targets remain still.
        canvas_width, canvas_height, details_width = space_browser_geometry(width, height, card is not None, unit=unit)
        shown = imgui.begin_child("##SpaceMapCanvas", (canvas_width, canvas_height), 0,
                                  imgui.WindowFlags.NO_BACKGROUND | (imgui.WindowFlags.NO_SCROLLBAR |
                                  imgui.WindowFlags.NO_SCROLL_WITH_MOUSE if self._view == "graph" else 0))
        try:
            if shown:
                if not self._visible_cards():
                    imgui.text_wrapped(_T("No matching spaces"))
                elif self._view == "graph":
                    self._draw_graph()
                else:
                    self._draw_cards()
        finally:
            imgui.end_child()
        if details_width:
            imgui.same_line(spacing=12 * unit)
            lo = tuple(imgui.get_cursor_screen_pos())
            self._card_surface(imgui.get_window_draw_list(), (*lo, details_width, height))
            imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (12 * unit, 12 * unit))
            shown = imgui.begin_child("##SpaceMapDetails", (details_width, height), imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                                      imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.ALWAYS_VERTICAL_SCROLLBAR)
            try:
                if shown:
                    if card is not None:
                        self._draw_details(card)
                    else:
                        imgui.text_wrapped(_T("Select a space to inspect its connections and tasks"))
            finally:
                imgui.end_child()
                imgui.pop_style_var()
        elif card is not None:
            if self._button("selection:details", card.name, action="more", size=(width, 40 * unit), tip=_T("Space details")):
                self._manage_id, self._page, self._reset_scroll = card.id, "details", True

    def _canvas_tools(self, origin: tuple[float, float], size: tuple[float, float]) -> None:
        unit = self._unit
        x, y = origin
        height, gap = 40 * unit, 6 * unit
        width = size[0]
        right = x + width
        if size[1] < 70 * unit:
            return
        tools = (("view:current", "locate", "Current space"), ("view:fit", "fit", "Fit map"),
                 ("view:zoom_out", "zoom_out", "Zoom out"), ("view:zoom_in", "zoom_in", "Zoom in"))
        if width < 208 * unit:
            tools = tools[:2]
        toolbar_y = y + size[1] - height - 8 * unit
        start_x = max(x + 8 * unit, right - len(tools) * (height + gap) - 2 * unit)
        for index, (key, action, label) in enumerate(tools):
            imgui.set_cursor_screen_pos((start_x + index * (height + gap), toolbar_y))
            if self._button(key, action=action, size=(height, height), tip=_T(label)):
                if key == "view:current":
                    self._search = self._group_filter = self._type_filter = ""
                    self._selected_id, self._focus_current = self.app.spaces.current_id, True
                elif key == "view:fit":
                    self._fit_requested = True
                else:
                    _header, footer = space_canvas_bands(size[1], unit=unit)
                    pointer = (x + size[0] * .5, y + max(1, size[1] - footer) * .5)
                    self._zoom, self._pan = zoom_at(self._zoom, self._pan, origin, pointer,
                                                    1 if action == "zoom_in" else -1, unit)

    def _draw_graph(self) -> None:
        unit = self._unit
        full_origin = tuple(imgui.get_cursor_screen_pos())
        full_size = tuple(imgui.get_content_region_avail())
        header, footer = space_canvas_bands(full_size[1], unit=unit)
        origin = (full_origin[0], full_origin[1] + header)
        size = (full_size[0], max(1, full_size[1] - header - footer))
        end = (origin[0] + size[0], origin[1] + size[1])
        cards = self._visible_cards()
        if cards is not self._graph_snapshot:
            self._graph_snapshot = cards
            self._graph_positions = graph_positions(cards)
        positions = self._graph_positions
        if self._node_drag_id in positions and self._node_drag_position is not None:
            positions = dict(positions)
            positions[self._node_drag_id] = self._node_drag_position
        extent = (size, unit)
        if extent != self._graph_extent and not asset_drag_active(self.app) and not self._node_drag_id:
            self._graph_extent = extent
            visible = any((rect[0] < origin[0] + size[0] and rect[0] + rect[2] > origin[0]
                           and rect[1] < origin[1] + size[1] and rect[1] + rect[3] > origin[1])
                          for rect in (screen_rect(point, origin, self._pan, self._zoom, unit)
                                       for point in positions.values()))
            if not visible:
                self._fit_requested = True
        if self._fit_requested:
            self._zoom, self._pan = fit_graph(positions, size, unit)
            self._fit_requested = False
        if self._focus_current:
            current = positions.get(self.app.spaces.current_id)
            if current is not None:
                rect = screen_rect(current, (0, 0), (0, 0), self._zoom, unit)
                self._pan = (size[0] * .5 - rect[0] - rect[2] * .5, size[1] * .5 - rect[1] - rect[3] * .5)
            self._focus_current = False
        io, pointer = imgui.get_io(), tuple(imgui.get_mouse_pos())
        hover = mouse_hovering_rect(origin, end)
        dragging_assets = asset_drag_active(self.app)
        if hover and not dragging_assets and io.mouse_wheel:
            self._zoom, self._pan = zoom_at(self._zoom, self._pan, origin, pointer, io.mouse_wheel, unit)
        if hover and not dragging_assets and imgui.is_mouse_clicked(imgui.MouseButton.MIDDLE):
            self._panning = True
        if self._panning and imgui.is_mouse_down(imgui.MouseButton.MIDDLE):
            dx, dy = io.mouse_delta
            self._pan = self._pan[0] + dx, self._pan[1] + dy
        else:
            self._panning = False
        rects = {card.id: screen_rect(positions[card.id], origin, self._pan, self._zoom, unit) for card in cards}
        dl = imgui.get_window_draw_list()
        imgui.push_clip_rect(origin, end, True)
        try:
            # A sparse dot grid remains quiet while communicating canvas pan/zoom.
            step = max(20 * unit, 40 * unit * self._zoom)
            grid = imgui.get_color_u32((*self._visuals["muted"][:3], .16))
            start_x = origin[0] + self._pan[0] % step
            start_y = origin[1] + self._pan[1] % step
            for column in range(int(size[0] / step) + 1):
                for row in range(int(size[1] / step) + 1):
                    dl.add_circle_filled((start_x + column * step, start_y + row * step), unit, grid)
            relations = self.app.spaces.relations
            if relations is not self._relations_snapshot:
                self._relations_snapshot = relations
                pairs = {}
                for relation in relations:
                    pairs.setdefault(tuple(sorted((relation.source_id, relation.target_id))), []).append(relation.id)
                self._relation_lanes = {key: index - (len(keys) - 1) * .5
                                        for keys in pairs.values() for index, key in enumerate(sorted(keys))}
            for relation in relations:
                if self._relation_filter and relation.kind != self._relation_filter:
                    continue
                if relation.source_id not in rects or relation.target_id not in rects:
                    continue
                start, finish = relation_segment(rects[relation.source_id], rects[relation.target_id])
                lane = self._relation_lanes.get(relation.id, 0) * min(14 * unit, 14 * unit * self._zoom)
                start, finish = (start[0], start[1] + lane), (finish[0], finish[1] + lane)
                color = _BLUE if relation.kind == "workflow" else self._visuals["warning" if relation.kind == "transfer" else "muted"]
                selected = relation.id == self._selected_relation
                dl.add_line(start, finish, imgui.get_color_u32(color), (3 if selected else 1.5) * unit)
                dx, dy = finish[0] - start[0], finish[1] - start[1]
                length = max(.001, (dx * dx + dy * dy) ** .5)
                dx, dy = dx / length, dy / length
                for side in (-1, 1):
                    wing = (finish[0] - 8 * unit * dx + side * 5 * unit * dy,
                            finish[1] - 8 * unit * dy - side * 5 * unit * dx)
                    dl.add_line(finish, wing, imgui.get_color_u32(color), 1.5 * unit)
                if hover and not dragging_assets and point_segment_distance(pointer, start, finish) <= 6 * unit:
                    draw_text_tooltip(self.app, relation.label or _T("Asset transfers" if relation.kind == "transfer" else "Board entrance"),
                                      anchor=(pointer, (pointer[0] + 1, pointer[1] + 1)), auto_width=True,
                                      hover_key="spaces:relation:" + relation.id, hover_delay_ms=250)
                    if imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
                        self._selected_relation = relation.id
                        self._selected_id = relation.source_id
            for card in cards:
                rect = rects[card.id]
                if rect[0] + rect[2] < origin[0] or rect[1] + rect[3] < origin[1] or rect[0] > end[0] or rect[1] > end[1]:
                    continue
                self._draw_graph_node(card, rect, positions[card.id], clip=(origin, end))
        finally:
            imgui.pop_clip_rect()
        if self._node_drag_id and imgui.is_mouse_released(imgui.MouseButton.LEFT):
            if self._node_moved and self._node_drag_position is not None:
                self.app.spaces.request_position(self._node_drag_id, self._node_drag_position)
            self._node_drag_id, self._node_drag_position, self._node_moved = "", None, False
        self._canvas_tools(full_origin, full_size)
        imgui.set_cursor_screen_pos(full_origin)
        imgui.dummy((max(1, full_size[0]), max(1, full_size[1])))
        imgui.set_scroll_x(0)
        imgui.set_scroll_y(0)

    def _draw_graph_node(self, card: SpaceCard, rect: tuple[float, float, float, float],
                         world_position: tuple[float, float], *,
                         clip: tuple[tuple[float, float], tuple[float, float]]) -> None:
        unit = self._unit
        x, y, width, height = rect
        imgui.set_cursor_screen_pos((x, y))
        clicked = imgui.invisible_button("##SpaceNode:" + card.id, (width, height))
        self._record("card:" + card.id)
        lo = (max(x, clip[0][0]), max(y, clip[0][1]))
        hi = (min(x + width, clip[1][0]), min(y + height, clip[1][1]))
        self.control_rects["card:" + card.id] = (lo, hi)
        hovered = imgui.is_item_hovered()
        if hovered:
            SoundManager.get_instance().play_ui_sound("button", "hover", item_id=imgui.get_item_id())
        if clicked:
            SoundManager.get_instance().play_ui_sound("button", "click", sound_key="switch")
        dragging = asset_drag_active(self.app)
        task_rect = (x + width - 46 * unit, y + 7 * unit, 38 * unit, 24 * unit)
        if not dragging:
            if imgui.is_item_clicked(imgui.MouseButton.LEFT):
                self._node_drag_id, self._node_drag_position = card.id, world_position
                self._node_moved = False
            if self._node_drag_id == card.id and imgui.is_item_active() and imgui.is_mouse_dragging(imgui.MouseButton.LEFT):
                dx, dy = imgui.get_io().mouse_delta
                self._node_drag_position = (self._node_drag_position[0] + dx / (unit * self._zoom),
                                            self._node_drag_position[1] + dy / (unit * self._zoom))
                self._node_moved = True
            if clicked and not self._node_moved:
                self._selected_id = card.id
                if card.task_count and self._zoom >= .7 and mouse_hovering_rect(task_rect[:2], (task_rect[0] + task_rect[2], task_rect[1] + task_rect[3])):
                    self._detail_tab = "tasks"
            if hovered and imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT):
                if self.app.spaces.request_enter(card.id):
                    self._dismiss()
        self._register_drop(card.id, lo, hi, card)
        dl = imgui.get_window_draw_list()
        dropping = self._accepts_drop(card) and mouse_hovering_rect(lo, hi, allow_when_blocked_by_active_item=True)
        self._card_surface(dl, rect, selected=card.id == self._selected_id, hovered=hovered, dropping=dropping)
        inset = min(7 * unit, width * .05)
        metadata_height = 22 * unit if self._zoom >= .85 else 0
        title_height = min(32 * unit, height * .35)
        cover_height = max(1, height - title_height - metadata_height - inset)
        self._draw_cover(dl, card.cover, (x + inset, y + inset, width - 2 * inset, cover_height))
        scene_label(dl, (x + inset, y + height - title_height - metadata_height),
                    (x + width - inset, y + height - metadata_height), card.name,
                    unit=unit, size=max(16, min(18, 18 * self._zoom)), color=(1, 1, 1, 1))
        if metadata_height:
            self._resource_summary(card, (x + inset, y + height - metadata_height - 2 * unit,
                                         width - 2 * inset, metadata_height))
        if self._zoom >= .7:
            if card.current:
                self._badge(dl, _T("Current"), (x + 8 * unit, y + 7 * unit, 64 * unit, 24 * unit))
            if card.task_count:
                self._badge(dl, str(card.task_count), task_rect, blue=True)
                self.control_rects["card:tasks:" + card.id] = (task_rect[:2], (task_rect[0] + task_rect[2], task_rect[1] + task_rect[3]))
                self._task_status_tip(card, task_rect)
        if dropping:
            self._badge(dl, _T("Release to copy"), (x + inset, y + height - title_height - metadata_height,
                                                   width - 2 * inset, title_height + metadata_height), blue=True)
        if hovered and not dragging and not self._node_moved:
            self._preview(card, self.control_rects["card:" + card.id])

    def _task_status_tip(self, card: SpaceCard, rect: tuple[float, float, float, float]) -> None:
        x, y, width, height = rect
        lo, hi = (x, y), (x + width, y + height)
        if not asset_drag_active(self.app) and mouse_hovering_rect(lo, hi):
            draw_text_tooltip(self.app, self._task_badge(card), anchor=(lo, hi), auto_width=True,
                              hover_key="spaces:tasks:" + card.id, hover_delay_ms=250)

    def _task_badge(self, card: SpaceCard) -> str:
        tasks = getattr(self.app.spaces, "tasks", ())
        if tasks is not self._task_snapshot:
            self._task_snapshot = tasks
            grouped = {}
            for task in tasks:
                grouped.setdefault(task.scene_id, []).append(task.status)
            self._task_badges = {}
            for key, states in grouped.items():
                active = sum(state in {"pending", "preparing", "running", "processing", "submitted"} for state in states)
                attention = sum(state in {"failed", "error", "approval", "waiting_for_user", "incomplete"} for state in states)
                self._task_badges[key] = ((active, task_status.WORKING) if active
                                         else (attention, task_status.NEEDS_ATTENTION) if attention
                                         else (len(states), "tasks"))
        count, label = self._task_badges.get(card.id, (getattr(card, "task_count", 0), "tasks"))
        return str(count) + " · " + task_state_text(label)

    def _draw_details(self, card: SpaceCard, *, include_settings: bool = True) -> None:
        unit, service = self._unit, self.app.spaces
        width = max(1, imgui.get_content_region_avail()[0])
        if include_settings:
            x, y = imgui.get_cursor_screen_pos()
            cover_height = min(142 * unit, width * .52)
            self._draw_cover(imgui.get_window_draw_list(), card.cover, (x, y, width, cover_height))
            if card.current:
                self._badge(imgui.get_window_draw_list(), _T("Current"), (x + 8 * unit, y + 8 * unit, 70 * unit, 26 * unit))
            imgui.dummy((width, cover_height))
            x, y = imgui.get_cursor_screen_pos()
            # The full detail window owns settings in its header. The embedded
            # browser inspector keeps its one local settings entry here.
            settings_in_header = self._page == "details"
            show_more = not settings_in_header or card.current
            title_width = max(1, width - 48 * unit) if show_more else width
            scene_label(imgui.get_window_draw_list(), (x, y), (x + title_width, y + 40 * unit),
                        card.name, unit=unit, size=18, color=(1, 1, 1, 1))
            if show_more:
                imgui.set_cursor_screen_pos((x + width - 40 * unit, y))
                if draw_header_action_button("##SpaceDetailsMore", material_icon("more" if settings_in_header else "settings"),
                                             40 * unit, tooltip="Map tools" if settings_in_header else "Space settings",
                                             state=self._header_state):
                    imgui.open_popup("##SpaceDetailsMore")
                self._record("details:more")
                if imgui.begin_popup("##SpaceDetailsMore"):
                    try:
                        if not settings_in_header and self._button("details:settings", _T("Space settings"), action="settings", size=(220 * unit, 40 * unit)):
                            self._manage_id, self._name, self._page = card.id, card.name, "manage"
                            self._reset_scroll = True
                            imgui.close_current_popup()
                        if card.current and self._button("cover:capture", _T("Capture space cover"), action="capture",
                                                          size=(220 * unit, 40 * unit), enabled=not service.pending):
                            service.request_capture_cover()
                            imgui.close_current_popup()
                    finally:
                        imgui.end_popup()
            imgui.set_cursor_screen_pos((x, y + 48 * unit))
            if self._button("details:enter", _T("Current space") if card.current else _T("Enter space"), action="enter",
                            size=(width, 40 * unit), primary=not card.current,
                            enabled=not card.current and not service.pending):
                if service.request_enter(card.id):
                    self._dismiss()
        tab_width = max(1, (width - 12 * unit) / 3)
        for index, (tab, label, action) in enumerate((("resources", "Resources", "image"),
                                                    ("relations", "Connections", "link"), ("tasks", "Tasks", "tasks"))):
            if index:
                imgui.same_line(spacing=6 * unit)
            if self._button("details:tab:" + tab, _T(label), action=action if width >= 470 * unit else "",
                            size=(tab_width, 40 * unit), selected=self._detail_tab == tab, tip=_T(label)):
                self._detail_tab = tab
        if self._detail_tab == "relations":
            self._draw_relations(card)
        elif self._detail_tab == "tasks":
            self._draw_tasks(card)
        else:
            groups = [("", _T("Ungrouped"))]
            groups.extend((group.id, group.name) for group in service.groups)
            chosen = self._combo("assign:group", card.group_id, groups)
            if chosen != card.group_id and not service.pending:
                service.request_assign_group(card.id, chosen)
            counts = dict(card.media_counts)
            names = (("image", "Images"), ("video", "Videos"), ("model", "Models"), ("camera", "Cameras"))
            for kind, label in names:
                count = counts.get(kind, 0)
                x, y = imgui.get_cursor_screen_pos()
                self._card_surface(imgui.get_window_draw_list(), (x, y, width, 42 * unit))
                action = kind if kind != "camera" else "capture"
                draw_scene_icon(imgui.get_window_draw_list(), (x + 8 * unit, y), (x + 36 * unit, y + 42 * unit),
                                material_icon(action), (24 * unit, 24 * unit), (.74, .8, .83, 1))
                scene_label(imgui.get_window_draw_list(), (x + 44 * unit, y), (x + width - 48 * unit, y + 42 * unit),
                            _T(label), unit=unit, size=18, color=(170 / 255, 176 / 255, 176 / 255, 1))
                scene_label(imgui.get_window_draw_list(), (x + width - 42 * unit, y), (x + width - 10 * unit, y + 42 * unit),
                            str(count), unit=unit, size=18, color=(1, 1, 1, 1), align=(1, .5))
                imgui.dummy((width, 42 * unit))

    def _draw_relations(self, card: SpaceCard) -> None:
        unit, service = self._unit, self.app.spaces
        targets = [("", _T("Choose destination"))]
        targets.extend((item.id, item.name) for item in service.cards if item.id != card.id)
        self._relation_target = self._combo("relation:target", self._relation_target, targets)
        _, self._relation_name = self._input("relation:name", self._relation_name, _T("Connection name"))
        if self._button("relation:add", _T("Connect spaces"), action="add_link", size=(0, 40 * unit),
                        enabled=bool(self._relation_target) and bool(self._relation_name.strip()) and not service.pending):
            if service.request_relation(card.id, self._relation_target, self._relation_name.strip()):
                self._relation_name = ""
        names = {item.id: item.name for item in service.cards}
        if not any(card.id in {item.source_id, item.target_id} for item in service.relations):
            imgui.text_wrapped(_T("No connections yet"))
        for relation in service.relations:
            if card.id not in {relation.source_id, relation.target_id}:
                continue
            outgoing = relation.source_id == card.id
            other = relation.target_id if outgoing else relation.source_id
            label = relation.label or _T("Asset transfers" if relation.kind == "transfer" else "Board entrance")
            if relation.count > 1:
                label += " × " + str(relation.count)
            self._info_row("relation:row:" + relation.id, label,
                           ("→ " if outgoing else "← ") + names.get(other, _T("Unavailable space")), "link")
            if relation.kind == "workflow":
                if self._rename_relation_id == relation.id:
                    _, self._rename_relation_label = self._input("relation:rename:name:" + relation.id, self._rename_relation_label, _T("Connection name"))
                    if self._button("relation:rename:save:" + relation.id, _T("Save connection name"),
                                    size=(0, 34 * unit), enabled=bool(self._rename_relation_label.strip()) and not service.pending):
                        if service.request_rename_relation(relation.id, self._rename_relation_label.strip()):
                            self._rename_relation_id = self._rename_relation_label = ""
                elif self._button("relation:rename:" + relation.id, _T("Rename connection"), icon="context_menu/edit",
                                  size=(0, 32 * unit), enabled=not service.pending):
                    self._rename_relation_id, self._rename_relation_label = relation.id, relation.label
                if self._button("relation:remove:" + relation.id, _T("Remove connection"), icon="context_menu/delete",
                                size=(0, 32 * unit), enabled=not service.pending):
                    service.request_remove_relation(relation.id)

    def _draw_tasks(self, card: SpaceCard) -> None:
        unit, service = self._unit, self.app.spaces
        names = {item.id: item.name for item in service.cards}
        tasks = [task for task in service.tasks if task.scene_id == card.id]
        imgui.text(_T("Space tasks") + " · " + str(len(tasks)))
        if not tasks:
            imgui.text_wrapped(_T("No tasks in this space"))
        for task in tasks:
            self._info_row("task:row:" + task.key, task.title,
                           task_state_text(task_status.activity_state(task.kind, task.status)
                                       or task_status.NEEDS_ATTENTION), "tasks")
            if self._button("task:open:" + task.key, _T("View task"), action="tasks", size=(0, 40 * unit), enabled=True):
                if service.open_task(task) is not False:
                    self._dismiss()
            for index, location in enumerate(task.source_locations):
                source_label = _T("Locate source")
                if len(task.source_locations) > 1:
                    source_label += " · " + names.get(location.get("scene_id"), location.get("scene_name", str(index + 1)))
                if self._button("task:source:" + task.key + ":" + str(index), source_label, icon="navigation/minimap",
                                size=(0, 34 * unit), enabled=not service.pending):
                    if service.request_locate_source(location):
                        self._dismiss()

    def _info_row(self, key: str, title: str, subtitle: str, action: str) -> None:
        unit = self._unit
        width = max(1, imgui.get_content_region_avail()[0])
        x, y = imgui.get_cursor_screen_pos()
        dl = imgui.get_window_draw_list()
        self._card_surface(dl, (x, y, width, 68 * unit))
        draw_scene_icon(dl, (x + 10 * unit, y + 10 * unit), (x + 38 * unit, y + 38 * unit),
                        material_icon(action), (24 * unit, 24 * unit), (.75, .82, .88, 1))
        scene_label(dl, (x + 48 * unit, y + 8 * unit), (x + width - 10 * unit, y + 36 * unit),
                    title, unit=unit, size=18, color=(1, 1, 1, 1))
        scene_label(dl, (x + 12 * unit, y + 37 * unit), (x + width - 10 * unit, y + 61 * unit),
                    subtitle, unit=unit, size=14, color=_BODY_TEXT)
        imgui.invisible_button("##SpaceMap:" + key, (width, 68 * unit))
        draw_item_tooltip(self.app, title, (subtitle,), hover_key="spaces:" + key, hover_delay_ms=350)

    def _draw_groups(self) -> None:
        unit, service = self._unit, self.app.spaces
        _, self._group_name = self._input("group:name", self._group_name, _T("Group name"))
        if self._button("group:save", _T("Rename group") if self._edit_group_id else _T("Create group"),
                        action="edit" if self._edit_group_id else "new", size=(0, 40 * unit),
                        enabled=bool(self._group_name.strip()) and not service.pending):
            accepted = (service.request_group_rename(self._edit_group_id, self._group_name.strip()) if self._edit_group_id
                        else service.request_group_create(self._group_name.strip()))
            if accepted:
                self._edit_group_id = self._group_name = ""
        if self._edit_group_id and self._button("group:cancel", _T("Cancel"), size=(0, 36 * unit)):
            self._edit_group_id = self._group_name = ""
        imgui.separator()
        for group in service.groups:
            imgui.text_wrapped(group.name)
            width = max(1, (imgui.get_content_region_avail()[0] - 10 * unit) * .5)
            if self._button("group:rename:" + group.id, _T("Rename group"), icon="context_menu/edit", size=(width, 38 * unit)):
                self._edit_group_id, self._group_name = group.id, group.name
            imgui.same_line()
            if self._button("group:remove:" + group.id, _T("Remove group"), icon="context_menu/delete", size=(width, 38 * unit),
                            enabled=not service.pending, tip=_T("Spaces remain available after removing their group")):
                service.request_group_remove(group.id)

    def _name_input(self, key: str) -> None:
        if self._focus_name:
            imgui.set_keyboard_focus_here()
            self._focus_name = False
        changed, value = self._input(key, self._name, _T("Space name"))
        if changed:
            self._name = value

    def _draw_create(self):
        unit, service = self._unit, self.app.spaces
        self._name_input("create:name")
        imgui.dummy((1, 8 * unit))
        label = _T("Create and link") if self._link_board_id else _T("Create space")
        if self._button("create:confirm", label, icon="navigation/new", size=(0, 46 * unit),
                        enabled=not service.pending and bool(self._name.strip())):
            if service.request_create(self._name.strip(), board_id=self._link_board_id or None):
                self._dismiss()

    def _draw_manage(self):
        unit, service = self._unit, self.app.spaces
        card = next((item for item in service.cards if item.id == self._manage_id), None)
        if card is None:
            self._page, self._reset_scroll = "browse", True
            return
        x, y = imgui.get_cursor_screen_pos()
        width = max(1, imgui.get_content_region_avail()[0])
        cover_height = min(180 * unit, width * .5)
        self._draw_cover(imgui.get_window_draw_list(), card.cover, (x, y, width, cover_height))
        imgui.dummy((width, cover_height))
        self._name_input("rename:name")
        if self._button("rename:save", _T("Rename space"), icon="context_menu/edit", size=(0, 44 * unit),
                        enabled=not service.pending and bool(self._name.strip()) and self._name.strip() != card.name):
            service.request_rename(card.id, self._name.strip())
        if self._button("cover:set", _T("Set cover"), icon="generation/image", size=(0, 44 * unit),
                        enabled=not service.pending and bool(service.selected_board_id),
                        tip=_T("Use the selected board as this space's cover")):
            service.request_set_cover(card.id, board_id=service.selected_board_id)
        if card.current:
            if self._button("cover:capture", _T("Capture space cover"), icon="media/camera", size=(0, 44 * unit),
                            enabled=not service.pending):
                service.request_capture_cover()
        if self._button("manage:enter", _T("Enter space"), icon="navigation/workflows", size=(0, 44 * unit),
                        enabled=not service.pending and not card.current):
            if service.request_enter(card.id):
                self._dismiss()
        self._draw_details(card, include_settings=False)

    def _draw_object_count(self, dl, count, rect):
        """Keep the card metadata visible without competing with its title or actions."""
        x, y, width, height = rect
        try:
            label = f"{max(0, int(count))} {_T('objects')}"
        except (TypeError, ValueError):
            label = f"0 {_T('objects')}"
        imgui.push_font(imgui.get_font(), 15 * self._unit)
        try:
            draw_chip(dl, (x, y), (x + width, y + height), label, unit=self._unit)
        finally:
            imgui.pop_font()

    def _prune_covers(self, cards):
        """Release obsolete GPU registrations when the service publishes cards."""
        if cards is self._cover_cards:
            return
        self._cover_cards = cards
        live = {}
        for card in cards:
            try:
                if card.cover is not None:
                    live[int(card.cover.as_pointer())] = card.cover
            except (AttributeError, ReferenceError, RuntimeError, TypeError):
                continue
        for key, cached in tuple(self._covers.items()):
            if live.get(key) is cached[0]:
                continue
            if TexturePool.get_tex(cached[2]) is cached[1]:
                TexturePool.pop_tex(cached[2])
            del self._covers[key]

    def _cover_texture(self, image: "Image | None") -> tuple[int, tuple[int, int]] | None:
        if image is None:
            return None
        try:
            key, size = int(image.as_pointer()), tuple(image.size[:2])
            if min(size) <= 0:
                return None
            cached = self._covers.get(key)
            if cached is None or cached[0] is not image or cached[3] != size:
                if cached is not None and TexturePool.get_tex(cached[2]) is cached[1]:
                    TexturePool.pop_tex(cached[2])
                # Packed/file images reopen without resident pixels. Blender's
                # GPU loader materializes them; has_data=False is not failure.
                texture = gpu.texture.from_image(image)
                cached = (image, texture, TexturePool.push_tex(texture), size)
                self._covers[key] = cached
            elif TexturePool.get_tex(cached[2]) is not cached[1]:
                TexturePool.push_tex(cached[1])
            return cached[2], size
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            return None

    def _draw_cover(self, dl: imgui.ImDrawList, image: "Image | None", rect: tuple[float, float, float, float]) -> None:
        x, y, width, height = rect
        if width <= 0 or height <= 0:
            return
        draw_smooth_rect_filled(dl, (x, y), (x + width, y + height),
                                imgui.get_color_u32(self._visuals["raised"]), 9 * self._unit, target="surfaces")
        texture = self._cover_texture(image)
        if texture is None:
            draw_scene_icon(dl, (x, y), (x + width, y + height), material_icon("graph"),
                            (42 * self._unit, 42 * self._unit), self._visuals["muted"])
            return
        texture_id, (image_width, image_height) = texture
        factor = min(width / image_width, height / image_height)
        w, h = image_width * factor, image_height * factor
        lo = (x + (width - w) * .5, y + (height - h) * .5)
        # Blender GPU images use bottom-left UV origin; file thumbnails don't.
        dl.add_image(texture_id, lo, (lo[0] + w, lo[1] + h), (0, 1), (1, 0))

    def _preview(self, card, anchor):
        if not imgui.is_item_hovered():
            return
        self._hover_requested = True
        unit, safe = max(1.0, imgui.get_font_size() / 20.0), self._safe
        width = min(276 * unit, safe.width)
        height = min(256 * unit + 58 * unit, safe.height)

        def draw():
            if self._closed or not prepare_hover_window(self.app, anchor=anchor, overlay_size=(width, height),
                    safe_rect=safe, hover_key="spaces:cover", hovered=True, hover_delay_ms=350,
                    preferred="ABOVE", gap=10 * unit):
                return
            imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
            scope = push_shell_window(include_table_layout=False)
            imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (10 * unit, 10 * unit))
            try:
                with self._content_density(), tooltip_window():
                    x, y = imgui.get_window_pos()
                    dl = imgui.get_window_draw_list()
                    draw_framed_surface(dl, (x, y), (x + width, y + height), unit=unit)
                    self._draw_cover(dl, card.cover, (x + 10 * unit, y + 10 * unit,
                                                     width - 20 * unit, height - 58 * unit))
                    scene_label(dl, (x + 12 * unit, y + height - 40 * unit),
                                (x + width - 12 * unit, y + height - 8 * unit), card.name,
                                unit=unit, size=18, color=self._visuals["text"])
                    imgui.dummy((max(1, width - 20 * unit), max(1, height - 20 * unit)))
            finally:
                imgui.pop_style_var()
                scope.pop()
        request_custom_hover(draw)
