"""Transient asset drop docks; the drag session owns every action and snapshot."""
from __future__ import annotations

from slimgui import imgui

from ..gui.display_scale import ui_unit
from ..gui.app.style_scopes import push_shell_window
from ..gui.asset_drag import get_asset_drag
from ..gui.asset_drop_zones_layout import DropZoneLayout, drop_zone_layout
from ..gui.overlay_manager import OverlayLevel
from ..gui.paint import WidgetState, paint_box
from ..gui.scene_surfaces import draw_framed_surface, draw_scene_icon, scene_label, surface_visuals
from ..gui.widgets import mouse_hovering_rect
from ..gui.window_bounds import get_scene_content_rect
from ...i18n import _T


class AssetDropZones:
    """Publish explicit drop targets without ever executing on click or hover."""

    TARGET_PRIORITY = 35

    def __init__(self, app):
        self.app = app
        self._closed = False
        self._session = None
        self._layout_key = None
        self._layout = DropZoneLayout()
        self.rects = ()
        self.action_rects = {}
        self.hovered_action = None
        # A drag dock is transient. Keep a tiny presentation animation here
        # instead of changing the stable layout solver or the drag state
        # machine. Targets use the same translated rectangles as the visuals.
        self._animation_session = None
        self._animation_started = 0.0
        self._animation_duration = 0.18

    @property
    def preview_avoid_rects(self):
        return self.rects

    def clear(self):
        had_layout = self._session is not None or bool(self.rects)
        self._session = None
        self._layout_key = None
        self._layout = DropZoneLayout()
        self.rects = ()
        self.action_rects = {}
        self.hovered_action = None
        self._animation_session = None
        self._animation_started = 0.0
        overlays = getattr(self.app, "overlay_manager", None)
        if overlays is not None and had_layout:
            for kind in ("quick", "tools"):
                overlays.invalidate_owner("scene:asset-drop-zones:" + kind)

    def close(self):
        self.clear()
        self._closed = True

    def hit_test(self, position):
        x, y = position
        return any(rx <= x < rx + width and ry <= y < ry + height for rx, ry, width, height in self.rects)

    def _over_library(self) -> bool:
        # An open library is already an explicit destination. A transient dock
        # above it would steal hover and prevent its native drop target forming.
        windows = (self.app.settings_panel._history_window,
                   self.app.__dict__.get("_reference_library_window"))
        mx, my = imgui.get_mouse_pos()
        for window in windows:
            if window is not None and window.visible and window.rect is not None:
                x, y, width, height = window.rect
                if x <= mx < x + width and y <= my < y + height:
                    return True
        return False

    def draw(self, session):
        app = self.app
        overlays = getattr(app, "overlay_manager", None)
        if (self._closed or session is None or not session.active or app.is_closed() or app.should_exit()
                or getattr(getattr(app, "space_map", None), "popup_rect", None)
                or getattr(overlays, "native_popup_active", False)
                or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)
                or self._over_library()):
            self.clear()
            return
        # Legacy targets remain callable for saved actions, but a drag presents
        # only one set of destinations. Contextual cards own advanced actions.
        quick, tools = tuple(session.quick_actions[:4]), ()
        safe = get_scene_content_rect(app)
        unit = ui_unit(app.screen_scale)
        role_rect = getattr(getattr(app, "role_command_bar", None), "window_rect", None)
        island_rect = getattr(getattr(app, "activity_island", None), "window_rect", None)
        bounds = (safe.x_min, safe.y_min, safe.x_max, safe.y_max)
        key = (id(session), bounds, unit, tuple(role_rect) if role_rect else None,
               tuple(island_rect) if island_rect else None, len(quick), len(tools))
        if key != self._layout_key:
            self._layout = drop_zone_layout(bounds, len(quick), len(tools), role_rect=role_rect,
                                            island_rect=island_rect, unit=unit)
            self._layout_key = key
        if self._animation_session is not session:
            self._animation_session = session
            self._animation_started = imgui.get_time()
        elapsed = max(0.0, imgui.get_time() - self._animation_started)
        progress = min(1.0, elapsed / self._animation_duration)
        # Ease-out cubic: the dock settles quickly while remaining legible on
        # high-DPI displays. The 12px travel is intentionally subtle and keeps
        # the hit rectangles inside the safe viewport band on the first frame.
        eased = 1.0 - (1.0 - progress) ** 3
        slide = -(1.0 - eased) * 12.0 * unit
        quick_dock = self._translate_dock(self._layout.quick, slide)
        tools_dock = self._translate_dock(self._layout.tools, slide)
        self._session = session
        self.rects = tuple(dock.rect for dock in (quick_dock, tools_dock) if dock is not None)
        self.action_rects = {}
        self.hovered_action = None
        if quick_dock is not None:
            self._draw_dock("quick", _T("Prepare with this asset"), quick_dock, quick, session, unit)
        if tools_dock is not None:
            self._draw_dock("tools", _T("Toolbox"), tools_dock, tools, session, unit)
        if progress < 1.0:
            # The drag loop normally tags the area itself. This explicit tag
            # also keeps the entrance animation smooth when the pointer rests.
            try:
                app._tag_host_redraw()
            except Exception:
                pass

    @staticmethod
    def _translate_dock(dock, dy):
        if dock is None or not dy:
            return dock
        x, y, width, height = dock.rect
        return type(dock)((x, y + dy, width, height), tuple(
            (sx, sy + dy, sw, sh) for sx, sy, sw, sh in dock.slots))

    def _draw_dock(self, kind, title, dock, options, session, unit):
        x, y, width, height = dock.rect
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE
                 | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_MOVE
                 | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_BACKGROUND
                 | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
                 | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_NAV_INPUTS
                 | imgui.WindowFlags.NO_NAV_FOCUS)
        scope = push_shell_window(window_bg=(0, 0, 0, 0), include_table_layout=False)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        try:
            shown = imgui.begin("##AssetDropZones:" + kind, False, flags)[0]
            try:
                if not shown:
                    return
                dl = imgui.get_window_draw_list()
                visuals = surface_visuals()
                lo, hi = (x, y), (x + width, y + height)
                draw_framed_surface(dl, lo, hi, unit=unit)
                overlays = getattr(self.app, "overlay_manager", None)
                if overlays is not None:
                    overlays.register_current_window(level=OverlayLevel.PINNED,
                                                     owner="scene:asset-drop-zones:" + kind)
                controller = get_asset_drag(self.app)
                # The padding and header belong to the dock as well. Releasing
                # there rejects the drop instead of creating a scene object.
                controller.register_target("drop-zone:" + kind + ":surface", lo, hi,
                                           _T("Drop on an action"), lambda _payload: False,
                                           accepts=False, priority=self.TARGET_PRIORITY - 1)
                header_lo, header_hi = (x + 14 * unit, y + 8 * unit), (x + width - 14 * unit, y + 35 * unit)
                summary = str(getattr(session, "summary", "") or "") if kind == "quick" else ""
                title_end = min(header_hi[0], header_lo[0] + 150 * unit) if summary and width >= 330 * unit else header_hi[0]
                # A compact section glyph makes the two transient surfaces
                # immediately distinguishable without adding a second line of
                # explanatory copy.
                header_icon = "generation/image" if kind == "quick" else "tools/align/pack_grid"
                draw_scene_icon(dl, (header_lo[0], header_lo[1]),
                                (header_lo[0] + 20 * unit, header_hi[1]), header_icon,
                                (16 * unit, 16 * unit), visuals["accent"])
                scene_label(dl, (header_lo[0] + 26 * unit, header_lo[1]), (title_end, header_hi[1]), title,
                            unit=unit, size=18, color=visuals["text"])
                if summary and width >= 330 * unit:
                    scene_label(dl, (title_end + 8 * unit, header_lo[1]), header_hi, summary,
                                unit=unit, size=18, color=visuals["muted"], align=(1, .5))
                for option, rect in zip(options, dock.slots):
                    self._draw_slot(option, rect, session, unit, visuals)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()

    def _draw_slot(self, option, rect, session, unit, visuals):
        x, y, width, height = rect
        lo, hi = (x, y), (x + width, y + height)
        enabled = bool(option.enabled and session.accepts(option.id))
        imgui.set_cursor_screen_pos(lo)
        # Native items make slots navigable to ImGui's drag hover logic; their
        # click return is deliberately ignored. Only controller release runs.
        imgui.invisible_button("##AssetDropZone:" + option.id, (width, height))
        hovered = mouse_hovering_rect(lo, hi, allow_when_blocked_by_active_item=True)
        self.action_rects[option.id] = (lo, hi)
        if hovered:
            self.hovered_action = option.id
        dl = imgui.get_window_draw_list()
        paint_box(dl, lo, hi, visuals["tile_box"], WidgetState(hovered=hovered, active=hovered and enabled))
        tint = visuals["accent"] if hovered and enabled else visuals["text"] if enabled else visuals["disabled"]
        if height >= 76 * unit:
            icon_lo, icon_hi = (x, y + 4 * unit), (x + width, y + height - 32 * unit)
            label_lo, label_hi = (x + 8 * unit, y + height - 34 * unit), (x + width - 8 * unit, y + height - 7 * unit)
            if option.icon:
                draw_scene_icon(dl, icon_lo, icon_hi, option.icon, (32 * unit, 32 * unit), tint)
            align = (.5, .5)
        else:
            show_icon = bool(option.icon and width >= 120 * unit)
            if show_icon:
                draw_scene_icon(dl, lo, (x + 38 * unit, y + height), option.icon, (24 * unit, 24 * unit), tint)
            label_lo, label_hi = (x + (38 if show_icon else 8) * unit, y), (x + width - 6 * unit, y + height)
            align = (0, .5)
        scene_label(dl, label_lo, label_hi, _T(option.label), unit=unit, size=18, color=tint, align=align)
        if enabled:
            reason = _T(option.reason)
        else:
            unavailable_reason = getattr(session, "unavailable_reason", None)
            live_reason = unavailable_reason(option.id) if callable(unavailable_reason) else ""
            reason = _T(live_reason or option.disabled_reason or "Unavailable")
        def accept(_payload):
            if self._session is not session or not session.active or not option.enabled or not session.accepts(option.id):
                return False
            return session.execute(option.id)

        # The drag preview owns the hovered target description. A second
        # tooltip would repeat it and compete with the 256px asset preview.
        get_asset_drag(self.app).register_target("drop-zone:" + option.id, lo, hi,
                                               reason or _T(option.label), accept,
                                               accepts=enabled, priority=self.TARGET_PRIORITY)
