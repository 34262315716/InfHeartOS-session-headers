"""Shared viewport visibility menu; toggles preserve each feature's state."""
from __future__ import annotations

from typing import Literal

from slimgui import imgui

from ..gui.app.style_scopes import popup_surface
from ..gui.os_header_layout import header_unit
from ..gui.overlay_manager import OverlayLevel
from ..gui.scene_surfaces import scene_button, scene_label
from ..gui.window_bounds import get_viewport_safe_rect
from ...i18n import _T
from ...utils import get_pref


_PRESENCE_LEVELS = (("FOCUS", "Efficient"), ("QUIET", "Simple"), ("STANDARD", "Standard"), ("EXPRESSIVE", "Companion"))


class ViewportDisplay:
    def __init__(self, app):
        self.app = app
        self.open = False
        self.window_rect = None
        self.control_rects = {}
        self._request = None
        self._anchor = None
        from ..agent.config import AgentConfig
        # A native Preferences edit can happen while this host's service keeps
        # an older config object. Read the durable value without reloading that
        # service or changing its in-flight generation settings.
        stored = AgentConfig(data_dir=app.agent_panel.service.config.data_dir).viewport_display_settings()
        if "layer_tools" in stored:
            app.schedule_action(lambda _context: setattr(get_pref(), "show_tool_bar", stored["layer_tools"]))

    def toggle(self, anchor=None):
        self._request = not self.open
        self._anchor = anchor

    def set_visible(self, key: Literal["layers", "hero", "cards", "asset_info", "part_cards", "object_controls"],
                    visible: bool) -> None:
        """Runs on the modal TIMER, including preference RNA changes."""
        config = self.app.agent_panel.service.config
        try:
            if key == "asset_info":
                get_pref().is_draw_image = visible
                self.app._tag_host_redraw()
            elif key == "layers":
                config.set_viewport_display_settings(layer_tools=visible)
                get_pref().show_tool_bar = visible
            elif key == "hero":
                # A mode with the hero bar hidden now reads as Custom; the switch decides.
                config.set_role_bar_floating(visible=visible)
            elif key == "cards":
                config.set_action_card_settings(enabled=visible)
            elif key == "part_cards":
                # The same choice as the object rail's Local recognition menu: cards, or names on the object.
                self.app.local_references.recognition.settings.update(marker_display="cards" if visible else "names")
            elif key == "object_controls":
                # The quick rail beside the selected object; hiding it frees the viewport for plain 3D work.
                config.set_object_controls_visible(visible)
                self.app._tag_host_redraw()
            else:
                raise ValueError("Unknown viewport display control")
        except (OSError, ValueError) as exc:
            self.app.push_error_message(str(exc))

    def _draw_presence_levels(self, unit: float) -> None:
        """The same mode as Settings, one click from the viewport."""
        imgui.dummy((1., 6 * unit))
        p = imgui.get_cursor_screen_pos()
        available = imgui.get_content_region_avail()[0]
        scene_label(imgui.get_window_draw_list(), p, (p[0] + available, p[1] + 26 * unit),
                    _T("Mode"), unit=unit, size=15)
        imgui.dummy((1., 28 * unit))
        current = get_pref().assistant_presence
        gap = 4 * unit
        width = max(1., (available - gap * (len(_PRESENCE_LEVELS) - 1)) / len(_PRESENCE_LEVELS))
        for index, (level, label) in enumerate(_PRESENCE_LEVELS):
            if index:
                imgui.same_line(0., gap)
            if scene_button("##presence:" + level, _T(label), size=(width, 36 * unit), unit=unit,
                            kind="segment", label_size=15, selected=level == current) and level != current:
                self.app.choose_presence(level)
            self.control_rects["presence:" + level] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    def draw(self) -> None:
        was_open = self.open
        self.window_rect = None
        self.control_rects = {}
        unit = header_unit(self.app.screen_scale)
        safe = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height,
                                      self.app.screen_scale, area_origin=True)
        width = min(280 * unit, max(1., safe.width))
        if self._request is True:
            imgui.open_popup("##ViewportDisplay")
            anchor = self._anchor
            if anchor:
                x, y, w, h = anchor
                imgui.set_next_window_pos((max(safe.x_min, min(x + w - width, safe.x_max - width)),
                                           max(safe.y_min, min(y + h + 6 * unit, safe.y_max - 220 * unit))))
        imgui.set_next_window_size_constraints((width, 0.), (width, max(1., safe.height)))
        with popup_surface():
            # Window padding is read at begin; the menu's title and rows need the same inset as other popups.
            imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (12 * unit, 12 * unit))
            try:
                self.open = bool(imgui.begin_popup("##ViewportDisplay", imgui.WindowFlags.NO_MOVE))
            finally:
                imgui.pop_style_var()
        if self.open:
            try:
                with self.app.overlay_manager.popup_scope("scene:viewport-display", OverlayLevel.NATIVE):
                    if self._request is False or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                        imgui.close_current_popup()
                        self.open = False
                    else:
                        config = self.app.agent_panel.service.config
                        part_cards = self.app.local_references.recognition.settings.read().marker_display == "cards"
                        values = (("asset_info", "Asset names and information", bool(get_pref().is_draw_image)),
                                  ("layers", "Layer tools", bool(get_pref().show_tool_bar)),
                                  ("hero", "Hero command bar", config.role_bar_floating()["visible"]),
                                  ("cards", "Action cards", config.action_card_settings()["enabled"]),
                                  ("part_cards", "Part cards around objects", part_cards),
                                  ("object_controls", "Object quick toolbar",
                                   config.object_controls_settings()["visible"]))
                        p = imgui.get_cursor_screen_pos()
                        available = imgui.get_content_region_avail()[0]
                        scene_label(imgui.get_window_draw_list(), p, (p[0] + available, p[1] + 30 * unit),
                                    _T("Viewport display"), unit=unit, size=18)
                        imgui.dummy((1., 34 * unit))
                        for key, title, visible in values:
                            if scene_button("##display:" + key, _T(title), symbol="check" if visible else "",
                                            size=(0., 40 * unit), unit=unit, kind="row", label_size=16, selected=visible):
                                self.app.schedule_action(lambda _context, k=key, v=not visible: self.set_visible(k, v))
                            self.control_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
                        self._draw_presence_levels(unit)
                        wp, ws = imgui.get_window_pos(), imgui.get_window_size()
                        self.window_rect = (*wp, *ws)
            finally:
                imgui.end_popup()
        self._request = None
        if was_open and not self.open:
            # Cards intentionally hide below a native popup. The published
            # blocker lasts until end_frame, so request one post-close frame.
            self.app.schedule_action(lambda _context: self.app._tag_host_redraw())
