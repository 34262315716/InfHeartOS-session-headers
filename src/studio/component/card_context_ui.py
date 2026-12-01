"""Shared card entry, behavior offers and explicit destination selection.

Draw reads cached workspace state. Every action is dispatched to its queued
workspace boundary; destinations fill editable drafts and never submit them.
"""
from __future__ import annotations

import time

from slimgui import imgui

from ..gui.panel_header import PanelHeaderState, draw_panel_header

from ..gui.display_scale import ui_unit
from ..gui.material_symbols import material_icon

from ...i18n import _T
from ..cards.asset_roles import ASSET_ROLES, asset_role_labels, role_summary
from ..gui.app.style_scopes import push_shell_window
from ..gui.app.themes import get_theme
from ..gui.card_feedback_layout import card_ui_envelope, context_control_layout, context_panel_layout, feedback_rect
from ..gui.overlay_manager import OverlayLevel
from ..gui.paint import BoxStyle, paint_box
from ..gui.scene_surfaces import scene_label, draw_scene_icon, draw_control_tile, control_tile_text_color, draw_control_focus, draw_framed_surface
from ..gui.tooltip import request_item_tooltip
from ..gui.window_bounds import get_scene_content_rect
from ..gui.asset_drag_payload import AssetDragPayload
from ..gui.widgets import CustomWidgets
from ..audio.sound_manager import SoundManager
from ..cards.catalog import CatalogCard


def field(value, key, default=""):
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


DESTINATIONS = (("genesis", "Agent Mode draft", "generation/genesis"),
                ("image", "Image prompt", "generation/image"),
                ("video", "Video prompt", "generation/video"),
                ("model", "Model prompt", "generation/model"))

_CONTEXT_ICONS = {
    "commands/add_functional_details": "material_symbols/auto_fix_high",
    "commands/model_primary_forms": "material_symbols/view_in_ar",
    "tools/image/copy": "material_symbols/content_copy",
    "tools/align/pack_grid": "material_symbols/dashboard_customize",
    "generation/image": "material_symbols/image",
    "generation/video": "material_symbols/movie",
    "generation/model": "material_symbols/view_in_ar",
    "prompt/camera": "material_symbols/photo_camera",
}


class CardContextUI:
    """Stable user equipment and transient context are separate visible tabs."""

    def __init__(self, owner):
        self.owner = owner
        self.app = owner.app
        self._header_state = PanelHeaderState()
        self.tab = "context"
        self.collapsed = False
        self.header_rect = None
        self.panel_rect = None
        self.rects = ()
        self.control_rects = {}
        self.destination_rects = {}
        self.interacting = False
        self._offers = ()
        self._last_signature = None
        self._choosing_deck = False
        self.layout_snapshot = None
        self._right_clicked = ""
        self._role_editor_identity = None
        self.role_editor_rect = None
        self._offer_measure_key = None
        self._offer_min_width = 0.0

    @staticmethod
    def layout_base(bounds, unit, *, anchor=None):
        """Reserve this stable footer before laying out the independent hand."""
        return context_panel_layout(bounds, anchor=anchor, unit=unit)[0]

    @property
    def workspace(self):
        return self.app.card_workspace

    @property
    def wants_hand(self):
        return (self.tab == "deck" and not self.collapsed and not self._choosing_deck
                and not getattr(self.workspace, "pending_action", None))

    def clear(self):
        self.rects = ()
        self.header_rect = self.panel_rect = None
        self.destination_rects = {}
        self.control_rects = {}
        self.interacting = False
        self.layout_snapshot = None
        self._right_clicked = ""
        self.role_editor_rect = None
        overlay = getattr(self.app, "overlay_manager", None)
        if overlay is not None:
            overlay.invalidate_owner("scene:card-asset-roles")

    def destination_at(self, position):
        if position is None:
            return None
        return next((kind for kind, (x, y, w, h) in self.destination_rects.items()
                     if x <= position[0] < x + w and y <= position[1] < y + h), None)

    def _tile(self, ident, label, rect, unit, *, selected=False, enabled=True, icon="", subtitle=""):
        x, y, w, h = rect
        imgui.set_cursor_screen_pos((x, y))
        theme = self._theme
        keep_disabled_opaque = not enabled and theme.name == "neon"
        if keep_disabled_opaque:
            imgui.push_style_var(imgui.StyleVar.DISABLED_ALPHA, 1.0)
        imgui.begin_disabled(not enabled)
        try:
            flags = imgui.ButtonFlags.ENABLE_NAV if theme.name == "neon" else imgui.ButtonFlags.NONE
            clicked = imgui.invisible_button("##CardContext:" + ident, (w, h), flags)
            hovered = imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED)
            if hovered and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
                self._right_clicked = ident
            active = imgui.is_item_active()
            self.interacting |= hovered or active
            self.control_rects[ident] = rect
            dl = imgui.get_window_draw_list()
            draw_control_tile(dl, (x, y), (x + w, y + h), unit=unit, hovered=hovered,
                              active=active if theme.name == "neon" else False,
                              selected=selected, enabled=enabled, theme=theme)
            if theme.name == "neon":
                tint = control_tile_text_color(selected=selected, enabled=enabled, hovered=hovered,
                                               active=active, theme=theme)
            else:
                tint = theme.palette.accent if selected else theme.palette.text if enabled else theme.palette.text_muted
            if enabled and theme.name == "neon" and imgui.is_item_focused():
                draw_control_focus(dl, (x, y), (x + w, y + h), unit=unit, color=tint)
            left = x + 10 * unit
            if icon:
                icon = _CONTEXT_ICONS.get(icon, icon)
                icon_lo, icon_hi = ((left, y), (left + 24 * unit, y + h)) if label else ((x, y), (x + w, y + h))
                draw_scene_icon(dl, icon_lo, icon_hi, icon, (20 * unit, 20 * unit), tint)
                left += 32 * unit
            scene_label(dl, (left, y), (x + w - 9 * unit, y + h),
                        _T(label), unit=unit, size=14, color=tint)
            if hovered and enabled:
                SoundManager.get_instance().play_ui_sound("button", "hover", item_id=imgui.get_item_id())
            if clicked and enabled:
                SoundManager.get_instance().play_ui_sound("button", "click", sound_key="switch")
            if subtitle and hovered:
                request_item_tooltip(_T(subtitle))
            return clicked and enabled, hovered
        finally:
            imgui.end_disabled()
            if keep_disabled_opaque:
                imgui.pop_style_var()

    def draw(self, bounds, unit, *, anchor=None, asset_drag=False, frozen_geometry=None):
        workspace = self.workspace
        self._theme = get_theme()
        pending = getattr(workspace, "pending_action", None)
        dragged = self.owner._card(self.owner._press_card_id) if self.owner.dragging else None
        prompt = bool((pending and field(pending.card, "kind") == "prompt") or (dragged and field(dragged, "kind") == "prompt"))
        preset = bool(pending and field(pending.card, "kind") == "preset")
        pending_asset = bool(pending and field(workspace, "pending_asset_payload", None))
        snapshot = getattr(workspace, "context_snapshot", None)
        snapshot = snapshot() if callable(snapshot) else snapshot
        signature = field(snapshot, "signature", None)
        if not self.interacting and not self.owner.owns_pointer:
            self._offers = tuple(field(snapshot, "offers", ()))
            self._last_signature = signature
        suggestions = self.tab == "context" and not self.collapsed and not pending and not self.owner.dragging
        roles = tuple(getattr(workspace, "asset_context_roles", ())) if suggestions and not asset_drag else ()
        if (not roles or self._role_editor_identity != getattr(workspace, "asset_context_identity", None)):
            self._role_editor_identity = None
        self.role_editor_rect = None
        choosing_deck = self._choosing_deck and not pending and not self.owner.dragging
        controller = getattr(self.app, "asset_drag", None)
        payload = getattr(controller, "payload", None)
        drop_cards = (workspace.asset_drop_cards(payload) if asset_drag and payload is not None
                      and hasattr(workspace, "asset_drop_cards") else ())
        if self.collapsed and not asset_drag and not self.owner.dragging:
            # Pending work stays owned by the workspace; collapsing hides only
            # its surface and expanding restores the same choices.
            prompt = suggestions = choosing_deck = False
        decks = tuple(getattr(workspace.library, "decks", ()))[:6] if choosing_deck else ()
        rows = (len(drop_cards) + 1 if asset_drag else 0 if self.collapsed and not self.owner.dragging
                else 4 if prompt else 2 if pending_asset else 1 if pending else len(decks) if choosing_deck
                else min(6, len(self._offers)) if suggestions else 0)
        # Blender reveals external payloads only on release. Keep the actual
        # visible target from before that release, including a task-anchored
        # location, while the ordinary hand/task surfaces are suppressed.
        min_tile_width = 0.0
        if suggestions and self._offers:
            labels = tuple(_T(field(offer, "title")) for offer in self._offers)
            font = imgui.get_font()
            imgui.push_font(font, 14 * unit)
            try:
                key = (labels, font, float(imgui.get_font_size()), float(unit))
                if key != self._offer_measure_key:
                    self._offer_measure_key = key
                    self._offer_min_width = max((imgui.calc_text_size(label)[0] for label in labels), default=0.0) + 63 * unit
                min_tile_width = self._offer_min_width
            finally:
                imgui.pop_font()
        geometry = frozen_geometry or context_panel_layout(bounds, anchor=anchor, unit=unit,
                                                           rows=rows, destinations=prompt,
                                                           min_tile_width=min_tile_width,
                                                           scrollable=bool(suggestions and self._offers))
        self.header_rect, self.panel_rect, tiles = geometry
        self.layout_snapshot = geometry
        self.rects = tuple(rect for rect in (self.header_rect, self.panel_rect) if rect)
        self.control_rects = {}
        self.destination_rects = {}
        self.interacting = False
        self._right_clicked = ""
        if not self.header_rect:
            return
        hx, hy, hw, hh = self.header_rect

        def accept_assets(value: AssetDragPayload) -> bool | None:
            session = getattr(controller, "action_session", None)
            accepted = workspace.accept_context_asset(value, snapshot=getattr(session, "snapshot", None))
            if accepted is not False:
                self.tab, self.collapsed, self._choosing_deck = "context", False, False
            return accepted

        def content(dl: imgui.DrawList) -> None:
            theme = self._theme
            if payload is not None:
                controller.register_target("card-context:surface", (hx, hy), (hx + hw, hy + hh),
                                           _T("Drop into context offers"), lambda _payload: False,
                                           accepts=False, priority=89)

            paint_box(dl, (hx, hy), (hx + hw, hy + hh), BoxStyle(12 * unit, theme.palette.surface_raised), target="surfaces")
            result_count = max(0, int(getattr(workspace, "result_count", 0)))
            controls, compact = context_control_layout(self.header_rect, unit=unit, result_count=result_count,
                library_label_width=imgui.calc_text_size(_T("Card pool"))[0] + 20 * unit)
            deck = getattr(workspace.library, "active_deck", None)
            deck_label = _T("My deck")
            context_label = _T("Context offers") + (" · " + str(len(self._offers)) if self._offers else "")
            for key, label in (("deck", deck_label), ("context", context_label)):
                rect = controls[key]
                clicked, hovered = self._tile(key, "" if compact else label, rect, unit,
                                              selected=self.tab == key and not self.collapsed,
                                              icon=("navigation/workflows" if key == "deck" else "prompt/light") if compact else "")
                if key == "deck" and not compact:
                    # Use strokes instead of a font glyph missing from some
                    # CJK font atlases and Blender installations.
                    cx, cy = rect[0] + rect[2] - 14 * unit, hy + hh / 2
                    color = imgui.get_color_u32(theme.palette.text_muted)
                    dl.add_line((cx - 4 * unit, cy - 2 * unit), (cx, cy + 2 * unit), color, 1.2 * unit)
                    dl.add_line((cx, cy + 2 * unit), (cx + 4 * unit, cy - 2 * unit), color, 1.2 * unit)
                if clicked:
                    self._choosing_deck = key == "deck" and self.tab == "deck" and not self.collapsed and not self._choosing_deck
                    self.tab, self.collapsed = key, False
                    self.owner.remember_tray(self.tab, self.collapsed)
                    self.owner._hovered = ""
                    self.owner._redraw()
                if hovered:
                    request_item_tooltip(_T(field(deck, "title", "My deck")) if key == "deck" else _T(field(snapshot, "label", "Context offers")))
            clicked, hovered = self._tile("library", "" if compact else "Card pool", controls["library"], unit,
                                         icon="common/actions/folder" if compact else "")
            if clicked:
                workspace.toggle_library()
            if hovered:
                request_item_tooltip(_T("Card pool"))
            if result_count:
                clicked, hovered = self._tile("results", "" if compact else str(result_count) if result_count < 100 else "99+",
                                             controls["results"], unit, icon="history/cat_all")
                if clicked:
                    workspace.open_results()
                if hovered:
                    request_item_tooltip(_T("Card results") + " · " + str(result_count))
            clicked, hovered = self._tile("collapse", "+" if self.collapsed else "−", controls["collapse"], unit)
            if clicked:
                self.collapsed = not self.collapsed
                if self.collapsed:
                    self._choosing_deck = False
                self.owner.remember_tray(self.tab, self.collapsed)
                self.owner._hovered = ""
                self.owner._redraw()
            if hovered:
                request_item_tooltip(_T("Show hand" if self.collapsed else "Hide hand"))
            clicked, hovered = self._tile("hide", "", controls["hide"], unit, icon=material_icon("hide_surface"))
            if clicked:
                self.owner.hide_cards()
            if hovered:
                request_item_tooltip(_T("Hide action cards") + "\n"
                                     + _T("Turn them back on from Display in the sidebar or in Settings."))

        def panel_content(dl: imgui.DrawList) -> None:
            theme = self._theme
            px, py, pw, ph = self.panel_rect
            if payload is not None:
                controller.register_target("card-context:panel-surface", (px, py), (px + pw, py + ph),
                                           _T("Drop into context offers"), lambda _payload: False,
                                           accepts=False, priority=89)
            title = role_summary(roles, _T) if roles else "Use assets with cards" if asset_drag else "Choose where to fill" if prompt else field(workspace, "pending_reason", "Complete this action") if pending else "Choose a deck" if choosing_deck else field(snapshot, "label", "Context offers")
            reserved = 91 if roles else 65 if pending else 37 if suggestions else 7
            scene_label(dl, (px + 7 * unit, py), (px + pw - reserved * unit, py + 26 * unit),
                        _T(title), unit=unit, size=14 if roles else 12, color=theme.palette.text_muted)
            imgui.set_cursor_screen_pos((px + 7 * unit, py))
            imgui.invisible_button("##CardContextSummary", (max(1, pw - (reserved + 7) * unit), 26 * unit))
            if imgui.is_item_hovered():
                self.interacting = True
                request_item_tooltip(_T(title))
            if roles:
                clicked, _ = self._tile("asset_roles", "Edit roles", (px + pw - 86 * unit, py, 86 * unit, 25 * unit), unit,
                                      enabled=not getattr(workspace, "asset_context_busy", False))
                if clicked:
                    identity = getattr(workspace, "asset_context_identity", None)
                    self._role_editor_identity = None if self._role_editor_identity == identity else identity
            if pending:
                clicked, _ = self._tile("cancel", "Cancel", (px + pw - 60 * unit, py, 60 * unit, 25 * unit), unit)
                if clicked:
                    workspace.cancel_pending()
            elif suggestions and not roles:
                clicked, hovered = self._tile("dismiss_suggestions", "", (px + pw - 32 * unit, py, 27 * unit, 25 * unit),
                                              unit, icon="common/chrome/close")
                if clicked:
                    workspace.dismiss_context_offers()
                if hovered:
                    request_item_tooltip(_T("Hide these suggestions"))
            if asset_drag and tiles:
                for card, rect in zip(drop_cards, tiles[:-1]):
                    offer = (workspace.__dict__.get("_asset_drop_offers", {}).get(card.id)
                             or workspace.asset_card_offer(card, payload))
                    label = _T(offer.reason or offer.label).format(count=offer.count)
                    display = _T(card.title) + (" · " + str(offer.count) if offer.count > 1 else "")
                    self._tile("asset_card:" + card.id, display, rect, unit, icon=card.icon,
                               enabled=offer.accepts, subtitle=label)
                    def cast_assets(value: AssetDragPayload, frozen_card: CatalogCard = card) -> bool:
                        session = getattr(controller, "action_session", None)
                        return workspace.enqueue_asset_card(frozen_card, value,
                            snapshot=getattr(session, "snapshot", None))
                    controller.register_target("card-context:cast:" + card.id, rect[:2],
                        (rect[0] + rect[2], rect[1] + rect[3]), label, cast_assets,
                        accepts=offer.accepts, priority=96, prepare=False)
                tile = tiles[-1]
                self._tile("asset_drop", "Drop assets here", tile, unit, icon="navigation/workflows",
                           subtitle="Release to see suitable actions")
                if payload is not None:
                    controller.register_target("card-context:assets", tile[:2], (tile[0] + tile[2], tile[1] + tile[3]),
                                               _T("Release to see suitable actions"), accept_assets, accepts=True, priority=94)
            elif prompt:
                for (kind, label, icon), rect in zip(DESTINATIONS, tiles):
                    # Legacy command cards intentionally belong to Genesis.
                    card = pending.card if pending else dragged
                    allowed = field(card, "source") != "command" or kind == "genesis"
                    clicked, _ = self._tile("destination:" + kind, label, rect, unit, icon=icon, enabled=allowed,
                                          selected=getattr(self.owner, "_destination_kind", None) == kind)
                    if allowed:
                        self.destination_rects[kind] = rect
                    if clicked and pending:
                        workspace.choose_destination(kind)
            elif pending and tiles:
                if pending_asset:
                    clicked, _ = self._tile("retry_assets", "Retry these references", tiles[1], unit,
                                          icon="generation/image", subtitle=field(workspace, "pending_reason"))
                    if clicked:
                        workspace.choose_destination("asset_retry")
                clicked, _ = self._tile("resolve", "Open saved model" if preset else "Use current selection", tiles[0], unit,
                                      icon="generation/model", subtitle=field(pending.card, "title"))
                if clicked:
                    workspace.choose_destination("preset" if preset else "selection")
            elif choosing_deck:
                for deck, rect in zip(decks, tiles):
                    clicked, _ = self._tile("equip:" + deck.id, field(deck, "title"), rect, unit,
                                          selected=deck.id == field(workspace.library, "active_deck_id"),
                                          icon="navigation/workflows")
                    if clicked:
                        workspace.enqueue_library("equip_deck", deck.id)
                        self._choosing_deck = False
            elif suggestions:
                if payload is not None:
                    controller.register_target("card-context:assets", (px, py), (px + pw, py + ph),
                                               _T("Release to see suitable actions"), accept_assets, accepts=True, priority=94)
                overflow = bool(tiles and max(rect[1] + rect[3] for rect in tiles) > py + ph)
                if overflow:
                    imgui.set_cursor_screen_pos((px, py + 30 * unit))
                    imgui.begin_child("##CardContextOffers", (pw, max(1., ph - 30 * unit)),
                                      window_flags=imgui.WindowFlags.NO_BACKGROUND)
                try:
                    scroll = imgui.get_scroll_y() if overflow else 0.
                    for offer, initial in zip(self._offers, tiles):
                        rect = (initial[0], initial[1] - scroll, initial[2], initial[3])
                        state, reason = field(offer, "state"), field(offer, "reason")
                        arrangement = field(offer, "card_id", "") in {"local:arrange_grid", "local:arrange_row", "local:arrange_column"}
                        main_rect = (rect[0], rect[1], max(1, rect[2] - 36 * unit), rect[3]) if arrangement else rect
                        clicked, hovered = self._tile("offer:" + field(offer, "id"), field(offer, "title"), main_rect, unit,
                                                      icon=field(offer, "icon"), enabled=state != "blocked",
                                                      subtitle=reason if state in {"needs_input", "adaptable", "blocked"} else field(offer, "description"))
                        if hovered:
                            request_item_tooltip(_T(reason or field(offer, "description")))
                        if clicked:
                            workspace.activate_offer(field(offer, "id"))
                        if arrangement:
                            changed, over_direction = self._tile("direction:" + field(offer, "id"), "",
                                (rect[0] + rect[2] - 32 * unit, rect[1], 32 * unit, rect[3]), unit,
                                icon="navigation/workflows")
                            if changed:
                                workspace.cycle_recommendation_family(field(offer, "id"))
                            if over_direction:
                                request_item_tooltip(_T("Change arrangement direction"))
                        if self._right_clicked == "offer:" + field(offer, "id"):
                            card_id = field(offer, "card_id")
                            if card_id:
                                workspace.open_card_details(card_id)
                            else:
                                workspace.open_offer_details(field(offer, "id"))
                    if overflow:
                        imgui.set_cursor_pos_y(max(rect[1] + rect[3] for rect in tiles) - py - 30 * unit + 4 * unit)
                        imgui.dummy((1., 1.))
                finally:
                    if overflow:
                        imgui.end_child()
        self.owner._window("scene:card-context", self.header_rect, content)
        if self.panel_rect:
            self.owner._window("scene:card-context-panel", self.panel_rect, panel_content)
        if self._role_editor_identity is not None:
            self._draw_role_editor(bounds, unit, roles)

    def _draw_role_editor(self, bounds, unit, roles):
        """A compact shared-surface editor; only visible batch rows are drawn."""
        x0, y0, x1, y1 = bounds
        width = min(520 * unit, max(1, x1 - x0 - 20 * unit))
        columns = 4 if width >= 430 * unit else 2
        row_height = (64 if columns == 4 else 100) * unit
        height = min(400 * unit, 64 * unit + len(roles) * row_height, max(1, y1 - y0 - 20 * unit))
        rect = (x0 + (x1 - x0 - width) / 2, y0 + (y1 - y0 - height) / 2, width, height)
        self.role_editor_rect = rect
        self.rects += (rect,)
        overlay = getattr(self.app, "overlay_manager", None)

        def render():
            if not roles or self._role_editor_identity != getattr(self.workspace, "asset_context_identity", None):
                return
            x, y, w, h = rect
            imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
            imgui.set_next_window_size((w, h), imgui.Cond.ALWAYS)
            scope = push_shell_window()
            try:
                flags = imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_SAVED_SETTINGS
                opened = imgui.begin("##CardAssetRoles", False, flags)[0]
                try:
                    if overlay is not None:
                        overlay.register_current_window(level=OverlayLevel.PICKER, owner="scene:card-asset-roles")
                    if not opened:
                        return
                    dl = imgui.get_window_draw_list()
                    draw_framed_surface(dl, (x, y), (x + w, y + h), unit=unit)
                    imgui.set_cursor_screen_pos((x + 12 * unit, y + 6 * unit))
                    header = draw_panel_header(self.app.font_manager, self._header_state, "CardAssetRolesHeader",
                                               "Asset roles", "material_symbols/grid_view", compact=True, width=w - 24 * unit)
                    self.control_rects["roles:close"] = header.close_rect
                    if header.closed:
                        self._role_editor_identity = None
                    # The header keeps the asset bench's coordinates; the rows follow it in the panel unit.
                    body_y = header.title_rect[1] + header.title_rect[3] + 2 * unit
                    imgui.set_cursor_screen_pos((x + 12 * unit, body_y))
                    opened_child = imgui.begin_child("##AssetRoleRows", (w - 24 * unit, max(1, y + h - body_y - 12 * unit)), 0,
                                                    imgui.WindowFlags.NO_BACKGROUND)
                    try:
                        if opened_child:
                            labels = asset_role_labels(roles, _T)
                            clipper = imgui.ListClipper()
                            clipper.begin(len(roles), row_height)
                            try:
                                while clipper.step():
                                    for index in range(clipper.display_start, clipper.display_end):
                                        item = roles[index]
                                        rx, ry = imgui.get_cursor_screen_pos()
                                        rw = imgui.get_content_region_avail()[0]
                                        scene_label(imgui.get_window_draw_list(), (rx, ry), (rx + rw, ry + 24 * unit), labels[index],
                                                    unit=unit, size=14, color=self._theme.palette.text)
                                        imgui.invisible_button("##AssetRoleLabel:" + str(index), (rw, 24 * unit))
                                        if imgui.is_item_hovered():
                                            request_item_tooltip(item.label or getattr(item.payload, "path", "") or labels[index])
                                        cell_w = (rw - (columns - 1) * 5 * unit) / columns
                                        for offset, (role, label) in enumerate(ASSET_ROLES):
                                            cell = (rx + (offset % columns) * (cell_w + 5 * unit),
                                                    ry + 25 * unit + (offset // columns) * 34 * unit, cell_w, 30 * unit)
                                            clicked, _ = self._tile("role:" + str(index) + ":" + role, label, cell, unit,
                                                selected=item.role == role, enabled=not getattr(self.workspace, "asset_context_busy", False), subtitle=label)
                                            if clicked:
                                                self.workspace.set_context_asset_role(item.key, role)
                                        imgui.set_cursor_screen_pos((rx, ry + row_height - imgui.get_style().item_spacing[1]))
                                        imgui.dummy((1, 0))
                            finally:
                                clipper.end()
                    finally:
                        imgui.end_child()
                finally:
                    imgui.end()
            finally:
                scope.pop()
        if overlay is not None and hasattr(overlay, "defer_window"):
            overlay.defer_window("scene:card-asset-roles", render, level=OverlayLevel.PICKER)
        else:
            render()


def draw_card_receipt(app, workspace):
    """A deferred foreground receipt avoids every interactive card envelope."""
    receipt = getattr(workspace, "receipt", None)
    workspace.receipt_controls = {}
    if workspace.ordinary_surfaces_suppressed:
        workspace.receipt_rect = None
        return
    clock = getattr(workspace, "_clock", time.monotonic)
    if receipt is None or clock() - receipt.created_at > 8.:
        workspace.receipt_rect = None
        return
    owner = getattr(app, "action_cards", None)
    if ((owner is not None and getattr(owner, "dragging", False))
            or getattr(getattr(app, "asset_drag", None), "payload", None) is not None):
        workspace.receipt_rect = None
        return
    overlay = getattr(app, "overlay_manager", None)
    def render():
        if workspace.ordinary_surfaces_suppressed or (overlay and overlay.native_popup_active):
            workspace.receipt_rect = None
            workspace.receipt_controls = {}
            return
        safe = get_scene_content_rect(app)
        unit = ui_unit(app.screen_scale)
        context_ui = getattr(owner, "_context_ui", None)
        obstacles = list(getattr(owner, "rects", ()))
        obstacles.extend(rect for rect in (getattr(owner, "hand_rect", None),
                          getattr(getattr(app, "role_command_bar", None), "window_rect", None),
                          getattr(getattr(workspace, "ui", None), "window_rect", None),
                          getattr(getattr(workspace, "results_ui", None), "window_rect", None)) if rect)
        layout = getattr(owner, "_layout", None)
        obstacles.extend(getattr(layout, "expanded_cards", ()))
        # Read only the current manager's already-registered overlay geometry.
        for item in tuple(getattr(overlay, "_blockers", ())):
            if item.level >= OverlayLevel.PICKER and item.owner != "scene:card-receipt":
                obstacles.append((*item.rect_min, item.rect_max[0] - item.rect_min[0], item.rect_max[1] - item.rect_min[1]))
        anchor = card_ui_envelope(owner, context_ui)
        rect = feedback_rect((safe.x_min, safe.y_min + 44 * unit, safe.x_max, safe.y_max),
                             anchor=anchor, obstacles=obstacles, unit=unit)
        workspace.receipt_rect = rect
        if rect is None:
            return
        x, y, w, h = rect
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((w, h), imgui.Cond.ALWAYS)
        flags = (imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_SAVED_SETTINGS
                 | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
                 | imgui.WindowFlags.NO_NAV_FOCUS | imgui.WindowFlags.NO_NAV_INPUTS)
        scope = push_shell_window()
        try:
            imgui.begin("##CardUseReceipt", False, flags)
            try:
                if overlay:
                    overlay.register_current_window(level=OverlayLevel.PICKER, owner="scene:card-receipt")
                theme, dl = get_theme(), imgui.get_window_draw_list()
                can_undo = bool(getattr(workspace, "can_undo_receipt", False))
                can_locate = bool(getattr(workspace, "can_locate_receipt", False)) and not can_undo
                has_action = can_undo or can_locate
                right = x + w - (92 if has_action else 37) * unit
                scene_label(dl, (x + 12 * unit, y + 5 * unit), (right, y + 31 * unit),
                            _T(receipt.title), unit=unit, size=15, color=theme.palette.text)
                message = receipt.message
                if receipt.task_id:
                    task = app.action_cards.service.get_task(receipt.task_id)
                    if task is not None:
                        from .action_cards import _PHASE_LABELS
                        message = task.queue_reason or task.error or _PHASE_LABELS.get(task.phase, task.message)
                scene_label(dl, (x + 12 * unit, y + 29 * unit), (x + w - 12 * unit, y + h - 6 * unit),
                            _T(message), unit=unit, size=13, color=theme.palette.text_muted)
                if has_action:
                    action = "undo" if can_undo else "locate"
                    position = (right + 3 * unit, y + 5 * unit)
                    workspace.receipt_controls[action] = (*position, 52 * unit, 25 * unit)
                    imgui.set_cursor_screen_pos(position)
                    if imgui.button(_T("Undo" if can_undo else "Locate") + "##CardResult", (52 * unit, 25 * unit)):
                        workspace.enqueue_receipt_action(action)
                # An icon glyph centers exactly; a text "×" sits on the font baseline.
                close_lo = (x + w - 31 * unit, y + 5 * unit)
                close_hi = (close_lo[0] + 26 * unit, close_lo[1] + 26 * unit)
                imgui.set_cursor_screen_pos(close_lo)
                dismissed = imgui.invisible_button("##DismissCardReceipt", (26 * unit, 26 * unit))
                close_hovered = imgui.is_item_hovered()
                draw_control_tile(dl, close_lo, close_hi, unit=unit, hovered=close_hovered,
                                  active=imgui.is_item_active(), theme=theme)
                draw_scene_icon(dl, close_lo, close_hi, material_icon("close"), (16 * unit, 16 * unit),
                                theme.palette.text)
                if dismissed:
                    workspace.receipt = None
            finally:
                imgui.end()
        finally:
            scope.pop()
    if overlay and hasattr(overlay, "defer_window"):
        overlay.defer_window("scene:card-receipt", render, level=OverlayLevel.PICKER)
    else:
        render()
