"""Cached focus markers use background draw lists, never GPU scene geometry.

Markers show their names beside them, or (the default) part cards around the
object with leaders to small dots on it, so the object itself stays visible.
"""
from __future__ import annotations

from dataclasses import replace
from math import hypot
from time import monotonic
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ...i18n import _T
from ..gui import effects_policy
from ..gui.app.themes import get_theme
from ..gui.display_scale import ui_unit
from ..gui.viewport_regions import get_chrome_insets
from ..gui.widgets import mouse_hovering_rect
from ..gui.components.floating_panel import PanelThumb
from ..gui.focus_visuals import (draw_focus_card, draw_focus_dot, draw_focus_label, draw_leader, draw_overflow_card,
                                 focus_card_delete_rect, focus_delete_rect, focus_fill)
from ..gui.part_hover import draw_part_hover
from ..gui.scene_box_fx import SceneBoxStyle, draw_scene_box
from ..gui.texture import TexturePool
from .focus_cards import FocusCards
from .focus_cards_layout import CardLayout, FocusCard, leader_path, object_box
from .focus_hover import FocusPreviews, focus_hover_media, focus_part_payload
from .focus_projection import FocusProjection, cluster_projections, preview_position
from .focus_overlay_layout import Rect, bubble_layout, cluster_page, inside
from .models import normalize_point
from .scene import is_clean_capture_active
from .selection_gesture import drag_threshold, moved
from ..gui.tooltip import HoverRect, request_item_tooltip

if TYPE_CHECKING:
    from .focus_service import FocusService
    from .focus_store import FocusRecord
    from ..gui.app.themes.base import Theme


# The asset drag a marker starts; the drag controller fades nothing for it.
_DRAG_OWNER = "local:marker"
# After the view moves, markers wait this long before showing their hover card.
_NAVIGATION_SETTLE = .3
_POINTER_MOTION = frozenset({"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"})


class FocusOverlay:
    def __init__(self, service: FocusService) -> None:
        self.service = service
        self.app = service.app
        # Resolved crops for the hover card and the dragged part, shared with the discovery panel.
        self.previews = FocusPreviews(self.app)
        # The card display's layout across frames.
        self.cards = FocusCards()
        self._points: tuple[tuple[str, tuple[float, float]], ...] = ()
        # Which column each drawn card is in, so its hover card opens on the outer side.
        self._card_sides: dict[str, str] = {}
        self._drag_press: tuple[str, tuple[float, float]] | None = None
        self._drag_request = ""
        self._dragging = False
        self._view_moved: tuple[int, float] = (0, 0.0)
        self._snapshot = None
        self._records: dict = {}
        self._hits: tuple[tuple[tuple[float, float], tuple[str, ...]], ...] = ()
        self._pressed = ""
        self._hovered = ""
        self._hovered_ids: tuple[str, ...] = ()
        self._blocked = True
        self._expanded: tuple[str, ...] = ()
        self._page = 0
        self._panel_rect: Rect | None = None
        self._panel_hits: tuple[tuple[Rect, str, str], ...] = ()
        self._pressed_control = ""
        self._pressed_cluster = False
        # A right press this overlay took; ImGui saw it, so it must see the release too.
        self._right_pressed = False
        self._label_hits: tuple[tuple[Rect, tuple[str, ...]], ...] = ()
        self._layout_key: tuple = ()
        self._bubbles: tuple = ()
        self._projected = None
        self._by_id: dict = {}
        self._measurements: dict[tuple, float] = {}
        self._preview_key: tuple = ()
        self._preview_bubbles: tuple = ()
        self._preview_ids: tuple[str, ...] = ()
        self._preview_page = 0
        self._delete_hits: tuple[tuple[Rect, str], ...] = ()
        self._delete_hovered = ""
        self._delete_pressed = ""
        self._delete_cancelled = False
        self._preview_delete_pressed = ""
        self._preview_delete_cancelled = False
        self._preview_pressed: tuple[str, ...] = ()
        self._preview_press_cancelled = False
        self._preview_event_blocked = False
        self._preview_body_hits: tuple[tuple[Rect, tuple[str, ...]], ...] = ()
        self._preview_delete_hits: tuple[tuple[Rect, str], ...] = ()
        self._pulse = ("", 0.0)

    @property
    def hovered_ids(self) -> tuple[str, ...]:
        """The markers under the pointer (a cluster holds several), for lists that light up the same parts."""
        return self._hovered_ids

    def pulse(self, identifier: str) -> None:
        """Ring one marker briefly so the user can find it on the object."""
        self._pulse = (identifier, monotonic())

    @property
    def preview_event_blocked(self) -> bool:
        return self._preview_event_blocked

    @property
    def preview_delete_active(self) -> bool:
        return bool(self._preview_delete_pressed)

    def _sync(self) -> None:
        if self._snapshot is not self.service.snapshot:
            self._snapshot = self.service.snapshot
            self._records = {row.id: row for row in self._snapshot}

    def _scene_obstacles(self, *, include_rail: bool = True) -> tuple[Rect, ...]:
        """Published UI geometry only; never inspect objects or run hit tests.

        Card columns step past the object rail instead, so they leave it out.
        """
        result = []
        width, height = imgui.get_io().display_size
        scale = max(float(self.app.screen_scale), 1e-6)
        chrome = get_chrome_insets()
        # Blender draws overlapping native regions after our background labels.
        # Insets are framebuffer pixels, independent of readable control sizing.
        chrome_bounds = (
            (0., 0., min(width, chrome.left / scale), height),
            (max(0., width - chrome.right / scale), 0., width, height),
            (0., 0., width, min(height, chrome.top / scale)),
            (0., max(0., height - chrome.bottom / scale), width, height),
        )
        rail = self.app.__dict__.get("_scene_asset_handle_rect")
        if rail is not None and include_rail:
            result.append((*rail[0], *rail[1]))
        discovery = self.app.__dict__.get("focus_discovery")
        detail = self.app.__dict__.get("focus_detail")
        sampler = self.app.__dict__.get("local_references")
        island = self.app.__dict__.get("activity_island")
        hint = sampler.layout_rects.get("hint") if sampler is not None else None
        surfaces = [
            getattr(discovery, "window_rect", None), getattr(discovery, "viewer_rect", None),
            # A marker's details; the zoom viewer above them covers the cards only for a moment.
            detail.window_rect if detail is not None else None,
            # The sampling hint beside the rail while it shows, its confirmation included, and the
            # activity island at the top.
            (*hint[0], hint[1][0] - hint[0][0], hint[1][1] - hint[0][1]) if hint else None,
            getattr(island, "window_rect", None),
            # The first-run training offer stays above the cards until it is dismissed. It is drawn
            # after them, so its last frame's window is the one to avoid.
            *self.app.overlay_manager.published_rects("training:invitation_hint"),
            self.app.__dict__.get("_tool_bar_window_rect"), self.app.__dict__.get("_os_header_rect"),
            self.app.__dict__.get("_studio_mode_bar_rect"),
            getattr(getattr(self.app, "role_command_bar", None), "window_rect", None),
            getattr(getattr(self.app, "studio_shell", None), "win_rect", None),
            getattr(getattr(self.app, "history_panel", None), "window_rect", None),
            getattr(getattr(self.app, "sidebar_panel", None), "win_rect", None),
        ]
        cards = self.app.__dict__.get("action_cards")
        if cards is not None:
            surfaces.extend(cards.rects)
            if cards.hand_rect:
                x, y, width, height = cards.hand_rect
                gutter = 3 / max(float(self.app.screen_scale), 1e-6)
                surfaces.append((x - gutter, y - gutter, width + 2 * gutter, height + 2 * gutter))
        for bounds in surfaces:
            if bounds is not None:
                x, y, width, height = bounds
                if width > 0 and height > 0:
                    result.append((x, y, x + width, y + height))
        result.extend(bounds for bounds in chrome_bounds
                      if bounds[2] > bounds[0] and bounds[3] > bounds[1])
        return tuple(result)

    def hit_test(self, position: tuple[float, float] | None) -> bool:
        return bool(self._at(position) or (self._panel_rect and inside(position, self._panel_rect))) if position is not None else False

    def focus_ids_at(self, position: tuple[float, float] | None) -> tuple[str, ...]:
        return self._at(position) if position is not None and not self.delete_hit_test(position) else ()

    def focus_label(self, identifier: str) -> str:
        """The name a focus shows in its bubble, from the drawn snapshot."""
        record = self._records.get(identifier)
        return str(record.metadata.get("label") or _T("Local reference")) if record is not None else ""

    def preview_focus_ids_at(self, position: tuple[float, float] | None) -> tuple[str, ...]:
        if position is None or any(inside(position, rect) for rect, _key in self._preview_delete_hits):
            return ()
        return next((ids for rect, ids in self._preview_body_hits if inside(position, rect)), ())

    def activate_ids(self, identifiers: tuple[str, ...], *, preview: bool = False) -> bool:
        """The sampler calls this only for a short click, after releasing its drag."""
        self._sync()
        identifiers = tuple(identifier for identifier in identifiers if identifier in self._records)
        if not identifiers:
            return False
        if len(identifiers) > 1:
            if preview:
                self._preview_ids, self._preview_page = identifiers, 0
                imgui.open_popup("##FocusPreviewChoices")
            else:
                self._expanded, self._page = identifiers, 0
        else:
            self.service.request("reuse", identifiers[0])
        return True

    def _at(self, position: tuple[float, float]) -> tuple[str, ...]:
        if self._panel_rect and inside(position, self._panel_rect):
            return next(((key,) for rect, action, key in self._panel_hits
                          if action == "reuse" and inside(position, rect)), ())
        for rect, ids in self._label_hits:
            if inside(position, rect):
                return ids
        unit = ui_unit(self.app.screen_scale)
        return next((ids for point, ids in self._hits
                     if hypot(position[0] - point[0], position[1] - point[1]) <= 13 * unit), ())

    def delete_hit_test(self, position: tuple[float, float] | None) -> str:
        if position is None:
            return ""
        if self._panel_rect and inside(position, self._panel_rect):
            return next((key for rect, action, key in self._panel_hits
                         if action == "delete" and inside(position, rect)), "")
        return next((key for rect, key in self._delete_hits if inside(position, rect)), "")

    def handle_delete_event(self, context: bpy.types.Context, event: bpy.types.Event,
                            *, ui_blocked: bool = False) -> bool:
        """Run before the sampler; a captured X never becomes a sampling gesture."""
        if event.type == "WINDOW_DEACTIVATE":
            self._delete_pressed = self._delete_hovered = ""
            self._delete_cancelled = False
            self._preview_delete_pressed = ""
            self._preview_pressed = ()
            return False
        if event.type == "ESC" and event.value == "PRESS" and self._delete_pressed:
            if self.app.owns_text_keyboard():
                return False
            self._delete_pressed = ""
            self._delete_cancelled = False
            return True
        blocked = (
            ui_blocked
            or self.app.overlay_manager.native_popup_active
            or self.app.image_edit.visible
        )
        position = self.app.event_imgui_mouse_position(event)
        key = "" if blocked else self.delete_hit_test(position)
        self._delete_hovered = key
        if self._delete_pressed:
            if key != self._delete_pressed:
                self._delete_cancelled = True
            if event.type == "LEFTMOUSE" and event.value == "RELEASE":
                identifier, self._delete_pressed = self._delete_pressed, ""
                if not self._delete_cancelled and key == identifier:
                    self.service.request("delete", identifier)
                self._delete_cancelled = False
                return True
            return event.type in {"LEFTMOUSE", "MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}
        if key and event.type == "LEFTMOUSE" and event.value == "PRESS":
            self._delete_pressed = key
            self._delete_cancelled = False
            self._pressed = self._pressed_control = ""
            return True
        return False

    def handle_event(self, context: bpy.types.Context, event: bpy.types.Event,
                      *, ui_blocked: bool = False) -> bool:
        if self.handle_delete_event(context, event, ui_blocked=ui_blocked):
            return True
        if event.type == "ESC" and self.app.owns_text_keyboard():
            return False
        if event.type == "WINDOW_DEACTIVATE":
            self._pressed = self._hovered = ""
            self._hovered_ids = ()
            self._expanded = ()
            self._right_pressed = False
            self._panel_hits, self._panel_rect, self._pressed_control = (), None, ""
            self._drag_press, self._dragging = None, False
            return False
        if self._dragging:
            # A marker's part is being dragged. The drag controller reads the whole gesture
            # through ImGui to drop it: motion that passed to Blender would release ImGui's
            # button, and Blender must not also receive the release.
            if self.app.asset_drag.payload is None and not self._drag_request:
                self._dragging = False
            elif event.type == "LEFTMOUSE":
                if event.value == "RELEASE":
                    self._dragging = False
                return True
            elif event.type in _POINTER_MOTION:
                return True
        if event.type == "RIGHTMOUSE" and event.value == "RELEASE" and self._right_pressed:
            # A release passed to Blender would leave ImGui's button held, and no window hovers then.
            self._right_pressed = False
            return True
        self._blocked = (
            ui_blocked
            or self.app.overlay_manager.native_popup_active
            or self.app.image_edit.visible
        )
        if self._blocked:
            self._pressed = self._hovered = self._pressed_control = ""
            self._hovered_ids = ()
            self._drag_press = None
            return False
        position = self.app.event_imgui_mouse_position(event)
        if getattr(getattr(self.app, "local_references", None), "scene_picking", False):
            # The sampler owns the click and a drag selects a box; hovering still shows which
            # focus a click would reuse.
            self._pressed = self._pressed_control = ""
            self._drag_press = None
            ids = self._at(position) if position is not None and not self.delete_hit_test(position) else ()
            self._hovered = ids[0] if len(ids) == 1 else ""
            self._hovered_ids = tuple(ids)
            return False
        if event.type == "ESC" and event.value == "PRESS" and self._expanded:
            self._expanded, self._panel_hits, self._panel_rect = (), (), None
            return True
        control = next((action for rect, action, _key in self._panel_hits
                        if action in {"next", "previous"} and position is not None and inside(position, rect)), "")
        in_panel = position is not None and self._panel_rect is not None and inside(position, self._panel_rect)
        if event.type == "LEFTMOUSE":
            if event.value == "PRESS" and control:
                self._pressed_control = control
                return True
            if event.value == "RELEASE" and self._pressed_control:
                if self._pressed_control == control:
                    self._page += 1 if control == "next" else -1
                self._pressed_control = ""
                return True
        if (self._drag_press is not None and self._pressed and position is not None
                and event.type in _POINTER_MOTION
                and moved(self._drag_press[1], position, drag_threshold(ui_unit(self.app.screen_scale)))):
            # Pressing a marker and moving drags its part out like an asset; the next draw starts it.
            self._drag_request, self._drag_press = self._drag_press[0], None
            self._pressed, self._dragging = "", True
            return True
        ids = self._at(position) if position is not None else ()
        self._hovered = ids[0] if ids else ""
        self._hovered_ids = tuple(ids)
        if self._hovered:
            self.service.highlight(self._hovered)
        if event.type == "LEFTMOUSE":
            if event.value == "PRESS" and ids:
                self._pressed = ids[0]
                self._pressed_cluster = len(ids) > 1
                if len(ids) > 1:
                    self._expanded, self._page = ids, 0
                else:
                    self._drag_press = (ids[0], position)
                return True
            if event.value == "RELEASE":
                self._drag_press = None
            if event.value == "RELEASE" and self._pressed:
                identifier, self._pressed = self._pressed, ""
                if identifier in ids and len(ids) == 1 and not self._pressed_cluster:
                    self.service.request("reuse", identifier)
                    self._expanded, self._panel_hits, self._panel_rect = (), (), None
                return True
            if event.value == "PRESS" and self._expanded and not in_panel:
                self._expanded, self._panel_hits, self._panel_rect = (), (), None
        if event.type == "RIGHTMOUSE" and event.value == "PRESS" and ids:
            if len(ids) > 1:
                self._expanded, self._page = ids, 0
            else:
                # The part's details open beside its card or label.
                self.service.request("inspect", ids[0], anchor=self._anchor(ids[0]))
            self._right_pressed = True
            return True
        if self._pressed and event.type in _POINTER_MOTION:
            # The press on a marker owns the gesture until its release, so ImGui keeps the button
            # held for a drag; the viewport never saw the press.
            return True
        return bool(in_panel and event.type in {"LEFTMOUSE", "RIGHTMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"})

    def _anchor(self, identifier: str) -> Rect | None:
        """The drawn card or label of a marker, else a small square around its dot."""
        rect = next((rect for rect, ids in self._label_hits if ids == (identifier,)), None)
        if rect is not None:
            return rect
        point = next((point for point, ids in self._hits if identifier in ids), None)
        if point is None:
            return None
        half = 10 * ui_unit(self.app.screen_scale)
        return (point[0] - half, point[1] - half, point[0] + half, point[1] + half)

    def cards_shown(self) -> bool:
        """Markers show as part cards around the object unless the user chose their names."""
        return self.app.local_references.recognition.settings.read().marker_display == "cards"

    def draw(self) -> None:
        self._sync()
        self._hits = ()
        self._label_hits = ()
        self._delete_hits = ()
        self._panel_hits, self._panel_rect = (), None
        self._card_sides = {}
        if self._drag_request:
            # A part whose crop is still being resolved starts dragging as soon as it is ready,
            # while the button is held.
            if not imgui.is_mouse_down(imgui.MouseButton.LEFT):
                self._drag_request, self._dragging = "", False
            elif self._begin_drag(self._drag_request):
                self._drag_request = ""
        if is_clean_capture_active() or self.app.image_edit.visible:
            return
        scale = max(float(self.app.screen_scale), 1e-6)
        unit = ui_unit(scale)
        display = tuple(imgui.get_io().display_size)
        obstacles = self._scene_obstacles()
        font = self.app.font_manager.heavy_font or self.app.font_manager.bold_font or imgui.get_font()
        key = (id(self.service.projected), id(self.service.snapshot), display, scale, unit, id(font), obstacles)
        if key != self._layout_key:
            self._layout_key = key
            self._projected = self.service.projected
            # Projected anchors are framebuffer pixels. Their coordinate
            # conversion must not use the independent visual size multiplier.
            points = tuple(replace(row, position=(row.position[0] / scale, row.position[1] / scale),
                                   outline=tuple((x / scale, y / scale) for x, y in row.outline),
                                   # A part found by auto-discovery on a model carries its 3D box (8 corners).
                                   box=tuple(None if corner is None else (corner[0] / scale, corner[1] / scale)
                                             for corner in row.__dict__.get("box", ())))
                           for row in self.service.projected if row.visible and row.selected and row.position is not None)
            clusters = cluster_projections(points, distance=22 * unit)
            self._by_id = {row.id: row for row in points}
            self._points = tuple((row.id, row.position) for row in points)
            entries = []
            imgui.push_font(font, 15 * unit)
            try:
                for cluster in clusters:
                    label = self._bubble_text(cluster.ids)
                    measure_key = (label, unit, id(font))
                    width = self._measurements.get(measure_key)
                    if width is None:
                        width = min(218 * unit, imgui.calc_text_size(label)[0] + 76 * unit)
                        self._measurements[measure_key] = width
                    entries.append((cluster.ids, cluster.position, width))
            finally:
                imgui.pop_font()
            if len(self._measurements) > 2048:
                self._measurements.clear()
            self._bubbles = bubble_layout(tuple(entries), display, unit, obstacles=obstacles)
        theme = get_theme()
        phase = monotonic() * 4
        dl = imgui.get_background_draw_list()
        layout = self._card_layout(display, unit) if self.cards_shown() else None
        if layout is not None and not layout.fallback:
            open_card = self._draw_cards(dl, layout, unit)
            self._draw_pulse(dl, unit, theme)
            if open_card is not None:
                # The overflow card opens the full list of the parts it holds.
                self._draw_cluster(dl, ((open_card.rect[0] + open_card.rect[2]) * .5, open_card.rect[1]),
                                   open_card.ids, unit, theme, phase)
            self._draw_hover_card()
            return
        self._draw_names(dl, unit, theme, phase)

    def _card_layout(self, display: tuple[float, float], unit: float) -> CardLayout:
        """This frame's cards: kept in place while the view moves, laid out again once it settles."""
        rail = self.app.__dict__.get("_scene_asset_handle_rect")
        selection = self.app.__dict__.get("_scene_asset_selection_rect")
        detail = self.app.__dict__.get("focus_detail")
        margin = 8 * unit
        now = monotonic()
        layout = self.cards.update(
            self._points, (*selection[0], *selection[1]) if selection else None,
            (margin, margin, display[0] - margin, display[1] - margin), unit,
            obstacles=self._scene_obstacles(include_rail=False), passable=((*rail[0], *rail[1]),) if rail else (),
            projection=id(self.service.projected), now=now, reduced_motion=effects_policy.reduced_motion(),
            pinned=frozenset((detail.focus_id,)) if detail is not None and detail.focus_id else frozenset())
        if self.cards.waiting or self.cards.animating(now):
            # Nothing else may redraw once the view stops: ask for the frames that move the cards.
            self.app._tag_host_redraw()
        return layout

    def _lit(self, identifier: str) -> bool:
        return self.service.highlighted_id == identifier or self._hovered == identifier

    def _card_thumb(self, record: FocusRecord) -> PanelThumb | None:
        """The card's image once its crop is resolved and decoded."""
        crop = self.previews.crop(record)
        if not crop:
            return None
        texture = TexturePool.get_preview_tex_id(crop, max_dimension=512)
        if TexturePool.is_placeholder_tex_id(texture):
            return None
        decoded = TexturePool.get_tex(texture)
        aspect = decoded.width / max(1, decoded.height) if decoded is not None else 1.0
        return PanelThumb(texture, aspect=aspect)

    def _draw_cards(self, dl: imgui.DrawList, layout: CardLayout, unit: float) -> FocusCard | None:
        """Leaders, dots and cards; returns the overflow card whose list is open."""
        now = monotonic()
        selection = self.app.__dict__.get("_scene_asset_selection_rect")
        box = object_box((*selection[0], *selection[1]) if selection else None,
                         tuple(point for _identifier, point in self._points), unit)
        panel = self.app.agent_panel
        in_chat = {item.local_reference.get("focus_id") for item in panel._composer_reference_items(panel._session_id)}
        cards = tuple(self.cards.placed(card, now) for card in layout.cards)
        for card in cards:
            row = None if card.overflow else self._by_id.get(card.ids[0])
            if row is not None:
                draw_leader(dl, leader_path(card, row.position, box, unit), hovered=self._lit(card.ids[0]), unit=unit)
        self._draw_part_boxes(dl, unit)
        accent = imgui.get_color_u32(get_theme().palette.accent)
        for identifier, point in self._points:
            lit = self._lit(identifier)
            if lit and not self._blocked:
                # The part's area on the object, as a hovered name label shows it.
                outline = self._by_id[identifier].outline
                if len(outline) == 4:
                    for start, end in zip(outline, (*outline[1:], outline[0])):
                        dl.add_line(start, end, accent, 1.5 * unit)
            draw_focus_dot(dl, point, hovered=lit, unit=unit)
        label_hits, delete_hits = [], []
        expanded = set(self._expanded)
        open_card = None
        for card in cards:
            lo, hi = card.rect[:2], card.rect[2:]
            if card.overflow:
                draw_overflow_card(dl, lo, hi, _T("{count} more parts").format(count=len(card.ids)),
                                   hovered=self._hovered_ids == card.ids, unit=unit)
                label_hits.append((card.rect, card.ids))
                if expanded.intersection(card.ids):
                    open_card = card
                continue
            identifier = card.ids[0]
            record = self._records.get(identifier)
            if record is None:
                continue
            draw_focus_card(dl, lo, hi, name=str(record.metadata.get("label") or _T("Local reference")),
                            number=record.display_ordinal, thumb=self._card_thumb(record),
                            state=self._state(card.ids), in_chat=identifier in in_chat,
                            hovered=self._lit(identifier) and not self._blocked,
                            selected=self.service.selected_id == identifier,
                            delete_hovered=self._delete_hovered == identifier,
                            delete_pressed=self._delete_pressed == identifier and not self._delete_cancelled,
                            unit=unit)
            label_hits.append((card.rect, card.ids))
            self._card_sides[identifier] = card.side
            # The × shows only on a hovered card, and only then can it be pressed.
            if identifier in (self._hovered, self._delete_hovered, self._delete_pressed):
                delete_hits.append((focus_card_delete_rect(lo, hi, unit), identifier))
        self._hits = tuple((point, (identifier,)) for identifier, point in self._points)
        self._label_hits = tuple(label_hits)
        self._delete_hits = tuple(delete_hits)
        return open_card

    def _draw_part_boxes(self, dl: imgui.DrawList, unit: float) -> None:
        """A discovered part's 3D box on the model, drawn faintly, and lit while its card or label is hovered."""
        accent = get_theme().palette.accent
        for identifier, _point in self._points:
            box = self._by_id[identifier].__dict__.get("box", ())
            if len(box) != 8:
                continue
            lit = self._lit(identifier) and not self._blocked
            # At rest the box reads at a glance without hiding the model; hovering its card or label lights it.
            draw_scene_box(dl, box, SceneBoxStyle(accent, edge_alpha=.9 if lit else .5, fill_alpha=.12 if lit else .04,
                                                  width=2. if lit else 1.4, brackets=lit), unit=unit)

    def _draw_names(self, dl: imgui.DrawList, unit: float, theme: Theme, phase: float) -> None:
        """Each marker's name beside it; crowded ones merge into a cluster that lists them."""
        by_id = self._by_id
        self._draw_part_boxes(dl, unit)
        accent = imgui.get_color_u32(theme.palette.accent)
        hits = []
        label_hits = []
        delete_hits = []
        expanded = set(self._expanded)
        open_cluster = None
        for cluster in self._bubbles:
            ids, point, rect = cluster.ids, cluster.point, cluster.rect
            identifier = ids[0]
            focused = self.service.highlighted_id in ids or self._hovered in ids
            selected = self.service.selected_id in ids
            dl.add_circle_filled(point, 3 * unit, imgui.get_color_u32(focus_fill(focused, selected)))
            draw_focus_label(dl, rect[:2], rect[2:], self._bubble_text(ids), self.app, unit=unit,
                             hovered=focused, selected=selected, state=self._state(ids), deletable=len(ids) == 1,
                             delete_hovered=self._delete_hovered == identifier,
                             delete_pressed=self._delete_pressed == identifier and not self._delete_cancelled,
                             delete_visible=self._hovered == identifier)
            hits.append((point, ids))
            label_hits.append((rect, ids))
            if len(ids) == 1:
                delete_hits.append((focus_delete_rect(rect[:2], rect[2:], unit), identifier))
            if focused and not self._blocked:
                outline = by_id[identifier].outline
                if len(outline) == 4:
                    for start, end in zip(outline, (*outline[1:], outline[0])):
                        dl.add_line(start, end, accent, 1.5 * unit)
            if expanded.intersection(ids):
                open_cluster = cluster
        self._hits = tuple(hits)
        self._label_hits = tuple(label_hits)
        self._delete_hits = tuple(delete_hits)
        self._draw_pulse(dl, unit, theme)
        if open_cluster is not None:
            self._draw_cluster(dl, open_cluster.point, open_cluster.ids, unit, theme, phase)
        self._draw_hover_card()

    def _begin_drag(self, identifier: str) -> bool:
        """Drag a marker's part out like an asset: its crop, keeping its place on the object."""
        record = self._records.get(identifier)
        payload = focus_part_payload(record, self.previews.crop(record)) if record is not None else None
        return payload is not None and self.app.asset_drag.begin(payload, source_owner=_DRAG_OWNER) is not False

    def _draw_hover_card(self) -> None:
        """The part's card after a short rest on one marker, as a chat @reference shows it.

        Not while a button is held, a drag runs or the view has just moved, and
        not while sampling, where the pointer label already names the marker.
        """
        projected = id(self.service.projected)
        if projected != self._view_moved[0]:
            self._view_moved = (projected, monotonic())
        identifier = self._hovered if len(self._hovered_ids) == 1 else ""
        record = self._records.get(identifier) if identifier else None
        if record is None or self._blocked or self.app.asset_drag.payload is not None:
            return
        # Resolving the crop on hover also prepares the marker for a drag.
        crop = self.previews.crop(record)
        if (not crop or self.app.local_references.scene_picking or self._expanded
                or monotonic() - self._view_moved[1] < _NAVIGATION_SETTLE
                or any(imgui.is_mouse_down(button) for button in (imgui.MouseButton.LEFT, imgui.MouseButton.RIGHT,
                                                                   imgui.MouseButton.MIDDLE))):
            return
        rect = next((rect for rect, ids in self._label_hits if identifier in ids), None)
        if rect is None:
            return
        panel = self.app.agent_panel
        in_chat = any(item.local_reference.get("focus_id") == identifier
                      for item in panel._composer_reference_items(panel._session_id))
        # A card's preview opens on its outer side, away from the object.
        preferred = "LEFT" if self._card_sides.get(identifier) == "L" else "RIGHT"
        draw_part_hover(self.app, focus_hover_media(record, crop, in_chat=in_chat),
                        anchor=HoverRect(rect[:2], rect[2:]), preferred=preferred)

    def _draw_pulse(self, dl: imgui.DrawList, unit: float, theme: Theme) -> None:
        identifier, started = self._pulse
        elapsed = monotonic() - started
        if not identifier or elapsed > 1.6:
            return
        row = self._by_id.get(identifier)
        if row is None:
            return
        accent = theme.palette.accent
        if effects_policy.reduced_motion():
            # A steady ring for the same time instead of an expanding one.
            dl.add_circle(row.position, 14 * unit, imgui.get_color_u32((*accent[:3], .9)), 0, 2 * unit)
            return
        for offset in (0.0, .5):
            phase = (elapsed - offset) / 1.1
            if 0.0 <= phase <= 1.0:
                color = imgui.get_color_u32((*accent[:3], .9 * (1.0 - phase)))
                dl.add_circle(row.position, (6 + 22 * phase) * unit, color, 0, 2 * unit)

    def _state(self, identifiers: tuple[str, ...]) -> str:
        states = {self._records[key].metadata.get("focus_state", "ready") for key in identifiers if key in self._records}
        return next((value for value in ("failed", "invalid", "recognizing", "preparing") if value in states), "ready")

    def _bubble_text(self, identifiers: tuple[str, ...]) -> str:
        if len(identifiers) > 1:
            return f"{len(identifiers)} · {_T('Local reference')}"
        row = self._records.get(identifiers[0])
        return self._label(row) if row else _T("Local reference")

    @staticmethod
    def _label(record: FocusRecord) -> str:
        label = record.metadata.get("label", _T("Local reference"))
        return f"#{record.display_ordinal} · {label}"

    def _draw_cluster(self, dl: imgui.DrawList, point: tuple[float, float],
                      identifiers: tuple[str, ...], unit: float, theme: Theme, phase: float) -> None:
        layout = cluster_page(point, len(identifiers), self._page, tuple(imgui.get_io().display_size), unit,
                              obstacles=self._scene_obstacles())
        self._page, self._panel_rect = layout.page, layout.rect
        lo, hi = layout.rect[:2], layout.rect[2:]
        dl.add_rect_filled(lo, hi, imgui.get_color_u32(focus_fill()), 10 * unit)
        hits = []
        dl.push_clip_rect(lo, hi, True)
        try:
            for rect, key in zip(layout.rows, identifiers[layout.offset:]):
                row = self._records.get(key)
                label = self._label(row) if row else _T("Local reference")
                draw_focus_label(dl, rect[:2], rect[2:], label, self.app, unit=unit,
                    hovered=self._hovered == key, selected=self.service.selected_id == key, state=self._state((key,)),
                    deletable=True, delete_hovered=self._delete_hovered == key,
                    delete_pressed=self._delete_pressed == key and not self._delete_cancelled)
                hits.append((focus_delete_rect(rect[:2], rect[2:], unit), "delete", key))
                hits.append((rect, "reuse", key))
            for rect, action, label in ((layout.previous, "previous", "Previous page"),
                                        (layout.next, "next", "Next page")):
                if rect is not None:
                    draw_focus_label(dl, rect[:2], rect[2:], _T(label), self.app, unit=unit,
                                     hovered=self._pressed_control == action)
                    hits.append((rect, action, ""))
        finally:
            dl.pop_clip_rect()
        self._panel_hits = tuple(hits)

    def draw_preview(self, image_rect: tuple[float, float, float, float], *, source_path: str = "",
                     asset_id: str = "", session_id: str = "", source_object_id: str = "",
                     visible_uv: tuple[float, float, float, float] = (0., 0., 1., 1.), video_frame: int = -1,
                     focus_ids: tuple[str, ...] | None = None, sampling_active: bool = False,
                     gesture_active: bool = False) -> int:
        """Use inside the existing enlarged image preview, after its image draw."""
        self._preview_event_blocked = False
        self._sync()
        rows = self.service.records_for(source_path=source_path, asset_id=asset_id,
                                        session_id=session_id, source_object_id=source_object_id)
        if focus_ids is not None:
            requested = set(focus_ids)
            rows = tuple(row for row in rows if row.id in requested)
        unit = ui_unit(self.app.screen_scale)
        dl = imgui.get_window_draw_list()
        font = self.app.font_manager.heavy_font or self.app.font_manager.bold_font or imgui.get_font()
        cache_key = (id(self.service.snapshot), image_rect, source_path, asset_id, session_id,
                     source_object_id, visible_uv, video_frame, focus_ids, unit, id(font))
        count = 0
        entries = []
        for row in rows:
            metadata = row.metadata
            if metadata.get("source_kind") == "video" and metadata.get("video_frame") != video_frame:
                continue
            point = normalize_point(metadata.get("point")) or normalize_point(metadata.get("anchor", {}).get("image_point"))
            if point is None:
                continue
            position = preview_position(tuple(point), image_rect, visible_uv=visible_uv)
            if position is None:
                continue
            count += 1
            if cache_key != self._preview_key:
                text = self._label(row)
                measure_key = (text, unit, id(font))
                width = self._measurements.get(measure_key)
                if width is None:
                    imgui.push_font(font, 15 * unit)
                    try:
                        width = min(218 * unit, imgui.calc_text_size(text)[0] + 76 * unit)
                    finally:
                        imgui.pop_font()
                    self._measurements[measure_key] = width
                entries.append(((row.id,), (position[0] - image_rect[0], position[1] - image_rect[1]), width))
        if cache_key != self._preview_key:
            self._preview_key = cache_key
            self._preview_bubbles = bubble_layout(tuple(entries), image_rect[2:], unit)
        delete_hits, body_hits = [], []
        for bubble in self._preview_bubbles:
            ids = bubble.ids
            position = (bubble.point[0] + image_rect[0], bubble.point[1] + image_rect[1])
            rect = (bubble.rect[0] + image_rect[0], bubble.rect[1] + image_rect[1],
                    bubble.rect[2] + image_rect[0], bubble.rect[3] + image_rect[1])
            hovered = mouse_hovering_rect(rect[:2], rect[2:])
            delete_rect = focus_delete_rect(rect[:2], rect[2:], unit)
            delete_hovered = len(ids) == 1 and mouse_hovering_rect(delete_rect[:2], delete_rect[2:])
            selected = self.service.selected_id in ids
            dl.add_circle_filled(position, 3 * unit, imgui.get_color_u32(focus_fill(hovered, selected)))
            draw_focus_label(dl, rect[:2], rect[2:], self._bubble_text(ids), self.app, unit=unit,
                             hovered=hovered, selected=selected, state=self._state(ids), deletable=len(ids) == 1,
                             delete_hovered=delete_hovered,
                             delete_pressed=self._preview_delete_pressed == ids[0] and not self._preview_delete_cancelled,
                             delete_visible=hovered)
            if len(ids) == 1:
                delete_hits.append((delete_rect, ids[0]))
            body_hits.append((rect, ids))
            if hovered:
                self.service.highlight(ids[0])
                request_item_tooltip(_T("Delete focus") if delete_hovered else self._bubble_text(ids))
        self._preview_body_hits, self._preview_delete_hits = tuple(body_hits), tuple(delete_hits)
        popup_open = self._draw_preview_choices(unit, sampling_active=sampling_active, gesture_active=gesture_active)
        if not popup_open:
            self._handle_preview_pointer(delete_hits, body_hits, sampling_active=sampling_active,
                                         gesture_active=gesture_active)
        return count

    def _handle_preview_pointer(self, delete_hits: list, body_hits: list, *,
                                 sampling_active: bool = False, gesture_active: bool = False,
                                 in_popup: bool = False) -> None:
        """Only a full click owns a bubble; pointer exit permanently cancels X."""
        key = next((key for rect, key in delete_hits if mouse_hovering_rect(
            rect[:2], rect[2:], allow_when_blocked_by_active_item=True)), "")
        body = next(((rect, ids) for rect, ids in body_hits if mouse_hovering_rect(
            rect[:2], rect[2:], allow_when_blocked_by_active_item=True)), None)
        ids = body[1] if body is not None else ()
        clicked = imgui.is_mouse_clicked(imgui.MouseButton.LEFT)
        released = imgui.is_mouse_released(imgui.MouseButton.LEFT)
        down = imgui.is_mouse_down(imgui.MouseButton.LEFT)
        if self._preview_delete_pressed:
            self._preview_event_blocked = True
            if key != self._preview_delete_pressed:
                self._preview_delete_cancelled = True
            if released or (not down and not clicked):
                identifier, self._preview_delete_pressed = self._preview_delete_pressed, ""
                if released and not self._preview_delete_cancelled and key == identifier:
                    self.service.request("delete", identifier)
                self._preview_delete_cancelled = False
            return
        if key and clicked and not gesture_active:
            self._preview_delete_pressed = key
            self._preview_delete_cancelled = False
            self._preview_pressed = ()
            self._preview_event_blocked = True
            imgui.consume_io_mouse_clicked(imgui.MouseButton.LEFT)
            return
        if sampling_active or gesture_active:
            self._preview_pressed = ()
            return
        if self._preview_pressed:
            self._preview_event_blocked = True
            if ids != self._preview_pressed or key:
                self._preview_press_cancelled = True
            if released or (not down and not clicked):
                wanted, self._preview_pressed = self._preview_pressed, ()
                if released and not self._preview_press_cancelled and ids == wanted:
                    if len(ids) > 1:
                        self._preview_ids, self._preview_page = ids, 0
                        imgui.open_popup("##FocusPreviewChoices")
                    else:
                        self.service.request("reuse", ids[0])
                        if in_popup:
                            imgui.close_current_popup()
            return
        if ids and clicked:
            self._preview_pressed = ids
            self._preview_press_cancelled = False
            self._preview_event_blocked = True
            imgui.consume_io_mouse_clicked(imgui.MouseButton.LEFT)
        elif ids and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
            if len(ids) > 1:
                self._preview_ids, self._preview_page = ids, 0
                imgui.open_popup("##FocusPreviewChoices")
            else:
                self.service.request("inspect", ids[0], anchor=body[0])
            self._preview_event_blocked = True
            imgui.consume_io_mouse_clicked(imgui.MouseButton.RIGHT)

    def _draw_preview_choices(self, unit: float, *, sampling_active: bool = False,
                              gesture_active: bool = False) -> bool:
        display_w, display_h = imgui.get_io().display_size
        imgui.set_next_window_size((min(272 * unit, max(1., display_w - 16 * unit)), 0.), imgui.Cond.ALWAYS)
        imgui.set_next_window_size_constraints((1., 1.),
            (max(1., display_w - 16 * unit), max(1., display_h - 16 * unit)))
        imgui.push_style_var(imgui.StyleVar.POPUP_BORDER_SIZE, 0.)
        imgui.push_style_color(imgui.Col.POPUP_BG, focus_fill())
        if not imgui.begin_popup("##FocusPreviewChoices"):
            imgui.pop_style_color()
            imgui.pop_style_var()
            return False
        try:
            self._preview_event_blocked = True
            start = self._preview_page * 6
            delete_hits, body_hits = [], []
            row_width = max(1., min(248 * unit, imgui.get_content_region_avail()[0]))
            for key in self._preview_ids[start:start + 6]:
                if key not in self._records:
                    continue
                imgui.dummy((row_width, 32 * unit))
                lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
                rect = focus_delete_rect(lo, hi, unit)
                delete_hovered = mouse_hovering_rect(rect[:2], rect[2:])
                draw_focus_label(imgui.get_window_draw_list(), lo, hi, self._label(self._records[key]), self.app,
                    unit=unit, hovered=mouse_hovering_rect(lo, hi), selected=self.service.selected_id == key,
                    state=self._state((key,)), deletable=True, delete_hovered=delete_hovered,
                    delete_pressed=self._preview_delete_pressed == key and not self._preview_delete_cancelled)
                delete_hits.append((rect, key))
                body_hits.append(((*lo, *hi), (key,)))
                if delete_hovered:
                    request_item_tooltip(_T("Delete focus"))
            for label, offset, visible in (("Previous page", -1, start > 0),
                                           ("Next page", 1, start + 6 < len(self._preview_ids))):
                if not visible:
                    continue
                clicked = imgui.invisible_button("##preview-focus-" + label, (row_width, 30 * unit))
                lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
                draw_focus_label(imgui.get_window_draw_list(), lo, hi, _T(label), self.app,
                                 unit=unit, hovered=imgui.is_item_hovered())
                if clicked:
                    self._preview_page += offset
            # The choice popup is an explicit UI surface, so its rows remain
            # usable while the image underneath is in sampling mode.
            self._handle_preview_pointer(delete_hits, body_hits, in_popup=True)
        finally:
            imgui.end_popup()
            imgui.pop_style_color()
            imgui.pop_style_var()
        return True

    def shutdown(self) -> None:
        self._hits = ()
        self._hovered_ids = ()
        self._panel_hits, self._panel_rect = (), None
        self._records.clear()
        self._snapshot = None
        self._label_hits = self._bubbles = self._preview_bubbles = ()
        self._delete_hits = ()
        self._delete_pressed = self._delete_hovered = self._preview_delete_pressed = ""
        self._preview_pressed = ()
        self._preview_event_blocked = False
        self._preview_body_hits = self._preview_delete_hits = ()
        self._measurements.clear()
        self._points = ()
        self._card_sides = {}
        self.cards.reset()
