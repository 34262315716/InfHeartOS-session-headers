"""Contextual action hand: native events own gestures, TIMER owns execution.

The hand presents compatible actions backed by existing generation services. It never sends
a request while hovering and never uses the live selection after a cast.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from types import SimpleNamespace
import time

from slimgui import imgui

from ..gui.panel_header import PanelHeaderState, draw_panel_header, PanelHeaderAction

from ..gui.action_card_layout import CardPointer, action_card_layout, contains, dragged_card_layout, mix_rect, snap_rect
from ..gui.activity_island_motion import metrics as island_metrics
from ..gui.action_list_layout import action_list_layout
from ..gui.app.themes import get_theme
from ..gui.task_status_text import task_state_text
from .. import task_status
from ..gui.app.themes.base import Color, Theme
from ..gui.app.scroll_input import ScrollEvent, scroll_delta
from ..gui import effects_policy
from ..gui.feedback_policy import focus_enabled
from ..gui.control_glyphs import draw_control_glyph
from ..gui.app.style_scopes import push_shell_window, push_text_input
from ..gui.overlay_manager import OverlayLevel
from ..gui.paint import BoxStyle, paint_box, draw_circle, draw_circle_filled, draw_smooth_rect_filled
from ..gui.scene_surfaces import draw_control_tile, draw_scene_icon, scene_label, scene_button, draw_framed_surface
from ..gui.settings_surfaces import draw_settings_selection_rim
from ..gui.tooltip import request_item_tooltip
from ..gui.texture import TexturePool
from ..gui.widgets import CustomWidgets, mouse_hovering_rect
from ..audio.sound_manager import SoundManager
from ..gui.window_bounds import get_scene_content_rect
from ...i18n import _T
from ...logger import logger


_ART_DIR = Path(__file__).resolve().parents[3] / "assets" / "illustrations" / "cards"
_LEGACY_MINT = (162 / 255, 213 / 255, 207 / 255, 1.)
_TEXT = (239 / 255, 239 / 255, 235 / 255, 1.)
_MUTED = (170 / 255, 176 / 255, 176 / 255, 1.)
_INK = (37 / 255, 38 / 255, 37 / 255, 1.)
_DANGER = (.91, .43, .37, 1.)
_OWNERS = ("scene:action-card", "scene:action-card-task", "scene:action-card-settings", "scene:action-card-versions", "scene:action-card-tasks", "scene:action-card-toggle", "scene:card-context", "scene:card-receipt", "scene:card-drop-confirm", "scene:card-context-panel")
_IDLE = frozenset({"idle"})
_WINDOW_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
                 | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_BACKGROUND
                 | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
                 | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_NAV_FOCUS)
_POINTER_WINDOW_FLAGS = _WINDOW_FLAGS | imgui.WindowFlags.NO_NAV_INPUTS
_TARGET_HOVERED_FLAGS = imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM | imgui.HoveredFlags.CHILD_WINDOWS
_POINTER_ONLY_WINDOWS = frozenset({"scene:action-card", "scene:card-context", "scene:card-context-panel"})
_NAVIGATION = frozenset({"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELINMOUSE", "WHEELOUTMOUSE",
                        "WHEELLEFTMOUSE", "WHEELRIGHTMOUSE",
                        "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE", "MOUSESMARTZOOM", "NDOF_MOTION"})
_PHASE_LABELS = {
    "idle": "Drag onto an asset, or click to use the selection",
    "preparing": "Preparing the model reference", "quoting": "Checking the total price",
    "queued": "Queued",
    "confirm": "Ready to cast", "image_running": "Generating the image",
    "video_running": "Generating the video",
    "model_preparing": "Preparing the refined image", "model_quoting": "Checking the model price",
    "model_running": "Generating the refined model", "ready": "Your new version is ready",
    "preview": "Compare model versions", "cancelled": "Card returned to your hand",
    "error": "This cast needs attention", "uncertain": "Checking submission status",
}


class ActionCardsUI:
    """Expose ImGui rectangles and a raw-Blender-event gesture boundary.

    Host calls ``poll`` from its TIMER, ``draw`` from its frame, and routes
    ``handle_event`` before viewport placement/asset dragging. Buttons are
    ordinary ImGui controls and only enqueue actions; a card press is handled
    exclusively by the native gesture below.
    """

    def __init__(self, app, service=None):
        self.app = app
        self._header_state = PanelHeaderState()
        if service is None:
            from ..cards.service import CardService
            service = CardService(app)
        self.service = service
        self._closed = False
        self._queue = deque()
        self._pending_snapshots = {}
        self._pointer = CardPointer()
        self._position = None
        self._event_mouse = None
        self._press_object = None
        self._press_card = None
        self._press_use = None
        self._press_scene = None
        self._press_spending_policy = None
        self._selection_object = None
        self._selection_key = None
        self._version_available = False
        self._selection_visible = False
        self._cards = ()
        self._offset = 0
        self._scroll_remainder = 0.0
        self._scroll_time = 0.0
        self._press_card_id = "preserve_refine"
        self._press_card_rect = None
        self._drag_started = 0.
        self._return_started = 0.
        self._return_origin = self._return_target = None
        self._return_card_id = ""
        self.card_rects = {}
        self.hand_rect = None
        self.selection_enabled = False
        self.selection_reason = "Select a model to use this card"
        self.selection_label = ""
        self._target_object = None
        self._target_use = None
        self._asset_target = None
        self._prompt_target = None
        self.target_name = ""
        self.target_reason = "Drop onto a compatible asset"
        self.target_rect = None
        self.target_enabled = False
        self._notice = ""
        self._notice_until = 0.
        self._next_poll = 0.
        self._next_pick = 0.
        self._hover = {}
        self._hovered = ""
        self._last_frame = time.monotonic()
        self._settings_open = False
        self._task_hidden = True
        self._task_list_open = False
        self._viewed_task_id = ""
        from ..cards.activity import CardActivityTracker
        self._activity_tracker = CardActivityTracker(translate=_T)
        self._announced_tasks = set()
        self.activity_control_rects = {}
        self._retired_cancelled_ids = set()
        self._asset_drag_hidden = False
        self._welcome_hidden = False
        self._task_signature = ()
        self.task_rects = {}
        self.task_bar_rect = None
        self._settings = {"enabled": True, "fast_cast": False, "credit_limit": 0, "reduced_motion": False,
                          "tray_tab": "context", "tray_collapsed": False}
        self._spending = dict(mode="safe", limit=0., spent=0., reserved=0., remaining=0., account_valid=True)
        self._credit_limit_draft = 0.
        self._credit_limit_dirty = False
        self._control_pressed = False
        self._navigation_active = False
        self._escape_owned = False
        self.card_rect = self.confirmation_rect = self.preview_rect = None
        self.drag_indicator_rect = None
        self.control_rects = {}
        self.rects = ()
        self._layout = None
        self._context_ui = None
        self._destination_kind = None
        self._panel_navigation = None
        self._panel_destination = None
        self._drop_task_ids = deque()
        self._drop_seen_confirm = set()
        self.drop_confirmation_rect = None
        self._details_press = False

    @staticmethod
    def _card_accent() -> Color:
        theme = get_theme()
        return theme.palette.accent if theme.name == "neon" else _LEGACY_MINT

    @staticmethod
    def _card_text_accent() -> Color:
        theme = get_theme()
        return theme.palette.accent_hovered if theme.name == "neon" else _LEGACY_MINT

    @staticmethod
    def _primary_colors(theme: Theme, *, enabled: bool, hovered: bool, active: bool) -> tuple[Color, Color]:
        if theme.name == "neon":
            button = theme.controls.buttons.primary
            if not enabled:
                return button.fill.disabled, button.label.disabled
            if active:
                return button.fill.pressed, button.label.pressed
            if hovered:
                return button.fill.hovered, button.label.hovered
            return button.fill.normal, button.label.normal
        return (_LEGACY_MINT, (.09, .17, .14, 1.)) if enabled else ((.30, .35, .33, 1.), _MUTED)

    @property
    def dragging(self):
        return self._pointer.dragging

    @property
    def navigating(self):
        return self._navigation_active

    @property
    def owns_pointer(self):
        return self._pointer.owns_release or self._control_pressed

    @property
    def visible(self):
        return bool(self.rects)

    @property
    def control_row_rect(self):
        """The bottom row (deck, suggestions, card pool, results); the windows it opens stay above it."""
        context_ui = self._context_ui
        return context_ui.header_rect if context_ui is not None else None

    @property
    def surfaces_suppressed(self) -> bool:
        return self._asset_drag_hidden or self._welcome_hidden

    @property
    def visible_card_ids(self):
        return tuple(self.card_rects)

    @property
    def activity_statuses(self):
        if self._closed:
            return ()
        from ..cards.activity import card_activity_status
        tracker = getattr(self, "_activity_tracker", None)
        if tracker is None:
            return ()
        return tuple(value for task in self.service.tasks if (value := card_activity_status(task, tracker)) is not None)

    def acknowledge_activity(self, task_id, *, attempt=None):
        identifier = str(task_id).removeprefix("action_card:")
        task = self.service.get_task(identifier)
        if task is None or (attempt is not None and getattr(task, "activity_attempt", 1) != attempt):
            return False
        tracker = getattr(self, "_activity_tracker", None)
        return tracker.acknowledge(identifier) if tracker else False

    def activity_is_read(self, task_id):
        tracker = getattr(self, "_activity_tracker", None)
        return tracker.is_read(str(task_id).removeprefix("action_card:")) if tracker else False

    @property
    def activity_status(self):
        values = self.activity_statuses
        selected = getattr(self.service, "selected_task_id", "")
        return next((item for item in values if item["id"] == selected), values[-1] if values else None)

    @property
    def viewed_task_id(self):
        return self._viewed_task_id

    def _viewed_task(self):
        return self.service.get_task(self._viewed_task_id) if self._viewed_task_id else None

    @staticmethod
    def _cancelled_and_finished(task):
        return task.phase == "cancelled" and bool(task.finished_at) and not task.engine.busy

    def _quick_tasks(self):
        return tuple(task for task in self.service.tasks if not self._cancelled_and_finished(task))

    @property
    def active_task_count(self):
        return sum(task.phase not in {"idle", "ready", "preview", "error"} and not self._cancelled_and_finished(task)
                   for task in self.service.tasks)

    @property
    def has_unseen_results(self):
        tracker = getattr(self, "_activity_tracker", None)
        return bool(tracker and any(tracker.unread(task.id) for task in self.service.tasks))

    def _observe_tasks(self):
        # This runs on TIMER; island drawing only consumes these snapshots.
        from ..cards.activity import CardActivityTracker
        if not hasattr(self, "_activity_tracker"):
            self._activity_tracker = CardActivityTracker(translate=_T)
            self._announced_tasks = set()
        self._activity_tracker.observe(self.service.tasks)
        island = getattr(self.app, "activity_island", None)
        for task in self.service.tasks:
            identity = (task.id, getattr(task, "activity_attempt", 1))
            if identity not in self._announced_tasks:
                self._announced_tasks.add(identity)
                arrive = getattr(island, "arrive_card_task", None)
                if callable(arrive):
                    rect = self._press_card_rect or self.card_rect
                    origin = (rect[0] + rect[2] / 2, rect[1] + rect[3] / 2) if rect else None
                    arrive(task.id, origin=origin)
            attention = (identity, task.phase)
            if task.phase in {"confirm", "error", "uncertain"}:
                if attention not in self._drop_seen_confirm:
                    self._drop_seen_confirm.add(attention)
                    reveal = getattr(island, "reveal_card_task", None)
                    if callable(reveal):
                        reveal(task.id, attention=True)
            else:
                self._drop_seen_confirm = {value for value in self._drop_seen_confirm if value[0] != identity}

    def reveal_activity(self, identifier=""):
        if self._closed:
            return False
        identifier = str(identifier).removeprefix("action_card:")
        island = getattr(self.app, "activity_island", None)
        if island is None:
            return False
        if identifier:
            return island.reveal_card_task(identifier)
        island.toggle_tasks()
        return True

    def _asset_drag_suppressed(self):
        controller = getattr(self.app, "asset_drag", None)
        return bool(controller and (getattr(controller, "payload", None) is not None or getattr(controller, "blocked", False)))

    def sync_asset_drag_visibility(self) -> None:
        """Compatibility boundary called by the shared asset-drag controller."""
        self.sync_surface_visibility()

    def sync_surface_visibility(self) -> None:
        """Pause card surfaces for a drag or welcome layer; keep tasks running."""
        asset_hidden = self._asset_drag_suppressed()
        welcome_hidden = self.app.welcome_hub.visible
        if asset_hidden == self._asset_drag_hidden and welcome_hidden == self._welcome_hidden:
            return
        entering_welcome = welcome_hidden and not self._welcome_hidden
        context_ui = self._context_ui
        # Internal drags expose one destination dock. Native OS drops arrive
        # at release and may still target the context surface already visible.
        controller = self.app.asset_drag
        external = getattr(controller, "_external_position", None) is not None
        self._asset_context_visible = bool(asset_hidden and external and not welcome_hidden and context_ui
                                           and context_ui.rects and context_ui.tab == "context"
                                           and not context_ui.collapsed)
        self._asset_context_geometry = context_ui.layout_snapshot if self._asset_context_visible else None
        self._asset_drag_hidden = asset_hidden
        self._welcome_hidden = welcome_hidden
        if entering_welcome:
            # Drain the interrupted gesture without casting through the hub.
            self.cancel_drag(animate=False)
        self._clear_return()
        self._hovered = ""
        self._hover.clear()
        self._clear_geometry()
        # Selection may have changed at the drop destination. Force the next
        # TIMER sample without changing the user's visibility or detail choice.
        self._next_poll = 0.
        self._selection_key = None
        self._redraw()

    def hit_test(self, position):
        return any(contains(rect, position) for rect in self.rects)

    def _config(self):
        return getattr(getattr(getattr(self.app, "agent_panel", None), "service", None), "config", None)

    def _read_settings(self):
        was_enabled = bool(self._settings["enabled"])
        getter = getattr(self._config(), "action_card_settings", None)
        if callable(getter):
            self._settings.update(getter())
        if was_enabled and not self._settings["enabled"]:
            self._withdraw_switched_off()
        if not self._credit_limit_dirty:
            self._credit_limit_draft = float(self._settings.get("spending_limit", self._settings.get("credit_limit", 0)))

    def _withdraw_switched_off(self) -> None:
        """The card switch withdraws every viewport card surface; tasks stay in the island."""
        self.cancel_drag()
        self._settings_open = False
        workspace = self.app.__dict__.get("card_workspace")
        if workspace is not None and workspace.pending_action is not None:
            # Nothing can complete a pending input once its tray is gone.
            workspace.cancel_pending()

    def hide_cards(self) -> None:
        """Turn the card surfaces off from the tray; Display and Settings share the switch."""
        self._enqueue(self._turn_off_cards)

    def _turn_off_cards(self) -> None:
        self._set_settings(enabled=False)
        self.app.push_info_message(
            _T("Action cards hidden. Turn them back on from Display in the sidebar or in Settings."))

    def show_tray_tab(self, tab: str) -> None:
        """A companion level opens its tray tab now, not only in the next session."""
        self._settings.update(tray_tab=tab, tray_collapsed=False)
        if self._context_ui is not None:
            self._context_ui.tab = tab
            self._context_ui.collapsed = False
        self._redraw()

    def remember_tray(self, tab: str, collapsed: bool) -> None:
        """Keep the tray's explicit tab and collapse choice for the next session."""
        if (self._settings["tray_tab"], self._settings["tray_collapsed"]) == (tab, collapsed):
            return
        self._settings.update(tray_tab=tab, tray_collapsed=collapsed)
        self._enqueue(self._save_tray, tab, collapsed)

    def _save_tray(self, tab: str, collapsed: bool) -> None:
        self._set_settings(tray_tab=tab, tray_collapsed=collapsed)

    def _refresh_spending(self):
        reader = getattr(self.service, "spending_status", None)
        if callable(reader):
            status = reader()
            if status != self._spending:
                self._spending = dict(status)
                self._redraw()

    def _set_settings(self, **changes):
        was_enabled = bool(self._settings["enabled"])
        self._settings.update(changes)
        if was_enabled and not self._settings["enabled"]:
            self._withdraw_switched_off()
        setter = getattr(self._config(), "set_action_card_settings", None)
        if callable(setter):
            setter(**changes)
        # Legacy callers remain explicit user actions; polling only reads.
        if "fast_cast" in changes or "credit_limit" in changes:
            self._credit_limit_draft = float(self._settings.get("credit_limit", 0))
            self._set_spending_mode("authorized" if self._settings.get("fast_cast") else "safe")

    def _reason(self, objects, card_id=None):
        workspace = getattr(self.app, "card_workspace", None)
        card = self._card(card_id or self._press_card_id) if workspace and workspace.library else None
        if card is not None and card.kind != "generation":
            if card.kind == "prompt":
                return "Drop a prompt card into a text input"
            if card.kind == "agent":
                return "Click this card to send its task to Agent Mode"
            if card.kind == "workflow":
                return "Click to review this multi-step card"
            if card.kind == "image_edit":
                return workspace.image_edit_reason(card, objects=objects)
            from ..cards.local_actions import compatibility_reason
            return compatibility_reason(self.app.context, card.action_id, targets=objects)
        from ..cards.definitions import compatibility_reason
        return compatibility_reason(objects, (getattr(card, "action_id", "") if card is not None else "") or card_id or self._press_card_id, scene=self.app.context.scene)

    def _card(self, card_id):
        frozen = getattr(self, "_press_card", None)
        if self._pointer.active and frozen is not None and frozen.id == card_id:
            return frozen
        workspace = getattr(self.app, "card_workspace", None)
        if workspace is not None and workspace.library is not None:
            return workspace.library.get_card(card_id)
        from ..cards.definitions import get_card
        return get_card(card_id)

    def poll(self):
        """Main-thread service work and bounded selection/target sampling."""
        if self._closed:
            return
        workspace = getattr(self.app, "card_workspace", None)
        if workspace is not None:
            workspace.poll()
        self.sync_surface_visibility()
        while self._queue:
            action, args = self._queue.popleft()
            try:
                action(*args)
                self._selection_key = None
            except Exception as error:
                logger.exception("Action card command failed")
                self._notice, self._notice_until = str(error), time.monotonic() + 8
        now = time.monotonic()
        if now >= self._next_poll:
            self._next_poll = now + .12
            try:
                self._read_settings()
                self.service.poll()
                self._refresh_spending()
                self._observe_tasks()
                signature = tuple((task.id, task.phase, task.queue_reason, task.finished_at) for task in self.service.tasks)
                if signature != self._task_signature:
                    self._task_signature = signature
                    self._redraw()
                context = self.app.context
                selected = tuple(context.selected_objects) if getattr(context, "mode", "") == "OBJECT" else ()
                from ..cards.definitions import compatible_cards
                cards = workspace.library.deck_cards() if workspace and workspace.library is not None else compatible_cards(selected, scene=context.scene)
                # Freeze slots while aiming; selection refresh must not move a
                # card out from under the pointer or replace its definition.
                if getattr(self, "_hovered", "") or getattr(getattr(self, "_pointer", None), "active", False):
                    cards = self._cards
                if tuple(card.id for card in cards) != tuple(card.id for card in self._cards):
                    self._offset = 0
                    self._redraw()
                self._cards = cards
                self._selection_visible = bool(cards)
                self.selection_enabled = bool(cards)
                self.selection_reason = "" if cards else "No compatible cards for this selection"
                self._selection_object = selected[0] if len(selected) == 1 else None
                self.selection_label = getattr(self._selection_object, "name", "")
                key = (context.scene.as_pointer(), tuple(obj.as_pointer() for obj in selected), self.service.phase)
                if key != self._selection_key:
                    self._selection_key = key
                    self._redraw()
                    checker = getattr(self.service, "has_retained_version", None)
                    self._version_available = bool(self._selection_object is not None and callable(checker) and checker(self._selection_object))
            except (ReferenceError, RuntimeError) as error:
                self._selection_object = None
                self._cards = ()
                self._selection_visible = False
                self.selection_enabled = False
                self.selection_reason = str(error)
        if self.dragging and self._event_mouse is not None and now >= self._next_pick:
            self._next_pick = now + .04
            navigation = self._panel_navigation
            if navigation is not None:
                navigation.tick(self._position, blocked=bool(getattr(getattr(self.app, "overlay_manager", None), "native_popup_active", False)))
            self._pick_target()
        if self.owns_pointer or any(task.phase not in {"idle", "ready", "preview", "error", "cancelled"} for task in self.service.tasks):
            self._redraw()

    def _enqueue(self, action, *args):
        self._queue.append((action, args))
        self._redraw()

    def _redraw(self) -> None:
        try:
            self.app._tag_host_redraw()
        except (AttributeError, ReferenceError, RuntimeError):
            pass

    def _position_for_event(self, event):
        position = self.app.event_imgui_mouse_position(event)
        if position is None:
            return None
        return tuple(position)

    def _blocked(self, position):
        overlay = getattr(self.app, "overlay_manager", None)
        if overlay is None:
            return False
        if overlay.native_popup_active:
            return True
        # Exclude our own hand/task when testing a scene destination. Other
        # pinned/floating panels keep their normal priority over scene picking.
        return overlay.hit_test(position, exclude_owners=_OWNERS)

    def handle_event(self, event):
        if self._closed:
            return False
        kind, value = event.type, event.value
        self.sync_surface_visibility()
        if self.surfaces_suppressed and not self.owns_pointer:
            return False
        if kind == "ESC" and self._escape_owned:
            self._escape_owned = value != "RELEASE"
            return True
        if kind == "ESC" and value == "PRESS" and self._pointer.active:
            self._escape_owned = True
            self.cancel_drag()
            return True
        if kind in {"WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELLEFTMOUSE",
                    "WHEELRIGHTMOUSE", "TRACKPADPAN"} and not self.dragging:
            position = self._position_for_event(event)
            if position is not None and (self._blocked(position) or contains(self.drop_confirmation_rect, position)
                                         or self._settings_open and contains(self.confirmation_rect, position)):
                self._scroll_remainder = 0.0
                return False
            if contains(self.hand_rect, position) and self._layout and len(self._cards) > self._layout.capacity:
                self._scroll_hand(event)
                return True
            self._scroll_remainder = 0.0
        if kind in _NAVIGATION:
            if kind == "MIDDLEMOUSE":
                self._navigation_active = value == "PRESS" and self.dragging
            return False
        if kind not in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "LEFTMOUSE", "RIGHTMOUSE"}:
            return False
        position = self._position_for_event(event)
        if position is None:
            if kind == "LEFTMOUSE" and value == "RELEASE" and self.owns_pointer:
                self._finish_panel_navigation(False)
                self._pointer.release()
                self._control_pressed = False
                self._press_object = None
                self._press_card = self._press_use = self._press_scene = None
                self._press_spending_policy = None
                self._clear_target()
                return True
            return False
        self._position = position
        self._event_mouse = (float(event.mouse_x), float(event.mouse_y))
        if self._settings_open and contains(self.confirmation_rect, position) and not self.owns_pointer:
            # Settings are ordinary ImGui controls. Let the shared pointer
            # router restore focus on press and keep its complete gesture;
            # swallowing this click here leaves keyboard capture suspended
            # after a scene click and sends typed digits to Blender instead.
            return False
        if contains(self.drop_confirmation_rect, position) and not self._pointer.active:
            # The compact quote can overlap the hand on a narrow host. Its
            # native buttons must own the event before background card hits.
            if kind == "LEFTMOUSE":
                self._control_pressed = value == "PRESS"
                return True
            if kind == "RIGHTMOUSE":
                return True
        if kind == "RIGHTMOUSE" and value == "PRESS" and self._pointer.active:
            self.cancel_drag()
            return True
        if kind == "RIGHTMOUSE" and value == "RELEASE" and self._details_press:
            self._details_press = False
            return True
        if kind == "RIGHTMOUSE" and value == "PRESS" and not self._blocked(position):
            card_id = next((key for key, rect in self.card_rects.items() if contains(rect, position)), None)
            workspace = getattr(self.app, "card_workspace", None)
            if card_id is not None and callable(getattr(workspace, "open_card_details", None)):
                self._enqueue(workspace.open_card_details, card_id)
                self._details_press = True
                return True
        if kind in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            if self._pointer.active:
                was_dragging = self.dragging
                self._pointer.move(position, threshold=8 / max(float(self.app.screen_scale), 1e-6))
                if self.dragging:
                    self._hovered = ""
                    self._hover.clear()
                    if not was_dragging:
                        self._drag_started = time.monotonic()
                        if self._panel_navigation is None:
                            from ..cards.navigation import CardPanelNavigation
                            self._panel_navigation = CardPanelNavigation(self.app)
                        self._panel_navigation.begin(self._press_card)
                        self._clear_geometry()
                self._redraw()
                return not self._navigation_active
            return False
        if kind != "LEFTMOUSE":
            return False
        if value == "PRESS":
            card_id = next((key for key, rect in self.card_rects.items() if contains(rect, position)), None)
            if self._blocked(position):
                return False
            if card_id is not None:
                workspace = getattr(self.app, "card_workspace", None)
                if not self.selection_enabled and (workspace is None or workspace.library is None):
                    self._notice, self._notice_until = self.selection_reason, time.monotonic() + 5
                    self._control_pressed = True
                    return True
                self._notice = ""
                self._notice_until = 0.
                self._press_object = self._selection_object
                self._press_card_id = card_id
                self._press_card = next((card for card in self._cards if card.id == card_id), self._card(card_id))
                self._press_scene = getattr(self.app.context, "scene", None)
                self._press_use = None
                capture_policy = getattr(self.service, "capture_spending_policy", None)
                self._press_spending_policy = capture_policy() if callable(capture_policy) else None
                if workspace is not None and workspace.library is not None:
                    prepare = getattr(workspace, "prepare_intent", workspace.prepare_use)
                    self._press_use = prepare(card_id, card=self._press_card)
                    if self._press_use is None:
                        self._press_card = self._press_scene = None
                        self._press_spending_policy = None
                        self._control_pressed = True
                        return True
                    objects = self._press_use.objects
                    self._press_object = objects[0] if len(objects) == 1 else None
                self._press_card_rect = self.card_rects[card_id]
                if self._layout:
                    index = tuple(self.card_rects).index(card_id)
                    if index < len(self._layout.cards):
                        self._press_card_rect = self._layout.cards[index]
                self._clear_return()
                self._pointer.press(position)
                return True
            if self.hit_test(position):
                # ImGui receives this event through the host. Only its button
                # return value queues a command, avoiding double submissions.
                self._control_pressed = True
                return True
        elif value == "RELEASE":
            if self._pointer.active:
                dragging = self.dragging
                if dragging:
                    self._pick_target()
                card = self._card(self._press_card_id)
                workspace = getattr(self.app, "card_workspace", None)
                if (workspace is not None and card is not None and card.kind == "local"
                        and card.action_id == "add_camera"
                        and self.app.context.scene == self._press_scene):
                    # Navigation may change the view while the card is held.
                    # The explicit release owns the camera view, not the press.
                    released = workspace.prepare_use(card.id, card=card, objects=(), allow_missing=True)
                    if released is not None:
                        self._press_use = released
                        if self._target_use is not None:
                            self._target_use = released
                if dragging and workspace is not None and card is not None and (self._task_target is not None or self._blank_target):
                    accepted = (workspace.request_task_drop(self._press_use, self._task_target)
                                if self._task_target is not None else
                                workspace.request_use(card.id, prepared=self._press_use, capture_now=True))
                    if not accepted:
                        workspace._await_input(self._press_use, self.target_reason)
                    self._finish_panel_navigation(accepted)
                    self._pointer.release()
                    self._navigation_active = False
                    self._clear_target()
                    self._press_object = None
                    self._press_card = self._press_use = self._press_scene = None
                    self._press_spending_policy = None
                    return True
                if workspace is not None and card is not None and not dragging and hasattr(workspace, "request_use"):
                    SoundManager.get_instance().play_ui_sound("button", "click", sound_key="generate")
                    workspace.request_use(card.id, prepared=self._press_use, capture_now=True)
                    self._pointer.release()
                    self._navigation_active = False
                    self._clear_target()
                    self._press_object = None
                    self._press_card = self._press_use = self._press_scene = None
                    self._press_spending_policy = None
                    return True
                if workspace is not None and card is not None and getattr(card, "kind", "generation") != "generation":
                    if not dragging:
                        SoundManager.get_instance().play_ui_sound("button", "click", sound_key="switch")
                    accepted = False
                    try:
                        if not dragging:
                            accepted = workspace.enqueue_prepared(self._press_use)
                        elif self._panel_destination is not None and self.target_enabled:
                            accepted = workspace.drop_panel(self._press_use, self._panel_destination)
                        elif card.kind == "prompt" and self._destination_kind is not None and self.target_enabled:
                            accepted = workspace.drop_destination(self._press_use, self._destination_kind)
                        elif card.kind == "prompt" and self._prompt_target is not None and self.target_enabled:
                            prepared = workspace.prepare_drop(self._press_use, prompt_target=self._prompt_target)
                            accepted = workspace.request_use(card.id, prepared=prepared, capture_now=True)
                        elif card.kind == "image_edit" and self._asset_target is not None and self.target_enabled:
                            accepted = workspace.enqueue_asset_card(card, self._asset_target.payload)
                        elif card.kind in {"local", "image_edit"} and self.target_enabled:
                            accepted = workspace.request_use(card.id, prepared=self._target_use, capture_now=True)
                    except (ReferenceError, RuntimeError, ValueError) as error:
                        self.target_reason = str(error)
                    if not accepted:
                        self._notice, self._notice_until = self.target_reason, time.monotonic() + 5
                        workspace._await_input(self._press_use, self.target_reason)
                    self._finish_panel_navigation(accepted)
                    self._pointer.release()
                    self._navigation_active = False
                    self._clear_target()
                    self._press_object = None
                    self._press_card = self._press_use = self._press_scene = None
                    self._press_spending_policy = None
                    return True
                if dragging and workspace is not None and self._asset_target is not None:
                    accepted = False
                    try:
                        if self.target_enabled:
                            accepted = workspace.enqueue_asset_card(card, self._asset_target.payload,
                                spending_policy=self._press_spending_policy)
                    except (ReferenceError, RuntimeError, ValueError) as error:
                        self.target_reason = str(error)
                    if not accepted:
                        self._notice, self._notice_until = self.target_reason, time.monotonic() + 5
                        workspace.await_asset_card(card, self._asset_target.payload, self.target_reason)
                    self._finish_panel_navigation(accepted)
                    self._pointer.release()
                    self._navigation_active = False
                    self._clear_target()
                    self._press_object = None
                    self._press_card = self._press_use = self._press_scene = None
                    self._press_spending_policy = None
                    return True
                destination = self._target_object if dragging and self.target_enabled else self._press_object if not dragging else None
                if self._press_scene is not None and self.app.context.scene != self._press_scene:
                    destination = None
                    self.target_reason = "The source scene changed; select the asset again"
                    self._notice, self._notice_until = self.target_reason, time.monotonic() + 5
                if dragging and destination is None:
                    self._notice, self._notice_until = self.target_reason, time.monotonic() + 5
                    if workspace is not None and self._press_use is not None:
                        workspace._await_input(self._press_use, self.target_reason)
                    else:
                        self._begin_card_return()
                self._pointer.release()
                self._finish_panel_navigation(destination is not None)
                self._navigation_active = False
                self._clear_target()
                if destination is not None:
                    # Freeze video frame and source view at release, before a
                    # later TIMER can advance playback or the current scene.
                    try:
                        if workspace is not None and self._press_use is not None:
                            prepared = workspace.prepare_drop(self._press_use, target_object=destination)
                            workspace.request_use(card.id, prepared=prepared, capture_now=True)
                            self._press_object = None
                            self._press_card = self._press_use = self._press_scene = None
                            self._press_spending_policy = None
                            return True
                        owner = self.app.scene_actions.service
                        snapshot = owner.capture(self.app.context, objects=(destination,))
                        self._pending_snapshots[snapshot.id] = snapshot
                        self._enqueue(self._start_snapshot, snapshot, self._press_card_id, card, self._press_spending_policy)
                    except Exception as error:
                        logger.exception("Action card source capture failed")
                        self._notice, self._notice_until = str(error), time.monotonic() + 6
                self._press_object = None
                self._press_card = self._press_use = self._press_scene = None
                self._press_spending_policy = None
                return True
            if self._pointer.owns_release:
                self._pointer.release()
                return True
            if self._control_pressed:
                self._control_pressed = False
                return True
        return False

    def _clear_target(self):
        self._task_target = None
        self._blank_target = False
        self._asset_target = None
        self._destination_kind = None
        self._panel_destination = None
        self._target_object = None
        self._target_use = None
        self._prompt_target = None
        self.target_name = ""
        self.target_reason = "Drop onto a compatible asset"
        self.target_rect = None
        self.target_enabled = False

    @staticmethod
    def asset_target_geometry(pmin: tuple[float, float], pmax: tuple[float, float]) -> tuple[tuple[float, float], tuple[float, float]] | None:
        if not imgui.is_window_hovered(_TARGET_HOVERED_FLAGS):
            return None
        draw_list = imgui.get_window_draw_list()
        lo, hi = draw_list.get_clip_rect_min(), draw_list.get_clip_rect_max()
        clipped_min = (max(lo[0], pmin[0]), max(lo[1], pmin[1]))
        clipped_max = (min(hi[0], pmax[0]), min(hi[1], pmax[1]))
        return (clipped_min, clipped_max) if clipped_min[0] < clipped_max[0] and clipped_min[1] < clipped_max[1] else None

    def _pick_target(self):
        self._clear_target()
        if self._position is None or self._event_mouse is None:
            return
        card = self._card(self._press_card_id)
        workspace = getattr(self.app, "card_workspace", None)
        overlay = getattr(self.app, "overlay_manager", None)
        if overlay is not None and overlay.native_popup_active:
            self.target_reason = "Close the popup before using this card"
            return
        if self._press_scene is not None and self.app.context.scene != self._press_scene:
            self.target_reason = "The source scene changed; select the asset again"
            return
        if workspace is not None and card is not None and "_task_drop_targets" in workspace.__dict__:
            task_target = workspace.task_drop_target_at(self._position)
            if task_target is not None:
                self._task_target = task_target
                self.target_enabled = True
                self.target_name = _T("Give this card to the hero" if task_target["executor_hero_id"] else "Add card to this task")
                self.target_reason = "Release to prepare this step"
                self.target_rect = task_target["pmin"], task_target["pmax"]
                return
        if workspace is not None and card is not None and hasattr(workspace, "asset_target_at"):
            asset = workspace.asset_target_at(self._position)
            if asset is not None:
                self._asset_target = asset
                offer = workspace.asset_card_offer(card, asset.payload)
                self.target_name = asset.label or asset.payload.label or _T("Asset")
                self.target_reason = asset.reason or offer.reason or _T(offer.label).format(count=offer.count)
                self.target_enabled = offer.accepts and not asset.reason
                self.target_rect = asset.pmin, asset.pmax
                return
        navigation = self._panel_navigation
        panel = navigation.target_at(self._position) if navigation is not None else None
        if panel is not None and not bool(getattr(getattr(self.app, "overlay_manager", None), "native_popup_active", False)):
            from ..cards.navigation import panel_kind
            self._panel_destination = panel_kind(panel)
            self.target_enabled = True
            self.target_name = _T("Release to use in {panel}").format(panel=_T({"genesis": "Agent Mode", "image": "Image", "video": "Video", "model": "Model"}[self._panel_destination]))
            self.target_reason = "Hold to open this panel"
            lo, hi, _ = navigation.targets[panel]
            self.target_rect = lo, hi
            return
        if workspace is not None and card is not None and getattr(card, "kind", "generation") == "prompt":
            context_ui = getattr(self, "_context_ui", None)
            destination = context_ui.destination_at(self._position) if context_ui else None
            if destination:
                self._destination_kind = destination
                self.target_enabled = True
                self.target_name = _T({"genesis": "Agent Mode draft", "image": "Image prompt", "video": "Video prompt", "model": "Model prompt"}[destination])
                self.target_reason = "Release to insert editable text"
                self.target_rect = self._ends(context_ui.destination_rects[destination])
                return
            target = workspace.prompt_at(self._position)
            overlay = getattr(self.app, "overlay_manager", None)
            if target is not None and not workspace.hit_test(self._position) and not bool(overlay and overlay.native_popup_active):
                if getattr(card, "source", "") == "command" and target.key[0] != "genesis":
                    self.target_reason = "This command belongs in the Agent Mode input"
                    return
                self._prompt_target = target
                self.target_enabled = True
                self.target_name = _T("Fill draft") + " · " + target.label
                self.target_reason = "Release to insert editable text"
                self.target_rect = target.rect
            else:
                if not self._blocked(self._position):
                    self._blank_target = True
                    self.target_enabled = True
                    self.target_name = _T("Choose input")
                    self.target_reason = "Release to choose where this card goes"
                else:
                    self.target_reason = "Drop a prompt card into a text input"
            return
        if self.hit_test(self._position) or self._blocked(self._position):
            self.target_reason = "Drop onto an asset in the scene"
            return
        context = self.app.context
        if getattr(context, "mode", "") != "OBJECT":
            self.target_reason = "Switch to Object Mode to use this card"
            return
        safe = get_scene_content_rect(self.app)
        if not (safe.x_min <= self._position[0] < safe.x_max and safe.y_min <= self._position[1] < safe.y_max):
            return
        if workspace is not None and card is not None and card.kind in {"agent", "workflow", "preset"}:
            self._blank_target = True
            self.target_enabled = True
            self.target_name = _T("Prepare card")
            self.target_reason = "Release to prepare this step"
            return
        if card is not None and getattr(card, "kind", "") == "local" and card.action_id == "add_camera":
            try:
                self._target_use = workspace.prepare_drop(self._press_use)
                self.target_enabled = True
                self.target_name = _T("Create a camera from the current view")
                self.target_reason = "Release to use this card"
            except (ReferenceError, RuntimeError, ValueError) as error:
                self.target_reason = str(error)
            return
        from ...utils.move_event import ray_cast
        from ..gui.asset_drag import scene_object_screen_rect
        event = SimpleNamespace(mouse_x=self._event_mouse[0], mouse_y=self._event_mouse[1],
                                mouse_region_x=self._event_mouse[0] - context.region.x,
                                mouse_region_y=self._event_mouse[1] - context.region.y)
        try:
            hit, _location, _normal, obj, _world = ray_cast(context, event)
            obj = getattr(obj, "original", obj) if hit else None
            if obj is None:
                if workspace is not None:
                    self._blank_target = True
                    self.target_enabled = True
                    self.target_name = _T("Prepare card")
                    self.target_reason = "Release to prepare this step"
                return
            # A selected Empty represents its complete hierarchy. Clicking its
            # visible child while holding this card keeps that exact root.
            root = self._press_object
            if root is not None and getattr(root, "type", "") == "EMPTY":
                ancestor = obj
                while ancestor is not None:
                    if ancestor == root:
                        obj = root
                        break
                    ancestor = ancestor.parent
            if card is not None and getattr(card, "kind", "") in {"local", "image_edit"}:
                try:
                    self._target_use = workspace.prepare_drop(self._press_use, target_object=obj)
                    reason = ""
                except (ReferenceError, RuntimeError, ValueError) as error:
                    reason = str(error)
            else:
                targets = self._press_use.objects if self._press_use is not None and obj in self._press_use.objects else (obj,)
                reason = self._reason(targets)
            self._target_object = obj
            self.target_name = obj.name
            self.target_enabled = not reason
            self.target_reason = reason or "Release to use this card"
            self.target_rect = scene_object_screen_rect(self.app, obj)
        except (ReferenceError, RuntimeError, ValueError):
            self.target_reason = "The target asset is no longer available"

    def _start(self, obj, card_id="preserve_refine"):
        reason = self._reason((obj,), card_id)
        if reason:
            self._notice, self._notice_until = reason, time.monotonic() + 6
            return
        owner = self.app.scene_actions.service
        snapshot = owner.capture(self.app.context, objects=(obj,))
        return self._start_snapshot(snapshot, card_id)

    def _start_snapshot(self, snapshot, card_id, card=None, spending_policy=None, *, card_override=None):
        card = card_override or card
        owner = self.app.scene_actions.service
        try:
            self._settings_open = False
            self._notice = ""
            options = {"card_override": card} if card is not None and getattr(card, "kind", "") == "generation" else {}
            if spending_policy is not None:
                options["spending_policy"] = spending_policy
            action_id = (getattr(card, "action_id", "") or card_id) if card is not None else card_id
            if self.service.start(snapshot, card_id=action_id, **options) is False:
                self._notice = self.service.last_start_error or "This card could not be queued"
                self._notice_until = time.monotonic() + 6
            else:
                self.offer_drop_task(self.service.selected_task_id)
                workspace = getattr(self.app, "card_workspace", None)
                if workspace is not None:
                    workspace.generation_started(self.service.get_task(self.service.selected_task_id), card_id)
            # A newly accepted service task may change the service selection.
            # The user's open detail/list and overall visibility remain intact.
        finally:
            self._pending_snapshots.pop(snapshot.id, None)
            owner.release(snapshot)

    def _clear_return(self):
        self._return_origin = self._return_target = None
        self._return_card_id = ""

    def _begin_card_return(self):
        if (not self.dragging or self.preview_rect is None or self._press_card_rect is None
                or effects_policy.reduced_motion(self._settings["reduced_motion"] or focus_enabled()) or not self._settings["enabled"]
                or self._asset_drag_suppressed() or self.app.welcome_hub.visible
                or self.app.is_closed() or self.app.should_exit()):
            self._clear_return()
            return
        self._return_started = time.monotonic()
        self._return_origin, self._return_target = self.preview_rect, self._press_card_rect
        self._return_card_id = self._press_card_id

    def cancel_drag(self, *, animate=True):
        self._finish_panel_navigation(False)
        if animate:
            self._begin_card_return()
        else:
            self._clear_return()
        self._pointer.release_pending |= self._control_pressed
        self._pointer.cancel()
        self._hovered = ""
        self._hover.clear()
        self._press_object = None
        self._press_card = self._press_use = self._press_scene = None
        self._press_spending_policy = None
        self._control_pressed = self._navigation_active = False
        self._clear_target()
        self._redraw()

    def register_panel_target(self, panel, pmin, pmax):
        if self._panel_navigation is None:
            from ..cards.navigation import CardPanelNavigation
            self._panel_navigation = CardPanelNavigation(self.app)
        self._panel_navigation.register(panel, pmin, pmax)

    def _finish_panel_navigation(self, accepted):
        navigation = self._panel_navigation
        if navigation is not None:
            navigation.finish(accepted)

    def offer_drop_task(self, task_id):
        """Publish a cast to Activity; confirmation appears once its quote is ready."""
        island = getattr(self.app, "activity_island", None)
        task = self.service.get_task(task_id) if task_id else None
        if task is not None:
            self._observe_tasks()
        self._redraw()

    def _drop_task(self):
        waiting = {"preparing", "quoting", "model_preparing", "model_quoting", "confirm", "error", "uncertain"}
        while self._drop_task_ids:
            task = self.service.get_task(self._drop_task_ids[0])
            if task is not None and task.phase in waiting:
                return task
            self._drop_task_ids.popleft()
        return None

    def _drop_action(self, task_id, action):
        if action == "dismiss":
            self._drop_task_ids = deque(value for value in self._drop_task_ids if value != task_id)
        else:
            getattr(self.service, action)(task_id=task_id)
            if action == "cancel":
                self._drop_task_ids = deque(value for value in self._drop_task_ids if value != task_id)
        self._redraw()

    def _inspect_drop_task(self, task_id):
        self._drop_action(task_id, "dismiss")
        self._select_task(task_id)

    def _draw_drop_confirmation(self, bounds, unit):
        task = self._drop_task()
        self.drop_confirmation_rect = None
        if task is None or self.dragging or self._asset_drag_hidden:
            return
        from ..gui.card_feedback_layout import feedback_rect, card_ui_envelope
        anchor = card_ui_envelope(self)
        obstacles = self.rects + tuple(getattr(self._layout, "expanded_cards", ()))
        rect = feedback_rect(bounds, anchor=anchor, obstacles=obstacles, unit=unit, width=390., height=238.)
        if rect is None:
            # Confirmation is an explicit interaction, so on a small viewport
            # it owns a centered overlay instead of becoming unreachable.
            x0, y0, x1, y1 = bounds
            w, h = min(390 * unit, x1 - x0 - 20 * unit), min(238 * unit, y1 - y0 - 20 * unit)
            if w <= 100 * unit or h <= 100 * unit:
                return
            rect = (x0 + (x1 - x0 - w) / 2, y0 + (y1 - y0 - h) / 2, w, h)
        self.drop_confirmation_rect = rect
        self.rects += (rect,)
        def draw(dl):
            x, y, w, h = rect
            engine = task.engine
            paint_box(dl, *self._ends(rect), BoxStyle(16 * unit, _INK, (((*self._card_accent()[:3], .7), unit),)), target="surfaces")
            self._label(dl, (x + 16 * unit, y + 9 * unit, w - 62 * unit, 26 * unit), task.title, unit, 15, bold=True)
            closing = "dismiss" if task.phase in {"error", "uncertain"} else "cancel"
            if self._button("drop_close:" + task.id, "×", (x + w - 37 * unit, y + 9 * unit, 26 * unit, 26 * unit), unit):
                self._enqueue(self._drop_action, task.id, closing)
            imgui.set_cursor_screen_pos((x + 16 * unit, y + 43 * unit))
            opened = imgui.begin_child("##CardDropQuote", (w - 32 * unit, max(25 * unit, h - 100 * unit)), 0, imgui.WindowFlags.NO_BACKGROUND)
            try:
                if opened:
                    imgui.text_wrapped(str(getattr(engine, "target_label", "")))
                    imgui.text_wrapped(_T(engine.error or _PHASE_LABELS.get(task.phase, "Preparing the card reference")))
                    if task.phase == "confirm":
                        self._draw_charge_quote(engine)
                    else:
                        from ..cards.pricing import task_cost
                        imgui.text_wrapped(task_cost(engine).detail(_T))
                        if getattr(engine, "spent_credits", 0):
                            imgui.text_wrapped(_T("Already used: {credits} credits").format(credits=engine.spent_credits))
                    if len(self._drop_task_ids) > 1:
                        imgui.text(_T("{count} cards awaiting review").format(count=len(self._drop_task_ids)))
            finally:
                imgui.end_child()
            imgui.set_cursor_screen_pos((x + 16 * unit, y + h - 47 * unit))
            if task.phase in {"error", "uncertain"}:
                buttons = (("drop_details:" + task.id, "Task details", lambda: self._inspect_drop_task(task.id), False),
                           ("drop_dismiss:" + task.id, "Close", lambda: self._drop_action(task.id, "dismiss"), False))
            else:
                buttons = (("drop_confirm:" + task.id, "Execute", lambda: self._drop_action(task.id, "confirm"), True,
                            task.phase == "confirm" and engine.can_confirm),
                           ("drop_cancel:" + task.id, "Cancel", lambda: self._drop_action(task.id, "cancel"), False))
            self._status_buttons(unit, buttons, width=w - 32 * unit)
        self._window(_OWNERS[8], rect, draw)

    def _clear_geometry(self):
        self.card_rects = {}
        self.hand_rect = None
        self.task_rects = {}
        self.task_bar_rect = None
        self.card_rect = self.confirmation_rect = self.preview_rect = None
        self.drag_indicator_rect = None
        self.drop_confirmation_rect = None
        self.control_rects = {}
        self.rects = ()
        context_ui = getattr(self, "_context_ui", None)
        if context_ui is not None:
            context_ui.clear()
        overlay = getattr(self.app, "overlay_manager", None)
        if overlay is not None:
            for owner in _OWNERS:
                overlay.invalidate_owner(owner)

    def close(self):
        if self._closed:
            return
        self.cancel_drag(animate=False)
        self._queue.clear()
        for snapshot in self._pending_snapshots.values():
            self.app.scene_actions.service.release(snapshot)
        self._pending_snapshots.clear()
        self.service.close()
        self._activity_tracker.clear()
        self.activity_control_rects.clear()
        self._clear_geometry()
        self._closed = True

    def _window(self, name, rect, draw, *, gutter=0., hit_rects=None):
        x, y, w, h = rect
        x, y, w, h = x - gutter, y - gutter, w + 2 * gutter, h + 2 * gutter
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((w, h), imgui.Cond.ALWAYS)
        # These pointer-only surfaces have no text editor. Their last clicked
        # button must not retain keyboard navigation and consume Blender
        # undo/redo after the pointer returns to the scene.
        flags = _POINTER_WINDOW_FLAGS if name in _POINTER_ONLY_WINDOWS else _WINDOW_FLAGS
        scope = push_shell_window(window_bg=(0, 0, 0, 0), include_table_layout=False)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.)
        try:
            opened = imgui.begin("##" + name, False, flags)[0]
            try:
                overlay = self.app.overlay_manager
                with overlay.owner(name):
                    if hit_rects is None:
                        overlay.register_current_window(level=OverlayLevel.PINNED, owner=name)
                    else:
                        for hit_rect in hit_rects:
                            overlay.register_blocker(*self._ends(hit_rect), level=OverlayLevel.PINNED, owner=name)
                    if opened:
                        draw(imgui.get_window_draw_list())
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()

    def draw(self):
        self.control_rects = {}
        self.sync_surface_visibility()
        viewed_task = self._viewed_task()
        phase = viewed_task.phase if viewed_task is not None else "idle"
        tasks = tuple(getattr(self.service, "tasks", ()))
        quick_tasks = self._quick_tasks()
        task_visible = self._settings_open
        workspace = getattr(self.app, "card_workspace", None)
        has_workspace = workspace is not None and getattr(workspace, "library", None) is not None
        if has_workspace and self._context_ui is None:
            from .card_context_ui import CardContextUI
            # The first frame may precede the first TIMER read of the stored tray choice.
            self._read_settings()
            self._context_ui = CardContextUI(self)
            self._context_ui.tab = self._settings["tray_tab"]
            self._context_ui.collapsed = self._settings["tray_collapsed"]
        # One switch owns the tray and the hand; running tasks stay in the island.
        cards_on = bool(self._settings["enabled"])
        if not cards_on and self._context_ui is not None and self._context_ui.rects:
            self._context_ui.clear()
            self.app.overlay_manager.invalidate_owner("scene:card-context")
            self.app.overlay_manager.invalidate_owner("scene:card-context-panel")
        context_available = has_workspace and cards_on
        context_ui = self._context_ui if context_available else None
        panel = self.app.__dict__.get("agent_panel")
        squad = self.app.__dict__.get("hero_squad_rail")
        companion_visible = bool(squad.visible if squad is not None else panel is not None
                                 and "hero_tasks" in panel.__dict__ and panel.companion_surface_visible())
        context_suppressed = bool(companion_visible and context_ui is not None
                                  and context_ui.tab == "context"
                                  and not workspace.__dict__.get("pending_action")
                                  and not context_ui.__dict__.get("_choosing_deck", False)
                                  and not context_ui.__dict__.get("_role_editor_identity")
                                  and not self.dragging and not self._asset_drag_hidden)
        if context_suppressed:
            # Only automatic suggestions yield to the task. Keep the selected
            # tab, manual card library, pending inputs and active gestures.
            context_ui.clear()
            self.app.overlay_manager.invalidate_owner("scene:card-context")
            self.app.overlay_manager.invalidate_owner("scene:card-context-panel")
            context_ui = None
        hand_visible = bool(cards_on and self._cards and not self.dragging
                            and not context_suppressed
                            and (context_ui is None or context_ui.wants_hand))
        versions_visible = bool(self._version_available and not self.dragging)
        overlay = getattr(self.app, "overlay_manager", None)
        if (self._closed or self.app.is_closed() or self.app.should_exit()
                or self._welcome_hidden or (self._asset_drag_hidden and not context_available)
                or not (context_available or hand_visible or task_visible or versions_visible or self.dragging or self._settings_open or tasks)
                or bool(overlay and overlay.native_popup_active)):
            self._clear_return()
            self._clear_geometry()
            return
        unit = island_metrics(self.app.screen_scale).unit
        safe = get_scene_content_rect(self.app)
        bounds = (safe.x_min, safe.y_min, safe.x_max, safe.y_max)
        obstacles = tuple(rect for rect in (getattr(getattr(self.app, "role_command_bar", None), "window_rect", None),)
                          if rect)
        if self._asset_drag_hidden and context_ui is not None:
            controller = self.app.asset_drag
            external = getattr(controller, "_external_position", None) is not None
            geometry = self._asset_context_geometry
            if (not external or not self._asset_context_visible or geometry is None
                    or context_ui.tab != "context" or context_ui.collapsed):
                self._clear_geometry()
                return
            # Preserve only the existing destination under a native OS drop.
            self.card_rects = {}
            self.hand_rect = self.card_rect = self.confirmation_rect = None
            self.preview_rect = self.drag_indicator_rect = None
            self.task_rects, self.task_bar_rect = {}, None
            context_ui.draw(bounds, unit, frozen_geometry=geometry)
            self.rects = context_ui.rects
            return
        hand_bounds = bounds
        role_anchor = next(iter(obstacles), None)
        if context_ui is not None:
            from ..gui.card_feedback_layout import context_content_bounds
            footer = context_ui.layout_base(bounds, unit, anchor=role_anchor)
            hand_bounds = context_content_bounds(bounds, footer, unit=unit)
        self._layout = action_card_layout(hand_bounds, count=len(self._cards), offset=self._offset, unit=unit,
                                         show_hand=hand_visible, controls=task_visible and not self.dragging, settings=self._settings_open and not self.dragging,
                                         versions=versions_visible, obstacles=obstacles,
                                         task_count=0, task_toggle=False)
        if effects_policy.card_presentation() == "LIST":
            self._layout = action_list_layout(self._layout, count=len(self._cards), offset=self._offset, unit=unit)
        if hand_visible and self._layout.capacity:
            self._offset = self._layout.offset
        now = time.monotonic()
        dt, self._last_frame = min(.05, max(0., now - self._last_frame)), now
        visible_cards = self._cards[self._offset:self._offset + self._layout.capacity]
        self.card_rects = {}
        for card, rest, expanded in zip(visible_cards, self._layout.cards, self._layout.expanded_cards):
            target = float(self._hovered == card.id and not self._settings_open)
            value = self._hover.get(card.id, 0.)
            if effects_policy.reduced_motion(self._settings["reduced_motion"] or focus_enabled()):
                value = target
            else:
                step = dt / .15
                value = min(target, value + step) if target > value else max(target, value - step)
                if abs(target - value) > .001:
                    self._redraw()
            self._hover[card.id] = value
            self.card_rects[card.id] = snap_rect(mix_rect(rest, expanded, value), self.app.screen_scale)
        self.card_rect = next(iter(self.card_rects.values()), None)
        self.hand_rect = self._layout.hand
        self.confirmation_rect = self._layout.controls
        self.task_bar_rect = self._layout.tasks
        self.task_rects = {}
        self.rects = tuple(self.card_rects.values()) + tuple(rect for rect in (
            self.confirmation_rect, self._layout.settings, self._layout.previous,
            self._layout.next, self._layout.versions, self.task_bar_rect, self._layout.task_toggle) if rect)
        if self.hand_rect:
            def hand(dl):
                hovered = ""
                # Draw the raised card last without moving any neighbouring card.
                for card in sorted(visible_cards, key=lambda card: self._hover.get(card.id, 0.)):
                    rect = self.card_rects[card.id]
                    lo, hi = self._ends(rect)
                    imgui.set_cursor_screen_pos(lo)
                    imgui.invisible_button("##ActionCardCast:" + card.id, (rect[2], rect[3]))
                    if mouse_hovering_rect(lo, hi, allow_when_blocked_by_active_item=True):
                        hovered = card.id
                        receipt = getattr(workspace, "receipt", None)
                        receipt_active = bool(receipt and workspace._clock() - receipt.created_at < 8.) if workspace and hasattr(workspace, "_clock") else False
                        if not receipt_active and not self._notice and not self._pointer.active:
                            from ..gui.tooltip import request_item_tooltip
                            availability = workspace.card_availability(card.id) if workspace and hasattr(workspace, "card_availability") else None
                            reason = getattr(availability, "reason", "")
                            from ..cards.pricing import card_cost
                            request_item_tooltip(_T(card.title) + "\n" + _T(reason or card.description) + "\n" + card_cost(card, self.app).detail(_T))
                    if card.id != self._return_card_id:
                        if effects_policy.card_presentation() == "LIST":
                            self._draw_action_row(dl, rect, unit, card, hovered=hovered == card.id)
                        else:
                            self._draw_card(dl, rect, unit, card, hovered=self._hover.get(card.id, 0.))
                if hovered != self._hovered:
                    if hovered and not self._settings_open:
                        SoundManager.get_instance().play_ui_sound(
                            "button", "hover", item_id=imgui.get_id("##ActionCardCast:" + hovered))
                    self._hovered = hovered
                    self._redraw()
                self._draw_hand_controls(dl, unit)
            # The reserved hand includes the entire hover envelope. A small AA
            # gutter keeps fringes visible; there is no offset hard shadow.
            hand_hits = tuple(self.card_rects.values()) + tuple(rect for rect in (
                self._layout.settings, self._layout.previous, self._layout.next, self._layout.task_toggle) if rect)
            self._window(_OWNERS[0], self.hand_rect, hand, gutter=3 / max(self.app.screen_scale, .001), hit_rects=hand_hits)
        else:
            self._hovered = ""
            if self._layout.task_toggle:
                self._window(_OWNERS[5], self._layout.task_toggle, lambda dl: self._draw_task_toggle(dl, unit))
        if self._layout.versions:
            def versions(dl):
                if self._button("saved_versions", "Saved versions", self._layout.versions, unit):
                    self._enqueue(self._restore, self._selection_object)
            self._window(_OWNERS[3], self._layout.versions, versions)
        if self.task_bar_rect:
            self._window(_OWNERS[4], self.task_bar_rect, lambda dl: self._draw_task_bar(dl, self.task_bar_rect, unit, quick_tasks))
        if self.confirmation_rect:
            self._window(_OWNERS[2], self.confirmation_rect, lambda dl: self._draw_task(dl, self.confirmation_rect, unit, phase))
        if context_ui is not None:
            context_ui.draw(bounds, unit, anchor=role_anchor)
            self.rects += context_ui.rects
        self.preview_rect = None
        self.drag_indicator_rect = None
        if self.dragging and self._position is not None:
            self.preview_rect, self.drag_indicator_rect, drag_unit = dragged_card_layout(self._position, bounds, unit=unit)
            lift = 1. if effects_policy.reduced_motion(self._settings["reduced_motion"] or focus_enabled()) else min(1., (now - self._drag_started) / .12)
            lift_y = 4 * drag_unit * (1 - (1 - lift) ** 3)
            self.preview_rect = (self.preview_rect[0], max(bounds[1] + 8 * unit, self.preview_rect[1] - lift_y), *self.preview_rect[2:])
            self.drag_indicator_rect = (self.drag_indicator_rect[0], self.preview_rect[1] + self.preview_rect[3] + 5 * drag_unit,
                                       *self.drag_indicator_rect[2:])
            self._draw_drag(imgui.get_foreground_draw_list(), drag_unit)
        elif self._return_origin is not None:
            card = self._card(self._return_card_id)
            progress = min(1., max(0., (now - self._return_started) / .15))
            if card is None or progress >= 1. or effects_policy.reduced_motion(self._settings["reduced_motion"] or focus_enabled()) or not hand_visible:
                self._clear_return()
                self._redraw()
            else:
                target = self.card_rects.get(self._return_card_id, self._return_target)
                rect = mix_rect(self._return_origin, target, 1 - (1 - progress) ** 3)
                self._draw_card(imgui.get_foreground_draw_list(), rect, unit, card)
                self._redraw()
        receipt = getattr(workspace, "receipt", None)
        receipt_active = bool(receipt and workspace._clock() - receipt.created_at < 8.) if workspace and hasattr(workspace, "_clock") else False
        if self._notice and now >= self._notice_until:
            self._notice = ""
        if self._notice and now < self._notice_until and not self.dragging and not receipt_active:
            from ..gui.card_feedback_layout import feedback_rect, card_ui_envelope
            anchor = card_ui_envelope(self, context_ui) or self._layout.versions
            rect = feedback_rect(bounds, anchor=anchor,
                                 obstacles=self.rects + tuple(self._layout.expanded_cards) + obstacles,
                                 unit=unit, height=42.)
            if rect:
                dl = imgui.get_foreground_draw_list()
                x, y, width, height = rect
                paint_box(dl, (x, y), (x + width, y + height), BoxStyle(12 * unit, _INK), target="surfaces")
                self._label(dl, (x + 12 * unit, y, width - 24 * unit, height), self._notice,
                            unit, 14, align=(.5, .5))
        # Task controls and quote confirmation are hosted by ActivityIsland.

    def _scroll_hand(self, event: ScrollEvent) -> None:
        """Accumulate small swipes instead of paging once per native event."""
        x, y = scroll_delta(event, self.app.screen_scale)
        delta = -(x if abs(x) > abs(y) else y)
        now = time.monotonic()
        if (event.type != "TRACKPADPAN" or now - self._scroll_time > 0.3
                or self._scroll_remainder * delta < 0.0):
            self._scroll_remainder = 0.0
        self._scroll_time = now
        self._scroll_remainder += delta
        steps = int(self._scroll_remainder)
        if steps:
            self._scroll_remainder -= steps
            self._enqueue(self._page, steps)

    def _page(self, direction):
        capacity = self._layout.capacity if self._layout else 1
        self._offset = min(max(0, self._offset + int(direction)), max(0, len(self._cards) - capacity))
        self._hovered = ""
        self._hover.clear()

    def _draw_hand_controls(self, dl, unit):
        layout = self._layout
        if layout.settings and self._icon_button("card_settings", "Card settings", layout.settings, "navigation/settings", unit):
            self._enqueue(self._toggle_settings)
        self._draw_task_toggle(dl, unit)
        for key, rect, label, direction, enabled in (
                ("previous_cards", layout.previous, "Previous cards", -1, self._offset > 0),
                ("next_cards", layout.next, "Next cards", 1, self._offset + layout.capacity < len(self._cards))):
            if rect and self._icon_button(key, label, rect, "", unit, enabled=enabled, arrow=direction):
                self._enqueue(self._page, direction)

    def _draw_task_toggle(self, dl, unit):
        rect = self._layout.task_toggle
        if rect is None:
            return
        count = self.active_task_count
        label = _T("Show card tasks" if self._task_hidden else "Hide card tasks")
        if count:
            label += "\n" + _T("Active card tasks: {count}").format(count=count)
        if self.has_unseen_results:
            label += "\n" + _T("New card results")
        if self._icon_button("tasks_toggle", label, rect, "tasks", unit, active=not self._task_hidden):
            self._enqueue(self._toggle_tasks)
        if count:
            badge = (rect[0] + rect[2] - 13 * unit, rect[1], 13 * unit, 13 * unit)
            draw_circle_filled(dl, (badge[0] + badge[2] / 2, badge[1] + badge[3] / 2), 7 * unit, self._card_accent())
            theme = get_theme()
            badge_text = theme.controls.buttons.selected.label.normal if theme.name == "neon" else _INK
            self._label(dl, badge, str(count) if count < 10 else "9+", unit, 9, badge_text, align=(.5, .5))
        if self.has_unseen_results:
            draw_circle_filled(dl, (rect[0] + 4 * unit, rect[1] + 4 * unit), 3 * unit, _TEXT)

    def _icon_button(self, key, label, rect, icon, unit, *, enabled=True, arrow=0, active=False):
        lo, hi = self._ends(rect)
        imgui.set_cursor_screen_pos(lo)
        theme = get_theme()
        keep_disabled_opaque = theme.name == "neon" and not enabled
        if keep_disabled_opaque:
            imgui.push_style_var(imgui.StyleVar.DISABLED_ALPHA, 1.0)
        imgui.begin_disabled(not enabled)
        try:
            clicked = imgui.invisible_button("##ActionCard:" + key, (rect[2], rect[3]))
            hovered = imgui.is_item_hovered()
            dl = imgui.get_window_draw_list()
            pressed = imgui.is_item_active()
            draw_control_tile(dl, lo, hi, unit=unit, hovered=hovered or (active and theme.name != "neon"), active=pressed if theme.name == "neon" else False,
                              selected=active if theme.name == "neon" else False, enabled=enabled)
            if arrow:
                cx, cy = rect[0] + rect[2] / 2, rect[1] + rect[3] / 2
                tint = _TEXT if enabled else theme.palette.text_disabled if theme.name == "neon" else (.35, .4, .38, 1.)
                color = imgui.get_color_u32(tint)
                dl.add_line((cx - arrow * 3 * unit, cy - 5 * unit), (cx + arrow * 3 * unit, cy), color, 1.5 * unit)
                dl.add_line((cx + arrow * 3 * unit, cy), (cx - arrow * 3 * unit, cy + 5 * unit), color, 1.5 * unit)
            elif icon == "tasks":
                tint = (theme.palette.text_disabled if not enabled else theme.palette.text) if theme.name == "neon" else self._card_accent()
                draw_control_glyph(dl, "tasks", lo, hi, tint, icon_size=16 * unit)
            else:
                tint = (theme.palette.text_disabled if not enabled else theme.palette.text) if theme.name == "neon" else self._card_accent()
                draw_scene_icon(dl, lo, hi, icon, (16 * unit, 16 * unit), tint)
            if hovered:
                request_item_tooltip(_T(label))
                CustomWidgets._play_widget_sound("button", "hover", sound_key="switch", item_id=imgui.get_item_id())
            if clicked and enabled:
                CustomWidgets._play_widget_sound("button", "click", sound_key="switch")
            self.control_rects[key] = rect
            return clicked and enabled
        finally:
            imgui.end_disabled()
            if keep_disabled_opaque:
                imgui.pop_style_var()

    @staticmethod
    def _ends(rect):
        x, y, w, h = rect
        return (x, y), (x + w, y + h)

    def _label(self, dl, rect, text, unit, size=16, color=_TEXT, *, bold=False, align=(0., .5)):
        if bold:
            manager = getattr(self.app, "font_manager", None)
            font = getattr(manager, "bold_font", None) or getattr(manager, "medium_font", None) or imgui.get_font()
            imgui.push_font(font, size * unit)
        try:
            scene_label(dl, *self._ends(rect), _T(text), unit=unit, size=size, color=color, align=align)
        finally:
            if bold:
                imgui.pop_font()

    def _wrapped_lines(self, text, width, size, *, bold=False, limit=2):
        manager = getattr(self.app, "font_manager", None)
        font = (getattr(manager, "bold_font", None) if bold else getattr(manager, "regular_font", None)) or imgui.get_font()
        imgui.push_font(font, size)
        try:
            text = _T(text)
            words = text.split(" ") if " " in text else tuple(text)
            joiner = " " if " " in text else ""
            lines, line = [], ""
            for word in words:
                candidate = (line + joiner + word).strip()
                if line and imgui.calc_text_size(candidate)[0] > width:
                    lines.append(line)
                    line = word
                else:
                    line = candidate
            if line:
                lines.append(line)
            if len(lines) > limit:
                lines = lines[:limit]
                while lines[-1] and imgui.calc_text_size(lines[-1] + "…")[0] > width:
                    lines[-1] = lines[-1][:-1]
                lines[-1] += "…"
            return lines
        finally:
            imgui.pop_font()

    def _draw_action_row(self, dl, rect, unit, card, *, hovered=False):
        """Presentation only; invisible hit targets retain the existing pipeline."""
        x, y, width, height = rect
        theme = get_theme()
        background = theme.palette.surface_hovered if hovered else theme.palette.surface
        edge = theme.palette.accent if hovered else theme.palette.border
        strokes = () if theme.name == "neon" else ((edge, max(1., unit)),)
        paint_box(dl, *self._ends(rect), BoxStyle(8 * unit, background, strokes), target="surfaces")
        self._label(dl, (x + 9 * unit, y + 3 * unit, width - 18 * unit, 20 * unit),
                    card.title, unit, 13, theme.palette.text)
        workspace = getattr(self.app, "card_workspace", None)
        availability = workspace.card_availability(card.id) if workspace and hasattr(workspace, "card_availability") else None
        label = getattr(availability, "label", "") or {"prompt": "Fill draft", "agent": "AI task", "local": "Local action", "preset": "Load settings", "workflow": "Prepare workflow"}.get(getattr(card, "kind", "action"), "Generate")
        from ..cards.pricing import card_cost
        cost = card_cost(card, self.app).label(_T)
        status = _T(label) + (" · " + cost if cost else "")
        color = theme.palette.danger if getattr(availability, "state", "") == "blocked" else theme.palette.text_muted
        self._label(dl, (x + 9 * unit, y + 23 * unit, width - 18 * unit, 16 * unit), status, unit, 11, color)

    def _draw_card(self, dl, rect, unit, card, *, hovered=0.):
        x, y, w, h = rect
        lo, hi = self._ends(rect)
        theme = get_theme()
        accent = self._card_accent()
        base_edge = (.32, .32, .32, 1.) if theme.name == "neon" else (.32, .38, .35, 1.)
        highlight = theme.palette.surface_hovered if theme.name == "neon" else accent
        edge = tuple(a + (b - a) * hovered for a, b in zip(base_edge, highlight))
        paint_box(dl, lo, hi, BoxStyle(13 * unit, _INK, ((edge, max(unit, 1.)),)), target="surfaces")
        inset = 9 * unit
        # The preview field is an inset rounded surface. Decoration stays well
        # inside its radius, so rectangular image clipping cannot leak corners.
        ax, ay = x + inset, y + 41 * unit
        aw, ah = w - inset * 2, h - 82 * unit
        preview_bg = (.12, .12, .12, 1.) if theme.name == "neon" else (.115, .158, .148, 1.)
        paint_box(dl, (ax, ay), (ax + aw, ay + ah), BoxStyle(9 * unit, preview_bg), target="surfaces")
        center = (ax + aw * .53, ay + ah * .50)
        radius = min(aw, ah) * .41
        draw_circle_filled(dl, center, radius, (*self._card_accent()[:3], .045))
        draw_circle(dl, center, radius, (*self._card_accent()[:3], .14), max(.65 * unit, .6))
        art = _ART_DIR / ((getattr(card, "action_id", "") or card.id) + ".webp")
        # All artwork is square and includes breathing room in its alpha.
        side = min(aw + 9 * unit, ah + 13 * unit)
        px, py = center[0] - side / 2, center[1] - side / 2
        if getattr(card, "kind", "action") in {"generation", "action"}:
            dl.add_image(TexturePool.get_tex_id(str(art)), (px, py), (px + side, py + side))
        else:
            glyph = getattr(card, "icon", "") or "context_menu/edit"
            icon_side = min(aw, ah) * .48
            draw_scene_icon(dl, (center[0] - icon_side / 2, center[1] - icon_side / 2),
                            (center[0] + icon_side / 2, center[1] + icon_side / 2), glyph,
                            (icon_side, icon_side), theme.palette.text if theme.name == "neon" else self._card_accent())
        # Use one font size per role in every state. Only the frame and artwork
        # grow on hover; descriptions are always present in the resting card.
        title_y = y + 8 * unit
        for row, line in enumerate(self._wrapped_lines(card.title, w - 2 * inset, 13 * unit, bold=True)):
            self._label(dl, (x + inset, title_y + row * 14 * unit, w - 2 * inset, 15 * unit), line, unit, 13, bold=True)
        desc_y = y + h - 36 * unit
        kind = getattr(card, "kind", "action")
        action_label = {"prompt": "Fill draft", "agent": "AI task", "local": "Local action", "preset": "Load settings", "workflow": "Prepare workflow"}.get(kind, "Generate")
        workspace = getattr(self.app, "card_workspace", None)
        availability = workspace.card_availability(card.id) if workspace and hasattr(workspace, "card_availability") else None
        state = getattr(availability, "state", "ready")
        action_label = getattr(availability, "label", "") or action_label
        tint = _DANGER if state == "blocked" else self._card_text_accent() if state == "adaptable" else _MUTED
        self._label(dl, (x + inset, desc_y, w - 2 * inset, 22 * unit), _T(action_label), unit, 12, tint)
        try:
            from ..cards.pricing import card_cost
            cost_label = card_cost(card, self.app).label(_T)
        except ImportError:  # Lightweight UI-only harnesses omit business data.
            cost_label = ""
        self._label(dl, (x + inset, y + h - 17 * unit, w - 2 * inset, 14 * unit), cost_label, unit, 11, self._card_text_accent())

    def _button(self, key, label, rect, unit, *, primary=False, enabled=True):
        lo, hi = self._ends(rect)
        imgui.set_cursor_screen_pos(lo)
        theme = get_theme()
        keep_disabled_opaque = theme.name == "neon" and not enabled
        if keep_disabled_opaque:
            imgui.push_style_var(imgui.StyleVar.DISABLED_ALPHA, 1.0)
        imgui.begin_disabled(not enabled)
        try:
            clicked = imgui.invisible_button("##ActionCard:" + key, (rect[2], rect[3]))
            hovered = imgui.is_item_hovered()
            dl = imgui.get_window_draw_list()
            if primary:
                fill, color = self._primary_colors(theme, enabled=enabled, hovered=hovered,
                                                   active=imgui.is_item_active())
                draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), 11 * unit, target="controls")
                if theme.name == "neon" and enabled:
                    draw_settings_selection_rim(dl, lo, hi, radius=11 * unit, inset=2 * unit, thickness=unit)
            else:
                draw_control_tile(dl, lo, hi, unit=unit, hovered=hovered, enabled=enabled)
                color = _TEXT if enabled else _MUTED
            self._label(dl, rect, label, unit, 16, color, align=(.5, .5))
            if hovered and enabled:
                CustomWidgets._play_widget_sound("button", "hover", sound_key="switch", item_id=imgui.get_item_id())
            if clicked and enabled:
                CustomWidgets._play_widget_sound("button", "click", sound_key="generate" if primary else "switch")
            self.control_rects[key] = rect
            return clicked and enabled
        finally:
            imgui.end_disabled()
            if keep_disabled_opaque:
                imgui.pop_style_var()

    def _restore(self, obj):
        if obj is None:
            return
        owner = self.app.scene_actions.service
        snapshot = owner.capture(self.app.context, objects=(obj,))
        try:
            if self.service.restore(snapshot):
                self._select_task(self.service.selected_task_id)
        finally:
            owner.release(snapshot)

    def _toggle_settings(self):
        self._settings_open = not self._settings_open
        if self._settings_open:
            self._read_settings()
            self._refresh_spending()
        self._clear_geometry()
        self._redraw()

    def _open_settings(self, category):
        self.app.settings_panel.open_unified(category)

    def _dismiss(self):
        self._task_hidden = True
        self._task_list_open = False
        self._clear_geometry()
        self._redraw()

    def _toggle_tasks(self):
        island = getattr(self.app, "activity_island", None)
        if island is not None:
            self._settings_open = False
            island.toggle_tasks()
        self._clear_geometry()
        self._redraw()

    def _show_history(self, task_id=""):
        task = self.service.get_task(task_id or self._viewed_task_id)
        if task is None:
            return
        engine = task.engine
        self.app.set_scene_mode(False)
        panel = self.app.history_panel
        panel._content_view = "history"
        panel._active_tab = None
        panel.reveal()
        refinement = getattr(engine, "refinement", None)
        for kind in ("model", "image", "video"):
            task_id = getattr(getattr(refinement, kind, None), "task_id", "")
            item = panel._history.find_by_task_id(task_id) if task_id else None
            if item is not None:
                panel._viewer.selected_indices = {item.index}
                panel._viewer._detail_item, panel._viewer._detail_popup_requested = item, True
                break

    def _select_task(self, task_id):
        if self.service.select_task(task_id):
            self._viewed_task_id = task_id
            self._settings_open = False
            self.reveal_activity(task_id)
            self._redraw()

    def _toggle_task_list(self):
        self._toggle_tasks()

    @staticmethod
    def _task_status(task):
        phase = task.phase
        if phase == "cancelled" and (task.engine.busy or not task.finished_at):
            return "Canceling"
        return ({"confirm": task_status.WAITING_FOR_YOU, "queued": task_status.QUEUED, "ready": task_status.COMPLETED,
                 "preview": task_status.COMPLETED, "cancelled": task_status.CANCELLED,
                 "error": task_status.NEEDS_ATTENTION, "uncertain": "Checking submission status"}
                .get(phase, task_status.WORKING))

    @staticmethod
    def _task_thumbnail(task):
        candidates = (*tuple(task.results), *tuple(task.attachments), getattr(task.source_snapshot, "payload", None))
        for payload in candidates:
            if payload is None:
                continue
            for field in ("preview_path", "thumbnail_path", "path"):
                value = str(getattr(payload, field, "") or "")
                if value and Path(value).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                    return value
        return str(_ART_DIR / (task.card_id + ".webp"))

    def _draw_task_chip(self, dl, rect, unit, task, *, expanded=False):
        from ..cards.definitions import get_card
        x, y, w, h = rect
        lo, hi = self._ends(rect)
        imgui.push_id(task.id)
        try:
            imgui.set_cursor_screen_pos(lo)
            clicked = imgui.invisible_button("##CardTask", (w, h))
            hovered = imgui.is_item_hovered()
            active = imgui.is_item_active()
            selected = task.id == self._viewed_task_id and not self._task_hidden
            theme = get_theme()
            if theme.name == "neon":
                draw_control_tile(dl, lo, hi, unit=unit, hovered=hovered, active=active, selected=selected)
            else:
                paint_box(dl, lo, hi, BoxStyle(10 * unit, (.18, .23, .21, 1.) if hovered or selected else (.11, .15, .13, 1.),
                          ((self._card_accent() if selected else (.27, .34, .30, 1.), max(.75 * unit, 1.)),)), target="surfaces")
            side = 34 * unit
            px, py = x + 5 * unit, y + (h - side) / 2
            tex_id = TexturePool.get_tex_id(self._task_thumbnail(task))
            texture = getattr(TexturePool, "get_tex", lambda key: None)(tex_id)
            aspect = texture.width / max(1, texture.height) if texture is not None else 1.
            crop_x, crop_y = (1 - 1 / aspect) / 2 if aspect > 1 else 0., (1 - aspect) / 2 if aspect < 1 else 0.
            dl.add_image(tex_id, (px, py), (px + side, py + side), (crop_x, crop_y), (1 - crop_x, 1 - crop_y))
            card = get_card(task.card_id)
            badge = 13 * unit
            bx, by = px + side - badge + 2 * unit, py + side - badge + 2 * unit
            draw_circle_filled(dl, (bx + badge / 2, by + badge / 2), badge / 2 + unit, _INK)
            draw_scene_icon(dl, (bx, by), (bx + badge, by + badge),
                            "generation/" + (card.output_kind if card else "model"), (badge, badge),
                            theme.palette.text if theme.name == "neon" else self._card_accent())
            self._draw_task_progress(dl, (bx + badge / 2, by + badge / 2), badge / 2 + 2 * unit, task, unit)
            tx, tw = x + 45 * unit, max(0., w - 51 * unit)
            title = task.title if not expanded else task.target_label or task.title
            highlighted = theme.name == "neon" and (selected or active)
            selected_text = theme.controls.buttons.selected.label.normal if highlighted else _TEXT
            self._label(dl, (tx, y + 4 * unit, tw, 21 * unit), title, unit, 12, selected_text, bold=False)
            phase_label = task_state_text(self._task_status(task))
            status_color = (selected_text if highlighted else
                            _DANGER if task.phase in {"error", "uncertain"} else
                            self._card_text_accent() if task.phase in {"ready", "preview", "confirm"} else _MUTED)
            self._label(dl, (tx, y + 25 * unit, tw, 16 * unit), phase_label, unit, 10, status_color)
            if hovered:
                tooltip = _T(task.title) + "\n" + str(task.target_label or "") + "\n" + phase_label
                if task.queue_reason:
                    tooltip += "\n" + _T(task.queue_reason)
                request_item_tooltip(tooltip)
            if imgui.is_item_visible():
                clip_lo, clip_hi = dl.get_clip_rect_min(), dl.get_clip_rect_max()
                left, top = max(x, clip_lo[0]), max(y, clip_lo[1])
                right, bottom = min(x + w, clip_hi[0]), min(y + h, clip_hi[1])
                self.task_rects[task.id] = (left, top, right - left, bottom - top)
            if clicked:
                self._enqueue(self._select_task, task.id)
        finally:
            imgui.pop_id()

    def _draw_task_progress(self, dl, center, radius, task, unit):
        from math import cos, sin, pi
        phase = task.phase
        if phase in {"error", "uncertain", "cancelled"}:
            return
        theme = get_theme()
        track = theme.palette.border if theme.name == "neon" else (.25, .32, .29, 1.)
        draw_circle(dl, center, radius, track, max(unit, 1.))
        if phase in {"ready", "preview", "confirm"}:
            draw_circle(dl, center, radius, self._card_accent(), max(1.5 * unit, 1.))
            return
        progress = task.progress
        if isinstance(progress, (int, float)):
            start, span = -pi / 2, 2 * pi * min(1., max(0., progress))
        else:
            rotation = 0. if effects_policy.reduced_motion(self._settings["reduced_motion"] or focus_enabled()) else (time.monotonic() % 1.6) / 1.6
            start, span = rotation * 2 * pi - pi / 2, pi * .62
        if span > .001:
            points = tuple((center[0] + radius * cos(start + span * index / 32),
                            center[1] + radius * sin(start + span * index / 32)) for index in range(33))
            dl.add_polyline(points, imgui.get_color_u32(self._card_accent()), imgui.DrawFlags.NONE, thickness=max(1.5 * unit, 1.))

    def _draw_task_bar(self, dl, rect, unit, tasks):
        x, y, w, h = rect
        paint_box(dl, *self._ends(rect), BoxStyle(12 * unit, _INK), target="surfaces")
        capacity = min(len(tasks), self._layout.task_capacity)
        shown = list(tasks[-capacity:]) if capacity else []
        selected = self._viewed_task()
        if selected is not None and selected in tasks and selected not in shown and shown:
            shown[0] = selected
        tile_w = (w - 3 * unit) / max(1, capacity)
        for index, task in enumerate(shown):
            tile = (x + 4 * unit + index * tile_w, y + 4 * unit, tile_w - 5 * unit, h - 8 * unit)
            self._draw_task_chip(dl, tile, unit, task)

    def _draw_task_list(self, dl, rect, unit, phase):
        x, y, w, h = rect
        theme = get_theme()
        border = theme.palette.border if theme.name == "neon" else (.29, .34, .31, 1.)
        paint_box(dl, *self._ends(rect), BoxStyle(18 * unit, _INK, ((border, unit),)), target="surfaces")
        self._label(dl, (x + 16 * unit, y + 10 * unit, w - 68 * unit, 28 * unit), "All card tasks", unit, 18, bold=True)
        if self._button("close_task_list", "×", (x + w - 40 * unit, y + 10 * unit, 28 * unit, 28 * unit), unit):
            self._enqueue(self._dismiss)
        imgui.set_cursor_screen_pos((x + 10 * unit, y + 45 * unit))
        opened = imgui.begin_child("##CardTaskList", (w - 20 * unit, max(24 * unit, h - 55 * unit)), 0, imgui.WindowFlags.NO_BACKGROUND)
        try:
            if opened:
                tasks = tuple(reversed(self.service.tasks))
                if not tasks:
                    imgui.text_wrapped(_T("No card tasks yet"))
                pitch = 48 * unit + imgui.get_style().item_spacing[1]
                clipper = imgui.ListClipper()
                clipper.begin(len(tasks), pitch)
                try:
                    while clipper.step():
                        for index in range(clipper.display_start, clipper.display_end):
                            tx, ty = imgui.get_cursor_screen_pos()
                            width = imgui.get_content_region_avail()[0]
                            self._draw_task_chip(imgui.get_window_draw_list(), (tx, ty, width, 48 * unit), unit, tasks[index], expanded=True)
                finally:
                    clipper.end()
        finally:
            imgui.end_child()

    def _draw_task(self, dl, rect, unit, phase):
        task = self._viewed_task()
        if task is not None:
            phase = task.phase
        x, y, w, h = rect
        lo, hi = self._ends(rect)
        if self._settings_open:
            draw_framed_surface(dl, lo, hi, unit=unit)
        else:
            theme = get_theme()
            border = theme.palette.border if theme.name == "neon" else (.29, .34, .31, 1.)
            draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(border), 22 * unit, target="surfaces")
            draw_smooth_rect_filled(dl, (x + unit, y + unit), (x + w - unit, y + h - unit), imgui.get_color_u32(_INK), 21 * unit, target="surfaces")
        history_entry = not self._settings_open
        imgui.set_cursor_screen_pos((x + 18 * unit, y + 6 * unit))
        actions = (PanelHeaderAction("all_tasks", "material_symbols/task_alt", "All card tasks"),) if history_entry else ()
        header = draw_panel_header(self.app.font_manager, self._header_state, "ActionCardSettingsHeader",
                                   "Card settings" if self._settings_open else task.title if task else "Action card",
                                   "material_symbols/grid_view", compact=True, actions=actions, width=w - 36 * unit)
        close_key = "close_settings" if self._settings_open else "dismiss"
        self.control_rects[close_key] = header.close_rect
        if header.action == "all_tasks":
            self._enqueue(self._toggle_task_list)
        if header.closed:
            if self._settings_open:
                self._enqueue(self._toggle_settings)
            else:
                self._enqueue(self._dismiss)
        rows = self._task_button_rows(phase, task) if not self._settings_open else ()
        footer_h = len(rows) * 44 * unit
        # The header keeps the asset bench's coordinates; the body follows it in the panel unit.
        body_y = header.title_rect[1] + header.title_rect[3] + 6 * unit
        body = (x + 18 * unit, body_y, w - 36 * unit, max(1, y + h - 12 * unit - footer_h - body_y))
        imgui.set_cursor_screen_pos((body[0], body[1]))
        flags = imgui.WindowFlags.NO_BACKGROUND
        opened = imgui.begin_child("##ActionCardBody", (body[2], body[3]), 0, flags)
        font = getattr(self.app.font_manager, "regular_font", None) or imgui.get_font()
        imgui.push_font(font, 16 * unit)
        imgui.push_style_color(imgui.Col.TEXT, _MUTED)
        try:
            if not opened:
                return
            if self._settings_open:
                self._draw_settings(unit)
            else:
                self._draw_status(unit, phase, task)
        finally:
            imgui.pop_style_color()
            imgui.pop_font()
            imgui.end_child()
        for index, buttons in enumerate(rows):
            imgui.set_cursor_screen_pos((x + 18 * unit, y + h - footer_h - 9 * unit + index * 44 * unit))
            self._status_buttons(unit, buttons, width=w - 36 * unit)

    def _native_rect(self, key):
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        self.control_rects[key] = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])

    def _draw_settings(self, unit):
        state = self._spending
        mode = state.get("mode", "safe")
        width = max(1., imgui.get_content_region_avail()[0])
        gap = imgui.get_style().item_spacing[0]
        third = max(1., (width - gap * 2) / 3)
        modes = (("safe", "Safe", "Paid cards ask for confirmation. Free local actions run immediately."),
                 ("authorized", "Authorized", "Cards share this authorization's cumulative credit limit. Existing tasks keep their original policy."),
                 ("unlimited", "Unlimited", "Paid cards run automatically without a spending limit, including usage-based AI requests. Account balance and service requirements still apply."))
        # Use the same font size and side padding as scene_button. Mode names
        # must remain readable when the settings surface is squeezed by panels.
        imgui.push_font(imgui.get_font(), 14 * unit)
        try:
            mode_width = max(imgui.calc_text_size(_T(label))[0] for _, label, _ in modes) + 34 * unit
        finally:
            imgui.pop_font()
        mode_columns = third >= mode_width
        ready = callable(getattr(self.service, "configure_spending", None))
        for index, (value, label, hint) in enumerate(modes):
            if index and mode_columns:
                imgui.same_line()
            if self._settings_button("spending:" + value, label, unit, width=third if mode_columns else width,
                                     selected=mode == value, enabled=ready or value == "safe", hint=hint):
                self._enqueue(self._set_spending_mode, value)
        imgui.spacing()
        if mode == "authorized":
            imgui.text(_T("Shared authorization limit"))
            scope = push_text_input()
            try:
                imgui.set_next_item_width(-1)
                changed, limit = imgui.input_float("##CardAuthorizationLimit", self._credit_limit_draft, 0., 0., "%.1f")
                self._native_rect("credit_limit")
                if changed:
                    self._credit_limit_draft = limit
                    self._credit_limit_dirty = True
            finally:
                scope.pop()
            request_item_tooltip(_T("Shared across cards in this authorization, including all generation stages. Editing does not reset spent or reserved credits."))
            valid = 0 <= self._credit_limit_draft < float("inf")
            half = max(1., (width - gap) / 2)
            if self._settings_button("apply_credit_limit", "Apply limit", unit, width=half,
                                     enabled=ready and valid and self._credit_limit_dirty):
                self._enqueue(self._set_spending_mode, "authorized")
            imgui.same_line()
            if self._settings_button("renew_authorization", "New authorization", unit, width=half,
                                     enabled=ready and valid,
                                     hint="Starts a new authorization total. Existing tasks retain their earlier authorization and reservations."):
                self._enqueue(self._set_spending_mode, "authorized", True)
        values = (("spent", "Spent"), ("reserved", "Reserved"), ("remaining", "Remaining"))
        if mode in {"authorized", "unlimited"}:
            imgui.spacing()
            for index, (key, label) in enumerate(values):
                if index:
                    imgui.same_line()
                value = state.get(key)
                shown = "∞" if key == "remaining" and mode == "unlimited" else "—" if value is None else f"{value:g}"
                self._spending_value(key, label, shown, unit, third)
        if not state.get("account_valid", True):
            imgui.text_wrapped(_T("Account changed; authorize again before automatic execution."))
        imgui.spacing()
        reduced = bool(self._settings["reduced_motion"])
        if self._settings_button("reduced_motion", "Reduce card motion", unit, selected=reduced,
                                 hint="Keep card transitions still while preserving execution feedback."):
            self._enqueue(self._set_reduced_motion, not reduced)
        imgui.spacing()
        if self._settings_button("settings", "Preferred generation models", unit):
            self._enqueue(self._open_settings, "generation")

    def _settings_button(self, key, label, unit, *, width=-1, selected=False, enabled=True, hint=""):
        clicked = scene_button("##CardSettings:" + key, _T(label), size=(width, 36 * unit), unit=unit,
                               kind="segment" if key.startswith("spending:") else "tile",
                               selected=selected, enabled=enabled, label_size=14)
        self._native_rect(key)
        if hint:
            request_item_tooltip(_T(hint))
        return clicked

    def _spending_value(self, key, label, value, unit, width):
        scene_button("##CardBudget:" + key, size=(width, 54 * unit), unit=unit, kind="tile")
        self._native_rect("budget:" + key)
        x, y, w, h = self.control_rects["budget:" + key]
        dl = imgui.get_window_draw_list()
        self._label(dl, (x + 4 * unit, y + 4 * unit, w - 8 * unit, 20 * unit), label, unit, 14, _MUTED, align=(.5, .5))
        self._label(dl, (x + 4 * unit, y + 26 * unit, w - 8 * unit, h - 30 * unit), value, unit, 16, align=(.5, .5))
        request_item_tooltip(_T("Used credits include submitted requests; reserved credits are for waiting tasks. Canceling a submitted request does not guarantee a credit refund."))

    def _set_spending_mode(self, mode, renew=False):
        configure = getattr(self.service, "configure_spending", None)
        if not callable(configure):
            return False
        limit = self._credit_limit_draft
        if not 0 <= limit < float("inf"):
            if mode == "authorized":
                return False
            # An unfinished negative/invalid edit must never trap a user in
            # automatic spending when they choose Safe. Keep the last limit.
            limit = float(self._settings.get("spending_limit", 0))
        if configure(mode, limit, renew=renew) is False:
            return False
        self._credit_limit_draft = limit
        self._credit_limit_dirty = False
        self._settings["spending_limit"] = limit
        setter = getattr(self._config(), "set_action_card_settings", None)
        if callable(setter):
            setter(spending_limit=limit)
        self._refresh_spending()
        self._redraw()
        return True

    def _set_fast_cast(self, value):
        self._set_settings(fast_cast=bool(value))

    def _set_credit_limit(self, value):
        self._set_settings(credit_limit=value)

    def _set_reduced_motion(self, value):
        self._set_settings(reduced_motion=bool(value))

    def _draw_charge_quote(self, engine):
        credits = getattr(engine, "next_charge_credits", None)
        total = getattr(engine, "estimated_credits", None)
        imgui.text_wrapped(_T("Next charge: {credits} credits").format(credits=credits if credits is not None else "…"))
        if total is not None:
            imgui.text_wrapped(_T("Estimated workflow total: {credits} credits").format(credits=total))
        if getattr(engine, "spent_credits", 0):
            imgui.text_wrapped(_T("Already used: {credits} credits").format(credits=engine.spent_credits))

    def _draw_status(self, unit, phase, task=None, *, acknowledge_result=True):
        if task is None:
            return
        service = task.engine
        imgui.text_wrapped(str(getattr(service, "target_label", "") or self.selection_label))
        imgui.spacing()
        imgui.push_style_color(imgui.Col.TEXT, _TEXT)
        imgui.text_wrapped(_T(_PHASE_LABELS.get(phase, "Preparing the model reference")))
        imgui.pop_style_color()
        if task is not None and task.queue_reason:
            imgui.text_wrapped(_T(task.queue_reason))
            if task.queue_reason == "Waiting for a local generation slot":
                scheduler = getattr(self.service, "_scheduler", None)
                if scheduler is not None:
                    imgui.text(_T("Generation slots: {running}/{limit}").format(
                        running=scheduler.running_count, limit=scheduler.max_concurrent))
        error = str(getattr(service, "error", "") or "")
        if error:
            imgui.text_wrapped(_T(error))
        if phase == "confirm":
            self._draw_charge_quote(service)
        elif phase == "cancelled" and service.busy:
            imgui.text_wrapped(_T("Canceling the previous card task. Please wait."))
        elif phase not in _IDLE | {"error", "cancelled", "ready", "preview", "uncertain"}:
            from ..cards.activity import card_activity_status
            snapshot = card_activity_status(task, self._activity_tracker) or {}
            progress = snapshot.get("progress")
            if isinstance(progress, (int, float)):
                imgui.push_style_color(imgui.Col.PLOT_HISTOGRAM, self._card_accent())
                try:
                    imgui.progress_bar(min(1., max(0., progress)), (-1, 7 * unit), "")
                finally:
                    imgui.pop_style_color()
            else:
                # Bounded moving segment communicates work without claiming a
                # provider percentage. Reduced-motion mode leaves it static.
                start = tuple(imgui.get_cursor_screen_pos())
                width = imgui.get_content_region_avail()[0]
                dl = imgui.get_window_draw_list()
                theme = get_theme()
                track = theme.palette.border if theme.name == "neon" else (.16, .20, .18, 1.)
                draw_smooth_rect_filled(dl, start, (start[0] + width, start[1] + 5 * unit), imgui.get_color_u32(track), 3 * unit, target="controls")
                offset = 0. if effects_policy.reduced_motion(self._settings["reduced_motion"] or focus_enabled()) else (time.monotonic() % 1.8) / 1.8
                left = start[0] + (width * .68) * offset
                draw_smooth_rect_filled(dl, (left, start[1]), (left + width * .32, start[1] + 5 * unit), imgui.get_color_u32(self._card_accent()), 3 * unit, target="controls")
                imgui.dummy((width, 9 * unit))
        workspace = getattr(self.app, "card_workspace", None)
        if workspace is not None:
            from .card_result_inline import draw_record_result_actions
            for record in workspace.task_results(task.id):
                imgui.spacing()
                draw_record_result_actions(self.app, workspace, record, acknowledge=acknowledge_result)

    def _task_callback(self, task_id, action, *args):
        # Capture the quote/attempt on press as well as the task. A delayed
        # confirmation must never authorize a later stage or a retried run.
        task = self.service.get_task(task_id)
        if task is None:
            return lambda: None
        expected = self._activity_action_key(task)
        def execute():
            current = self.service.get_task(task_id)
            if current is None or self._activity_action_key(current) != expected:
                return False
            completed_attempt = getattr(current, "activity_attempt", 1)
            result = getattr(self.service, action)(*args, task_id=task_id)
            if result and action in {"show_result", "place_result", "switch_version"}:
                self.acknowledge_activity(task_id, attempt=completed_attempt)
            return result
        return execute

    @staticmethod
    def _activity_action_key(task):
        engine = task.engine
        stage = getattr(engine, "stage", getattr(engine, "_confirm_stage", ""))
        refinement = getattr(engine, "refinement", None)
        child = getattr(engine, "child", None) or getattr(refinement, stage, None)
        return (id(engine), getattr(task, "activity_attempt", 1), task.phase, stage,
                getattr(engine, "next_charge_credits", None), id(getattr(child, "quote", None)),
                getattr(engine, "_quote_times", {}).get(stage), getattr(refinement, "version_mode", None))

    def draw_activity_detail(self, task_id, unit, width):
        """Draw task content inside the island-owned, scrollable detail surface."""
        self.activity_control_rects = {}
        task = self.service.get_task(task_id)
        if task is None or self._closed:
            return False
        # A quote change between press and release must change the native
        # button identity too, not only the later TIMER callback guard.
        imgui.push_id("card-activity:" + task.id + ":" + repr(self._activity_action_key(task)))
        try:
            self._draw_status(unit, task.phase, task, acknowledge_result=False)
            from ..cards.activity import card_activity_status
            snapshot = card_activity_status(task, self._activity_tracker) or {}
            steps = snapshot.get("task_steps", ())
            if len(steps) > 1:
                imgui.spacing()
                for step in steps:
                    marker = {"completed": "✓", "in_progress": "›", "failed": "!", "cancelled": "−"}.get(step.status, "·")
                    imgui.text_wrapped(marker + "  " + _T(step.content))
            imgui.spacing()
            # Full-width actions stay readable in narrow viewports and scroll
            # with the content instead of extending underneath Blender chrome.
            for row in self._task_button_rows(task.phase, task):
                for key, label, callback, primary, *state in row:
                    enabled = bool(state[0]) if state else True
                    if scene_button("##CardActivity:" + key, _T(label), size=(width, 36 * unit),
                                    unit=unit, kind="tile", primary=primary, enabled=enabled, label_size=16):
                        self._enqueue(callback)
                    lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
                    self.activity_control_rects[key] = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
        finally:
            imgui.pop_id()
        return True

    def _task_button_rows(self, phase, task=None):
        task = task or self._viewed_task()
        if task is None:
            return ()
        service = task.engine
        callback = lambda action, *args: self._task_callback(task.id, action, *args)
        if phase == "confirm":
            return ((("confirm", "Confirm cast", callback("confirm"), True, service.can_confirm),
                     ("cancel", "Cancel", callback("cancel"), False)),)
        if phase in {"ready", "preview"} and not service.is_refinement:
            return ((("preview", "View result", callback("show_result"), False),
                     ("place", "Place in scene", callback("place_result"), True, service.can_place_result)),)
        if phase == "ready":
            return ((("preview", "Preview new version", callback("show_result"), True),),)
        if phase == "preview":
            mode = getattr(getattr(service, "refinement", None), "version_mode", "original")
            action, label = ("revert", "Restore original") if mode == "apply" else ("apply", "Use new version")
            return ((("original", "Original", callback("switch_version", "original"), False),
                     ("preview", "New version", callback("switch_version", "preview"), False)),
                    ((action, label, callback("switch_version", action), True),))
        if phase in {"error", "cancelled"}:
            if getattr(service, "setup_kind", "") == "login":
                return ((("settings", "Sign in", lambda: self._open_settings("account"), True),
                         ("retry", "Try again", callback("retry"), False, service.can_retry)),)
            return ((("retry", "Try again", callback("retry"), True, service.can_retry),
                     ("settings", "Preferred models", lambda: self._open_settings("generation"), False)),)
        if phase == "uncertain":
            return ((("history", "Open generation history", lambda: self._show_history(task.id), True),),)
        return ((("cancel", "Cancel", callback("cancel"), False),),) if phase not in _IDLE else ()

    def _status_buttons(self, unit, buttons, *, width=None):
        start = tuple(imgui.get_cursor_screen_pos())
        width = imgui.get_content_region_avail()[0] if width is None else width
        gap = 8 * unit
        button_w = (width - gap * (len(buttons) - 1)) / len(buttons)
        for index, button in enumerate(buttons):
            key, label, callback, primary, *state = button
            rect = (start[0] + index * (button_w + gap), start[1], button_w, 36 * unit)
            if self._button(key, label, rect, unit, primary=primary, enabled=state[0] if state else True):
                self._enqueue(callback)

    def _draw_drag(self, dl, unit):
        card = self._card(self._press_card_id)
        if self.target_rect:
            lo, hi = self.target_rect
            tint = self._card_accent() if self.target_enabled else _DANGER
            dl.add_rect(lo, hi, imgui.get_color_u32((*tint[:3], .8)), 8 * unit, thickness=2 * unit)
            if self._panel_destination is not None and self._panel_navigation is not None:
                progress = self._panel_navigation.progress
                dl.add_line((lo[0] + 3 * unit, hi[1] - 3 * unit),
                            (lo[0] + 3 * unit + max(0., hi[0] - lo[0] - 6 * unit) * progress, hi[1] - 3 * unit),
                            imgui.get_color_u32(self._card_accent()), 3 * unit)
        if card is not None:
            x, y, w, h = self.preview_rect
            for spread, alpha in ((4, .035), (2, .045), (0, .065)):
                pad = spread * unit
                paint_box(dl, (x - pad, y + 3 * unit - pad), (x + w + pad, y + h + 3 * unit + pad),
                          BoxStyle(13 * unit + pad, (.01, .025, .02, alpha)), target="surfaces")
            self._draw_card(dl, self.preview_rect, unit, card)
        x, y, w, h = self.drag_indicator_rect
        tint = self._card_accent() if self.target_enabled else _DANGER if self._target_object is not None else _MUTED
        theme = get_theme()
        strokes = () if theme.name == "neon" else (((*tint[:3], .6), max(.7 * unit, 1.)),)
        paint_box(dl, (x, y), (x + w, y + h), BoxStyle(8 * unit, self._card_accent() if self.target_enabled else _INK, strokes), target="surfaces")
        label = self.target_name if self.target_enabled else _T(self.target_reason)
        on_accent = theme.controls.buttons.selected.label.normal if theme.name == "neon" else _INK
        self._label(dl, (x + 7 * unit, y, w - 14 * unit, h), label, unit, 11,
                    on_accent if self.target_enabled else tint, align=(.5, .5))
