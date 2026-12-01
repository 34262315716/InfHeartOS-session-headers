"""Card task details belong to the activity island, not to a second task host.

This surface owns presentation only. Executors, quotes and result actions stay
with the card service and workspace; opening or closing never executes a card.
"""
from __future__ import annotations

from slimgui import imgui

from ..gui.panel_header import PanelHeaderState, PanelHeaderAction, draw_panel_header

from ...i18n import _T
from ..gui.overlay_manager import OverlayLevel
from ..gui.scene_surfaces import draw_framed_surface
from ..gui.window_bounds import get_scene_content_rect


def card_detail_height(kind, target, *, waiting_count=0):
    """Choose stable logical heights from task state, never frame text metrics.

    Long text and result actions scroll within the surface. Status/progress
    wording changes cannot grow it across the viewport while the user reads.
    """
    if kind == "card_agent_charge":
        height = 248
    else:
        phase = getattr(target, "phase", "")
        refinement = bool(getattr(getattr(target, "engine", None), "is_refinement", False))
        if phase == "confirm":
            height = 328 if refinement else 272
        elif phase in {"ready", "preview"}:
            height = 384 if refinement else 320
        elif phase in {"error", "uncertain"}:
            height = 312
        elif phase == "queued":
            height = 300 if refinement else 252
        elif phase == "cancelled":
            height = 224
        else:
            height = 300 if refinement else 232
    return min(440, height + (42 if waiting_count > 1 else 0))


def card_detail_geometry(safe, header, unit, *, desired_height=272, anchor=None):
    """Keep a usable scroll surface even below a compact or very low header."""
    gap = min(8 * unit, safe.width * .02, safe.height * .02)
    width = max(1., min(520 * unit, safe.width - gap * 2))
    height = max(1., min(desired_height * unit, safe.height - gap * 2))
    if anchor is not None:
        # A result acknowledges itself once shown. The summary may then fade
        # away, but that cannot move an already visible close/action target.
        x = max(safe.x_min + gap, min(anchor[0], safe.x_max - gap - width))
        y = max(safe.y_min + gap, min(anchor[1], safe.y_max - gap - min(height, 220 * unit)))
        return x, y, width, max(1., min(height, safe.y_max - gap - y))
    center = header[0] + header[2] * .5 if header else safe.x_min + safe.width * .5
    x = max(safe.x_min + gap, min(center - width * .5, safe.x_max - gap - width))
    below = header[1] + header[3] + gap if header else safe.y_min + gap
    room = safe.y_max - gap - below
    if room >= min(220 * unit, height):
        y, height = below, min(height, room)
    else:
        # The detail's own back/close controls replace the header in a short
        # viewport. Do not make it inaccessible merely because it cannot fit
        # underneath the shared OS row.
        y = safe.y_min + gap
    return x, y, width, height


class CardActivityDetail:
    def _init_card_activity(self):
        self._card_detail_header = PanelHeaderState()
        self._card_detail_id = ""
        self._card_detail_kind = ""
        self._card_attention = []
        self._card_auto_attention = None
        self._card_read_pending = set()
        self._card_arrival_origins = {}
        self._card_detail_anchor = None
        self._card_detail_read_identity = None
        self.card_detail_rect = None
        self._tasks_requested = False

    @property
    def card_detail_task_id(self):
        return self._card_detail_id

    @property
    def card_detail_kind(self):
        return self._card_detail_kind

    def _card_target(self, kind, task_id):
        if kind == "card_agent_charge":
            workspace = getattr(self.app, "card_workspace", None)
            return getattr(workspace, "_agent_charges", {}).get(task_id)
        service = getattr(getattr(self.app, "action_cards", None), "service", None)
        return service.get_task(task_id) if service is not None else None

    def _card_redraw(self):
        self._next_poll = 0.
        self.app._tag_host_redraw()

    def arrive_card_task(self, task_id, origin=None):
        """TIMER handoff: play one finite arrival without forcing details open."""
        task_id = str(task_id).removeprefix("action_card:")
        if self._closed or self._card_target("action_card", task_id) is None:
            return False
        if origin is not None:
            origin = tuple(float(value) for value in origin[:2])
            self._card_arrival_origins["action_card:" + task_id] = origin
        else:
            # The host TIMER may observe a just-cast task after its gesture
            # supplied the real origin. Observation must not erase it.
            self._card_arrival_origins.setdefault("action_card:" + task_id, None)
        self._card_redraw()
        return True

    def reveal_card_task(self, task_id, *, attention=False, origin=None):
        """Open one exact card task, or queue a non-stealing approval request."""
        task_id = str(task_id).removeprefix("action_card:")
        if origin is not None:
            self.arrive_card_task(task_id, origin)
        return self._reveal_card_activity("action_card", task_id, attention=attention)

    def reveal_card_charge(self, action_id, *, attention=True):
        return self._reveal_card_activity("card_agent_charge", str(action_id), attention=attention)

    def _reveal_card_activity(self, kind, task_id, *, attention):
        if self._closed or self._card_target(kind, task_id) is None:
            return False
        key = (kind, task_id)
        selected = (self._card_detail_kind, self._card_detail_id)
        if attention:
            if key not in self._card_attention:
                self._card_attention.append(key)
            if selected == key:
                return True
            # Multiple arrivals remain visible in the shared list. They cannot
            # replace a quote the user is reading or immediately reopen after
            # the user explicitly closes the detail.
            if self._card_detail_id or self.expanded or self._card_auto_attention:
                self._card_redraw()
                return True
            self._card_auto_attention = key
        else:
            self._card_auto_attention = None
            self._card_detail_kind, self._card_detail_id = key
            self._card_detail_anchor = None
            target = self._card_target(kind, task_id)
            self._card_detail_read_identity = self._card_result_identity(target) if kind == "action_card" else None
            self.expanded = False
            self._tasks_requested = False
        self._card_redraw()
        return True

    def _sync_card_attention(self):
        live = []
        for kind, task_id in self._card_attention:
            target = self._card_target(kind, task_id)
            if target is not None and (kind == "card_agent_charge" or target.phase == "confirm"):
                live.append((kind, task_id))
        self._card_attention = live
        pending = self._card_auto_attention
        if pending and pending not in live:
            self._card_auto_attention = None
        elif pending and not self._card_detail_id:
            manager = getattr(self.app, "overlay_manager", None)
            dragging = getattr(getattr(self.app, "action_cards", None), "dragging", False)
            asset_drag = getattr(getattr(self.app, "asset_drag", None), "payload", None)
            if not (getattr(manager, "native_popup_active", False) or dragging or asset_drag
                    or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)):
                self._card_detail_kind, self._card_detail_id = pending
                self._card_detail_anchor = None
                self._card_detail_read_identity = None
                self._card_auto_attention = None
                self.expanded = False
                self._tasks_requested = False

    def _close_card_detail(self, *, show_tasks=False):
        self._card_detail_id = self._card_detail_kind = ""
        self._card_detail_anchor = None
        self._card_detail_read_identity = None
        self.card_detail_rect = None
        self._card_auto_attention = None
        self._clear_card_detail_controls()
        self.expanded = self._tasks_requested = bool(show_tasks)
        manager = getattr(self.app, "overlay_manager", None)
        if manager is not None:
            manager.invalidate_owner("scene:activity:card-detail")
        self._card_redraw()

    def collapse(self) -> None:
        """Close the task list and any detail, so the next header click opens it again."""
        self._close_card_detail()

    def toggle_tasks(self):
        """Global task entry. Closing presentation never cancels work."""
        if self._closed:
            return False
        opened = not (self.expanded or self._card_detail_id or self._tasks_requested)
        self._close_card_detail(show_tasks=opened)
        return opened

    @staticmethod
    def _card_result_identity(target):
        phase = getattr(target, "phase", "")
        if phase not in {"ready", "preview", "error", "uncertain"}:
            return None
        return (target.id, getattr(target, "activity_attempt", 1),
                "completed" if phase in {"ready", "preview"} else phase)

    def _queue_card_read(self, task_id):
        cards = getattr(self.app, "action_cards", None)
        target = self._card_target("action_card", task_id)
        attempt = getattr(target, "activity_attempt", 1)
        key = (task_id, attempt)
        if (cards is None or target is None or target.phase not in {"ready", "preview", "error", "uncertain"}
                or key in self._card_read_pending or cards.activity_is_read(task_id)):
            return
        # A quote/running detail already on screen is not evidence that the
        # user noticed its newly completed result. Only an explicit revisit of
        # this terminal attempt arms automatic read; result actions share their
        # own visibility acknowledgement through the existing result host.
        if self._card_result_identity(target) != self._card_detail_read_identity:
            return
        self._card_read_pending.add(key)

        def read(_context, task_id=task_id, cards=cards, attempt=attempt):
            self._card_read_pending.discard((task_id, attempt))
            if not self._closed and getattr(self.app, "action_cards", None) is cards:
                cards.acknowledge_activity(task_id, attempt=attempt)
                self._next_poll = 0.

        self.app.schedule_action(read)

    def _clear_card_detail_controls(self):
        cards = getattr(self.app, "action_cards", None)
        if cards is not None:
            cards.activity_control_rects = {}
        workspace = getattr(self.app, "card_workspace", None)
        charge_ui = getattr(workspace, "_agent_charge_ui", None)
        if charge_ui is not None:
            charge_ui.control_rects.clear()
        for key in tuple(getattr(self, "control_rects", {})):
            if key.startswith("card-detail:"):
                self.control_rects.pop(key, None)

    def _draw_card_activity_overlays(self):
        self._clear_card_detail_controls()
        self.card_detail_rect = None
        if not (self._card_detail_id or self._card_auto_attention or self._tasks_requested):
            return

        def draw():
            if self._closed:
                return
            self._draw_card_detail()

        manager = getattr(self.app, "overlay_manager", None)
        defer = getattr(manager, "defer_window", None)
        if callable(defer):
            # Main windows (including the hand and card pool) submit first;
            # native modals continue to be authoritative above this surface.
            defer("scene:activity:card-detail", draw, level=OverlayLevel.FLOATING)
        else:
            draw()

    def _draw_card_detail(self):
        self.card_detail_rect = None
        self._sync_card_attention()
        kind, task_id = self._card_detail_kind, self._card_detail_id
        if not task_id:
            return
        target = self._card_target(kind, task_id)
        if target is None:
            self._close_card_detail(show_tasks=True)
            return
        manager = getattr(self.app, "overlay_manager", None)
        if getattr(manager, "native_popup_active", False) or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP):
            return
        unit, safe = self._unit, get_scene_content_rect(self.app)
        desired_height = card_detail_height(kind, target, waiting_count=len(self._card_attention))
        x, y, width, height = self._card_detail_geometry(safe, unit, desired_height)
        footer_height = min(42 * unit, height * .25) if len(self._card_attention) > 1 else 0
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (12 * unit, 0))
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
                 | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_BACKGROUND
                 | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_SCROLLBAR
                 | imgui.WindowFlags.NO_FOCUS_ON_APPEARING)
        try:
            shown, _ = imgui.begin("##ActivityCardDetails", False, flags)
            try:
                self._publish_window("scene:activity:card-detail")
                self.card_detail_rect = (x, y, width, height)
                dl = imgui.get_window_draw_list()
                draw_framed_surface(dl, (x, y), (x + width, y + height), theme=self._theme,
                                    unit=unit, rounding=14 * unit)
                if not shown:
                    return
                imgui.set_cursor_screen_pos((x + 12 * unit, y + 6 * unit))
                # The asset bench's header coordinates (unit 1); the body keeps the panel unit.
                header = draw_panel_header(self.app.font_manager, self._card_detail_header, "CardActivityHeader",
                    str(getattr(target, "title", "Card task")), "material_symbols/task_alt", width=width - 24 * unit,
                    actions=(PanelHeaderAction("back", "material_symbols/arrow_back", "Activities"),))
                for key, rect in {"close": header.close_rect, **header.action_rects}.items():
                    hx, hy, hw, hh = rect
                    self.control_rects["card-detail:" + key] = ((hx, hy), (hx + hw, hy + hh))
                if header.action == "back":
                    self._close_card_detail(show_tasks=True)
                    return
                if header.closed:
                    self._close_card_detail()
                    return
                header_height = header.title_rect[1] + header.title_rect[3] - y + 6 * unit
                imgui.set_cursor_screen_pos((x + 12 * unit, y + header_height))
                visible = imgui.begin_child("##ActivityCardBody:" + kind + ":" + task_id,
                    (max(1., width - 24 * unit), max(1., height - header_height - footer_height - 10 * unit)))
                try:
                    if visible:
                        imgui.push_font(imgui.get_font(), 15 * unit)
                        try:
                            available = imgui.get_content_region_avail()[0]
                            if kind == "card_agent_charge":
                                exists = self.app.card_workspace.draw_activity_charge(task_id, unit, available)
                            else:
                                exists = self.app.action_cards.draw_activity_detail(task_id, unit, available)
                                if exists:
                                    self._queue_card_read(task_id)
                            if not exists:
                                self._close_card_detail(show_tasks=True)
                        finally:
                            imgui.pop_font()
                finally:
                    imgui.end_child()
                if footer_height:
                    imgui.set_cursor_screen_pos((x + 12 * unit, y + height - footer_height))
                    label = _T("{count} tasks need your input").format(count=len(self._card_attention))
                    if self._action_button("card-detail:waiting", label, width - 24 * unit):
                        self._close_card_detail(show_tasks=True)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var()

    def _card_detail_geometry(self, safe, unit, desired_height):
        rect = card_detail_geometry(safe, self.header_rect, unit, desired_height=desired_height,
                                    anchor=self._card_detail_anchor)
        if self._card_detail_anchor is None:
            self._card_detail_anchor = rect[:2]
        return rect

    def _draw_empty_tasks(self, safe):
        if not self._tasks_requested or self._card_detail_id:
            return
        if (getattr(getattr(self.app, "overlay_manager", None), "native_popup_active", False)
                or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)):
            return
        unit = self._unit
        x, y, width, height = card_detail_geometry(safe, self.header_rect, unit, desired_height=132)
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
                 | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_BACKGROUND)
        opened, _ = imgui.begin("##ActivityEmptyTasks", False, flags)
        try:
            self._publish_window("scene:activity:card-detail")
            self.card_detail_rect = (x, y, width, height)
            dl = imgui.get_window_draw_list()
            draw_framed_surface(dl, (x, y), (x + width, y + height), theme=self._theme, unit=unit)
            if opened:
                imgui.set_cursor_screen_pos((x + 16 * unit, y + 12 * unit))
                header = draw_panel_header(self.app.font_manager, self._card_detail_header, "EmptyActivityHeader",
                                           "Activities", "material_symbols/task_alt", width=width - 32 * unit)
                hx, hy, hw, hh = header.close_rect
                self.control_rects["card-detail:close"] = ((hx, hy), (hx + hw, hy + hh))
                if header.closed:
                    self._close_card_detail()
                body_y = header.title_rect[1] + header.title_rect[3] + 8 * unit
                self._label(dl, (x + 16 * unit, body_y), (x + width - 16 * unit, y + height - 12 * unit),
                            _T("No tasks need attention"), size=15, color=self._theme.palette.text_muted)
        finally:
            imgui.end()
