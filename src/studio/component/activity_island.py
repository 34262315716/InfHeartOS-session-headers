"""A silent, viewport-local view of existing work; it never submits new work."""
from __future__ import annotations

from dataclasses import replace
import time
from typing import TYPE_CHECKING

from slimgui import imgui

from ..approvals import ApprovalCenter
from ..agent.runtime.training_narration import TrainingNarrationEvent, TrainingNarrationRhythm
from ..agent.runtime.companion_narration import CompanionNarrationEvent
from ..agent.runtime.companion_activity import aggregate_companion_activity
from ..agent.sessions.index import is_loaded
from ..gui.app.themes import get_theme
from ..gui.overlay_manager import OverlayLevel
from ..gui.window_bounds import clamp_pos
from ..scene_actions.activity import (Activity, ActivityFeed, TERMINAL_STATES, WAITING_STATES, history_activity, session_activity,
                                      status_activity, agent_result_activity, notification_activity)
from ...notification.center import NotificationCenter
from .activity_island_view import ActivityIslandView
from .card_activity_detail import CardActivityDetail
from .asset_preparation_activity import AssetPreparationActivity
from .scene_drop_activity import SceneDropActivity
from .live_commentary import LiveCommentary
from ...i18n import _T
from ...logger import logger

if TYPE_CHECKING:
    import bpy


class ActivityIsland(SceneDropActivity, AssetPreparationActivity, CardActivityDetail, ActivityIslandView):
    def __init__(self, app):
        self.app = app
        self._feed = ActivityFeed(time.time())
        self._next_poll = 0.0
        self._closed = False
        self.expanded = False
        self.window_rect = None
        self.detail_rect = None
        self._theme = None
        self._notice_detail = None
        self._notice_detail_requested = False
        self._init_view()
        self._init_card_activity()
        self._init_asset_preparation()
        self._init_scene_drop_activity()

    def _records(self):
        panel = self.app.agent_panel
        host = panel.__dict__.get("hero_tasks")
        if host is None:
            yield from self._raw_records()
            return
        summaries = host.activity_snapshot()
        owned = {"cards": set(), "generation": set(), "agent_keys": set(), "active_sessions": set()}
        store = self.app.card_workspace.result_store
        jobs = {item["id"] for item in summaries}
        active = {item["id"] for item in summaries if item["status"] not in {"completed", "cancelled", "failed"}}
        if store is not None:
            for record in store.records.values():
                owner = record.origin.get("hero_task", {})
                if owner.get("job_id") not in jobs:
                    continue
                if record.task_id:
                    owned["cards"].add(record.task_id)
                owned["generation"].update(record.origin.get("generation_task_ids", ()))
                if record.run_id and record.session_id:
                    owned["agent_keys"].add("agent:" + record.session_id + ":" + record.run_id)
                if record.session_id and owner.get("job_id") in active and record.status in {"queued", "running", "pending", "submitted"}:
                    owned["active_sessions"].add(record.session_id)
        by_backend = {step.get("backend_task_id"): summary for summary in summaries
                      for step in summary.get("steps", ()) if step.get("backend_task_id")}
        for identifier in by_backend:
            owned["cards"].add(identifier)
        records = tuple(self._raw_records())
        for item in records:
            if item.kind == "action_card" and item.target_id in owned["cards"]:
                owned["generation"].update(item.generation_task_ids)
                summary = by_backend.get(item.target_id)
                if summary is not None:
                    summary.setdefault("owned_generation_ids", []).extend(item.generation_task_ids)
        yield from aggregate_companion_activity(records, summaries, owned)

    def _raw_records(self):
        yield from self._preparation_records()
        yield from self._scene_drop_records()
        app = self.app
        # Runtime readiness has no permanent top-row control; only work in
        # progress or a blocking failure appears here.
        center = getattr(app, "component_center", None)
        components = status_activity(center.activity_status() if center is not None else None, kind="components")
        if components is not None:
            yield components
        discovery = app.focus_discovery.activity
        if discovery is not None:
            yield discovery
        actions = getattr(app, "scene_actions", None)
        local = status_activity(getattr(actions, "activity_status", None), kind="local")
        if local is not None:
            yield local
        forge = getattr(app, "forge", None)
        forge_status = getattr(forge, "activity_status", None)
        if forge_status is not None:
            forge_status = dict(forge_status, attachments=getattr(forge, "attachments", ()),
                                results=getattr(forge, "results", ()))
        forging = status_activity(forge_status, kind="forge")
        if forging is not None:
            yield forging
        refinement = getattr(app, "refinement", None)
        refining = status_activity(getattr(refinement, "activity_status", None), kind="refinement")
        if refining is not None:
            yield refining
        cards = getattr(app, "action_cards", None)
        card_statuses = getattr(cards, "activity_statuses", None)
        if card_statuses is None:
            card_statuses = (getattr(cards, "activity_status", None),)
        for status in card_statuses:
            card = status_activity(status, kind="action_card")
            if card is not None:
                yield card
        workspace = getattr(app, "card_workspace", None)
        for charge in tuple(getattr(workspace, "_agent_charges", {}).values()):
            yield Activity("card_agent_charge:" + charge.action_id, "card_agent_charge", charge.title,
                           "waiting_for_user", "Usage-based cost", target_id=charge.action_id, can_cancel=True)
        drafts = getattr(app, "generation_drafts", None)
        for status in getattr(drafts, "activity_statuses", ()):
            service = getattr(drafts, "services", {}).get(status.get("result_id"))
            if service is not None:
                status = dict(status, attachments=getattr(service, "attachments", ()))
            record = status_activity(status, kind="generation_draft")
            if record is not None:
                yield record
        panel = getattr(app, "agent_panel", None)
        service = getattr(panel, "service", None)
        tickets = ApprovalCenter.get_instance().snapshot()
        approval_ids = {ticket.session_id for ticket in tickets if ticket.session_id}
        if service is not None:
            from ..agent.runtime.activity_records import activity_run_key
            _, session_ids = service.session_ids_snapshot()
            running_ids = service.running_session_ids()
            results_snapshot = getattr(service, "activity_results_snapshot", None)
            has_run_results = callable(results_snapshot)
            if has_run_results:
                for result in results_snapshot():
                    if result.session_id in session_ids:
                        record = agent_result_activity(result)
                        owner = service.get_session(result.session_id)
                        if owner is not None and getattr(owner, "kind", "") == "subagent":
                            record = replace(record, background=True)
                        yield record
            for session_id in sorted(session_ids):
                session = service.get_session(session_id)
                if session is None:
                    continue
                waiting = service.is_waiting_for_user(session_id)
                settled = (has_run_results and session_id not in running_ids and not waiting
                           and session_id not in approval_ids)
                # An unloaded history handle's indexed status is its body status; reading
                # the transcript lock here would load every settled conversation from disk.
                if settled and not is_loaded(session) and session.run_status in TERMINAL_STATES:
                    continue
                with session.transcript.lock:
                    if settled and session.run_status in TERMINAL_STATES:
                        continue
                    record = session_activity(session, running=session_id in running_ids,
                                              waiting=waiting, approval=session_id in approval_ids,
                                              run_key=activity_run_key(session))
                root_id = getattr(session, "root_session_id", "")
                if getattr(session, "kind", "") == "subagent":
                    record = replace(record, background=True)
                if root_id and root_id != session_id:
                    root = service.get_session(root_id)
                    if root is not None and (getattr(root, "job_id", "") or getattr(root, "origin_label", "")):
                        record = replace(record, background=True)
                if session_id in approval_ids:
                    notice = next((ticket.notice for ticket in tickets if ticket.session_id == session_id and ticket.notice), "")
                    if notice:
                        record = replace(record, message=str(notice))
                if not has_run_results or not record.terminal:
                    yield record
        else:
            session_ids = ()
        self._agent_live_ids = frozenset(session_ids)
        for notice in NotificationCenter.snapshot(time.time()):
            record = notification_activity(notice)
            if record is not None:
                yield record
        # External/tool approvals without an Agent session remain discoverable.
        for ticket in tickets:
            if ticket.session_id in session_ids:
                continue
            yield Activity("approval:" + ticket.id, "approval", "Permission request", "approval",
                           str(ticket.notice or ""), target_id=ticket.id)
        client = getattr(app, "client", None)
        history = getattr(client, "history", None) or getattr(getattr(app, "history_panel", None), "_history", None)
        manager = getattr(client, "task_manager", None)
        unread_keys = {item.key for item in self._feed.unread_items}
        for item in tuple(getattr(history, "items", ())):
            task = manager.get_task(item.task_id) if manager is not None else None
            can_cancel = task is not None and not task.state.is_terminal()
            fresh = (not item.status in {"success", "completed", "failed", "cancelled", "error"}
                     or float(getattr(item, "finished_at", 0) or 0) >= self._feed.started_at
                     or "generation:" + str(item.task_id) in unread_keys
                     or "generation:" + str(item.task_id) in self._feed._observed_active)
            record = history_activity(item, can_cancel=can_cancel, include_previews=fresh)
            if record is not None:
                yield record

    def activate_commentary(self, *, right_click: bool = False) -> None:
        """Handle the header action even before the first activity poll."""
        if self._closed:
            return
        if self._commentary is None:
            self._commentary = LiveCommentary(self.app, self)
        if right_click:
            self._commentary.header_right_click()
        else:
            self._commentary.activate_header()

    def offer_training(self, event: TrainingNarrationEvent) -> bool:
        """Publish local teaching feedback through the shared narrator."""
        if self._closed:
            return False
        if self._commentary is None:
            self._commentary = LiveCommentary(self.app, self)
        return self._commentary.offer_training(event)

    def offer_companion(self, event: CompanionNarrationEvent) -> bool:
        if self._closed:
            return False
        if self._commentary is None:
            self._commentary = LiveCommentary(self.app, self)
        return self._commentary.offer_companion(event)

    def clear_training(self, owner_id: str) -> None:
        """Release a lesson's queued/current speech without cancelling work."""
        if self._commentary is not None:
            self._commentary.clear_training(owner_id)

    def training_narration_rhythm(self, owner_id: str, step_id: str,
                                  now: float) -> TrainingNarrationRhythm | None:
        """Expose only a fresh, matching frame of the shared narrator."""
        if self._closed or self._commentary is None:
            return None
        return self._commentary.training_narration_rhythm(owner_id, step_id, now)

    def _refresh(self):
        now = time.time()
        clock = time.monotonic()
        if clock < self._next_poll:
            return
        self._next_poll = clock + 0.25
        records = tuple(self._records())
        if self._commentary is None:
            self._commentary = LiveCommentary(self.app, self)
        # Observe current run completions before unread filtering. Reading the
        # conversation must not swallow a just-finished foreground action.
        self._commentary.observe(tuple(item for item in records if item.kind != "companion"), clock)
        service = getattr(getattr(self.app, "agent_panel", None), "service", None)
        is_read = getattr(service, "activity_result_is_read", None)
        for item in self._feed.unread_items:
            if item.kind == "agent" and callable(is_read) and (
                    is_read(item.key) or item.target_id not in getattr(self, "_agent_live_ids", ())):
                self._feed.acknowledge(item.key)
        if callable(is_read):
            # Read state removes the badge, not the route back to a result.
            records = tuple(replace(item, acknowledged=True)
                            if item.kind == "agent" and item.terminal and is_read(item.key) else item
                            for item in records)
        self._feed.update(records, now)
        cards = getattr(self.app, "action_cards", None)
        card_is_read = getattr(cards, "activity_is_read", None)
        if callable(card_is_read):
            # Keep card ownership in the feed before acknowledging it so its
            # generated history stages cannot surface as duplicate results.
            for item in self._feed.unread_items:
                if item.kind == "action_card" and card_is_read(item.key.removeprefix("action_card:")):
                    self._feed.acknowledge(item.key)

    def _yields_to_handle(self, position) -> bool:
        """Whether the faded island lets ``position`` through to the transform handle under it."""
        return bool(self.__dict__.get("passes_through")) and self._contains(self.window_rect, position)

    @staticmethod
    def _contains(rect, position):
        if rect is None or position is None:
            return False
        x, y, width, height = rect
        return x <= position[0] <= x + width and y <= position[1] <= y + height

    def hit_test(self, position):
        if self._yields_to_handle(position):
            # Faded over a transform handle with the pointer on it: the press belongs to the handle.
            return False
        return (self._contains(self.window_rect, position)
                or self._contains(getattr(self, "header_rect", None), position)
                or self._contains(self.detail_rect, position)
                or self._contains(getattr(self, "card_detail_rect", None), position)
                or self._contains(getattr(self, "narration_rect", None), position)
                or self._contains(getattr(self, "invite_rect", None), position)
                or self._contains(getattr(self, "mode_line_rect", None), position)
                or self._contains(getattr(getattr(self, "_commentary", None), "entry_rect", None), position))

    def actor_for(self, session_id: str) -> tuple[str, str]:
        """The hero working in a conversation, as its island row names and shows it."""
        item = next((value for value in self._feed.items if value.kind == "agent" and value.target_id == session_id), None)
        if item is None:
            return "", ""
        return self._actor(item), item.avatar_path

    def close(self):
        self._closed = True
        self.expanded = False
        self.window_rect = self.detail_rect = None
        self._feed.close()
        self._notice_detail = None
        self._card_detail_id = self._card_detail_kind = ""
        self._card_detail_anchor = None
        self.card_detail_rect = None
        self._card_attention = []
        self._card_arrival_origins = {}
        self._tasks_requested = False
        self._card_auto_attention = None
        self._card_detail_read_identity = None
        if hasattr(self, "_close_view"):
            self._close_view()

    def _style(self):
        theme = get_theme()
        if theme is not self._theme:
            self._theme = theme
        return theme

    def _publish_window(self, owner):
        overlays = getattr(self.app, "overlay_manager", None)
        if overlays is not None:
            level = OverlayLevel.POPUP if owner.endswith(":menu") else OverlayLevel.FLOATING
            overlays.register_current_window(level=level, owner=owner)

    def _summary_position(self, safe, width, height, unit, *, minimum_height=None):
        gap = 8.0 * unit
        handle = getattr(self.app, "_scene_asset_handle_rect", None)
        handle_rect = ((handle[0][0], handle[0][1], handle[1][0] - handle[0][0],
                        handle[1][1] - handle[0][1]) if handle else None)
        bars = tuple(rect for rect in (getattr(self.app, "_tool_bar_window_rect", None),
                                       handle_rect,
                                       getattr(self.app, "_studio_mode_bar_rect", None),
                                       getattr(getattr(self.app, "space_map", None), "entry_rect", None)) if rect is not None)

        def overlaps(position, obstacle):
            x, y = position
            ox, oy, ow, oh = obstacle
            return x < ox + ow and x + width > ox and y < oy + oh and y + height > oy

        x = safe.x_min + (safe.width - width) * .5
        y = safe.y_min + 12.0 * unit
        for obstacle in sorted(bars, key=lambda rect: rect[1]):
            if overlaps((x, y), obstacle):
                y = obstacle[1] + obstacle[3] + gap
        clamp_height = height if minimum_height is None else minimum_height
        x, y = clamp_pos((x, y), (width, clamp_height), safe)
        forge = getattr(getattr(self.app, "forge", None), "rect", None)
        if forge is not None and overlaps((x, y), forge):
            ox, oy, ow, oh = forge
            # A tall workbench often leaves usable space beside its header.
            # Check actual room before clamping: clamping an invalid below-
            # workbench candidate would move the island back over the header.
            candidates = ((ox - width - gap, y), (ox + ow + gap, y),
                          (x, oy - height - gap), (x, oy + oh + gap))
            for candidate in candidates:
                cx, cy = candidate
                fits = safe.x_min <= cx and cx + width <= safe.x_max and safe.y_min <= cy and cy + height <= safe.y_max
                if fits and not any(overlaps(candidate, bar) for bar in bars):
                    return clamp_pos(candidate, (width, height), safe)
        return x, y


    def _navigate(self, item):
        if item.kind == "components":
            self.app.component_center.open()
            self.expanded = False
            return
        if item.kind == "companion":
            if self.app.agent_panel.reveal_companion_task(item.target_id):
                self._acknowledge(item)
                self.expanded = False
            return
        if item.kind == "focus_discovery":
            # The island reports a run; opening it shows that run's results, not a fresh panel.
            self.app.focus_discovery.open(reveal=True)
            self._acknowledge(item)
            return
        if item.kind == "scene_drop":
            self._scene_drop_detail_id = item.target_id
            self._acknowledge(item)
            return
        if item.kind == "asset_preparation":
            self._preparation_detail_id = item.target_id
            self._preparation_detail_requested = True
            return
        from ..panels.types import AIStudioPanelType
        app = self.app
        if item.kind == "notice":
            self._notice_detail = item
            self._notice_detail_requested = True
            return
        if item.kind == "agent":
            panel = app.agent_panel
            session = panel.service.get_session(item.target_id)
            if session is None:
                app.push_error_message(_T("The activity target is no longer available"))
                return
            if session.kind == "subagent":
                root = panel.service.get_session(session.root_session_id)
                if root is None:
                    app.push_error_message(_T("The activity target is no longer available"))
                    return
                panel._switch_session(root.id)
                panel._open_subagent_window(session.id)
            else:
                panel._switch_session(session.id)
                if getattr(item, "task_steps", ()) and hasattr(panel, "reveal_task_list"):
                    panel.reveal_task_list(session.id)
            app.select_active_panel(AIStudioPanelType.AI_AGENT)
            if item.message_id:
                if not panel.reveal_activity_message(session.id, item.message_id):
                    app.push_info_message(_T("The original result message is no longer available"))
                # The visible conversation acknowledges the exact result once
                # it has actually rendered, including ordinary session entry.
                self.expanded = False
                self.detail_rect = None
                return
        elif item.kind == "generation":
            panel = app.history_panel
            target = panel._history.find_by_task_id(item.target_id)
            if target is None:
                app.push_error_message(_T("The activity target is no longer available"))
                return
            app.set_scene_mode(False)
            panel._content_view = "history"
            panel._active_tab = None
            panel._viewer.selected_indices = {target.index}
            panel._viewer._detail_item = target
            panel._viewer._detail_popup_requested = True
        elif item.kind == "local":
            if not app.scene_actions.reveal_activity(item.key):
                app.push_error_message(_T("Activity details are no longer available"))
                return
        elif item.kind == "forge":
            forge = getattr(app, "forge", None)
            if forge is None or not forge.reveal_activity(item.key):
                app.push_error_message(_T("Activity details are no longer available"))
                return
        elif item.kind == "generation_draft":
            drafts = getattr(app, "generation_drafts", None)
            if drafts is None or not drafts.reveal_activity(item.key):
                app.push_error_message(_T("Activity details are no longer available"))
                return
        elif item.kind == "refinement":
            refinement = getattr(app, "refinement", None)
            if refinement is None or not refinement.reveal_activity(item.key):
                app.push_error_message(_T("Activity details are no longer available"))
                return
        elif item.kind == "action_card":
            target = self._card_target("action_card", item.key.removeprefix("action_card:"))
            revision_attempt = str(item.revision).rpartition(":attempt:")[2]
            if target is None or (revision_attempt.isdecimal()
                    and getattr(target, "activity_attempt", 1) != int(revision_attempt)):
                app.push_info_message(_T("Activity details are no longer available"))
                return
            if not self.reveal_card_task(item.key):
                app.push_error_message(_T("Activity details are no longer available"))
            return
        elif item.kind == "card_agent_charge":
            if not self.reveal_card_charge(item.target_id, attention=False):
                app.push_error_message(_T("Activity details are no longer available"))
            return
        # Pending external approvals already own the global modal. Do not
        # create another prompt or resolve the ticket from this summary.
        self._acknowledge(item)
        self.expanded = False
        self.detail_rect = None

    def _acknowledge(self, item):
        """Reading a result never resolves approvals or cancels running work."""
        if not item.terminal:
            return False
        if item.kind == "companion":
            self.app.agent_panel.hero_tasks.update_metadata(item.target_id, "settlement_notified", True)
        elif item.kind == "focus_discovery":
            self.app.focus_discovery.acknowledge(item.target_id)
        elif item.kind == "scene_drop":
            if not self._acknowledge_scene_drop(item):
                return False
        elif item.kind == "asset_preparation":
            record = self.app.asset_drag.preparations.records.get(item.target_id)
            if record is None or item.revision != f"{record.id}:attempt:{record.attempt}":
                return False
            record.acknowledged = True
        elif item.kind == "agent":
            service = getattr(getattr(self.app, "agent_panel", None), "service", None)
            acknowledge = getattr(service, "acknowledge_activity_result", None)
            if callable(acknowledge):
                acknowledge(item.key)
        elif item.kind == "action_card":
            cards = getattr(self.app, "action_cards", None)
            acknowledge = getattr(cards, "acknowledge_activity", None)
            if callable(acknowledge):
                task_id = item.key.removeprefix("action_card:")
                target = cards.service.get_task(task_id)
                attempt = getattr(target, "activity_attempt", 1)
                revision_attempt = str(item.revision).rpartition(":attempt:")[2]
                if revision_attempt.isdecimal():
                    attempt = int(revision_attempt)
                self.app.schedule_action(lambda _context, task_id=task_id, attempt=attempt: acknowledge(task_id, attempt=attempt))
        elif item.kind == "notice":
            notice = next((value for value in NotificationCenter.snapshot(time.time()) if value.id == item.notice_id), None)
            if notice is not None and notice.locked:
                return False
            current = notification_activity(notice) if notice is not None else None
            if current is not None and current.token != item.token:
                # An upsert while the detail is open must not acknowledge the
                # new body using the button belonging to the previous report.
                self._notice_detail = current
                self._next_poll = 0.0
                return False
            if notice is not None and not NotificationCenter.dismiss(item.notice_id, expected_revision=item.revision):
                self._next_poll = 0.0
                return False
        self._feed.acknowledge(item.key)
        self._next_poll = 0.0
        return True

    def _clear_results(self):
        for item in self._feed.unread_items:
            self._acknowledge(item)

    def _dismiss_attention(self, item):
        """Dismiss this failure reminder without changing its execution result."""
        current = next((value for value in self._feed.attention_items if value.key == item.key), None)
        if current is None or current.token != item.token or not self._acknowledge(item):
            return False
        self._feed.dismiss_attention(item.key, token=item.token)
        self._next_poll = 0.
        self.app._tag_host_redraw()
        return True

    def _draw_notice_detail(self):
        """Explicit reports have details even when no conversation was created."""
        self._draw_preparation_detail()
        from ..gui.scene_surfaces import draw_framed_surface
        from ..gui.window_bounds import get_scene_content_rect
        popup = "##ActivityNoticeDetails"
        if self._notice_detail_requested:
            imgui.open_popup(popup)
            self._notice_detail_requested = False
        item = self._notice_detail
        if item is None:
            return
        notice = next((value for value in NotificationCenter.snapshot(time.time())
                       if value.id == item.notice_id and value.dismissed_at is None), None)
        if notice is None:
            self._notice_detail = None
            return
        item = self._notice_detail = notification_activity(notice)
        unit = self._unit
        safe = get_scene_content_rect(self.app)
        width = min(440 * unit, safe.width)
        height = min(280 * unit, safe.height)
        imgui.set_next_window_size((max(1, width), max(1, height)), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (16 * unit, 14 * unit))
        opened = imgui.begin_popup(popup, imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_BACKGROUND)
        try:
            if not opened:
                self._notice_detail = None
                return
            self._publish_window("scene:activity:notice:menu")
            lo, size = imgui.get_window_pos(), imgui.get_window_size()
            self.detail_rect = (lo[0], lo[1], size[0], size[1])
            draw_framed_surface(imgui.get_window_draw_list(), lo, (lo[0] + size[0], lo[1] + size[1]),
                                theme=self._theme, unit=unit)
            available = imgui.get_content_region_avail()
            stacked = bool(item.target_id and available[0] < 370 * unit and available[1] >= 180 * unit)
            actions_height = (88 if stacked else 48) * unit
            # Both title and body scroll, so long reports cannot push actions out.
            visible = imgui.begin_child("##ActivityNoticeBody", (0, max(1, available[1] - actions_height)))
            try:
                if visible:
                    imgui.push_font(imgui.get_font(), 18.75 * unit)
                    try:
                        imgui.text_wrapped(item.title)
                    finally:
                        imgui.pop_font()
                    imgui.push_style_color(imgui.Col.TEXT, self._theme.palette.text_muted)
                    try:
                        imgui.text_wrapped(item.message)
                    finally:
                        imgui.pop_style_color()
            finally:
                imgui.end_child()
            button_width = max(1, available[0] if stacked or not item.target_id else
                               (available[0] - imgui.get_style().item_spacing[0]) * .5)
            if item.target_id and self._action_button("conversation:" + item.key, "Open conversation", button_width):
                self._navigate(replace(item, kind="agent", status="running", notice_id="", message_id=""))
                if self._acknowledge(item):
                    imgui.close_current_popup()
            if item.target_id and not stacked:
                imgui.same_line()
            if self._action_button("read:" + item.key, "Mark as read", button_width, enabled=not notice.locked):
                if self._acknowledge(item):
                    imgui.close_current_popup()
        finally:
            if opened:
                imgui.end_popup()
            imgui.pop_style_var()

    def _set_aside(self, item: Activity) -> None:
        """Hiding from the summary never pauses, approves or cancels the work."""
        if self._feed.set_aside(item):
            self.app._tag_host_redraw()

    def _move_back(self, item: Activity) -> None:
        self._feed.move_back(item)
        self.app._tag_host_redraw()

    def _quick_remove(self, item: Activity, action: str) -> None:
        if action == "aside":
            self._set_aside(item)
        elif action == "attention":
            self._dismiss_attention(item)
        elif action == "read":
            self._acknowledge(item)
        elif action == "forget":
            self._feed.forget(item.key)
        self._next_poll = 0.0
        self.app._tag_host_redraw()

    @staticmethod
    def _can_end(item: Activity) -> bool:
        """Waiting work that can end here; background work ends with its owner."""
        return (item.status in WAITING_STATES and not item.background
                and item.kind in {"agent", "approval", "card_agent_charge", "companion"})

    def _request_end(self, item: Activity) -> None:
        self._end_candidate = item
        self._end_mode = "end"
        self._end_requested = True

    def _end_task(self, item: Activity) -> None:
        """Confirmed end of waiting work through each owner's own cancel path."""
        if item.kind in {"card_agent_charge", "companion"}:
            self._cancel(item)
            return
        app = self.app

        def end(_context: bpy.types.Context | None, item: Activity = item) -> None:
            if self._closed:
                return
            if self._end_waiting(item):
                self._feed.move_back(item)
                app.push_info_message(_T("Task ended"))
            else:
                app.push_error_message(_T("Could not end this task"))
            self._next_poll = 0.0
            app._tag_host_redraw()

        app.schedule_action(end)

    def _end_waiting(self, item: Activity) -> bool:
        approvals = ApprovalCenter.get_instance()
        reason = "The user ended this task from the activity list"
        if item.kind == "approval":
            return approvals.resolve(item.target_id, approved=False, reason=reason)
        service = self.app.agent_panel.service
        session = service.get_session(item.target_id)
        if session is None:
            return False
        ended = False
        for ticket in approvals.snapshot():
            if ticket.session_id == session.id:
                ended = approvals.resolve(ticket.id, approved=False, reason=reason) or ended
        question = session.pending_question()
        if question is not None:
            ended = service.cancel_question(session.id, question.call_id)[0] or ended
        plan = session.pending_plan()
        if plan is not None:
            ended = service.cancel_plan(session.id, plan.call_id)[0] or ended
        if service.is_running(session.id):
            ended = service.stop(session.id) or ended
        return ended

    def _cancel(self, item):
        if item.kind == "companion":
            self.app.schedule_action(lambda _context: self.app.agent_panel.hero_tasks.cancel(item.target_id))
            return
        if item.kind == "focus_discovery":
            self.app.schedule_action(lambda _context: self.app.focus_discovery.stop())
            return
        if not item.can_cancel:
            return
        if item.kind == "scene_drop":
            self._cancel_scene_drop(item)
        elif item.kind == "asset_preparation":
            self._preparation_action(item, "cancel")
        elif item.kind == "agent":
            service = self.app.agent_panel.service
            session = service.get_session(item.target_id)
            if session is not None and not session.job_id and service.is_running(item.target_id):
                service.stop(item.target_id)
        elif item.kind == "generation":
            manager = self.app.client.task_manager
            task = manager.get_task(item.target_id)
            if task is not None and not task.state.is_terminal():
                manager.cancel_task(item.target_id)
        elif item.kind == "action_card":
            cards = getattr(self.app, "action_cards", None)
            service = getattr(cards, "service", None)
            task_id = item.key.removeprefix("action_card:")
            if service is not None:
                target = service.get_task(task_id)
                revision = str(item.revision)
                prefix = task_id + ":attempt:"
                if revision and (not revision.startswith(prefix) or not revision[len(prefix):].isdecimal()):
                    return
                # Use the version that produced the visible menu, never the
                # current task's attempt after a retry. Empty old snapshots
                # can only belong to the original attempt.
                attempt = int(revision[len(prefix):]) if revision else 1
                if target is None or getattr(target, "activity_attempt", 1) != attempt:
                    return
                def cancel_card(_context, service=service, task_id=task_id, attempt=attempt):
                    if not self._closed and getattr(getattr(self.app, "action_cards", None), "service", None) is service:
                        task = service.get_task(task_id)
                        if task is not None and getattr(task, "activity_attempt", 1) == attempt:
                            service.cancel(task_id=task_id)
                            self._next_poll = 0.
                self.app.schedule_action(cancel_card)
        elif item.kind == "card_agent_charge":
            workspace = getattr(self.app, "card_workspace", None)
            if workspace is not None:
                workspace.enqueue_agent_charge(item.target_id, False)
        self._next_poll = 0.0

    def _locate(self, item):
        locations = getattr(item, "source_locations", ()) or getattr(item.source_snapshot, "source_locations", ())
        if locations:
            self.app.spaces.request_locate_source(locations[0])
            return
        snapshot = item.source_snapshot
        def locate(context):
            from ...utils.asset_transfer import _source_object
            try:
                if context.mode != "OBJECT":
                    raise ValueError("Switch to Object Mode to locate the source")
                if context.scene.as_pointer() != snapshot.scene_identity or context.view_layer.name != snapshot.view_layer:
                    raise ValueError("The source scene changed; select the asset again")
                if not snapshot.sources or any(not source.identity.startswith("scene:") for source in snapshot.sources):
                    raise ValueError("The activity target is no longer available")
                # Resolve the complete frozen selection before changing any
                # selection, so deletion cannot redirect a partial operation.
                objects = [_source_object(context, replace(snapshot.payload, scene_object=source.name,
                                                          asset_id=source.identity)) for source in snapshot.sources]
                if any(context.view_layer.objects.get(obj.name) is not obj or obj.hide_get() for obj in objects):
                    raise ValueError("The activity target is no longer available")
                if any(obj.hide_select for obj in objects):
                    raise ValueError("The activity target is locked; unlock it to select it")
                for obj in context.selected_objects:
                    obj.select_set(False)
                for obj in objects:
                    obj.select_set(True)
                context.view_layer.objects.active = objects[0]
                import bpy
                bpy.ops.view3d.view_selected(use_all_regions=False)
            except Exception as error:
                logger.exception("Cannot locate activity source")
                self.app.push_error_message(_T(str(error)))
        self.app.schedule_action(locate)
