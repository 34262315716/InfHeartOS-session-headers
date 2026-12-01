"""Current conversation identity, refreshed outside the immediate-mode draw path."""
from __future__ import annotations

import time

from slimgui import imgui

from ...gui.tooltip import request_item_tooltip

from ..roles import active_locale
from ..speaker_identity import display_speaker_name, display_speaker_description
from ..speaker_status import SPEAKER_STATUSES, resolve_speaker_status, speaker_row_layout
from .speaker_avatar import speaker_texture
from ...approvals import ApprovalCenter
from ...core.task_steps import session_task_steps
from ...gui.app.themes import get_theme
from ...gui.app.themes.presentation import selection_colors
from ...gui.paint import draw_centered_icon, draw_ellipsized_text, draw_smooth_rect_filled
from ...gui.task_steps_tooltip import draw_task_steps_tooltip
from ...gui.task_status_text import task_state_text
from ...gui.widgets import CustomWidgets, mouse_hovering_rect
from ....i18n import _T
from ....logger import logger


class CurrentSpeakerView:
    def __init__(self):
        self.identity = {}
        self.rect = None
        self.row_rect = None
        self._key = None
        self._next_refresh = 0.0
        self._pending = None
        self._epoch = 0
        self.status_rect = None
        self.name_rect = None
        self.status_snapshot = None
        self._status_session = None
        self._status_checked_at = float("-inf")
        self._status_font = None
        self._status_metrics_key = None
        self._status_width = 0.0
        self._status_label_widths = {}
        self._status_theme = None
        self._status_colors = None

    @staticmethod
    def _session_key(session):
        return (id(session), session.id, session.role_id, session.role_state_id,
                session.agent_name, session.agent_system_prompt)

    def close(self):
        self._epoch += 1
        self._pending = None
        self._key = None
        self.identity = {}
        self.rect = self.row_rect = self.status_rect = self.name_rect = None
        self.status_snapshot = None
        self._status_session = None
        self._status_checked_at = float("-inf")
        self._status_font = self._status_theme = None
        self._status_metrics_key = self._status_colors = None
        self._status_label_widths.clear()

    def refresh(self, app, service, session, *, locale="", now=None):
        """Only queue work here; thumbnail path resolution runs in the host queue."""
        now = time.monotonic() if now is None else now
        key = (self._session_key(session), locale)
        if key != self._key:
            self._key = key
            self.identity = {}
            self._next_refresh = 0.0
        if self._pending == key or now < self._next_refresh:
            return
        epoch = self._epoch
        self._pending = key
        self._next_refresh = now + .5

        def update(_context):
            if self._pending == key:
                self._pending = None
            if (self._epoch != epoch or self._key != key or app.is_closed()
                    or app.should_exit() or service.get_session(session.id) is not session
                    or self._session_key(session) != key[0]):
                return
            try:
                identity = service.resolve_speaker_identity(session.id)
            except Exception:
                logger.exception("Unable to refresh conversation speaker")
                self._next_refresh = time.monotonic() + 5.0
                return
            if self._epoch == epoch and self._key == key:
                self.identity = dict(identity)

        app.schedule_action(update)

    @staticmethod
    def height():
        return max(36.0, imgui.get_text_line_height() + 12.0)

    def _runtime_status(self, service, session, *, now=None):
        """Poll bounded runtime metadata, never scene data or stored role files."""
        now = time.monotonic() if now is None else now
        if self._status_session is session and 0 <= now - self._status_checked_at < .15:
            return self.status_snapshot
        running = service.is_running(session.id)
        waiting = service.is_waiting_for_user(session.id)
        permission_id = str(getattr(session, "root_session_id", "") or session.id)
        approval = any(ticket.session_id == permission_id for ticket in ApprovalCenter.get_instance().snapshot())
        with session.transcript.lock:
            waiting = waiting or session.has_pending_interaction()
            messages = session.transcript.messages
            last = messages[-1] if messages else None
            blocks = getattr(last, "blocks", ()) if getattr(last, "role", "") == "assistant" else ()
            status = resolve_speaker_status(running=running, waiting=waiting, approval=approval,
                interaction_mode=getattr(session, "interaction_mode", "agent"), blocks=blocks)
            steps = session_task_steps(session)
            title = str(session.display_title or "")
        self._status_session, self._status_checked_at = session, now
        self.status_snapshot = (status, steps, title)
        return self.status_snapshot

    def _status_visuals(self, height):
        labels = tuple(task_state_text(status.label) for status in SPEAKER_STATUSES)
        font = imgui.get_font()
        key = (imgui.get_font_size(), height, labels)
        if font is not self._status_font or key != self._status_metrics_key:
            self._status_font, self._status_metrics_key = font, key
            icon = min(height - 8.0, imgui.get_text_line_height())
            self._status_label_widths = {status.key: imgui.calc_text_size(label)[0]
                                         for status, label in zip(SPEAKER_STATUSES, labels)}
            self._status_width = max(self._status_label_widths.values()) + icon + 22.0
        theme = get_theme()
        if theme is not self._status_theme:
            self._status_theme = theme
            palette = theme.palette
            selected = selection_colors(theme).fill.normal
            active_text = tuple(value + (1.0 - value) * .38 for value in selected[:3]) + (1.0,)
            active = (active_text, (*selected[:3], .16))
            ready = ((palette.text, palette.surface_hovered) if theme.name == "neon"
                     else (palette.accent, (*palette.accent[:3], .16)))
            self._status_colors = {
                "ready": ready,
                "thinking": active, "planning": active, "executing": active, "retrying": active,
                "waiting": (palette.warning, (*palette.warning[:3], .14)),
                "paused": (palette.warning, (*palette.warning[:3], .14)),
            }
        return self._status_width, self._status_colors

    def draw(self, app, service, session, *, on_configure):
        self.refresh(app, service, session, locale=active_locale())
        width = max(1.0, imgui.get_content_region_avail()[0])
        height = self.height()
        status, steps, title = self._runtime_status(service, session)
        status_width, colors = self._status_visuals(height)
        clicked = CustomWidgets.invisible_button("##CurrentConversationRole", (width, height))
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        self.row_rect = (lo, hi)
        dl = imgui.get_window_draw_list()
        side = height - 6.0
        avatar_lo = (lo[0] + 2.0, lo[1] + 3.0)
        avatar_hi = (avatar_lo[0] + side, avatar_lo[1] + side)
        avatar = self.identity.get("avatar") or "illustrations/agent/avatar"
        dl.add_image_rounded(speaker_texture(avatar), avatar_lo, avatar_hi,
                             (0, 0), (1, 1), 0xFFFFFFFF, side * .5)
        name = _T(display_speaker_name(self.identity, active_locale()) or "Agent")
        # Reserve the current status's own pill, not the widest status's, so a
        # narrow panel keeps the speaker's name readable beside it.
        icon_side = min(height - 8.0, imgui.get_text_line_height())
        current_width = self._status_label_widths[status.key] + icon_side + 22.0
        text_start, name_end, status_start, _ = speaker_row_layout(width, height, min(status_width, current_width))
        self.rect = (lo, (lo[0] + status_start, hi[1]))
        self.name_rect = ((lo[0] + text_start, lo[1]), (lo[0] + name_end, hi[1]))
        draw_ellipsized_text(dl, *self.name_rect,
                             name, (1, 1, 1, 1), (0, .5))
        pill_height = min(height - 4.0, max(26.0, imgui.get_text_line_height() + 8.0))
        pill_top = lo[1] + (height - pill_height) * .5
        pill_left = max(lo[0] + status_start, hi[0] - self._status_label_widths[status.key] - icon_side - 22.0)
        self.status_rect = ((pill_left, pill_top), (hi[0], pill_top + pill_height))
        status_lo, status_hi = self.status_rect
        tint, fill = colors[status.key]
        draw_smooth_rect_filled(dl, status_lo, status_hi, imgui.color_convert_float4_to_u32(fill),
                                pill_height * .5, target="controls")
        icon_lo = (min(status_hi[0], status_lo[0] + 8.0), status_lo[1])
        icon_hi = (min(status_hi[0], icon_lo[0] + icon_side), status_hi[1])
        draw_centered_icon(dl, icon_lo, icon_hi, status.icon,
                           (icon_side * .9, icon_side * .9), tint)
        status_text_lo = (min(status_hi[0], icon_hi[0] + 6.0), status_lo[1])
        draw_ellipsized_text(dl, status_text_lo, (max(status_text_lo[0], status_hi[0] - 8.0), status_hi[1]),
                             task_state_text(status.label), tint, (1, .5))
        status_hovered = mouse_hovering_rect(*self.status_rect)
        role_hovered = mouse_hovering_rect(*self.rect)
        draw_task_steps_tooltip(app, steps, title=title, message=task_state_text(status.label),
            anchor=self.status_rect, hover_key="genesis:speaker:steps:" + str(session.id), hovered=status_hovered)
        if steps and status_hovered:
            # The status pill opens the task list; the rest of the row still opens the role.
            imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
            if clicked:
                reveal = getattr(getattr(app, "agent_panel", None), "reveal_task_list", None)
                if reveal is not None:
                    reveal(session.id)
        if status_hovered and not steps:
            request_item_tooltip(_T(status.description))
        if role_hovered:
            imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
            request_item_tooltip(name + "\n" + _T("Current conversation role") + "\n" + _T("View role"))
        if clicked and role_hovered and not (steps and status_hovered):
            imgui.open_popup("##CurrentConversationRoleDetails")
        imgui.set_next_window_size((max(160.0, min(380.0, app.screen_width * .85)), 0.0))
        if imgui.begin_popup("##CurrentConversationRoleDetails"):
            try:
                imgui.text_wrapped(name)
                imgui.text_disabled(_T("Current conversation role"))
                description = display_speaker_description(self.identity, active_locale())
                if description:
                    imgui.text_wrapped(description)
                role_id = str(self.identity.get("role_id") or "")
                if CustomWidgets.button(_T("View role")):
                    imgui.close_current_popup()
                    if role_id:
                        app.role_window.selected_role_id = role_id
                        app.role_window.request_open("roles")
                    else:
                        on_configure()
            finally:
                imgui.end_popup()
