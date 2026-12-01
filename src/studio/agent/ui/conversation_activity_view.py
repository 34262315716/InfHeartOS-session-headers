"""A single stable activity row between the transcript and its composer."""
from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

from slimgui import imgui

from .conversation_activity import ConversationActivity, ConversationActivityTracker
from .speaker_avatar import speaker_texture
from ..roles import active_locale
from ..visibility.actions import render
from ..visibility.presence import PRESENCE
from ...approvals import ApprovalCenter
from ...gui import effects_policy
from ...gui.app.themes import get_theme
from ...gui.paint import draw_ellipsized_text
from ...gui.task_status_text import task_state_text
from ....i18n import _T

if TYPE_CHECKING:
    from ..runtime.service import AgentService
    from ..sessions import Session
    from ...panels.app import AIStudio
    from .current_speaker import CurrentSpeakerView


class ConversationActivityView:
    def __init__(self) -> None:
        self.snapshot = ConversationActivity()
        self.label = ""
        self.rect: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._tracker = ConversationActivityTracker()
        self._session: Session | None = None
        self._checked_at = float("-inf")
        self._redraw_at = float("-inf")
        self._theme = None
        self._colors: dict = {}
        self._usage_label = ""

    @staticmethod
    def height() -> float:
        # Font size is already expressed in scaled ImGui coordinates.
        return max(32.0, imgui.get_text_line_height() + 12.0)

    def prepare(self, app: AIStudio, service: AgentService, session: Session,
                squad: dict, speaker: CurrentSpeakerView, *, now: float | None = None) -> ConversationActivity:
        now = time.monotonic() if now is None else now
        if self._session is session and 0 <= now - self._checked_at < .15:
            return self.snapshot
        self._session, self._checked_at = session, now
        running = service.is_running(session.id)
        waiting = service.is_waiting_for_user(session.id)
        permission_id = session.root_session_id or session.id
        approval = any(ticket.session_id == permission_id for ticket in ApprovalCenter.get_instance().snapshot())
        if running or waiting or approval:
            speaker.refresh(app, service, session, locale=active_locale(), now=now)
        control = PRESENCE.active_control()
        target = control.control if control is not None and control.session_id == session.id else None
        live = session.usage.summary().live
        if live is not None and now - live.observed_at > 1.5:
            live = None  # Do not display a stale rate while the stream is silent.
        self._usage_label = (f"≈ {live.live_tokens_per_second:.1f} tok/s · ≈ {live.estimated_output:,}"
            if live is not None and live.live_tokens_per_second is not None else
            f"≈ {live.estimated_output:,} " + _T("Output") if live is not None and live.estimated_output else "")
        if session.usage.maintenance_status == "running":
            self.snapshot = ConversationActivity(state="running", visible=True, animated=True,
                                                label_key="Compacting context…")
            return self.snapshot
        with session.transcript.lock:
            self.snapshot = self._tracker.sample(session, running=running,
                waiting=waiting or approval or session.has_pending_interaction(),
                squad=squad, identity=speaker.identity, locale=active_locale(), now=now, control=target)
        return self.snapshot

    def draw(self, app: AIStudio, *, expandable: bool = False, expanded: bool = False) -> None:
        """The row; ``expandable`` adds a chevron at the right that opens the task list."""
        snapshot = self.snapshot
        if not snapshot.visible:
            self.rect = None
            self.label = ""
            return
        theme = get_theme()
        if theme is not self._theme:
            self._theme = theme
            self._colors = {"active": theme.palette.accent, "waiting": theme.palette.warning,
                            "error": theme.palette.danger, "muted": theme.palette.text_muted}
        width, height = max(1.0, imgui.get_content_region_avail()[0]), self.height()
        lo = tuple(imgui.get_cursor_screen_pos())
        hi = (lo[0] + width, lo[1] + height)
        self.rect = (lo, hi)
        imgui.dummy((width, height))
        active = snapshot.animated
        color = self._colors["active" if active else "waiting" if snapshot.state == "waiting"
                             else "error" if snapshot.state in {"error", "interrupted", "cancelled"} else "muted"]
        dl = imgui.get_window_draw_list()
        now = time.monotonic()
        moving = active and not effects_policy.reduced_motion()
        phase = effects_policy.animation_time(now) if moving else 0.0
        text_left = lo[0]
        dot_width = min(width, 26.0) if active else 0.0
        if active or snapshot.state == "waiting":
            side = min(height - 8.0, max(0.0, width - dot_width))
            avatar_lo = (min(hi[0], lo[0] + 2.0), lo[1] + (height - side) * .5)
            avatar_hi = (min(hi[0], avatar_lo[0] + side), avatar_lo[1] + side)
            if side > 0:
                texture = speaker_texture(snapshot.avatar)
                if texture:
                    dl.add_image_rounded(texture, avatar_lo, avatar_hi,
                                         (0, 0), (1, 1), 0xFFFFFFFF, side * .5)
                pulse = .28 + (.10 * math.sin(phase * 3.0) if moving else 0.0)
                dl.add_circle((avatar_lo[0] + side * .5, lo[1] + height * .5), side * .5 + 1,
                              imgui.get_color_u32((*color[:3], pulse)), 0, 1.0)
            text_left = min(hi[0], avatar_hi[0] + 8.0)
        label = render(snapshot.phrase, _T) if snapshot.phrase is not None else task_state_text(snapshot.label_key)
        if active and snapshot.total and snapshot.completed == snapshot.total:
            # Keep the explanation before the count so a narrow panel cannot
            # leave a misleading completed 4/4 as its only visible status.
            label = _T("Task still running")
        if (active or snapshot.state == "waiting") and snapshot.actor_name:
            label = _T(snapshot.actor_name) + " · " + label
        if snapshot.quiet_seconds:
            label += " · " + _T("No new feedback for {seconds}s").format(seconds=snapshot.quiet_seconds)
        if snapshot.total:
            label += f" · {snapshot.completed}/{snapshot.total}"
        self.label = label
        text_right = max(text_left, hi[0] - dot_width)
        if expandable:
            # The chevron points up to the closed list (it opens upwards) and down when open.
            chevron = min(height * .5, 14.0)
            cx, cy = text_right - chevron * .7, lo[1] + height * .5
            tint = imgui.get_color_u32(self._colors["muted"])
            tip = cy + (chevron * .25 if expanded else -chevron * .25)
            base = cy + (-chevron * .25 if expanded else chevron * .25)
            dl.add_line((cx - chevron * .4, base), (cx, tip), tint, 1.6)
            dl.add_line((cx, tip), (cx + chevron * .4, base), tint, 1.6)
            text_right = max(text_left, text_right - chevron * 1.6)
        if self._usage_label:
            stats_width = min(width * .5, imgui.calc_text_size(self._usage_label)[0])
            draw_ellipsized_text(dl, (text_right - stats_width, lo[1]), (text_right, hi[1]),
                                self._usage_label, self._colors["muted"], (1, .5))
            text_right = max(text_left, text_right - stats_width - 12)
        draw_ellipsized_text(dl, (text_left, lo[1]), (text_right, hi[1]), label, color, (0, .5))
        if active:
            for index in range(3):
                alpha = .5 if not moving else .3 + .65 * max(0.0, math.sin(phase * 5.0 - index * 1.0))
                radius = min(2.0, width / 6.0)
                center = (hi[0] - dot_width + dot_width * (index + .5) / 3.0, lo[1] + height * .5)
                dl.add_circle_filled(center, radius, imgui.get_color_u32((*color[:3], alpha)), 12)
            # The host can reuse its last frame while a worker is quiet. Keep
            # this small row live without modifying scroll or execution state.
            if moving or now - self._redraw_at >= 1.0:
                self._redraw_at = now
                app._tag_host_redraw()

    def close(self) -> None:
        self.__init__()
