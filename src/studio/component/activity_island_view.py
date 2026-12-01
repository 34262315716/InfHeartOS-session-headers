"""Readable, animated presentation of the existing activity feed."""
from __future__ import annotations

from dataclasses import replace
from math import cos, pi, sin
import time
from typing import TYPE_CHECKING, Sequence

from slimgui import imgui

from ..agent.roles import active_locale
from ..agent.tools.blender_scene import presence_hooks
from ..agent.visibility.actions import THINK, Phrase, action_phrase, kind as action_kind, render as render_phrase
from ..agent.visibility.crew import CREW, CrewState
from ..agent.visibility.journal import JOURNAL
from ..agent.visibility.presence import PRESENCE, Footprint, Mark
from .agent_footprints import ACTION_ICONS, ACTION_TOKENS, footprint_age, footprint_text
from ..agent.ui.speaker_avatar import speaker_texture
from ..gui.agent_marks import action_color, with_alpha
from ..gui.activity_island_motion import Transition, metrics
from ..gui.app.style_scopes import push_shell_window
from ..gui.components.coachmark import CoachmarkAction, CoachmarkFonts, CoachmarkSpec, coachmark_height, draw_coachmark
from ..gui import effects_policy
from ..gui.feedback_policy import focus_enabled
from ..gui.overlay_manager import OverlayLevel
from ..gui.os_header_layout import expanded_activity_rect, narrow_activity_rect
from ..gui.paint import draw_circle, draw_circle_filled
from ..gui.scene_surfaces import (control_icon_button, draw_framed_surface, draw_scene_icon, scene_button,
                                  scene_button_width, scene_label, scene_label_width, surface_visuals)
from ..gui.texture import LoadingState, TexturePool
from ..gui.tooltip import draw_text_tooltip
from ..gui.typography import CAPTION
from ..gui.task_steps_tooltip import draw_task_steps_tooltip
from ..gui.task_status_text import task_state_text
from ..gui.widgets import mouse_hovering_rect
from ..gui.window_bounds import clamp_pos, get_scene_content_rect
from ..scene_actions.activity import ACTIVE_STATES, WAITING_STATES, Activity
from ..task_status import activity_state
from ...i18n import _T
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX
from ...utils import get_pref, handle_screen
from ..customization.presence import is_minimal, restore_previous

if TYPE_CHECKING:
    import bpy

    from ...preferences import BlenderAIStudioPref

Rect = tuple[float, float, float, float]
Point = tuple[float, float]


_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
          | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_COLLAPSE
          | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_BACKGROUND
          | imgui.WindowFlags.NO_SCROLLBAR)
_FAILED = frozenset({"failed", "error", "incomplete", "interrupted"})
# The collapsed island's opacity while it covers a transform handle (``utils/handle_screen.py``).
HANDLE_FADE = .3
_SUCCESS = frozenset({"success", "completed"})
# Conversations and hero tasks have an acting hero whose portrait is the emblem.
_ACTOR_KINDS = frozenset({"agent", "companion"})
_GENERIC_ACTORS = frozenset({"", "Assistant", "Agent"})


def activity_footer_geometry(x, y, width, height, unit):
    """A 36-unit button gets the same 8-unit breathing room on both edges."""
    footer = (x, y + height - 52 * unit, width, 52 * unit)
    button_width = max(1., min(164 * unit, width - 24 * unit))
    clear = (x + width - 12 * unit - button_width, y + height - 44 * unit, button_width, 36 * unit)
    return footer, clear


def activity_footer_buttons(x: float, y: float, width: float, height: float, unit: float,
                            count: int) -> tuple[Rect, ...]:
    """Right-aligned footer buttons, rightmost first, with the same padding."""
    gap = 8 * unit
    button_width = max(1., min((164 if count == 1 else 124) * unit,
                               (width - 24 * unit - gap * (count - 1)) / max(1, count)))
    right = x + width - 12 * unit
    rects = []
    for _ in range(count):
        rects.append((right - button_width, y + height - 44 * unit, button_width, 36 * unit))
        right -= button_width + gap
    return tuple(rects)


class ActivityIslandView:
    # The collapsed island fades over a transform handle; while the pointer is on that handle it passes through.
    passes_through = False

    def _init_view(self):
        self._appearance, self._expansion = Transition(), Transition()
        self._content, self._completion, self._arrival = Transition(1), Transition(1), Transition(1)
        self._progress = Transition()
        self._display_items = ()
        self._current_items = ()
        self._recent_display_items = ()
        self._aside_items = ()
        self._aside_display_items = ()
        self._aside_keys = frozenset()
        self._aside_open = False
        self._aside_scroll = False
        self._end_candidate = None
        self._end_requested = False
        self._end_mode = "end"
        self._controls: dict[str, Mark] = {}
        self._chip_widths: dict[tuple[str, float], float] = {}
        self._invite_state = "idle"
        self.invite_rect = None
        self.mode_line_rect = None
        self._completion_keys = set()
        self._attention_keys = set()
        self._live_keys = set()
        self._summary_signature = None
        self._old_summary = ""
        self._summary_text = ""
        self._summary_short = self._old_short = ""
        self._seen_tokens = {}
        self._first_view = True
        self._arrival_origin = None
        self._arrival_path = ""
        self._arrival_kind = ""
        self._anchor = None
        self._anchor_layout = None
        self._ready_thumbnails = set()
        self._texture_requests = set()
        self._request_epoch = 0
        self.control_rects = {}
        self.header_rect = None
        self.footer_rect = None
        self.debug_snapshot = {}
        self._commentary = None
        self._quiet_presentation = False
        self.narration_rect = None

    def _close_view(self):
        self._request_epoch += 1
        self._display_items = ()
        self._current_items = self._recent_display_items = ()
        self._aside_items = self._aside_display_items = ()
        self._aside_keys = frozenset()
        self._end_candidate = None
        self._end_requested = False
        self.invite_rect = None
        self.mode_line_rect = None
        self._completion_keys = set()
        self._attention_keys = set()
        self._texture_requests.clear()
        self._seen_tokens.clear()
        self.control_rects.clear()
        self.debug_snapshot = {}
        self._arrival_origin = self._anchor = None
        self._anchor_layout = None
        self.narration_rect = None
        self.header_rect = None
        self.footer_rect = None
        if getattr(self, "_commentary", None) is not None:
            self._commentary.close()
        overlays = getattr(self.app, "overlay_manager", None)
        if overlays is not None:
            overlays.invalidate_owner("scene:activity")
            overlays.invalidate_owner("scene:activity:header")
            overlays.invalidate_owner("scene:activity:card-detail")

    def _visible_items(self):
        completions = self._feed.completion_items(getattr(self, "_wall_now", time.time()))
        attention = self._feed.attention_items
        self._completion_keys = {item.key for item in completions}
        self._attention_keys = {item.key for item in attention}
        records = {item.key: item for item in (*self._feed.items, *self._feed.unread_items,
                                              *attention, *completions)}
        recent = {item.key: item for item in self._feed.recent_items}
        self._live_keys = set(records) | set(recent)
        # Set-aside work and waits left from an earlier session stay listed
        # and actionable, but no longer claim the summary.
        aside = {key: item for key, item in records.items()
                 if self._feed.is_set_aside(item) or self._feed.is_earlier(item)}
        self._aside_keys = frozenset(aside)
        current = {key: item for key, item in records.items() if key not in aside}
        ordered = sorted(current.values(), key=lambda item: item.priority)
        self._current_items = tuple(ordered)
        pointer_inside = self.hit_test(imgui.get_mouse_pos())
        hold_rows = pointer_inside or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)
        if hold_rows:
            keys = [item.key for item in self._display_items]
            # Keep a disappeared row in place until the pointer leaves, but
            # disable its controls. A removal can never retarget a click.
            held = [current.get(item.key, item) for item in self._display_items]
            ordered = held + [item for item in ordered if item.key not in keys]
        self._display_items = tuple(ordered)
        displayed_keys = {item.key for item in ordered}
        self._aside_items = tuple(sorted(aside.values(), key=lambda item: item.priority))
        self._aside_display_items = tuple(item for item in self._aside_items if item.key not in displayed_keys)
        displayed_keys |= set(aside)
        recent_rows = [item for item in recent.values() if item.key not in displayed_keys]
        if hold_rows:
            previous_keys = {item.key for item in self._recent_display_items}
            held = [recent.get(item.key, item) for item in self._recent_display_items if item.key not in displayed_keys]
            recent_rows = held + [item for item in recent_rows if item.key not in previous_keys]
        self._recent_display_items = tuple(recent_rows[:20])
        return self._display_items

    def _queue_thumbnails(self, items):
        paths = {path for item in items[:12] for path in
                 (item.thumbnail_path, item.result_thumbnail_path) if path}
        epoch = self._request_epoch
        for path in paths:
            if (path in TexturePool.TEXTURE_MAP or path in self._texture_requests
                    or TexturePool._loading_states.get(path) in {LoadingState.LOADING, LoadingState.FAILED}):
                continue
            self._texture_requests.add(path)

            def prepare(_context, path=path, epoch=epoch):
                if self._closed or epoch != self._request_epoch:
                    return
                # Even the optional bpy image loader runs outside draw.
                try:
                    TexturePool.get_tex_id(path)
                finally:
                    self._texture_requests.discard(path)

            self.app.schedule_action(prepare)

    def _item_action(self, item: Activity) -> tuple[str, Phrase]:
        """What the item's hero is doing now, with the computer tools' target while it operates."""
        mark = self._controls.get(item.target_id) if item.kind == "agent" else None
        return action_phrase(item.narration_action, control=mark.control if mark is not None else None)

    def _in_control(self, item: Activity | None) -> bool:
        return (item is not None and item.kind == "agent" and item.status in ACTIVE_STATES
                and item.target_id in self._controls)

    @staticmethod
    def _duration(seconds: float) -> str:
        seconds = int(seconds)
        return (_T("{seconds}s").format(seconds=seconds) if seconds < 60
                else _T("{minutes} min").format(minutes=seconds // 60))

    def _elapsed(self, item: Activity, kind_key: str) -> str:
        """Time on the current step after 10 s; a long silence while thinking says so."""
        action = item.narration_action
        if kind_key == THINK:
            quiet = self._now - item.feedback_at if item.feedback_at else 0.
            if quiet >= 25:
                return " · " + _T("No new progress for {duration}").format(duration=self._duration(quiet))
            started = max(float(getattr(action, "finished_at", 0.) or 0.), item.created_at)
        else:
            started = float(getattr(action, "started_at", 0.) or 0.)
        elapsed = self._wall_now - started if started else 0.
        return " · " + self._duration(elapsed) if elapsed >= 10 else ""

    @staticmethod
    def _crew(item: Activity) -> CrewState | None:
        """Heroes building at once in the item's conversation, while they work."""
        if item.kind != "agent" or item.status not in ACTIVE_STATES or not item.target_id:
            return None
        crew = CREW.get(item.target_id)
        return crew if crew is not None and crew.working else None

    @staticmethod
    def _crew_text(crew: CrewState) -> str:
        text = _T("{count} heroes building at once", GUIDE_TCTX).format(count=len(crew.members))
        return text + " · " + _T("taking turns", GUIDE_TCTX) if crew.taking_turns else text

    @staticmethod
    def _crew_members(crew: CrewState) -> str:
        """Each hero building at once in a few words: what it builds and how far it is."""
        states = {"thinking": _T("working", GUIDE_TCTX), "done": _T("done", GUIDE_TCTX),
                  "failed": _T("did not finish", GUIDE_TCTX), "stopped": _T("stopped", GUIDE_TCTX),
                  "undone": _T("undone", GUIDE_TCTX)}
        return " · ".join(f"{member.label or member.name} {states.get(member.status, member.status)}"
                          for member in crew.members)

    def _state_text(self, item: Activity) -> str:
        crew = self._crew(item)
        if crew is not None:
            return self._crew_text(crew)
        if item.kind == "notice":
            return _T("Needs attention" if item.status in _FAILED else "New message")
        working = item.kind in _ACTOR_KINDS and item.status in ACTIVE_STATES
        text = (render_phrase(self._item_action(item)[1], _T) if working
                else self._status_word(item))
        steps = self._step_count(item) if working else ""
        if item.progress is not None and not item.terminal:
            text += f" · {item.progress:.0%}"
        elif steps:
            text += " · " + steps
        actor = self._actor(item)
        return text + " · " + actor if actor else text

    @staticmethod
    def _status_word(item: Activity) -> str:
        """The shared word for the row's state (a running generation reads "Generating")."""
        word = activity_state(item.kind, item.status)
        return task_state_text(word) if word else _T(item.status)

    def _status_color(self, item):
        colors = surface_visuals(self._theme)
        if item.status in WAITING_STATES:
            return colors["warning"]
        if item.status in _FAILED:
            return colors["danger"]
        if item.status in _SUCCESS:
            return colors["success"]
        # Keep routine activity quiet even with a fluorescent theme accent.
        return colors["activity"]

    @staticmethod
    def _actor(item: Activity) -> str:
        """The acting hero's name in the interface language; empty for generic work."""
        if item.kind not in _ACTOR_KINDS:
            return ""
        locale = active_locale()
        names = dict(item.actor_name_translations)
        name = names.get(locale, names.get(locale.split("_", 1)[0], item.actor_name))
        return "" if name in _GENERIC_ACTORS else name

    @staticmethod
    def _step_count(item: Activity) -> str:
        """Real TODO progress such as "3/7"; nothing is invented without steps."""
        steps = tuple(item.task_steps or ())
        if not steps:
            return ""
        return f"{sum(step.status == 'completed' for step in steps)}/{len(steps)}"

    def _summary(self, items):
        if not items:
            return _T("Standing by")
        item = items[0]
        waiting = sum(value.status in WAITING_STATES for value in items)
        failed = sum(value.status in _FAILED for value in items)
        active = sum(value.status in ACTIVE_STATES for value in items)
        kind = ({"image": "Image generation", "video": "Video generation", "model": "3D generation"}.get(item.media_kind)
                if item.kind == "generation" else None)
        title = _T(kind or item.title)
        actor = self._actor(item)
        if item.status in WAITING_STATES:
            if waiting == 1 and actor:
                return _T("{actor} needs your input · {title}").format(actor=actor, title=title)
            return _T("{count} task needs your input").format(count=waiting) if waiting == 1 else _T("{count} tasks need your input").format(count=waiting)
        if item.status in _FAILED:
            if failed == 1 and item.kind != "notice":
                # Unfinished or interrupted work did not fail; say what it needs instead.
                if item.status in {"incomplete", "interrupted"}:
                    return title + " · " + self._status_word(item)
                return _T("{title} failed").format(title=title)
            return _T("{count} task needs attention").format(count=failed) if failed == 1 else _T("{count} tasks need attention").format(count=failed)
        if active > 1:
            return _T("{count} tasks in progress").format(count=active)
        if not active and len(items) > 1:
            unread_keys = {value.key for value in self._feed.unread_items}
            unread = sum(item.key in unread_keys for item in items)
            if unread:
                return _T("{count} unread results").format(count=unread)
            return _T("{count} tasks completed").format(count=len(items))
        if item.kind == "notice":
            return title + " · " + _T("Needs attention" if item.status in _FAILED else "New message")
        if item.progress is not None and not item.terminal:
            return title + f" · {item.progress:.0%}"
        crew = self._crew(item)
        if crew is not None:
            return self._crew_text(crew)
        if item.kind in _ACTOR_KINDS and item.status in ACTIVE_STATES:
            # Say what the hero is doing right now, not only that it is working.
            kind_key, phrase = self._item_action(item)
            sentence = render_phrase(phrase, _T)
            # A generic assistant keeps the task title so the line still says which task it is.
            text = _T("{actor} · {action}").format(actor=actor, action=sentence) if actor else title + " · " + sentence
            steps = self._step_count(item)
            return text + (" · " + steps if steps else "") + self._elapsed(item, kind_key)
        return title + " · " + self._status_word(item)

    def _action_summary(self, items) -> str:
        """The working hero's action without the name, for a slot too short for both.

        The portrait already says who works; empty whenever ``_summary`` says something else.
        """
        item = items[0] if items else None
        if (item is None or item.kind not in _ACTOR_KINDS or item.status not in ACTIVE_STATES
                or item.progress is not None or not self._actor(item)
                or sum(value.status in ACTIVE_STATES for value in items) > 1):
            return ""
        kind_key, phrase = self._item_action(item)
        steps = self._step_count(item)
        # The app a computer action names also yields to the action itself.
        return render_phrase(replace(phrase, prefix=""), _T) + (" · " + steps if steps else "") + self._elapsed(item, kind_key)

    def _source_origin(self, item):
        app = self.app
        owner = {"forge": getattr(app, "forge", None), "generation_draft": getattr(app, "generation_drafts", None),
                 "refinement": getattr(app, "refinement", None),
                 "action_card": getattr(app, "action_cards", None),
                 "local": getattr(app, "scene_actions", None), "agent": getattr(app, "role_window", None)}.get(item.kind)
        if item.kind == "generation":
            drafts = getattr(app, "generation_drafts", None)
            owner = drafts if getattr(drafts, "visible", False) else getattr(app, "studio_shell", None)
        for name in ("rect", "window_rect", "win_rect", "entry_rect", "hand_rect"):
            rect = getattr(owner, name, None)
            if rect and len(rect) == 4 and rect[2] > 0 and rect[3] > 0:
                return (rect[0] + rect[2] * .5, rect[1] + min(rect[3], 48) * .5)
        if item.kind == "action_card":
            context_ui = getattr(owner, "_context_ui", None)
            library = getattr(getattr(app, "card_workspace", None), "ui", None)
            rects = (getattr(context_ui, "control_rects", {}).get("library"),
                     getattr(context_ui, "header_rect", None), getattr(context_ui, "panel_rect", None),
                     getattr(library, "window_rect", None))
            for rect in rects:
                if rect and len(rect) == 4 and rect[2] > 0 and rect[3] > 0:
                    return (rect[0] + rect[2] * .5, rect[1] + min(rect[3], 48) * .5)
            # In a collapsed hand/contextless command there may be no card
            # geometry. Use a short handoff just below the actual island slot.
            layout = getattr(app, "_os_header_layout", None) or {}
            header = getattr(self, "header_rect", None) or layout.get("activity")
            if header:
                return (header[0] + header[2] * .5, header[1] + header[3] + 48 * getattr(self, "_unit", 1.))
            width, height = getattr(app, "screen_width", 0), getattr(app, "screen_height", 0)
            if width > 0 and height > 0:
                return (width * .5, height * .8)
        return None

    def _update_motion(self, items, now):
        if not items:
            title = _T("Standing by")
            self._summary_short = ""
            if self._summary_signature != ("idle", title):
                self._old_summary, self._summary_text = self._summary_text, title
                self._summary_signature = ("idle", title)
                self._content.retarget(0, now, reduced_motion=True)
                self._content.retarget(1, now, duration=.20, reduced_motion=self._reduced)
            self._completion.retarget(1, now, reduced_motion=True)
            self._progress.retarget(0, now, reduced_motion=True)
            self._first_view = False
            return
        item = items[0]
        action = item.narration_action if item.kind in _ACTOR_KINDS else None
        signature = (item.key, item.status, item.title, len(items),
                     getattr(action, "id", ""), getattr(action, "state", ""), item.target_id in self._controls)
        title = self._summary(items)
        short = self._action_summary(items)
        if self._summary_signature is None or self._summary_signature[0] != item.key:
            self._progress.retarget(item.progress or 0, now, reduced_motion=True)
        if signature != self._summary_signature:
            self._old_summary, self._old_short = self._summary_text, self._summary_short
            self._summary_text, self._summary_short = title, short
            self._summary_signature = signature
            self._content.retarget(0, now, reduced_motion=True)
            self._content.retarget(1, now, duration=.20, reduced_motion=self._reduced)
        else:
            # Measured progress changes are continuous, not a new text transition.
            self._summary_text, self._summary_short = title, short
        self._progress.retarget(item.progress or 0, now, duration=.30, reduced_motion=self._reduced)
        for record in items:
            previous = self._seen_tokens.get(record.key)
            token = (record.status, record.revision, record.finished_at)
            arrivals = getattr(self, "_card_arrival_origins", {})
            explicit_arrival = record.key in arrivals
            origin = arrivals.pop(record.key, None)
            if explicit_arrival or (not self._first_view and previous is None and record.status in ACTIVE_STATES
                                    and (record.thumbnail_path or record.kind == "action_card")):
                self._arrival_origin = origin or self._source_origin(record)
                self._arrival_path = record.thumbnail_path
                self._arrival_kind = record.kind
                if self._arrival_origin:
                    self._arrival.retarget(0, now, reduced_motion=True)
                    self._arrival.retarget(1, now, duration=.42, reduced_motion=self._reduced)
            if previous != token:
                if record.key == item.key and record.status in _SUCCESS | _FAILED | WAITING_STATES:
                    self._completion.retarget(0, now, reduced_motion=True)
                    self._completion.retarget(1, now, duration=.65, reduced_motion=self._reduced)
            self._seen_tokens[record.key] = token
        self._seen_tokens = {key: value for key, value in self._seen_tokens.items() if key in self._live_keys}
        self._first_view = False

    def _draw_narration(self, safe, unit, appearance, now):
        # A spoken line has its own expiry, independent of unread result cards.
        if self._commentary is not None:
            self._commentary.draw(self._theme, unit, self._reduced, now)
            self.narration_rect = self._commentary.rect

    def _label(self, dl, lo, hi, text, *, size=18.75, color=None, alpha=1, align=(0, .5)):
        color = color or self._theme.palette.text
        color = (*color[:3], color[3] * alpha)
        return scene_label(dl, lo, hi, text, size=size, unit=self._unit, color=color, align=align)

    def _thumbnail(self, dl, path, lo, hi, alpha=1):
        texture = TexturePool.TEXTURE_MAP.get(path) if path else None
        if texture is None:
            return False
        self._ready_thumbnails.add(path)
        w, h = max(1, texture.width), max(1, texture.height)
        fit = min((hi[0] - lo[0]) / w, (hi[1] - lo[1]) / h)
        cx, cy = (lo[0] + hi[0]) * .5, (lo[1] + hi[1]) * .5
        # The cached-only fast path also refreshes shared texture LRU ownership.
        texture_id = TexturePool.get_cached_tex_id(path)
        dl.add_image(texture_id, (cx - w * fit * .5, cy - h * fit * .5),
                     (cx + w * fit * .5, cy + h * fit * .5), (0, 0), (1, 1), imgui.get_color_u32((1, 1, 1, alpha)))
        return True

    @staticmethod
    def _portrait(dl: imgui.DrawList, path: str, center: Point, radius: float, alpha: float = 1.0) -> bool:
        """A round hero portrait; the shared avatar loader never blocks a draw."""
        texture = speaker_texture(path)
        if not texture or radius <= 0:
            return False
        dl.add_image_rounded(texture, (center[0] - radius, center[1] - radius), (center[0] + radius, center[1] + radius),
                             (0, 0), (1, 1), imgui.get_color_u32((1, 1, 1, alpha)), radius)
        return True

    def _idle_mark(self, dl: imgui.DrawList, center: Point, radius: float, unit: float, *,
                   waiting_aside: bool = False) -> None:
        """Idle is calm: a neutral dot, or the current hero with companion presence."""
        colors = surface_visuals(self._theme)
        if effects_policy.assistant_presence() == "EXPRESSIVE":
            role = getattr(getattr(self.app, "role_command_bar", None), "_cached_active_role", None)
            # Portrait resolution is already cached by the role bar. Never
            # read role definitions or generate textures merely to draw idle.
            portrait = str(getattr(role, "icon", "") or "illustrations/agent/avatar")
            draw_circle_filled(dl, center, radius, colors["raised"])
            if self._portrait(dl, portrait, center, radius - 2 * unit):
                return
        # Work set aside or left waiting keeps a quiet amber hint, never a count.
        color = colors["warning"] if waiting_aside else colors["muted"]
        draw_circle_filled(dl, center, 4.5 * unit, color)

    def _state_badge(self, dl: imgui.DrawList, center: Point, radius: float, item: Activity, unit: float) -> None:
        """Shape-coded state at the emblem's lower right, readable without color."""
        colors = surface_visuals(self._theme)
        if item.status in WAITING_STATES:
            fill, ink, mark = colors["warning"], (.13, .09, .02, 1.), "?"
        elif item.status in _FAILED:
            fill, ink, mark = colors["danger"], (1., 1., 1., 1.), "!"
        elif item.status in _SUCCESS and item.kind != "notice":
            fill, ink, mark = colors["success"], (.03, .14, .07, 1.), "check"
        else:
            return
        x, y, size = center[0] + radius * .68, center[1] + radius * .68, 7.5 * unit
        draw_circle_filled(dl, (x, y), size + 2 * unit, colors["body"])
        draw_circle_filled(dl, (x, y), size, fill)
        color = imgui.get_color_u32(ink)
        if mark == "check":
            dl.add_line((x - 3.5 * unit, y), (x - unit, y + 2.5 * unit), color, 1.8 * unit)
            dl.add_line((x - unit, y + 2.5 * unit), (x + 3.5 * unit, y - 3 * unit), color, 1.8 * unit)
        elif mark == "!":
            dl.add_line((x, y - 4 * unit), (x, y + unit), color, 2 * unit)
            draw_circle_filled(dl, (x, y + 3.6 * unit), 1.2 * unit, ink)
        else:
            scene_label(dl, (x - size, y - size), (x + size, y + size), "?", size=12, unit=unit,
                        color=ink, align=(.5, .5))

    def _emblem(self, dl: imgui.DrawList, center: Point, radius: float, item: Activity | None, unit: float) -> None:
        if item is None:
            self._idle_mark(dl, center, radius, unit)
            return
        colors, color = surface_visuals(self._theme), self._status_color(item)
        draw_circle_filled(dl, center, radius, colors["raised"])
        lo, hi = (center[0] - radius + 5 * unit, center[1] - radius + 5 * unit), (center[0] + radius - 5 * unit, center[1] + radius - 5 * unit)
        path = item.result_thumbnail_path if item.status in _SUCCESS and item.result_thumbnail_path else item.thumbnail_path
        reveal = (min(1, self._completion.sample(self._now) * 1.5)
                  if path != item.thumbnail_path and getattr(self, "_current_items", ()) and item.key == self._current_items[0].key else 1)
        # Who is working is the identity of a conversation; a finished result
        # with its own picture shows that picture instead. The portrait keeps
        # a dark gap inside the emblem's edge, where the working ring turns.
        actor_portrait = item.kind in _ACTOR_KINDS and bool(item.avatar_path) and not (
            item.status in _SUCCESS and item.result_thumbnail_path)
        shown = actor_portrait and self._portrait(dl, item.avatar_path, center, radius - 4 * unit)
        if not shown and reveal < 1 and path in TexturePool.TEXTURE_MAP:
            self._thumbnail(dl, item.thumbnail_path, lo, hi, 1-reveal)
            shown = self._thumbnail(dl, path, lo, hi, reveal)
        elif not shown:
            shown = self._thumbnail(dl, path, lo, hi)
        if not shown:
            icon = ("material_symbols/verified_user" if item.kind == "approval" else "runtime/runtime" if item.kind == "components" else
                    {"image": "generation/image", "video": "generation/video", "model": "generation/model"}.get(
                        item.media_kind, "generation/agent" if item.kind in _ACTOR_KINDS else "prompt/light"))
            draw_scene_icon(dl, lo, hi, icon, (20 * unit, 20 * unit), colors["text"] if item.status in ACTIVE_STATES else color)
        if item.progress is not None and not item.terminal:
            fraction = self._progress.sample(self._now) if getattr(self, "_current_items", ()) and item.key == self._current_items[0].key else item.progress
            draw_circle(dl, center, radius - unit, colors["inner"], 2 * unit)
            if fraction > 0:
                dl.path_arc_to(center, radius - unit, -pi * .5, -pi * .5 + 2 * pi * min(1, fraction), 48)
                dl.path_stroke(imgui.get_color_u32(color), 0, 2 * unit)
        elif item.status in ACTIVE_STATES and item.kind in _ACTOR_KINDS:
            # One arc turning on a faint track around the portrait, in the action's
            # color; it never overlaps the face and is never a percentage.
            arc = action_color(action_kind(self._item_action(item)[0]).color)
            ring = radius - 1.5 * unit
            draw_circle(dl, center, ring, with_alpha(arc, .25), 2 * unit)
            start = -pi * .5 if self._reduced else effects_policy.animation_time(self._now) * 2.6
            dl.path_clear()
            dl.path_arc_to(center, ring, start, start + 1.9, 40)
            dl.path_stroke(imgui.get_color_u32(arc), 0, 2 * unit)
        elif item.status in ACTIVE_STATES:
            # Orbiting dot indicates activity only; it is never a percentage.
            angle = -pi * .5 if self._reduced else effects_policy.animation_time(self._now) * 2.2
            dot = (center[0] + cos(angle) * (radius - unit), center[1] + sin(angle) * (radius - unit))
            draw_circle_filled(dl, dot, 2.5 * unit, color)
        self._state_badge(dl, center, radius, item, unit)

    def _emblem_stack(self, dl: imgui.DrawList, center: Point, radius: float, items: Sequence[Activity],
                      unit: float) -> float:
        """The first item in front and up to two other heroes behind it; returns their width."""
        first = items[0]
        seen = {first.avatar_path} if first.kind in _ACTOR_KINDS else set()
        others = []
        for item in items[1:]:
            if item.kind in _ACTOR_KINDS and item.avatar_path and item.avatar_path not in seen:
                seen.add(item.avatar_path)
                others.append(item)
                if len(others) == 2:
                    break
        step, small = radius * .9, radius * .82
        colors = surface_visuals(self._theme)
        for index, item in reversed(tuple(enumerate(others, 1))):
            behind = (center[0] + step * index, center[1])
            draw_circle_filled(dl, behind, small + 2 * unit, colors["body"])
            if not self._portrait(dl, item.avatar_path, behind, small):
                draw_circle_filled(dl, behind, small, colors["raised"])
        self._emblem(dl, center, radius, first, unit)
        return step * len(others)

    def _record(self, key):
        self.control_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    def _action_button(self, key: str, label: str, width: float, *, enabled: bool = True, symbol: str = "",
                       glyph: str = "", height: float | None = None, danger: bool = False) -> bool:
        clicked = scene_button("##Activity:" + key, _T(label), size=(width, 36 * self._unit if height is None else height),
                               unit=self._unit, enabled=enabled, kind="tile", symbol=symbol, glyph=glyph, label_size=18.75,
                               danger=danger)
        self._record(key)
        return clicked

    def _primary_label(self, item):
        if item is None:
            return "Recent tasks"
        if item.kind in {"notice", "asset_preparation"}:
            return "Details"
        return "Review task" if item.status in WAITING_STATES else "View result" if item.status in _SUCCESS else "Details"

    def _more_menu(self, item):
        popup = "##ActivityMore:" + item.key
        if not imgui.begin_popup(popup):
            return
        # Keep the popup open across live updates, but invalidate a press on
        # its old controls when the same card identity begins a new attempt.
        imgui.push_id(item.revision if item.kind in {"action_card", "asset_preparation"} else item.key)
        try:
            self._publish_window("scene:activity:menu")
            unit = self._unit
            locations = item.source_locations or getattr(item.source_snapshot, "source_locations", ())
            for index, location in enumerate(locations):
                label = _T("Locate source") + " · " + (location.get("scene_name") or str(index + 1))
                if self._action_button("source:" + item.key + ":" + str(index), label, 260 * unit):
                    self.app.spaces.request_locate_source(location)
                    imgui.close_current_popup()
            if not locations and item.source_snapshot is not None:
                if self._action_button("source:" + item.key + ":0", "Locate source", 260 * unit):
                    self._locate(item)
                    imgui.close_current_popup()
            if item.kind == "asset_preparation" and item.status == "waiting":
                if self._action_button("place:" + item.key, "Choose placement", 260 * unit):
                    self._preparation_action(item, "reposition")
                    imgui.close_current_popup()
            if item.can_cancel and self._action_button("stop:" + item.key, "Stop", 260 * unit):
                self._cancel(item)
                imgui.close_current_popup()
            if item.kind == "asset_preparation" and item.status == "error":
                if self._action_button("retry:" + item.key, "Retry", 260 * unit):
                    self._preparation_action(item, "retry")
                    imgui.close_current_popup()
            if item.terminal and self._action_button("dismiss:" + item.key, "Mark as read", 260 * unit):
                self._acknowledge(item)
                imgui.close_current_popup()
            if item.key in getattr(self, "_attention_keys", ()) and self._action_button("dismiss-attention:" + item.key, "Dismiss reminder", 260 * unit):
                self._dismiss_attention(item)
                imgui.close_current_popup()
            aside = item.key in self._aside_keys
            if not item.terminal and not aside:
                if self._action_button("aside:" + item.key, "Set aside", 260 * unit):
                    self._set_aside(item)
                    imgui.close_current_popup()
                self._hint("activity:aside:" + item.key, "Set aside",
                           "Only removes it from the activity summary; the task itself is unchanged")
            if aside and self._action_button("back:" + item.key, "Move back", 260 * unit):
                self._move_back(item)
                imgui.close_current_popup()
            if self._can_end(item):
                if self._action_button("end:" + item.key, "End task", 260 * unit):
                    self._request_end(item)
                    imgui.close_current_popup()
                self._hint("activity:end:" + item.key, "End task",
                           "Cancels the pending question or request and stops the run; the conversation is kept")
        finally:
            imgui.pop_id()
            imgui.end_popup()

    def _hint(self, key: str, title: str, line: str) -> None:
        draw_text_tooltip(self.app, _T(title), (_T(line),),
                          anchor=(tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())),
                          hover_key=key, hover_delay_ms=400, hovered=imgui.is_item_hovered())

    def _quick_action(self, item: Activity) -> tuple[str, str]:
        """The row's own remove control; reading or hiding never cancels work."""
        if not item.terminal:
            return "aside", "Set aside"
        if item.key in self._attention_keys:
            return "attention", "Dismiss reminder"
        if any(value.key == item.key for value in self._feed.unread_items):
            return "read", "Mark as read"
        return "forget", "Remove from the list"

    def _draw_row(self, item: Activity, width: float, *, aside: bool = False) -> None:
        unit, dl = self._unit, imgui.get_window_draw_list()
        lo = tuple(imgui.get_cursor_screen_pos())
        hi = (lo[0] + width, lo[1] + 84 * unit)
        clip = self._row_clip
        if hi[1] <= clip[0] or lo[1] >= clip[1]:
            imgui.dummy((width, 90 * unit))
            return
        self._queue_thumbnails((item,))
        # A row just set aside stays in place, disabled, until the pointer leaves.
        enabled = item.key in self._live_keys and (aside or item.key not in self._aside_keys)
        # The remove control appears on the hovered row, so narrow lists keep their text.
        # Stay revealed while the control itself is held, so the click can complete.
        revealed = mouse_hovering_rect(lo, hi, allow_when_blocked_by_active_item=True)
        quick = None if aside or not revealed else self._quick_action(item)
        controls = 92 if quick is not None else 48
        imgui.push_id(item.revision)
        try:
            clicked = imgui.invisible_button("##ActivityRow:" + item.key, (max(1, width - controls * unit), 84 * unit))
        finally:
            imgui.pop_id()
        hovered = imgui.is_item_hovered()
        self._record("row:" + item.key)
        draw_framed_surface(dl, lo, hi, theme=self._theme, unit=unit, rounding=14 * unit,
                            fill=self._theme.palette.surface_raised, hovered=hovered)
        self._emblem(dl, (lo[0] + 28 * unit, lo[1] + 29 * unit), 18 * unit, item, unit)
        tx, right = lo[0] + 58 * unit, hi[0] - (controls + 4) * unit
        truncated = self._label(dl, (tx, lo[1] + 8 * unit), (right, lo[1] + 31 * unit), _T(item.title), size=18.75)
        self._label(dl, (tx, lo[1] + 32 * unit), (right, lo[1] + 53 * unit), self._state_text(item), size=15, color=self._status_color(item))
        # Attention needs a readable next step; routine process logs live in details.
        message = (_T(item.message) if item.message else _T("Open details to continue")) if item.status in _FAILED | WAITING_STATES else ""
        crew = self._crew(item)
        if crew is not None and not message:
            message = self._crew_members(crew)
        shortened = self._label(dl, (tx, lo[1] + 55 * unit), (right, lo[1] + 76 * unit), message, size=15, color=self._theme.palette.text_muted)
        if item.task_steps:
            draw_task_steps_tooltip(self.app, item.task_steps, title=_T(item.title),
                                    message=_T(item.message), anchor=(lo, hi),
                                    hover_key="activity:steps:" + item.key, hovered=hovered)
        elif hovered and (truncated or shortened):
            draw_text_tooltip(self.app, _T("Details"), (_T(item.title), _T(item.message)) if item.message else (_T(item.title),),
                              anchor=(lo, hi), hover_key="activity:" + item.key, hover_delay_ms=500)
        if clicked and enabled:
            self._navigate(item)
        end = tuple(imgui.get_cursor_screen_pos())
        if quick is not None:
            action, label = quick
            imgui.set_cursor_screen_pos((hi[0] - 88 * unit, lo[1] + 24 * unit))
            imgui.push_id(item.revision)
            try:
                removed = self._action_button("remove:" + item.key, "", 36 * unit, enabled=enabled, glyph="close")
            finally:
                imgui.pop_id()
            draw_text_tooltip(self.app, _T(label), (), anchor=(tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())),
                              hover_key="activity:remove:" + item.key, hover_delay_ms=300, hovered=imgui.is_item_hovered())
            if removed and enabled:
                self._quick_remove(item, action)
        imgui.set_cursor_screen_pos((hi[0] - 44 * unit, lo[1] + 24 * unit))
        imgui.push_id(item.revision)
        try:
            more = self._action_button("more:" + item.key, "", 36 * unit, enabled=enabled, symbol="more")
        finally:
            imgui.pop_id()
        if more:
            imgui.open_popup("##ActivityMore:" + item.key)
        imgui.push_font(imgui.get_font(), 15 * unit)
        try:
            self._more_menu(item)
        finally:
            imgui.pop_font()
        imgui.set_cursor_screen_pos(end)
        imgui.dummy((0, 6 * unit))

    def _replay_session(self) -> str:
        """The viewed conversation when its latest task holds changes to replay and nothing runs, else ""."""
        panel = self.app.__dict__.get("agent_panel")
        session = panel.current_session() if panel is not None else None
        if session is None or panel.service.any_running():
            return ""
        session_id = str(session.root_session_id or session.id or "")
        return session_id if any(step.kind != "user" for step in JOURNAL.steps(session_id)) else ""

    def _draw_footprints(self, footprints: tuple[Footprint, ...], width: float, replay_session: str = "") -> None:
        """Recent looks, reads, edits and view moves; each can be framed again or its view restored. The
        heading line offers to replay the whole latest task."""
        unit = self._unit
        lo = tuple(imgui.get_cursor_screen_pos())
        imgui.push_font(imgui.get_font(), CAPTION.px*unit)
        try:
            imgui.text_colored(self._theme.palette.text_muted,
                               _T("Recent footprints", GUIDE_TCTX) if footprints else _T("Latest task", GUIDE_TCTX))
        finally:
            imgui.pop_font()
        if replay_session:
            end = tuple(imgui.get_cursor_screen_pos())
            label = _T("Replay the whole task", GUIDE_TCTX)
            button = scene_button_width(label, unit=unit, label_size=15)
            imgui.set_cursor_screen_pos((lo[0] + width - button, lo[1] - 4 * unit))
            if scene_button("##ActivityReplayTask", label, size=(button, 30 * unit), unit=unit, kind="tile",
                            label_size=15):
                presence = self.app.__dict__.get("agent_presence")
                if presence is not None and presence.start_replay(replay_session):
                    self.collapse()
            self._record("replay-task")
            imgui.set_cursor_screen_pos((end[0], max(end[1], lo[1] + 30 * unit)))
        now = PRESENCE.now()
        for footprint in footprints:
            imgui.push_id(str(footprint.id))
            try:
                self._draw_footprint(footprint, width, now)
            finally:
                imgui.pop_id()

    def _draw_footprint(self, footprint: Footprint, width: float, now: float) -> None:
        """One footprint: what the Agent did on the first line, how long ago under it, and its answer."""
        unit, dl = self._unit, imgui.get_window_draw_list()
        lo = tuple(imgui.get_cursor_screen_pos())
        hi = (lo[0] + width, lo[1] + 44 * unit)
        clip = self._row_clip
        if hi[1] <= clip[0] or lo[1] >= clip[1]:
            imgui.dummy((width, 46 * unit))
            return
        color = action_color(ACTION_TOKENS.get(footprint.kind, "think"))
        tile = (lo[0] + 4 * unit, lo[1] + 8 * unit)
        draw_circle_filled(dl, (tile[0] + 14 * unit, tile[1] + 14 * unit), 14 * unit, with_alpha(color, .16))
        draw_scene_icon(dl, tile, (tile[0] + 28 * unit, tile[1] + 28 * unit), ACTION_ICONS.get(footprint.kind, ""),
                        (17 * unit, 17 * unit), color)
        restore = footprint.kind == "organize"
        label = _T("Restore view", GUIDE_TCTX) if restore else _T("See again", GUIDE_TCTX)
        button = scene_button_width(label, unit=unit, label_size=15)
        text = footprint_text(footprint)
        right = hi[0] - button - 8 * unit
        truncated = self._label(dl, (lo[0] + 40 * unit, lo[1] + 2 * unit), (right, lo[1] + 24 * unit), text, size=16)
        self._label(dl, (lo[0] + 40 * unit, lo[1] + 24 * unit), (right, lo[1] + 42 * unit),
                    footprint_age(now - footprint.at), size=13, color=self._theme.palette.text_muted)
        if truncated and mouse_hovering_rect(lo, (right, hi[1])):
            draw_text_tooltip(self.app, text, (), anchor=(lo, hi), hover_key="activity:footprint:" + str(footprint.id),
                              hover_delay_ms=500, hovered=True)
        imgui.set_cursor_screen_pos((hi[0] - button, lo[1] + 6 * unit))
        enabled = not restore or presence_hooks.restore_info(footprint.restore_id) is not None
        clicked = scene_button("##ActivityFootprint:" + str(footprint.id), label, size=(button, 32 * unit), unit=unit,
                               enabled=enabled, kind="tile", label_size=15)
        self._record("footprint:" + str(footprint.id))
        if clicked and restore:
            restore_id = footprint.restore_id

            def apply(_context: bpy.types.Context | None) -> None:
                if presence_hooks.restore(restore_id, view=True, selection=False):
                    self.app.push_info_message(_T("View restored", GUIDE_TCTX))
            self.app.schedule_action(apply)
        elif clicked:
            # Step out of the way so the replayed frame is not under the open list.
            PRESENCE.replay(footprint.id)
            self.collapse()
        imgui.set_cursor_screen_pos((lo[0], hi[1]))
        imgui.dummy((width, 2 * unit))

    @staticmethod
    def _commentary_enabled(pref: BlenderAIStudioPref) -> bool:
        return pref.activity_narration_mode != "OFF" and pref.activity_narration_frequency != "OFF"

    def _draw_commentary_control(self, position: Point, unit: float) -> None:
        """Replay the latest line, or pause and resume it with a right click."""
        imgui.set_cursor_screen_pos(position)
        presenter = self._commentary
        paused = presenter is not None and presenter.controller.paused
        clicked = self._action_button("commentary", "", 36 * unit, glyph="commentary_paused" if paused else "commentary")
        if imgui.is_item_clicked(imgui.MouseButton.RIGHT):
            self.activate_commentary(right_click=True)
        elif clicked:
            self.activate_commentary()
        title = presenter.header_label() if presenter is not None else _T("Live commentary")
        draw_text_tooltip(self.app, title, (_T("Click to replay. Right-click to pause or resume."),),
                          anchor=(tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())),
                          hover_key="activity:commentary", hover_delay_ms=250, hovered=imgui.is_item_hovered())

    def _offer_companion(self, pref: BlenderAIStudioPref) -> None:
        """A new install in Simple is invited once, after its first real result."""
        if (self._invite_state != "idle" or not pref.companion_invitation_pending
                or pref.assistant_presence != "QUIET"):
            return
        if not any(item.status in _SUCCESS and item.kind != "notice" for item in self._current_items
                   if item.key in self._completion_keys):
            return
        self._invite_state = "showing"

        def shown(_context: bpy.types.Context | None) -> None:
            # Shown once: ignoring it is an answer too.
            get_pref().companion_invitation_pending = False

        self.app.schedule_action(shown)

    def _draw_companion_invitation(self, unit: float) -> None:
        self.invite_rect = None
        if (self._invite_state != "showing" or self.header_rect is None or self.expanded
                or getattr(self, "_card_detail_id", "") or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)):
            return
        manager = getattr(self.app, "overlay_manager", None)
        defer = getattr(manager, "defer_window", None)
        if callable(defer):
            # Submitted after the main windows, like card details, so it owns its clicks.
            defer("scene:activity:invite", lambda: self._draw_invitation_window(unit), level=OverlayLevel.FLOATING)
        else:
            self._draw_invitation_window(unit)

    def _draw_invitation_window(self, unit: float) -> None:
        if self._closed or self._invite_state != "showing" or self.header_rect is None:
            return
        app = self.app
        safe = get_scene_content_rect(app)
        width = min(340 * unit, safe.width - 24 * unit)
        if width < 240 * unit:
            return
        spec = CoachmarkSpec(title=_T("Want a hero to create with you?"),
                             body=_T("Shows hero portraits, card hands and live commentary. You can switch back in Settings at any time."),
                             primary=_T("Turn on companions"), secondary=_T("Keep it simple"))
        fonts = CoachmarkFonts(title=app.font_manager.bold_font, body=app.font_manager.medium_font)
        imgui.push_font(app.font_manager.medium_font, 15 * unit)
        try:
            height = coachmark_height(spec, width, fonts, unit=unit)
        finally:
            imgui.pop_font()
        hx, hy, hw, hh = self.header_rect
        position = clamp_pos((hx + hw * .5 - width * .5, hy + hh + 10 * unit), (width, height), safe)
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        try:
            imgui.begin("##ActivityCompanionInvite", False, _FLAGS)
            try:
                self._publish_window("scene:activity:invite")
                self.invite_rect = (*position, width, height)
                result = draw_coachmark("##CompanionInvite", spec, fonts, (width, height), unit=unit)
                # Same (min, max) form as every other island control rectangle.
                for key, (x, y, w, h) in result.controls.items():
                    self.control_rects["invite:" + key] = ((x, y), (x + w, y + h))
                if result.action is CoachmarkAction.PRIMARY:
                    self._invite_state = "done"
                    app.choose_presence("EXPRESSIVE")
                elif result.action is CoachmarkAction.SECONDARY:
                    self._invite_state = "done"
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()

    def _mode_line(self, pref: BlenderAIStudioPref) -> tuple[str, str, str] | None:
        """One line under the island: an upgrade's move to Efficient, or training offered in Efficient mode."""
        if pref.studio_mode_restore:
            return "restore", _T("Switched to Efficient mode"), _T("Restore previous settings")
        training = self.app.__dict__.get("training_center")
        if (pref.assistant_presence == "FOCUS" and training is not None and training.invitation_hint_visible
                and not training.visible and not training.running):
            return "training", _T("Get to know your workbench"), _T("Explore training")
        return None

    def _draw_mode_line(self, unit: float, pref: BlenderAIStudioPref) -> None:
        self.mode_line_rect = None
        line = self._mode_line(pref)
        if (line is None or self._invite_state == "showing" or self.header_rect is None or self.expanded
                or getattr(self, "_card_detail_id", "") or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)):
            return
        manager = getattr(self.app, "overlay_manager", None)
        defer = getattr(manager, "defer_window", None)
        if callable(defer):
            # Submitted after the main windows, like the companion invitation, so it owns its clicks.
            defer("scene:activity:mode-line", lambda: self._draw_mode_line_window(unit, line),
                  level=OverlayLevel.FLOATING)
        else:
            self._draw_mode_line_window(unit, line)

    def _draw_mode_line_window(self, unit: float, line: tuple[str, str, str]) -> None:
        if self._closed or self.header_rect is None:
            return
        key, text, action = line
        app = self.app
        safe = get_scene_content_rect(app)
        height, pad, gap, size = 44 * unit, 6 * unit, 8 * unit, 16
        control = height - pad * 2
        button = scene_button_width(action, unit=unit, label_size=size)
        lead = 14 * unit
        width = min(safe.width - 24 * unit,
                    lead + scene_label_width(text, unit=unit, size=size) + gap + button + gap + control + pad)
        if width < 200 * unit:
            return
        hx, hy, hw, hh = self.header_rect
        position = clamp_pos((hx + hw * .5 - width * .5, hy + hh + 10 * unit), (width, height), safe)
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        try:
            imgui.begin("##ActivityModeLine", False, _FLAGS)
            try:
                self._publish_window("scene:activity:mode-line")
                self.mode_line_rect = (*position, width, height)
                dl = imgui.get_window_draw_list()
                x, y = position
                draw_framed_surface(dl, (x, y), (x + width, y + height), unit=unit)
                close_x = x + width - pad - control
                button_x = close_x - gap - button
                label = ((x + lead, y), (button_x - gap, y + height))
                scene_label(dl, *label, text, unit=unit, size=size)
                if key == "restore" and mouse_hovering_rect(*label):
                    draw_text_tooltip(app, _T("Efficient mode"), (
                        _T("Silent, without commentary, heroes or cards. "
                           "Change it in Settings › Common › Mode."),), anchor=label, hover_key="activity:mode-line")
                imgui.set_cursor_screen_pos((button_x, y + pad))
                accepted = scene_button("##ModeLineAction", action, size=(button, control), unit=unit,
                                        label_size=size, primary=True)
                self.control_rects["mode-line:action"] = (tuple(imgui.get_item_rect_min()),
                                                          tuple(imgui.get_item_rect_max()))
                imgui.set_cursor_screen_pos((close_x, y + pad))
                dismissed = control_icon_button("##ModeLineClose", "close", size=control, unit=unit)
                self.control_rects["mode-line:close"] = (tuple(imgui.get_item_rect_min()),
                                                         tuple(imgui.get_item_rect_max()))
                if accepted or dismissed:
                    self._answer_mode_line(key, accepted)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()

    def _answer_mode_line(self, key: str, accepted: bool) -> None:
        """Training opens or waits; the upgrade's previous settings come back or are let go, on the TIMER."""
        app = self.app
        if key == "training":
            if accepted:
                app.training_center.open_training_from_hint()
            else:
                app.training_center.dismiss_invitation_hint()
            return

        def answer(_context: bpy.types.Context | None) -> None:
            pref = get_pref()
            if not accepted:
                pref.studio_mode_restore = ""
            else:
                try:
                    restore_previous(pref, app.agent_panel.service.config)
                except (OSError, ValueError) as exc:
                    app.push_error_message(str(exc))
            app._tag_host_redraw()

        app.schedule_action(answer)

    def _idle_rect(self, rect: Rect) -> Rect:
        """The idle capsule, centered in the permanent activity slot."""
        x, y, width, height = rect
        capsule = min(width, max(height, 88 * self._unit))
        return (x + (width - capsule) * .5, y, capsule, height)

    def _draw_aside_toggle(self, width: float, count: int) -> None:
        """Set-aside work stays one click away without taking list space."""
        label = _T("Set aside · {count}").format(count=count)
        if self._aside_scroll:
            # Opening the group brings it into view in a list that scrolls.
            imgui.set_scroll_here_y(0.0)
            self._aside_scroll = False
        if self._action_button("aside-toggle", label, width, symbol="up" if self._aside_open else "down",
                               height=38 * self._unit):
            self._aside_open = not self._aside_open
            self._aside_scroll = self._aside_open
        imgui.dummy((0, 4 * self._unit))

    def _draw_end_confirm(self) -> None:
        """Ending waiting work is explicit: one confirmation, then the owner's own cancel."""
        popup = "##ActivityEndTask"
        if self._end_requested:
            imgui.open_popup(popup)
            self._end_requested = False
        item = self._end_candidate
        if item is None:
            return
        unit = self._unit
        safe = get_scene_content_rect(self.app)
        width, height = min(400 * unit, safe.width), min(168 * unit, safe.height)
        anchor = self.header_rect or (safe.x_min, safe.y_min, safe.width, 0)
        position = clamp_pos((anchor[0] + anchor[2] * .5 - width * .5, anchor[1] + anchor[3] + 8 * unit),
                             (width, height), safe)
        imgui.set_next_window_pos(position, imgui.Cond.APPEARING)
        imgui.set_next_window_size((max(1, width), max(1, height)), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (16 * unit, 14 * unit))
        opened = imgui.begin_popup(popup, imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_BACKGROUND)
        try:
            if not opened:
                self._end_candidate = None
                return
            self._publish_window("scene:activity:end:menu")
            lo, size = imgui.get_window_pos(), imgui.get_window_size()
            draw_framed_surface(imgui.get_window_draw_list(), lo, (lo[0] + size[0], lo[1] + size[1]),
                                theme=self._theme, unit=unit)
            available = imgui.get_content_region_avail()
            stopping = self._end_mode == "stop"
            body = imgui.begin_child("##ActivityEndBody", (0, max(1, available[1] - 48 * unit)))
            try:
                if body:
                    imgui.push_font(imgui.get_font(), 18.75 * unit)
                    try:
                        title = _T("Stop {title}?") if stopping else _T("End {title}?")
                        imgui.text_wrapped(title.format(title=_T(item.title)))
                    finally:
                        imgui.pop_font()
                    imgui.push_style_color(imgui.Col.TEXT, self._theme.palette.text_muted)
                    try:
                        imgui.text_wrapped(_T("Stop the current Agent response? Completed work will be kept.") if stopping else
                                           _T("This cancels the pending question or request and stops the run. The conversation is kept."))
                    finally:
                        imgui.pop_style_color()
            finally:
                imgui.end_child()
            button = max(1, (available[0] - imgui.get_style().item_spacing[0]) * .5)
            if self._action_button("end-cancel", "Cancel", button):
                self._end_candidate = None
                imgui.close_current_popup()
            imgui.same_line()
            if self._action_button("end-confirm", "Stop" if stopping else "End task", button, danger=True):
                self._end_candidate = None
                imgui.close_current_popup()
                if stopping:
                    self._cancel(item)
                else:
                    self._end_task(item)
        finally:
            if opened:
                imgui.end_popup()
            imgui.pop_style_var()

    def _draw_action_chip(self, dl: imgui.DrawList, item: Activity, origin: Point, right: float, unit: float) -> float:
        """The action's icon and word before the summary; only the icon when space is short.

        Returns where the summary text starts.
        """
        entry = action_kind(self._item_action(item)[0])
        if entry.key == THINK:
            # The sentence already says the hero is thinking.
            return origin[0]
        color = action_color(entry.color)
        label = _T(entry.chip)
        height, pad, icon = 24 * unit, 7 * unit, (14 * unit if entry.icon else 0.)
        text_width = scene_label_width(label, unit=unit, size=14)
        full = pad + icon + (4 * unit if icon else 0.) + text_width + pad
        # Keep room for a readable sentence; the icon alone still names the kind.
        word = right - origin[0] - full >= 150 * unit or not icon
        width = full if word else height
        x, y = origin[0], origin[1] - height * .5
        if right - x - width < 60 * unit:
            return origin[0]
        dl.add_rect_filled((x, y), (x + width, y + height), imgui.get_color_u32(with_alpha(color, .16)), height * .5)
        dl.add_rect((x, y), (x + width, y + height), imgui.get_color_u32(with_alpha(color, .45)), height * .5, 0, unit)
        left = x + (pad if word else (width - icon) * .5)
        if icon:
            draw_scene_icon(dl, (left, y), (left + icon, y + height), entry.icon, (icon, icon), color)
            left += icon + 4 * unit
        if word:
            scene_label(dl, (left, y), (x + width - pad + unit, y + height), label, unit=unit, size=14, color=color)
        return x + width + 8 * unit

    def _can_stop(self, item: Activity) -> bool:
        return item.kind == "agent" and item.can_cancel and item.status in ACTIVE_STATES

    def _request_stop(self, item: Activity) -> None:
        self._end_candidate, self._end_mode, self._end_requested = item, "stop", True

    def _stop_now(self, item: Activity) -> None:
        """Stop control and the run together; the next action never starts."""
        PRESENCE.cancel_control(item.target_id)
        self._cancel(item)

    def _draw_compact_header(self, rect, items, appearance):
        """An icon summary occupies its slot; details open below the top row.

        Over a transform handle it fades, and a pointer on the handle passes through to Blender.
        """
        x, y, width, height = rect
        unit = self._unit
        handles = self._handles_under(rect)
        through = bool(handles) and handle_screen.contains(tuple(imgui.get_mouse_pos()), handles)
        self.passes_through = through
        imgui.set_next_window_pos((x,y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width,height), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0,0))
        imgui.push_style_var(imgui.StyleVar.ALPHA, appearance * (HANDLE_FADE if handles else 1.0))
        try:
            imgui.begin("##OSHeaderActivity", False, _FLAGS | (imgui.WindowFlags.NO_INPUTS if through else 0))
            try:
                if not through:
                    # A pointer on the handle below must reach Blender, so the island blocks nothing then.
                    self._publish_window("scene:activity:header")
                dl = imgui.get_window_draw_list()
                draw_framed_surface(dl, (x,y), (x+width,y+height), theme=self._theme,
                                    unit=unit, rounding=14*unit)
                imgui.set_cursor_screen_pos((x,y))
                if imgui.invisible_button("##ActivityHeader", (width,height)):
                    self.toggle_tasks()
                self._record("summary")
                item = items[0] if items else None
                if self._in_control(item):
                    dl.add_rect((x + unit, y + unit), (x + width - unit, y + height - unit),
                                imgui.get_color_u32(action_color("control")), 14 * unit, 0, 2 * unit)
                if item is None:
                    waiting = sum(value.status in WAITING_STATES for value in self._aside_items)
                    self._idle_mark(dl, (x+width*.5,y+height*.5), min(16*unit,height*.34), unit,
                                    waiting_aside=bool(waiting))
                    lines = [_T("No tasks in progress")]
                    if self._aside_items:
                        lines.append(_T("{count} tasks set aside").format(count=len(self._aside_items)))
                    lines.append(_T("Click to see recent tasks"))
                    draw_text_tooltip(self.app, _T("Activities"), tuple(lines),
                                      anchor=((x,y),(x+width,y+height)), hover_key="activity:idle",
                                      hover_delay_ms=250, hovered=imgui.is_item_hovered())
                    return
                self._emblem(dl, (x+width*.5,y+height*.5), min(18*unit,height*.38), item, unit)
                if len(items) > 1:
                    self._label(dl, (x+width-26*unit,y+2*unit), (x+width-4*unit,y+22*unit),
                                str(len(items)), size=12, align=(1,.5))
                if item.task_steps:
                    draw_task_steps_tooltip(self.app, item.task_steps, title=_T(item.title),
                                            message=self._summary_text,
                                            anchor=((x,y),(x+width,y+height)),
                                            hover_key="activity:header:steps", hovered=imgui.is_item_hovered())
                else:
                    draw_text_tooltip(self.app, _T("Activities"), (self._summary_text,),
                                      anchor=((x,y),(x+width,y+height)), hover_key="activity:header",
                                      hover_delay_ms=250, hovered=imgui.is_item_hovered())
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)

    def _handles_under(self, rect) -> tuple[tuple[float, float, float, float], ...]:
        """The transform handles (Studio rectangles) that ``rect`` covers in the app's own area."""
        area = self.app.context.area if self.app.context is not None else None
        region = self.app.context.region if self.app.context is not None else None
        if area is None or region is None:
            return ()
        scale = float(self.app.screen_scale)
        found = tuple(handle_screen.to_studio(box, region.height, scale)
                      for box in handle_screen.boxes(area.as_pointer()))
        return tuple(box for box in found if handle_screen.overlaps(rect, (box,)))

    def _draw_arrival(self, target, unit, now):
        arrival = self._arrival.sample(now)
        if not self._arrival_origin or arrival >= 1 or self._reduced or self._quiet_presentation:
            return
        ox, oy = self._arrival_origin
        dx, dy = ox-target[0], oy-target[1]
        factor = min(1, 180*unit/max(1, (dx*dx+dy*dy)**.5))
        start = (target[0]+dx*factor, target[1]+dy*factor)
        px = start[0]+(target[0]-start[0])*arrival
        py = start[1]+(target[1]-start[1])*arrival-20*unit*sin(pi*arrival)
        side = (32-12*arrival)*unit
        dl = imgui.get_foreground_draw_list()
        if not self._thumbnail(dl, self._arrival_path, (px-side, py-side), (px+side, py+side), 1-arrival*.45) and self._arrival_kind == "action_card":
            draw_framed_surface(dl, (px-side*.7, py-side), (px+side*.7, py+side),
                                theme=self._theme, unit=unit, rounding=6*unit)
            draw_scene_icon(dl, (px-side*.7, py-side), (px+side*.7, py+side),
                            "navigation/workflows", (24*unit, 24*unit), self._theme.palette.accent)

    def draw(self):
        if self._closed:
            return
        self.passes_through = False
        self._refresh()
        self.footer_rect = None
        if ((self.expanded or getattr(self, "_card_detail_id", "") or getattr(self, "_tasks_requested", False))
                and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP) and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE)):
            self._close_card_detail()
        pref = get_pref()
        self._theme = self._style()
        dimensions = metrics(self.app.screen_scale, getattr(pref, "activity_island_size", "STANDARD"))
        header_layout = getattr(self.app, "_os_header_layout", None)
        self._unit = header_layout["unit"] if header_layout is not None else dimensions.unit
        self._reduced = effects_policy.reduced_motion(bool(getattr(pref, "activity_island_reduce_motion", False))) or focus_enabled()
        self._quiet_presentation = is_minimal(effects_policy.assistant_presence()) or focus_enabled()
        self._playful = not self._quiet_presentation and effects_policy.assistant_presence() == "EXPRESSIVE"
        now = self._now = time.monotonic()
        self._wall_now = time.time()
        # Computer control by session, including a just-finished control's short linger.
        self._controls = {mark.session_id: mark for mark in PRESENCE.marks(now) if mark.kind == "control"}
        if self._reduced:
            for transition in (self._content, self._completion, self._arrival, self._progress):
                transition.retarget(transition.target, now, reduced_motion=True)
        items = self._visible_items()
        current = self._current_items
        recent = self._recent_display_items
        # InfHeartOS owns a permanent entry. Idle is a presentation state;
        # it is never inserted into the feed as a made-up task.
        self._appearance.retarget(1., now, duration=.25, reduced_motion=self._reduced)
        self._expansion.retarget(float(self.expanded), now, duration=.24, reduced_motion=self._reduced, playful=self._playful)
        appearance, expansion = self._appearance.sample(now), self._expansion.sample(now)
        self._update_motion(current, now)
        if appearance <= .001:
            self.window_rect = self.detail_rect = self.header_rect = None
            self.control_rects.clear()
            if self._appearance.is_running(now):
                self.app._tag_host_redraw()
            safe = get_scene_content_rect(self.app)
            self._draw_narration(safe, self._unit, appearance, now)
            self._draw_notice_detail()
            self._draw_end_confirm()
            self._draw_card_activity_overlays()
            self._draw_scene_drop_progress()
            return
        self._queue_thumbnails(current)
        self.control_rects, self._ready_thumbnails = {}, set()
        safe, unit = get_scene_content_rect(self.app), self._unit
        compact_header = header_layout is not None and not header_layout["activity_label"]
        self.header_rect = header_layout["activity"] if header_layout is not None else None
        if header_layout is not None and self.header_rect is None:
            # The extreme-narrow header gives the top row to OS recovery.
            # Keep an independent small activity entry immediately below it.
            self.header_rect = narrow_activity_rect(header_layout, safe)
        collapsed = not self.expanded and expansion <= .001
        # Idle shrinks into a small capsule inside its slot; the slot never moves.
        idle_capsule = header_layout is not None and self.header_rect is not None and not current and collapsed
        if idle_capsule:
            self.header_rect = self._idle_rect(self.header_rect)
        if compact_header or idle_capsule:
            if self.header_rect is not None:
                self._draw_compact_header(self.header_rect, current, appearance)
                hx, hy, hw, hh = self.header_rect
                self._draw_arrival((hx+hw*.5, hy+hh*.5), unit, now)
            if collapsed:
                self.window_rect, self.detail_rect = self.header_rect, None
                self.debug_snapshot = dict(title=self._summary_text, order=[v.key for v in items],
                                           idle=not current, current_keys=[v.key for v in current],
                                           recent_keys=[v.key for v in recent], completion_keys=sorted(self._completion_keys),
                                           attention_keys=sorted(self._attention_keys),
                                           aside_keys=sorted(self._aside_keys), idle_capsule=idle_capsule,
                                           compact=compact_header, header_rect=self.header_rect,
                                           motion=dict(appearance=appearance, expansion=expansion,
                                                       content_alpha=self._content.sample(now),
                                                       completion=self._completion.sample(now), arrival=self._arrival.sample(now)))
                if any(value.is_running(now) for value in (self._appearance,self._expansion,self._content,
                                                          self._completion,self._arrival,self._progress)) or (not self._reduced and any(item.status in ACTIVE_STATES for item in current)):
                    self.app._tag_host_redraw()
                self._draw_narration(safe, unit, appearance, now)
                self._offer_companion(pref)
                self._draw_companion_invitation(unit)
                self._draw_mode_line(unit, pref)
                self._draw_notice_detail()
                self._draw_end_confirm()
                self._draw_card_activity_overlays()
                return
        aside = self._aside_display_items
        grouped = sum(bool(group) for group in (items, aside, recent)) > 1
        row_count = len(items) + len(recent) + (len(aside) if self._aside_open else 0)
        listed = row_count + len(aside)
        # What the Agent recently looked at, read, edited or framed follows the tasks.
        footprints = PRESENCE.footprints(8)
        # The conversation's latest task can be replayed from here (its changes, every hero's and the user's).
        replay_session = self._replay_session()
        footprint_height = ((30 + 46 * min(4, len(footprints))) * unit if footprints
                            else 40 * unit if replay_session else 0.)
        body_height = ((90*min(3, row_count) + (46 if aside else 0) + 52 + (28 if recent else 0) + (28 if grouped else 0)) * unit
                       if listed else (60 if footprints else 92)*unit) + footprint_height
        if header_layout is not None:
            header = header_layout["height"]
            if compact_header:
                detail_layout = dict(header_layout, activity=self.header_rect)
                x, y, width = expanded_activity_rect(detail_layout, safe)
                if safe.y_max - y < min(header + 92*unit, safe.height):
                    # The independent dropdown can use the safe viewport in
                    # a short editor. Its own close control stays reachable;
                    # the permanent header slot itself does not move.
                    y = max(safe.y_min, safe.y_max - min(safe.height, header + body_height))
            else:
                x, y, width, header = self.header_rect
            # Width and top edge belong to the shared row. Animation only grows
            # the body downward; it cannot push map or recovery buttons away.
            content_height = min(body_height, max(0,safe.y_max-y-header))
            height = header + content_height * min(1,max(0,expansion))
        else:
            width = min(440*unit, safe.width)
            header = min(48*unit, safe.height)
            content_height = min(body_height, max(0,safe.height-header-12*unit))
            x, y = self._summary_position(safe, width, header, unit, minimum_height=header)
            content_height = min(content_height,max(0,safe.y_max-y-header))
            height = header+content_height*min(1,max(0,expansion))
            self.header_rect = (x,y,width,header)
        # Closed, the summary bar fades over a transform handle and lets a pointer on it through; open, it stays.
        handles = self._handles_under((x, y, width, height)) if collapsed else ()
        through = bool(handles) and handle_screen.contains(tuple(imgui.get_mouse_pos()), handles)
        self.passes_through = through
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((max(1, width), max(1, height)), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.ALPHA, appearance * (HANDLE_FADE if handles else 1.0))
        try:
            imgui.begin("##SceneActivityIsland", False, _FLAGS | (imgui.WindowFlags.NO_INPUTS if through else 0))
            try:
                self.window_rect = (x, y, width, height)
                self.detail_rect = self.window_rect if expansion > .01 else None
                if not through:
                    self._publish_window("scene:activity")
                dl = imgui.get_window_draw_list()
                draw_framed_surface(dl, (x, y), (x + width, y + height), theme=self._theme,
                                    unit=unit, rounding=14 * unit)
                item = current[0] if current else None
                completion = self._completion.sample(now)
                pulse = sin(pi * min(1, completion)) if not self._reduced and not self._quiet_presentation else 0
                if pulse > .01 and item is not None:
                    color = self._status_color(item)
                    dl.add_rect((x + unit, y + unit), (x + width - unit, y + height - unit),
                                imgui.get_color_u32((*color[:3], pulse * .55)), 24 * unit, 0, 2 * unit)
                control = self._in_control(item)
                if control:
                    # The Agent holds the mouse and keyboard: the whole island says so.
                    dl.add_rect((x + unit, y + unit), (x + width - unit, y + header - unit),
                                imgui.get_color_u32(action_color("control")), 14 * unit, 0, 2 * unit)
                # Summary and primary action have separate, stable hit regions.
                primary_width = 124 * unit if width >= 360 * unit else 100 * unit if width >= 300 * unit else 36 * unit
                # Commentary replay and pause sit in the opened island, beside its close control.
                commentary_width = 44 * unit if self.expanded and self._commentary_enabled(pref) else 0.0
                stop_width = (44 * unit if item is not None and not self.expanded and not control
                              and primary_width > 36 * unit and self._can_stop(item) else 0.0)
                # A narrow island's one icon becomes Stop while a hero works; the summary still opens the list.
                narrow_stop = (item is not None and not self.expanded and not control and primary_width <= 36 * unit
                               and self._can_stop(item))
                imgui.set_cursor_screen_pos((x, y))
                if imgui.invisible_button("##ActivitySummary", (max(1, width - primary_width - commentary_width - stop_width - 18 * unit), header)):
                    self.toggle_tasks()
                self._record("summary")
                stack = 0.0
                if item is None:
                    self._emblem(dl, (x + 28 * unit, y + header * .5), 18 * unit, item, unit)
                else:
                    # Several workers show up to three faces, so the icon follows who is busy.
                    stack = self._emblem_stack(dl, (x + 28 * unit, y + header * .5), 18 * unit, current, unit)
                text_left, text_right = x + 58 * unit + stack, x + width - primary_width - commentary_width - stop_width - 24 * unit
                if item is not None and item.kind in _ACTOR_KINDS and item.status in ACTIVE_STATES:
                    text_left = self._draw_action_chip(dl, item, (text_left, y + header * .5), text_right, unit)
                content_alpha = self._content.sample(now)
                if self._old_summary and content_alpha < .999:
                    old = self._old_summary
                    if self._old_short and scene_label_width(old, unit=unit, size=18.75) > text_right - text_left:
                        old = self._old_short
                    self._label(dl, (text_left, y - 6 * unit * content_alpha), (text_right, y + header - 6 * unit * content_alpha), old, alpha=1-content_alpha)
                summary = self._summary_text
                if self._summary_short and scene_label_width(summary, unit=unit, size=18.75) > text_right - text_left:
                    # Keep what the hero does; the portrait beside it already says who.
                    summary = self._summary_short
                cut = self._label(dl, (text_left, y + 6 * unit * (1-content_alpha)), (text_right, y + header + 6 * unit * (1-content_alpha)), summary, alpha=content_alpha)
                if item is not None and item.task_steps:
                    draw_task_steps_tooltip(self.app, item.task_steps, title=_T(item.title),
                                            message=_T(item.message), anchor=((x, y), (x+width, y+header)),
                                            hover_key="activity:summary:steps:" + item.key,
                                            hovered=imgui.is_item_hovered())
                elif cut and imgui.is_item_hovered():
                    draw_text_tooltip(self.app, _T("Details"), (self._summary_text,), anchor=((x, y), (x+width, y+header)), hover_key="activity:summary", hover_delay_ms=500)
                if commentary_width:
                    self._draw_commentary_control((x + width - primary_width - 12 * unit - commentary_width,
                                                   y + (header - 36 * unit) * .5), unit)
                if stop_width:
                    imgui.set_cursor_screen_pos((x + width - primary_width - 12 * unit - stop_width,
                                                 y + (header - 36 * unit) * .5))
                    if self._action_button("stop:" + item.key, "", 36 * unit, symbol="stop"):
                        self._request_stop(item)
                    if imgui.is_item_hovered():
                        draw_text_tooltip(self.app, _T("Stop"), (_T("Stop the current Agent response? Completed work will be kept."),),
                                          anchor=self.control_rects["stop:" + item.key], hover_key="activity:stop",
                                          hover_delay_ms=400, hovered=True)
                imgui.set_cursor_screen_pos((x + width - primary_width - 12 * unit, y + (header - 36 * unit) * .5))
                stop_now = control and not self.expanded
                label = ("" if self.expanded or primary_width <= 36 * unit else
                         "Stop" if stop_now else self._primary_label(item))
                symbol = ("up" if self.expanded else "stop" if (stop_now or narrow_stop) and primary_width <= 36 * unit
                          else "more" if primary_width <= 36 * unit else "")
                primary_key = "close" if self.expanded else "primary:" + (item.key if item is not None else "idle")
                imgui.push_id(item.revision if item is not None else "idle")
                try:
                    primary_clicked = self._action_button(primary_key, label, primary_width, enabled=item is None or item.key in self._live_keys,
                                                          symbol=symbol, danger=stop_now)
                finally:
                    imgui.pop_id()
                if narrow_stop and imgui.is_item_hovered():
                    draw_text_tooltip(self.app, _T("Stop"), (_T("Stop the current Agent response? Completed work will be kept."),),
                                      anchor=self.control_rects[primary_key], hover_key="activity:stop",
                                      hover_delay_ms=400, hovered=True)
                if primary_clicked and stop_now:
                    # Stopping control is immediate: no confirmation stands between the user and the mouse.
                    self._stop_now(item)
                elif primary_clicked and narrow_stop:
                    self._request_stop(item)
                elif primary_clicked:
                    if self.expanded or getattr(self, "_card_detail_id", ""):
                        self._close_card_detail()
                    elif item is None or len(current) > 1 or item.status in ACTIVE_STATES:
                        self._close_card_detail(show_tasks=True)
                    else:
                        self._navigate(item)
                if expansion > .02 and height - header >= 52 * unit:
                    alpha = min(1, max(0, (expansion - .15) / .85))
                    imgui.push_style_var(imgui.StyleVar.ALPHA, appearance * alpha)
                    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
                    try:
                        imgui.set_cursor_screen_pos((x + 10 * unit, y + header))
                        # The child clips to the animated surface; closed pixels
                        # cannot receive invisible row/menu clicks.
                        row_area = max(1, height - header - (52 * unit if listed else 0))
                        self._row_clip = (y + header, y + header + row_area)
                        shown = imgui.begin_child("##ActivityRows", (max(1, width - 20 * unit), row_area))
                        try:
                            if shown:
                                imgui.begin_disabled(expansion < .95)
                                try:
                                    if listed:
                                        for title, group in (("Current tasks", items), ("Set aside", aside), ("Recent tasks", recent)):
                                            if not group:
                                                continue
                                            if title == "Set aside":
                                                self._draw_aside_toggle(imgui.get_content_region_avail()[0], len(group))
                                                if not self._aside_open:
                                                    continue
                                            elif grouped or title == "Recent tasks":
                                                imgui.push_font(imgui.get_font(), 15*unit)
                                                try:
                                                    imgui.text_colored(self._theme.palette.text_muted, _T(title))
                                                finally:
                                                    imgui.pop_font()
                                            for value in group:
                                                imgui.push_id(value.key)
                                                try:
                                                    self._draw_row(value, imgui.get_content_region_avail()[0], aside=title == "Set aside")
                                                finally:
                                                    imgui.pop_id()
                                    else:
                                        lo = tuple(imgui.get_cursor_screen_pos())
                                        empty = 60*unit if footprints else row_area
                                        self._label(dl, (lo[0]+6*unit, lo[1]), (x+width-16*unit, lo[1]+empty),
                                                    _T("No tasks yet"), size=15, color=self._theme.palette.text_muted)
                                        imgui.dummy((max(1, width-20*unit), empty))
                                    if footprints or replay_session:
                                        self._draw_footprints(footprints, imgui.get_content_region_avail()[0],
                                                              replay_session)
                                finally:
                                    imgui.end_disabled()
                        finally:
                            imgui.end_child()
                        if expansion >= .95 and listed:
                            self.footer_rect, _ = activity_footer_geometry(x, y, width, height, unit)
                            actions = []
                            if self._feed.unread_items:
                                actions.append(("clear", "Mark all read"))
                            if self._feed.clearable_recent():
                                actions.append(("tidy", "Clear finished"))
                            rects = activity_footer_buttons(x, y, width, height, unit, max(1, len(actions)))
                            left = rects[len(actions) - 1][0] if actions else x + width - 12 * unit
                            self._label(dl, (x+16*unit, self.footer_rect[1]), (left-8*unit, y+height),
                                        _T("{count} activities").format(count=len(items) + len(aside) + len(recent)),
                                        size=15, color=self._theme.palette.text_muted)
                            for (key, label), rect in zip(actions, rects):
                                imgui.set_cursor_screen_pos(rect[:2])
                                if self._action_button(key, label, rect[2], height=rect[3]):
                                    if key == "clear":
                                        self._clear_results()
                                    else:
                                        self._feed.clear_recent()
                    finally:
                        imgui.pop_style_var(2)
                arrival = self._arrival.sample(now)
                if not compact_header:
                    self._draw_arrival((x+28*unit, y+header*.5), unit, now)
                lead_kind = self._item_action(item)[0] if item is not None and item.kind in _ACTOR_KINDS and item.status in ACTIVE_STATES else ""
                self.debug_snapshot = dict(title=self._summary_text, state_text=self._state_text(item) if item is not None else _T("Standing by"), order=[v.key for v in items],
                    action_kind=lead_kind, control=control,
                    stop_visible=bool(stop_width) or narrow_stop or (control and not self.expanded),
                    idle=not current, current_keys=[v.key for v in current], recent_keys=[v.key for v in recent],
                    completion_keys=sorted(self._completion_keys), attention_keys=sorted(self._attention_keys),
                    aside_keys=sorted(self._aside_keys), aside_open=self._aside_open, idle_capsule=False,
                    scale=unit*self.app.screen_scale, font_size=18.75*unit, row_height=84*unit,
                    compact=compact_header, header_rect=self.header_rect,
                    motion=dict(appearance=appearance, expansion=expansion, content_alpha=content_alpha, completion=completion, arrival=arrival),
                    thumbnail_ready=sorted(self._ready_thumbnails), unread_count=len(self._feed.unread_items))
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)
        self._draw_narration(safe, unit, appearance, now)
        self._offer_companion(pref)
        self._draw_companion_invitation(unit)
        self._draw_mode_line(unit, pref)
        moving = any(value.is_running(now) for value in (self._appearance, self._expansion, self._content, self._completion, self._arrival, self._progress))
        if moving or (not self._reduced and any(item.status in ACTIVE_STATES for item in current)):
            self.app._tag_host_redraw()
        self._draw_notice_detail()
        self._draw_end_confirm()
        self._draw_card_activity_overlays()
        self._draw_scene_drop_progress()
