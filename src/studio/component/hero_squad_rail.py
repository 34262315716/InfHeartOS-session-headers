"""Cached companion presence beside Genesis, without replacing its conversation."""
from __future__ import annotations

from contextlib import contextmanager
import math
import time
from typing import TYPE_CHECKING, Iterator

from slimgui import imgui

from ...i18n import _T
from ...utils import get_pref
from ..agent.text_selection import SelectionDocument, SelectionRun
from ..agent.ui.chat_palette import chat_visuals, readable_chat_color
from ..agent.ui.game_chat_style import draw_chat_bubble
from ..agent.ui.speaker_avatar import speaker_texture
from ..agent.ui.text_selection import TextSelectionController
from ..gui import effects_policy
from ..gui.app.themes import get_theme
from ..gui.control_glyphs import draw_control_glyph
from ..gui.display_scale import ui_unit
from ..gui.header_close import draw_header_close_button
from ..gui.os_header_layout import narrow_activity_rect
from ..gui.overlay_manager import OverlayLevel
from ..gui.paint import draw_smooth_rect_filled
from ..gui.scene_surfaces import scene_button, scene_label, surface_visuals
from ..gui.task_status_text import task_state_text
from .. import task_status
from ..gui.widgets import CustomWidgets, mouse_hovering_rect
from ..gui.window_bounds import get_scene_content_rect, get_viewport_safe_rect
from ..panels.types import AIStudioPanelType
from .hero_rail_presentation import RailText, measured_lines, profile_sections, speech_excerpt

if TYPE_CHECKING:
    from bpy.types import Context
    from ..panels.app import AIStudio


Rect = tuple[float, float, float, float]
HeroKey = tuple[str, str]
_OWNER = "genesis:squad"
_PROFILE_OWNER = "genesis:squad:profile"
_SPEECH_OWNER = "genesis:squad:speech"
_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE
          | imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_COLLAPSE
          | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_BACKGROUND
          | imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS)


def squad_rail_rect(shell: Rect, bounds: Rect, count: int, unit: float,
                    top_control: Rect | None = None) -> Rect | None:
    """Reserve only a narrow column of portraits outside the conversation."""
    if count <= 0 or shell[2] <= 0 or shell[3] <= 0:
        return None
    left, top, width, height = bounds
    x = shell[0] + shell[2] + 6 * unit
    if left + width - x - 6 * unit < 68 * unit:
        return None
    y = max(top + 6 * unit, shell[1] + 54 * unit)
    if top_control is not None:
        # The first portrait's halo fits inside the rail's 8u inset. Reserve
        # the full breathing room before that inset, including after resize.
        y = max(y, top_control[1] + top_control[3] + 24 * unit)
    bottom = min(top + height - 6 * unit, shell[1] + shell[3])
    rail_height = min(count * 68 * unit, bottom - y)
    return (x, y, 68 * unit, rail_height) if rail_height >= 68 * unit else None


def stable_hero_order(previous: tuple[HeroKey, ...], heroes: tuple[dict, ...]) -> tuple[HeroKey, ...]:
    """Working/speaking updates never move existing portraits around."""
    keys = tuple(dict.fromkeys((str(hero.get("role_id", "")), str(hero.get("state_id", "")))
                              for hero in heroes if hero.get("role_id")))
    return tuple(key for key in previous if key in keys) + tuple(key for key in keys if key not in previous)


def _compact_text(value: str, limit: int = 26) -> str:
    """Keep roster rows readable without letting long assignments spill out."""
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[:max(1, limit - 1)].rstrip() + "…"


def hero_profile_detail(hero: dict) -> str:
    return "\n".join(label + " · " + text for label, text in profile_sections(hero, _T))


def hero_status_visual(status: str, speaking: bool = False) -> tuple[str, bool]:
    """Keep real activity distinct from a seat waiting for its prerequisites."""
    if speaking:
        return "accent", True
    if status in {"planning", "reviewing"}:
        return "activity", True
    if status in {"running", "working", "speaking", "correcting"}:
        return "accent", True
    if status in {"verified", "verified_unchecked", "review_passed"}:
        return "success", False
    if status in {"blocked", "approval", "failed", "error", "needs_attention", "review_found_issues"}:
        return "warning", False
    if status in {"waiting", "unconfirmed", "submitted", "completed", "done", "plan_delivered", "replied"}:
        return "muted", False
    return "border", False


def squad_scene_obstacles(handle: tuple[tuple[float, float], tuple[float, float]] | None,
                          toolbar: Rect | None) -> tuple[Rect, ...]:
    """Native scene controls publish geometry outside OverlayManager."""
    rects = []
    if handle is not None:
        lo, hi = handle
        if hi[0] > lo[0] and hi[1] > lo[1]:
            rects.append((lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]))
    if toolbar is not None and toolbar[2] > 0 and toolbar[3] > 0:
        rects.append(toolbar)
    return tuple(rects)


def expanded_paint_rect(rect: Rect, padding: float) -> Rect:
    """Allow the full stroke and AA fringe without enlarging input ownership."""
    left, top = math.floor(rect[0] - padding), math.floor(rect[1] - padding)
    right = math.ceil(rect[0] + rect[2] + padding)
    bottom = math.ceil(rect[1] + rect[3] + padding)
    return left, top, right - left, bottom - top


def squad_progress(snapshot: dict, count: int) -> tuple[int, int, str]:
    """Return one based stage progress and a stable overall status label."""
    if count <= 0:
        return 0, 0, task_status.STANDING_BY
    status = str(snapshot.get("status", "running"))
    stage_count = max(count, int(snapshot.get("stage_count", 0) or 0))
    raw_index = max(0, int(snapshot.get("stage_index", 0) or 0))
    if snapshot.get("display_status") in {"verified", "verified_unchecked"}:
        return stage_count, stage_count, str(snapshot.get("display_label") or task_status.VERIFIED_RESULT)
    if status == "completed":
        return stage_count, stage_count, str(snapshot.get("display_label") or task_status.RESULT_UNCONFIRMED)
    return min(raw_index + 1, stage_count), stage_count, str(snapshot.get("display_label") or task_status.HERO_STATES.get(status, task_status.NEEDS_ATTENTION))


def rect_overlap(first: Rect, second: Rect, gap: float = 0.0) -> bool:
    return (first[0] < second[0] + second[2] + gap
            and first[0] + first[2] + gap > second[0]
            and first[1] < second[1] + second[3] + gap
            and first[1] + first[3] + gap > second[1])


def beside_avatar(anchor: Rect, bounds: Rect, width: float, height: float, unit: float,
                  blocked: tuple[Rect, ...] = (), *, paint_margin: float = 0.0) -> Rect | None:
    """Try nearby free space; never clamp a transient card over its speaker."""
    if paint_margin:
        envelope = beside_avatar(anchor, bounds, width + 2 * paint_margin, height + 2 * paint_margin,
                                 unit, blocked)
        if envelope is None or min(envelope[2:]) <= 2 * paint_margin:
            return None
        return (envelope[0] + paint_margin, envelope[1] + paint_margin,
                envelope[2] - 2 * paint_margin, envelope[3] - 2 * paint_margin)
    left, top, safe_width, safe_height = bounds
    gap = 8 * unit
    min_x, min_y = left + 6 * unit, top + 6 * unit
    max_x, max_y = left + safe_width - 6 * unit, top + safe_height - 6 * unit
    width, height = min(width, max_x - min_x), min(height, max_y - min_y)
    if width <= 0 or height <= 0:
        return None
    obstacles = (anchor,) + tuple(r for r in blocked if r[2] > 0 and r[3] > 0)
    preferred_y = min(max(min_y, anchor[1]), max_y - height)
    # Prefer the speaker's right, then left. Move around obstacle edges only
    # when necessary, keeping every portrait and business window uncovered.
    xs = [anchor[0] + anchor[2] + gap, anchor[0] - width - gap]
    ys = [preferred_y, anchor[1] - height - gap, anchor[1] + anchor[3] + gap]
    for r in obstacles:
        xs.extend((r[0] + r[2] + gap, r[0] - width - gap))
        ys.extend((r[1] - height - gap, r[1] + r[3] + gap))
    xs.extend((min_x, max_x - width))
    ys.extend((min_y, max_y - height))
    for x in xs[:2]:
        rect = x, preferred_y, width, height
        if (min_x <= x and x + width <= max_x
                and not any(rect_overlap(rect, obstacle, 3 * unit) for obstacle in obstacles)):
            return rect
    candidates = []
    for x in dict.fromkeys(xs):
        for y in dict.fromkeys(ys):
            rect = (x, y, width, height)
            if x < min_x or y < min_y or x + width > max_x or y + height > max_y:
                continue
            if abs(y - preferred_y) > 240 * unit:
                continue
            if any(rect_overlap(rect, obstacle, 3 * unit) for obstacle in obstacles):
                continue
            distance = abs(x - (anchor[0] + anchor[2] + gap)) + abs(y - preferred_y) * 1.5
            candidates.append((distance, rect))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


class HeroSquadRail:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.window_rect: Rect | None = None
        self.profile_rect: Rect | None = None
        self.hover_rect: Rect | None = None
        self.speech_rect: Rect | None = None
        self.avatar_rects: dict[HeroKey, Rect] = {}
        self.avatar_paint_rects: dict[HeroKey, Rect] = {}
        self.control_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self.visible = False
        self._session_id = ""
        self._task_id = ""
        self._order: tuple[HeroKey, ...] = ()
        self._selected: HeroKey | None = None
        self._hovered: HeroKey | None = None
        self._arrival_seen: set[str] = set()
        self._hover_candidate: HeroKey | None = None
        self._hover_since = 0.0
        self._hover_until = 0.0
        self._dismissed: HeroKey | None = None
        self._previous_profile: Rect | None = None
        self._pointer_hero: HeroKey | None = None
        self._first_member = 0
        self._obstacles: tuple[Rect, ...] = ()
        self._speech_id = ""
        self._speech_until = 0.0
        self._card_task_id = ""
        self._card_execution = ""
        self._cast_hero: HeroKey | None = None
        self._active_key: HeroKey | None = None
        self._cast_title = ""
        self._cast_until = 0.0
        self._speech_metric_key: tuple = ()
        self._speech_height = 0.0
        self._profile_metric_key: tuple = ()
        self._profile_text_height = 0.0
        self.profile_layout: dict = {}
        self.speech_layout: dict = {}
        self._text_cache: dict[tuple, RailText] = {}
        self._selection: TextSelectionController | None = None
        self._profile_place_key: tuple = ()
        self._profile_place: Rect | None = None
        self._fallback_key: tuple = ()
        self._presented_speech: dict = {}
        self._metric_theme = None
        self._palette_theme = None
        self._palette: dict = {}
        self._selection_popup_open = False

    @property
    def rects(self) -> tuple[Rect, ...]:
        """Only actual controls own input; transparent gaps and speech do not."""
        controls = tuple((lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
                         for key, (lo, hi) in self.control_rects.items() if key.startswith("page:"))
        profile = (self.profile_rect,) if self._selected is not None and self.profile_rect else ()
        return tuple(self.avatar_rects.values()) + controls + profile

    @property
    def keyboard_owned(self) -> bool:
        return (self._selected is not None and not self.app.overlay_manager.native_popup_active
                and not self._dragging())

    def _dragging(self) -> bool:
        """Both card and prompt drags temporarily own companion interaction."""
        prompt_drag = self.app.__dict__.get("prompt_drag")
        return self.app.action_cards.dragging or bool(prompt_drag is not None and prompt_drag.dragging)

    def hit_test(self, position: tuple[float, float] | None) -> bool:
        return bool(position is not None and any(x <= position[0] < x + width and y <= position[1] < y + height
                    for x, y, width, height in self.rects))

    def begin_frame(self) -> None:
        """Withdraw stale input without resetting hover dwell on every draw."""
        self._previous_profile = self.profile_rect
        self.visible = False
        self.window_rect = self.profile_rect = self.hover_rect = self.speech_rect = None
        self.avatar_rects.clear()
        self.avatar_paint_rects.clear()
        self.profile_layout = {}
        self.speech_layout = {}
        self.control_rects.clear()
        self._pointer_hero = None
        for owner in (_OWNER, _PROFILE_OWNER, _SPEECH_OWNER):
            self.app.overlay_manager.invalidate_owner(owner)
        workspace = self.app.__dict__.get("card_workspace")
        if workspace is not None:
            targets = workspace.__dict__.get("_task_drop_targets", {})
            for key in tuple(targets):
                if key.startswith(_OWNER + ":"):
                    del targets[key]

    def suspend(self) -> None:
        self.begin_frame()
        self._selected = self._hovered = self._hover_candidate = self._dismissed = None
        self._previous_profile = None
        self._hover_since = self._hover_until = 0.0
        self._clear_fallback()

    def close(self) -> None:
        self.suspend()
        self._order = ()
        self._session_id = self._speech_id = ""
        self._task_id = ""
        self._speech_until = self._cast_until = 0.0
        self._card_task_id = self._card_execution = self._cast_title = ""
        self._cast_hero = self._active_key = None
        self._first_member = 0
        self._arrival_seen.clear()
        self._presented_speech = {}

    def _dismiss_profile(self) -> None:
        self._dismissed = self._selected or self._hovered
        self._selected = self._hovered = self._hover_candidate = None
        self._hover_until = 0.0
        self._profile_place_key, self._profile_place = (), None
        if self._selection is not None:
            self._selection.clear()
        self._selection_popup_open = False
        self._clear_fallback()

    def _update_hover(self, now: float, pointer_in_profile: bool) -> None:
        key = self._pointer_hero
        if self._dismissed is not None:
            if key != self._dismissed and not pointer_in_profile:
                self._dismissed = None
            else:
                return
        if key is not None:
            if key != self._hover_candidate:
                self._hover_candidate, self._hover_since = key, now
            if now - self._hover_since >= .32:
                self._hovered = key
            self._hover_until = now + .18
        elif pointer_in_profile and self._hovered is not None:
            self._hover_until = now + .18
        elif now >= self._hover_until:
            self._hovered = self._hover_candidate = None

    def _observe_card(self, snapshot: dict, now: float) -> None:
        """Only execution evidence produces a cast; prepared steps stay quiet."""
        card = snapshot.get("card") or {}
        task_id = str(snapshot.get("id", ""))
        execution = str(card.get("execution_key", ""))
        status = str(card.get("status", ""))
        if execution and execution != self._card_execution and status in {"running", "completed", "review"}:
            self._card_execution = execution
            # A restored finished task must not celebrate again on first draw.
            if status == "running" or task_id == self._card_task_id:
                self._cast_until = now + .85
                self._cast_hero = str(card.get("role_id", "")), str(card.get("state_id", ""))
                self._cast_title = str(card.get("title", ""))
        self._card_task_id = task_id

    def _observe_speech(self, speech: dict, now: float, wall_now: float, *, enabled: bool) -> None:
        """Consume muted or historical cues without replaying them on reveal."""
        identifier = str(speech.get("id", ""))
        if identifier and identifier != self._speech_id:
            self._speech_id = identifier
            lifetime = min(16.0, max(6.0, len(speech_excerpt(str(speech.get("text", "")))) / 8.0))
            age = max(0.0, wall_now - max(float(speech.get("created_at", 0)), float(speech.get("available_at", 0) or 0)))
            remaining = max(0.0, lifetime - age)
            self._speech_until = now + remaining if enabled and remaining else 0.0
        if not enabled:
            self._speech_until = 0.0

    def _select_speech(self, snapshot: dict, fallback: dict, wall_now: float) -> dict:
        """Select one due entrance event, then fall back to current status."""
        queue = snapshot.get("speech_queue") or ()
        recent_fallback = (fallback and wall_now - float(fallback.get("created_at", 0) or 0) < 16
                           and str(fallback.get("id", "")) not in self._arrival_seen)
        urgent = str(fallback.get("kind", "")) in {"error", "blocked", "question", "feedback", "handoff", "needs_attention"}
        if recent_fallback and str(fallback.get("id", "")) != self._speech_id:
            previous = self._presented_speech
            same_speaker = previous.get("state_id") == fallback.get("state_id") and bool(previous.get("state_id"))
            if same_speaker and time.monotonic() < self._speech_until:
                self._arrival_seen.add(self._speech_id)
                combined = str(previous.get("text", "")) + " " + str(fallback.get("text", ""))
                return dict(fallback, text=combined) if len(combined) < 160 else fallback
            if urgent:
                self._arrival_seen.add(self._speech_id)
                return fallback
        if self._speech_id and time.monotonic() < self._speech_until:
            if self._speech_id == str(fallback.get("id", "")):
                return self._presented_speech if self._presented_speech.get("id") == self._speech_id else fallback
            for event in queue:
                if str(event.get("id", "")) == self._speech_id:
                    return event
        if self._speech_id:
            self._arrival_seen.add(self._speech_id)
        for event in queue:
            identifier = str(event.get("id", ""))
            if (not identifier or identifier in self._arrival_seen
                    or float(event.get("available_at", 0.0) or 0.0) > wall_now):
                continue
            start = max(float(event.get("available_at", 0) or 0), float(event.get("created_at", 0) or 0))
            if wall_now - start > 16:
                self._arrival_seen.add(identifier)
                continue
            return event
        current_id = str(fallback.get("id", ""))
        if current_id and str(fallback.get("kind", "")) == "joined":
            if current_id in self._arrival_seen:
                return {}
            if float(fallback.get("available_at", 0.0) or 0.0) > wall_now:
                return {}
        return fallback

    def _profile_input(self, pointer_in_profile: bool) -> None:
        if self._selected is None or self.app.overlay_manager.native_popup_active or self._dragging():
            return
        if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
            self._dismiss_profile()
        elif imgui.is_mouse_clicked(imgui.MouseButton.LEFT) and not pointer_in_profile and self._pointer_hero is None:
            self._dismiss_profile()

    def escape(self) -> bool:
        """Host keyboard routing may close a pinned card outside ImGui hover."""
        if self._selected is None or self.app.overlay_manager.native_popup_active or self._dragging():
            return False
        self._dismiss_profile()
        return True

    def pointer_press(self, position: tuple[float, float] | None) -> None:
        """Observe outside presses without consuming Blender's viewport gesture."""
        if (position is not None and self._selected is not None
                and not self.app.overlay_manager.native_popup_active and not self._dragging()
                and not self.hit_test(position)):
            self._dismiss_profile()

    @contextmanager
    def _window(self, name: str, rect: Rect, owner: str, *, scroll: bool = False,
                input_enabled: bool = True, paint_rect: Rect | None = None) -> Iterator[bool]:
        x, y, width, height = rect
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0)
        imgui.push_style_var(imgui.StyleVar.WINDOW_MIN_SIZE, (1, 1))
        flags = _FLAGS
        if not scroll:
            flags |= imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
        if not input_enabled:
            # A resumed bubble must not steal the avatar's active ID between
            # mouse press and release, cancelling the intended pin click.
            flags |= imgui.WindowFlags.NO_INPUTS | imgui.WindowFlags.NO_FOCUS_ON_APPEARING
        try:
            with self.app.overlay_manager.owner(owner):
                shown, _ = imgui.begin(name, False, flags)
                try:
                    if input_enabled:
                        self.app.overlay_manager.register_current_window(level=OverlayLevel.PINNED, owner=owner)
                    dl = imgui.get_window_draw_list()
                    if paint_rect is not None:
                        # ImGui hit testing continues to use the small control
                        # window. Only drawing receives space for outer glows.
                        dl.push_clip_rect(paint_rect[:2], (paint_rect[0] + paint_rect[2],
                                                          paint_rect[1] + paint_rect[3]), False)
                    try:
                        yield shown
                    finally:
                        if paint_rect is not None:
                            dl.pop_clip_rect()
                finally:
                    imgui.end()
        finally:
            imgui.pop_style_var(3)

    def _record(self, key: str) -> None:
        self.control_rects[key] = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())

    def _mention(self, key: HeroKey) -> None:
        session_id = self._session_id

        def mention(_context: Context) -> None:
            if self.app.agent_panel._session_id == session_id:
                self.app.agent_panel.mention_companion(*key)
        self.app.schedule_action(mention)
        self._dismiss_profile()

    def _cards(self) -> None:
        def reveal(_context: Context) -> None:
            context_ui = self.app.action_cards._context_ui
            if context_ui is not None:
                context_ui.tab, context_ui.collapsed = "deck", False
                context_ui._choosing_deck = False
            else:
                self.app.card_workspace.open_library()
        self.app.schedule_action(reveal)
        self._dismiss_profile()

    def _portrait(self, hero: dict, key: HeroKey, rect: Rect, unit: float,
                  snapshot: dict, speaking: bool, now: float, visuals: dict) -> None:
        x, y, size, _ = rect
        lo, hi = (x, y), (x + size, y + size)
        imgui.set_cursor_screen_pos(lo)
        clicked = CustomWidgets.invisible_button("##SquadHero:" + ":".join(key), (size, size))
        hovered = mouse_hovering_rect(lo, hi)
        tone, active = hero_status_visual(str(hero.get("display_status") or hero.get("status", "")), speaking)
        if not speaking and "display_tone" in hero:
            tone, active = str(hero["display_tone"]), bool(hero.get("display_active"))
        target = self.app.action_cards.__dict__.get("_task_target")
        dropping = bool(self.app.action_cards.dragging and target
                        and target.get("executor_hero_id") == key[0]
                        and target.get("executor_state_id") == key[1])
        color = visuals["accent"] if dropping else visuals[tone]
        dl = imgui.get_window_draw_list()
        center, radius = (x + size * .5, y + size * .5), size * .5
        dl.add_circle_filled(center, radius, imgui.get_color_u32(visuals["outer"]))
        dl.add_circle(center, radius - unit, imgui.get_color_u32(color), 0,
                      (2.2 if dropping or key == self._selected else 1.2) * unit)
        if active and not effects_policy.reduced_motion():
            pulse = .10 + .07 * math.sin(effects_policy.animation_time(now) * 4.0)
            dl.add_circle(center, radius + 3 * unit, imgui.get_color_u32((*color[:3], pulse)), 0, 2 * unit)
        inset = 4 * unit
        texture = speaker_texture(str(hero.get("avatar", "")))
        if texture:
            dl.add_image_rounded(texture, (x + inset, y + inset), (x + size - inset, y + size - inset),
                                 (0, 0), (1, 1), 0xFFFFFFFF, radius - inset)
        else:
            scene_label(dl, lo, hi, str(hero.get("name", "?"))[:1], unit=unit, size=20,
                        color=visuals["text"], align=(.5, .5))
        dot = (x + size - 5 * unit, y + size - 5 * unit)
        dl.add_circle_filled(dot, 5 * unit, imgui.get_color_u32(visuals["outer"]))
        dl.add_circle_filled(dot, 3 * unit, imgui.get_color_u32(color))
        if hovered:
            self._pointer_hero = key
        if clicked and not self._dragging():
            if self._selected == key:
                self._dismiss_profile()
            else:
                self._selected, self._hovered, self._dismissed = key, None, None
        if self.window_rect is not None:
            visible_top = max(y, self.window_rect[1])
            visible_bottom = min(y + size, self.window_rect[1] + self.window_rect[3])
            if visible_bottom > visible_top and (not self.app.overlay_manager.native_popup_active or self._selection_popup_open):
                clipped = (x, visible_top, size, visible_bottom - visible_top)
                self.avatar_rects[key] = clipped
                if not self.app.overlay_manager.native_popup_active:
                    self.app.card_workspace.register_task_drop_target(_OWNER + ":" + ":".join(key),
                        (x, visible_top), (x + size, visible_bottom), job_id=str(snapshot.get("job_id", "")),
                        step_id=str(snapshot.get("step_id", "")), executor_hero_id=key[0], executor_state_id=key[1])
        if key == self._cast_hero and now < self._cast_until:
            # A finite card glint stays local to its executor and never obscures chat.
            offset = 0 if effects_policy.reduced_motion() else 5 * unit * (self._cast_until - now)
            a = (x + size - 12 * unit, y + size * .4 - offset)
            b = (a[0] + 14 * unit, a[1] + 18 * unit)
            draw_smooth_rect_filled(dl, a, b, imgui.get_color_u32(visuals["accent"]), 3 * unit, target="surfaces")
            dl.add_line((a[0] + 4 * unit, a[1] + 6 * unit), (b[0] - 4 * unit, a[1] + 6 * unit),
                        imgui.get_color_u32(visuals["outer"]), unit)

    def _navigate(self, key: HeroKey, action: str, message_id: str = "") -> None:
        session_id = self._session_id
        def navigate(_context: Context) -> None:
            panel = self.app.agent_panel
            if panel._session_id != session_id:
                return
            conversation = panel._squad_conversation
            if action == "records":
                conversation.reveal_record(*key, message_id)
            else:
                conversation.open_profile(*key)
        self.app.schedule_action(navigate)
        self._dismiss_profile()

    def _clear_fallback(self) -> None:
        if not self._fallback_key:
            return
        self._fallback_key = ()
        session_id = self._session_id
        def clear(_context: Context) -> None:
            panel = self.app.agent_panel
            if panel._session_id == session_id:
                panel._squad_conversation.request_rail_fallback("", "", "")
        self.app.schedule_action(clear)

    def _fallback(self, key: HeroKey, reason: str, *, reveal: bool = False) -> None:
        """``reveal`` is for details the user asked for, never for speech."""
        identity = self._session_id, self._task_id, key, reason
        if identity == self._fallback_key:
            return
        self._fallback_key = identity
        session_id = self._session_id
        task_id = self._task_id
        def request(_context: Context) -> None:
            panel = self.app.agent_panel
            if panel._session_id == session_id and self._task_id == task_id:
                panel._squad_conversation.request_rail_fallback(*key, reason, reveal=reveal)
        self.app.schedule_action(request)

    def _body_font(self) -> imgui.Font:
        manager = self.app.__dict__.get("font_manager")
        return (manager.medium_font if manager is not None else None) or imgui.get_font()

    def _name_font(self) -> imgui.Font:
        manager = self.app.__dict__.get("font_manager")
        return (manager.bold_font if manager is not None else None) or self._body_font()

    def _readable_palette(self, visuals: dict) -> dict:
        """Resolve readable text and badge colors once per strong theme identity."""
        theme = get_theme()
        if theme is not self._palette_theme:
            palette = chat_visuals()
            statuses = {}
            for tone in ("accent", "activity", "success", "warning", "danger", "muted", "border"):
                color = visuals.get(tone, visuals["muted"])
                fill = tuple(palette["bubble"][i] * .86 + color[i] * .14 for i in range(3)) + (1.0,)
                statuses[tone] = (readable_chat_color(color, fill, palette["text"]), fill)
            self._palette = dict(palette,
                body=readable_chat_color(palette["body"], palette["bubble"], palette["text"]),
                muted=readable_chat_color(palette["muted"], palette["bubble"], palette["text"]),
                statuses=statuses)
            self._palette_theme = theme
        return self._palette

    def _measure(self, text: str, width: float, raw_size: float, *, lines: int,
                 leading: float = 1.5, font: imgui.Font | None = None) -> RailText:
        font = font or self._body_font()
        imgui.push_font(font, raw_size)
        try:
            size = imgui.get_font_size()
            key = text, width, font, size, lines, leading
            cached = self._text_cache.get(key)
            if cached is None:
                cached = measured_lines(text, width, size, lambda value:imgui.calc_text_size(value)[0],
                                        max_lines=lines, leading=leading)
                if len(self._text_cache) >= 128:
                    self._text_cache.clear()
                self._text_cache[key] = cached
            return cached
        finally:
            imgui.pop_font()

    def _paint_text(self, layout: RailText, origin: tuple[float, float], color: tuple,
                    runs: list[SelectionRun] | None = None, texts: list[str] | None = None,
                    selection_origin: tuple[float, float] = (0, 0), *, font: imgui.Font | None = None) -> None:
        dl, font = imgui.get_window_draw_list(), font or self._body_font()
        packed = imgui.get_color_u32(color)
        for index, line in enumerate(layout.lines):
            y = origin[1] + index * layout.line_height
            dl.add_text(font, layout.size, (origin[0], y), packed, line)
            if runs is not None and texts is not None:
                offset = sum(len(value) for value in texts)
                texts.append(line + "\n")
                runs.append(SelectionRun(offset, offset + len(line), origin[0] - selection_origin[0],
                                         y - selection_origin[1], layout.line_height, layout.advances[index]))

    def _surface(self, rect: Rect, visuals: dict, palette: dict, unit: float) -> None:
        x, y, width, height = rect
        dl = imgui.get_window_draw_list()
        draw_smooth_rect_filled(dl, (x, y), (x + width, y + height),
                               imgui.get_color_u32(visuals["border"]), 14 * unit, target="surfaces")
        draw_smooth_rect_filled(dl, (x + unit, y + unit), (x + width - unit, y + height - unit),
                               imgui.get_color_u32(palette["bubble"]), 13 * unit, target="surfaces")

    def _profile(self, hero: dict, key: HeroKey, bounds: Rect, unit: float, visuals: dict,
                 *, pinned: bool = True) -> None:
        anchor = self.avatar_rects.get(key)
        if anchor is None:
            return
        source = profile_sections(hero, _T)
        label = str(hero.get("display_label") or task_status.RESULT_UNCONFIRMED)
        name_font = self._name_font()
        chosen = None
        for design_width, compact in ((344, False), (320, False), (280, True), (240, True)):
            width = design_width * unit
            if width > bounds[2] - 12 * unit:
                continue
            text_width = width - 32 * unit
            title = self._measure(str(hero.get("title", "")), text_width - (28 * unit if pinned else 0),
                                  13 * unit, lines=1, leading=1.3)
            name = self._measure(str(hero.get("name", "")), text_width - (28 * unit if pinned else 0),
                                 21 * unit, lines=2, leading=1.2, font=name_font)
            status = self._measure(task_state_text(label), text_width - 14 * unit, 13 * unit, lines=2, leading=1.35)
            y = 16 * unit + title.height + 4 * unit + name.height + 7 * unit + status.height + 16 * unit
            sections = []
            use_source = source if not compact else (source[:1] + source[-1:] if len(source) > 1 else source)
            for heading, body in use_source:
                category = self._measure(heading, text_width - 21 * unit, 12.5 * unit, lines=1, leading=1.4)
                content = self._measure(body, text_width, 15.5 * unit, lines=1 if compact else 2, leading=1.48)
                icon = ("commentary" if heading == _T("Progress") else
                        "components" if heading == _T("This round's result") else "tasks")
                sections.append(dict(label=heading, text=body, category=category, content=content, y=y, icon=icon))
                y += category.height + 4 * unit + content.height + 14 * unit
            footer = (92 if pinned else 35) * unit
            height = y + footer
            if height > bounds[3] - 12 * unit:
                continue
            place_key = key, bounds, width, height
            old = self._profile_place if place_key == self._profile_place_key else None
            rect = old if old and not any(rect_overlap(old, obstacle, 3 * unit) for obstacle in self._obstacles) else (
                beside_avatar(anchor, bounds, width, height, unit, self._obstacles))
            if rect is not None and rect[2] >= width and rect[3] >= height:
                chosen = rect, title, name, status, sections, compact, footer
                self._profile_place_key, self._profile_place = place_key, rect
                break
        if chosen is None:
            self._fallback(key, "Open the task record for this hero", reveal=True)
            return
        rect, title, name, status, sections, compact, footer = chosen
        self._clear_fallback()
        self.profile_rect = rect
        if not pinned:
            self.hover_rect = rect
        self.profile_layout = dict(width=rect[2], height=rect[3], unit=unit, body_size=15.5 * unit,
                                   category_size=12.5 * unit, name_size=21 * unit, compact=compact, sections=[])
        self.profile_layout["actual_body_size"] = sections[0]["content"].size
        palette = self._readable_palette(visuals)
        text_color, muted = palette["body"], palette["muted"]
        tone = str(hero.get("display_tone") or "muted")
        status_color, status_fill = palette["statuses"].get(tone, palette["statuses"]["muted"])
        with self._window("##GenesisSquadProfile", rect, _PROFILE_OWNER, input_enabled=pinned) as shown:
            if not shown:
                return
            self._surface(rect, visuals, palette, unit)
            x, y, width, height = rect
            self._paint_text(title, (x + 16 * unit, y + 16 * unit), muted)
            name_y = y + 20 * unit + title.height
            self._paint_text(name, (x + 16 * unit, name_y), palette["text"], font=name_font)
            status_y = name_y + name.height + 7 * unit
            dl = imgui.get_window_draw_list()
            draw_smooth_rect_filled(dl, (x + 16 * unit, status_y - 3 * unit),
                (x + 30 * unit + min(status.width, width - 46 * unit), status_y + status.height + 3 * unit),
                imgui.get_color_u32(status_fill), 5 * unit, target="surfaces")
            self._paint_text(status, (x + 23 * unit, status_y), status_color)
            divider_y = status_y + status.height + 11 * unit
            dl.add_line((x + 16 * unit, divider_y), (x + width - 16 * unit, divider_y),
                        imgui.get_color_u32(palette["border"]), unit)
            if pinned:
                imgui.set_cursor_screen_pos((x + width - 40 * unit, y + 12 * unit))
                if draw_header_close_button("##SquadProfileClose", 26 * unit):
                    self._dismiss_profile()
                self._record("close")
            runs, texts = [], []
            selection_origin = (x + 16 * unit, y + sections[0]["y"])
            for section in sections:
                sy = y + section["y"]
                draw_control_glyph(dl, section["icon"], (x + 16 * unit, sy),
                    (x + 31 * unit, sy + section["category"].height), muted, icon_size=15 * unit)
                self._paint_text(section["category"], (x + 37 * unit, sy), muted, runs, texts, selection_origin)
                content_y = sy + section["category"].height + 4 * unit
                self._paint_text(section["content"], (x + 16 * unit, content_y), text_color, runs, texts, selection_origin)
                self.profile_layout["sections"].append(dict(label=section["label"], text=section["text"],
                    lines=section["content"].lines, widths=section["content"].widths,
                    rect=(x + 16 * unit, content_y, width - 32 * unit, section["content"].height),
                    truncated=section["content"].truncated))
            if pinned:
                if self._selection is None:
                    self._selection = TextSelectionController()
                document = SelectionDocument("".join(texts), tuple(runs))
                text_height = y + height - footer - selection_origin[1]
                selection_key = (self._session_id, key)
                self._selection.interact(selection_key, document, selection_origin, width - 32 * unit, text_height)
                self._selection.paint(selection_key, document, selection_origin)
                self._selection.finish_frame()
                self._selection_popup_open = imgui.is_popup_open(self._selection._popup)
                row_y = y + height - 82 * unit
                imgui.set_cursor_screen_pos((x + 16 * unit, row_y))
                action_width = (width - 48 * unit) / 3
                imgui.push_font(self._body_font(), 13 * unit)
                try:
                    for index, (action, title_text) in enumerate((("mention", "Talk to hero"), ("cards", "Give a card"), ("records", "View record"))):
                        if index:
                            imgui.same_line(spacing=8 * unit)
                        if scene_button("##Squad" + action, _T(title_text), size=(action_width, 34 * unit), unit=unit):
                            if action == "mention":
                                self._mention(key)
                            elif action == "cards":
                                self._cards()
                            else:
                                self._navigate(key, "records", str(hero.get("record_message_id") or ""))
                        self._record(action)
                    imgui.set_cursor_screen_pos((x + 16 * unit, y + height - 40 * unit))
                    if scene_button("##SquadDossier", _T("Hero profile"), size=(width - 32 * unit, 27 * unit), unit=unit):
                        self._navigate(key, "profile")
                    self._record("profile")
                finally:
                    imgui.pop_font()
            else:
                hint = self._measure(_T("Click for conversation, cards and records"), width - 32 * unit,
                                     12 * unit, lines=1, leading=1.4)
                self._paint_text(hint, (x + 16 * unit, y + height - 30 * unit), muted)

    def _speech(self, hero: dict, speech: dict, anchor: Rect, bounds: Rect, unit: float, visuals: dict) -> None:
        original = str(speech.get("text", "")).strip()
        text = speech_excerpt(original)
        if not text:
            return
        maximum = 304 * unit
        natural = self._measure(text, maximum - 32 * unit, 15.5 * unit, lines=4, leading=1.5)
        width = max(180 * unit, min(maximum, natural.width + 32 * unit))
        heading = str(hero.get("name", ""))
        recipient = str(speech.get("recipient_name") or "").strip()
        if recipient:
            heading += " · " + _T("To {name}").format(name=recipient)
        chosen = None
        for candidate_width, line_count in ((width, 4), (280 * unit, 3), (240 * unit, 2)):
            if candidate_width > bounds[2] - 24 * unit:
                continue
            content = self._measure(text, candidate_width - 32 * unit, 15.5 * unit, lines=line_count, leading=1.5)
            title = self._measure(heading, candidate_width - 32 * unit, 14 * unit, lines=1, leading=1.35)
            overflow = content.truncated or text != " ".join(original.split())
            height = 27 * unit + title.height + content.height + (23 * unit if overflow else 7 * unit)
            margin = 9 * unit + 2
            rect = beside_avatar(anchor, bounds, candidate_width, height, unit, self._obstacles, paint_margin=margin)
            if rect is not None and rect[2] >= candidate_width and rect[3] >= height:
                chosen = rect, title, content, overflow, margin
                break
        if chosen is None:
            self._fallback((str(hero.get("role_id", "")), str(hero.get("state_id", ""))), "Read this hero's message in the conversation")
            return
        rect, title, content, overflow, margin = chosen
        self._clear_fallback()
        self.speech_rect = rect
        self.speech_layout = dict(width=rect[2], height=rect[3], unit=unit, body_size=15.5 * unit,
                                  category_size=14 * unit, lines=content.lines, widths=content.widths,
                                  truncated=overflow, text=original)
        self.speech_layout["actual_body_size"] = content.size
        palette = self._readable_palette(visuals)
        text_color, label_color = palette["body"], palette["muted"]
        with self._window("##GenesisSquadSpeech", rect, _SPEECH_OWNER, input_enabled=False,
                          paint_rect=expanded_paint_rect(rect, margin)) as shown:
            if not shown:
                return
            x, y, width, height = rect
            dl = imgui.get_window_draw_list()
            draw_chat_bubble(dl, (x, y), (x + width, y + height), tail=False)
            # Same fill as the conversation, with a short tail facing the hero.
            edge, direction = (x, -1) if x >= anchor[0] + anchor[2] else (x + width, 1)
            tail_y = min(y + height - 18 * unit, max(y + 18 * unit, anchor[1] + anchor[3] * .5))
            fill = imgui.get_color_u32(palette["bubble"])
            dl.add_triangle_filled((edge - direction * 2 * unit, tail_y - 6 * unit),
                                   (edge + direction * 8 * unit, tail_y),
                                   (edge - direction * 2 * unit, tail_y + 7 * unit), fill)
            self._paint_text(title, (x + 16 * unit, y + 12 * unit), label_color)
            self._paint_text(content, (x + 16 * unit, y + 19 * unit + title.height), text_color)
            self.speech_layout["body_rect"] = (x + 16 * unit, y + 19 * unit + title.height,
                                                width - 32 * unit, content.height)
            if overflow:
                hint = self._measure(_T("Full message in conversation"), width - 32 * unit, 12 * unit, lines=1, leading=1.3)
                self._paint_text(hint, (x + 16 * unit, y + height - 22 * unit), label_color)

    def draw(self) -> None:
        app = self.app
        # Simple keeps heroes inside the conversation; no portraits beside it.
        if (app.scene_mode or app.active_panel != AIStudioPanelType.AI_AGENT or app.welcome_hub.visible
                or effects_policy.assistant_presence() == "QUIET" or app.is_closed() or app.should_exit()):
            self.suspend()
            return
        snapshot = app.agent_panel.squad_snapshot()
        heroes = tuple(snapshot.get("heroes", ()))
        session_id = str(snapshot.get("session_id", ""))
        if session_id != self._session_id:
            self.close()
            self._session_id = session_id
        self._task_id = str(snapshot.get("id", ""))
        self._order = stable_hero_order(self._order, heroes)
        unit = ui_unit(app.screen_scale)
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale, area_origin=True)
        bounds = safe.x_min, safe.y_min, safe.width, safe.height
        header_layout = app.__dict__.get("_os_header_layout")
        space_map = app.__dict__.get("space_map")
        if header_layout is not None:
            # An extreme-narrow row has no spaces slot. The activity entry
            # then takes this leading column, just below the row.
            top_control = header_layout.get("spaces") or narrow_activity_rect(header_layout, get_scene_content_rect(app))
        else:
            top_control = space_map.entry_rect if space_map is not None else None
        rect = squad_rail_rect(app.studio_shell.win_rect, bounds, len(self._order), unit, top_control)
        if rect is None:
            self.suspend()
            return
        self.window_rect, self.visible = rect, True
        by_key = {(str(hero.get("role_id", "")), str(hero.get("state_id", ""))): hero for hero in heroes}
        theme = get_theme()
        if theme is not self._metric_theme:
            self._metric_theme = theme
            self._text_cache.clear()
        visuals = surface_visuals(theme)
        now = time.monotonic()
        speech = self._select_speech(snapshot, snapshot.get("speech") or {}, time.time())
        preferences = get_pref()
        dragging = self._dragging()
        narration_enabled = (preferences.activity_narration_mode != "OFF"
                             and preferences.activity_narration_frequency != "OFF"
                             and not dragging)
        self._observe_speech(speech, now, time.time(), enabled=narration_enabled)
        self._presented_speech = speech
        self._observe_card(snapshot, now)
        speaking_key = next((key for key in self._order if key[1] == speech.get("state_id") and key[1]), None)
        speaking = now < self._speech_until
        self._active_key = (speaking_key if speaking else None) or next(
            (key for key in self._order if by_key[key].get("display_active")),
            None,
        )
        # Finished/waiting heroes must not pulse merely because they are first.
        self._obstacles = (app.studio_shell.win_rect,) + tuple(
            r for r in (app.history_panel.window_rect, app.sidebar_panel.win_rect) if r and r[2] > 0 and r[3] > 0
        ) + squad_scene_obstacles(app.__dict__.get("_scene_asset_handle_rect"),
                                  app.__dict__.get("_tool_bar_window_rect"))
        self._obstacles += app.overlay_manager.placement_obstacles(exclude_owners=(_OWNER, _PROFILE_OWNER, _SPEECH_OWNER))
        x, y, width, height = rect
        size, pitch = 52 * unit, 68 * unit
        capacity = max(1, int(height // pitch))
        overflow = len(self._order) > capacity
        page_controls = overflow and height >= 96 * unit
        if page_controls:
            capacity = max(1, int((height - 28 * unit) // pitch))
        self._first_member = min(self._first_member, max(0, len(self._order) - capacity))
        mouse = tuple(imgui.get_mouse_pos())
        old_profile = self._previous_profile
        pointer_in_profile = bool(old_profile and old_profile[0] <= mouse[0] < old_profile[0] + old_profile[2]
                                  and old_profile[1] <= mouse[1] < old_profile[1] + old_profile[3])
        for index, key in enumerate(self._order[self._first_member:self._first_member + capacity]):
            avatar = x + 8 * unit, y + 8 * unit + index * pitch, size, size
            # Separate windows leave the space between portraits available to Blender.
            portrait_paint = expanded_paint_rect(avatar, 4 * unit + 2.0)
            if any(rect_overlap(portrait_paint, obstacle) for obstacle in self._obstacles):
                continue
            with self._window("##GenesisSquadHero:" + ":".join(key), avatar, _OWNER,
                              paint_rect=portrait_paint) as shown:
                if shown:
                    self._portrait(by_key[key], key, avatar, unit, snapshot,
                                   speaking and key == speaking_key, now, visuals)
                    if key in self.avatar_rects:
                        self.avatar_paint_rects[key] = portrait_paint
        if overflow and self._pointer_hero is not None and not app.overlay_manager.native_popup_active:
            wheel = imgui.get_io().mouse_wheel
            if wheel:
                self._first_member = min(max(0, self._first_member - (1 if wheel > 0 else -1)),
                                         len(self._order) - capacity)
        if page_controls and self.avatar_rects and not app.overlay_manager.native_popup_active:
            for offset, icon, delta in ((0, "material_symbols/expand_less", -capacity),
                                        (1, "material_symbols/expand_more", capacity)):
                button_rect = (x + 8 * unit + offset * 28 * unit, y + height - 24 * unit, 24 * unit, 22 * unit)
                if any(rect_overlap(button_rect, obstacle) for obstacle in self._obstacles):
                    continue
                with self._window("##SquadPage" + str(offset), button_rect, _OWNER) as shown:
                    if shown:
                        imgui.set_cursor_screen_pos(button_rect[:2])
                        if scene_button("##Page", icon=icon, size=button_rect[2:], unit=unit):
                            self._first_member = min(max(0, self._first_member + delta), len(self._order) - capacity)
                        self._record("page:" + str(offset))
        self._obstacles += self.rects + tuple(self.avatar_paint_rects.values())
        if top_control is not None:
            top = max(bounds[1], top_control[1] + top_control[3] + 24 * unit)
            bounds = bounds[0], top, bounds[2], max(0.0, bounds[1] + bounds[3] - top)
        if app.overlay_manager.native_popup_active and not self._selection_popup_open:
            self._hovered = self._hover_candidate = None
            return
        if dragging:
            self._hovered = self._hover_candidate = None
            return
        if self._selected is not None and self._selected not in self.avatar_rects:
            self._dismiss_profile()
        self._profile_input(pointer_in_profile)
        self._update_hover(now, pointer_in_profile)
        if self._selected in by_key:
            self._profile(by_key[self._selected], self._selected, bounds, unit, visuals)
        elif self._hovered in by_key and self._hovered in self.avatar_rects:
            self._profile(by_key[self._hovered], self._hovered, bounds, unit, visuals, pinned=False)
        if self.profile_rect is None and speaking and speaking_key in self.avatar_rects:
            self._speech(by_key[speaking_key], speech, self.avatar_rects[speaking_key], bounds, unit, visuals)
