"""Transient live commentary: solid black speech bubbles and the chat heading face.

ActivityIsland owns polling/lifetime. This window never reserves scene space,
changes selection, submits work, or draws above a native popup.
"""
from __future__ import annotations

from math import cos, isfinite, pi, sin
from collections import OrderedDict
import time
from typing import TYPE_CHECKING

from slimgui import imgui

from ..agent.runtime.narration import NarrationController, NarrationCue, NarrationPreferences, celebration_for_status
from ..agent.runtime.training_narration import TrainingNarrationEvent, TrainingNarrationRhythm
from ..agent.runtime.companion_narration import CompanionNarrationEvent
from ..agent.runtime.character_voice_profiles import resolve_profile
from ..agent.ui.game_chat_style import chat_body_font
from ..agent.ui.speaker_avatar import speaker_texture
from ..agent.roles import active_locale
from ..gui.live_commentary_layout import Rect, bubble_position, fits, overlaps, training_bubble_widths, wrap_lines
from ..gui.overlay_manager import OverlayLevel
from ..gui.paint import draw_smooth_rect_filled
from ..gui.scene_surfaces import scene_label
from ..gui.task_status_text import task_state_text
from .. import task_status
from ..gui.tooltip import draw_text_tooltip
from ..gui.widgets import mouse_hovering_rect
from ..gui.window_bounds import ViewportSafeRect, get_scene_content_rect, get_viewport_safe_rect
from ...i18n import _T
from ...utils import get_pref, mark_preferences_changed
from .character_speech_player import CharacterSpeechPlayer
from .commentary_voice import CommentaryVoice

if TYPE_CHECKING:
    from ..gui.app.themes.base import Theme


_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
          | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_COLLAPSE
          | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_BACKGROUND
          | imgui.WindowFlags.NO_SCROLLBAR)
_WHITE = (1.0, 1.0, 1.0, 1.0)
_BLACK = (0.0, 0.0, 0.0, 1.0)
# Stages that are task states read as everywhere else (task_status); the opening and observing cues are the bubble's own.
_PHASES = {"goal": "Starting", "understand": "Observing", "inspect": "Observing",
           "plan": task_status.PLANNING, "execute": task_status.WORKING, "verify": task_status.REVIEWING,
           "confirm": task_status.WAITING_FOR_YOU, "complete": task_status.COMPLETED,
           "attention": task_status.NEEDS_ATTENTION}


def _remember_narration_position(value: tuple[float, float]) -> None:
    get_pref().activity_narration_position = value
    mark_preferences_changed()


class LiveCommentary:
    def __init__(self, app, island):
        self.app, self.island = app, island
        self.controller = NarrationController()
        self.rect = self.entry_rect = None
        self.controls = {}
        self.debug = {}
        self._records = {}
        self._result_records = OrderedDict()
        self._seen_cue = None
        self._layout_cue = None
        self._position = None
        self._text_key = self._font = None
        self._lines = ()
        self._cut = False
        self._hovering = False
        self._drag_start = None
        self._clock = 0.0
        self._arrived = 0.0
        self._celebration_end = 0.0
        self._celebration_style = "none"
        self._celebrated = set()
        self._celebration_count = 0
        self._closed = False
        self._training_quiet = False
        self._training_layout_variant = None
        self._training_layout_hold = False
        self._training_rhythm: TrainingNarrationRhythm | None = None
        self._training_spoken_cue_id = ""
        self._training_speech_started_at = 0.0
        self._companion_inline: tuple[int, str, tuple[float, float, float, float]] | None = None
        self.speech = CharacterSpeechPlayer()
        self.voice = CommentaryVoice(self.speech, preview_visible=self._preview_visible,
                                    media_playing=self._media_playing, profile_resolver=resolve_profile)

    def close(self):
        self._closed = True
        self.voice.close()
        self.controller.reset()
        self.rect = self.entry_rect = None
        self._records.clear()
        self._result_records.clear()
        self.controls.clear()
        self.debug.clear()
        self._celebrated.clear()
        self._font = self._text_key = self._seen_cue = None
        self._training_rhythm = None
        self._training_spoken_cue_id = ""
        self._training_speech_started_at = 0.0
        overlays = getattr(self.app, "overlay_manager", None)
        if overlays is not None:
            overlays.invalidate_owner("scene:commentary")
            overlays.invalidate_owner("scene:commentary:entry")

    @staticmethod
    def _narration_preferences() -> NarrationPreferences:
        pref = get_pref()
        return NarrationPreferences(mode=pref.activity_narration_mode,
            frequency=pref.activity_narration_frequency, celebration=pref.activity_celebration,
            tone=pref.activity_narration_tone, completion_duration=pref.activity_narration_completion_duration)

    def offer_training(self, event: TrainingNarrationEvent) -> bool:
        if self._closed:
            return False
        previous = self.controller.current
        accepted = self.controller.offer_training(event, self._narration_preferences(), now=time.monotonic())
        if (self._training_rhythm is not None and
                (self._training_rhythm.owner_id, self._training_rhythm.step_id) != (event.owner_id, event.step_id)):
            self._training_rhythm = None
        if previous is not None and self.controller.current is None:
            self.voice.stop()
            self.rect = None
        self.app._tag_host_redraw()
        return accepted

    def offer_companion(self, event: CompanionNarrationEvent) -> bool:
        if self._closed:
            return False
        accepted = self.controller.offer_companion(event, self._narration_preferences())
        self.app._tag_host_redraw()
        return accepted

    def companion_line(self, task_id: str) -> NarrationCue | None:
        cue = self.controller.current
        if (cue is None or cue.source != "companion" or cue.task_key != "companion:" + task_id
                or self.controller.paused or self._training_input_busy()):
            return None
        return cue

    def present_companion_inline(self, task_id: str, rect: tuple[float, float, float, float]) -> None:
        self._companion_inline = (imgui.get_frame_count(), task_id, rect)

    def clear_training(self, owner_id: str) -> None:
        previous = self.controller.current
        self.controller.clear_training(owner_id)
        if self._training_rhythm is not None and self._training_rhythm.owner_id == owner_id:
            self._training_rhythm = None
            self._training_spoken_cue_id = ""
            self._training_speech_started_at = 0.0
        if previous is not None and self.controller.current is None:
            self.voice.stop()
            self.rect = None

    @staticmethod
    def _training_line_id(cue: NarrationCue) -> str:
        return repr((cue.task_key, cue.event_id, cue.created_at, cue.replayed))

    def training_narration_rhythm(self, owner_id: str, step_id: str,
                                  now: float) -> TrainingNarrationRhythm | None:
        """Read the last visible frame without polling or controlling audio."""
        rhythm, cue = self._training_rhythm, self.controller.current
        if (self._closed or rhythm is None or cue is None or cue.source != "training"
                or self.rect is None or self.controller.paused or self._training_quiet
                or not isfinite(now) or not 0.0 <= now - rhythm.observed_at <= .25
                or (rhythm.owner_id, rhythm.step_id) != (owner_id, step_id)
                or rhythm.cue_id != self._training_line_id(cue)):
            return None
        pref = get_pref()
        if pref.activity_narration_mode == "OFF" or pref.activity_narration_frequency == "OFF":
            return None
        return rhythm

    def _publish_training_rhythm(self, now: float) -> None:
        cue = self.controller.current
        if (self._closed or cue is None or cue.source != "training" or len(cue.event_id) != 3
                or self.rect is None or self.controller.paused or self._training_quiet):
            self._training_rhythm = None
            return
        text = self.debug.get("full_text", "")
        if not text:
            self._training_rhythm = None
            return
        line_id = self._training_line_id(cue)
        audio_id = cue.task_key + ":" + repr(cue.event_id)
        if cue.replayed:
            audio_id += ":replay:" + str(cue.created_at)
        speech = self.debug["speech"]
        matches = (speech.get("cue_id") == audio_id and speech.get("kind") == "speech"
                   and not speech.get("preview"))
        state = speech.get("state") if matches else ""
        phase, progress, duration = "caption", None, cue.reading_duration(text)
        started_at = self._arrived
        if matches and state in {"pending", "preparing"}:
            phase = "pending"
        elif matches and state in {"playing", "ducked"} and speech.get("effective_volume", 0.) > 0.:
            phase = "speaking"
            raw_duration = speech.get("duration", 0.)
            if isinstance(raw_duration, (int, float)) and isfinite(raw_duration) and raw_duration > 0.:
                duration = float(raw_duration)
            position = speech.get("position", 0.)
            position = float(position) if isinstance(position, (int, float)) and isfinite(position) else 0.
            if self._training_spoken_cue_id != line_id:
                self._training_spoken_cue_id = line_id
                self._training_speech_started_at = now - min(duration, max(0., position))
            started_at = self._training_speech_started_at
            raw_progress = speech.get("reveal_fraction")
            if not isinstance(raw_progress, (int, float)) or not isfinite(raw_progress):
                raw_progress = position / duration
            progress = min(1., max(0., float(raw_progress)))
        elif self._training_spoken_cue_id == line_id:
            phase, progress = "quiet", 1.
            started_at = self._training_speech_started_at
        self._training_rhythm = TrainingNarrationRhythm(
            cue_id=line_id, text=text[:600], phase=phase, progress=progress,
            duration=duration, started_at=started_at, observed_at=now,
            owner_id=cue.event_id[0], step_id=cue.event_id[1])

    def observe(self, records, now):
        if self._closed:
            return
        prefs = self._narration_preferences()
        # Keep the source name intact; cue.format resolves its frozen locale
        # variants at presentation time, including after a language switch.
        self._records = {r.key: r for r in records if r.kind == "agent"}
        for record in self._records.values():
            if record.terminal and record.result_ready:
                self._result_records[record.key] = record
                self._result_records.move_to_end(record.key)
        while len(self._result_records) > 32:
            self._result_records.popitem(last=False)
        session_id = getattr(getattr(self.app, "agent_panel", None), "_session_id", "")
        foreground = next((r.key for r in self._records.values() if r.target_id == session_id and not r.terminal), "")
        self.controller.update_many(tuple(self._records.values()), prefs, now=now,
                                    foreground_key=foreground, present=False)

    def _blocked(self):
        overlays = getattr(self.app, "overlay_manager", None)
        return bool((overlays is not None and overlays.native_popup_active)
            or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)
            or getattr(getattr(self.app, "space_map", None), "popup_rect", None)
            or getattr(getattr(self.app, "asset_drag", None), "payload", None) is not None
            or imgui.get_drag_drop_payload() is not None)

    def _publish(self, owner):
        overlays = getattr(self.app, "overlay_manager", None)
        if overlays is not None:
            overlays.register_current_window(level=OverlayLevel.FLOATING, owner=owner)

    def _obstacles(self) -> tuple[Rect, ...]:
        values = [getattr(self.app, name, None) for name in (
            "_tool_bar_window_rect", "_studio_mode_bar_rect")]
        for owner, name in (("space_map", "entry_rect"), ("forge", "rect"),
                            ("generation_drafts", "rect")):
            values.append(getattr(getattr(self.app, owner, None), name, None))
        values.append(self.island.window_rect)
        rail = self.app.__dict__.get("hero_squad_rail")
        if rail is not None and rail.visible:
            values.extend((rail.window_rect, rail.profile_rect, rail.speech_rect))
        values.extend(self._training_obstacles())
        return tuple(r for r in values if r and len(r) == 4 and r[2] > 0 and r[3] > 0)

    def _training_obstacles(self) -> tuple[Rect, ...]:
        center = self.app.__dict__.get("training_center")
        cue = self.controller.current
        if center is None or not (center.journey.running or cue is not None and cue.source == "training"):
            return ()
        journey = center.journey
        values = [journey.hud_rect, journey.control_rects.get("target")]
        values.extend(journey.anchors.get(key) for key in ("studio.regions.navigation", "generation.submit"))
        for name in ("user_status_bar", "role_command_bar"):
            owner = self.app.__dict__.get(name)
            if owner is not None:
                values.append(owner.window_rect)
        for lo, hi in self.app.__dict__.get("_os_header_control_rects", {}).values():
            values.append((lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]))
        return tuple(rect for rect in values if rect is not None)

    @staticmethod
    def _training_input_busy() -> bool:
        return bool(imgui.get_io().want_text_input or any(
            imgui.is_mouse_dragging(button) for button in (
                imgui.MouseButton.LEFT, imgui.MouseButton.RIGHT, imgui.MouseButton.MIDDLE)))

    @staticmethod
    def _begin(name, rect, alpha=1.0):
        x, y, w, h = rect
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((max(1, w), max(1, h)), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.ALPHA, alpha)
        return imgui.begin(name, False, _FLAGS)

    @staticmethod
    def _end():
        imgui.end()
        imgui.pop_style_var(2)

    def _button(self, key, lo, size, symbol):
        imgui.set_cursor_screen_pos(lo)
        clicked = imgui.invisible_button("##Commentary:" + key, size)
        hi = (lo[0] + size[0], lo[1] + size[1])
        self.controls[key] = (lo, hi)
        dl = imgui.get_window_draw_list()
        if imgui.is_item_hovered():
            draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((.18, .18, .18, 1)), 7, target="controls")
        x, y = (lo[0] + hi[0]) * .5, (lo[1] + hi[1]) * .5
        s, col = min(size) * .17, imgui.get_color_u32(_WHITE)
        stroke = max(1.0, min(size) * .045)
        if symbol == "close":
            dl.add_line((x-s, y-s), (x+s, y+s), col, stroke)
            dl.add_line((x-s, y+s), (x+s, y-s), col, stroke)
        elif symbol == "pause":
            for dx in (-s * .6, s * .6):
                dl.add_line((x+dx, y-s), (x+dx, y+s), col, stroke * 1.5)
        elif symbol == "play":
            dl.add_triangle_filled((x-s*.6, y-s), (x+s, y), (x-s*.6, y+s), col)
        elif symbol == "details":
            for dy in (-s, 0, s):
                dl.add_line((x-s, y+dy), (x+s, y+dy), col, stroke)
        else:
            dl.add_circle((x, y), s, col, 12, stroke)
        return clicked

    def header_label(self) -> str:
        return _T("Commentary paused") if self.controller.paused else _T("Live commentary")

    def activate_header(self) -> None:
        pref = get_pref()
        if pref.activity_narration_mode == "OFF" or pref.activity_narration_frequency == "OFF":
            self.app.push_info_message(_T("Enable live commentary in settings to replay it."))
            return
        # Replay starts from the opened island; close it fully so the line shows
        # and one click on the island opens the list again.
        self.island.collapse()
        if self.controller.paused:
            # Resume observes the live task on the next poll. Replaying old
            # history here could let a completed task hide the current action.
            self.controller.resume()
            if not self._records:
                self.app.push_info_message(_T("Live commentary resumed."))
        elif self.controller.replay(now=time.monotonic()) is None:
            self.app.push_info_message(_T("No commentary is available to replay yet."))
        self.island._next_poll = 0.0
        self.app._tag_host_redraw()

    def header_right_click(self) -> None:
        if self.controller.paused:
            self.controller.resume()
        else:
            self.controller.pause()
            self.voice.stop()
        self.island._next_poll = 0.0
        self.app._tag_host_redraw()

    def _header_anchor(self) -> Rect | None:
        """Spoken lines come from the activity island and appear beside it.

        Replay and pause live in the expanded island; the top row keeps no
        separate commentary control.
        """
        rect = self.island.header_rect
        if rect is None:
            return None
        x, y, width, height = rect
        return x, y, width, height

    def _layout_text(self, text, width, font, size, limit):
        signature = (text, width, size, limit)
        if font is not self._font or signature != self._text_key:
            self._font, self._text_key = font, signature
            imgui.push_font(font, size)
            try:
                self._lines, self._cut = wrap_lines(text, width,
                    lambda value: imgui.calc_text_size(value)[0], limit=limit)
            finally:
                imgui.pop_font()
        return self._lines

    def _place_bubble(self, text: str, font: imgui.Font, font_size: float, safe: ViewportSafeRect,
                      obstacles: tuple[Rect, ...], unit: float, *, training: bool, compact: bool,
                      immersive: bool, result_footer: bool, saved: tuple[float, ...]
                      ) -> tuple[Rect, tuple[str, ...], bool, float, bool] | None:
        nominal = (410 if immersive else 370)*unit
        widths = (training_bubble_widths(safe.width, nominal, unit) if training else
                  (min(nominal, safe.width - 16*unit),))
        variants = tuple((width, compact, 1 if compact else 3, False) for width in widths)
        if training and not compact:
            # A short subtitle can fit below a tall coach. It keeps the same
            # font and narrator, with only the decorative nameplate hidden.
            variants += tuple((width, True, 2, True) for width in widths)
        previous = self._training_layout_variant
        if training and previous in variants:
            variants = (previous, *(variant for variant in variants if variant != previous))
        for width, candidate_compact, line_limit, condensed in variants:
            if width < 210*unit:
                continue
            lines = self._layout_text(text, width-36*unit, font, font_size, line_limit)
            header = (12 if candidate_compact else 60)*unit
            height = header + len(lines)*font_size*1.24 + (60 if result_footer else 12 if condensed else 18)*unit
            preferred = self._position
            if preferred is None and len(saved) == 2 and min(saved) >= 0:
                preferred = (safe.x_min + saved[0]*max(0, safe.width-width),
                             safe.y_min + saved[1]*max(0, safe.height-height))
            rect = bubble_position(safe, self.entry_rect, (width, height), 8*unit, obstacles, preferred)
            if rect is not None:
                if training:
                    self._training_layout_variant = (width, candidate_compact, line_limit, condensed)
                return rect, lines, candidate_compact, header, condensed
        return None

    def _navigate(self, cue):
        if cue.source == "companion":
            self.app.agent_panel.reveal_companion_task(cue.task_key.removeprefix("companion:"))
            self.controller.dismiss()
            self.voice.stop()
            return
        record = self._records.get(cue.task_key) or self._result_records.get(cue.task_key)
        if record is not None:
            self.island._navigate(record)
        else:
            self.app.push_info_message(_T("The activity target is no longer available"))
        self.controller.dismiss()
        self.voice.stop()

    def draw(self, theme, unit, reduced, now=None):
        now = time.monotonic() if now is None else now
        try:
            self._draw(theme, unit, reduced, now)
        finally:
            if not self._closed:
                cue = self.controller.current
                audible = not (self._training_quiet and cue is not None and cue.source in {"training", "companion"})
                self.voice.finish_frame(visible=self.rect is not None and not self.controller.paused and audible,
                                        preferences=get_pref(), now=now)
                if self.rect is not None and cue is not None:
                    state = self.voice.presentation_audio_state()
                    audio = "pending" if state in {"pending", "preparing"} else "playing" if state in {"playing", "ducked"} else "finished"
                    self.controller.report_presentation(cue, text_complete=self.debug.get("reveal_progress", 1.0) >= 1.0,
                                                        audio_state=audio, now=now)
                self.debug["speech"] = self.voice.debug
                self.debug["audio"] = self.debug["speech"]
                self._publish_training_rhythm(now)
                ending = self.controller.presentation_progress(now)
                self.debug.update(completion_phase=ending["phase"], completion_opacity=ending["opacity"],
                    completion_manual=ending["manual"], completion_remaining=ending["remaining"])

    def _preview_visible(self):
        settings = getattr(self.app, "settings_panel", None)
        return (not self._closed and not getattr(self.app, "scene_mode", False)
                and bool(getattr(settings, "unified_open", False)))

    @staticmethod
    def _media_playing():
        from ..agent.ui.media_playback import MediaPlayback
        from ..gui.scene_video_player import ScenePlaneVideoPlayer
        return MediaPlayback.has_audible_playback() or ScenePlaneVideoPlayer.has_audible_playback()

    def preview_voice(self, voice, *, scene="NORMAL", role_key="InfHeartOS preview"):
        text, emotion = {"NORMAL": ("Let's look at this model and plan the next step.", "CALM"),
            "QUESTION": ("Ready? Which detail shall we look at first?", "CURIOUS"),
            "COMPLETE": ("Objective complete! Come and see what we made!", "EXCITED")}.get(scene,
                ("Let's look at this model and plan the next step.", "CALM"))
        self.voice.preview(voice, _T(text), get_pref(), emotion=emotion, role_key=role_key)
        self.app._tag_host_redraw()

    def stop_voice_preview(self):
        self.voice.stop()

    def _draw(self, theme: Theme, unit: float, reduced: bool, now: float | None) -> None:
        if self._closed:
            return
        now = time.monotonic() if now is None else now
        self._clock = now
        self.controls.clear()
        self.rect = self.entry_rect = None
        was_hovering = self._hovering
        self._hovering = False
        pref = get_pref()
        self._training_quiet = self._training_input_busy()
        mode = getattr(pref, "activity_narration_mode", "DIALOG")
        cue = self.controller.current
        self.debug = dict(visible=False, text="", paused=self.controller.paused,
            body_font="heavy", body_size=20*unit, black_fill=True, rect=None, entry_rect=None,
            celebrating=False, celebration_count=self._celebration_count)
        if (mode == "OFF" or getattr(pref, "activity_narration_frequency", "STANDARD") == "OFF"
                or self._blocked()):
            return
        # Do not start a sentence's display lifetime behind a modal or map.
        # The pending queue still discards stale events after its bounded TTL.
        # A closing island body is transient: a line placed beside it would stay
        # pushed away, so hold the few frames until only the header remains.
        settling = not self.island.expanded and self.island.detail_rect is not None
        if not self.island.expanded:
            layout_hold = self._training_layout_hold and cue is not None and cue.source == "training"
            self.controller.tick(now=now, hold=was_hovering or layout_hold or settling,
                                 defer_training=self._training_quiet,
                                 defer_companion=self._training_quiet)
        self._training_layout_hold = False
        cue = self.controller.current
        if cue is None and not self.controller.history and not self._records:
            return
        training = cue is not None and cue.source == "training"
        safe = (get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, self.app.screen_scale)
                if training else get_scene_content_rect(self.app))
        obstacles = self._obstacles()
        self.entry_rect = self._header_anchor()
        if self.entry_rect is None:
            return
        self.debug["entry_rect"] = self.entry_rect
        cue = self.controller.current
        if cue is None or self.controller.paused or self.island.expanded or settling:
            return
        locale = active_locale()
        self.debug["source"] = cue.source
        text = cue.format(_T, locale=locale)
        rail = self.app.__dict__.get("hero_squad_rail")
        if rail is not None and rail.visible and cue.source != "training" and not cue.replayed:
            self.voice.stop()
            return
        if cue.source == "companion" and not cue.replayed and self.app.agent_panel.companion_surface_visible():
            inline = self._companion_inline
            if (inline is not None and inline[0] == imgui.get_frame_count()
                    and cue.task_key == "companion:" + inline[1] and not self._training_quiet):
                self.rect = inline[2]
                self.controller.localize_current(text)
                self.voice.prepare_line(cue, text, pref, now)
                self.debug.update(visible=True, full_text=text, text=text, source="companion", reveal_progress=1.0)
            return
        compact = mode == "STATUS"
        immersive = mode == "IMMERSIVE"
        font = chat_body_font(self.app.font_manager)
        font_size = (22 if immersive else 20)*unit
        result_footer = cue.outcome == "success" and cue.source != "training" and not compact
        ident = (cue.task_key, cue.created_at, cue.replayed)
        new_layout = ident != self._layout_cue
        if new_layout:
            self._layout_cue, self._position = ident, None
            self._training_layout_variant = None
        saved = tuple(getattr(pref, "activity_narration_position", (-1.0, -1.0)))
        placement = self._place_bubble(text, font, font_size, safe, obstacles, unit,
            training=training, compact=compact, immersive=immersive, result_footer=result_footer, saved=saved)
        if placement is None:
            self._training_layout_hold = training
            self.debug["layout_blocked"] = "No unobstructed teaching space" if training else "No scene space"
            if cue.replayed and new_layout:
                self.app.push_info_message(_T("There is no room to show commentary. Close a panel or enlarge the viewport."))
            return
        rect, lines, compact, header, condensed = placement
        width, height = rect[2:]
        self.debug.update(adaptive_compact=training and condensed, layout_width=width,
                          layout_safe=(safe.x_min, safe.y_min, safe.width, safe.height))
        cue = self.controller.localize_current(text)
        if not (self._training_quiet and cue.source in {"training", "companion"}):
            self.voice.prepare_line(cue, text, pref, now)
        ending = self.controller.presentation_progress(now)
        if ending["force_text_complete"]:
            self.voice.stop()
        reveal = 1.0 if reduced or ending["force_text_complete"] else self.voice.reveal_fraction()
        character_count = sum(len(line) for line in lines)
        visible_count = min(character_count, int(character_count*reveal))
        self.debug.update(full_text=text, reveal_progress=reveal, visible_characters=visible_count)
        remaining = visible_count
        visible_lines = []
        for line in lines:
            visible_lines.append(line[:max(0, remaining)])
            remaining -= len(line)
        self.debug["visible_text"] = "\n".join(visible_lines)
        self._position = rect[:2]
        if ident != self._seen_cue:
            self._seen_cue, self._arrived = ident, now
            self._celebration_end, self._celebration_style = 0.0, "none"
            if cue.outcome == "success" and not cue.replayed and cue.task_key not in self._celebrated:
                effect = celebration_for_status("completed", getattr(pref, "activity_celebration", "LIGHT"),
                                                reduce_motion=reduced, result_ready=True)
                if effect["enabled"]:
                    self._celebrated.add(cue.task_key)
                    self._celebration_count += 1
                    self._celebration_end = now + (effect["duration"] or .8)
                    self._celebration_style = effect["style"]
        progress = 1.0 if reduced else min(1.0, (now-self._arrived)/.2)
        alpha = (1.0-(1.0-progress)**3) * (1.0 if reduced else ending["opacity"])
        self.rect = rect
        self._begin("##LiveCommentaryBubble", rect, alpha)
        try:
            self._publish("scene:commentary")
            dl = imgui.get_window_draw_list()
            x, y, w, h = rect
            body_top = y if compact else y+10*unit
            draw_smooth_rect_filled(dl, (x, body_top), (x+w, y+h), imgui.get_color_u32(_BLACK),
                                    10*unit, target="surfaces")
            if not compact:
                dl.add_triangle_filled((x+49*unit, y+15*unit), (x+57*unit, y),
                                       (x+70*unit, y+15*unit), imgui.get_color_u32(_BLACK))
                portrait = cue.avatar_path or "illustrations/agent/avatar"
                tex = speaker_texture(portrait)
                if tex:
                    dl.add_image_rounded(tex, (x+12*unit, y+3*unit), (x+58*unit, y+49*unit),
                                         (0, 0), (1, 1), imgui.get_color_u32(_WHITE), 12*unit)
                # The target identity labels who is acting; the narrator stays distinct.
                label = _T("Training ground") if cue.source == "training" else _T("Live commentary")
                scene_label(dl, (x+70*unit, y+15*unit), (x+w-100*unit, y+43*unit), label,
                            size=15, unit=unit, color=_WHITE)
                drag_lo, drag_hi = (x, y), (x+w-100*unit, y+50*unit)
                imgui.set_cursor_screen_pos(drag_lo)
                imgui.invisible_button("##CommentaryMove", (max(1, drag_hi[0]-x), 50*unit))
                if imgui.is_item_activated():
                    self._drag_start = (imgui.get_mouse_pos(), rect[:2])
                if self._drag_start and imgui.is_item_active() and imgui.is_mouse_dragging(imgui.MouseButton.LEFT):
                    point, start = self._drag_start
                    mouse = imgui.get_mouse_pos()
                    moved = (start[0]+mouse[0]-point[0], start[1]+mouse[1]-point[1], w, h)
                    if fits(moved, safe) and not any(overlaps(moved, o) for o in obstacles):
                        self._position = moved[:2]
                if self._drag_start and imgui.is_item_deactivated():
                    self._drag_start = None
                    px, py = self._position
                    normalized = ((px-safe.x_min)/max(1, safe.width-w), (py-safe.y_min)/max(1, safe.height-h))
                    self.app.schedule_action(lambda _ctx, value=normalized: _remember_narration_position(value))
            # Keep controls submitted while a press owns ImGui's ActiveId,
            # so the matching release can finish the click.
            hovered = mouse_hovering_rect((x, y), (x+w, y+h),
                                          allow_when_blocked_by_active_item=True)
            self._hovering = bool(hovered)
            text_lo = (x+18*unit, y+header)
            dl.push_clip_rect((x+12*unit, body_top), (x+w-12*unit, y+h-8*unit), True)
            try:
                for i, line in enumerate(visible_lines):
                    dl.add_text(font, font_size, (text_lo[0], text_lo[1]+i*font_size*1.24),
                                imgui.get_color_u32(_WHITE), line)
            finally:
                dl.pop_clip_rect()
            if result_footer:
                lo, hi = (x+18*unit, y+h-40*unit), (x+w-18*unit, y+h-10*unit)
                imgui.set_cursor_screen_pos(lo)
                if imgui.invisible_button("##CommentaryViewResult", (hi[0]-lo[0], hi[1]-lo[1])):
                    self._navigate(cue)
                    self.rect = None
                self.controls["result"] = (lo, hi)
                draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((.16, .16, .16, 1)), 6*unit, target="controls")
                scene_label(dl, lo, hi, _T("View result"), size=15, unit=unit, color=_WHITE)
            if not compact:
                if self._button("dismiss", (x+w-36*unit, y+14*unit), (28*unit, 30*unit), "close"):
                    self.controller.dismiss()
                    self.voice.stop()
                    self.rect = None
                if hovered:
                    if self._button("pause", (x+w-98*unit, y+14*unit), (28*unit, 30*unit), "pause"):
                        self.controller.pause()
                        self.voice.stop()
                    if cue.source != "training" and self._button("details", (x+w-67*unit, y+14*unit), (28*unit, 30*unit), "details"):
                        self._navigate(cue)
                else:
                    scene_label(dl, (x+w-103*unit, y+14*unit), (x+w-40*unit, y+44*unit),
                                task_state_text(_PHASES.get(cue.stage, task_status.WORKING)), size=13, unit=unit, color=_WHITE)
            elif hovered:
                if imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
                    self.controller.dismiss()
                    self.voice.stop()
                    self.rect = None
            if hovered:
                names = dict(cue.actor_name_translations)
                actor = names.get(locale, names.get(locale.split("_", 1)[0], cue.actor_name))
                draw_text_tooltip(self.app, actor or _T("Agent"),
                    (text, _T("Hover to keep this line. Click to dismiss.") if compact else
                     _T("Drag the nameplate to move. Hover to keep this line.")),
                    anchor=((x, y), (x+w, y+h)), hover_key="commentary:line", hover_delay_ms=800)
            celebrating = now < self._celebration_end
            if celebrating and getattr(pref, "activity_celebration", "LIGHT") != "OFF":
                duration = max(.8, self._celebration_end-self._arrived)
                t = min(1.0, (now-self._arrived)/duration)
                intensity = .75 if reduced else sin(pi*t)
                col = imgui.get_color_u32((*theme.palette.accent[:3], intensity))
                dl.add_rect((x+unit, body_top+unit), (x+w-unit, y+h-unit), col, 10*unit, 0, 2*unit)
                if not reduced and self._celebration_style in {"spark", "badge"}:
                    for n in range(6 if self._celebration_style == "spark" else 10):
                        angle = n*pi*2/10
                        sx, sy = x+w-22*unit+cos(angle)*16*unit*t, body_top+20*unit+sin(angle)*16*unit*t
                        size = (1-t)*4*unit
                        dl.add_line((sx-size, sy), (sx+size, sy), col, unit)
                        dl.add_line((sx, sy-size), (sx, sy+size), col, unit)
                if not reduced:
                    self.app._tag_host_redraw()
            self.debug.update(visible=self.rect is not None, text=text, phase=cue.stage, rect=self.rect,
                cue_key=cue.task_key, cue_created_at=cue.created_at, cue_outcome=cue.outcome,
                cue_replayed=cue.replayed, celebrating=celebrating, celebration_count=self._celebration_count,
                body_size=font_size, lines=lines, alpha=alpha)
        finally:
            self._end()
        # Finite text lifetime still needs redraw under Reduce Motion. The host
        # timer owns scheduling; this adds no independent timer/draw handler.
        if progress < 1.0 or self.controller.current is not None:
            self.app._tag_host_redraw()
