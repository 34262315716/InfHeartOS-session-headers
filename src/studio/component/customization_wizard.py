"""Native, transactional first-use customization over the Studio viewport.

Host ownership is explicit: constructing this component never changes preferences
or opens a window. Random recommendations have their own display state; only
select/adopt changes the draft and only the final Apply touches live preferences.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from math import sin, pi
from typing import TYPE_CHECKING

from slimgui import imgui

from ..gui.panel_header import PanelHeaderAction, PanelHeaderState, draw_panel_header

from ...i18n import _T
from ...logger import logger
from ..customization import DraftSession, apply_preferences, cancel_preferences, defer_preferences
from ..customization.model import FIELDS
from ..gui.app.themes import theme_manager
from ..gui.app.themes.styles import ALL_THEMES
from ..gui.app.themes.scheme import Color
from ..gui.app.style_scopes import push_shell_window
from ..gui.display_scale import DisplayScaleState, ui_unit
from ..gui.material_symbols import material_icon
from ..gui.paint import draw_centered_icon, draw_smooth_rect, draw_smooth_rect_filled
from ..gui.window_bounds import center_pos_in_safe, get_viewport_safe_rect
from .customization_wizard_model import (
    Choice, DIRECTION_THEMES, STAGES, Option, Stage,
    CHAPTER_LABELS, chapter_fields, is_review_step,
    card_columns, option_label, route_steps, selected_value, window_size,
)

from .customization_wizard_style import PALETTE, palette_for, pressed_color, semantic_color, solid_preview
from .customization_preview_model import audio_policy, build_preview_snapshot
from .customization_preview_scenes import draw_preview_scene
from .customization_preview_audio import CustomizationPreviewAudio

if TYPE_CHECKING:
    from ...preferences import BlenderAIStudioPref
    from ..panels.app import AIStudio

_WINDOW_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE
                 | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_SAVED_SETTINGS
                 | imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_FOCUS_ON_APPEARING)
# Native preview swatches come from the same registered theme objects as the UI.
_PREVIEW_COLORS = {theme.name: (theme.palette.bg_base, theme.palette.surface_raised,
                              theme.palette.accent, theme.palette.text)
                   for theme in ALL_THEMES}
_CATEGORY_LABELS = (("appearance", "Appearance and layout"), ("interaction", "Interaction and reminders"),
                    ("sound", "Sound"), ("effects", "Interface effects and resources"), ("identity", "Recommendations and use"))


class CustomizationWizard:
    """One bounded wizard owned by one Studio host; safe to reopen from settings."""

    def __init__(self) -> None:
        self.visible = False
        self._header_state = PanelHeaderState()
        self._app: AIStudio | None = None
        self._drawing = False
        self._checkpoint_pending = False
        self._close_pending = False
        self._preview_active = False
        self._preview_requested = False
        self._audio = CustomizationPreviewAudio()
        self._audio_serial = 0
        self._confirmed_sound_choice: tuple[bool, str, bool] | None = None
        self.session: DraftSession | None = None
        self._preferences: BlenderAIStudioPref | None = None
        self._on_complete: Callable[[str], None] | None = None
        self._first_run = False
        self._simulation = False
        self._completed = False
        self._applying = False
        self._focus_pending = False
        self._scroll_reset = False
        self._message = ""
        self._message_error = False
        self._window_rect = (0.0, 0.0, 0.0, 0.0)
        self.control_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._categories: set[str] = {key for key, _label in _CATEGORY_LABELS}
        self._motion_started = -1.0
        self._motion_duration = .0
        self._motion_key = ""
        self._palette = PALETTE
        self._metrics: dict[tuple[str, float, float, bool], tuple[float, float]] = {}
        self._bold_active = False
        self._preview_column = False
        self._scroll_all = False
        self._chapter_scroll: dict[tuple[str, int], float] = {}
        self._body_chapter: tuple[str, int] | None = None
        self._body_scroll = 0.0
        self._jump_field = ""
        self._focused_key = "customization_direction"
        self._visible_groups: dict[str, tuple[float, float]] = {}
        self._follow_candidate = ""
        self._follow_started = 0.0
        self._preview_source = "draft"
        self._automatic_scale_percent = 100.0
        self._view_ui_scale = 1.0
        self._preview_sample = "conversation"
        self._inline_preview_open = False
        self._show_unchanged = False
        self._panel_overflow: dict[str, bool] = {}
        self._live_unit = DisplayScaleState(1.0)
        self._live_unit_initialized = False
        self._click_requested = False
        self._density_gap = 10.0
        self._surface_radius = 12.0

    def open(self, prefs: BlenderAIStudioPref, *, first_run: bool = False, resume: bool = True,
             simulation: bool = False,
             on_complete: Callable[[str], None] | None = None,
             automatic_scale_percent: float = 100.0, view_ui_scale: float = 1.0) -> bool:
        if self.visible:
            return False
        self._audio = CustomizationPreviewAudio()
        self._confirmed_sound_choice = None
        if simulation:
            defaults = {key: spec.default for key, spec in FIELDS.items()}
            self.session = DraftSession(defaults.copy(), defaults.copy(), prefs.customization_revision)
            self._preview_sample = "conversation"
            self._inline_preview_open = False
            self._show_unchanged = False
            self._body_scroll = 0.0
        else:
            self.session = DraftSession.open(prefs, resume=resume)
        self._simulation = simulation
        self._preferences = prefs
        self._automatic_scale_percent = automatic_scale_percent
        self._view_ui_scale = view_ui_scale
        self._first_run = first_run or simulation
        self._on_complete = on_complete
        self._completed = False
        self._applying = False
        self._focus_pending = True
        self._scroll_reset = True
        self._message = ""
        self._message_error = False
        self._categories = {key for key, _label in _CATEGORY_LABELS}
        self.session.step = min(self.session.step, len(route_steps(self.session.route)) - 1)
        self._chapter_scroll.clear()
        self._body_chapter = None
        self._jump_field = ""
        chapter = route_steps(self.session.route)[self.session.step]
        fields = chapter_fields(self.session.route, chapter)
        self._focused_key = fields[0] if fields else "review"
        self._preview_source = "draft"
        self._live_unit_initialized = False
        self._click_requested = False
        self.visible = True
        return True

    def close(self, *, defer: bool = False) -> None:
        if not self.visible or self._close_pending:
            return
        if self._drawing and self._app is not None:
            self._close_pending = True
            self._app.schedule_action(lambda _context: self._finish_close(defer=defer))
            return
        self._finish_close(defer=defer)

    def _finish_close(self, *, defer: bool = False) -> None:
        self._close_pending = False
        if not self.visible:
            return
        self._stop_preview()
        status = ("simulated" if self._simulation else "applied") if self._completed else (
            "cancelled" if self._simulation else "deferred" if defer else "cancelled")
        if self._simulation and self.session is not None:
            self.session.closed = True
        if not self._simulation and not self._completed and self.session is not None and self._preferences is not None:
            try:
                if defer:
                    defer_preferences(self._preferences, self.session)
                else:
                    cancel_preferences(self._preferences, self.session)
            except Exception:
                logger.exception("Could not close customization draft")
                self._message, self._message_error = "Could not save this change. Your choices are still here; try again.", True
                return
        self._audio.close()
        self.visible = False
        self._motion_duration = 0.0
        self._window_rect = (0.0, 0.0, 0.0, 0.0)
        self.control_rects.clear()
        callback, self._on_complete = self._on_complete, None
        if callback is not None:
            callback(status)

    dismiss = close

    def hit_test(self, position: tuple[float, float]) -> bool:
        x, y, width, height = self._window_rect
        return self.visible and x <= position[0] <= x + width and y <= position[1] <= y + height

    def _checkpoint(self) -> None:
        if self._simulation:
            return
        if self._drawing and self._app is not None:
            if not self._checkpoint_pending:
                self._checkpoint_pending = True
                self._app.schedule_action(lambda _context: self._save_checkpoint())
            return
        self._save_checkpoint()

    def _save_checkpoint(self) -> None:
        self._checkpoint_pending = False
        if self._simulation:
            return
        if self.session is not None and not self.session.closed and self._preferences is not None:
            try:
                self.session.checkpoint(self._preferences)
            except Exception:
                logger.exception("Could not checkpoint customization draft")
                self._message, self._message_error = "Could not save this change. Your choices are still here; try again.", True

    def _choose(self, key: str, value: Choice, *, checkpoint: bool = True) -> None:
        if self.session is None:
            return
        self._focus_group(key)
        self._stop_preview()
        previous = self.session.draft[key]
        previous_sound = self._sound_choice_signature()
        if key == "customization_direction":
            self.session.select_direction(str(value))
        else:
            self.session.choose(key, value)
        if key in {"sound_enabled", "feedback_muted"}:
            self._confirmed_sound_choice = self._sound_choice_signature()
        if key == "ui_scale_percent":
            self.session.choose("ui_scale_mode", "CUSTOM")
        self._message = ""
        if checkpoint:
            self._checkpoint()
        # Explicit selection/adoption owns the audition. Dice suggestions and
        # draft restoration never enable channels or dispatch playback.
        if checkpoint and (previous != value or
                           key == "sound_enabled" and previous_sound != self._sound_choice_signature()):
            self._audition_choice(key, value)
        if key in {"ui_effects_profile", "ui_reduce_motion"}:
            self._animate("demo", 1.2)

    def _audition_choice(self, key: str, value: Choice) -> None:
        kind = ""
        if key in {"sound_enabled", "feedback_muted"} and value == (key == "sound_enabled"):
            kind = "click"
        elif key == "feedback_task_sounds_enabled" and value is True:
            kind = "task_success"
        elif key == "activity_narration_completion_sound" and value is True:
            kind = "completion"
        elif key == "activity_narration_sound_mode" and value != "OFF":
            kind = "speech"
        elif key in {"sound_volume", "activity_narration_volume", "activity_narration_completion_volume"}:
            kind = {"sound_volume": "click", "activity_narration_volume": "speech",
                    "activity_narration_completion_volume": "completion"}[key]
        if kind:
            self._request_audio(kind, live=True)

    def _roll(self, key: str) -> None:
        if self.session is None:
            return
        self._focus_group(key)
        current = selected_value(key, self.session.draft)
        candidates = tuple(option.value for option in STAGES[key].options if option.value != current)
        self.session.roll(key, candidates or tuple(option.value for option in STAGES[key].options))

    def _adopt(self, key: str) -> None:
        if self.session is None or key not in self.session.suggestions:
            return
        # Reuse explicit choice handling for direction and automatic/custom scale.
        self._choose(key, self.session.suggestions[key])

    def _sound_choice_signature(self) -> tuple[bool, str, bool]:
        assert self.session is not None
        values = self.session.draft
        return bool(values["sound_enabled"]), str(values["sound_theme"]), bool(values["feedback_muted"])

    def _sound_choice_pending(self) -> bool:
        if self.session is None or not self.session.draft["sound_enabled"]:
            return False
        if is_review_step(self.session.route, self.session.step) and "sound" not in self._categories:
            return False
        return self._sound_choice_signature() != self._confirmed_sound_choice

    def _confirm_sound_choice(self) -> bool:
        """Accept the selected card, even when it came from saved/default values.

        Only the draft changes. The wizard owns playback until Apply, so Cancel
        cannot leave the user's real feedback policy partially changed.
        """
        assert self.session is not None
        before = self._sound_choice_signature()
        self.session.choose("sound_enabled", bool(self.session.draft["sound_enabled"]))
        confirmed = self._sound_choice_signature()
        changed = confirmed != self._confirmed_sound_choice or before != confirmed
        self._confirmed_sound_choice = confirmed
        return changed and audio_policy(self.session.draft).operation_allowed

    def _navigate(self, delta: int) -> None:
        if self.session is None:
            return
        steps = route_steps(self.session.route)
        target = max(0, min(len(steps) - 1, self.session.step + delta))
        if target == self.session.step:
            return
        self._remember_scroll()
        self._stop_preview()
        audition = self._confirm_sound_choice() if steps[self.session.step] == "sound_enabled" else False
        self.session.step = target
        chapter = steps[target]
        fields = chapter_fields(self.session.route, chapter)
        self._focused_key = fields[0] if fields else "review"
        self._scroll_reset = True
        self._message = ""
        self._checkpoint()
        if audition:
            self._request_audio("click", live=True)

    def _set_route(self, route: str) -> None:
        if self.session is None or route == self.session.route:
            return
        self._remember_scroll()
        self._stop_preview()
        chapter = route_steps(self.session.route)[self.session.step]
        audition = self._confirm_sound_choice() if chapter == "sound_enabled" else False
        self.session.set_route(route)
        chapter = route_steps(route)[self.session.step]
        fields = chapter_fields(route, chapter)
        self._focused_key = fields[0] if fields else "review"
        self.session.step = min(self.session.step, len(route_steps(route)) - 1)
        self._scroll_reset = True
        self._checkpoint()
        if audition:
            self._request_audio("click", live=True)

    def _remember_scroll(self) -> None:
        if self._body_chapter is not None:
            self._chapter_scroll[self._body_chapter] = self._body_scroll

    def _focus_group(self, key: str) -> None:
        if key != self._focused_key:
            self._stop_preview()
            self._focused_key = key
        self._follow_candidate = ""

    def _edit_field(self, key: str) -> None:
        aliases = {"sound_theme": "sound_enabled", "corner_smoothing": "ui_corner_style", "ui_scale_mode": "ui_scale_percent",
                   "activity_narration_volume": "activity_narration_sound_mode",
                   "activity_narration_sound_frequency": "activity_narration_sound_mode",
                   "activity_narration_completion_sound": "activity_narration_frequency",
                   "activity_narration_completion_volume": "activity_narration_frequency"}
        aliases.update({"ui_reduce_motion": "ui_effects_profile", "activity_island_reduce_motion": "ui_effects_profile",
                        "activity_celebration": "customization_direction", "activity_narration_tone": "customization_direction",
                        "auto_open_subagent_windows": "assistant_presence", "corner_radius_scale": "ui_corner_style",
                        "ui_pre_scale": "ui_scale_percent"})
        target = aliases.get(key, key)
        if key == "feedback_muted":
            assert self.session is not None
            self._navigate(len(route_steps(self.session.route)) - 1 - self.session.step)
            self._focus_group(key)
            return
        self._set_route("DEEP")
        assert self.session is not None
        for index, chapter in enumerate(route_steps("DEEP")):
            if target in chapter_fields("DEEP", chapter):
                self._navigate(index - self.session.step)
                self._jump_field = target
                self._focus_group(target)
                return

    def _apply(self) -> None:
        self._applying = False
        if not self.visible or self._completed or self.session is None or self._preferences is None:
            return
        if not self._categories:
            self._message, self._message_error = "Select at least one category to apply.", True
            return
        self._stop_preview()
        if self._simulation:
            self.session.closed = True
            self._completed = True
            self._message = ""
            self._finish_close()
            return
        result = apply_preferences(self._preferences, self.session, categories=self._categories)
        if result.status == "applied":
            self._completed = True
            self._message = ""
            self._finish_close()
        else:
            self._message, self._message_error = result.message, True

    def _animate(self, key: str, duration: float) -> None:
        self._motion_key = key
        self._motion_started = imgui.get_time()
        self._motion_duration = duration

    def _motion(self, key: str) -> float:
        if (self.session is None
                or self.session.draft.get("ui_reduce_motion", False)
                or self.session.draft.get("ui_effects_profile") == "LOW"
                or self._motion_key != key or self._motion_duration <= 0):
            return 0.0
        elapsed = imgui.get_time() - self._motion_started
        if elapsed < 0 or elapsed >= self._motion_duration:
            return 0.0
        return sin(pi * elapsed / self._motion_duration)

    def _live_values(self) -> Mapping[str, Choice]:
        assert self.session is not None
        if is_review_step(self.session.route, self.session.step):
            return {key: self.session.draft[key] if spec.category in self._categories else self.session.current[key]
                    for key, spec in FIELDS.items()}
        return self.session.draft

    def _presentation_unit(self, values: Mapping[str, Choice], screen_scale: float) -> float:
        percent = (self._automatic_scale_percent if values["ui_scale_mode"] == "AUTO"
                   else float(values["ui_pre_scale"]) * 200.0)
        return max(1.0, min(16.0, self._view_ui_scale * percent / 100.0)) / screen_scale

    def draw(self, app: AIStudio) -> None:
        if not self.visible or self.session is None:
            return
        values = self._live_values()
        theme = theme_manager.resolve_theme(str(values["ui_theme"]),
            corner_smoothing=float(values["corner_smoothing"]),
            corner_radius_scale=float(values["corner_radius_scale"]),
            corner_smoothing_scope=theme_manager.corner_smoothing_scope,
            corner_style=str(values["ui_corner_style"]))
        self._palette = palette_for(theme)
        self._surface_radius = theme.radius.card
        with theme_manager.preview(theme):
            self._draw_live(app)

    def _draw_live(self, app: AIStudio) -> None:
        if not self.visible or self.session is None:
            return
        self._app = app
        self._preview_active = self._audio.tick().active
        navigation_unit = ui_unit(app.screen_scale)
        values = self._live_values()
        target = self._presentation_unit(values, app.screen_scale)
        interacting = imgui.is_any_item_active() or imgui.is_mouse_down(0)
        if not self._live_unit_initialized:
            self._live_unit = DisplayScaleState(target)
            self._live_unit_initialized = True
        else:
            self._live_unit.update(target, interacting=interacting)
        unit = self._live_unit.value
        self._density_gap = {"COMPACT": 10.0, "STANDARD": 14.0, "COMFORTABLE": 18.0}[str(values["settings_density"])]
        self._click_requested = False
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale, area_origin=True)
        if safe.width <= 1.0 or safe.height <= 1.0:
            return
        size = window_size(safe.width, safe.height, navigation_unit)
        imgui.set_next_window_pos(center_pos_in_safe(size, safe), imgui.Cond.ALWAYS)
        imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
        popup_open = imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID)
        if self._focus_pending and not popup_open and not imgui.is_any_item_active():
            imgui.set_next_window_focus()
            self._focus_pending = False
        palette = self._palette
        scope = push_shell_window(window_bg=palette.bg_base, include_table_layout=False)
        # Draft tokens apply only inside this draw scope. No RNA callbacks or
        # other Studio windows are affected; surfaces remain fully opaque.
        colors = ((imgui.Col.TEXT, palette.text), (imgui.Col.CHILD_BG, palette.bg_base),
                  (imgui.Col.BORDER, palette.border), (imgui.Col.SEPARATOR, palette.border),
                  (imgui.Col.FRAME_BG, palette.surface_raised), (imgui.Col.FRAME_BG_HOVERED, palette.surface_hovered),
                  (imgui.Col.FRAME_BG_ACTIVE, palette.surface_hovered), (imgui.Col.SLIDER_GRAB, palette.gold),
                  (imgui.Col.SLIDER_GRAB_ACTIVE, palette.warning), (imgui.Col.CHECK_MARK, palette.text),
                  (imgui.Col.SCROLLBAR_BG, palette.bg_base), (imgui.Col.SCROLLBAR_GRAB, palette.border))
        for slot, color in colors:
            imgui.push_style_color(slot, color)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (18.0 * navigation_unit, 16.0 * navigation_unit))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (10.0 * navigation_unit, 10.0 * navigation_unit))
        imgui.push_style_var(imgui.StyleVar.DISABLED_ALPHA, 1.0)
        imgui.push_style_var(imgui.StyleVar.ALPHA, 1.0)
        self.control_rects.clear()
        opened = imgui.begin("##InfHeartOSCustomization", False, _WINDOW_FLAGS)[0]
        self._drawing = True
        app.font_manager.push_content_font(16.0 * navigation_unit)
        try:
            if opened:
                pos, actual_size = imgui.get_window_pos(), imgui.get_window_size()
                self._window_rect = (pos[0], pos[1], actual_size[0], actual_size[1])
                self._draw_header(app, navigation_unit)
                width = imgui.get_content_region_avail()[0]
                footer_height = self._footer_height(width, navigation_unit)
                body_height = max(1.0, imgui.get_content_region_avail()[1] - footer_height)
                self._draw_body(unit, body_height, navigation_unit)
                imgui.separator()
                self._draw_footer(app, navigation_unit)
                if (imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS)
                        and not popup_open and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False)):
                    self.close(defer=self._first_run)
        finally:
            self._drawing = False
            app.font_manager.pop_font()
            imgui.end()
            imgui.pop_style_var(4)
            imgui.pop_style_color(len(colors))
            scope.pop()
        if self._click_requested and not self._close_pending and not self._applying:
            self._click_requested = False
            if (not self._sound_choice_pending() and audio_policy(self._live_values()).operation_allowed
                    and not self._audio.active):
                self._request_audio("click", live=True)

    def _draw_header(self, app: AIStudio, unit: float) -> None:
        compact = imgui.get_content_region_avail()[0] < 360.0 * unit
        title = (("First use preview" if compact else "Simulate first installation") if self._simulation
                 else "Customize OS" if compact else "Customize your Infinite Heart OS")
        restore_scale = self._live_unit.value > unit * 1.75
        actions = ((PanelHeaderAction("restore_scale", material_icon("fit"), "100%"),)
                   if compact and restore_scale else ())
        header = draw_panel_header(app.font_manager, self._header_state, "CustomizationHeader",
                                   title, material_icon("settings"), compact=compact,
                                   title_font_size=18.0 if compact else 24.0,
                                   actions=actions)
        x, y, width, height = header.close_rect
        self.control_rects["close"] = ((x, y), (x + width, y + height))
        if header.closed:
            self.close(defer=self._first_run)
        # Keep scale recovery outside scrolling content and share the header
        # row on tiny windows so navigation and closing remain reachable.
        if actions:
            x, y, width, height = header.action_rects["restore_scale"]
            self.control_rects["restore_scale"] = ((x, y), (x + width, y + height))
            if header.action == "restore_scale":
                self._choose("ui_scale_percent", 100)
        elif restore_scale:
            if self._button("restore_scale", _T("Automatic scale"), 0.0, unit, icon="fit", color=self._palette.gold):
                self._choose("ui_scale_mode", "AUTO")
        if self._simulation and not compact:
            self._paragraph(_T("Practice from defaults. Your settings and saved draft stay unchanged."), self._palette.text_muted)
        elif not self._completed and not compact:
            self._paragraph(_T("Try your choices here. Apply once when it feels right."), self._palette.text_muted)
        imgui.separator()

    def _draw_routes(self, unit: float) -> None:
        assert self.session is not None
        width = imgui.get_content_region_avail()[0]
        half = max(1.0, (width - 8.0 * unit) * .5)
        quick, deep = _T("Quick start"), _T("Deep customization")
        natural_width = max(self._button_natural_width(label, unit) for label in (quick, deep))
        inline = half >= natural_width
        each = half if inline else width
        # Only an unusually narrow editor needs a shorter route label. Normal
        # sidebars stack the complete labels and keep the normal font size.
        if self._longest_word_width(deep, unit) > max(1.0, each - 26.0 * unit):
            deep = _T("Deep setup")
        if self._button("route_quick", quick, each, unit,
                        selected=self.session.route == "QUICK", color=self._palette.teal):
            self._set_route("QUICK")
        if inline:
            imgui.same_line(spacing=8.0 * unit)
        if self._button("route_deep", deep, each, unit,
                        selected=self.session.route == "DEEP", color=self._palette.teal):
            self._set_route("DEEP")

    def _draw_chapters(self, unit: float, *, compact: bool = False) -> None:
        assert self.session is not None
        self._draw_routes(unit)
        imgui.dummy((0, 2.0 * unit))
        steps = route_steps(self.session.route)
        width = imgui.get_content_region_avail()[0]
        columns = 2 if compact and width >= 360.0 * unit else 1
        each = max(1.0, (width - 8.0 * unit * (columns - 1)) / columns)
        for index, key in enumerate(steps):
            if index % columns:
                imgui.same_line(spacing=8.0 * unit)
            label, _detail, icon = CHAPTER_LABELS[key]
            modified = any(self.session.current[field] != self.session.draft[field]
                           for field in chapter_fields(self.session.route, key))
            chapter_label = _T(label) + ("  •" if modified else "")
            if self._button("chapter:" + str(index), chapter_label, each, unit,
                            selected=index == self.session.step, icon="" if compact else icon,
                            color=self._palette.blue, hover_color=self._palette.blue):
                self._navigate(index - self.session.step)
        count = sum(self._field_changed(key) for key in self._summary_keys())
        self._paragraph(_T("{count} changes · jump to any chapter").format(count=count), self._palette.text_muted)

    def _begin_panel(self, name: str, size: tuple[float, float], unit: float, *, plate: bool) -> None:
        background = self._palette.surface if plate else self._palette.bg_base
        visible = self._panel_overflow.get(name, False)
        transparent = (0.0, 0.0, 0.0, 0.0)
        imgui.push_style_color(imgui.Col.CHILD_BG, background)
        imgui.push_style_color(imgui.Col.SCROLLBAR_BG, background if visible else transparent)
        for slot in (imgui.Col.SCROLLBAR_GRAB, imgui.Col.SCROLLBAR_GRAB_HOVERED, imgui.Col.SCROLLBAR_GRAB_ACTIVE):
            imgui.push_style_color(slot, self._palette.border if visible else transparent)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (16.0 * unit, 16.0 * unit))
        imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, self._surface_radius * unit if plate else 0.0)
        # Geometry is independent of overflow; only scrollbar color can change.
        imgui.push_style_var(imgui.StyleVar.SCROLLBAR_SIZE, 14.0 * unit)
        imgui.begin_child(name, size, imgui.ChildFlags.NAV_FLATTENED | imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                          imgui.WindowFlags.ALWAYS_VERTICAL_SCROLLBAR)
        pos, extent = imgui.get_window_pos(), imgui.get_window_size()
        self.control_rects[name] = (tuple(pos), (pos[0] + extent[0], pos[1] + extent[1]))

    def _end_panel(self, name: str) -> None:
        self._panel_overflow[name] = imgui.get_scroll_max_y() > .5
        imgui.end_child()
        imgui.pop_style_var(3)
        imgui.pop_style_color(5)

    def _draw_body(self, unit: float, height: float, navigation_unit: float) -> None:
        assert self.session is not None
        width = imgui.get_content_region_avail()[0]
        sidebar = width >= 1020.0 * navigation_unit and not self._completed
        gap = 24.0 * navigation_unit
        if sidebar:
            self._begin_panel("##CustomizationChapters", (224.0 * navigation_unit, height), navigation_unit, plate=True)
            try:
                self._draw_chapters(navigation_unit)
            finally:
                self._end_panel("##CustomizationChapters")
            imgui.same_line(spacing=gap)
        remaining = max(1.0, imgui.get_content_region_avail()[0])
        self._preview_column = remaining >= 720.0 * navigation_unit and not self._completed
        preview_width = min(360.0 * navigation_unit, remaining * .43) if self._preview_column else 0.0
        content_width = remaining - preview_width - (gap if self._preview_column else 0.0)
        self._begin_panel("##CustomizationBody", (max(1.0, content_width), height), navigation_unit, plate=False)
        body_pos, body_size = imgui.get_window_pos(), imgui.get_window_size()
        self.control_rects["body"] = (tuple(body_pos), (body_pos[0] + body_size[0], body_pos[1] + body_size[1]))
        body_key = (self.session.route, self.session.step)
        if self._scroll_reset:
            imgui.set_scroll_y(self._chapter_scroll.get(body_key, 0.0))
            self._scroll_reset = False
        self._body_chapter = body_key
        self._visible_groups.clear()
        try:
            if not self._completed and not sidebar:
                # Chapters stay at the host's readable navigation size even
                # when the content intentionally previews enormous text.
                self._draw_chapters(navigation_unit, compact=True)
                imgui.separator()
            assert self._app is not None
            self._app.font_manager.push_content_font(16.0 * unit)
            imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (10.0 * unit, self._density_gap * unit))
            try:
                self._draw_body_choices(unit, body_pos, body_size)
            finally:
                imgui.pop_style_var()
                self._app.font_manager.pop_font()
            self._body_scroll = imgui.get_scroll_y()
            if body_key == (self.session.route, self.session.step):
                self._chapter_scroll[body_key] = self._body_scroll
        finally:
            self._end_panel("##CustomizationBody")
        if self._preview_column:
            imgui.same_line(spacing=gap)
            self._begin_panel("##CustomizationPreview", (preview_width, height), navigation_unit, plate=True)
            assert self._app is not None
            self._app.font_manager.push_content_font(16.0 * unit)
            imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (10.0 * unit, self._density_gap * unit))
            try:
                self._draw_preview(unit)
            finally:
                imgui.pop_style_var()
                self._app.font_manager.pop_font()
                self._end_panel("##CustomizationPreview")

    def _draw_body_choices(self, unit: float, body_pos: tuple[float, float], body_size: tuple[float, float]) -> None:
        assert self.session is not None
        if not self._completed:
            index = min(self.session.step, len(route_steps(self.session.route)) - 1)
            chapter = route_steps(self.session.route)[index]
            title, detail, _icon = CHAPTER_LABELS[chapter]
            self._heading(_T(title), unit, 21.0)
            self._paragraph(_T(detail), self._palette.text_muted)
            fields = chapter_fields(self.session.route, chapter)
            for key in fields:
                if self._jump_field == key:
                    imgui.set_scroll_here_y(0.0)
                    self._jump_field = ""
                start_y = imgui.get_cursor_screen_pos()[1]
                duplicate_detail = len(fields) == 1 and STAGES[key].detail == detail
                self._draw_stage(STAGES[key], unit, show_detail=not duplicate_detail)
                self._visible_groups[key] = (start_y, imgui.get_cursor_screen_pos()[1])
                if not self._preview_column:
                    self._draw_inline_preview(key, unit)
                imgui.dummy((0, 12.0 * unit))
            if is_review_step(self.session.route, self.session.step):
                self._draw_summary(unit)
            self._follow_visible_group(body_pos[1], body_pos[1] + body_size[1])
        if self._message:
            self._paragraph(_T(self._message), self._palette.danger if self._message_error else self._palette.text_muted)

    @staticmethod
    def _group_for_field(key: str) -> str:
        return {"sound_theme": "sound_enabled", "feedback_muted": "review", "corner_smoothing": "ui_corner_style", "ui_scale_mode": "ui_scale_percent",
                "activity_narration_volume": "activity_narration_sound_mode",
                "activity_narration_sound_frequency": "activity_narration_sound_mode",
                "activity_narration_completion_sound": "activity_narration_frequency",
                "activity_narration_completion_volume": "activity_narration_frequency"}.get(key, key)

    def _draw_inline_preview(self, key: str, unit: float) -> None:
        active = self._group_for_field(self._focused_key) == key
        expanded = self._inline_preview_open and active
        if self._button("expand_preview:" + key, _T("Hide preview") if expanded else _T("Show linked preview"),
                        0.0, unit, icon="image", color=self._palette.blue):
            self._focus_group(key)
            self._inline_preview_open = not expanded
            expanded = self._inline_preview_open
        if expanded:
            self._draw_preview(unit, compact=True)

    def _follow_visible_group(self, top: float, bottom: float) -> None:
        if not self._preview_column:
            return
        parent = self._group_for_field(self._focused_key)
        current = self._visible_groups.get(parent)
        if current is None or (current[1] > top and current[0] < bottom):
            self._follow_candidate = ""
            return
        visible = [(key, min(end, bottom) - max(start, top))
                   for key, (start, end) in self._visible_groups.items() if end > top and start < bottom]
        if not visible:
            return
        candidate = max(visible, key=lambda item: item[1])[0]
        if candidate != self._follow_candidate:
            self._follow_candidate, self._follow_started = candidate, imgui.get_time()
        elif imgui.get_time() - self._follow_started >= .35:
            self._focus_group(candidate)

    def _draw_preview(self, unit: float, *, compact: bool = False) -> None:
        assert self.session is not None
        key = self._focused_key
        review = is_review_step(self.session.route, self.session.step)
        snapshot = build_preview_snapshot(self.session, key, source=self._preview_source,
                                          categories=self._categories, review=review)
        title = STAGES[key].title if key in STAGES else "Review preferences" if key == "review" else self._field_label(key)
        self._heading(_T("Preview: {subject}").format(subject=_T(title)), unit)
        width = max(1.0, imgui.get_content_region_avail()[0])
        half = max(1.0, (width - 8.0 * unit) / 2.0)
        sources = (("current", "First-install defaults"), ("draft", "Simulation choices")) if self._simulation else (("current", "Current settings"), ("draft", "To be applied"))
        for index, (source, label) in enumerate(sources):
            if index:
                imgui.same_line(spacing=8.0 * unit)
            if self._button("preview_source:" + source, _T(label), half, unit,
                            selected=self._preview_source == source, color=self._palette.blue):
                self._stop_preview()
                self._preview_source = source
        appearance = key in {"ui_theme", "ui_corner_style", "corner_smoothing", "corner_radius_scale",
                             "ui_scale_percent", "ui_scale_mode", "settings_density"}
        if appearance:
            self._paragraph(_T("Appearance updates here. This example shows it in your workspace."), self._palette.text_muted)
        if appearance or key == "review":
            if self._button("preview_sample", _T({"conversation": "Conversation sample", "image": "Image workspace sample", "settings": "Settings sample"}[self._preview_sample]),
                            0.0, unit, icon="image", color=self._palette.blue):
                samples = ("conversation", "image", "settings")
                self._preview_sample = samples[(samples.index(self._preview_sample) + 1) % len(samples)]
        lo = tuple(imgui.get_cursor_screen_pos())
        height = 400.0 * unit
        hi = (lo[0] + width, lo[1] + height)
        body_font = imgui.get_font()
        self._push_bold(17.0 * unit)
        title_font = imgui.get_font()
        self._pop_bold()
        elapsed = None
        if (self._motion_duration > 0 and not snapshot.values.get("ui_reduce_motion", False)
                and snapshot.values.get("ui_effects_profile") != "LOW"):
            seconds = imgui.get_time() - self._motion_started
            if 0.0 <= seconds < self._motion_duration:
                elapsed = seconds
        # The surrounding controls already demonstrate appearance and size;
        # keep the side panel focused on a real conversation/image/settings use.
        scene_snapshot = replace(snapshot, scene="theme") if appearance else snapshot
        scene_unit = self._presentation_unit(snapshot.values, self._app.screen_scale) if self._app is not None else unit
        scene = draw_preview_scene(scene_snapshot, key, width, height, scene_unit, body_font=body_font,
                           title_font=title_font, sample=self._preview_sample, animation_elapsed=elapsed,
                           automatic_scale_percent=self._automatic_scale_percent, view_scale=self._view_ui_scale,
                           operation_confirmation_pending=(snapshot.source == "draft"
                               and (not snapshot.review or "sound" in snapshot.categories)
                               and self._sound_choice_pending()))
        self.control_rects["workspace_preview"] = (lo, hi)
        imgui.dummy((width, height + 8.0 * unit))
        if scene.clipped:
            self._paragraph(_T("The fixed viewport shows only part of this larger layout."), self._palette.text_muted)
        if review:
            self._paragraph(_T("This result includes only the categories selected below."), self._palette.text_muted)
        if key == "settings_density":
            self._paragraph(_T("Density changes the spacing here and in Settings."), self._palette.text_muted)
        if key == "customization_direction" and self.session.manual_keys:
            self._paragraph(_T("Your manual choices are kept in this combination."), self._palette.text_muted)
        if key in self.session.suggestions:
            self._paragraph(_T("The random suggestion is not included until you adopt it."), self._palette.warning)
        audio_keys = {"sound_enabled", "feedback_task_sounds_enabled", "sound_volume", "activity_narration_mode",
                      "activity_narration_sound_mode", "activity_narration_frequency", "activity_narration_volume",
                      "activity_narration_sound_frequency", "activity_narration_completion_sound", "activity_narration_completion_volume", "feedback_muted"}
        if key in audio_keys:
            self._draw_audio_actions(key, unit)
        elif snapshot.scene == "effects":
            if self._button("motion_demo", _T("Play a short demo"), 0.0, unit, icon="video"):
                self._animate("demo", 1.5)
            if snapshot.values.get("ui_reduce_motion", False) or snapshot.values.get("ui_effects_profile") == "LOW":
                self._paragraph(_T("Reduced motion is respected. This preview stays still."), self._palette.text_muted)

    def _draw_audio_actions(self, key: str, unit: float) -> None:
        if self._audio.active:
            if self._button("stop_audio", _T("Stop preview"), 0.0, unit, icon="close"):
                self._stop_preview()
        kind = ("task_success" if key == "feedback_task_sounds_enabled" else
                "completion" if key in {"activity_narration_completion_sound", "activity_narration_completion_volume"} else
                "click" if key in {"sound_enabled", "sound_volume", "feedback_muted"} else "speech")
        if self._button("sound_preview", _T("Simulate selected settings"), 0.0, unit, icon="tasks", color=self._palette.teal):
            self._request_audio(kind)
        if kind == "task_success":
            if self._button("failure_preview", _T("Simulate failure"), 0.0, unit, icon="warning"):
                self._request_audio("task_failure")
            if self._button("waiting_preview", _T("Simulate waiting"), 0.0, unit, icon="more"):
                self._request_audio("task_waiting")
        if self._button("sample_preview", _T("Listen to sample (without enabling)"), 0.0, unit, icon="tasks"):
            self._request_audio(kind, sample=True)
        if self._audio.status.reason:
            self._paragraph(_T(self._audio.status.reason), self._palette.text_muted)

    def _draw_stage(self, stage: Stage, unit: float, *, show_detail: bool = True) -> None:
        assert self.session is not None
        palette = self._palette
        width = imgui.get_content_region_avail()[0]
        dice_width = min(width, self._button_natural_width(_T("Random"), unit, has_icon=True))
        label_width = max(1.0, width - dice_width - 10.0 * unit)
        minimum_title = max(150.0 * unit, self._longest_word_width(_T(stage.title), unit))
        if label_width >= minimum_title:
            imgui.begin_group()
            self._push_bold(16.0 * unit)
            try:
                imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + label_width)
                imgui.text(_T(stage.title))
                imgui.pop_text_wrap_pos()
            finally:
                self._pop_bold()
            imgui.end_group()
            imgui.same_line(offset_from_start_x=imgui.get_cursor_pos_x() + label_width + 10.0 * unit)
            self._draw_dice(stage.key, unit, width=dice_width)
        else:
            self._heading(_T(stage.title), unit)
            self._draw_dice(stage.key, unit)
        if show_detail:
            self._paragraph(_T(stage.detail), palette.text_muted)
        self._draw_suggestion(stage.key, unit)
        self._draw_options(stage, unit)
        if stage.key == "sound_enabled" and self.session.draft["sound_theme"] != "none":
            self._paragraph(_T("Sound pack: {name} · change it later in Sound settings").format(
                name=self._display_value("sound_theme", self.session.draft["sound_theme"])), palette.text_muted)
        if stage.key == "sound_volume":
            self._draft_slider("sound_volume", "Sound effects volume", 0.0, 5.0, unit)
        if stage.key == "activity_narration_sound_mode":
            self._draft_slider("activity_narration_volume", "Character voice volume", 0.0, 1.0, unit)
            self._heading(_T("Character sound frequency"), unit)
            self._draw_options(Stage("activity_narration_sound_frequency", "", "", (
                Option("KEY", "Key moments", "Start, waiting, completion and failure", "tasks"),
                Option("STANDARD", "Standard", "Key moments and spaced ordinary lines", "more"),
                Option("ALL", "Every subtitle", "Follow every eligible subtitle", "cards"))), unit)
        if stage.key == "activity_narration_frequency":
            changed, enabled = self._toggle("completion_sound", _T("Completion short sound"),
                                            bool(self.session.draft["activity_narration_completion_sound"]), unit)
            if changed:
                self._choose("activity_narration_completion_sound", enabled)
            self._draft_slider("activity_narration_completion_volume", "Completion sound volume", 0.0, 1.0, unit)
        if stage.key == "ui_corner_style" and self.session.draft["ui_corner_style"] == "SOFT":
            self._draft_slider("corner_smoothing", "Corner smoothing", 0, 100, unit, integer=True)
        if stage.key == "ui_scale_percent":
            automatic = self.session.draft.get("ui_scale_mode") == "AUTO"
            if self._button("automatic_scale", _T("Automatic scale"), 0.0, unit, selected=automatic, icon="fit", color=palette.gold):
                self._choose("ui_scale_mode", "AUTO")
                self.session.suggestions.pop("ui_scale_percent", None)
            self._draft_slider("ui_scale_percent", "Custom UI size (%)", 60, 400, unit, integer=True)
            self._paragraph(_T("Release to resize the choices. Navigation stays within reach."), palette.text_muted)
        if (stage.key == "activity_narration_sound_mode" and self.session.draft.get(stage.key) != "OFF"
                and (self.session.draft.get("activity_narration_mode") == "OFF"
                     or self.session.draft.get("activity_narration_frequency") == "OFF")):
            self._paragraph(_T("Automatic narration is off. Enable commentary and its frequency to hear character speech during tasks."), palette.warning)

    def _draft_slider(self, key: str, label: str, lower: float, upper: float, unit: float,
                      *, integer: bool = False) -> None:
        assert self.session is not None
        self._paragraph(_T(label), self._palette.text)
        imgui.set_next_item_width(max(1.0, imgui.get_content_region_avail()[0]))
        if integer:
            changed, value = imgui.slider_int("##CustomizeValue:" + key, int(self.session.draft[key]), int(lower), int(upper))
        else:
            changed, value = imgui.slider_float("##CustomizeValue:" + key, float(self.session.draft[key]), lower, upper)
        self._record("slider:" + key)
        if imgui.is_item_focused() or imgui.is_item_active():
            self._focus_group(key)
        if changed:
            self._choose(key, value, checkpoint=False)
        if imgui.is_item_deactivated_after_edit():
            self._checkpoint()
            self._audition_choice(key, self.session.draft[key])

    def _draw_dice(self, key: str, unit: float, *, width: float = 0.0) -> None:
        if self._button("roll:" + key, _T("Random"), width, unit, dice=True, accent=True):
            self._roll(key)

    @staticmethod
    def _card_text_width(width: float, unit: float) -> tuple[float, float]:
        marker = 64.0 * unit if width >= 340.0 * unit else 32.0 * unit
        return max(1.0, width - 81.0 * unit - marker), marker

    def _push_detail(self, unit: float) -> None:
        if self._app is not None:
            self._app.font_manager.push_content_font(14.0 * unit)
        else:
            imgui.push_font(None, 14.0 * unit)

    def _draw_options(self, stage: Stage, unit: float) -> None:
        assert self.session is not None
        width = imgui.get_content_region_avail()[0]
        columns = 1 if stage.key == "ui_theme" else card_columns(width, unit)
        gap = self._density_gap * unit
        card_width = max(1.0, (width - gap * (columns - 1)) / columns)
        content_width, _marker = self._card_text_width(card_width, unit)
        for offset in range(0, len(stage.options), columns):
            row = stage.options[offset:offset + columns]
            self._push_bold(17.0 * unit)
            try:
                titles = [self._measure(_T(option.label), content_width)[1] for option in row]
            finally:
                self._pop_bold()
            self._push_detail(unit)
            try:
                details = [self._measure(_T(option.detail), content_width)[1] if option.detail else 0.0 for option in row]
            finally:
                imgui.pop_font()
            height = max(76.0 * unit, max((18.0 + self._density_gap) * unit + title + (5.0 * unit + detail if detail else 0.0)
                                         for title, detail in zip(titles, details)))
            for index, option in enumerate(row):
                if index:
                    imgui.same_line(spacing=gap)
                if self._option(stage.key, option, (card_width, height), unit):
                    self._choose(stage.key, option.value)

    def _option(self, key: str, option: Option, size: tuple[float, float], unit: float) -> bool:
        assert self.session is not None
        palette = self._palette
        selected = selected_value(key, self.session.draft) == option.value
        pending = self.session.suggestions.get(key) == option.value and key in self.session.suggestions
        ident = "option:" + key + ":" + str(option.value)
        clicked, lo, hi, hovered, active, focused = self._hit(ident, size)
        if clicked or focused:
            self._focus_group(key)
        if not imgui.is_item_visible():
            return clicked
        fill = semantic_color(key, palette) if selected else palette.surface_hovered if hovered else palette.surface_raised
        if active:
            fill = pressed_color(fill)
        dl = imgui.get_window_draw_list()
        self._plate(lo, hi, fill, 11.0 * unit, unit, emphasized=selected, focused=focused)
        pad = 14.0 * unit
        art_lo, art_hi = (lo[0] + pad, lo[1] + 18.0 * unit), (lo[0] + 52.0 * unit, lo[1] + 56.0 * unit)
        if key in {"ui_theme", "customization_direction"}:
            theme = DIRECTION_THEMES[str(option.value)] if key == "customization_direction" else str(option.value)
            self._theme_swatch(theme, art_lo, art_hi, unit)
        else:
            draw_centered_icon(dl, art_lo, art_hi, material_icon(option.icon), (32.0 * unit, 32.0 * unit), palette.text)
        text_x = lo[0] + 67.0 * unit
        text_width, marker = self._card_text_width(size[0], unit)
        self._push_bold(17.0 * unit)
        try:
            y = self._text_at(_T(option.label), (text_x, lo[1] + pad), text_width, palette.text) + 5.0 * unit
        finally:
            self._pop_bold()
        if option.detail:
            self._push_detail(unit)
            try:
                detail_color = palette.text if selected and semantic_color(key, palette) == palette.gold else (1.0, 1.0, 1.0, .78)
                self._text_at(_T(option.detail), (text_x, y), text_width, detail_color)
            finally:
                imgui.pop_font()
        if selected:
            extent = min(marker, size[1] - 20.0 * unit)
            mark_lo = (hi[0] - marker - 8.0 * unit, lo[1] + 10.0 * unit)
            mark_hi = (mark_lo[0] + extent, mark_lo[1] + extent)
            dl.push_clip_rect(lo, hi, True)
            draw_centered_icon(dl, mark_lo, mark_hi, material_icon("tasks"), (extent, extent),
                               (1.0, 1.0, 1.0, .12 if marker >= 48.0 * unit else .22))
            dl.pop_clip_rect()
        if pending:
            self._dashed_frame(dl, lo, hi, palette.warning, unit)
        return clicked

    @staticmethod
    def _theme_swatch(theme: str, lo: tuple[float, float], hi: tuple[float, float], unit: float) -> None:
        bg, surface, accent, _text = _PREVIEW_COLORS.get(theme, _PREVIEW_COLORS["neon"])
        dl = imgui.get_window_draw_list()
        dl.add_rect_filled(lo, hi, imgui.get_color_u32(solid_preview(bg)), 4.0 * unit)
        w, h = hi[0] - lo[0], hi[1] - lo[1]
        dl.add_rect_filled((lo[0] + w * .12, lo[1] + h * .14), (lo[0] + w * .35, hi[1] - h * .14),
                           imgui.get_color_u32(solid_preview(surface, solid_preview(bg))), 1.0 * unit)
        for row in range(3):
            y = lo[1] + h * (.14 + .27 * row)
            dl.add_rect_filled((lo[0] + w * .46, y), (hi[0] - w * .12, y + h * .12),
                               imgui.get_color_u32(solid_preview(accent if row == 0 else surface, solid_preview(bg))), 1.0 * unit)

    def _draw_suggestion(self, key: str, unit: float) -> None:
        assert self.session is not None
        palette = self._palette
        if key == "ui_theme" and self.session.draft.get("customization_profession") != "NONE":
            recommended = DIRECTION_THEMES.get(self.session.recommendation(), "neon")
            self._paragraph(_T("Recommended for your use: {choice}").format(choice=_T(option_label(key, recommended))), palette.text_muted)
        if key not in self.session.suggestions:
            return
        self._paragraph(_T("Random suggestion: {choice} · not selected").format(
            choice=_T(option_label(key, self.session.suggestions[key]))), palette.warning)
        self._paragraph(_T("Continue keeps your current choice. Adopt this suggestion to change it."), palette.text_muted)
        if self._button("adopt:" + key, _T("Use this suggestion"), 0.0, unit, icon="tasks", selected=True):
            self._adopt(key)

    def _request_audio(self, kind: str, *, sample: bool = False, live: bool = False) -> None:
        assert self.session is not None
        self._stop_audio()
        snapshot = build_preview_snapshot(self.session, self._focused_key, source="draft" if live else self._preview_source,
            categories=self._categories, review=is_review_step(self.session.route, self.session.step))
        self._click_requested = False
        serial = self._audio_serial
        def play(_context: None = None) -> None:
            if serial != self._audio_serial or not self.visible:
                return
            voice = self._preferences.activity_narration_voice if self._preferences is not None and not self._simulation else "AUTO"
            softness = self._preferences.activity_narration_softness if self._preferences is not None and not self._simulation else .5
            self._preview_active = self._audio.start(kind, snapshot.values, sample=sample,
                text=_T("The local preview is ready."), voice=voice, softness=softness).active
        if self._app is not None:
            self._app.schedule_action(play)
        else:
            play()

    def _stop_preview(self) -> None:
        self._motion_duration = 0.0
        self._stop_audio()

    def _stop_audio(self) -> None:
        self._preview_requested = False
        self._audio_serial += 1
        self._audio.stop()
        self._preview_active = False

    def _toggle(self, ident: str, label: str, value: bool, unit: float) -> tuple[bool, bool]:
        clicked = self._button(ident, label, 0.0, unit, selected=value,
                               icon="tasks" if value else "more", color=self._palette.teal)
        return clicked, not value if clicked else value

    def _draw_summary(self, unit: float) -> None:
        assert self.session is not None
        palette = self._palette
        self._heading(_T("Your OS, your combination"), unit, 19.0)
        self._paragraph(_T("Only confirmed choices are applied. Unused dice suggestions are excluded."), palette.text_muted)
        if self._button("preview_final", _T("Preview final combination"), 0.0, unit, icon="image", color=palette.blue):
            self._focus_group("review")
            self._inline_preview_open = True
        keys = self._summary_keys()
        changed = [key for key in keys if self._field_changed(key)]
        unchanged = [key for key in keys if key not in changed]
        if not changed:
            self._paragraph(_T("No changes yet. Your current settings will be kept."), palette.text_muted)
        for key in changed:
            old, new = self.session.current[key], self.session.draft[key]
            value = self._summary_value(key, self.session.current) + " → " + self._summary_value(key, self.session.draft)
            self._heading(_T(self._field_label(key)), unit)
            self._paragraph(value, palette.text)
            if FIELDS[key].category not in self._categories:
                self._paragraph(_T("This category is excluded; the current value will be kept."), palette.warning)
            if self._button("edit:" + key, _T("Edit"), 0.0, unit, icon="edit", color=palette.blue):
                self._edit_field(key)
        if self._button("show_unchanged", _T("Keep current settings ({count})").format(count=len(unchanged)),
                        0.0, unit, icon="more"):
            self._show_unchanged = not self._show_unchanged
        if self._show_unchanged:
            for key in unchanged:
                self._paragraph(_T(self._field_label(key)) + " · " + self._summary_value(key, self.session.current), palette.text_muted)
        if not self._simulation and self._preferences is not None and self.session.has_conflict(self._preferences):
            self._paragraph(_T("Preferences changed in another window; review the latest values before applying"), palette.warning)
            if self._button("rebase", _T("Keep my edits and review the latest settings"), 0.0, unit, icon="image_edit_redo"):
                self._stop_preview()
                self.session.rebase(self._preferences)
                self._message, self._message_error = "Latest settings loaded. Review your choices, then apply.", False
                self._checkpoint()
        imgui.separator()
        self._heading(_T("Apply only these categories"), unit)
        for key, label in _CATEGORY_LABELS:
            changed, checked = self._toggle("category:" + key, _T(label), key in self._categories, unit)
            if changed:
                self._stop_preview()
                self._focus_group("review")
                if checked:
                    self._categories.add(key)
                else:
                    self._categories.discard(key)
        changed, muted = self._toggle("feedback_mute", _T("Mute all automatic feedback"), bool(self.session.draft.get("feedback_muted", False)), unit)
        if changed:
            self._choose("feedback_muted", muted)
        self._paragraph(_T("Mute includes interface sounds, task tones and character speech. Your intentional media playback has separate controls."), palette.text_muted)
        if not self._preview_column:
            self._draw_inline_preview("review", unit)

    @staticmethod
    def _summary_keys() -> tuple[str, ...]:
        derived = {"ui_pre_scale", "ui_scale_mode", "activity_island_reduce_motion"}
        return tuple(STAGES) + tuple(key for key in FIELDS if key not in STAGES and key not in derived)

    def _field_changed(self, key: str) -> bool:
        assert self.session is not None
        if key == "ui_scale_percent":
            return self._summary_value(key, self.session.current) != self._summary_value(key, self.session.draft)
        return self.session.current[key] != self.session.draft[key]

    def _summary_value(self, key: str, values: Mapping[str, Choice]) -> str:
        if key == "ui_scale_percent":
            return (_T("Automatic scale") if values["ui_scale_mode"] == "AUTO"
                    else f"{float(values['ui_pre_scale']) * 200:g}%")
        return self._display_value(key, values[key])

    @staticmethod
    def _field_label(key: str) -> str:
        if key in STAGES:
            return STAGES[key].title
        return {"sound_theme": "Sound pack", "activity_narration_volume": "Character voice volume", "activity_narration_sound_frequency": "Character sound frequency",
                "activity_narration_completion_sound": "Completion short sound", "activity_narration_completion_volume": "Completion sound volume",
                "corner_smoothing": "Corner smoothing", "corner_radius_scale": "Corner radius", "ui_scale_mode": "Automatic scale",
                "ui_pre_scale": "UI scale", "feedback_muted": "Mute all automatic feedback", "activity_celebration": "Completion celebration",
                "activity_narration_tone": "Commentary tone", "ui_reduce_motion": "Reduce motion",
                "activity_island_reduce_motion": "Reduce activity island motion", "auto_open_subagent_windows": "Open subagent windows automatically"}.get(key, key)

    @staticmethod
    def _display_value(key: str, value: Choice) -> str:
        if isinstance(value, bool):
            return _T("On" if value else "Off")
        labels = {
            "sound_theme": {"none": "No sound pack", "01WindMira": "WindMira · Suya", "02Warden": "Warden", "03Aesira R37": "Aesira R37"},
            "activity_narration_sound_frequency": {"KEY": "Key moments", "STANDARD": "Standard", "ALL": "Every subtitle"},
            "activity_narration_tone": {"PROFESSIONAL": "Professional", "LIVELY": "Lively", "ENERGETIC": "Energetic"},
            "activity_celebration": {"OFF": "Off", "LIGHT": "Light", "STANDARD": "Standard", "MILESTONE": "Milestones"},
            "ui_scale_mode": {"AUTO": "Automatic scale", "CUSTOM": "Custom"},
        }
        if key in labels and value in labels[key]:
            return _T(labels[key][value])
        return _T(option_label(key, value))

    def _draw_footer(self, app: AIStudio, unit: float) -> None:
        assert self.session is not None
        width = max(1.0, imgui.get_content_region_avail()[0])
        gap = 8.0 * unit
        show_icons = width >= 300.0 * unit
        # At narrow widths use two lines rather than truncate the exit action.
        if width < 480.0 * unit:
            if self._button("later", _T("Set up later") if self._first_run else _T("Cancel"), width, unit, icon="close"):
                self.close(defer=self._first_run)
            width = max(1.0, imgui.get_content_region_avail()[0])
            each = max(1.0, (width - gap) / 2)
        else:
            each = max(1.0, (width - 2 * gap) / 3)
            if self._button("later", _T("Set up later") if self._first_run else _T("Cancel"), each, unit, icon="close"):
                self.close(defer=self._first_run)
            imgui.same_line(spacing=gap)
        if self._button("back", _T("Back"), each, unit, icon="back" if show_icons else "", enabled=self.session.step > 0):
            self._navigate(-1)
        imgui.same_line(spacing=gap)
        review = is_review_step(self.session.route, self.session.step)
        conflict = review and not self._simulation and self._preferences is not None and self.session.has_conflict(self._preferences)
        if self._button("apply" if review else "next", _T("Complete simulation" if self._simulation else "Apply choices") if review else _T("Next"), each, unit, selected=True, icon=("tasks" if review else "enter") if show_icons else "", enabled=not self._applying and not conflict and (not review or bool(self._categories))):
            if review:
                # RNA theme/scale callbacks must run outside an active draw stack.
                self._applying = True
                app.schedule_action(lambda _context: self._apply())
            else:
                self._navigate(1)

    def _footer_height(self, width: float, unit: float) -> float:
        narrow = width < 480.0 * unit
        gap = 8.0 * unit
        count = 2 if narrow else 3
        each = max(1.0, (width - gap * (count - 1)) / count)
        labels = ("Set up later" if self._first_run else "Cancel", "Back", "Complete simulation" if self._simulation else "Apply choices", "Next")
        self._push_bold(16.0 * unit)
        try:
            height = max(self._button_height(_T(label), each, unit, width >= 300.0 * unit) for label in labels)
            if narrow:
                height += self._button_height(_T(labels[0]), width, unit, True) + 10.0 * unit
        finally:
            self._pop_bold()
        return height + 25.0 * unit

    def _button_natural_width(self, label: str, unit: float, *, has_icon: bool = False) -> float:
        """Measure the exact Bold face/scale used by _button, never a guessed cap."""
        self._push_bold(16.0 * unit)
        try:
            text_width = self._measure(label, 100000.0)[0]
        finally:
            self._pop_bold()
        return text_width + (28.0 + (31.0 if has_icon else 0.0)) * unit

    def _longest_word_width(self, label: str, unit: float) -> float:
        # CJK can wrap at glyph boundaries; whitespace-separated labels should
        # have enough room for their longest word before arranging beside dice.
        words = label.split() if " " in label else tuple(label)
        self._push_bold(16.0 * unit)
        try:
            return max((self._measure(word, 100000.0)[0] for word in words), default=0.0)
        finally:
            self._pop_bold()

    def _button_height(self, label: str, width: float, unit: float, has_icon: bool) -> float:
        text_width = max(1.0, width - 26.0 * unit - (31.0 * unit if has_icon else 0.0))
        return max(44.0 * unit, self._measure(label, text_width)[1] + 20.0 * unit)

    def _button(self, ident: str, label: str, width: float, unit: float, *, selected: bool = False,
                icon: str = "", dice: bool = False, accent: bool = False, enabled: bool = True,
                color: Color | None = None, hover_color: Color | None = None) -> bool:
        palette = self._palette
        width = max(1.0, width if width > 0 else imgui.get_content_region_avail()[0])
        extent = 23.0 * unit if icon or dice else 0.0
        pad = 13.0 * unit
        text_width = max(1.0, width - pad * 2 - (extent + 8.0 * unit if extent else 0))
        self._push_bold(16.0 * unit)
        imgui.begin_disabled(not enabled)
        try:
            text_height = self._measure(label, text_width)[1]
            height = self._button_height(label, width, unit, bool(icon or dice))
            clicked, lo, hi, hovered, active, focused = self._hit(ident, (width, height))
            if imgui.is_item_visible():
                fill = palette.gold if dice or accent else (color or palette.accent) if selected else palette.surface_raised
                if hovered:
                    fill = hover_color or (fill if selected or dice or accent else palette.surface_hovered)
                if active:
                    fill = pressed_color(fill)
                if not enabled:
                    fill = palette.surface
                foreground = palette.text if enabled else palette.text_disabled
                self._plate(lo, hi, fill, 11.0 * unit, unit, emphasized=selected or accent, focused=focused)
                left = lo[0] + pad
                if extent:
                    icon_lo, icon_hi = (left, lo[1]), (left + extent, hi[1])
                    if dice:
                        self._dice(icon_lo, icon_hi, foreground, fill, unit, 0.0)
                    else:
                        draw_centered_icon(imgui.get_window_draw_list(), icon_lo, icon_hi,
                                           material_icon(icon), (extent, extent), foreground)
                    left += extent + 8.0 * unit
                self._text_at(label, (left, lo[1] + (height - text_height) * .5), text_width, foreground)
            return clicked and enabled
        finally:
            imgui.end_disabled()
            self._pop_bold()

    def _push_bold(self, size: float) -> None:
        if self._app is not None:
            self._app.font_manager.push_bold_font(size)
        else:
            imgui.push_font(None, size)
        self._bold_active = True

    def _pop_bold(self) -> None:
        imgui.pop_font()
        self._bold_active = False

    def _heading(self, text: str, unit: float, size: float = 16.0) -> None:
        self._push_bold(size * unit)
        try:
            self._paragraph(text, self._palette.text)
        finally:
            self._pop_bold()

    def _hit(self, ident: str, size: tuple[float, float]) -> tuple[bool, tuple[float, float], tuple[float, float], bool, bool, bool]:
        # Real ImGui buttons preserve Tab/Enter navigation and focus ownership;
        # custom painting stays silent on hover. Click feedback uses this
        # wizard's detached audio policy after all selection changes settle.
        for col in (imgui.Col.BUTTON, imgui.Col.BUTTON_HOVERED, imgui.Col.BUTTON_ACTIVE):
            imgui.push_style_color(col, (0.0, 0.0, 0.0, 0.0))
        try:
            clicked = imgui.button("##Customize:" + ident, size)
        finally:
            imgui.pop_style_color(3)
        self._record(ident)
        if clicked and not ident.startswith(("roll:", "preview_", "sound_preview", "sample_preview",
                                             "failure_preview", "waiting_preview", "stop_audio")):
            self._click_requested = True
        lo, hi = self.control_rects[ident]
        return clicked, lo, hi, imgui.is_item_hovered(), imgui.is_item_active(), imgui.is_item_focused()

    def _record(self, ident: str) -> None:
        self.control_rects[ident] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    @staticmethod
    def _paragraph(text: str, color: Color) -> None:
        imgui.push_style_color(imgui.Col.TEXT, color)
        imgui.text_wrapped(text)
        imgui.pop_style_color()

    def _text_at(self, text: str, pos: tuple[float, float], width: float, color: Color) -> float:
        imgui.get_window_draw_list().add_text(imgui.get_font(), imgui.get_font_size(), pos,
                                             imgui.get_color_u32(color), text, max(1.0, width))
        return pos[1] + self._measure(text, max(1.0, width))[1]

    def _measure(self, text: str, width: float) -> tuple[float, float]:
        key = (text, round(width, 2), imgui.get_font_size(), self._bold_active)
        result = self._metrics.get(key)
        if result is None:
            result = tuple(imgui.calc_text_size(text, wrap_width=max(1.0, width)))
            if len(self._metrics) >= 512:
                self._metrics.clear()
            self._metrics[key] = result
        return result

    def _plate(self, lo: tuple[float, float], hi: tuple[float, float], fill: Color, radius: float,
               unit: float, *, emphasized: bool = False, active: bool = False, focused: bool = False) -> None:
        dl = imgui.get_window_draw_list()
        # Genesis uses a solid rounded plate, without a thick lower lip. Blend
        # the subtle white rim in advance instead of introducing alpha layers.
        fill = pressed_color(fill) if active else fill
        rim = tuple(channel + (1.0 - channel) * (.3 if emphasized else .16) for channel in fill[:3]) + (1.0,)
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), radius, target="controls")
        if self._palette is not PALETTE:
            draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(rim), radius, max(1.0, 1.5 * unit), target="controls")
        if focused:
            draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(self._palette.text), radius,
                             max(1.0, 2.5 * unit), target="controls")

    @staticmethod
    def _dashed_frame(dl: imgui.DrawList, lo: tuple[float, float], hi: tuple[float, float], color: Color, unit: float) -> None:
        col = imgui.get_color_u32(color)
        dash, gap, inset = 7.0 * unit, 5.0 * unit, 2.0 * unit
        x = lo[0] + 16.0 * unit
        while x < hi[0] - 16.0 * unit:
            end = min(hi[0] - 16.0 * unit, x + dash)
            for y in (lo[1] + inset, hi[1] - inset):
                dl.add_line((x, y), (end, y), col, max(1.0, 2.0 * unit))
            x += dash + gap
        y = lo[1] + 16.0 * unit
        while y < hi[1] - 16.0 * unit:
            end = min(hi[1] - 16.0 * unit, y + dash)
            for x in (lo[0] + inset, hi[0] - inset):
                dl.add_line((x, y), (x, end), col, max(1.0, 2.0 * unit))
            y += dash + gap

    @staticmethod
    def _dice(lo: tuple[float, float], hi: tuple[float, float], color: Color, background: Color, unit: float, pulse: float) -> None:
        dl = imgui.get_window_draw_list()
        cx, cy = (lo[0] + hi[0]) * .5, (lo[1] + hi[1]) * .5 - pulse * 3.0 * unit
        half = min(10.0 * unit, (hi[0] - lo[0]) * .45)
        # A filled die with knocked-out pips follows the requested solid icon language.
        dl.add_rect_filled((cx - half, cy - half), (cx + half, cy + half), imgui.get_color_u32(color), 3.0 * unit)
        for x, y in ((-.48,-.48),(.48,-.48),(0,0),(-.48,.48),(.48,.48)):
            dl.add_circle_filled((cx + x * half, cy + y * half), max(1.0, 1.25 * unit), imgui.get_color_u32(background))
