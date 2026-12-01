"""Native commission desk and coach, using Genesis' framed conversation language."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Iterator
import re

from slimgui import imgui

from ...i18n import _T
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX
from ...i18n.translations.training import STATUS_CONTEXT as TRAINING_STATUS_TCTX
from ...logger import logger
from ...utils import get_pref
from ..gui.app.themes import get_theme
from ..gui.app.style_scopes import push_shell_window
from ..gui.display_scale import ui_unit
from ..gui.agent_marks import ripple
from ..gui.components.focus_frame import draw_guide_frame, guide_frame_extent
from ..gui.components.guide_marks import (GuideChipSpec, GuidePointerSpec, draw_guide_chip, draw_guide_pointer,
                                          draw_guide_ripple, guide_chip_size)
from ..gui.effects_policy import animation_time, reduced_motion
from ..gui.guide_motion import (breath, chip_rect, edge_point, float_lift, frame_rect, glide_leg, is_big, path_end,
                                path_point, path_trail, rest_alpha, rest_point, sweep)
from ..gui.controls import Dropdown, control_content_padding, dropdown_style
from ..gui.overlay_manager import OverlayLevel
from ..gui.paint import draw_smooth_rect_filled, draw_smooth_gradient_rect_filled
from ..gui.settings_surfaces import (
    PANEL_BG, SURFACE_BG, SURFACE_EDGE, ACCENT, TEXT, MUTED,
    draw_settings_surface, draw_settings_selection,
)
from ..gui.panel_header import PanelHeaderState, draw_panel_header
from ..gui.material_symbols import material_icon
from ..gui.scene_surfaces import scene_label as _scene_label
from ..gui.texture import ImageData, TexturePool
from ..gui.tooltip import request_item_tooltip
from ..gui.training_journey_layout import (
    JourneyBoardView, JourneyCoachView, JourneyCompletionView, JourneyCourseView, JourneyGoalView, JourneyMediaView, NarrationMaskRhythm, Rect, course_media,
    center_layout, clip_target, progress_fraction,
    coach_narration_clearance, coach_position, highlight_clip_rects, preview_labels,
)
from ..gui.window_bounds import center_pos_in_safe, clamp_pos, get_viewport_safe_rect
from ..training.chapter_catalog import course_display_number
from ..training.native_curriculum import course_identity
from ..training.canvas_course import is_canvas_course

if TYPE_CHECKING:
    from gpu.types import GPUTexture
    from .training_journey import JourneyController


_ASSETS = Path(__file__).resolve().parents[3] / "assets" / "training"
_CHRONICLE_ART = frozenset(("threshold", "sword", "potion", "grove", "camp", "lantern", "emblem", "mascot", "guild"))
_ARTWORK = {name: str(_ASSETS / (name + ".jpg")) for name in ("day", "night", "blockout", "oversized")}
# The restored state is the original daylight scene.
_ARTWORK["corrected"] = _ARTWORK["day"]
_ARTWORK.update({name: str(_ASSETS / "chronicle" / (name + ".jpg")) for name in _CHRONICLE_ART})
_BLACK = (.025, .028, .031, 1.)
_BODY = PANEL_BG
_PANEL = SURFACE_BG
_COURSE_SURFACE = (34 / 255, 34 / 255, 34 / 255, 1.)
_COURSE_CARD = (43 / 255, 43 / 255, 45 / 255, 1.)
_COURSE_HOVER = (49 / 255, 49 / 255, 51 / 255, 1.)
_SELECTED_TEXT = (1., 1., 1., 1.)
_BORDER = SURFACE_EDGE
_TEXT = TEXT
_MUTED = MUTED
_BLUE = ACCENT
_TEAL = (.32, .81, .75, 1.)
_PINK = (.93, .40, .65, 1.)
_WINDOW_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE
                 | imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_COLLAPSE
                 | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_BACKGROUND)
_STATUS = {"not_started": "Ready to begin", "active": "In progress", "paused": "Paused",
           "completed": "Lesson complete", "review_needed": "Review", "skipped": "Skipped", "partial": "Partly practiced"}


def _status_word(status: str) -> str:
    """A course state in the training's own context: "In progress" is a task state elsewhere."""
    return _T(_STATUS.get(status, "Ready to begin"), TRAINING_STATUS_TCTX)


def _completion_color() -> tuple[float, float, float, float]:
    theme = get_theme()
    return theme.palette.success if theme.name == "neon" else _TEAL


class JourneyVisualResources:
    """Three private decoded previews; shared portraits retain the global cache owner.

    Worker threads decode packaged files only. GPU creation and removal happen
    on the drawing/main thread. Closing cancels pending work and drops future
    references so a late decode can never re-register a texture.
    """

    def __init__(self) -> None:
        self._executor: ThreadPoolExecutor | None = None
        self._pending: dict[str, Future[ImageData]] = {}
        self._textures: dict[str, tuple[GPUTexture, int]] = {}
        self._sizes: dict[str, tuple[int, int]] = {}
        self._failed: set[str] = set()
        self.header = PanelHeaderState()
        self.completion_header = PanelHeaderState()
        self.completion_attempt = ""
        self.completion_started = 0.
        self.completion_animation_skipped = False
        self.completion_position: tuple[float, float] | None = None
        self.completion_media = ""
        self.dropdowns: dict[str, Dropdown] = {}
        self.coach_header = PanelHeaderState()
        self.sample_header = PanelHeaderState()
        self.preview_header = PanelHeaderState()
        self.rich_cache: dict[tuple[str, float, float, int, int], tuple[tuple[tuple[str, bool, float], ...], ...]] = {}
        self.motion_key = ""
        self.motion_started = 0.0
        self.motion_quiet_until = 0.0
        self.narration_mask = NarrationMaskRhythm()
        self._control_feedback: dict[str, float] = {}
        self._completion_started: float | None = None
        self.selected_artwork = ""
        self.selected_course = ""
        self.details_open = False
        self.preview_region = 0
        self.saved_open = False
        self.goal_height = 420.
        self.preview_position: tuple[float, float] | None = None
        self.sample_position: tuple[float, float] | None = None

    def texture(self, key: str) -> int | None:
        if key in self._failed:
            return None
        if key not in _ARTWORK:
            path = Path(key)
            if not path.is_absolute() or path.suffix.casefold() not in {".png", ".jpg", ".jpeg", ".webp"}:
                return None
            if key not in self._pending and key not in self._textures:
                # Fixed catalog art has a separate, finite lifetime. Browsing
                # chapters must not consume the slots for result/comparison files.
                dynamic_count = (sum(name not in _ARTWORK for name in self._pending)
                                 + sum(name not in _ARTWORK for name in self._textures))
                if dynamic_count >= 8:
                    return None
        cached = self._textures.get(key)
        if cached is not None:
            texture, texture_id = cached
            if TexturePool.get_tex(texture_id) is not texture:
                TexturePool.push_tex(texture)
            return texture_id
        future = self._pending.get(key)
        if future is None:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="TrainingArtwork")
            self._pending[key] = self._executor.submit(TexturePool.read_image_data, _ARTWORK.get(key, key), 1280)
            return None
        if not future.done():
            return None
        self._pending.pop(key, None)
        try:
            data = future.result()
            if not data.success:
                raise ValueError(data.error or "Training artwork could not be decoded")
            texture = TexturePool.create_texture_from_data(data)
            texture_id = TexturePool.push_tex(texture)
            self._textures[key] = (texture, texture_id)
            self._sizes[key] = (data.width, data.height)
            return texture_id
        except (OSError, RuntimeError, TypeError, ValueError):
            self._failed.add(key)
            logger.exception("Training artwork unavailable: %s", key)
            return None

    def texture_size(self, key: str) -> tuple[int, int]:
        return self._sizes.get(key, (1000, 760))

    def release_previews(self) -> None:
        """Call when the controller closes or replaces an actual result preview."""
        for key in tuple(self._pending):
            if key not in _ARTWORK:
                self._pending.pop(key).cancel()
        for key in tuple(self._textures):
            if key in _ARTWORK:
                continue
            texture, texture_id = self._textures.pop(key)
            if TexturePool.get_tex(texture_id) is texture:
                TexturePool.pop_tex(texture_id)
            self._sizes.pop(key, None)
        self._failed.intersection_update(_ARTWORK)

    def point_again(self) -> None:
        self.motion_started = monotonic()

    def acknowledge_control(self, key: str) -> None:
        """Acknowledge accepted input without claiming its operation succeeded."""
        now = monotonic()
        self._control_feedback = {name: started for name, started in self._control_feedback.items()
                                  if 0. <= now - started < .15}
        self._control_feedback[key] = now

    def control_feedback_alpha(self, key: str, *, reduce_motion: bool = False) -> float:
        started = self._control_feedback.get(key)
        if started is None:
            return 0.
        elapsed = monotonic() - started
        if not 0. <= elapsed < .15:
            self._control_feedback.pop(key, None)
            return 0.
        return 1. if reduce_motion else 1. - animation_time(elapsed) / .15

    def confirm_step(self) -> None:
        """Only the controller's accepted completion observation calls this."""
        self._completion_started = monotonic()

    def completion_alpha(self, *, reduce_motion: bool = False) -> float:
        if self._completion_started is None:
            return 0.
        elapsed = monotonic() - self._completion_started
        if not 0. <= elapsed < .55:
            self._completion_started = None
            return 0.
        return 1. if reduce_motion else min(1., (.55 - animation_time(elapsed)) / .25)

    def completion_entrance(self, *, reduce_motion: bool = False) -> float:
        if self.completion_animation_skipped or reduce_motion:
            return 1.
        elapsed = animation_time(max(0., monotonic() - self.completion_started))
        return min(1., elapsed / .65)

    def close(self) -> None:
        for future in self._pending.values():
            future.cancel()
        self._pending.clear()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        for texture, texture_id in self._textures.values():
            if TexturePool.get_tex(texture_id) is texture:
                TexturePool.pop_tex(texture_id)
        self._textures.clear()
        self._sizes.clear()
        self._failed.clear()
        self.rich_cache.clear()
        self.dropdowns.clear()
        self.header = PanelHeaderState()
        self.coach_header = PanelHeaderState()
        self.sample_header = PanelHeaderState()
        self.preview_header = PanelHeaderState()
        self.motion_key = ""
        self.motion_quiet_until = 0.0
        self.narration_mask = NarrationMaskRhythm()
        self._control_feedback.clear()
        self._completion_started = None
        self.completion_attempt = ""
        self.completion_media = ""
        self.completion_animation_skipped = False
        self.completion_header = PanelHeaderState()

    def dispose(self) -> None:
        self.close()


def _record(journey: JourneyController, key: str) -> None:
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    journey.control_rects[key] = (float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1]))


def _reduced_motion(journey: JourneyController) -> bool:
    return reduced_motion(not journey.motion_enabled or get_pref().activity_island_reduce_motion)


def _click_feedback(journey: JourneyController, key: str, clicked: bool,
                    lo: tuple[float, float], hi: tuple[float, float], unit: float) -> None:
    if clicked:
        journey.visuals.acknowledge_control(key)
    alpha = journey.visuals.control_feedback_alpha(key, reduce_motion=_reduced_motion(journey))
    if alpha:
        draw_smooth_rect_filled(imgui.get_window_draw_list(), lo, hi,
            imgui.get_color_u32((.76, .88, 1., alpha * .22)), 7 * unit, target="controls")


def _box(dl: imgui.ImDrawList, lo: tuple[float, float], hi: tuple[float, float],
         unit: float, *, color: tuple[float, float, float, float] = _PANEL,
         radius: float = 10.0, edge: tuple[float, float, float, float] = _BORDER,
         target: str = "surfaces") -> None:
    draw_settings_surface(dl, lo, hi, radius=radius * unit, fill=color, edge=edge,
                          thickness=unit, target=target)


def _label(journey: JourneyController, dl: imgui.ImDrawList,
           lo: tuple[float, float], hi: tuple[float, float], text: str, *,
           unit: float = 1., size: float = 16.,
           color: tuple[float, float, float, float] | None = None,
           align: tuple[float, float] = (0., .5), bold: bool = False) -> bool:
    if bold:
        imgui.push_font(journey.app.font_manager.bold_font, size * unit * journey.app.font_manager.font_scale)
    try:
        return _scene_label(dl, lo, hi, text, unit=unit * journey.app.font_manager.font_scale,
                            size=size, color=color, align=align)
    finally:
        if bold:
            imgui.pop_font()


@contextmanager
def _course_surface(key: str, unit: float) -> Iterator[bool]:
    """A content-sized card whose parent retains scrolling and course ownership."""
    imgui.push_style_color(imgui.Col.CHILD_BG, _COURSE_CARD)
    imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, 9 * unit)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (14 * unit, 12 * unit))
    try:
        shown = imgui.begin_child("##Journey:surface:" + key, (0., 0.),
            imgui.ChildFlags.AUTO_RESIZE_Y | imgui.ChildFlags.ALWAYS_AUTO_RESIZE
            | imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
            # Content-sized cards leave NO_SCROLLBAR unset so ImGui may
            # forward their wheel input to the scrolling parent.
            imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        try:
            yield shown
        finally:
            imgui.end_child()
    finally:
        imgui.pop_style_var(2)
        imgui.pop_style_color()


def _text(journey: JourneyController, text: str, unit: float, *, size: float = 16., muted: bool = False,
          color: tuple[float, float, float, float] | None = None,
          font: imgui.Font | None = None) -> None:
    imgui.push_font(font or imgui.get_font(), size * unit * journey.app.font_manager.font_scale)
    imgui.push_style_color(imgui.Col.TEXT, color or (_MUTED if muted else _TEXT))
    try:
        imgui.text_wrapped(_T(text))
    finally:
        imgui.pop_style_color()
        imgui.pop_font()


def _gap(unit: float, height: float = 6.) -> None:
    imgui.dummy((0., height * unit))


def _measure(journey: JourneyController, text: str, unit: float, width: float, size: float = 16.) -> float:
    imgui.push_font(imgui.get_font(), size * unit * journey.app.font_manager.font_scale)
    try:
        return imgui.calc_text_size(_T(text), wrap_width=max(1., width))[1]
    finally:
        imgui.pop_font()


def _button(journey: JourneyController, key: str, label: str, unit: float, *,
            width: float = 0., primary: bool = False, enabled: bool = True,
            color: tuple[float, float, float, float] | None = None) -> bool:
    available = max(1., imgui.get_content_region_avail()[0])
    font = journey.app.font_manager.bold_font if primary else journey.app.font_manager.medium_font
    imgui.push_font(font, 14 * unit * journey.app.font_manager.font_scale)
    try:
        natural = imgui.calc_text_size(_T(label))[0] + 34 * unit
        button_height = max(42. * unit, imgui.get_text_line_height() + 14 * unit)
    finally:
        imgui.pop_font()
    width = min(available, max(1., width or natural))
    imgui.begin_disabled(not enabled)
    try:
        clicked = imgui.invisible_button("##Journey:" + key, (width, button_height))
        _record(journey, key)
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        hovered = imgui.is_item_hovered()
        draw_settings_selection(imgui.get_window_draw_list(), lo, hi,
            selected=primary and enabled, hovered=hovered and enabled,
            radius=8 * unit, inset=2 * unit, inner_radius=6 * unit, thickness=unit,
            background=color or _BODY)
        _click_feedback(journey, key, bool(clicked and enabled), lo, hi, unit)
        if primary:
            journey.control_rects["center_primary"] = journey.control_rects[key]
        disclosure = key == "course:details"
        imgui.push_font(journey.app.font_manager.medium_font if disclosure else font,
                        (12 if disclosure else 14) * unit * journey.app.font_manager.font_scale)
        try:
            if disclosure:
                cx, cy = lo[0] + 15 * unit, (lo[1] + hi[1]) * .5
                points = ((cx - 3 * unit, cy - 2 * unit), (cx + 3 * unit, cy - 2 * unit), (cx, cy + 3 * unit)) if journey.visuals.details_open else ((cx - 2 * unit, cy - 3 * unit), (cx - 2 * unit, cy + 3 * unit), (cx + 3 * unit, cy))
                imgui.get_window_draw_list().add_triangle_filled(*points, imgui.get_color_u32(_MUTED))
            truncated = _label(journey, imgui.get_window_draw_list(), (lo[0] + (26 if disclosure else 12) * unit, lo[1]),
                        (hi[0] - 12 * unit, hi[1]), _T(label), unit=unit, size=12 if disclosure else 14,
                        color=_MUTED if disclosure or not enabled else _SELECTED_TEXT if primary else _TEXT, align=(0. if disclosure else .5, .5))
        finally:
            imgui.pop_font()
        if hovered and truncated:
            request_item_tooltip(_T(label))
        return bool(clicked and enabled)
    finally:
        imgui.end_disabled()


def _completion_footer_layout(journey: JourneyController, width: float, unit: float) -> tuple[bool, bool, float]:
    """Reserve space for readable controls before allocating scrollable content."""
    imgui.push_font(journey.app.font_manager.medium_font, 14 * unit * journey.app.font_manager.font_scale)
    try:
        height = max(42 * unit, imgui.get_text_line_height() + 14 * unit)
        return_width = imgui.calc_text_size(_T("Return to training ground"))[0] + 34 * unit
        restart_width = imgui.calc_text_size(_T("Practice again"))[0] + 34 * unit
    finally:
        imgui.pop_font()
    stacked = width < 430 * unit or return_width + restart_width + 8 * unit > width
    separate = stacked and max(return_width, restart_width) > (width - 8 * unit) * .5
    rows = 3 if separate else 2 if stacked else 1
    return stacked, separate, rows * (height + 7 * unit)


def _header(journey: JourneyController, unit: float, *, coach: bool = False) -> None:
    if not coach:
        result = draw_panel_header(journey.app.font_manager, journey.visuals.header,
            "##TrainingGroundHeader", "Training ground", material_icon("training"),
            label="TRAINING", draggable=True, compact=True)
        journey.control_rects["center_header"] = result.title_rect
        journey.control_rects["center_drag"] = result.title_rect
        journey.control_rects["close"] = result.close_rect
        if journey.window_rect is not None and any(result.drag_delta):
            journey._center_position = (journey.window_rect[0] + result.drag_delta[0],
                                        journey.window_rect[1] + result.drag_delta[1])
        if result.closed:
            journey.dismiss()
    else:
        result = draw_panel_header(journey.app.font_manager, journey.visuals.coach_header,
                                   "TrainingCoachHeader", "Practice coach", material_icon("training"),
                                   compact=True, closable=False, draggable=True)
        journey.control_rects["hud_drag"] = result.title_rect
        if journey.hud_rect is not None and any(result.drag_delta):
            journey._hud_position = (journey.hud_rect[0] + result.drag_delta[0], journey.hud_rect[1] + result.drag_delta[1])
        if _text_action(journey, "pause", "Pause lesson", unit):
            journey.pause()
    _gap(unit)


def _text_action(journey: JourneyController, key: str, label: str, unit: float, *,
                 width: float = 0., enabled: bool = True, selected: bool = False) -> bool:
    label = _T(label)
    font = journey.app.font_manager.bold_font if selected else journey.app.font_manager.medium_font
    imgui.push_font(font, 12 * unit * journey.app.font_manager.font_scale)
    try:
        width = max(1., width or imgui.calc_text_size(label)[0] + 12 * unit)
    finally:
        imgui.pop_font()
    width = min(width, max(1., imgui.get_content_region_avail()[0]))
    imgui.begin_disabled(not enabled)
    try:
        clicked = imgui.invisible_button("##Journey:" + key, (width, 27 * unit))
        _record(journey, key)
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        draw_settings_selection(imgui.get_window_draw_list(), lo, hi,
            selected=selected and enabled, hovered=imgui.is_item_hovered() and enabled,
            radius=6 * unit, inset=2 * unit, inner_radius=4 * unit, thickness=unit,
            background=_COURSE_CARD, hover=_COURSE_HOVER)
        _click_feedback(journey, key, bool(clicked and enabled), lo, hi, unit)
        truncated = _label(journey, imgui.get_window_draw_list(), lo, hi, label, unit=unit, size=12,
                    color=_SELECTED_TEXT if selected and enabled else _TEXT if imgui.is_item_hovered() and enabled else _MUTED,
                    align=(.5, .5), bold=selected)
        if truncated and imgui.is_item_hovered():
            request_item_tooltip(label)
        return bool(clicked and enabled)
    finally:
        imgui.end_disabled()


def _ticket_title_lines(title: str, width: float) -> tuple[str, ...]:
    """The course title in at most two lines of the current (pushed) font.

    A Latin title breaks at its last space that fits; CJK breaks anywhere. The
    second line keeps the rest and ellipsizes only if even two lines are short.
    """
    if imgui.calc_text_size(title)[0] <= width + .5:
        return (title,)
    lo, hi = 1, len(title)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if imgui.calc_text_size(title[:mid])[0] <= width:
            lo = mid
        else:
            hi = mid - 1
    space = title.rfind(" ", 0, lo + 1)
    cut = space if space > lo // 2 else lo
    return title[:cut].rstrip(), title[cut:].lstrip()


def _ticket(journey: JourneyController, course: JourneyCourseView, selected: bool, unit: float) -> None:
    width = max(1., imgui.get_content_region_avail()[0])
    title = _T(course.title)
    # A title too long for one line takes a second one instead of an ellipsis;
    # it is measured in the face it is drawn with below.
    title_font = (journey.app.font_manager.bold_font, 13 * unit * journey.app.font_manager.font_scale)
    imgui.push_font(*title_font)
    try:
        title_lines = _ticket_title_lines(title, max(1., width - 42 * unit))
    finally:
        imgui.pop_font()
    extra = 17. * unit * (len(title_lines) - 1)
    clicked = imgui.invisible_button("##Journey:course:" + course.id, (width, 58. * unit + extra))
    _record(journey, "course:" + course.id)
    lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
    dl = imgui.get_window_draw_list()
    draw_settings_selection(dl, lo, hi, selected=selected, hovered=imgui.is_item_hovered(),
        radius=8 * unit, inset=2 * unit, inner_radius=6 * unit, thickness=unit,
        background=_COURSE_CARD, hover=_COURSE_HOVER)
    _click_feedback(journey, "course:" + course.id, clicked, lo, hi, unit)
    number = course_display_number(course.id, course.number)
    _label(journey, dl, (lo[0] + 9 * unit, lo[1]), (lo[0] + 32 * unit, hi[1]), number,
                unit=unit, size=13, color=_SELECTED_TEXT if selected else _MUTED)
    imgui.push_font(*title_font)
    try:
        for index, line in enumerate(title_lines):
            top = lo[1] + (9 + 17 * index) * unit
            _label(journey, dl, (lo[0] + 34 * unit, top), (hi[0] - 8 * unit, top + 20 * unit),
                   line, unit=unit, size=13, color=_SELECTED_TEXT if selected else _TEXT)
    finally:
        imgui.pop_font()
    status = course.status or course.live_status
    if course.foreign_file and status in {"active", "paused"}:
        # The paused attempt cannot be continued from this Blender file; name
        # the reason on the ticket instead of letting the action refuse later.
        state = _T("Paused in another file")
    elif status not in {"", "not_started"}:
        state = _status_word(status)
    else:
        state = _T(course.industry) if course.industry else _status_word("not_started")
    _label(journey, dl, (lo[0] + 34 * unit, lo[1] + 29 * unit + extra), (hi[0] - 8 * unit, hi[1] - 8 * unit),
                state, unit=unit, size=12, color=_SELECTED_TEXT if selected else _MUTED)
    if imgui.is_item_hovered():
        request_item_tooltip(title + " · " + _status_word(course.status))
    if clicked:
        journey.select_course(course.id)


def _chapter_number(course: JourneyCourseView) -> str:
    number = course_display_number(course.id, course.number)
    if course.section in {"basics", "cases"} and number.isdigit():
        return _T("Chapter " + str(int(number)))
    if course.section == "advanced" and number.isdigit():
        return _T("Advanced practice " + str(int(number)))
    if course.section == "skills":
        return _T("Skill practice")
    if course.section in {"blender", "blender_challenge"}:
        return _T("Blender native skill") + " " + number
    return course.number


def _chapter_route(journey: JourneyController, courses: tuple[JourneyCourseView, ...],
                   selected_id: str, unit: float) -> None:
    """One quiet vertical index leaves the current task as the primary surface."""
    for course in courses:
        _ticket(journey, course, course.id == selected_id, unit)


def _course_board(journey: JourneyController, board: JourneyBoardView, unit: float) -> None:
    section = board.page if board.page in {"cases", "skills", "blender"} else "basics"
    courses = tuple(course for course in board.courses if course.section == section)
    if not courses and section != "skills":
        courses = board.courses
    selected = board.selected
    selected_courses = courses
    if selected is not None and (selected.section == "advanced" and section == "cases"
                                or selected.section == "blender_challenge" and section == "blender"):
        selected_courses = (*courses, selected)
    visible = replace(board, courses=selected_courses)
    width, available_height = imgui.get_content_region_avail()
    wide, rail_width, hero_height = center_layout(width, available_height, unit)
    height = max(180 * unit, available_height)
    origin = tuple(imgui.get_cursor_screen_pos())
    rail_height = height if wide else 145 * unit
    journey.control_rects["center_sidebar"] = (*origin, rail_width, rail_height)
    _box(imgui.get_window_draw_list(), origin, (origin[0] + rail_width, origin[1] + rail_height), unit, color=_COURSE_SURFACE)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (10 * unit, 15 * unit))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (7 * unit, 8 * unit))
    try:
        if imgui.begin_child("##Journey:chapter-index", (rail_width, rail_height), imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                             imgui.WindowFlags.NO_BACKGROUND):
            _text(journey, {"cases": "Project practice", "skills": "Skill practice", "blender": "Blender basics"}.get(section, "InfHeartOS basics"),
                  unit, size=13, font=journey.app.font_manager.bold_font)
            _gap(unit, 3)
            _chapter_route(journey, courses, visible.selected_course_id, unit)
            _gap(unit, 10)
            _text(journey, {"cases": "Choose any chapter; your progress is saved.",
                            "skills": "Practice focused skills at your own pace.",
                            "blender": "Eight native skills. Practice first, then try an independent challenge."}.get(section, "From the interface to your first creation."),
                  unit, size=12, muted=True)
            if section == "basics":
                if _text_action(journey, "skill:image-editing", "Image editing skill practice", unit, width=max(1., imgui.get_content_region_avail()[0])):
                    journey.select_course("skill_image_editing")
        imgui.end_child()
    finally:
        imgui.pop_style_var(2)
    if wide:
        imgui.same_line(spacing=18 * unit)
    else:
        _gap(unit, 8)
    main_origin = tuple(imgui.get_cursor_screen_pos())
    main_width = max(1., imgui.get_content_region_avail()[0])
    main_height = height if wide else max(340 * unit, available_height - rail_height - 16 * unit)
    journey.control_rects["center_main"] = (*main_origin, main_width, main_height)
    _box(imgui.get_window_draw_list(), main_origin, (main_origin[0] + main_width, main_origin[1] + main_height), unit, color=_COURSE_SURFACE)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (12 * unit, 12 * unit))
    try:
        if imgui.begin_child("##Journey:current-task", (main_width, main_height), imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                             imgui.WindowFlags.NO_BACKGROUND):
            _commission(journey, visible, unit, hero_height)
            selected = visible.selected
            branches = tuple(course for course in board.courses if selected is not None and course.optional_parent == selected.id)
            if journey.visuals.details_open and (branches or selected is not None and selected.optional_parent):
                with _course_surface("course-options", unit) as shown:
                    if shown:
                        if branches:
                            _text(journey, "Independent challenge" if section == "blender" else "Optional · Explore image to 3D", unit, size=12,
                                  font=journey.app.font_manager.bold_font)
                            for branch in branches:
                                if _text_action(journey, "branch:" + branch.id, branch.title, unit,
                                                width=max(1., imgui.get_content_region_avail()[0])):
                                    journey.select_course(branch.id)
                        if selected is not None and selected.optional_parent:
                            if _text_action(journey, "branch:return", "Return to the chapter", unit):
                                journey.select_course(selected.optional_parent)
        imgui.end_child()
    finally:
        imgui.pop_style_var()


def _picture(journey: JourneyController, key: str, rect: Rect, unit: float, *, radius: float = 12.) -> bool:
    x, y, width, height = rect
    dl = imgui.get_window_draw_list()
    _box(dl, (x, y), (x + width, y + height), unit, color=_BODY, radius=radius)
    texture_id = journey.visuals.texture(key)
    if texture_id is None:
        unavailable = key in journey.visuals._failed or (key not in _ARTWORK and not Path(key).is_absolute())
        _label(journey, dl, (x + 12 * unit, y), (x + width - 12 * unit, y + height),
                    _T("Preview unavailable" if unavailable else "Loading preview…"),
                    unit=unit, size=14, color=_MUTED, align=(.5, .5))
        return False
    # Preserve the complete original, including arbitrary live result ratios.
    source_width, source_height = journey.visuals.texture_size(key)
    inner_width, inner_height = max(1., width - 8 * unit), max(1., height - 8 * unit)
    scale = min(inner_width / source_width, inner_height / source_height)
    iw, ih = source_width * scale, source_height * scale
    lo = (x + (width - iw) * .5, y + (height - ih) * .5)
    dl.add_image_rounded(texture_id, lo, (lo[0] + iw, lo[1] + ih), (0., 0.), (1., 1.),
                         0xFFFFFFFF, max(1., (radius - 3.) * unit))
    return True


def _media_overlay(journey: JourneyController, media: tuple[JourneyMediaView, ...],
                   rect: Rect, unit: float) -> bool:
    if not media:
        return False
    selected = next((item for item in media if item.key == journey.visuals.selected_artwork), media[0])
    journey.visuals.selected_artwork = selected.key
    x, y, width, height = rect
    journey.control_rects["course_media"] = rect
    journey.control_rects["center_artwork"] = rect
    if selected.kind in {"workbench", "delivery"}:
        _diagram(journey, selected.kind, rect, unit)
        painted = True
    else:
        painted = _picture(journey, selected.key, rect, unit, radius=8)
    caption = selected.caption or ("Art direction study" if selected.key in _CHRONICLE_ART else "")
    if selected.kind == "workbench" or len(media) == 1 and not caption:
        return painted
    band_height = 40 * unit
    band_top = y + height - band_height
    dl = imgui.get_window_draw_list()
    draw_smooth_rect_filled(dl, (x + 6 * unit, band_top), (x + width - 6 * unit, y + height - 6 * unit),
                           imgui.get_color_u32((.025, .028, .035, .78)), 5 * unit, target="surfaces")
    saved = tuple(imgui.get_cursor_screen_pos())
    if len(media) > 1:
        imgui.push_font(journey.app.font_manager.medium_font, 12 * unit * journey.app.font_manager.font_scale)
        try:
            button_width = min(140 * unit, max(imgui.calc_text_size(_T(item.label))[0] + 26 * unit for item in media),
                               max(1., (width - 20 * unit) / len(media)))
            caption_width = imgui.calc_text_size(_T(caption))[0] if caption else 0.
        finally:
            imgui.pop_font()
        for index, item in enumerate(media):
            lo = (x + 10 * unit + index * button_width, band_top + 3 * unit)
            hi = (lo[0] + button_width - 4 * unit, lo[1] + 27 * unit)
            if selected.key == item.key:
                draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((.24, .29, .32, .85)), 4 * unit, target="controls")
            imgui.set_cursor_screen_pos(lo)
            if _text_action(journey, "artwork:" + item.key, item.label, unit, width=button_width - 4 * unit,
                            selected=selected.key == item.key):
                journey.visuals.selected_artwork = item.key
            if caption and imgui.is_item_hovered():
                request_item_tooltip(_T(item.caption or caption))
        if caption and width - 30 * unit - len(media) * button_width >= caption_width:
            _label(journey, dl, (x + 15 * unit + len(media) * button_width, band_top),
                   (x + width - 15 * unit, y + height - 5 * unit), _T(caption),
                   unit=unit, size=12, color=_TEXT, align=(1., .5))
    else:
        _label(journey, dl, (x + 15 * unit, band_top), (x + width - 15 * unit, y + height - 5 * unit),
                    _T(caption), unit=unit, size=12, color=_TEXT, align=(1., .5))
    imgui.set_cursor_screen_pos(saved)
    return painted


def _diagram(journey: JourneyController, kind: str, rect: Rect, unit: float, *, practice: bool = False) -> None:
    """A clickable map is a preview; practice observations remain controller-owned."""
    x, y, width, height = rect
    dl = imgui.get_window_draw_list()
    _box(dl, (x, y), (x + width, y + height), unit, color=(.095, .11, .115, 1.), radius=8)
    if kind != "workbench":
        pad = 14 * unit
        half = (width - pad * 3) / 2
        for index, label in enumerate(("Preview PNG", "Editable training project")):
            lo = (x + pad + index * (half + pad), y + pad)
            hi = (lo[0] + half, y + height - pad)
            _box(dl, lo, hi, unit, color=(.18, .205, .22, 1.))
            _label(journey, dl, (lo[0] + 10 * unit, lo[1] + 10 * unit), (hi[0] - 10 * unit, hi[1] - 10 * unit),
                        _T(label), unit=unit, size=14, color=_TEXT, align=(.5, .5))
        return
    regions = journey.map_regions() if practice else ()
    active = next((index for index, (_, _, chosen) in enumerate(regions) if chosen), journey.visuals.preview_region)
    pad, gap = 14 * unit, 8 * unit
    label_height = 30 * unit if height > 220 * unit else 0.
    caption_height = 48 * unit
    top = y + pad + label_height
    inner_width = max(1., width - pad * 2)
    inner_height = max(60 * unit, height - pad * 2 - label_height - caption_height)
    nav_width = min(36 * unit, inner_width * .07)
    input_width = inner_width * .21
    result_width = inner_width * .21
    scene_width = max(1., inner_width - nav_width - input_width - result_width - gap * 3)
    widths = (nav_width, input_width, scene_width, result_width)
    names = ("Navigation", "Input and conversation", "Scene workspace", "Assets and results")
    descriptions = ("Switch between image, model and Agent Mode.", "Describe the goal and add references.",
                    "Inspect and edit the objects in your scene.", "Find generated results and saved assets.")
    if label_height:
        _label(journey, dl, (x + pad, y + 6 * unit), (x + width - pad, top - 8 * unit),
                    _T("Workbench overview"), unit=unit, size=12, color=_MUTED)
    cursor = tuple(imgui.get_cursor_screen_pos())
    left = x + pad
    for index, area_width in enumerate(widths):
        lo, hi = (left, top), (left + area_width, top + inner_height)
        selected = active == index
        _box(dl, lo, hi, unit, color=(.18, .205, .225, 1.), radius=4,
             edge=(.40, .67, .94, 1.) if selected else (.23, .26, .28, 1.))
        if selected:
            draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((.16, .52, .88, .16)), 4 * unit, target="surfaces")
        if index == 0:
            for icon_index, icon in enumerate(("generation/image", "generation/model", "navigation/roles")):
                size = min(17 * unit, area_width - 8 * unit)
                ix, iy = left + (area_width - size) * .5, top + (12 + icon_index * 30) * unit
                if iy + size < hi[1]:
                    dl.add_image(TexturePool.get_tex_id(icon), (ix, iy), (ix + size, iy + size))
        elif index == 2:
            grid = 20 * unit
            grid_color = imgui.get_color_u32((.24, .29, .34, .6))
            for line in range(1, int(area_width / grid)):
                gx = left + line * grid
                dl.add_line((gx, top + 2 * unit), (gx, hi[1] - 2 * unit), grid_color, unit * .6)
            for line in range(1, int(inner_height / grid)):
                gy = top + line * grid
                dl.add_line((left + 2 * unit, gy), (hi[0] - 2 * unit, gy), grid_color, unit * .6)
            block = min(58 * unit, area_width * .36, inner_height * .3)
            cx, cy = (lo[0] + hi[0]) * .5, (lo[1] + hi[1]) * .5
            _box(dl, (cx - block * .5, cy - block * .55), (cx + block * .5, cy + block * .45), unit,
                 color=(.16, .22, .26, 1.), edge=(.47, .61, .69, 1.), radius=3)
            icon_size = min(block * .4, 19 * unit)
            dl.add_image(TexturePool.get_tex_id("generation/model"), (cx - icon_size * .5, cy - icon_size * .5),
                         (cx + icon_size * .5, cy + icon_size * .5))
            _label(journey, dl, (left + 5 * unit, cy + block * .65), (hi[0] - 5 * unit, cy + block * .65 + 24 * unit),
                        _T(names[index]), unit=unit, size=12, color=_TEXT, align=(.5, .5))
        else:
            _label(journey, dl, (left + 9 * unit, top + 8 * unit), (hi[0] - 8 * unit, top + 30 * unit),
                        _T("Input" if index == 1 else "Results"), unit=unit, size=12, color=_TEXT)
            detail_lo = (left + 8 * unit, hi[1] - min(58 * unit, inner_height * .38)) if index == 1 else (left + 8 * unit, top + 40 * unit)
            detail_hi = (hi[0] - 8 * unit, min(hi[1] - 8 * unit, detail_lo[1] + 49 * unit))
            _box(dl, detail_lo, detail_hi, unit, color=(.08, .125, .15, 1.), edge=(.25, .32, .35, 1.), radius=3)
            if inner_height >= 155 * unit:
                brief = "References\nGoal and conversation" if index == 1 else "Generation history\nAssets and versions"
                brief_y = top + 37 * unit if index == 1 else detail_hi[1] + 10 * unit
                _draw_rich(journey, brief, (left + 9 * unit, brief_y), max(1., area_width - 18 * unit), 11 * unit, _MUTED)
            icon_size = min(17 * unit, max(1., detail_hi[0] - detail_lo[0] - 8 * unit))
            center = ((detail_lo[0] + detail_hi[0]) * .5, (detail_lo[1] + detail_hi[1]) * .5)
            dl.add_image(TexturePool.get_tex_id("generation/image" if index == 3 else "navigation/roles"),
                         (center[0] - icon_size * .5, center[1] - icon_size * .5),
                         (center[0] + icon_size * .5, center[1] + icon_size * .5))
        imgui.set_cursor_screen_pos(lo)
        key = "map:" + regions[index][0] if regions and index < len(regions) else "preview:region:" + str(index)
        clicked = imgui.invisible_button("##Journey:" + key, (area_width, inner_height))
        _click_feedback(journey, key, clicked, lo, hi, unit)
        if clicked:
            if regions and index < len(regions):
                journey.select_map_region(index)
            else:
                journey.visuals.preview_region = index
        _record(journey, key)
        if imgui.is_item_hovered():
            request_item_tooltip(_T(names[index]) + " · " + _T(descriptions[index]))
        left += area_width + gap
    caption = "**" + f"{active + 1:02d}  " + _T(names[active]) + "**  " + _T(descriptions[active])
    _draw_rich(journey, caption, (x + pad, y + height - caption_height + 8 * unit),
               max(1., width - 2 * pad), 11 * unit, (.65, .78, .9, 1.))
    imgui.set_cursor_screen_pos(cursor)


def _progress(journey: JourneyController, label: str, done: int, total: int, status: str, unit: float,
              color: tuple[float, float, float, float]) -> None:
    _text(journey, _T(label) + " · " + _status_word(status) + f"  {done}/{total}", unit, size=12, muted=True)
    imgui.push_style_color(imgui.Col.PLOT_HISTOGRAM, color)
    imgui.push_style_color(imgui.Col.FRAME_BG, _BLACK)
    try:
        imgui.progress_bar(progress_fraction(done, total), (-1., 4 * unit), "")
    finally:
        imgui.pop_style_color(2)


def _rich_font_size(journey: JourneyController, size: float) -> float:
    fonts = journey.app.font_manager
    imgui.push_font(fonts.medium_font, size * fonts.font_scale)
    try:
        return imgui.get_font_size()
    finally:
        imgui.pop_font()


def _rich_lines(journey: JourneyController, text: str, width: float, size: float
                ) -> tuple[tuple[tuple[str, bool, float], ...], ...]:
    """Only **emphasis** is interpreted; no links, images, HTML or actions."""
    fonts = journey.app.font_manager
    actual_size = _rich_font_size(journey, size)
    size *= fonts.font_scale
    text = _T(text)
    key = (text, round(width, 2), round(actual_size, 2), id(fonts.medium_font), id(fonts.bold_font))
    cached = journey.visuals.rich_cache.get(key)
    if cached is not None:
        return cached
    lines: list[list[tuple[str, bool, float]]] = [[]]
    used = 0.0
    strong = False
    for segment in re.split(r"(\*\*)", text):
        if segment == "**":
            strong = not strong
            continue
        font = fonts.bold_font if strong else fonts.medium_font
        imgui.push_font(font, size)
        try:
            for token in re.findall(r"\n|[^\S\n]+|[A-Za-z0-9_.,:;/+-]+|.", segment):
                if token == "\n":
                    lines.append([])
                    used = 0.
                    continue
                token_width = imgui.calc_text_size(token)[0]
                pieces = tuple(token) if token_width > width else (token,)
                for piece in pieces:
                    piece_width = imgui.calc_text_size(piece)[0]
                    if used and used + piece_width > width:
                        lines.append([])
                        used = 0.
                    if not used and piece.isspace():
                        continue
                    lines[-1].append((piece, strong, piece_width))
                    used += piece_width
        finally:
            imgui.pop_font()
    result = tuple(tuple(line) for line in lines)
    if len(journey.visuals.rich_cache) >= 64:
        journey.visuals.rich_cache.clear()
    journey.visuals.rich_cache[key] = result
    return result


def _draw_rich(journey: JourneyController, text: str, position: tuple[float, float],
               width: float, size: float, color: tuple[float, float, float, float]) -> float:
    lines = _rich_lines(journey, text, max(1., width), size)
    dl = imgui.get_window_draw_list()
    fonts = journey.app.font_manager
    size = _rich_font_size(journey, size)
    line_height = size * 1.4
    for index, line in enumerate(lines):
        x, y = position[0], position[1] + index * line_height
        for token, strong, token_width in line:
            dl.add_text(fonts.bold_font if strong else fonts.medium_font, size, (x, y),
                        imgui.get_color_u32(color), token)
            x += token_width
    return len(lines) * line_height


def _rich_text(journey: JourneyController, text: str, unit: float, *, size: float = 16.,
               muted: bool = False) -> None:
    if not text:
        return
    width = max(1., imgui.get_content_region_avail()[0])
    height = _draw_rich(journey, text, tuple(imgui.get_cursor_screen_pos()), width,
                        size * unit, _MUTED if muted else _TEXT)
    imgui.dummy((width, height))


def _commission(journey: JourneyController, board: JourneyBoardView, unit: float, hero_height: float) -> None:
    course = board.selected
    if course is None:
        return
    media = course_media(course)
    if journey.visuals.selected_course != course.id:
        journey.visuals.release_previews()
        journey.visuals.selected_course = course.id
        journey.visuals.selected_artwork = media[0].key if media else ""
        journey.visuals.details_open = False
    width = max(1., imgui.get_content_region_avail()[0])
    cases = course.section in {"cases", "advanced"}
    if not cases:
        with _course_surface("course-heading", unit) as shown:
            if shown:
                _text(journey, _chapter_number(course) + " · " + _T(course.industry or "Practice"), unit, size=12, muted=True)
                _text(journey, course.title, unit, size=22, font=journey.app.font_manager.bold_font)
                _rich_text(journey, course.summary, unit, size=14, muted=True)
        _gap(unit, 3)
    if media:
        x, y = imgui.get_cursor_screen_pos()
        height = min(hero_height, max(220 * unit, width * (.5 if cases else .45)))
        _media_overlay(journey, media, (x, y, width, height), unit)
        if cases:
            # Titles belong to the image; the dark wash protects readability
            # without moving the actual source or cropping live task results.
            dl = imgui.get_window_draw_list()
            draw_smooth_gradient_rect_filled(dl, (x + 2 * unit, y + 2 * unit),
                (x + width * .70, y + height - 43 * unit), (.025, .055, .07, .98), (.025, .055, .07, 0.),
                6 * unit, target="surfaces")
            _label(journey, dl, (x + 22 * unit, y + 18 * unit), (x + width - 22 * unit, y + 40 * unit),
                        _chapter_number(course) + " · " + _T(course.industry), unit=unit, size=12, color=_TEXT)
            title_width = max(1., min(300 * unit, width * .65))
            title_height = _draw_rich(journey, "**" + _T(course.title) + "**", (x + 22 * unit, y + 49 * unit),
                                      title_width, 27 * unit, _TEXT)
            _draw_rich(journey, course.story or course.summary, (x + 22 * unit, y + 63 * unit + title_height),
                       max(1., min(250 * unit, width * .49)), 13 * unit, _TEXT)
        imgui.dummy((width, height))
    _gap(unit, 9)
    with _course_surface("course-actions", unit) as shown:
        if shown:
            width = max(1., imgui.get_content_region_avail()[0])
            status = course.status or course.live_status
            done = course.done if course.status else course.live_done
            total = course.total if course.status else course.live_total
            settled = status in {"completed", "review_needed", "partial"}
            # A paused attempt recorded in another Blender file cannot resume
            # here, so the primary action starts a fresh attempt in this file
            # instead of offering a continuation the host would refuse.
            foreign = bool(course.foreign_file and status in {"active", "paused"})
            label = ("Start training here" if foreign else
                     "Continue training" if status in {"active", "paused"} else
                     "Practice again" if status == "completed" else
                     "Start this chapter" if cases else
                     "Show me the interface" if course.id == "prologue_workbench" else
                     "Start training")
            if status not in {"", "not_started"}:
                _progress(journey, "Practice progress", done, total, status, unit, _BLUE)
            if foreign:
                _gap(unit, 2)
                _text(journey, "This paused practice belongs to another Blender file. Open that project to continue it, or start a new attempt here.",
                      unit, size=12, muted=True)
                _gap(unit, 2)
            if course.has_completion:
                if _text_action(journey, "course:last-result", "View last result", unit, enabled=not journey.running):
                    journey.open_completion(course.id)
            if settled and course.next_course_id:
                next_label = "Try independent challenge" if course.section == "blender" else "Continue to next chapter"
                if _button(journey, "course:continue", next_label, unit, primary=True, enabled=not journey.running):
                    journey.select_course(course.next_course_id)
            row_origin = tuple(imgui.get_cursor_screen_pos())
            imgui.push_font(journey.app.font_manager.bold_font, 14 * unit * journey.app.font_manager.font_scale)
            try:
                action_width = min(width, imgui.calc_text_size(_T(label))[0] + 34 * unit)
            finally:
                imgui.pop_font()
            outcome_width = width - action_width - 24 * unit
            combined = cases and outcome_width >= 190 * unit
            row_height = 42 * unit
            if cases:
                if combined:
                    dl = imgui.get_window_draw_list()
                    _label(journey, dl, row_origin, (row_origin[0] + outcome_width, row_origin[1] + 20 * unit),
                                _T("Chapter outcome"), unit=unit, size=12, color=_MUTED)
                    outcome_height = _draw_rich(journey, "**" + _T(course.outcome) + "**",
                        (row_origin[0], row_origin[1] + 23 * unit), outcome_width, 14 * unit, _TEXT)
                    row_height = max(row_height, 23 * unit + outcome_height)
                    imgui.set_cursor_screen_pos((row_origin[0] + width - action_width, row_origin[1]))
                else:
                    _text(journey, "Chapter outcome", unit, size=12, muted=True)
                    _rich_text(journey, "**" + _T(course.outcome) + "**", unit, size=14)
            if _button(journey, "start:practice", label, unit, width=action_width,
                       primary=not (settled and course.next_course_id), enabled=not journey.running):
                journey.start(mode="practice", restart=status == "completed" or foreign)
            if combined:
                imgui.set_cursor_screen_pos(row_origin)
                imgui.dummy((width, row_height))
            if status in {"active", "paused", "review_needed", "partial"} and not foreign:
                if _text_action(journey, "restart:practice", "Restart this lesson", unit, enabled=not journey.running):
                    journey.start(mode="practice", restart=True)
    _gap(unit, 3)
    width = max(1., imgui.get_content_region_avail()[0])
    detail_label = "Hide chapter details" if journey.visuals.details_open else "Goals and optional practice" if cases else "What you will practice"
    if _button(journey, "course:details", detail_label, unit, width=width, color=_COURSE_CARD):
        journey.visuals.details_open = not journey.visuals.details_open
    if journey.visuals.details_open and (not cases or course.duration or course.live_reason or course.replay_steps):
        with _course_surface("course-details", unit) as shown:
            if shown:
                if not cases:
                    _rich_text(journey, course.summary, unit, size=14)
                if course.duration:
                    _text(journey, course.duration, unit, size=12, muted=True)
                if course.live_reason:
                    _text(journey, course.live_reason, unit, size=12, muted=True)
                if course.replay_steps:
                    _gap(unit, 5)
                    _text(journey, "Repeat a completed step", unit, size=12,
                          font=journey.app.font_manager.bold_font)
                    for step in course.replay_steps:
                        if _text_action(journey, "replay:" + step.key, step.label, unit, width=width, enabled=not journey.running):
                            journey.replay_step(step.key)
                        if step.detail:
                            _text(journey, step.detail, unit, size=12, muted=True)
    if board.invitation:
        if _text_action(journey, "skip_invitation", "Skip for now", unit):
            journey.host.skip_invitation()
        journey.host.invitation_drawn()
    if board.error:
        _text(journey, board.error, unit, color=_PINK)
    if board.notice:
        _text(journey, board.notice, unit, size=13, muted=True)


def _navigation(journey: JourneyController, board: JourneyBoardView, unit: float) -> None:
    available = max(1., imgui.get_content_region_avail()[0])
    selected_page = "basics" if board.page == "courses" else "goal" if board.page == "mine" else board.page
    pages = (("basics", "InfHeartOS basics"), ("blender", "Blender basics"), ("cases", "Project practice"),
             ("skills", "Skill practice"), ("goal", "AI custom goal"))
    imgui.push_font(journey.app.font_manager.bold_font, 13 * unit * journey.app.font_manager.font_scale)
    try:
        widths = [imgui.calc_text_size(_T(label))[0] + 49 * unit for _, label in pages]
    finally:
        imgui.pop_font()
    padding = (10 + 3 * (len(pages) - 1)) * unit
    total = sum(widths) + padding
    if total > available:
        widths = [max(1., (available - padding) / len(pages))] * len(pages)
        total = available
    x, y = imgui.get_cursor_screen_pos()
    _box(imgui.get_window_draw_list(), (x, y), (x + available, y + 46 * unit), unit, radius=10, color=_COURSE_SURFACE)
    offset = 5 * unit
    for (key, label), width, icon in zip(pages, widths, ("navigation/minimap", "navigation/dumbbell", "navigation/workflows", "navigation/dumbbell", "navigation/roles")):
        imgui.set_cursor_screen_pos((x + offset, y + 5 * unit))
        clicked = imgui.invisible_button("##Journey:page:" + key, (width, 36 * unit))
        _record(journey, "page:" + key)
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        draw_settings_selection(imgui.get_window_draw_list(), lo, hi, selected=selected_page == key,
            hovered=imgui.is_item_hovered(), radius=7 * unit, inset=2 * unit, inner_radius=5 * unit, thickness=unit,
            background=_COURSE_CARD, hover=_COURSE_HOVER)
        _click_feedback(journey, "page:" + key, clicked, lo, hi, unit)
        if width >= 105 * unit:
            icon_lo = (lo[0] + 12 * unit, lo[1] + 11 * unit)
            imgui.get_window_draw_list().add_image(TexturePool.get_tex_id(icon), icon_lo,
                (icon_lo[0] + 15 * unit, icon_lo[1] + 15 * unit))
            text_lo = (lo[0] + 33 * unit, lo[1])
        else:
            text_lo = (lo[0] + 5 * unit, lo[1])
        truncated = _label(journey, imgui.get_window_draw_list(), text_lo, (hi[0] - 9 * unit, hi[1]), _T(label), unit=unit, size=13,
                           color=_SELECTED_TEXT if selected_page == key else _TEXT, align=(.5, .5), bold=selected_page == key)
        if truncated and imgui.is_item_hovered():
            request_item_tooltip(_T(label))
        if clicked:
            journey.set_board_page(key)
        offset += width + 3 * unit
    imgui.set_cursor_screen_pos((x, y))
    imgui.dummy((available, 46 * unit))
    _gap(unit, 11)


def _goal_page(journey: JourneyController, board: JourneyBoardView, unit: float) -> None:
    origin = tuple(imgui.get_cursor_screen_pos())
    width, height = imgui.get_content_region_avail()
    goal = board.goal or JourneyGoalView()
    expanded = bool(goal.route_steps or goal.error or journey.visuals.saved_open or journey._source_details_open)
    height = max(240 * unit, height if expanded else min(height, journey.visuals.goal_height * unit))
    journey.control_rects["center_main"] = (*origin, width, height)
    _box(imgui.get_window_draw_list(), origin, (origin[0] + width, origin[1] + height), unit)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (25 * unit, 25 * unit))
    try:
        shown = imgui.begin_child("##Journey:custom-goal", (width, height), imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                                  imgui.WindowFlags.NO_BACKGROUND)
        try:
            if shown:
                _goal_content(journey, board, unit)
        finally:
            imgui.end_child()
    finally:
        imgui.pop_style_var()


def _dropdown(journey: JourneyController, key: str, current: str,
              options: tuple[tuple[str, str], ...], unit: float) -> tuple[bool, str]:
    """Use the resolution selector's control and publish its native popup bounds."""
    dropdown = journey.visuals.dropdowns.get(key)
    style = dropdown_style()
    if dropdown is None:
        dropdown = journey.visuals.dropdowns[key] = Dropdown(style, "##Journey:" + key)
    choices = [(value, _T(label)) for value, label in options]
    preview = next((label for value, label in choices if value == current), choices[0][1] if choices else current)
    width = max(1., imgui.get_content_region_avail()[0])
    changed, value = dropdown.style(style).size(width, max(imgui.get_frame_height(), 34 * unit)).padding(
        control_content_padding()).render(preview, choices, current)
    # A popup's last item is an option, not the trigger. Retain the trigger's
    # actual geometry so guide/test targets never jump into the open menu.
    if dropdown.trigger_rect is not None:
        lo, hi = dropdown.trigger_rect
        journey.control_rects[key] = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
    if dropdown.popup_rect is not None:
        lo, hi = dropdown.popup_rect
        journey.control_rects["dropdown-popup:" + key] = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
        journey.app.overlay_manager.register_blocker(lo, hi, level=OverlayLevel.POPUP,
                                                     owner="training:journey")
    elif dropdown.trigger_hovered and dropdown.preview_truncated:
        request_item_tooltip(preview)
    return changed, str(value)


def _goal_content(journey: JourneyController, board: JourneyBoardView, unit: float) -> None:
    content_top = imgui.get_cursor_screen_pos()[1]
    goal = board.goal or JourneyGoalView()
    _text(journey, "What would you like to make?", unit, size=22, font=journey.app.font_manager.bold_font)
    _text(journey, "Write a goal, review the route, then practice step by step.", unit, size=14, muted=True)
    _gap(unit, 12)
    _text(journey, "My training goal", unit, size=13, font=journey.app.font_manager.bold_font)
    kinds = ("", "image", "model", "scene", "print", "skills")
    names = ("Choose the result you want", "Image", "3D model", "Scene", "3D print", "Learn an operation")
    imgui.begin_disabled(goal.busy)
    try:
        changed, kind = _dropdown(journey, "goal:kind", goal.goal_kind, tuple(zip(kinds, names)), unit)
        if changed:
            journey.set_training_goal_kind(kind)
        if goal.model_options:
            _text(journey, "Planning model", unit, size=12, muted=True)
            changed, model = _dropdown(journey, "goal:model", goal.model_key, goal.model_options, unit)
            if changed:
                journey.select_training_model(model)
    finally:
        imgui.end_disabled()
    imgui.push_style_color(imgui.Col.FRAME_BG, (.075, .075, .075, 1.))
    imgui.push_style_color(imgui.Col.FRAME_BG_HOVERED, (.095, .095, .095, 1.))
    imgui.push_style_color(imgui.Col.FRAME_BG_ACTIVE, (.095, .095, .095, 1.))
    imgui.begin_disabled(goal.busy)
    try:
        changed, text = imgui.input_text_multiline("##Journey:goal", goal.text, (-1., 92 * unit), imgui.InputTextFlags.WORD_WRAP)
        _record(journey, "goal:input")
        if not goal.text and not imgui.is_item_active():
            ix, iy, iw, _ = journey.control_rects["goal:input"]
            _draw_rich(journey, "For example: Make a launch poster from my product photo; keep the product and change the background.",
                       (ix + 12 * unit, iy + 12 * unit), max(1., iw - 24 * unit), 14 * unit, _MUTED)
        if changed:
            journey.update_training_goal(text)
    finally:
        imgui.end_disabled()
        imgui.pop_style_color(3)
    # Delayed import: this compact source view shares our drawing primitives.
    from .training_source_view import draw_source_controls
    draw_source_controls(journey, unit)
    _text(journey, goal.service or "Configure an Agent Mode model to create a learning path.", unit, size=12, muted=True)
    _text(journey, "Planning uses this model; each paid action still needs your submission.", unit, size=12, muted=True)
    _gap(unit, 8)
    label = "Creating your learning path…" if goal.busy else "Update learning path" if goal.route_steps else "Create learning path"
    if _button(journey, "goal:generate", label, unit, primary=not goal.route_steps,
               enabled=goal.ready and bool(goal.text.strip()) and not goal.busy):
        journey.generate_training_route()
    if goal.error:
        _text(journey, goal.error, unit, color=_PINK)
    if board.error and board.error != goal.error:
        _text(journey, board.error, unit, color=_PINK)
    if goal.route_notice:
        _rich_text(journey, goal.route_notice, unit, size=13, muted=bool(goal.route_steps))
    phases = {"connecting": "Connecting to the selected model…", "thinking": "The model is planning…", "receiving": "Receiving the learning path…",
              "validating": "Checking the course steps…", "preparing": "Preparing the learning request…",
              "cancelled": "Request cancelled. Your goal is preserved."}
    if goal.busy or goal.phase == "cancelled":
        _text(journey, _T(phases.get(goal.phase, "Creating your learning path…")) + (f" {int(goal.elapsed)}s" if goal.busy else ""), unit, size=12, muted=True)
        if goal.busy and goal.received_chars > 0:
            _text(journey, _T("Received {count} characters").format(count=goal.received_chars), unit, size=12, muted=True)
    if goal.busy and _text_action(journey, "goal:cancel", "Cancel request", unit):
        journey.cancel_training_request()
    if goal.route_steps:
        _gap(unit)
        _text(journey, goal.route_title, unit, size=22, font=journey.app.font_manager.bold_font)
        _rich_text(journey, goal.route_summary, unit, muted=True)
        for index, step in enumerate(goal.route_steps):
            _gap(unit, 6)
            _text(journey, f"{index + 1:02d}  " + step.title, unit, font=journey.app.font_manager.bold_font)
            _rich_text(journey, step.detail, unit, size=13)
            if step.service:
                _text(journey, step.service, unit, size=12, muted=True)
            if step.verification:
                _text(journey, _T("Done when:") + " " + step.verification, unit, size=12, muted=True)
        if _button(journey, "goal:start", "Start this learning path", unit, primary=True, enabled=not goal.busy and not journey.running):
            journey.start_generated_route()
    _gap(unit)
    if _text_action(journey, "goal:saved", "Saved learning paths", unit):
        journey.visuals.saved_open = not journey.visuals.saved_open
    if journey.visuals.saved_open:
        _saved_page(journey, board, unit)
    journey.visuals.goal_height = max(240., (imgui.get_cursor_screen_pos()[1] - content_top) / unit + 50.)


def _saved_page(journey: JourneyController, board: JourneyBoardView, unit: float) -> None:
    _text(journey, "My training", unit, size=25, font=journey.app.font_manager.heavy_font)
    if not board.saved_courses:
        _text(journey, "Your saved learning paths will appear here.", unit, muted=True)
    for course in board.saved_courses:
        _text(journey, course.title, unit, size=19, font=journey.app.font_manager.bold_font)
        _rich_text(journey, course.summary, unit, size=13, muted=True)
        _progress(journey, "Practice progress", course.done, course.total, course.status, unit, _BLUE)
        if _button(journey, "saved:" + course.id, "Open learning path", unit):
            journey.select_saved_training(course.id)
        if course.has_completion:
            if _text_action(journey, "saved-result:" + course.id, "View last result", unit, enabled=not journey.running):
                journey.open_completion(course.id)
        _gap(unit)


def draw_journey_center(journey: JourneyController) -> None:
    """A full native, scrollable commission board with one image-led objective."""
    board = journey.board_snapshot()
    app = journey.app
    unit = ui_unit(app.screen_scale)
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    if min(safe.width, safe.height) <= 1:
        return
    size = (min(920 * unit, max(1., safe.width - 20 * unit)),
            min(740 * unit, max(1., safe.height - 20 * unit)))
    position = clamp_pos(journey._center_position or center_pos_in_safe(size, safe), size, safe)
    imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
    imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
    scope = push_shell_window()
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (20 * unit, 16 * unit))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (10 * unit, 7 * unit))
    imgui.push_font(app.font_manager.medium_font, 16 * unit * journey.app.font_manager.font_scale)
    try:
        if journey._center_focus_pending and not imgui.is_any_item_active() and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID):
            imgui.set_next_window_focus()
            journey._center_focus_pending = False
        shown, _ = imgui.begin("###InfHeartTrainingJourney", False, _WINDOW_FLAGS)
        try:
            if not shown:
                return
            x, y = imgui.get_window_pos()
            w, h = imgui.get_window_size()
            journey.window_rect = (x, y, w, h)
            _box(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit, color=_BODY, radius=12)
            app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="training:journey")
            _header(journey, unit)
            if not journey.visible:
                return
            _navigation(journey, board, unit)
            if board.page == "goal":
                _goal_page(journey, board, unit)
                return
            if board.page == "mine":
                _saved_page(journey, board, unit)
                return
            _course_board(journey, board, unit)

        finally:
            imgui.end()
    finally:
        imgui.pop_font()
        imgui.pop_style_var(2)
        scope.pop()


def _narration_sweep(journey: JourneyController, now: float, *, reduced: bool) -> float | None:
    """One highlight across the guide frame each time the narration reaches a new clause."""
    mask = journey.visuals.narration_mask
    rhythm = journey.narration_rhythm(now)
    if rhythm is None or rhythm.phase in {"pending", "quiet"}:
        mask.sample(now, active=False)
        return None
    mask.sample(now, cue_id=rhythm.cue_id + ":" + rhythm.phase, text=rhythm.text, progress=rhythm.progress,
                duration=rhythm.duration, visible_since=rhythm.started_at)
    return None if mask.last_pulse is None else sweep(now - mask.last_pulse, reduced=reduced)


def _outline(journey: JourneyController, step: JourneyCoachView, safe: Rect, unit: float) -> None:
    """The practice guide: the shared guide frame and chip on the target, and a pointer that glides to it."""
    # Popups own their controls and the guide must never point through one.
    if imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID):
        return
    target = clip_target(step.target_rect, safe)
    if target is None:
        return
    journey.control_rects["target"] = target
    visuals = journey.visuals
    # Live target geometry moves with layout and dragging; only a new step (or
    # "Point again") replays the glide, so a moving target never restarts it.
    key = step.course_id + ":" + str(step.step_index) + ":" + step.title
    if visuals.motion_key != key:
        visuals.motion_key = key
        visuals.point_again()
    now = monotonic()
    elapsed = animation_time(max(0., now - visuals.motion_started))
    reduce_motion = _reduced_motion(journey)
    interacting = (step.busy or step.help_busy or imgui.is_any_item_active()
                   or imgui.get_io().want_text_input
                   or any(imgui.is_mouse_down(button) or imgui.is_mouse_dragging(button) for button in (
                       imgui.MouseButton.LEFT, imgui.MouseButton.RIGHT, imgui.MouseButton.MIDDLE)))
    if interacting:
        visuals.motion_quiet_until = now + .75
    # While the user works the guide holds still: no sweep, breath or float.
    quiet = interacting or now < visuals.motion_quiet_until
    big = is_big(target, safe)
    frame, inner = frame_rect(target, safe, 3 * unit, guide_frame_extent(unit))
    inner = inner or big
    hud = journey.hud_rect
    middle = (target[0] + target[2] * .5, target[1] + target[3] * .5)
    origin = edge_point(hud, middle, unit) if hud is not None else middle
    # Each run glides and lands a little differently, as a hand would.
    seed = (key, visuals.motion_started)
    rest = rest_point(frame, unit, big=big, seed=seed)
    legs = () if reduce_motion else (glide_leg(origin, rest, .2, unit, seed=seed),)
    arrival = path_end(legs)
    since = max(0., elapsed - arrival)
    if quiet or reduce_motion:
        visuals.narration_mask.sample(animation_time(now), active=False)
        highlight = None
    else:
        highlight = _narration_sweep(journey, animation_time(now), reduced=reduce_motion)
        if highlight is None:
            highlight = sweep(elapsed - arrival, reduced=reduce_motion)
    still = quiet or reduce_motion
    tip = path_point(legs, elapsed) if legs else rest
    if elapsed >= arrival and not still:
        tip = (tip[0], tip[1] - 3 * unit * float_lift(since, reduced=reduce_motion))
    pointer_alpha = rest_alpha(since, big=big) if elapsed >= arrival else 1.
    font = journey.app.font_manager.bold_font
    label = _T(step.target_label, GUIDE_TCTX) if step.target_label else _T(step.title)
    number = str(step.step_index)
    chip = GuideChipSpec(label, number=number)
    chip_box = chip_rect(frame, guide_chip_size(chip, font, unit), safe, 8 * unit, inner=inner)
    dl = imgui.get_foreground_draw_list()
    # A broad scene target can overlap either automatic or user-dragged coach
    # placement. Foreground guidance must leave its text and buttons clear.
    for cx, cy, cw, ch in highlight_clip_rects(safe, hud, 3 * unit):
        dl.push_clip_rect((cx, cy), (cx + cw, cy + ch), True)
        try:
            if elapsed >= arrival:
                draw_guide_frame(dl, frame[:2], (frame[0] + frame[2], frame[1] + frame[3]),
                                 radius=(6 if inner else 10) * unit, unit=unit, inner=inner,
                                 breath=0. if still else breath(since, reduced=reduce_motion), sweep=highlight)
                draw_guide_chip(dl, chip_box, chip, font=font, unit=unit)
                draw_guide_ripple(dl, rest, ripple(visuals.motion_started + arrival, now, reduced=reduce_motion),
                                  unit=unit)
            draw_guide_pointer(dl, tip, GuidePointerSpec(badge=number), font=font, unit=unit, alpha=pointer_alpha,
                               trail=path_trail(legs, elapsed, unit))
        finally:
            dl.pop_clip_rect()
    journey.control_rects["guide:frame"] = frame
    journey.control_rects["guide:chip"] = chip_box
    journey.control_rects["guide:pointer"] = (tip[0], tip[1], 0., 0.)


def draw_journey_hud(journey: JourneyController) -> None:
    """Coach controls never complete a detected step merely because it was shown."""
    step = journey.coach_snapshot()
    if step is None:
        return
    native = course_identity(step.course_id)
    native_observe = bool(native and step.step_index == 2)
    native_render = bool(native and native[0] == 'render' and step.step_index >= 2)
    blocker = journey.host.action_blocker
    app = journey.app
    unit = ui_unit(app.screen_scale)
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    if min(safe.width, safe.height) <= 1:
        return
    width = min(400 * unit, max(1., safe.width - 20 * unit))
    imgui.push_font(app.font_manager.medium_font, 16 * unit * journey.app.font_manager.font_scale)
    text_width = max(1., width - 32 * unit)
    bubble_height = len(_rich_lines(journey, step.instruction, text_width, 14 * unit)) * 19.6 * unit * app.font_manager.font_scale
    title_height = _measure(journey, step.title, unit, text_width, 20)
    hint_height = _measure(journey, step.hint, unit, text_width) + 44 * unit if journey.help_open else 0.
    note = _T("Waiting for your confirmation in the preview") if step.awaiting_confirmation else step.error or step.note or step.target_unavailable
    note_height = _measure(journey, note, unit, text_width) + 6 * unit if note else 0.
    map_height = 198 * unit if journey.map_regions() else 0.
    help_height = _measure(journey, step.help_text, unit, text_width) + 40 * unit if step.help_text else 0.
    choices_height = len(step.choices) * 60 * unit
    help_actions_height = 215 * unit if journey.help_open and step.help_available else 0.
    controls_height = (39 * unit if step.action_label else 0.) + 30 * unit
    if blocker:
        controls_height += 38 * unit + _measure(journey, journey.host.blocked_action_message, unit, text_width, 13)
    if native_observe:
        controls_height += 64 * unit
    elif native and step.final_step:
        controls_height += 38 * unit
    elif is_canvas_course(step.course_id):
        controls_height += 34 * unit
    if native_render:
        controls_height += 38 * unit
    source_height = 0.
    if step.source_label:
        source_height += _measure(journey, step.source_label, unit, text_width, 12) + 6 * unit
        if step.source_image:
            source_height += min(145 * unit, text_width * .5) + 6 * unit
        if step.source_url:
            source_height += 30 * unit
        if journey.help_open and step.source_quote:
            source_height += _measure(journey, step.source_quote, unit, text_width, 12) + 6 * unit
    if step.verification:
        source_height += _measure(journey, step.verification, unit, text_width, 12) + 6 * unit
    final_height = _measure(journey, step.final_outcome, unit, text_width, 13) + 8 * unit if step.final_step and step.final_outcome else 0.
    content_height = final_height + 171 * unit + title_height + bubble_height + controls_height + hint_height + note_height + map_height + help_height + choices_height + help_actions_height + source_height
    pref = get_pref()
    clearance = coach_narration_clearance((safe.x_min, safe.y_min, safe.width, safe.height), unit,
        pref.activity_narration_mode != "OFF" and pref.activity_narration_frequency != "OFF")
    coach_safe = replace(safe, y_min=safe.y_min + clearance)
    size = (width, min(max(1., coach_safe.height - 20 * unit), content_height))
    default_pos = coach_position(size, (safe.x_min, safe.y_min, safe.width, safe.height), step.target_rect, unit)
    position = clamp_pos(journey._hud_position or default_pos, size, coach_safe)
    imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
    imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
    scope = push_shell_window()
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (16 * unit, 12 * unit))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (8 * unit, 6 * unit))
    try:
        shown, _ = imgui.begin("###InfHeartTrainingJourneyCoach", False, _WINDOW_FLAGS)
        try:
            if not shown:
                return
            x, y = imgui.get_window_pos()
            w, h = imgui.get_window_size()
            journey.hud_rect = (x, y, w, h)
            _box(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit, color=_PANEL, radius=12)
            app.overlay_manager.register_current_window(level=OverlayLevel.PINNED, owner="training:journey-coach")
            imgui.begin_disabled(step.awaiting_confirmation)
            _header(journey, unit, coach=True)
            _text(journey, _T("Last step" if step.final_step else "Current step") + f" · {min(step.step_index, step.step_total)} / {step.step_total}", unit, size=12, color=_completion_color() if step.final_step else (.55, .76, .98, 1.))
            _text(journey, step.title, unit, size=20, font=journey.app.font_manager.bold_font)
            _rich_text(journey, step.instruction, unit, size=14)
            if step.final_step and step.final_outcome:
                _rich_text(journey, step.final_outcome, unit, size=13, muted=True)
            if step.source_label:
                _text(journey, step.source_label, unit, size=12, muted=True)
                if step.source_image:
                    width = max(1., imgui.get_content_region_avail()[0])
                    x0, y0 = imgui.get_cursor_screen_pos()
                    height = min(145 * unit, width * .5)
                    _picture(journey, step.source_image, (x0, y0, width, height), unit)
                    imgui.dummy((width, height))
                if step.source_url and _text_action(journey, "source:open-original", "View this part in the original video", unit):
                    journey._request(journey.open_lesson_source)
                if journey.help_open and step.source_quote:
                    _rich_text(journey, step.source_quote, unit, size=12, muted=True)
            if step.verification:
                _text(journey, step.verification, unit, size=12, muted=True)
            _gap(unit, 4)
            _map_regions(journey, unit)
            completion = journey.visuals.completion_alpha(reduce_motion=_reduced_motion(journey))
            completion_color = _completion_color()
            progress_color = tuple(blue + (teal - blue) * completion for blue, teal in zip(_BLUE, completion_color))
            imgui.push_style_color(imgui.Col.PLOT_HISTOGRAM, progress_color)
            imgui.push_style_color(imgui.Col.FRAME_BG, _BODY)
            try:
                imgui.progress_bar(progress_fraction(step.completed, step.step_total), (min(118 * unit, text_width), 3 * unit), "")
                if completion:
                    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
                    cx, cy = hi[0] + 11 * unit, (lo[1] + hi[1]) * .5
                    imgui.get_window_draw_list().add_polyline(
                        ((cx - 3 * unit, cy), (cx, cy + 3 * unit), (cx + 6 * unit, cy - 4 * unit)),
                        imgui.get_color_u32((*completion_color[:3], completion)), imgui.DrawFlags.NONE, thickness=2 * unit)
                    journey.control_rects["step:confirmed"] = (cx - 4 * unit, cy - 5 * unit, 12 * unit, 10 * unit)
            finally:
                imgui.pop_style_color(2)
            if note:
                _rich_text(journey, note, unit, size=13, muted=not bool(step.error))
            for choice in step.choices:
                if _button(journey, "choice:" + choice.key, choice.label, unit):
                    journey.choose_training_material(choice.key)
                if choice.detail:
                    _text(journey, choice.detail, unit, size=11, muted=True)
            if step.action_label:
                if _button(journey, "act", step.action_label, unit, primary=True, enabled=step.action_enabled):
                    journey.perform_step()
            if blocker:
                _rich_text(journey, journey.host.blocked_action_message, unit, size=13)
                if _button(journey, "canvas:cancel-blocker", "Cancel current action to continue", unit, enabled=blocker[2]):
                    journey.host.cancel_blocking_action()
                journey.host.bind_blocking_action_cancel_rect(journey.control_rects['canvas:cancel-blocker'])
            if native_render and _button(journey, "native:save-render", "Save rendered PNG", unit):
                journey.save_native_render()
            if native_observe:
                if _text_action(journey, "native:restore", "Restore this step", unit):
                    journey.restore_native_step()
            elif native and step.final_step:
                if _text_action(journey, "native:resave", "Save verified project again", unit):
                    journey.resave_native_project()
            elif is_canvas_course(step.course_id):
                if _text_action(journey, "canvas:restore", "Restore this step", unit):
                    journey.host.restore_current_step()
            available = max(1., imgui.get_content_region_avail()[0])
            # "Point again" replays the guide's glide to a visible target.
            pointable = not step.awaiting_confirmation and step.target_rect is not None
            widths = (.38, .27, .29) if pointable else (.56, 0., .40)
            if _text_action(journey, "help", "Hide hint" if journey.help_open else "Hint and help", unit,
                            width=available * widths[0]):
                journey.toggle_help()
            if pointable:
                imgui.same_line()
                if _text_action(journey, "point", _T("Point again", GUIDE_TCTX), unit, width=available * widths[1]):
                    journey.visuals.point_again()
            imgui.same_line()
            if _text_action(journey, "skip", "Skip step", unit, width=available * widths[2], enabled=step.can_skip):
                journey.skip_step()
            if journey.help_open:
                _rich_text(journey, step.hint, unit, size=13, muted=True)
                if native and _text_action(journey, "native:hint", "Show more detail", unit):
                    journey.show_native_hint()
                if step.help_service:
                    _text(journey, step.help_service, unit, size=11, muted=True)
                if step.help_available:
                    _text(journey, "Adjustment request (optional)", unit, size=12, muted=True)
                    imgui.begin_disabled(step.help_busy)
                    try:
                        changed, text = imgui.input_text_multiline("##Journey:adjustment", step.help_goal,
                            (-1., 52 * unit), imgui.InputTextFlags.WORD_WRAP)
                        _record(journey, "help:goal")
                        if changed:
                            journey.update_training_adjustment(text)
                    finally:
                        imgui.end_disabled()
                    for index, (kind, label) in enumerate((("explain", "Explain this step"), ("stuck", "I am stuck"), ("replan", "Adjust remaining steps"))):
                        if native and kind == 'replan':
                            continue
                        if _text_action(journey, "help:" + kind, label, unit, enabled=not step.help_busy):
                            journey.request_training_help(kind)
                if step.help_busy:
                    _text(journey, "Preparing guidance…", unit, size=12, muted=True)
            if step.help_text:
                _rich_text(journey, step.help_text, unit, size=13)
            imgui.end_disabled()
        finally:
            imgui.end()
    finally:
        imgui.pop_style_var(2)
        scope.pop()
        imgui.pop_font()
    if not step.awaiting_confirmation:
        _outline(journey, step, (safe.x_min, safe.y_min, safe.width, safe.height), unit)


def _map_regions(journey: JourneyController, unit: float) -> None:
    if not journey.map_regions():
        return
    width = max(1., imgui.get_content_region_avail()[0])
    x, y = imgui.get_cursor_screen_pos()
    height = 190 * unit
    _diagram(journey, "workbench", (x, y, width, height), unit, practice=True)
    imgui.dummy((width, height))


def draw_journey_sample_card(journey: JourneyController) -> None:
    """A real local asset entry: inspect the resource, then place an owned object."""
    if not journey.sample_card_visible():
        return
    app = journey.app
    unit = ui_unit(app.screen_scale)
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    if min(safe.width, safe.height) <= 1:
        return
    size = (min(320 * unit, max(1., safe.width - 20 * unit)),
            min(440 * unit, max(1., safe.height - 20 * unit)))
    position = clamp_pos(journey.visuals.sample_position or (safe.x_min + 16 * unit, safe.y_min + 60 * unit), size, safe)
    imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
    imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
    scope = push_shell_window()
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (14 * unit, 12 * unit))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (8 * unit, 7 * unit))
    imgui.push_font(app.font_manager.medium_font, 16 * unit * journey.app.font_manager.font_scale)
    try:
        shown, _ = imgui.begin("###InfHeartTrainingSampleCard", False, _WINDOW_FLAGS)
        try:
            if not shown:
                return
            x, y = imgui.get_window_pos()
            width, height = imgui.get_window_size()
            journey.control_rects["sample_window"] = (x, y, width, height)
            _box(imgui.get_window_draw_list(), (x, y), (x + width, y + height), unit, color=_BODY, radius=22)
            app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="training:sample")
            available = max(1., imgui.get_content_region_avail()[0])
            header = draw_panel_header(app.font_manager, journey.visuals.sample_header, "TrainingSampleHeader",
                                       "Training sample · Local asset", material_icon("training"),
                                       compact=True, closable=False, draggable=True)
            journey.control_rects["sample_drag"] = header.title_rect
            if any(header.drag_delta):
                journey.visuals.sample_position = (x + header.drag_delta[0], y + header.drag_delta[1])
            px, py = imgui.get_cursor_screen_pos()
            picture_height = min(196 * unit, max(80 * unit, available * .76))
            _picture(journey, "day", (px, py, available, picture_height), unit)
            imgui.dummy((available, picture_height))
            _text(journey, "Exhibition pavilion", unit, size=16)
            _text(journey, "Preview the asset. Place it to create a scene object.", unit, size=12, muted=True)
            if _button(journey, "training.sample.preview", "Preview training sample", unit,
                       primary=not journey.can_place_sample()):
                journey.preview_sample()
            if imgui.is_item_visible():
                journey.observe_anchor("training.sample.preview", journey.control_rects["training.sample.preview"])
            if _button(journey, "training.sample.place", "Place training sample", unit,
                       primary=journey.can_place_sample(), enabled=journey.can_place_sample()):
                journey.place_sample()
            if imgui.is_item_visible():
                journey.observe_anchor("training.sample.place", journey.control_rects["training.sample.place"])
        finally:
            imgui.end()
    finally:
        imgui.pop_font()
        imgui.pop_style_var(2)
        scope.pop()


def draw_journey_demo(journey: JourneyController) -> bool:
    """Return true only after the local example or recorded plan was rendered.

    The controller owns completion observations; merely requesting the preview
    is insufficient, particularly while the texture decoder is still running.
    """
    step = journey.demo_snapshot()
    if step is None or not (step.artwork or step.comparison or step.plan_lines or step.preview_assets or step.result_media):
        return False
    app = journey.app
    unit = ui_unit(app.screen_scale)
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    if min(safe.width, safe.height) <= 1:
        return False
    demo_width = min(680 * unit, max(1., safe.width - 20 * unit))
    demo_height = 540 * unit
    if step.plan_lines:
        demo_height = 182 * unit + sum(_measure(journey, line, unit, demo_width - 56 * unit) + 18 * unit for line in step.plan_lines)
    size = (demo_width, min(demo_height, max(1., safe.height - 20 * unit)))
    default = (safe.x_min + 18 * unit, safe.y_min + 75 * unit)
    position = clamp_pos(journey.visuals.preview_position or default, size, safe)
    imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
    imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
    scope = push_shell_window()
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (16 * unit, 14 * unit))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (8 * unit, 7 * unit))
    imgui.push_font(app.font_manager.medium_font, 16 * unit * journey.app.font_manager.font_scale)
    ready = False
    try:
        shown, _ = imgui.begin("###InfHeartTrainingExample", False, _WINDOW_FLAGS | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        try:
            if not shown:
                return False
            x, y = imgui.get_window_pos()
            w, h = imgui.get_window_size()
            journey.control_rects["demo_window"] = (x, y, w, h)
            _box(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit, color=_BODY, radius=22)
            app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="training:example")
            available = max(1., imgui.get_content_region_avail()[0])
            header = draw_panel_header(app.font_manager, journey.visuals.preview_header, "TrainingExampleHeader",
                                       step.preview_title or "Teaching example", material_icon("training"),
                                       compact=True, draggable=True)
            journey.control_rects["close_demo"] = header.close_rect
            journey.control_rects["demo_drag"] = header.title_rect
            if any(header.drag_delta):
                journey.visuals.preview_position = (x + header.drag_delta[0], y + header.drag_delta[1])
            if header.closed:
                journey.close_demo()
                return False
            button_h = max(42 * unit, imgui.get_font_size() * 14 / 16 + 14 * unit)
            body_height = max(1., imgui.get_content_region_avail()[1] - button_h - 8 * unit)
            imgui.begin_child("##Journey:review-content", (0., body_height))
            try:
                badge, heading, explanation = preview_labels(step)
                _text(journey, "Training results" if step.result_media else badge, unit, size=12, color=_BLUE if step.is_local_sample else _completion_color())
                if step.result_media:
                    selected = next((item for item in step.result_media if item.key == journey.visuals.completion_media), step.result_media[0])
                    saved_artwork = journey.visuals.selected_artwork
                    journey.visuals.selected_artwork = selected.key
                    width = max(1., imgui.get_content_region_avail()[0])
                    px, py = imgui.get_cursor_screen_pos()
                    height = min(340 * unit, max(140 * unit, width * .65))
                    ready = _media_overlay(journey, step.result_media, (px, py, width, height), unit)
                    journey.visuals.completion_media = journey.visuals.selected_artwork
                    journey.visuals.selected_artwork = saved_artwork
                    journey.control_rects["demo:media"] = (px, py, width, height)
                    imgui.dummy((width, height))
                    if selected.caption:
                        _text(journey, selected.caption, unit, size=13, muted=True)
                elif step.plan_lines:
                    if _T(heading).strip() != _T(step.preview_title or "Teaching example").strip():
                        _text(journey, heading, unit, size=20, font=journey.app.font_manager.bold_font)
                    if explanation:
                        _text(journey, explanation, unit, size=13, muted=True)
                    for index, line in enumerate(step.plan_lines):
                        _gap(unit, 5)
                        _rich_text(journey, f"**{index + 1:02d}**  " + _T(line), unit, size=14)
                    ready = True
                else:
                    keys = step.preview_assets[:2] if step.preview_assets else ("day", "night") if step.comparison else (step.artwork,)
                    available = max(1., imgui.get_content_region_avail()[0])
                    stacked = available < 450 * unit or len(keys) == 1
                    picture_width = available if stacked else (available - 10 * unit) / 2
                    ready = True
                    for index, key in enumerate(keys):
                        if index and not stacked:
                            imgui.same_line()
                        height = min(340 * unit, max(140 * unit, picture_width * .76))
                        px, py = imgui.get_cursor_screen_pos()
                        painted = _picture(journey, key, (px, py, picture_width, height), unit)
                        imgui.dummy((picture_width, height))
                        ready = painted and ready
                    _text(journey, "Before: daylight · After: night mood" if step.comparison and step.is_local_sample else "Course result illustration" if step.is_local_sample else "Result from your submitted task", unit, size=13, muted=True)
                    if step.comparison:
                        _text(journey, "Keep the storefront structure. Change only the light and atmosphere.", unit)
            finally:
                imgui.end_child()
            label = step.confirmation_label or ("Confirm direction and continue" if step.plan_lines and not step.is_local_sample else "Confirm and continue")
            adjustment = bool(step.plan_lines and not step.is_local_sample)
            available = max(1., imgui.get_content_region_avail()[0])
            action_width = max(1., (available - imgui.get_style().item_spacing[0]) / 2) if adjustment else available
            if _button(journey, "confirm_demo", label, unit, width=action_width, primary=True, enabled=ready):
                journey.confirm_demo()
            if not ready and imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
                request_item_tooltip(_T("Wait for the preview to load before confirming"))
            if adjustment:
                imgui.same_line()
                if _button(journey, "demo:adjust", "Return to adjust", unit, width=action_width, color=_PANEL):
                    journey.close_demo()
        finally:
            imgui.end()
    finally:
        imgui.pop_font()
        imgui.pop_style_var(2)
        scope.pop()
    return ready


def _completion_summary_metrics(journey: JourneyController, result: JourneyCompletionView,
                                width: float, unit: float) -> tuple[str, float, float]:
    complete = result.status == "completed" and result.completed >= result.total and not result.skipped
    status = "Practice complete" if complete else "Practice session ended"
    text_width = max(1., width - 98 * unit)
    text = "**" + _T(status) + "**"
    status_height = len(_rich_lines(journey, text, text_width, 24 * unit)) * 1.4 * _rich_font_size(journey, 24 * unit)
    title_height = len(_rich_lines(journey, result.title, text_width, 16 * unit)) * 1.4 * _rich_font_size(journey, 16 * unit)
    return text, status_height, max(94 * unit, status_height + title_height + 34 * unit)


def _completion_tail_height(journey: JourneyController, result: JourneyCompletionView,
                            width: float, unit: float) -> float:
    """Reserve readable records before giving the remaining room to the image."""
    height = 0.
    spacing = 7 * unit
    if result.artifacts:
        height += 5 * unit + spacing + _measure(journey, "Your outputs", unit, width, 12) + spacing
        for artifact in result.artifacts:
            height += _measure(journey, artifact.label, unit, width, 14) + spacing
            if artifact.uri:
                height += 27 * unit + spacing
            if artifact.detail:
                height += _measure(journey, artifact.detail, unit, width, 12) + spacing
    if result.achievements:
        height += 5 * unit + spacing + _measure(journey, "This session", unit, width, 12) + spacing
        for achievement in result.achievements[:3]:
            height += len(_rich_lines(journey, "• " + _T(achievement), width, 14 * unit)) * 1.4 * _rich_font_size(journey, 14 * unit) + spacing
    if result.error:
        height += _measure(journey, result.error, unit, width, 13) + spacing
    if result.notice:
        height += _measure(journey, result.notice, unit, width, 12) + spacing
    return height + 8 * unit


def _completion_body(journey: JourneyController, result: JourneyCompletionView, unit: float) -> None:
    """Show the attempt's own outputs; no catalogue art can become a reward."""
    width = max(1., imgui.get_content_region_avail()[0])
    complete = result.status == "completed" and result.completed >= result.total and not result.skipped
    origin = tuple(imgui.get_cursor_screen_pos())
    text_width = max(1., width - 98 * unit)
    status_text, status_height, height = _completion_summary_metrics(journey, result, width, unit)
    dl = imgui.get_window_draw_list()
    _box(dl, origin, (origin[0] + width, origin[1] + height), unit, color=_PANEL, radius=10)
    entrance = journey.visuals.completion_entrance(reduce_motion=_reduced_motion(journey))
    radius = (22 + 3 * (1. - entrance)) * unit
    center = (origin[0] + 43 * unit, origin[1] + height * .5)
    color = _completion_color() if complete else _BLUE
    dl.add_circle_filled(center, radius, imgui.get_color_u32((*color[:3], .14 + .06 * (1. - entrance))))
    if complete:
        dl.add_polyline(((center[0] - 9 * unit, center[1]), (center[0] - 2 * unit, center[1] + 7 * unit),
                        (center[0] + 11 * unit, center[1] - 8 * unit)), imgui.get_color_u32(color),
                        imgui.DrawFlags.NONE, thickness=3 * unit)
    else:
        _label(journey, dl, (center[0] - radius, center[1] - radius),
               (center[0] + radius, center[1] + radius), f"{result.completed}/{result.total}",
               unit=unit, size=14, color=color, align=(.5, .5))
    _draw_rich(journey, status_text, (origin[0] + 82 * unit, origin[1] + 15 * unit),
               text_width, 24 * unit, _TEXT)
    _draw_rich(journey, result.title, (origin[0] + 82 * unit, origin[1] + status_height + 20 * unit),
               text_width, 16 * unit, _MUTED)
    imgui.dummy((width, height))
    if not complete:
        _text(journey, _T("Steps completed") + f" {result.completed} / {result.total}" +
              (" · " + _T("Skipped") + f" {result.skipped}" if result.skipped else ""), unit, size=12, muted=True)
    _gap(unit, 5)
    if result.media:
        if journey.visuals.completion_media not in {item.key for item in result.media}:
            journey.visuals.completion_media = result.media[0].key
        saved_artwork = journey.visuals.selected_artwork
        journey.visuals.selected_artwork = journey.visuals.completion_media
        px, py = imgui.get_cursor_screen_pos()
        tail_height = _completion_tail_height(journey, result, width, unit)
        remaining = imgui.get_content_region_avail()[1] - tail_height - 14 * unit
        picture_height = min(260 * unit, max(150 * unit, width * .5), max(150 * unit, remaining))
        _media_overlay(journey, result.media, (px, py, width, picture_height), unit)
        journey.visuals.completion_media = journey.visuals.selected_artwork
        journey.visuals.selected_artwork = saved_artwork
        journey.control_rects["completion:media"] = (px, py, width, picture_height)
        imgui.dummy((width, picture_height))
    else:
        _text(journey, "Practice record", unit, size=15, font=journey.app.font_manager.bold_font)
        _text(journey, "Your training scene is ready to inspect" if result.has_scene else "This lesson records the operations you practiced", unit, size=13, muted=True)
    if result.artifacts:
        _gap(unit, 5)
        _text(journey, "Your outputs", unit, size=12, muted=True)
        for artifact in result.artifacts:
            _text(journey, artifact.label, unit, size=14, font=journey.app.font_manager.bold_font)
            if artifact.uri:
                if _text_action(journey, "completion:artifact:" + artifact.key, Path(artifact.uri).name,
                                unit, width=width):
                    journey.open_completion_artifact(artifact.key)
                if imgui.is_item_hovered():
                    request_item_tooltip(_T("Open containing folder") + "\n" + artifact.uri)
            if artifact.detail:
                _text(journey, artifact.detail, unit, size=12, muted=True)
    if result.achievements:
        _gap(unit, 5)
        _text(journey, "This session", unit, size=12, muted=True)
        for achievement in result.achievements[:3]:
            _rich_text(journey, "• " + _T(achievement), unit, size=14)
    if result.error:
        _text(journey, result.error, unit, size=13, color=_PINK)
    if result.notice:
        _text(journey, result.notice, unit, size=12, muted=True)


def draw_journey_completion(journey: JourneyController) -> None:
    """Retain completion until the user chooses where to go next."""
    result = journey.completion_snapshot()
    if result is None:
        return
    app = journey.app
    unit = ui_unit(app.screen_scale)
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    if min(safe.width, safe.height) <= 1:
        return
    if journey.visuals.completion_attempt != result.attempt_id:
        journey.visuals.completion_attempt = result.attempt_id
        journey.visuals.completion_started = monotonic()
        journey.visuals.completion_animation_skipped = False
        journey.visuals.completion_media = ""
    window_width = min(730 * unit, max(1., safe.width - 20 * unit))
    desired_height = 690 * unit
    if not result.media:
        content_width = max(1., window_width - 40 * unit)
        _status, _status_height, summary_height = _completion_summary_metrics(journey, result, content_width, unit)
        record_text = "Your training scene is ready to inspect" if result.has_scene else "This lesson records the operations you practiced"
        content_height = summary_height + _completion_tail_height(journey, result, content_width, unit)
        content_height += _measure(journey, "Practice record", unit, content_width, 15)
        content_height += _measure(journey, record_text, unit, content_width, 13) + 40 * unit
        if result.status != "completed" or result.skipped:
            content_height += 25 * unit
        _, _, footer_height = _completion_footer_layout(journey, content_width, unit)
        desired_height = min(430 * unit, max(350 * unit, content_height + footer_height + 76 * unit))
    size = (window_width, min(desired_height, max(1., safe.height - 20 * unit)))
    position = clamp_pos(journey.visuals.completion_position or center_pos_in_safe(size, safe), size, safe)
    imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
    imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
    scope = push_shell_window()
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (16 * unit, 14 * unit))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (8 * unit, 7 * unit))
    imgui.push_font(app.font_manager.medium_font, 16 * unit * app.font_manager.font_scale)
    try:
        shown, _ = imgui.begin("###InfHeartTrainingCompletion", False,
                              _WINDOW_FLAGS | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        try:
            if not shown:
                return
            x, y = imgui.get_window_pos()
            w, h = imgui.get_window_size()
            journey.control_rects["completion_window"] = (x, y, w, h)
            _box(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit, color=_BODY, radius=12)
            app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner="training:completion")
            header = draw_panel_header(app.font_manager, journey.visuals.completion_header,
                "##TrainingCompletionHeader", "Training results", material_icon("training"),
                draggable=True, compact=True)
            journey.control_rects["completion:close"] = header.close_rect
            journey.control_rects["completion:drag"] = header.title_rect
            if any(header.drag_delta):
                journey.visuals.completion_position = (x + header.drag_delta[0], y + header.drag_delta[1])
            if header.closed:
                journey.return_from_completion()
                return
            if imgui.is_window_hovered(imgui.HoveredFlags.CHILD_WINDOWS) and imgui.is_mouse_clicked(0):
                journey.visuals.completion_animation_skipped = True
            width = max(1., imgui.get_content_region_avail()[0])
            stacked, separate, footer_height = _completion_footer_layout(journey, width, unit)
            body_height = max(1., imgui.get_content_region_avail()[1] - footer_height)
            imgui.begin_child("##Journey:completion-content", (0., body_height))
            try:
                _completion_body(journey, result, unit)
            finally:
                imgui.end_child()
            gap = imgui.get_style().item_spacing[0]
            row_width = max(1., width - 2 * gap)
            action_width = width if stacked else row_width * .42
            label = "View practice work" if result.has_scene else "View results"
            if _button(journey, "completion:continue", label, unit, width=action_width,
                       primary=True, enabled=result.can_continue):
                journey.continue_completion()
            if not stacked:
                imgui.same_line()
            return_width = width if separate else max(1., (width - gap) / 2) if stacked else row_width * .36
            if _button(journey, "completion:return", "Return to training ground", unit, width=return_width, color=_PANEL):
                journey.return_from_completion()
            if not separate:
                imgui.same_line()
            if _button(journey, "completion:restart", "Practice again", unit, width=max(1., imgui.get_content_region_avail()[0]), color=_PANEL):
                journey.restart_completion()
        finally:
            imgui.end()
    finally:
        imgui.pop_font()
        imgui.pop_style_var(2)
        scope.pop()


def draw_journey_completion_return(journey: JourneyController) -> None:
    """Keep an explicit exit from the retained training workspace."""
    result = journey.completion_snapshot()
    if result is None:
        return
    app = journey.app
    unit = ui_unit(app.screen_scale)
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    if min(safe.width, safe.height) <= 1:
        return
    size = (min(365 * unit, max(1., safe.width - 20 * unit)), min(64 * unit, max(1., safe.height - 20 * unit)))
    position = clamp_pos((safe.x_min + safe.width - size[0] - 10 * unit, safe.y_min + 20 * unit), size, safe)
    imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
    imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
    scope = push_shell_window()
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (12 * unit, 10 * unit))
    imgui.push_font(app.font_manager.medium_font, 14 * unit * app.font_manager.font_scale)
    try:
        shown, _ = imgui.begin("###InfHeartTrainingCompletionReturn", False, _WINDOW_FLAGS)
        try:
            if not shown:
                return
            x, y = imgui.get_window_pos()
            w, h = imgui.get_window_size()
            journey.control_rects["completion_window"] = (x, y, w, h)
            _box(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit, color=_PANEL, radius=10)
            app.overlay_manager.register_current_window(level=OverlayLevel.PINNED, owner="training:completion-return")
            width = max(1., imgui.get_content_region_avail()[0])
            if _button(journey, "completion:reopen", "Training results", unit, width=width * .42):
                journey.open_completion(result.course_id)
            imgui.same_line()
            if _button(journey, "completion:return", "Return to original project", unit, width=max(1., imgui.get_content_region_avail()[0])):
                journey.return_from_completion()
        finally:
            imgui.end()
    finally:
        imgui.pop_font()
        imgui.pop_style_var()
        scope.pop()
