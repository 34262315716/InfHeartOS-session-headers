"""Immutable native training presentation and geometry, independent of Blender."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import isfinite
from typing import Literal


Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class JourneyMediaView:
    key: str
    label: str
    kind: Literal["file", "image", "workbench", "render", "comparison", "delivery", "recovery"] = "image"
    caption: str = ""


@dataclass(frozen=True)
class JourneyCompletionView:
    attempt_id: str
    course_id: str
    title: str
    status: str
    completed: int
    total: int
    skipped: int = 0
    achievements: tuple[str, ...] = ()
    media: tuple[JourneyMediaView, ...] = ()
    has_scene: bool = False
    error: str = ""
    notice: str = ""
    can_continue: bool = True
    artifacts: tuple[JourneyChoiceView, ...] = ()


@dataclass(frozen=True)
class JourneyRouteStepView:
    title: str
    detail: str = ""
    service: str = ""
    verification: str = ""
    optional: bool = False


@dataclass(frozen=True)
class JourneyGoalView:
    text: str = ""
    service: str = ""
    ready: bool = False
    busy: bool = False
    error: str = ""
    route_id: str = ""
    course_id: str = ""
    route_title: str = ""
    route_summary: str = ""
    route_steps: tuple[JourneyRouteStepView, ...] = ()
    route_notice: str = ""
    phase: str = "idle"
    elapsed: float = 0.
    model_key: str = ""
    model_options: tuple[tuple[str, str], ...] = ()
    goal_kind: str = ""
    received_chars: int = 0


@dataclass(frozen=True)
class JourneyCourseView:
    id: str
    number: str
    title: str
    summary: str
    outcome: str
    artwork: str = "day"
    duration: str = ""
    offline_done: int = 0
    offline_total: int = 1
    live_done: int = 0
    live_total: int = 1
    offline_status: str = "not_started"
    live_status: str = "not_started"
    live_available: bool = False
    live_reason: str = ""
    status: str = ""
    done: int = 0
    total: int = 0
    media: tuple[JourneyMediaView, ...] = ()
    section: str = "legacy"
    industry: str = ""
    story: str = ""
    optional_parent: str = ""
    next_course_id: str = ""
    has_completion: bool = False
    replay_steps: tuple[JourneyChoiceView, ...] = ()
    foreign_file: bool = False


@dataclass(frozen=True)
class JourneyBoardView:
    courses: tuple[JourneyCourseView, ...]
    selected_course_id: str
    invitation: bool = False
    error: str = ""
    notice: str = ""
    page: str = "courses"
    goal: JourneyGoalView | None = None
    saved_courses: tuple[JourneyCourseView, ...] = ()

    @property
    def selected(self) -> JourneyCourseView | None:
        return next((course for course in self.courses if course.id == self.selected_course_id),
                    self.courses[0] if self.courses else None)


@dataclass(frozen=True)
class JourneyChoiceView:
    key: str
    label: str
    detail: str = ""
    uri: str = ""


@dataclass(frozen=True)
class JourneyCoachView:
    course_id: str
    chapter: str
    title: str
    instruction: str
    hint: str
    step_index: int
    step_total: int
    completed: int = 0
    action_label: str = ""
    action_enabled: bool = True
    note: str = ""
    error: str = ""
    target_rect: Rect | None = None
    # What the target is, as the guide chip beside it names it (a message id); empty uses the title.
    target_label: str = ""
    target_unavailable: str = ""
    mode: str = "demo"
    artwork: str = ""
    comparison: bool = False
    plan_lines: tuple[str, ...] = ()
    preview_title: str = ""
    is_local_sample: bool = True
    preview_assets: tuple[str, ...] = ()
    help_busy: bool = False
    help_text: str = ""
    help_goal: str = ""
    origin_label: str = ""
    help_service: str = ""
    help_available: bool = False
    can_skip: bool = True
    choices: tuple[JourneyChoiceView, ...] = ()
    busy: bool = False
    source_label: str = ""
    source_image: str = ""
    source_quote: str = ""
    source_url: str = ""
    verification: str = ""
    final_step: bool = False
    final_outcome: str = ""
    awaiting_confirmation: bool = False
    confirmation_label: str = ""
    result_media: tuple[JourneyMediaView, ...] = ()


def progress_fraction(done: int, total: int) -> float:
    return min(1.0, max(0.0, done / max(1, total)))


def preview_labels(step: JourneyCoachView) -> tuple[str, str, str]:
    """Keep prepared request review distinct from a task's actual output."""
    if step.plan_lines:
        if step.is_local_sample:
            return ("LOCAL SAMPLE · No model request", "Teaching example",
                    "This is a prepared teaching example, not a live model reply.")
        if step.origin_label:
            return (step.origin_label, step.preview_title or "Practice details", "")
        return ("REQUEST REVIEW · No request sent", "Review this request", "")
    return ("LOCAL SAMPLE · No model request" if step.is_local_sample else step.origin_label or "YOUR TASK RESULT", "", "")


_NARRATION_BREAKS = frozenset(",.;:!?，。；：！？\n")


def _narration_boundaries(text: str) -> tuple[float, ...]:
    """Locate phrase transitions, with readable chunks for long unbroken text."""
    content = tuple(index for index, char in enumerate(text) if char.isalnum())
    if not content:
        return ()
    last_content = content[-1]
    boundaries: list[float] = []
    chunk = 0.
    for index, char in enumerate(text):
        if char.isalnum():
            chunk += 1. if ord(char) > 127 else .32
        punctuation = char in _NARRATION_BREAKS and chunk > 0.
        long_phrase = chunk >= 18. and (ord(char) > 127 or char.isspace())
        if (punctuation or long_phrase) and index < last_content:
            boundaries.append((index + 1) / len(text))
            chunk = 0.
    return tuple(boundaries)


@dataclass
class NarrationMaskRhythm:
    """Pure presentation state for the guide frame's highlight, aligned with visible speech.

    The practice guide sweeps its frame once at each ``last_pulse``; ``sample``
    still returns the strength of the former wash so tests can see a pulse.

    Supply a stable cue ID and actual reveal progress for speech. With progress
    omitted, elapsed visible time follows the supplied subtitle reading duration.
    ``None`` means no valid visible teaching sentence: use the ordinary reminder.
    Dropped boundaries are consumed, never queued for a later burst.
    """

    cue_id: str = ""
    text: str = ""
    visible_since: float | None = None
    progress: float = 0.
    last_pulse: float | None = None
    _last_now: float | None = None
    _boundary: int = 0
    _boundaries: tuple[float, ...] = field(default=(), repr=False)

    def reset(self) -> None:
        """Release all rhythm state when its owning training view closes."""
        self._forget_cue()
        self.last_pulse = self._last_now = None

    def _forget_cue(self) -> None:
        self.cue_id = self.text = ""
        self.visible_since = None
        self.progress = 0.
        self._boundary = 0
        self._boundaries = ()

    def sample(self, now: float, *, cue_id: str = "", text: str = "",
               progress: float | None = None, duration: float | None = None,
               active: bool = True, visible_since: float | None = None) -> float | None:
        if not isfinite(now) or now < 0.:
            self._forget_cue()
            return None
        if self._last_now is not None and now < self._last_now:
            self.reset()
        self._last_now = now
        valid_progress = progress is None or isfinite(progress)
        valid_duration = duration is None or isfinite(duration) and duration > 0.
        valid_start = visible_since is None or isfinite(visible_since) and 0. <= visible_since <= now
        if not active or not cue_id or not text.strip() or not valid_progress or not valid_duration or not valid_start:
            self._forget_cue()
            return None
        fresh = self.cue_id != cue_id or self.text != text
        if fresh:
            self._forget_cue()
            self.cue_id, self.text = cue_id, text
            self.visible_since = now if visible_since is None else visible_since
            self._boundaries = _narration_boundaries(text)
        if progress is None:
            reading = duration if duration is not None else max(3., sum(
                1. if ord(char) > 127 else .32 for char in text if char.isalnum()) / 6.)
            progress = (now - self.visible_since) / reading
        self.progress = max(self.progress, min(1., max(0., progress)))
        boundary = sum(point <= self.progress for point in self._boundaries)
        pulse_at = self.visible_since if fresh else now
        # Joining an already visible sentence does not replay earlier clauses.
        wants_pulse = fresh and now - pulse_at < 1.5 or not fresh and boundary > self._boundary
        if wants_pulse and (self.last_pulse is None or pulse_at - self.last_pulse >= 1.8):
            self.last_pulse = pulse_at
        self._boundary = boundary
        if self.last_pulse is None:
            return 0.
        elapsed = now - self.last_pulse
        if not 0. <= elapsed < 1.5:
            return 0.
        return .14 * min(1., elapsed / .12, (1.5 - elapsed) / .65)


def clip_target(rect: Rect | None, safe: Rect) -> Rect | None:
    if rect is None or not all(isfinite(value) for value in (*rect, *safe)):
        return None
    x, y, width, height = rect
    sx, sy, sw, sh = safe
    if min(width, height, sw, sh) <= 0:
        return None
    left, top = max(x, sx), max(y, sy)
    right, bottom = min(x + width, sx + sw), min(y + height, sy + sh)
    return (left, top, right - left, bottom - top) if right > left and bottom > top else None


def highlight_clip_rects(safe: Rect, coach: Rect | None, padding: float = 0.0) -> tuple[Rect, ...]:
    """Partition the visible viewport without painting across the coach window."""
    if clip_target(safe, safe) is None:
        return ()
    if coach is None:
        return (safe,)
    x, y, width, height = coach
    gap = max(0.0, padding) if isfinite(padding) else 0.0
    covered = clip_target((x - gap, y - gap, width + gap * 2, height + gap * 2), safe)
    if covered is None:
        return (safe,)
    sx, sy, sw, sh = safe
    x, y, width, height = covered
    candidates = (
        (sx, sy, sw, y - sy),
        (sx, y + height, sw, sy + sh - y - height),
        (sx, y, x - sx, height),
        (x + width, y, sx + sw - x - width, height),
    )
    return tuple(rect for rect in candidates if rect[2] > 0.0 and rect[3] > 0.0)


def center_layout(width: float, height: float, unit: float) -> tuple[bool, float, float]:
    """Stack chapters above the selected commission when two columns cannot fit."""
    wide = width >= 570.0 * unit
    rail = min(182.0 * unit, max(156.0 * unit, width * .208)) if wide else width
    hero_height = min(320.0 * unit, max(230.0 * unit, height * .60))
    return wide, rail, hero_height


def coach_narration_clearance(safe: Rect, unit: float, enabled: bool) -> float:
    """Keep a stable teaching subtitle lane above the coach in narrow windows."""
    if not enabled or safe[2] >= 900 * unit:
        return 0.0
    return min(160 * unit, max(0.0, safe[3] - 240 * unit))


def coach_position(size: tuple[float, float], safe: Rect, target: Rect | None,
                   unit: float) -> tuple[float, float]:
    """Prefer the right edge, then use the opposite side of the actual target."""
    sx, sy, sw, sh = safe
    width, height = size
    top = min(sy + 80 * unit, max(sy, sy + sh - height - 10 * unit))
    positions = ((max(sx, sx + sw - width - 10 * unit), top),
                 (min(sx + 10 * unit, max(sx, sx + sw - width)), top))
    if target is None:
        return positions[0]
    tx, ty, tw, th = target
    def overlap(position: tuple[float, float]) -> float:
        x, y = position
        return max(0., min(x + width, tx + tw) - max(x, tx)) * max(0., min(y + height, ty + th) - max(y, ty))
    return min(positions, key=overlap)


@lru_cache(maxsize=64)
def course_media(course: JourneyCourseView) -> tuple[JourneyMediaView, ...]:
    """Use relevant, explicitly catalogued previews; never substitute another topic."""
    if course.media:
        return course.media
    if course.section == "skills":
        return ()
    mapping = {
        "00": (JourneyMediaView("workbench", "Workbench overview", "workbench"),),
        "01": (JourneyMediaView("day", "First version", caption="Target example"),),
        "02": (JourneyMediaView("day", "Before"), JourneyMediaView("night", "After")),
        "03": (JourneyMediaView("blockout", "Structure"), JourneyMediaView("day", "Target example")),
        "04": (JourneyMediaView("oversized", "Before"), JourneyMediaView("corrected", "After")),
        "05": (JourneyMediaView("delivery", "Files and preview", "delivery"),),
        "EX": (JourneyMediaView("oversized", "Incorrect change"), JourneyMediaView("corrected", "Restored state")),
    }
    return mapping.get(course.number, ())
