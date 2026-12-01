"""Detached customization previews derived from the actual presentation policies.

Nothing in this module reads RNA, configures a process-wide policy or starts a
task. The miniature narration sequence uses its own pure controller and clock.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from math import isfinite
from types import MappingProxyType
from typing import Iterable, Literal, Mapping

from ..agent.runtime.narration import NarrationController, NarrationPreferences
from ..customization.model import (
    DIRECTION_PRESETS, FIELDS, PROFESSION_RECOMMENDATIONS, DraftSession, Value,
)
from ..gui.effects_policy import BUDGETS, EffectsBudget
from ..scene_actions.suggestion_policy import policy_from_value, should_offer


FIELD_SCENES: Mapping[str, str] = MappingProxyType({
    "customization_direction": "direction", "customization_profession": "profession",
    "ui_theme": "theme", "assistant_presence": "assistant",
    "suggestion_policy": "suggestions", "card_presentation": "cards",
    "sound_theme": "operation_audio", "sound_enabled": "operation_audio", "feedback_task_sounds_enabled": "task_audio",
    "feedback_muted": "operation_audio", "sound_volume": "volume",
    "activity_narration_mode": "narration", "activity_narration_sound_mode": "voice",
    "activity_narration_frequency": "frequency", "activity_narration_sound_frequency": "frequency",
    "activity_narration_volume": "voice", "activity_narration_completion_sound": "task_audio",
    "activity_narration_completion_volume": "task_audio",
    "ui_corner_style": "corners", "corner_smoothing": "corners", "corner_radius_scale": "corners",
    "ui_scale_percent": "scale", "ui_scale_mode": "scale", "ui_pre_scale": "scale",
    "settings_density": "density", "ui_effects_profile": "effects",
    "ui_reduce_motion": "effects", "activity_island_reduce_motion": "effects",
    "activity_celebration": "narration", "activity_narration_tone": "narration",
    "auto_open_subagent_windows": "assistant", "review": "review",
})
_CATEGORIES = frozenset(spec.category for spec in FIELDS.values())


def scene_for_field(key: str) -> str:
    """Unknown fields fail visibly instead of falling back to an unrelated scene."""
    return FIELD_SCENES[key]


@dataclass(frozen=True)
class PreviewSnapshot:
    values: Mapping[str, Value]
    current_values: Mapping[str, Value]
    focused_key: str
    scene: str
    source: Literal["draft", "current"]
    changed_keys: tuple[str, ...]
    manual_keys: frozenset[str]
    pending_keys: tuple[str, ...]
    categories: frozenset[str]
    recommendation: str
    review: bool

    @property
    def preserved_manual_keys(self) -> tuple[str, ...]:
        preset = DIRECTION_PRESETS.get(str(self.values["customization_direction"]), {})
        return tuple(key for key in FIELDS if key in self.manual_keys and key in preset
                     and self.values[key] != preset[key])


def build_preview_snapshot(session: DraftSession, focused_key: str, *,
                           source: Literal["draft", "current"] = "draft",
                           categories: Iterable[str] | None = None,
                           review: bool = False) -> PreviewSnapshot:
    """Freeze current, draft or the exact category-filtered application target.

    Pending dice candidates only contribute marker keys. They are never merged
    into values. Unselected review categories retain the session's current value,
    matching apply_preferences after its existing conflict check succeeds.
    """
    if source not in {"draft", "current"}:
        raise ValueError("Unknown preview source")
    scene = scene_for_field(focused_key)
    selected = _CATEGORIES if categories is None else frozenset(categories)
    if not selected <= _CATEGORIES:
        raise ValueError("Unknown preference category")
    current = {key: spec.validate(session.current[key]) for key, spec in FIELDS.items()}
    values = current.copy()
    if source == "draft":
        values.update({key: spec.validate(session.draft[key]) for key, spec in FIELDS.items()
                       if not review or spec.category in selected})
    return PreviewSnapshot(
        MappingProxyType(values), MappingProxyType(current), focused_key, scene, source,
        tuple(key for key in FIELDS if values[key] != current[key]),
        frozenset(session.manual_keys), tuple(key for key in FIELDS if key in session.suggestions),
        selected, ("" if values["customization_profession"] == "NONE"
                   else PROFESSION_RECOMMENDATIONS[str(values["customization_profession"])]), review,
    )


def _values(snapshot: PreviewSnapshot | Mapping[str, Value]) -> Mapping[str, Value]:
    return snapshot.values if isinstance(snapshot, PreviewSnapshot) else snapshot


@dataclass(frozen=True)
class AssistantPreview:
    presence: str
    quiet: bool
    expressive: bool
    welcome_visible: bool
    task_access: bool = True
    approval_access: bool = True


def assistant_preview(snapshot: PreviewSnapshot, *, focus: bool = False) -> AssistantPreview:
    """Match activity_island_view and the app's idle welcome visibility."""
    presence = str(snapshot.values["assistant_presence"])
    quiet = presence in {"FOCUS", "QUIET"} or focus
    return AssistantPreview(presence, quiet, not quiet and presence == "EXPRESSIVE", not quiet)


@dataclass(frozen=True)
class SuggestionPreview:
    mode: str
    automatic: bool
    force_minimum: bool
    offered: bool
    explicit_request: bool
    has_model_suggestions: bool


def suggestion_preview(snapshot: PreviewSnapshot, *, explicit_request: bool = False,
                       has_model_suggestions: bool = True) -> SuggestionPreview:
    policy = policy_from_value(snapshot.values["suggestion_policy"])
    return SuggestionPreview(policy.mode, policy.automatic, policy.force_minimum,
                             should_offer(policy, explicit_request=explicit_request,
                                          has_model_suggestions=has_model_suggestions),
                             explicit_request, has_model_suggestions)


@dataclass(frozen=True)
class DensityPreview:
    density: str
    horizontal_padding: float
    vertical_padding: float
    heading_gap: float
    row_gap: float
    scope: str = "settings"


def density_preview(snapshot: PreviewSnapshot, *, unit: float = 1.0) -> DensityPreview:
    """Exact item padding/heading values used by SettingsPanel, including border."""
    density = str(snapshot.values["settings_density"])
    border = max(1.0, unit * 3)
    if density == "COMPACT":
        horizontal, vertical = max(10., unit * 16), max(8., unit * 10)
    elif density == "STANDARD":
        horizontal, vertical = max(11., unit * 20), max(9., unit * 14)
    else:
        horizontal, vertical = max(12., unit * 24), max(10., unit * 18)
    compact = density == "COMPACT"
    return DensityPreview(density, horizontal + border, vertical + border,
                          unit * (12 if compact else 20), unit * (10 if compact else 18))


@dataclass(frozen=True)
class EffectsPreview:
    budget: EffectsBudget
    reduced_motion: bool
    automatic_video: bool
    activity_reduced_motion: bool

    @property
    def animation_fps(self) -> int:
        return 0 if self.reduced_motion else self.budget.animation_fps


def effects_preview(snapshot: PreviewSnapshot) -> EffectsPreview:
    values = snapshot.values
    budget = BUDGETS[str(values["ui_effects_profile"])]
    reduce = bool(values["ui_reduce_motion"])
    reduced = reduce or budget.animation_fps == 0
    return EffectsPreview(budget, reduced, budget.automatic_video and not reduce,
                          reduced or bool(values["activity_island_reduce_motion"]))


@dataclass(frozen=True)
class ScalePreview:
    mode: str
    percent: float
    current_percent: float
    ratio: float


def scale_preview(snapshot: PreviewSnapshot, *, automatic_percent: float = 100.0,
                  view_scale: float = 1.0) -> ScalePreview:
    """Compare physical text size without fitting the whole example back down.

    The caller supplies the current monitor's AUTO percentage relative to the
    same Blender view-scale baseline. Legacy exact ui_pre_scale takes precedence
    over the rounded percentage, just as resolve_display_scale does. The minimum
    readable size is physical, so its preference percentage depends on Blender's
    view scale; its upper clamp also matches the display-scale resolver.
    """
    if not isfinite(automatic_percent) or automatic_percent <= 0:
        raise ValueError("Automatic scale must be positive and finite")
    if not isfinite(view_scale) or view_scale <= 0:
        raise ValueError("Blender view scale must be positive and finite")
    mode = str(snapshot.values["ui_scale_mode"])
    percent = automatic_percent if mode == "AUTO" else float(snapshot.values["ui_pre_scale"]) * 200
    current = (automatic_percent if snapshot.current_values["ui_scale_mode"] == "AUTO"
               else float(snapshot.current_values["ui_pre_scale"]) * 200)
    selected_size = max(1.0, min(16.0, view_scale * percent / 100.0))
    current_size = max(1.0, min(16.0, view_scale * current / 100.0))
    return ScalePreview(mode, percent, current, selected_size / current_size)


@dataclass(frozen=True)
class AudioPreview:
    muted: bool
    operation_allowed: bool
    task_allowed: bool
    speech_allowed: bool
    completion_allowed: bool
    operation_gain: float
    task_gain: float
    speech_gain: float
    completion_gain: float
    operation_reason: str
    task_reason: str
    speech_reason: str
    completion_reason: str


def audio_policy(snapshot: PreviewSnapshot | Mapping[str, Value]) -> AudioPreview:
    """Draft equivalent of feedback_policy plus the owning consumer's gates.

    Explicit samples bypass these gates in the audio controller, never by
    writing preferences. Completion chimes require task sounds and a visible
    commentary event; STATUS is allowed to speak by the real consumer.
    """
    values = _values(snapshot)
    muted = bool(values["feedback_muted"])
    gain, voice_gain = float(values["sound_volume"]), float(values["activity_narration_volume"])
    completion_gain = float(values["activity_narration_completion_volume"])
    narration = values["activity_narration_mode"] != "OFF" and values["activity_narration_frequency"] != "OFF"

    def reason(enabled: bool, volume: float, *, commentary: bool = False) -> str:
        if muted:
            return "Automatic feedback is muted"
        if not enabled:
            return "This sound channel is off"
        if volume <= 0:
            return "The preview volume is zero"
        if commentary and not narration:
            return "Automatic commentary is off"
        return ""

    operation_reason = reason(bool(values["sound_enabled"]), gain)
    task_reason = reason(bool(values["feedback_task_sounds_enabled"]), gain)
    speech_reason = reason(values["activity_narration_sound_mode"] != "OFF", voice_gain, commentary=True)
    completion_reason = reason(bool(values["activity_narration_completion_sound"])
                               and bool(values["feedback_task_sounds_enabled"]), completion_gain, commentary=True)
    return AudioPreview(muted, not operation_reason, not task_reason, not speech_reason, not completion_reason,
                        gain, gain, voice_gain, completion_gain,
                        operation_reason, task_reason, speech_reason, completion_reason)


@dataclass(frozen=True)
class PreviewNarrationEvent:
    key: str
    label: str
    seconds: float
    subtitle: bool = False
    speech: bool = False
    completion: bool = False
    reason: str = ""
    displayed_at: float | None = None
    priority: int = 2


@dataclass(frozen=True)
class _SampleStep:
    identifier: str
    status: str
    content: str


@dataclass(frozen=True)
class _SampleRecord:
    status: str
    narration_action: tuple[str, str, str, str, str, str, int] = ("", "", "", "", "", "", 0)
    task_steps: tuple[_SampleStep, ...] = ()
    result_ready: bool = False
    kind: str = "agent"
    key: str = "customization:local-preview"
    actor_name: str = "InfHeartOS"
    title: str = "Edit an image"
    background: bool = False


_TIMELINE = (
    PreviewNarrationEvent("start", "Start", 0),
    PreviewNarrationEvent("processing", "Processing", 5),
    PreviewNarrationEvent("detail", "Next sub-step", 8),
    PreviewNarrationEvent("waiting", "Waiting for approval", 12),
    PreviewNarrationEvent("completion", "Completed", 16),
)
_ACTION = ("preview-edit", "edit", "running", "Image", "Adjust lighting", "", 0)
_SAMPLES = (
    _SampleRecord("running"),
    _SampleRecord("running", _ACTION, (_SampleStep("edit", "in_progress", "Adjust lighting"),
                                      _SampleStep("next", "pending", "Check the image"))),
    _SampleRecord("running", _ACTION, (_SampleStep("edit", "in_progress", "Adjust lighting"),
                                      _SampleStep("next", "pending", "Check the edges"))),
    _SampleRecord("waiting_for_user"),
    _SampleRecord("completed", result_ready=True),
)
_NARRATION_KEYS = (
    "activity_narration_mode", "activity_narration_frequency", "activity_narration_tone",
    "activity_narration_sound_mode", "activity_narration_sound_frequency", "activity_narration_volume",
    "activity_narration_completion_sound", "activity_narration_completion_volume",
    "feedback_task_sounds_enabled", "feedback_muted", "sound_enabled", "sound_volume",
)


def narration_events(snapshot: PreviewSnapshot | Mapping[str, Value]) -> tuple[PreviewNarrationEvent, ...]:
    """Observe a fixed local event sequence with the real narration scheduler.

    Cached results are presentation data only. No production event ledger,
    audio bus, task controller or preference object participates.
    """
    values = _values(snapshot)
    return _narration_events(tuple(values[key] for key in _NARRATION_KEYS))


@lru_cache(maxsize=64)
def _narration_events(options: tuple[Value, ...]) -> tuple[PreviewNarrationEvent, ...]:
    values = dict(zip(_NARRATION_KEYS, options))
    prefs = NarrationPreferences(mode=str(values["activity_narration_mode"]),
                                 frequency=str(values["activity_narration_frequency"]),
                                 tone=str(values["activity_narration_tone"]))
    policy = audio_policy(values)
    controller = NarrationController()
    rows = list(_TIMELINE)
    schedule = {event.seconds: index for index, event in enumerate(rows)}
    heard = False
    last_voice = float("-inf")
    for tick in range(97):
        now = tick / 4
        index = schedule.get(now)
        cue = (controller.update_many((_SAMPLES[index],), prefs, now=now)
               if index is not None else controller.tick(now=now))
        if cue is None:
            continue
        # Cue event ids carry the input semantics even when reading time delays
        # presentation beyond the source event's timestamp.
        if cue.outcome == "success":
            index = 4
        elif cue.stage == "confirm":
            index = 3
        elif "next" in cue.event_id:
            index = 2
        elif "preview-edit" in cue.event_id or "todo" in cue.event_id:
            index = 1
        else:
            index = 0
        important = not heard or cue.priority < 2
        voice = policy.speech_allowed
        reason = policy.speech_reason
        if voice:
            heard = True
            frequency = values["activity_narration_sound_frequency"]
            if frequency == "KEY" and not important:
                voice, reason = False, "Voice is limited to key moments"
            elif frequency == "STANDARD" and not important and now - last_voice < 6.0:
                voice, reason = False, "Voice pauses between ordinary lines"
        if voice:
            last_voice = now
        rows[index] = replace(rows[index], subtitle=True, speech=voice,
                              completion=policy.completion_allowed and cue.outcome == "success",
                              reason=reason, displayed_at=now, priority=cue.priority)
    for index, row in enumerate(rows):
        if not row.subtitle:
            reason = ("Automatic commentary is off" if prefs.mode == "OFF" or prefs.frequency == "OFF"
                      else "This event is filtered by commentary frequency or timing")
            rows[index] = replace(row, reason=reason)
    return tuple(rows)


@dataclass(frozen=True)
class NarrationPreview:
    mode: str
    frequency: str
    sound_mode: str
    enabled: bool
    events: tuple[PreviewNarrationEvent, ...]


def narration_preview(snapshot: PreviewSnapshot) -> NarrationPreview:
    values = snapshot.values
    mode, frequency = str(values["activity_narration_mode"]), str(values["activity_narration_frequency"])
    return NarrationPreview(mode, frequency, str(values["activity_narration_sound_mode"]),
                            mode != "OFF" and frequency != "OFF", narration_events(snapshot))
