"""One process-wide gate for automatic UI feedback, independent of media playback."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Protocol
from threading import RLock


class FeedbackPreferences(Protocol):
    feedback_muted: bool
    sound_enabled: bool
    feedback_task_sounds_enabled: bool
    activity_narration_sound_mode: str
    activity_narration_completion_sound: bool


@dataclass(frozen=True)
class FeedbackState:
    muted: bool = False
    operations: bool = True
    tasks: bool = True
    speech: bool = True
    completion: bool = True


_state = FeedbackState()
_focus = False
_quiet_owners: set[str] = set()
_stoppers: dict[str, Callable[[], None]] = {}
_events: deque[str] = deque(maxlen=256)
_event_lock = RLock()


def register_stopper(owner: str, callback: Callable[[], None]) -> None:
    _stoppers[owner] = callback


def unregister_stopper(owner: str) -> None:
    _stoppers.pop(owner, None)


def stop_feedback() -> None:
    for callback in tuple(_stoppers.values()):
        callback()


def configure(preferences: FeedbackPreferences) -> None:
    global _state
    state = FeedbackState(
        bool(preferences.feedback_muted), bool(preferences.sound_enabled),
        bool(preferences.feedback_task_sounds_enabled),
        preferences.activity_narration_sound_mode != "OFF",
        bool(preferences.activity_narration_completion_sound),
    )
    if state != _state:
        old = _state
        _state = state
        if (state.muted and not old.muted or old.operations and not state.operations
                or old.tasks and not state.tasks or old.speech and not state.speech
                or old.completion and not state.completion):
            stop_feedback()


def focus_enabled() -> bool:
    return _focus


def set_focus_enabled(enabled: bool) -> None:
    global _focus
    _focus = bool(enabled)
    if _focus:
        stop_feedback()


def quiet_session(owner: str, enabled: bool) -> None:
    """Opening customization silences incidental clicks, not explicit sample playback."""
    if enabled:
        if owner not in _quiet_owners:
            _quiet_owners.add(owner)
            stop_feedback()
    else:
        _quiet_owners.discard(owner)


def allowed(channel: str, *, preview: bool = False) -> bool:
    if preview:
        return True
    if _state.muted or _focus or _quiet_owners:
        return False
    if channel == "operation":
        return _state.operations
    if channel == "task":
        return _state.tasks
    if channel == "speech":
        return _state.speech
    if channel == "completion":
        return _state.tasks and _state.completion
    return False


def claim_event(event_key: str) -> bool:
    """Consume an event even while muted so unmuting never replays old feedback."""
    if not event_key:
        return True
    with _event_lock:
        if event_key in _events:
            return False
        _events.append(event_key)
        return True


def release_event(event_key: str) -> None:
    """Release a reservation only if playback could not start."""
    with _event_lock:
        if event_key in _events:
            _events.remove(event_key)


def reset() -> None:
    global _state, _focus
    stop_feedback()
    _stoppers.clear()
    _quiet_owners.clear()
    _events.clear()
    _state = FeedbackState()
    _focus = False
