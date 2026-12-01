"""Explicit, draft-owned local samples with bounded lifetime and no task events."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Protocol, TYPE_CHECKING
from uuid import uuid4

from ...logger import logger
from .customization_preview_model import audio_policy

if TYPE_CHECKING:
    import aud


Value = bool | int | float | str
MAX_PREVIEW_SECONDS = 4.0
_FILE_KINDS = frozenset({"click", "task_success", "task_failure", "task_waiting"})


class AudioHandle(Protocol):
    status: int

    def stop(self) -> None: ...


class SpeechPlayer(Protocol):
    def speak(self, text: str, *, cue_id: str, role_key: str, voice: str, mode: str,
              emotion: str, volume: float, max_duration: float, softness: float) -> bool: ...

    def play_completion(self, *, cue_id: str, voice: str, volume: float, softness: float) -> bool: ...

    def tick(self, *, visible: bool, media_playing: bool, now: float) -> Mapping[str, Value]: ...

    def stop(self) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class FilePlayback:
    """Keep the device and sound alive for exactly this owned aud handle."""

    handle: AudioHandle
    device: aud.Device | None = None
    sound: aud.Sound | None = None
    playing_status: int = 1


@dataclass(frozen=True)
class PreviewAudioStatus:
    state: str = "idle"
    kind: str = ""
    reason: str = ""
    sample: bool = False
    gain: float = 0.0
    mode: str = "OFF"
    generation: int = 0

    @property
    def active(self) -> bool:
        return self.state in {"pending", "playing", "ducked"}


def _resolve_asset(kind: str, *, theme_name: str | None = None) -> Path | None:
    # Blender-only services are intentionally lazy: opening or drawing the
    # wizard must not initialize audio devices, workers or host dependencies.
    from ..audio.sound_manager import SoundManager

    return SoundManager.get_instance().resolve_preview_asset(kind, theme_name=theme_name)


def _new_speech_player() -> SpeechPlayer:
    # The synthesis implementation is needed only after an explicit audition.
    from .character_speech_player import CharacterSpeechPlayer

    return CharacterSpeechPlayer()


def _play_file(path: Path, gain: float, seconds: float) -> FilePlayback:
    # aud is a Blender host module; pure layout/model tests have no audio host.
    import aud

    device = aud.Device()
    sound = aud.Sound.file(str(path)).limit(0.0, seconds).volume(gain)
    playing_status = aud.STATUS_PLAYING
    return FilePlayback(device.play(sound), device, sound, playing_status)


def _bounded_number(value: Value, low: float, high: float, default: float) -> float:
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return default
    return max(low, min(high, number)) if isfinite(number) else default


class CustomizationPreviewAudio:
    """One explicit sample, stopped only through handles belonging to this wizard.

    Speech retains CharacterSpeechPlayer's shared exclusive bus semantics. Its
    owner/token cancellation rejects late synthesis; file samples have no worker
    queue. Call ``tick`` while visible and ``stop`` on group/parameter changes.
    ``sample=True`` is the explicitly labelled audition that may bypass draft
    mute/OFF/zero gain without changing the draft or persisted preferences.
    """

    def __init__(self, *, resolver: Callable[[str], Path | None] | None = None,
                 file_player: Callable[[Path, float, float], FilePlayback] = _play_file,
                 speech_factory: Callable[[], SpeechPlayer] = _new_speech_player,
                 clock: Callable[[], float] = monotonic) -> None:
        self._resolve, self._play_file = resolver, file_player
        self._speech_factory, self._clock = speech_factory, clock
        self._owner = uuid4().hex
        self._generation = 0
        self._file: FilePlayback | None = None
        self._speech: SpeechPlayer | None = None
        self._deadline = 0.0
        self._closed = False
        self._status = PreviewAudioStatus()

    @property
    def status(self) -> PreviewAudioStatus:
        return self._status

    @property
    def active(self) -> bool:
        return self._status.active

    def start(self, kind: str, values: Mapping[str, Value], *, sample: bool = False,
              text: str = "The local preview is ready.", voice: str = "AUTO",
              softness: float = .5) -> PreviewAudioStatus:
        """Start the newest explicit request from an immutable draft snapshot."""
        if self._closed:
            return self._status
        self.stop()
        snapshot = dict(values)
        policy = audio_policy(snapshot)
        mode = str(snapshot.get("activity_narration_sound_mode", "OFF"))
        if kind == "click":
            allowed, gain, reason = policy.operation_allowed, policy.operation_gain, policy.operation_reason
        elif kind in _FILE_KINDS:
            allowed, gain, reason = policy.task_allowed, policy.task_gain, policy.task_reason
        elif kind == "speech":
            allowed, gain, reason = policy.speech_allowed, policy.speech_gain, policy.speech_reason
        elif kind == "completion":
            allowed, gain, reason = policy.completion_allowed, policy.completion_gain, policy.completion_reason
        else:
            self._status = PreviewAudioStatus("unavailable", kind,
                "This local preview is unavailable.", generation=self._generation)
            return self._status
        reason = reason if not allowed else ""
        if sample:
            reason = "Sample only; your sound settings remain unchanged."
            if gain <= 0.0:
                gain = .25 if kind == "speech" else .2 if kind == "completion" else 1.0
                reason = "Sample only: using a reference volume because the selected volume is zero."
            if kind == "speech" and mode == "OFF":
                mode = "SHORT"
        self._status = PreviewAudioStatus("pending", kind, reason, sample, gain, mode, self._generation)
        if not sample and not allowed:
            self._status = replace(self._status, state="silent")
            return self._status
        self._deadline = self._clock() + MAX_PREVIEW_SECONDS
        try:
            if kind in _FILE_KINDS:
                path = (self._resolve(kind) if self._resolve is not None else
                        _resolve_asset(kind, theme_name=str(snapshot["sound_theme"]) if "sound_theme" in snapshot else None))
                if path is None:
                    return self._unavailable("The current sound pack has no waiting sample." if kind == "task_waiting"
                        else "This sample is unavailable in the current sound pack.")
                self._file = self._play_file(path, gain, MAX_PREVIEW_SECONDS)
                self._status = replace(self._status, state="playing")
            else:
                if self._speech is None:
                    self._speech = self._speech_factory()
                cue_id = f"customization-preview:{self._owner}:{self._generation}"
                softness = _bounded_number(softness, 0.0, 1.0, .5)
                accepted = (self._speech.play_completion(cue_id=cue_id, voice=voice, volume=gain, softness=softness)
                    if kind == "completion" else self._speech.speak(text, cue_id=cue_id,
                        role_key="InfHeartOS customization preview", voice=voice, mode=mode,
                        emotion="CALM", volume=gain, max_duration=MAX_PREVIEW_SECONDS, softness=softness))
                if not accepted:
                    return self._unavailable("Another voice is using the shared audio bus." if kind == "completion"
                        else "Character sound preview is unavailable.")
        except Exception as exc:
            logger.debug("Customization audio preview unavailable: %s", exc)
            return self._unavailable("Sound preview is unavailable for the current sound theme or output device.")
        return self._status

    def tick(self, *, media_playing: bool = False) -> PreviewAudioStatus:
        """Poll natural completion without changing saved gain or unrelated audio."""
        if not self.active or self._closed:
            return self._status
        now = self._clock()
        if now >= self._deadline:
            self._finish("finished")
            return self._status
        try:
            if self._file is not None:
                if self._file.handle.status != self._file.playing_status:
                    self._finish("finished")
            elif self._speech is not None:
                result = self._speech.tick(visible=True, media_playing=media_playing, now=now)
                state = str(result.get("state", "finished"))
                if state in {"pending", "playing", "ducked"}:
                    self._status = replace(self._status, state=state)
                elif state == "error":
                    return self._unavailable("Character sound preview is unavailable for the current output device.")
                else:
                    self._finish("finished")
        except Exception as exc:
            logger.debug("Customization audio preview polling failed: %s", exc)
            return self._unavailable("Sound preview is unavailable for the current output device.")
        return self._status

    def _unavailable(self, reason: str) -> PreviewAudioStatus:
        self._finish("unavailable")
        self._status = replace(self._status, reason=reason)
        return self._status

    def _finish(self, state: str) -> None:
        previous = self._status
        self.stop()
        self._status = replace(previous, state=state, generation=self._generation)

    def stop(self) -> None:
        """Invalidate this owner only, including a pending character synthesis."""
        if self._closed:
            return
        self._generation += 1
        if self._file is not None:
            try:
                self._file.handle.stop()
            except Exception as exc:
                logger.debug("Customization preview handle stop failed: %s", exc)
            self._file = None
        if self._speech is not None:
            self._speech.stop()
        self._deadline = 0.0
        self._status = replace(self._status, state="stopped", generation=self._generation)

    def close(self) -> None:
        if self._closed:
            return
        self.stop()
        if self._speech is not None:
            self._speech.close()
            self._speech = None
        self._closed = True
        self._status = replace(self._status, state="closed")
