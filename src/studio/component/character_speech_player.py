"""Main-thread aud playback over one bounded numeric synthesis worker.

All Studio viewports and explicit previews share an exclusive bus: the newest
accepted cue owns playback. Closing/hiding/stopping invalidates its generation,
so a late worker result cannot bring a dismissed character back to life.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from math import isfinite
import threading
import time
from uuid import uuid4

from ..agent.runtime.character_speech import plan_completion, plan_speech, synthesize_plan
from ...logger import logger


_CACHE_BYTES = 8*1024*1024
_CACHE_ITEMS = 24
_MASTER_VOLUME = .80
_DUCK = .16
_BUS = None


def _main_thread():
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Character audio playback belongs to the main thread")


def _volume(value):
    try:
        value = float(value)
        return max(0.0, min(1.0, value)) if isfinite(value) else .7
    except (TypeError, ValueError, OverflowError):
        return .7


def _reveal_fraction(clip, position):
    """Follow syllable envelopes and hold the caption during phrase pauses."""
    if clip is None or not clip.duration:
        return 0.0
    previous_time = previous_fraction = 0.0
    for point_time, fraction in clip.reveal_points:
        if position < point_time:
            progress = (position-previous_time)/max(.000001, point_time-previous_time)
            return max(0.0, min(1.0, previous_fraction+(fraction-previous_fraction)*progress))
        previous_time, previous_fraction = point_time, fraction
    return 1.0 if clip.reveal_points else min(1.0, max(0.0, position/clip.duration))


@dataclass(frozen=True)
class _Request:
    token: int
    owner: str
    text: str
    options: dict
    cancelled: threading.Event = field(default_factory=threading.Event)
    kind: str = "speech"


class _Worker:
    """One active synthesis and one replaceable pending request, no aud objects."""
    def __init__(self):
        self._condition = threading.Condition()
        self._pending = self._active = self._result = None
        self._closed = False
        self._cache = OrderedDict()
        self._cache_size = 0
        self._thread = threading.Thread(target=self._run, name="InfHeartOSCharacterSpeech", daemon=True)
        self._thread.start()

    def submit(self, request):
        with self._condition:
            for previous in (self._active, self._pending):
                if previous is not None:
                    previous.cancelled.set()
            self._pending, self._result = request, None
            self._condition.notify()

    def cancel(self):
        with self._condition:
            for previous in (self._active, self._pending):
                if previous is not None:
                    previous.cancelled.set()
            self._pending = self._result = None

    def take(self):
        with self._condition:
            result, self._result = self._result, None
            return result

    def _run(self):
        while True:
            with self._condition:
                while self._pending is None and not self._closed:
                    self._condition.wait()
                if self._closed:
                    self._cache.clear()
                    return
                request, self._pending = self._pending, None
                self._active = request
            clip = error = None
            try:
                plan = (plan_completion(**request.options) if request.kind == "completion"
                        else plan_speech(request.text, **request.options))
                clip = self._cache.get(plan.cache_key)
                if clip is not None:
                    self._cache.move_to_end(plan.cache_key)
                else:
                    clip = synthesize_plan(plan, cancel=request.cancelled)
                    if clip is not None and clip.pcm:
                        self._cache[plan.cache_key] = clip
                        self._cache_size += len(clip.pcm)
                        while len(self._cache) > _CACHE_ITEMS or self._cache_size > _CACHE_BYTES:
                            _, expired = self._cache.popitem(last=False)
                            self._cache_size -= len(expired.pcm)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            with self._condition:
                self._active = None
                if not self._closed and not request.cancelled.is_set():
                    self._result = (request.token, request.owner, clip, error)

    def close(self):
        self.cancel()
        with self._condition:
            self._closed = True
            self._condition.notify()
        self._thread.join(timeout=1.0)


class _Bus:
    def __init__(self):
        self.players = set()
        self.owner = None
        self.token = 0
        self.worker = None
        self.device = self.aud = self.sound = self.handle = None
        self.clip = None
        self.cue_id = ""
        self.kind = "speech"
        self.state = "idle"
        self.error = ""
        self.seen = OrderedDict()
        self.logged = set()
        self.base_volume = .7
        self.effective_volume = 0.0
        self._last_tick = None

    def halt(self):
        if self.handle is not None:
            try:
                self.handle.stop()
            except Exception:
                pass
        self.handle = self.sound = None
        self.effective_volume = 0.0

    def invalidate(self):
        self.token += 1
        if self.worker is not None:
            self.worker.cancel()
        self.halt()
        self.clip = None

    def failed(self, message):
        self.halt()
        self.state, self.error = "error", str(message)
        if message not in self.logged:
            self.logged.add(message)
            logger.warning("Character speech unavailable: %s", message)

    def close(self):
        self.invalidate()
        if self.worker is not None:
            self.worker.close()
        self.worker = self.device = self.aud = None
        self.players.clear()
        self.seen.clear()
        self.logged.clear()


class CharacterSpeechPlayer:
    def __init__(self):
        _main_thread()
        global _BUS
        if _BUS is None:
            _BUS = _Bus()
        self._bus = _BUS
        self._owner = uuid4().hex
        self._bus.players.add(self._owner)
        self._closed = False
        self._cue_id = ""

    def speak(self, text, *, cue_id, role_key, voice="AUTO", mode="SHORT", emotion="CALM", volume=.7,
              max_duration=None, softness=.5):
        _main_thread()
        if self._closed:
            return False
        if max_duration is not None:
            try:
                max_duration = float(max_duration)
            except (TypeError, ValueError, OverflowError):
                max_duration = 0.0
            if not isfinite(max_duration) or max_duration < .05:
                self.stop()
                return False
        if str(mode).upper() == "OFF" or not str(text or "").strip():
            self.stop()
            return False
        return self._enqueue(str(text)[:800], cue_id, volume,
                             dict(role_key=str(role_key), voice=str(voice), mode=str(mode),
                                  emotion=str(emotion), max_duration=max_duration, softness=softness))

    def play_completion(self, *, cue_id, voice="SOFT", volume=.2, softness=.5):
        """Explicit opt-in short sound, sharing narration's exclusive bus.

        The presenter decides whether completion sound is enabled and schedules
        it after its caption. Completion is lower priority than every currently
        pending or playing sound; a rejected cue remains eligible for retry.
        """
        _main_thread()
        if self._closed or _volume(volume) <= 0:
            return False
        if self._bus.state in {"pending", "playing", "ducked"}:
            return False
        return self._enqueue("", cue_id, volume, dict(voice=str(voice), softness=softness), "completion")

    def shared_state(self, cue_ids: tuple[str, ...]) -> str:
        """Read matching shared audio without claiming ownership or touching aud."""
        _main_thread()
        if self._closed:
            return "finished"
        bus = self._bus
        return bus.state if bus.cue_id in cue_ids else "finished"

    def _enqueue(self, text, cue_id, volume, options, kind="speech"):
        key = str(cue_id)
        if not key:
            return False
        bus = self._bus
        if key in bus.seen:
            return False
        bus.seen[key] = None
        while len(bus.seen) > 128:
            bus.seen.popitem(last=False)
        bus.invalidate()
        bus.owner, bus.cue_id = self._owner, key
        bus.kind = kind
        bus.state, bus.error = "pending", ""
        bus.base_volume = _volume(volume)
        self._cue_id = key
        if bus.worker is None:
            bus.worker = _Worker()
        bus.worker.submit(_Request(bus.token, self._owner, text, options, kind=kind))
        return True

    def tick(self, *, visible=True, media_playing=False, volume=None, completion_volume=None, now=None):
        _main_thread()
        if self._closed:
            return self.debug_snapshot
        bus = self._bus
        if not visible:
            self.stop()
            return self.debug_snapshot
        if bus.owner != self._owner:
            return self.debug_snapshot
        now = time.monotonic() if now is None else float(now)
        current_volume = completion_volume if bus.kind == "completion" else volume
        if current_volume is not None:
            bus.base_volume = _volume(current_volume)
        target_volume = _MASTER_VOLUME*bus.base_volume*(_DUCK if media_playing else 1.0)
        result = bus.worker.take() if bus.worker is not None else None
        if result is not None:
            token, owner, clip, error = result
            if token == bus.token and owner == self._owner:
                if error:
                    bus.failed(error)
                elif clip is not None and clip.pcm:
                    try:
                        import aud
                        import numpy as np
                        bus.aud = aud
                        if bus.device is None:
                            bus.device = aud.Device()
                        data = np.frombuffer(clip.pcm, dtype="<i2").astype(np.float32).reshape((-1, 1))
                        data *= 1.0/32768.0
                        bus.sound = aud.Sound.buffer(data, clip.sample_rate)
                        bus.clip = clip
                        bus.handle = bus.device.play(bus.sound)
                        bus.handle.volume = target_volume
                        bus.effective_volume = target_volume
                        bus.state = "playing"
                        bus._last_tick = now
                    except Exception as exc:
                        bus.failed(f"{type(exc).__name__}: {exc}")
                else:
                    bus.state = "finished"
        if bus.handle is not None:
            try:
                if bus.handle.status != getattr(bus.aud, "STATUS_PLAYING", 1):
                    bus.halt()
                    bus.state = "finished"
                else:
                    delta = max(0.0, min(.2, now-(bus._last_tick if bus._last_tick is not None else now)))
                    # Attack/release ducking is smoothed, never changes the video.
                    bus.effective_volume += (target_volume-bus.effective_volume)*min(1.0, delta/.06)
                    bus.handle.volume = bus.effective_volume
                    bus.state = "ducked" if media_playing else "playing"
            except Exception as exc:
                bus.failed(f"{type(exc).__name__}: {exc}")
        bus._last_tick = now
        return self.debug_snapshot

    def stop(self):
        _main_thread()
        if self._closed:
            return
        bus = self._bus
        if bus.owner == self._owner:
            bus.invalidate()
            bus.state = "stopped"
            bus.owner = None

    def close(self):
        _main_thread()
        if self._closed:
            return
        self.stop()
        self._closed = True
        bus = self._bus
        bus.players.discard(self._owner)
        if not bus.players:
            bus.close()
            global _BUS
            if _BUS is bus:
                _BUS = None

    @property
    def handle(self):
        _main_thread()
        return self._bus.handle if not self._closed and self._bus.owner == self._owner else None

    @property
    def debug_snapshot(self):
        _main_thread()
        bus = self._bus
        owned = bus.owner == self._owner and not self._closed
        state = "closed" if self._closed else bus.state if owned else "stopped" if self._cue_id == bus.cue_id else "idle"
        position = 0.0
        if owned and bus.handle is not None:
            try:
                position = max(0.0, float(bus.handle.position))
            except Exception:
                pass
            # aud can reset position to zero on natural completion before the
            # presenter reaches tick(). Read status AFTER position so an end
            # between these reads produces one consistent terminal snapshot.
            # This getter never changes the bus or stops an aud handle.
            if state in {"playing", "ducked"}:
                try:
                    if bus.handle.status != getattr(bus.aud, "STATUS_PLAYING", 1):
                        state = "finished"
                except Exception:
                    pass
        duration = bus.clip.duration if owned and bus.clip is not None else 0.0
        if owned and state == "finished":
            position = duration
        playing = bool(owned and bus.handle is not None and state in {"playing", "ducked"})
        return dict(state=state,
                    kind=bus.kind if owned else "speech",
                    playing=playing, cue_id=bus.cue_id if owned else self._cue_id,
                    duration=duration, position=position, effective_volume=bus.effective_volume if playing else 0.0,
                    error=bus.error if owned else "", reveal_fraction=_reveal_fraction(bus.clip, position) if owned else 0.0,
                    generation=bus.token, worker_alive=bool(bus.worker and bus.worker._thread.is_alive()),
                    peak=bus.clip.peak if owned and bus.clip else 0.0,
                    tone_coverage=bus.clip.tone_coverage if owned and bus.clip else 0.0)

    @property
    def debug(self):
        return self.debug_snapshot
