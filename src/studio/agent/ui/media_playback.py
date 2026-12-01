"""Explicit, single-owner playback; file opening and decoder disposal stay off draw."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Callable
from weakref import WeakSet


@dataclass
class PreparedMedia:
    decoder: object = None
    sound: object = None
    duration: float = 0.0
    fps: float = 24.0
    audio_error: str = ""
    _lock: object = field(default_factory=threading.Lock)

    def close(self):
        with self._lock:
            decoder, self.decoder = self.decoder, None
            self.sound = None
        if decoder is not None:
            decoder.close()


def _prepare(path, kind, binary, position, cancelled):
    prepared = PreparedMedia()
    try:
        if kind == "video":
            from ...video_decoder import FFmpegDecoder
            prepared.decoder = FFmpegDecoder(blender_path=binary, queue_size=5, compute_float=True)
            info = prepared.decoder.open(path, max_dimension=1280)
            prepared.duration, prepared.fps = info.duration, info.fps or 24.0
            if position > 0:
                prepared.decoder.seek(position, discard_preroll=True)
        if not cancelled.is_set():
            try:
                import aud
                prepared.sound = aud.Sound.file(path)
                if kind == "audio":
                    rate = float(prepared.sound.specs[0]) if prepared.sound.specs else 0.0
                    prepared.duration = max(0.0, float(prepared.sound.length) / rate) if rate > 0 else 0.0
            except Exception as exc:
                if kind == "audio":
                    raise RuntimeError("Audio playback is unavailable") from exc
                prepared.audio_error = str(exc)
        if cancelled.is_set():
            prepared.close()
        return prepared
    except Exception:
        prepared.close()
        raise


class MediaPlayback:
    """One explicit playback intention per view; no hover can start or unpause it."""

    _instances = WeakSet()

    @classmethod
    def has_audible_playback(cls):
        """A read-only mixing hint; never starts, pauses or mutes media."""
        return any(player.playing and player._effective_volume() > 0 and player._handle is not None
                   for player in tuple(cls._instances))

    def __init__(self, *, prepare=_prepare, clock=time.monotonic, device_factory=None, video_clock_factory=None,
                 silenced: Callable[[], bool] = lambda: False):
        """``silenced`` mutes every player while it returns True, such as in Efficient mode."""
        self._prepare, self._now, self._device_factory = prepare, clock, device_factory
        self._silenced = silenced
        self._applied_volume = None
        self._video_clock_factory = video_clock_factory
        self._executor = None
        self._future = None
        self._cancelled = None
        self._prepared = None
        self._device = self._handle = None
        self.path = self.kind = self.error = ""
        self.playing = False
        self.muted = False
        self.volume = 1.0
        self.rate = 1.0
        self.loop = False
        self.duration = 0.0
        self.position = 0.0
        self.frame = None
        self.frame_revision = 0
        self._video_clock = None
        self._anchor = 0.0
        self._seek_pending = False
        self._positions = {}
        self._instances.add(self)

    @property
    def loading(self):
        return self._future is not None or self._seek_pending

    def _pool(self):
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="GenesisMedia")
        return self._executor

    def open(self, path, kind, *, binary=None, position=None):
        self.stop()
        self.path, self.kind = str(path), str(kind)
        self.position = max(0.0, float(position if position is not None else self._positions.get(path, 0.0)))
        self.playing = True
        self.error = ""
        self._cancelled = threading.Event()
        cancelled = self._cancelled
        self._future = self._pool().submit(self._prepare, self.path, self.kind, binary, self.position, cancelled)

        def discard_late(future):
            if cancelled.is_set() and not future.cancelled():
                try:
                    future.result().close()
                except Exception:
                    pass

        self._future.add_done_callback(discard_late)

    def _stop_handle(self):
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.stop()
            except Exception:
                pass

    def _start_handle(self):
        if self._prepared is None or self._prepared.sound is None:
            return
        self._stop_handle()
        try:
            if self._device is None:
                if self._device_factory is None:
                    import aud
                    self._device = aud.Device()
                else:
                    self._device = self._device_factory()
            self._handle = self._device.play(self._prepared.sound)
            self._applied_volume = self._handle.volume = self._effective_volume()
            self._handle.pitch = self.rate
            self._handle.position = self.position
        except Exception:
            self._stop_handle()
            if self.kind == "audio":
                self.error = "Audio playback is unavailable"
                self.playing = False

    @property
    def silenced(self) -> bool:
        """True while a mode silences this player whatever its own mute says."""
        return bool(self._silenced())

    def _effective_volume(self) -> float:
        return 0.0 if self.muted or self.silenced else self.volume

    def _sync_volume(self) -> None:
        if self._handle is None:
            return
        volume = self._effective_volume()
        if volume != self._applied_volume:
            self._applied_volume = self._handle.volume = volume

    def tick(self):
        self._sync_volume()
        if self._future is not None and self._future.done():
            future, self._future = self._future, None
            try:
                self._prepared = future.result()
                self.duration = max(0.0, float(self._prepared.duration or 0))
                if self.duration and self.position >= self.duration:
                    self.position = 0.0
                    if self._prepared.decoder is not None:
                        self._prepared.decoder.seek(0.0, discard_preroll=True)
                if self.kind == "video":
                    factory = self._video_clock_factory
                    if factory is None:
                        from ...gui.video_playback_clock import VideoPlaybackClock
                        factory = VideoPlaybackClock
                    self._video_clock = factory(self._prepared.fps)
                    self._video_clock.rate = self.rate
                    self._seek_pending = True
                else:
                    self._anchor = self._now() - self.position / self.rate
                    if self.playing:
                        self._start_handle()
            except Exception as exc:
                self.error = str(exc) or "Media playback is unavailable"
                self.playing = False
        prepared = self._prepared
        if prepared is None:
            return
        if self.kind == "video" and prepared.decoder is not None:
            decoder = prepared.decoder
            if getattr(decoder, "error", ""):
                self.error = "Video playback is unavailable"
                self.pause()
                return
            if self._seek_pending:
                frame = decoder.decode_next_frame()
                if frame is not None:
                    self._seek_pending = False
                    self.frame, self.position = frame, max(0.0, float(frame.pts))
                    self.frame_revision += 1
                    self._video_clock.start_at(frame, self._now())
                    if self.playing:
                        self._start_handle()
            elif self.playing:
                frame = self._video_clock.advance(decoder, self._now())
                if frame is not None:
                    self.frame, self.position = frame, max(0.0, float(frame.pts))
                    self.frame_revision += 1
                if self._video_clock.loop_due(decoder, self._now()):
                    self.seek(0.0) if self.loop else self.pause()
        elif self.playing:
            self.position = max(0.0, self._now() - self._anchor) * self.rate
            if self._handle is not None:
                try:
                    if self._handle.status:
                        self.position = max(0.0, float(self._handle.position))
                except Exception:
                    pass
            if self.duration and self.position >= self.duration:
                self.position = self.duration
                self.seek(0.0) if self.loop else self.pause()

    def pause(self):
        self.playing = False
        self._stop_handle()
        if self.path:
            self._positions[self.path] = self.position

    def resume(self):
        if self.error:
            return
        self.playing = True
        if self.duration and self.position >= self.duration - .05:
            self.seek(0.0)
            return
        self._anchor = self._now() - self.position / self.rate
        if self._video_clock is not None and self.frame is not None:
            self._video_clock.rebase(self.position, self._now())
        if not self.loading:
            self._start_handle()

    def toggle(self):
        self.pause() if self.playing else self.resume()

    def seek(self, position):
        try:
            position = float(position)
        except (TypeError, ValueError):
            return
        if not math.isfinite(position):
            return
        self.position = min(max(0.0, position), self.duration) if self.duration else max(0.0, position)
        self._stop_handle()
        self._anchor = self._now() - self.position / self.rate
        if self._prepared is not None and self._prepared.decoder is not None:
            self._video_clock.reset()
            self._prepared.decoder.seek(self.position, discard_preroll=True)
            self._seek_pending = True
        elif self.playing and self._prepared is not None:
            self._start_handle()

    def set_muted(self, muted):
        self.muted = bool(muted)
        self._sync_volume()

    def set_volume(self, volume: float) -> None:
        if not math.isfinite(volume):
            return
        self.volume = min(1.0, max(0.0, volume))
        self._sync_volume()

    def set_rate(self, rate: float) -> None:
        if not math.isfinite(rate) or not .25 <= rate <= 4:
            return
        self.rate = rate
        self._anchor = self._now() - self.position / rate
        if self._video_clock is not None:
            self._video_clock.set_rate(rate, self._now())
        if self._handle is not None:
            self._handle.pitch = rate

    def step(self, frames: int) -> None:
        self.pause()
        fps = self._prepared.fps if self._prepared is not None else 24.0
        self.seek(self.position + frames / max(1.0, fps))

    def stop(self):
        self.pause()
        if self._cancelled is not None:
            self._cancelled.set()
        future, self._future = self._future, None
        if future is not None:
            if future.done() and not future.cancelled():
                try:
                    self._pool().submit(future.result().close)
                except Exception:
                    pass
            else:
                future.cancel()
        prepared, self._prepared = self._prepared, None
        if prepared is not None:
            self._pool().submit(prepared.close)
        self.path = self.kind = ""
        self.frame = None
        self._seek_pending = False
        self._video_clock = None
        self.duration = 0.0

    def close(self):
        self.stop()
        self._device = None
        self._positions.clear()
        executor, self._executor = self._executor, None
        if executor is not None:
            # Disposal jobs must run, while generation tokens reject late opens.
            executor.shutdown(wait=False)
