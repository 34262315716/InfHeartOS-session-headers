"""Presentation timestamps against one monotonic playback origin."""

from __future__ import annotations

import math


class VideoPlaybackClock:
    MAX_READS_PER_TICK = 64

    def __init__(self, fps=24.0):
        rate = float(fps)
        self.fps = rate if math.isfinite(rate) and rate > 0 else 24.0
        self.rate = 1.0
        self.reset()

    def reset(self):
        self._anchor_time = None
        self._first_pts = 0.0
        self._last_pts = None
        self._read_pts = None
        self._pending = None
        self._pending_pts = None

    @property
    def started(self):
        return self._anchor_time is not None

    def elapsed(self, now):
        return max(0.0, now - self._anchor_time) * self.rate if self.started else 0.0

    def position(self, now):
        return self._first_pts + self.elapsed(now)

    def rebase(self, position: float, now: float) -> None:
        """Resume without discarding the already decoded future frame."""
        self._first_pts, self._anchor_time = position, now

    def set_rate(self, rate: float, now: float) -> None:
        position = self.position(now)
        self.rate = rate
        if self.started:
            self.rebase(position, now)

    def start_at(self, frame, now, future=None):
        self.reset()
        self._anchor_time = now
        self._first_pts = self._last_pts = float(frame.pts)
        self._read_pts = float(frame.pts)
        if future is not None and float(future.pts) > float(frame.pts):
            self._pending = future
            self._pending_pts = self._read_pts = float(future.pts)

    def _take_pending(self, decoder):
        frame = decoder.decode_next_frame()
        if frame is None:
            return False
        pts = float(frame.pts)
        if not math.isfinite(pts) or (self._read_pts is not None and pts <= self._read_pts):
            pts = self._read_pts + 1.0 / self.fps if self._read_pts is not None else 0.0
        self._pending, self._pending_pts, self._read_pts = frame, pts, pts
        return True

    def advance(self, decoder, now):
        """Return the newest due frame, retaining the first future frame.

        Taking frames from the decoder is nonblocking. A short queue underrun
        never resets the clock; later frames catch up to the same timeline.
        """
        latest = None
        for _ in range(self.MAX_READS_PER_TICK):
            if self._pending is None and not self._take_pending(decoder):
                break
            if not self.started:
                self._anchor_time, self._first_pts = now, self._pending_pts
            if self._pending_pts > self._first_pts + self.elapsed(now) + 1e-7:
                break
            latest, self._last_pts = self._pending, self._pending_pts
            self._pending = self._pending_pts = None
        return latest

    def loop_due(self, decoder, now):
        """Allow the final frame one display interval before rewinding."""
        return (
            self.started and self._pending is None and decoder.eof
            and self._last_pts is not None
            and self._first_pts + self.elapsed(now) + 1e-7 >= self._last_pts + 1.0 / self.fps
        )
