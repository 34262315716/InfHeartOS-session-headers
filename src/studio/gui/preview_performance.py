"""Preview budgets and visible-frame statistics, independent of Blender."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import statistics
from typing import ClassVar

QUALITY_LEVELS = ("low", "medium", "high", "ultra")
QUALITY_LABELS = ("Low", "Medium", "High", "Ultra")


@dataclass(frozen=True)
class PreviewBudget:
    edge: int
    texture: int
    samples: int
    lit: bool


BUDGETS = {
    "low": PreviewBudget(0, 0, 0, False),
    "medium": PreviewBudget(768, 1024, 8, False),
    "high": PreviewBudget(1200, 2048, 16, True),
    "ultra": PreviewBudget(1600, 4096, 32, True),
}


# Seconds without camera input before a moving view renders its settled frame.
SETTLE_SECONDS = .2


def preview_size(size: tuple[float, float], quality: str) -> tuple[int, int]:
    """Offscreen target for a canvas; motion never changes it (no reallocation)."""
    scale = min(1, BUDGETS[quality].edge / max(1, *size))
    # Quantization prevents allocation churn during window resizing.
    return tuple(max(16, int(value * scale / 16) * 16) for value in size)


class MotionSampling:
    """EEVEE samples for frames rendered while the camera or environment moves.

    Motion frames start at four samples and halve, down to one, while the UI
    frame interval or the render call runs over budget. A lowered level climbs
    back towards four after a steady stretch; each failed climb doubles that
    wait. The first frames of a burst or of a new level carry one-off costs and
    are not judged. Settled frames always use the quality's full count.

    Live render calls return before the GPU finishes on some backends, so the
    frame interval is the authoritative cost signal and levels above four are
    never probed: their stutter would outweigh sharper motion frames.
    """

    START = 4
    RENDER_BUDGET_MS = 6.0
    # Below 40 fps. A drag alone costs ~20 ms per UI frame at any sample count.
    SLOW_INTERVAL_MS = 25.0
    STEADY_INTERVAL_MS = 21.0
    WARMUP = 2
    WINDOW = 8

    def __init__(self) -> None:
        self.samples = self.START
        self.renders: deque[float] = deque(maxlen=self.WINDOW)
        self.intervals: deque[float] = deque(maxlen=self.WINDOW)
        self.changed = self.climbed = 0.0
        self.backoff = 3.0
        self.warmup = self.WARMUP

    def target(self, full: int) -> int:
        return max(1, min(self.samples, full))

    def record(self, now: float, render_ms: float, interval_ms: float | None, full: int) -> None:
        """Feed one presented motion frame: its render call and the UI frame interval it caused."""
        if self.warmup:
            self.warmup -= 1
            return
        self.renders.append(render_ms)
        if interval_ms is not None:
            self.intervals.append(interval_ms)
        if len(self.renders) < self.WINDOW // 2:
            return
        render = statistics.median(self.renders)
        interval = statistics.median(self.intervals) if len(self.intervals) >= self.WINDOW // 2 else None
        current = self.target(full)
        if render > self.RENDER_BUDGET_MS or interval is not None and interval > self.SLOW_INTERVAL_MS:
            if current > 1:
                if self.climbed and now - self.climbed < 2.0:
                    self.backoff = min(60.0, self.backoff * 2)
                self._change(current // 2, now)
        elif (len(self.renders) == self.WINDOW and interval is not None and interval < self.STEADY_INTERVAL_MS
              and current * 2 <= min(full, self.START) and now - self.changed >= self.backoff):
            self.climbed = now
            self._change(current * 2, now)

    def settle(self) -> None:
        """A motion burst ended; the next one is judged on its own frames."""
        self.renders.clear()
        self.intervals.clear()
        self.warmup = self.WARMUP

    def _change(self, samples: int, now: float) -> None:
        self.samples, self.changed = samples, now
        self.settle()


class TimerPacing:
    """Cadence of the Studio modal TIMER, on which queued preview frames render.

    A moving preview asks for 1/240 s TIMERs and redraws on each. While its
    window is shown, presenting a frame waits for the display, so the TIMERs
    follow the refresh rate: 60 a second on a 60 Hz display, a new frame per
    refresh on faster displays while a frame fits in one refresh. A window
    hidden behind others is not paced by the display (about 120 a second,
    measured on a 60 Hz display). Previews stop drawing once their window
    loses focus, so that only happens while Blender keeps focus with its
    window hidden. Full passes (subsystem ticks, ImGui input) keep the base
    rate; the fast TIMERs between them only run queued work and redraw.
    """

    BASE = 1 / 60
    FAST = 1 / 240
    # A moving preview asks on every frame it draws; this long after the last ask, the base cadence returns.
    HOLD = .5
    # Fast cadence: a full pass once this long has passed, keeping the base rate despite TIMER jitter.
    FULL = .9 * BASE

    def __init__(self) -> None:
        self.until = 0.0
        self.last_full = 0.0

    def request(self, now: float) -> None:
        """A preview is moving: keep the fast cadence for another ``HOLD``."""
        self.until = now + self.HOLD

    def tick(self, now: float) -> tuple[float, bool]:
        """The interval the TIMER should run at, and whether this TIMER is a full pass."""
        if now >= self.until:
            self.last_full = now
            return self.BASE, True
        if now - self.last_full >= self.FULL:
            self.last_full = now
            return self.FAST, True
        return self.FAST, False


def fps_band(fps: float) -> str:
    return "red" if fps < 12 else "yellow" if fps < 24 else "neutral" if fps < 40 else "green" if fps < 60 else "blue"


class PreviewFrameStats:
    """Measure newly composited frames, never CPU render-call reciprocals."""
    session_muted: ClassVar[bool] = False

    def __init__(self) -> None:
        self.frames: deque[float] = deque(maxlen=180)
        self.fps = 0.0
        self.last_display = 0.0
        self.started = 0.0
        self.last_visible = 0.0
        self.slow_since = 0.0
        self.severe_since = 0.0
        self.active = False
        self.prompted = False
        self.notice = False
        self.customized = False

    def reset_sampling(self, now: float) -> None:
        self.frames.clear()
        self.started = now
        self.slow_since = self.severe_since = 0.0
        self.fps = 0.0
        self.notice = False

    def visible(self, now: float, active: bool) -> None:
        if active and not self.active:
            self.reset_sampling(now)
        self.last_visible, self.active = now, active
        if not active:
            self.slow_since = self.severe_since = 0.0

    def presented(self, now: float) -> None:
        if not self.active:
            return
        self.frames.append(now)
        while len(self.frames) > 2 and self.frames[1] < now - 1:
            self.frames.popleft()
        if len(self.frames) < 2 or now - self.last_display < .5:
            return
        self.last_display = now
        self.fps = (len(self.frames) - 1) / max(.0001, now - self.frames[0])
        if now - self.started < 2 or self.prompted or self.session_muted:
            return
        self.slow_since = (self.slow_since or now) if self.fps < 24 else 0.0
        self.severe_since = (self.severe_since or now) if self.fps < 12 else 0.0
        if self.slow_since and now - self.slow_since >= 3 or self.severe_since and now - self.severe_since >= 2:
            self.notice = self.prompted = True

    def dismiss(self, *, mute: bool = False) -> None:
        self.notice = False
        if mute:
            PreviewFrameStats.session_muted = True
