"""Blender-independent sizing and time-based activity island transitions.

The renderer multiplies ImGui coordinates by ``screen_scale``. The default
Studio pre-scale is 0.5, so this module compensates that baseline only; it
preserves larger user interface scales instead of cancelling them out.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import monotonic


_DENSITIES = {"STANDARD": 1.0, "COMFORTABLE": 1.15, "LARGE": 1.3}


@dataclass(frozen=True)
class IslandMetrics:
    unit: float
    scale: float
    density: float
    title_size: float
    secondary_size: float
    hit_size: float


def metrics(screen_scale: float, size: str = "STANDARD") -> IslandMetrics:
    """Match panel titles (30 x 1.25 x 0.5), with 15 px details and 36 px controls."""
    try:
        scale = float(screen_scale)
    except (TypeError, ValueError):
        scale = 0.5
    if not math.isfinite(scale) or scale <= 0:
        scale = 0.5
    density = _DENSITIES.get(size, 1.0)
    unit = max(1.0, scale / 0.5) * density / scale
    return IslandMetrics(unit, scale, density, 18.75 * unit, 15 * unit, 36 * unit)


class Transition:
    """Finite scalar transition; callers own redraw requests and lifecycle.

    Retargeting starts at the currently displayed position. Sampling uses
    absolute time rather than frame deltas, so dropped frames cannot prolong
    an animation and 30/60/144 Hz renderers show the same point in time.
    """

    def __init__(self, value: float = 0.0):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Transition values must be finite")
        self._value = self._start = self._target = value
        self._started_at = 0.0
        self._duration = 0.0
        self._playful = False

    @property
    def value(self) -> float:
        """Value returned by the most recent sample or immediate update."""
        return self._value

    @property
    def target(self) -> float:
        return self._target

    def retarget(self, target: float, now: float | None = None, *,
                 duration: float = 0.24, reduced_motion: bool = False,
                 playful: bool = False) -> float:
        target = float(target)
        duration = float(duration)
        if not math.isfinite(target) or not math.isfinite(duration):
            raise ValueError("Transition values and duration must be finite")
        now = monotonic() if now is None else float(now)
        current = self.sample(now)
        if reduced_motion or duration <= 0:
            self._value = self._start = self._target = target
            self._duration = 0.0
            return target
        # Draw callers may request the same target every frame. Do not restart.
        if target == self._target:
            return current
        self._start, self._target = current, target
        self._started_at = now
        self._duration = duration
        self._playful = bool(playful)
        return current

    def sample(self, now: float | None = None) -> float:
        if self._duration <= 0:
            return self._value
        now = monotonic() if now is None else float(now)
        elapsed = max(0.0, now - self._started_at)
        if elapsed >= self._duration:
            self._value = self._target
            self._duration = 0.0
            return self._value
        t = elapsed / self._duration
        if self._playful:
            # A restrained 2.55% overshoot for Explore mode, settled by duration.
            t -= 1.0
            eased = 1.0 + 1.75 * t ** 3 + 0.75 * t ** 2
        else:
            eased = 1.0 - (1.0 - t) ** 3
        self._value = self._start + (self._target - self._start) * eased
        return self._value

    def is_running(self, now: float | None = None) -> bool:
        self.sample(now)
        return self._duration > 0
