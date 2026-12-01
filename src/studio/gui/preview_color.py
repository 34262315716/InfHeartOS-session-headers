"""Preview-only display-linear exposure and neutral-relative light temperature."""
from __future__ import annotations

from functools import lru_cache
import math


def _linear(value: float) -> float:
    return value / 12.92 if value <= .04045 else ((value + .055) / 1.055) ** 2.4


def _blackbody(kelvin: float) -> tuple[float, float, float]:
    t = kelvin / 100
    red = 255 if t <= 66 else 329.698727446 * (t - 60) ** -.1332047592
    green = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -.0755148492
    blue = 255 if t >= 66 else 0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307
    return tuple(_linear(min(1, max(0, value / 255))) for value in (red, green, blue))


@lru_cache(maxsize=256)
def preview_color_gain(exposure: float, temperature: float) -> tuple[float, float, float]:
    neutral, color = _blackbody(6500), _blackbody(min(12000, max(2000, temperature)))
    gain = 2 ** min(5, max(-5, exposure))
    return tuple(gain * value / reference for value, reference in zip(color, neutral))
