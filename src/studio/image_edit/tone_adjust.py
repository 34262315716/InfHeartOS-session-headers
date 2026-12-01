"""Photoshop-style levels, curves and hue/saturation on uint8 RGBA arrays.

Levels and curves resolve to one 256-entry lookup table per color channel (the
composite channel feeds the per-channel tables); hue/saturation works in HSL.
Alpha is preserved and fully transparent pixels keep zero color.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


ToneChannel = Literal["rgb", "r", "g", "b"]
TONE_CHANNELS: tuple[ToneChannel, ...] = ("rgb", "r", "g", "b")
CurvePoints = tuple[tuple[float, float], ...]
IDENTITY_CURVE: CurvePoints = ((0.0, 0.0), (1.0, 1.0))
MAX_CURVE_POINTS = 16
_ROW_CHUNK = 256
_IDENTITY_LUT = np.arange(256, dtype=np.uint8)


@dataclass(frozen=True)
class Levels:
    """Input black/white and output range in 0..1; gamma is the midtone exponent."""

    in_black: float = 0.0
    in_white: float = 1.0
    gamma: float = 1.0
    out_black: float = 0.0
    out_white: float = 1.0

    @property
    def identity(self) -> bool:
        return (abs(self.in_black) < 1e-6 and abs(self.in_white - 1.0) < 1e-6 and abs(self.gamma - 1.0) < 1e-6
                and abs(self.out_black) < 1e-6 and abs(self.out_white - 1.0) < 1e-6)

    def lut(self) -> np.ndarray:
        x = np.arange(256, dtype=np.float64) / 255.0
        span = max(self.in_white - self.in_black, 1.0 / 255.0)
        t = np.clip((x - self.in_black) / span, 0.0, 1.0) ** (1.0 / max(self.gamma, 0.01))
        out = self.out_black + t * (self.out_white - self.out_black)
        return np.rint(np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)


@dataclass(frozen=True)
class LevelsSet:
    rgb: Levels = Levels()
    r: Levels = Levels()
    g: Levels = Levels()
    b: Levels = Levels()

    @property
    def identity(self) -> bool:
        return self.rgb.identity and self.r.identity and self.g.identity and self.b.identity


@dataclass(frozen=True)
class CurveSet:
    rgb: CurvePoints = IDENTITY_CURVE
    r: CurvePoints = IDENTITY_CURVE
    g: CurvePoints = IDENTITY_CURVE
    b: CurvePoints = IDENTITY_CURVE

    @property
    def identity(self) -> bool:
        return all(_curve_is_identity(points) for points in (self.rgb, self.r, self.g, self.b))


@dataclass(frozen=True)
class HueSaturation:
    """Hue in degrees (-180..180); saturation and lightness in -1..1."""

    hue: float = 0.0
    saturation: float = 0.0
    lightness: float = 0.0

    @property
    def identity(self) -> bool:
        return abs(self.hue) < 1e-6 and abs(self.saturation) < 1e-6 and abs(self.lightness) < 1e-6


def _curve_is_identity(points: CurvePoints) -> bool:
    return all(abs(x - y) < 1e-6 for x, y in points) and len(points) >= 2


def _sorted_points(points: CurvePoints) -> tuple[np.ndarray, np.ndarray]:
    unique: dict[float, float] = {}
    for x, y in sorted(points):
        unique[min(1.0, max(0.0, x))] = min(1.0, max(0.0, y))
    xs = np.fromiter(unique.keys(), dtype=np.float64)
    ys = np.fromiter(unique.values(), dtype=np.float64)
    return xs, ys


def curve_values(points: CurvePoints, x: np.ndarray) -> np.ndarray:
    """Monotone cubic (Fritsch-Carlson) through the points; flat beyond the end points."""
    xs, ys = _sorted_points(points)
    if xs.size == 0:
        return np.clip(x, 0.0, 1.0)
    if xs.size == 1:
        return np.full_like(x, ys[0], dtype=np.float64)
    secants = np.diff(ys) / np.diff(xs)
    tangents = np.empty_like(xs)
    tangents[0], tangents[-1] = secants[0], secants[-1]
    tangents[1:-1] = (secants[:-1] + secants[1:]) / 2.0
    tangents[1:-1][secants[:-1] * secants[1:] <= 0.0] = 0.0
    for index, secant in enumerate(secants):
        if secant == 0.0:
            tangents[index] = tangents[index + 1] = 0.0
            continue
        a, b = tangents[index] / secant, tangents[index + 1] / secant
        total = a * a + b * b
        if total > 9.0:
            scale = 3.0 / np.sqrt(total)
            tangents[index], tangents[index + 1] = scale * a * secant, scale * b * secant
    segment = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, xs.size - 2)
    x0, x1 = xs[segment], xs[segment + 1]
    h = x1 - x0
    t = np.clip((x - x0) / h, 0.0, 1.0)
    t2, t3 = t * t, t * t * t
    y = ((2 * t3 - 3 * t2 + 1) * ys[segment] + (t3 - 2 * t2 + t) * h * tangents[segment]
         + (-2 * t3 + 3 * t2) * ys[segment + 1] + (t3 - t2) * h * tangents[segment + 1])
    y = np.where(x <= xs[0], ys[0], np.where(x >= xs[-1], ys[-1], y))
    return np.clip(y, 0.0, 1.0)


def curve_lut(points: CurvePoints) -> np.ndarray:
    if _curve_is_identity(points):
        return _IDENTITY_LUT
    values = curve_values(points, np.arange(256, dtype=np.float64) / 255.0)
    return np.rint(values * 255.0).astype(np.uint8)


def _apply_channel_luts(rgba: np.ndarray, master: np.ndarray,
                        channels: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError("Tone adjustments require uint8 RGBA pixels")
    result = rgba.copy()
    for index, lut in enumerate(channels):
        result[..., index] = lut[master][rgba[..., index]]
    result[..., :3][result[..., 3] == 0] = 0
    return result


def apply_levels(rgba: np.ndarray, levels: LevelsSet) -> np.ndarray:
    return _apply_channel_luts(rgba, levels.rgb.lut(), (levels.r.lut(), levels.g.lut(), levels.b.lut()))


def apply_curves(rgba: np.ndarray, curves: CurveSet) -> np.ndarray:
    return _apply_channel_luts(rgba, curve_lut(curves.rgb), (curve_lut(curves.r), curve_lut(curves.g),
                                                             curve_lut(curves.b)))


def _hue_saturation_rows(rgb: np.ndarray, values: HueSaturation) -> np.ndarray:
    high, low = rgb.max(axis=-1), rgb.min(axis=-1)
    lightness = (high + low) / 2.0
    chroma = high - low
    denominator = 1.0 - np.abs(2.0 * lightness - 1.0)
    saturation = np.divide(chroma, denominator, out=np.zeros_like(chroma), where=denominator > 1e-6)
    safe = np.where(chroma > 1e-6, chroma, 1.0)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hue = np.where(high == red, ((green - blue) / safe) % 6.0,
                   np.where(high == green, (blue - red) / safe + 2.0, (red - green) / safe + 4.0)) * 60.0
    hue = (hue + values.hue) % 360.0
    saturation = np.clip(saturation * (1.0 + values.saturation), 0.0, 1.0)
    amplitude = saturation * np.minimum(lightness, 1.0 - lightness)
    out = np.empty_like(rgb)
    for index, offset in enumerate((0.0, 8.0, 4.0)):
        k = (offset + hue / 30.0) % 12.0
        out[..., index] = lightness - amplitude * np.clip(np.minimum(k - 3.0, 9.0 - k), -1.0, 1.0)
    if values.lightness > 0.0:
        out += (1.0 - out) * values.lightness
    elif values.lightness < 0.0:
        out *= 1.0 + values.lightness
    return out


def apply_hue_saturation(rgba: np.ndarray, values: HueSaturation) -> np.ndarray:
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError("Tone adjustments require uint8 RGBA pixels")
    result = rgba.copy()
    if values.identity:
        return result
    for start in range(0, rgba.shape[0], _ROW_CHUNK):
        rows = rgba[start:start + _ROW_CHUNK, :, :3].astype(np.float32) / 255.0
        adjusted = _hue_saturation_rows(rows, values)
        result[start:start + _ROW_CHUNK, :, :3] = np.rint(np.clip(adjusted, 0.0, 1.0) * 255.0).astype(np.uint8)
    result[..., :3][result[..., 3] == 0] = 0
    return result
