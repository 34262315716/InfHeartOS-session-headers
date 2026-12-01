"""Small deterministic color index from visible preview pixels."""
from __future__ import annotations

from collections import Counter
import colorsys
import re
import numpy as np

PALETTE_VERSION = 1


def normalize_hex(value: str) -> str:
    value = value.strip().lstrip("#")
    if len(value) == 3:
        value = "".join(char * 2 for char in value)
    return "#" + value.upper() if re.fullmatch(r"[0-9a-fA-F]{6}", value) else ""


def sample_rgb(pixels: np.ndarray) -> np.ndarray:
    """Bound worker-side clustering; transparent pixels carry no visible color."""
    if pixels.ndim != 3 or pixels.shape[-1] < 3 or not pixels.size:
        return np.empty((0, 3), dtype=np.float32)
    samples = pixels[::max(1, (pixels.shape[0] + 63) // 64),
                     ::max(1, (pixels.shape[1] + 63) // 64)]
    rgb = samples[..., :3].reshape(-1, 3).astype(np.float32)
    if samples.shape[-1] >= 4:
        rgb = rgb[samples[..., 3].reshape(-1) > 0]
    if np.issubdtype(pixels.dtype, np.integer):
        rgb /= np.iinfo(pixels.dtype).max
    return np.clip(rgb[np.isfinite(rgb).all(axis=1)], 0, 1)


def rgb_lab(rgb: np.ndarray) -> np.ndarray:
    linear = np.where(rgb > .04045, ((rgb + .055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = linear @ np.array([[.4124564, .2126729, .0193339],
                            [.3575761, .7151522, .1191920],
                            [.1804375, .0721750, .9503041]])
    xyz /= (.95047, 1, 1.08883)
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.column_stack((116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])))


def palette_from_samples(rgb: np.ndarray, limit: int = 6) -> list[dict]:
    if not len(rgb):
        return []
    # Quantize before clustering to bound memory and make selection deterministic.
    bins, counts = np.unique(np.round(rgb * 31).astype(np.uint8), axis=0, return_counts=True)
    values = bins.astype(np.float32) / 31
    labs = rgb_lab(values)
    centers = [labs[int(np.argmax(counts))]]
    for _ in range(min(limit, len(bins)) - 1):
        distances = np.min(np.sum((labs[:, None] - np.array(centers)) ** 2, axis=2), axis=1)
        if distances.max() < 36:
            break
        centers.append(labs[int(np.argmax(distances * np.sqrt(counts)))])
    centers = np.array(centers)
    for _ in range(12):
        labels = np.argmin(np.sum((labs[:, None] - centers) ** 2, axis=2), axis=1)
        updated = np.array([np.average(labs[labels == i], axis=0, weights=counts[labels == i])
                            if np.any(labels == i) else center for i, center in enumerate(centers)])
        if np.allclose(updated, centers, atol=.01):
            break
        centers = updated
    result = []
    total = int(counts.sum())
    for i in range(len(centers)):
        mask = labels == i
        weight = int(counts[mask].sum())
        if not weight:
            continue
        color = np.round(np.average(values[mask], axis=0, weights=counts[mask]) * 255).astype(int)
        result.append(dict(hex="#" + "".join(f"{v:02X}" for v in color), weight=weight / total))
    return sorted(result, key=lambda item: (-item["weight"], item["hex"]))


def dominant_palette(pixels: np.ndarray) -> list[dict]:
    return palette_from_samples(sample_rgb(pixels))


def palette_distance(palette: list[dict], target: str, mode: str = "contains") -> float:
    target = normalize_hex(target)
    if not target:
        return float("inf")
    colors = [normalize_hex(item["hex"]) for item in palette if isinstance(item, dict) and
              normalize_hex(str(item.get("hex", ""))) and
              (mode != "dominant" or item.get("weight", 0) >= .18)]
    if not colors:
        return float("inf")
    rgb = np.array([[int(value[i:i + 2], 16) / 255 for i in (1, 3, 5)] for value in [target, *colors]])
    labs = rgb_lab(rgb)
    return float(np.min(np.linalg.norm(labs[1:] - labs[0], axis=1)))


def color_names(pixels: np.ndarray) -> tuple[str, ...]:
    samples = pixels[::max(1, pixels.shape[0] // 32), ::max(1, pixels.shape[1] // 32)]
    rgb = samples[..., :3].reshape(-1, 3)
    if samples.shape[-1] == 4:
        rgb = rgb[samples[..., 3].reshape(-1) > 0]
    if np.issubdtype(rgb.dtype, np.integer):
        rgb = rgb.astype(np.float32) / 255
    counts: Counter[str] = Counter()
    for r, g, b in rgb.reshape(-1, 3):
        h, s, v = colorsys.rgb_to_hsv(float(r), float(g), float(b))
        key = ("black" if v < .18 else "white" if v > .85 and s < .12 else "gray" if s < .18 else
               "red" if h < .04 or h >= .96 else "orange" if h < .11 else "yellow" if h < .19 else
               "green" if h < .46 else "blue" if h < .70 else "purple" if h < .83 else "pink")
        counts[key] += 1
    total = sum(counts.values())
    return tuple(key for key, count in counts.most_common(4) if count >= total * .08)
