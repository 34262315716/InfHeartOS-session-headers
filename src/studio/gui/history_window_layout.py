"""Pure placement and portable preferences for the online history browser."""
from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite


Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class HistoryWindowPlacement:
    """Relative position and saved pixels, with their effective UI density."""

    x: float
    y: float
    width: float
    height: float
    density: float | None = None


def _fraction(value: float) -> float:
    return min(1.0, max(0.0, value))


def history_window_safe_rect(viewport: Rect, header: Rect | None, unit: float) -> Rect:
    """Keep the title and controls below the shared OS navigation row."""
    x, y, width, height = viewport
    margin = min(12.0 * unit, width * 0.025, height * 0.025)
    bottom = y + height - margin
    left, top = x + margin, y + margin
    if header is not None:
        top = max(top, header[1] + header[3] + margin)
    top = min(top, bottom - 1.0)
    return left, top, max(1.0, width - margin * 2), max(1.0, bottom - top)


def fit_history_window(position: tuple[float, float], size: tuple[float, float],
                       safe: Rect) -> tuple[tuple[float, float], tuple[float, float]]:
    x, y, width, height = safe
    fitted = min(max(1.0, size[0]), width), min(max(1.0, size[1]), height)
    return (min(max(position[0], x), x + width - fitted[0]),
            min(max(position[1], y), y + height - fitted[1])), fitted


def default_history_window(safe: Rect, scene: Rect, workshop: Rect | None,
                           unit: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Center a browsing surface in the viewport, independently of side panels.

    Keep the default at three quarters of the safe width and four fifths of
    its height. The floors match the drag-resize limits; a smaller viewport
    takes precedence. ``scene`` and ``workshop`` remain accepted for callers
    that also track the other Studio surfaces, but never constrain browsing.
    """
    x, y, width, height = safe
    preferred = (min(width, max(width * .75, 400.0 * unit)),
                 min(height, max(height * .8, 300.0 * unit)))
    return fit_history_window((x + (width - preferred[0]) * .5,
                               y + (height - preferred[1]) * .5), preferred, safe)


def remember_history_window(position: tuple[float, float], size: tuple[float, float],
                            safe: Rect, scale: float) -> HistoryWindowPlacement:
    x, y, width, height = safe
    travel_x, travel_y = max(0.0, width - size[0]), max(0.0, height - size[1])
    return HistoryWindowPlacement(
        _fraction((position[0] - x) / travel_x) if travel_x else .5,
        _fraction((position[1] - y) / travel_y) if travel_y else .5,
        size[0] * scale, size[1] * scale, max(1.0, scale / .5),
    )


def restore_history_window(saved: HistoryWindowPlacement, safe: Rect,
                           scale: float) -> tuple[tuple[float, float], tuple[float, float]]:
    x, y, width, height = safe
    factor = max(1.0, scale / .5) / saved.density if saved.density is not None else 1.0
    size = min(saved.width * factor / scale, width), min(saved.height * factor / scale, height)
    return fit_history_window((x + (width - size[0]) * saved.x,
                               y + (height - size[1]) * saved.y), size, safe)


def encode_history_window(saved: HistoryWindowPlacement) -> str:
    data = {"version": 1, "position": [saved.x, saved.y],
            "size_px": [saved.width, saved.height]}
    if saved.density is not None:
        data["ui_density"] = saved.density
    return json.dumps(data, separators=(",", ":"))


def decode_history_window(value: str) -> HistoryWindowPlacement | None:
    try:
        data = json.loads(value)
        if not isinstance(data, dict) or data.get("version") != 1:
            return None
        position, size = data["position"], data["size_px"]
        if len(position) != 2 or len(size) != 2:
            return None
        x, y, width, height = (float(v) for v in (*position, *size))
        if not all(isfinite(v) for v in (x, y, width, height)) or min(width, height) <= 0:
            return None
        density = float(data["ui_density"]) if "ui_density" in data else None
        if density is not None and (not isfinite(density) or density <= 0):
            return None
        return HistoryWindowPlacement(_fraction(x), _fraction(y), width, height, density)
    except (ValueError, KeyError, TypeError, OverflowError):
        return None
