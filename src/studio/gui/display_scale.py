"""Display scaling policy, independent of Blender and the drawing backend.

Blender's system.ui_scale already includes OS DPI and its interface preference.
The view.ui_scale slider alone does not. All HUD geometry and pointer mapping
use the same resolved scale; the fixed 0.5 is the existing theme's design unit.
"""
from __future__ import annotations

from math import isfinite


def ui_unit(screen_scale: float) -> float:
    """Convert a UI design pixel to ImGui units without cancelling UI scaling.

    The theme's design scale is 0.5. At that scale the existing 16px labels
    retain their size; at twice the effective scale they render at 32px.
    As with the viewport header, scales below the design baseline retain a
    minimum readable physical size. This is for text, controls and spacing,
    never for converting projected positions or image pixels.
    """
    scale = _positive(screen_scale, 0.5)
    return max(1.0, scale / 0.5) / scale


def window_chrome_unit(screen_scale: float) -> float:
    """Scale the Settings shell and dialog title outlines."""
    return ui_unit(screen_scale) * 0.6


def _positive(value, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return fallback
    return number if isfinite(number) and number > 0.0 else fallback


def effective_scale_mode(addon_preferences) -> str:
    """Honor an explicitly saved legacy scale until Auto is explicitly chosen."""
    mode = getattr(addon_preferences, "ui_scale_mode", "AUTO")
    is_set = getattr(addon_preferences, "is_property_set", None)
    if callable(is_set):
        if not is_set("ui_scale_mode") and is_set("ui_pre_scale"):
            return "CUSTOM"
    return "CUSTOM" if mode == "CUSTOM" else "AUTO"


def resolve_display_scale(preferences, addon_preferences) -> float:
    view = getattr(preferences, "view", None)
    view_scale = _positive(getattr(view, "ui_scale", None), 1.0)
    if effective_scale_mode(addon_preferences) == "CUSTOM":
        # Preserve the exact pre-adaptation manual contract for existing users.
        multiplier = _positive(getattr(addon_preferences, "ui_pre_scale", None), 0.5)
        scale = view_scale * min(2.0, max(0.3, multiplier))
    else:
        system = getattr(preferences, "system", None)
        # Background Blender reports zero here. No monitor-specific platform
        # calls, environment edits or assumptions about desktop resolution.
        scale = _positive(getattr(system, "ui_scale", None), view_scale) * 0.5
    return min(8.0, max(0.1, scale))


class DisplayScaleState:
    """Apply display changes only at safe frame boundaries, never mid-drag."""

    def __init__(self, value: float):
        self.value = _positive(value, 0.5)

    def update(self, target: float, *, interacting: bool = False) -> bool:
        target = _positive(target, self.value)
        if interacting or abs(target - self.value) < 1e-6:
            return False
        self.value = target
        return True
