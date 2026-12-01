"""Geometry of the shared modal dialog, from design pixels to ImGui units.

Everything scales with one unit: the display (``ui_unit``) times the
Interface text size, so a larger text size widens the window, its padding and
its buttons instead of wrapping enlarged text into a fixed box. The window
never exceeds the safe viewport; taller content scrolls inside it.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .display_scale import ui_unit
from .typography import DIALOG_BODY, DIALOG_TITLE, font_base

# Window widths in design pixels: short confirmations and detailed approvals.
CONFIRM_WIDTH = 480.0
DETAIL_WIDTH = 600.0

_PADDING = (22.0, 18.0)
_SPACING = (10.0, 8.0)
_FRAME_PADDING = (8.0, 5.0)
_MARGIN = 16.0
_BUTTON_HEIGHT = 40.0
_BUTTON_MIN_WIDTH = 112.0
_BUTTON_PADDING = 20.0


@dataclass(frozen=True)
class DialogMetrics:
    """One frame's dialog geometry in ImGui units; font sizes are FontManager bases."""

    unit: float
    width: float
    max_height: float
    padding: tuple[float, float]
    spacing: tuple[float, float]
    frame_padding: tuple[float, float]
    title_font: float
    body_font: float
    button_height: float
    button_min_width: float
    button_padding: float

    def px(self, value: float) -> float:
        """Convert design pixels to ImGui units for this dialog."""
        return value * self.unit


def dialog_metrics(screen_scale: float, text_scale: float, width: float,
                   safe_size: tuple[float, float]) -> DialogMetrics:
    unit = ui_unit(screen_scale) * max(.5, text_scale)
    margin = _MARGIN * unit
    safe_width, safe_height = safe_size
    return DialogMetrics(
        unit=unit,
        width=max(1.0, min(width * unit, safe_width - 2.0 * margin)),
        max_height=max(1.0, safe_height - 2.0 * margin),
        padding=(_PADDING[0] * unit, _PADDING[1] * unit),
        spacing=(_SPACING[0] * unit, _SPACING[1] * unit),
        frame_padding=(_FRAME_PADDING[0] * unit, _FRAME_PADDING[1] * unit),
        title_font=font_base(DIALOG_TITLE, screen_scale),
        body_font=font_base(DIALOG_BODY, screen_scale),
        button_height=_BUTTON_HEIGHT * unit,
        button_min_width=_BUTTON_MIN_WIDTH * unit,
        button_padding=_BUTTON_PADDING * unit,
    )


def action_widths(metrics: DialogMetrics, label_widths: Sequence[float]) -> tuple[float, ...]:
    """Each button fits its measured label; short labels keep the minimum width."""
    return tuple(max(metrics.button_min_width, width + 2.0 * metrics.button_padding)
                 for width in label_widths)


def action_slots(metrics: DialogMetrics, widths: Sequence[float],
                 available: float) -> tuple[tuple[float, float, float], ...]:
    """``(x, y, width)`` offsets per button: one right-aligned row, else stacked at full width."""
    gap = metrics.spacing[0]
    total = sum(widths) + gap * max(0, len(widths) - 1)
    if total <= available:
        slots = []
        x = available - total
        for width in widths:
            slots.append((x, 0.0, width))
            x += width + gap
        return tuple(slots)
    step = metrics.button_height + metrics.spacing[1]
    return tuple((0.0, index * step, available) for index in range(len(widths)))


__all__ = [
    "CONFIRM_WIDTH",
    "DETAIL_WIDTH",
    "DialogMetrics",
    "action_slots",
    "action_widths",
    "dialog_metrics",
]
