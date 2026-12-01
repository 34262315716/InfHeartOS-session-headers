"""Shared interaction preferences, backed by the existing Blender properties.

No defaults or migration are applied here: opening this editor must preserve
saved choices, hero profiles, session prompts and execution permissions.
"""
from __future__ import annotations

from typing import Protocol


class GlobalTendencyPreferences(Protocol):
    suggestion_policy: str
    activity_narration_mode: str
    activity_narration_frequency: str
    activity_narration_sound_mode: str
    auto_open_subagent_windows: bool


TENDENCY_OPTIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "suggestion_policy": (("AUTO", "Automatic"), ("ALWAYS", "Always"), ("MANUAL", "Manual")),
    "activity_narration_mode": (
        ("OFF", "Off"), ("STATUS", "Status bar"), ("DIALOG", "Dialogue"), ("IMMERSIVE", "Immersive"),
    ),
    "activity_narration_frequency": (
        ("OFF", "Off"), ("KEY", "Key moments"), ("STANDARD", "Standard"), ("DETAILED", "Detailed"),
    ),
    "activity_narration_sound_mode": (("OFF", "Off"), ("SHORT", "Short phrases"), ("FULL", "Full phrases")),
}

FOCUS_DEFAULTS: tuple[tuple[str, str | bool], ...] = (
    ("suggestion_policy", "AUTO"),
    ("activity_narration_mode", "STATUS"),
    ("activity_narration_frequency", "KEY"),
    ("activity_narration_sound_mode", "OFF"),
    ("auto_open_subagent_windows", False),
)


def update_tendency(preferences: GlobalTendencyPreferences, key: str, value: str | bool) -> None:
    """Update only the explicitly chosen existing preference."""
    if key == "auto_open_subagent_windows":
        if not isinstance(value, bool):
            raise ValueError("Task window preference must be a boolean")
    elif key not in TENDENCY_OPTIONS or value not in {item[0] for item in TENDENCY_OPTIONS[key]}:
        raise ValueError("Unknown global tendency option")
    setattr(preferences, key, value)
