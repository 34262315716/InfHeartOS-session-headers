"""Studio modes: one explicit choice sets sound, commentary, heroes and cards.

``assistant_presence`` stores the mode: FOCUS (Efficient), QUIET (Simple),
STANDARD and EXPRESSIVE (Companion). Choosing a mode writes every value below
once; each one stays adjustable afterwards from its own switch, and a mode
whose values were changed reads as Custom. Loading preferences or reopening
Studio never rewrites them. Efficient also silences media you play yourself
and keeps invitations out of the way; both follow the stored mode. Modes
leave the balance row and the wallet companion alone: she stays tucked on the
avatar until the user calls her out.

An upgrade moves to Efficient once (``migrate_to_modes``) and keeps what it
had in ``studio_mode_restore`` until the user restores or dismisses it.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import TYPE_CHECKING, Mapping, Protocol, TypeAlias

if TYPE_CHECKING:
    from ..agent.config import AgentConfig

Value: TypeAlias = str | bool


@dataclass(frozen=True)
class PresencePreset:
    narration: str
    celebration: str
    hero_bar: bool
    cards: bool
    tray_tab: str
    # Interface sounds and task alerts together; character speech on its own.
    sounds: bool
    speech: str


PRESENCE_LEVELS = ("FOCUS", "QUIET", "STANDARD", "EXPRESSIVE")
# New installs and upgrades start Efficient.
DEFAULT_LEVEL = "FOCUS"
# Efficient and Simple keep heroes, cards and commentary out of the viewport.
MINIMAL_LEVELS = frozenset({"FOCUS", "QUIET"})
PRESENCE_PRESETS = {
    # Efficient: nothing speaks, plays or asks.
    "FOCUS": PresencePreset(narration="OFF", celebration="OFF", hero_bar=False, cards=False, tray_tab="context",
                            sounds=False, speech="OFF"),
    # Simple: only what the task needs. Card suggestions stay in the object
    # toolbar's actions; heroes stay in the conversation.
    "QUIET": PresencePreset(narration="OFF", celebration="OFF", hero_bar=False, cards=False, tray_tab="context",
                            sounds=False, speech="OFF"),
    "STANDARD": PresencePreset(narration="STATUS", celebration="LIGHT", hero_bar=False, cards=True, tray_tab="context",
                               sounds=True, speech="OFF"),
    "EXPRESSIVE": PresencePreset(narration="DIALOG", celebration="STANDARD", hero_bar=True, cards=True, tray_tab="deck",
                                 sounds=True, speech="SHORT"),
}
# The preference values a mode writes, in the order a restore writes them back.
PREFERENCE_KEYS = ("assistant_presence", "activity_narration_mode", "activity_celebration", "feedback_muted",
                   "sound_enabled", "feedback_task_sounds_enabled", "activity_narration_sound_mode")
# What can differ from a mode, in the order the Custom summary names it.
DIFFERENCES = ("sounds", "speech", "narration", "hero_bar", "cards", "celebration")
MODES_VERSION = 1


class PresencePreferences(Protocol):
    assistant_presence: str
    activity_narration_mode: str
    activity_celebration: str
    feedback_muted: bool
    sound_enabled: bool
    feedback_task_sounds_enabled: bool
    activity_narration_sound_mode: str


class MigrationPreferences(PresencePreferences, Protocol):
    studio_modes_version: int
    studio_mode_restore: str
    presence_surfaces_pending: bool
    customization_draft: str


def preset_values(level: str) -> dict[str, Value]:
    """The preference values ``level`` writes; an unknown level raises KeyError."""
    preset = PRESENCE_PRESETS[level]
    return {"assistant_presence": level, "activity_narration_mode": preset.narration,
            "activity_celebration": preset.celebration, "feedback_muted": not preset.sounds,
            "sound_enabled": preset.sounds, "feedback_task_sounds_enabled": preset.sounds,
            "activity_narration_sound_mode": preset.speech}


def _write(preferences: PresencePreferences, values: Mapping[str, Value]) -> None:
    # Muting comes before silencing and enabling sound before unmuting: turning
    # interface sounds on unmutes feedback by itself.
    order = (("feedback_muted", "sound_enabled") if values.get("feedback_muted") else
             ("sound_enabled", "feedback_muted"))
    for key in (*order, *(key for key in PREFERENCE_KEYS if key not in order)):
        # RNA is dynamic; the keys come from the fixed registry above.
        if key in values and getattr(preferences, key) != values[key]:
            setattr(preferences, key, values[key])


def apply_presence_values(preferences: PresencePreferences, level: str) -> PresencePreset:
    """Write the preference values of ``level``; the hero bar and cards live in the Agent configuration."""
    values = preset_values(level)
    _write(preferences, values)
    return PRESENCE_PRESETS[level]


def apply_presence_surfaces(config: AgentConfig, level: str) -> PresencePreset:
    """Write the surfaces stored with the Agent configuration: hero bar and cards."""
    preset = PRESENCE_PRESETS[level]
    config.set_role_bar_floating(visible=preset.hero_bar)
    config.set_action_card_settings(enabled=preset.cards, tray_tab=preset.tray_tab, tray_collapsed=False)
    return preset


def apply_presence(preferences: PresencePreferences, config: AgentConfig, level: str) -> PresencePreset:
    """An explicit mode choice sets every value it names."""
    preset = apply_presence_surfaces(config, level)
    apply_presence_values(preferences, level)
    return preset


def presence_differences(preferences: PresencePreferences, *, hero_bar: bool, cards: bool,
                         level: str | None = None) -> tuple[str, ...]:
    """What differs from ``level`` (the stored mode by default), named from ``DIFFERENCES``.

    Muted feedback is silent whatever its other switches say, so a silent mode
    matches it; a mode with sound needs feedback, interface sounds and task alerts on.
    """
    level = preferences.assistant_presence if level is None else level
    preset = PRESENCE_PRESETS.get(level)
    if preset is None:
        return DIFFERENCES
    muted = bool(preferences.feedback_muted)
    audible = not muted and (bool(preferences.sound_enabled) or bool(preferences.feedback_task_sounds_enabled))
    speaking = not muted and preferences.activity_narration_sound_mode != "OFF"
    differ = {
        "sounds": (muted or not preferences.sound_enabled or not preferences.feedback_task_sounds_enabled)
        if preset.sounds else audible,
        "speech": preferences.activity_narration_sound_mode != preset.speech if preset.sounds else speaking,
        "narration": preferences.activity_narration_mode != preset.narration,
        "hero_bar": bool(hero_bar) != preset.hero_bar,
        "cards": bool(cards) != preset.cards,
        "celebration": preferences.activity_celebration != preset.celebration,
    }
    return tuple(key for key in DIFFERENCES if differ[key])


def is_minimal(level: str) -> bool:
    """Efficient and Simple keep heroes, cards and commentary out of the viewport."""
    return level in MINIMAL_LEVELS


def migrate_draft_values(raw: str, values: Mapping[str, Value]) -> str:
    """Move a saved customization draft onto ``values`` so resuming it is not a conflict.

    Values the draft left alone follow the move; values the user chose in it stay chosen.
    """
    if not raw or len(raw) > 65536:
        return raw
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    current, draft = (data.get("current"), data.get("draft")) if isinstance(data, dict) else (None, None)
    if not isinstance(current, dict) or not isinstance(draft, dict):
        return raw
    for key, value in values.items():
        if key in current and key in draft:
            if draft[key] == current[key]:
                draft[key] = value
            current[key] = value
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def migrate_to_modes(preferences: MigrationPreferences) -> bool:
    """Move an upgrade to Efficient once, keeping what it had to restore on request.

    The hero bar and cards live in the Agent configuration, so the first Studio
    host records them (``record_surfaces``) and then hides them.
    """
    if preferences.studio_modes_version >= MODES_VERSION:
        return False
    snapshot = {key: getattr(preferences, key) for key in PREFERENCE_KEYS}
    preferences.studio_mode_restore = json.dumps(snapshot, separators=(",", ":"))
    apply_presence_values(preferences, DEFAULT_LEVEL)
    preferences.customization_draft = migrate_draft_values(preferences.customization_draft,
                                                           preset_values(DEFAULT_LEVEL))
    preferences.presence_surfaces_pending = True
    preferences.studio_modes_version = MODES_VERSION
    return True


def restore_snapshot(preferences: MigrationPreferences) -> dict[str, Value] | None:
    """The values kept by ``migrate_to_modes``, or None when there is nothing valid to restore."""
    try:
        data = json.loads(preferences.studio_mode_restore or "null")
    except ValueError:
        return None
    if not isinstance(data, dict) or not set(PREFERENCE_KEYS) <= set(data):
        return None
    if data["assistant_presence"] not in PRESENCE_LEVELS:
        return None
    if not all(isinstance(value, (str, bool)) for value in data.values()):
        return None
    return data


def record_surfaces(preferences: MigrationPreferences, *, hero_bar: bool, cards: bool) -> None:
    """Add the upgrade's hero bar and cards to its snapshot before the first host hides them."""
    data = restore_snapshot(preferences)
    if data is None or "hero_bar" in data:
        return
    data.update(hero_bar=bool(hero_bar), cards=bool(cards))
    preferences.studio_mode_restore = json.dumps(data, separators=(",", ":"))


def restore_previous(preferences: MigrationPreferences, config: AgentConfig) -> bool:
    """Put back what the upgrade had before it moved to Efficient; the snapshot is used once."""
    data = restore_snapshot(preferences)
    preferences.studio_mode_restore = ""
    if data is None:
        return False
    _write(preferences, {key: data[key] for key in PREFERENCE_KEYS})
    if "hero_bar" in data:
        config.set_role_bar_floating(visible=bool(data["hero_bar"]))
        config.set_action_card_settings(enabled=bool(data["cards"]))
    return True


__all__ = ["DEFAULT_LEVEL", "DIFFERENCES", "MODES_VERSION", "PREFERENCE_KEYS", "PRESENCE_LEVELS", "PRESENCE_PRESETS",
           "PresencePreset", "apply_presence", "apply_presence_surfaces", "apply_presence_values", "is_minimal",
           "migrate_draft_values", "migrate_to_modes", "presence_differences", "preset_values", "record_surfaces", "restore_previous",
           "restore_snapshot"]
