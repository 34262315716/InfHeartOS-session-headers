"""Bounded decoration and display-cache budgets, separate from business timers."""
from __future__ import annotations

from dataclasses import dataclass
from math import floor
from typing import Callable, Protocol


class EffectsPreferences(Protocol):
    ui_effects_profile: str
    ui_reduce_motion: bool
    assistant_presence: str
    card_presentation: str


@dataclass(frozen=True)
class EffectsBudget:
    profile: str
    texture_cache_bytes: int
    animation_fps: int
    hover_video_dimension: int
    thumbnail_dimension: int
    automatic_video: bool


_MIB = 1024 * 1024
BUDGETS = {
    "LOW": EffectsBudget("LOW", 64 * _MIB, 0, 512, 256, False),
    "BALANCED": EffectsBudget("BALANCED", 256 * _MIB, 30, 960, 512, True),
    "HIGH": EffectsBudget("HIGH", 384 * _MIB, 45, 1280, 512, True),
    "ULTRA": EffectsBudget("ULTRA", 512 * _MIB, 60, 1920, 768, True),
}
# The profile's display cache is a floor; free memory lets it grow to this
# multiple so switching pages keeps thumbnails instead of reloading them.
DISPLAY_CACHE_GROWTH = 4
# Share of memory, counting what the cache already holds, it may claim.
DISPLAY_CACHE_MEMORY_SHARE = 8
_budget = BUDGETS["BALANCED"]
_reduce_motion = False
_assistant = "STANDARD"
_cards = "CARDS"
# The effect a generation placeholder shows while it works (gui/scene_box_fx.EFFECT_CHOICES).
_placeholder_effect = "sweep"
_consumers: dict[str, Callable[[EffectsBudget], None]] = {}


def configure(preferences: EffectsPreferences) -> None:
    global _budget, _reduce_motion, _assistant, _cards
    previous = _budget
    _budget = BUDGETS.get(preferences.ui_effects_profile, BUDGETS["BALANCED"])
    _reduce_motion = bool(preferences.ui_reduce_motion)
    _assistant = preferences.assistant_presence
    _cards = preferences.card_presentation
    if _budget != previous:
        for callback in tuple(_consumers.values()):
            callback(_budget)


def register_consumer(owner: str, callback: Callable[[EffectsBudget], None]) -> None:
    _consumers[owner] = callback
    callback(_budget)


def unregister_consumer(owner: str) -> None:
    _consumers.pop(owner, None)


def budget() -> EffectsBudget:
    return _budget


def display_cache_bytes(floor: int, cached: int, available: int) -> int:
    """Size the display texture cache from the memory left on the machine.

    ``available`` is free physical memory, 0 when unknown. The cache keeps at
    least the profile's ``floor`` and shrinks back towards it as memory runs
    low, so a busy machine evicts thumbnails before it pages.
    """
    if available <= 0:
        return floor
    share = (cached + available) // DISPLAY_CACHE_MEMORY_SHARE
    return max(floor, min(floor * DISPLAY_CACHE_GROWTH, share))


def reduced_motion(local: bool = False) -> bool:
    return bool(local or _reduce_motion or _budget.animation_fps == 0)


def media_muted() -> bool:
    """Efficient mode: videos and audio you start yourself play without sound too."""
    return _assistant == "FOCUS"


def automatic_video_allowed() -> bool:
    return _budget.automatic_video and not _reduce_motion


def welcome_video_mode() -> str:
    """Return the welcome-page hero playback mode for the current UI budget.

    The welcome page is decorative, so reduced motion and the LOW profile
    always fall back to the existing static artwork.  BALANCED keeps the
    motion discoverable through hover, while HIGH and ULTRA can start the
    muted loop as soon as the page opens.
    """
    if reduced_motion() or _budget.profile == "LOW":
        return "STATIC"
    if _budget.profile in {"HIGH", "ULTRA"}:
        return "AUTO"
    return "HOVER"


def animation_time(now: float) -> float:
    """Sample decoration at a bounded cadence; never use for tasks or media."""
    rate = _budget.animation_fps
    return 0.0 if reduced_motion() else floor(now * rate) / rate


def assistant_presence() -> str:
    return _assistant


def placeholder_effect() -> str:
    """The effect a generation placeholder shows while it works, or "random" (one per placeholder)."""
    return _placeholder_effect


def set_placeholder_effect(effect: str) -> None:
    """The user's choice in Settings › Effects & Resources (synced with the other effect preferences)."""
    global _placeholder_effect
    _placeholder_effect = str(effect or "sweep")


def card_presentation() -> str:
    return _cards
