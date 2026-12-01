"""Local presentation preferences and a side-effect-free customization draft.

RNA remains the only store for confirmed values. Serialized drafts are recovery
metadata, never an alternative source of runtime preferences.
"""
from .model import (
    ApplyResult, DraftSession, DIRECTION_PRESETS, OPTIONS,
    PROFESSION_RECOMMENDATIONS, PreferenceHost, SCHEMA_VERSION,
    apply_preferences, cancel_preferences, configure_persistence,
    defer_preferences, first_run_state, initialize_preferences,
    read_preferences,
)

__all__ = [
    "ApplyResult", "DraftSession", "DIRECTION_PRESETS", "OPTIONS",
    "PROFESSION_RECOMMENDATIONS", "PreferenceHost", "SCHEMA_VERSION",
    "apply_preferences", "cancel_preferences", "configure_persistence",
    "defer_preferences", "first_run_state", "initialize_preferences",
    "read_preferences",
]
