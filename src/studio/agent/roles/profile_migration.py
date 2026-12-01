"""Reentrant profile upgrades with exact backups and no identity replacement."""
from __future__ import annotations

from dataclasses import replace

from .presentation import PROFILE_PREFERENCE, PROFILE_SCHEMA, PERSONALITY_PREFERENCE
from .store import RoleStateStore


def migrate_hero_profiles(store: RoleStateStore) -> int:
    """Upgrade legacy voice overrides only; a failed file remains byte-for-byte old."""
    changed = 0
    with store.transaction():
        for state in store.list_role_states():
            if state.preferences.get("hero_profile_schema") == PROFILE_SCHEMA:
                continue
            legacy = state.preferences.get(PERSONALITY_PREFERENCE)
            if not isinstance(legacy, str) or not legacy.strip():
                continue
            preferences = dict(state.preferences)
            existing = preferences.get(PROFILE_PREFERENCE)
            profile = dict(existing) if isinstance(existing, dict) else {}
            profile.setdefault("personality", legacy.strip())
            preferences.update(hero_profile=profile, hero_profile_schema=PROFILE_SCHEMA)
            store.save_profile_state(replace(state, preferences=preferences))
            changed += 1
    return changed


__all__ = ["migrate_hero_profiles"]
