"""Independent, reversible theme migration; never initialize onboarding/audio."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Callable, Protocol

THEME_MIGRATION_VERSION = 1
PUBLIC_THEME_IDS = ("tripo", "neon", "chili_quiet", "chili_mist", "chili_deepsea")
_PERSISTED_IDS = {
    0: "classic", 1: "neon", 2: "forest", 3: "glass", 4: "graphite_legacy",
    5: "lavender", 6: "metal", 7: "midnight", 8: "ocean", 9: "sunset",
    10: "desert", 11: "sunrise", 12: "moonlight", 13: "graphite",
    14: "paper", 15: "terminal", 16: "chili_quiet", 17: "chili_mist",
    18: "chili_deepsea", 19: "tripo",
}


@dataclass(frozen=True)
class ThemeIdentity:
    is_set: bool
    raw: int | str | None

    @property
    def name(self) -> str:
        if not self.is_set:
            return "neon"
        if type(self.raw) is int:
            return _PERSISTED_IDS.get(self.raw, "")
        return self.raw if isinstance(self.raw, str) else ""


class ThemePreferences(Protocol):
    ui_theme: str
    ui_theme_migration_version: int
    ui_theme_migration_backup: str
    customization_schema_version: int
    customization_revision: int
    customization_status: str
    customization_draft: str

    def is_property_set(self, key: str) -> bool: ...
    def property_unset(self, key: str) -> None: ...


def normalize_theme_id(value: str | int | None) -> str:
    name = ThemeIdentity(True, value).name
    return name if name in PUBLIC_THEME_IDS else "neon"


def migrate_draft_theme(raw: str) -> str:
    """Only replace theme values, preserving every other recovered field."""
    if not raw or len(raw) > 65536:
        return raw
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return raw
    if not isinstance(data, dict):
        return raw
    changed = False
    for key in ("current", "draft"):
        section = data.get(key)
        if isinstance(section, dict) and "ui_theme" in section:
            before = section["ui_theme"]
            after = normalize_theme_id(before)
            if after != before:
                section["ui_theme"] = after
                changed = True
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")) if changed else raw


def rollback_theme_migration(preferences: ThemePreferences, snapshot: str, *,
                             restore_identity: Callable[[ThemeIdentity], None] | None = None) -> None:
    """Restore only migration-owned values, including an originally unset theme."""
    data = json.loads(snapshot)
    identity = ThemeIdentity(data["theme"]["is_set"], data["theme"]["raw"])
    # Native restoration re-registers the preference class to write its raw
    # integer storage. Restore these fields first, while this RNA host is valid.
    preferences.customization_draft = data["customization_draft"]
    preferences.ui_theme_migration_version = data["previous_migration_version"]
    preferences.ui_theme_migration_backup = data["previous_migration_backup"]
    if restore_identity is not None:
        restore_identity(identity)
    elif identity.is_set:
        preferences.ui_theme = identity.name
    else:
        preferences.property_unset("ui_theme")


def migrate_theme_preferences(preferences: ThemePreferences, *, identity: ThemeIdentity | None = None,
                              persist: Callable[[], None] | None = None,
                              backup: Callable[[str], None] | None = None,
                              restore_identity: Callable[[ThemeIdentity], None] | None = None) -> bool:
    """Back up before mutation; keep this version independent of onboarding."""
    if preferences.ui_theme_migration_version >= THEME_MIGRATION_VERSION:
        return False
    if identity is None:
        is_set = preferences.is_property_set("ui_theme")
        identity = ThemeIdentity(is_set, preferences.ui_theme if is_set else None)
    data = {
        "version": THEME_MIGRATION_VERSION,
        "theme": {"is_set": identity.is_set, "raw": identity.raw, "id": identity.name},
        "metadata": {"customization_schema_version": preferences.customization_schema_version,
                     "customization_revision": preferences.customization_revision,
                     "customization_status": preferences.customization_status},
        "customization_draft": preferences.customization_draft,
        "previous_migration_version": preferences.ui_theme_migration_version,
        "previous_migration_backup": preferences.ui_theme_migration_backup,
    }
    snapshot = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if backup is not None:
        backup(snapshot)
    try:
        preferences.ui_theme_migration_backup = snapshot
        if identity.is_set:
            preferences.ui_theme = normalize_theme_id(identity.name)
        preferences.customization_draft = migrate_draft_theme(preferences.customization_draft)
        preferences.ui_theme_migration_version = THEME_MIGRATION_VERSION
        if persist is not None:
            persist()
    except Exception:
        rollback_theme_migration(preferences, snapshot, restore_identity=restore_identity)
        raise
    return True
