"""Preserve legacy preferences while handing the add-on over to InfHeartOS.

Asset, account and Agent data keep their existing storage identities. This
module only handles Blender's enabled-add-on records and RNA preferences.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from uuid import uuid4


ADDON_NAME = "InfHeartOS"
LEGACY_ADDON_NAME = "BlenderAIStudio"
_pending: dict = {}
_restoring_preferences = False


def _legacy_name(name: str) -> bool:
    return name == LEGACY_ADDON_NAME or name.startswith(LEGACY_ADDON_NAME + "-")


def snapshot_preferences(preferences) -> dict:
    """Serialize explicitly stored RNA values without evaluating external getters."""
    result = {}
    for prop in preferences.bl_rna.properties:
        key = prop.identifier
        if key in {"rna_type", "bl_idname"}:
            continue
        if prop.type == "POINTER":
            value = getattr(preferences, key, None)
            if value is not None:
                nested = snapshot_preferences(value)
                if nested:
                    result[key] = {"type": "POINTER", "value": nested}
        elif prop.type == "COLLECTION":
            value = getattr(preferences, key)
            if value:
                result[key] = {
                    "type": "COLLECTION",
                    "value": [snapshot_preferences(item) for item in value],
                }
        elif not prop.is_readonly and preferences.is_property_set(key):
            value = getattr(preferences, key)
            if getattr(prop, "is_array", False):
                value = list(value)
            elif isinstance(value, set):
                value = sorted(value)
            if not isinstance(value, (str, int, float, bool, list, type(None))):
                raise TypeError(f"Cannot preserve add-on preference {key!r}")
            result[key] = {"type": prop.type, "value": value}
            if key == "ui_theme" and prop.type == "ENUM":
                item = prop.enum_items.get(value)
                if item is not None:
                    result[key]["number"] = item.value
    return result


def merge_preferences(preferences, snapshot: dict) -> None:
    """Fill unset values; retain existing destination values, including defaults."""
    for key, entry in snapshot.items():
        prop = preferences.bl_rna.properties.get(key)
        if prop is None or key in {"rna_type", "bl_idname"} or prop.type != entry["type"]:
            continue
        value = entry["value"]
        if prop.type == "POINTER":
            target = getattr(preferences, key, None)
            if target is not None:
                merge_preferences(target, value)
        elif prop.type == "COLLECTION":
            target = getattr(preferences, key)
            if len(target) or preferences.is_property_set(key):
                continue
            for item in value:
                merge_preferences(target.add(), item)
        elif not prop.is_readonly and not preferences.is_property_set(key):
            if prop.type == "ENUM" and getattr(prop, "is_enum_flag", False):
                value = set(value)
            elif key == "ui_theme" and prop.type == "ENUM" and value not in prop.enum_items:
                # Retired theme choices no longer belong to the public RNA
                # declaration. The dedicated theme migration still receives
                # their backed-up raw number through legacy_theme_identity().
                value = "neon"
            setattr(preferences, key, value)


def _backup_preferences(module_name: str, snapshot: dict) -> str:
    """Finish a durable local backup before changing legacy registration state."""
    import bpy

    directory = bpy.utils.user_resource("CONFIG", path="InfHeartOS/migrations", create=True)
    if not directory:
        raise RuntimeError("Cannot locate the Blender configuration directory for the upgrade backup")
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"legacy-preferences-{uuid4().hex}.json"
    temporary = target.with_suffix(".tmp")
    payload = {"schema": 1, "source_module": module_name, "preferences": snapshot}
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return str(target)


def _remember_preferences(module_name: str, preferences) -> None:
    snapshot = snapshot_preferences(preferences)
    backup = _backup_preferences(module_name, snapshot)
    _pending["snapshots"][module_name] = snapshot
    _pending["backups"][module_name] = backup


def prepare_legacy_upgrade(module_name: str) -> None:
    """Stop a previous package before its shared operators and RNA are registered."""
    import addon_utils
    import bpy

    _pending.clear()
    if module_name != ADDON_NAME:
        return
    addons = bpy.context.preferences.addons
    names = {addon.module for addon in addons if _legacy_name(addon.module)}
    names.update(
        name for name, module in tuple(sys.modules.items())
        if "." not in name and _legacy_name(name)
        and getattr(module, "__addon_enabled__", False)
    )
    if not names:
        return
    _pending.update(names=sorted(names), snapshots={}, backups={})

    # Take every readable snapshot before the first unregister removes types.
    for name in _pending["names"]:
        addon = addons.get(name)
        preferences = getattr(addon, "preferences", None)
        if preferences is not None:
            _remember_preferences(name, preferences)

    for name in _pending["names"]:
        module = sys.modules.get(name)
        if module is None or not getattr(module, "__addon_enabled__", False):
            continue
        errors = []
        addon_utils.disable(name, default_set=False, handle_error=errors.append)
        if errors or getattr(module, "__addon_enabled__", False):
            backup = _pending["backups"].get(name, "the unchanged legacy preferences")
            raise RuntimeError(
                f"InfHeartOS could not stop {name}. Restart Blender before trying again. "
                f"Legacy settings are preserved at {backup}."
            ) from (errors[0] if errors else None)


def capture_disabled_legacy_preferences(preference_class) -> None:
    """Read saved disabled-package settings using the compatible current schema.

    Blender exposes Addon.preferences only while its matching RNA class is
    registered. Registering this preference class alone does not start the old
    add-on, its workers, tools, or UI.
    """
    import bpy

    original_id = preference_class.bl_idname
    annotations = preference_class.__annotations__
    original_theme = annotations.get("ui_theme")
    try:
        if original_theme is not None:
            # A disabled package has no class from which to read its old enum.
            # The saved enum is an integer. A private capture-only declaration
            # reads every retired slot without making it a public choice.
            annotations["ui_theme"] = bpy.props.IntProperty(default=1)
        for name in _pending.get("names", ()):
            if name in _pending["snapshots"]:
                continue
            addon = bpy.context.preferences.addons.get(name)
            if addon is None:
                continue
            preference_class.bl_idname = name
            bpy.utils.register_class(preference_class)
            try:
                if addon.preferences is None:
                    raise RuntimeError(f"Cannot read saved preferences for {name}")
                _remember_preferences(name, addon.preferences)
            finally:
                bpy.utils.unregister_class(preference_class)
    finally:
        preference_class.bl_idname = original_id
        if original_theme is not None:
            annotations["ui_theme"] = original_theme


def legacy_theme_identity() -> tuple[bool, int | str | None] | None:
    """Return the first legacy theme that would fill an unset new preference."""
    for name in _pending.get("names", ()):
        snapshot = _pending["snapshots"].get(name, {})
        theme = snapshot.get("ui_theme")
        if theme is not None:
            value = theme.get("number", theme["value"])
            if isinstance(value, (int, str)) and not isinstance(value, bool):
                return True, value
    return None


def legacy_upgrade_pending() -> bool:
    """An old enabled record is evidence even when its preference block is empty."""
    return bool(_pending.get("names"))


def legacy_preferences_restoring() -> bool:
    """Distinguish saved preference restoration from an explicit user action."""
    return _restoring_preferences


def migrate_legacy_preferences(preferences) -> None:
    global _restoring_preferences
    previous = _restoring_preferences
    _restoring_preferences = True
    try:
        for name in _pending.get("names", ()):
            snapshot = _pending["snapshots"].get(name)
            if snapshot is not None:
                merge_preferences(preferences, snapshot)
        if _pending:
            _pending["applied"] = True
    finally:
        _restoring_preferences = previous


def finish_legacy_upgrade() -> None:
    """Remove startup enable records only after the new registration succeeds."""
    import bpy

    addons = bpy.context.preferences.addons
    previous = []
    for name in _pending.get("names", ()):
        addon = addons.get(name)
        if addon is not None:
            if name not in _pending["backups"]:
                raise RuntimeError(f"Refusing to remove {name} without a preference backup")
            previous.append(addon)
    if previous and not _pending.get("applied"):
        raise RuntimeError("InfHeartOS preferences were not available; legacy settings remain unchanged")
    for addon in previous:
        addons.remove(addon)
    _pending.clear()
