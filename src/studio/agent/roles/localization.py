"""Locale helpers for authored role content.

Authored content keeps an English base value for backwards compatibility and
may provide translations keyed by Blender locale (``en_US``, ``zh_HANS``, ``ja_JP`` and ``ko_KR``).  This module intentionally has no Blender import at module load
time so the role parser and tests remain usable outside Blender.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


DEFAULT_LOCALE = "en_US"
SIMPLIFIED_CHINESE_LOCALE = "zh_HANS"


def normalize_locale(locale: object | None) -> str:
    """Return the canonical key used by authored content."""

    raw = str(locale or DEFAULT_LOCALE).strip().replace("-", "_")
    lowered = raw.casefold()
    if lowered.startswith("zh"):
        return SIMPLIFIED_CHINESE_LOCALE
    if lowered.startswith("en"):
        return DEFAULT_LOCALE
    if lowered.startswith("ja"):
        return "ja_JP"
    if lowered.startswith("ko"):
        return "ko_KR"
    return raw or DEFAULT_LOCALE


def active_locale() -> str:
    """Read Blender's current interface locale without requiring Blender.

    Disabling *Translate Interface* intentionally selects English for authored
    content, matching Blender's own interface behaviour.
    """

    try:
        import bpy  # type: ignore
    except Exception:
        return DEFAULT_LOCALE
    translations = getattr(getattr(bpy, "app", None), "translations", None)
    locale = getattr(translations, "locale", DEFAULT_LOCALE)
    preferences = getattr(getattr(bpy, "context", None), "preferences", None)
    view = getattr(preferences, "view", None)
    if not bool(getattr(view, "use_translate_interface", True)):
        return DEFAULT_LOCALE
    return normalize_locale(locale)


def normalize_translations(value: object | None) -> dict[str, dict[str, str]]:
    """Normalize a user-authored translation map while ignoring malformed data."""

    if not isinstance(value, Mapping):
        return {}
    result: dict[str, dict[str, str]] = {}
    for locale, fields in value.items():
        if not isinstance(fields, Mapping):
            continue
        normalized_fields: dict[str, str] = {}
        for field, text in fields.items():
            field_name = str(field or "").strip()
            text_value = str(text or "").strip()
            if field_name and text_value:
                normalized_fields[field_name] = text_value
        if normalized_fields:
            result[normalize_locale(locale)] = normalized_fields
    return result


def localized_text(
    base: object,
    translations: object | None,
    field: str,
    locale: object | None = None,
) -> str:
    """Resolve one field with locale-aware fallback to the English base."""

    base_text = str(base or "").strip()
    maps = normalize_translations(translations)
    target = normalize_locale(active_locale() if locale is None else locale)
    if target != DEFAULT_LOCALE:
        translated = maps.get(target, {}).get(str(field), "")
        if translated:
            return translated
    english = maps.get(DEFAULT_LOCALE, {}).get(str(field), "")
    return english or base_text


def localized(item: Any, field: str, locale: object | None = None) -> str:
    """Resolve a field on a role/workflow/command object."""

    resolve = getattr(item, "localized", None)
    if callable(resolve):
        return resolve(field, locale)
    return localized_text(
        getattr(item, field, ""),
        getattr(item, "translations", None),
        field,
        locale,
    )


__all__ = [
    "DEFAULT_LOCALE",
    "SIMPLIFIED_CHINESE_LOCALE",
    "active_locale",
    "localized",
    "localized_text",
    "normalize_locale",
    "normalize_translations",
]
