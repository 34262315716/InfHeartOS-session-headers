"""Canonical product locales, shared by UI, authored content and Agent requests."""
from __future__ import annotations

try:
    import bpy
except ImportError:
    bpy = None

DEFAULT_LOCALE = "en_US"
SUPPORTED_LOCALES = ("en_US", "zh_HANS", "ja_JP", "ko_KR")
LANGUAGE_NAMES = {
    "en_US": "English", "zh_HANS": "中文", "ja_JP": "日本語", "ko_KR": "한국어",
}


def normalize_locale(locale: str | None) -> str:
    raw = str(locale or DEFAULT_LOCALE).strip().replace("-", "_")
    language = raw.casefold().split("_", 1)[0]
    return {"en": "en_US", "zh": "zh_HANS", "ja": "ja_JP", "ko": "ko_KR"}.get(
        language, raw or DEFAULT_LOCALE)


def active_locale() -> str:
    if bpy is None:
        return DEFAULT_LOCALE
    try:
        if not bpy.context.preferences.view.use_translate_interface:
            return DEFAULT_LOCALE
    except (AttributeError, RuntimeError):
        pass
    try:
        return normalize_locale(bpy.app.translations.locale)
    except (AttributeError, RuntimeError):
        return DEFAULT_LOCALE


# Blender's "Automatic" interface language: it follows the operating system.
AUTOMATIC_LANGUAGE = "DEFAULT"


def interface_language() -> str:
    """The interface language as a choice of ours: AUTOMATIC_LANGUAGE or a supported locale.

    A Blender language the add-on does not translate reads as English, which is
    what the add-on shows then.
    """
    view = bpy.context.preferences.view
    if not view.use_translate_interface:
        return DEFAULT_LOCALE
    if view.language == AUTOMATIC_LANGUAGE:
        return AUTOMATIC_LANGUAGE
    locale = normalize_locale(view.language)
    return locale if locale in SUPPORTED_LOCALES else DEFAULT_LOCALE


def set_interface_language(language: str) -> None:
    """Switch Blender's interface language, AUTOMATIC_LANGUAGE included, and redraw."""
    context = bpy.context
    view = context.preferences.view
    view.language = language
    # Blender translates only while these are on; they do not affect English.
    view.use_translate_interface = True
    view.use_translate_tooltips = True
    view.use_translate_reports = True
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            area.tag_redraw()
