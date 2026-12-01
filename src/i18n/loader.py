from pathlib import Path
import importlib
from functools import lru_cache
from .locales import normalize_locale


def compile_translation(translations: tuple[tuple[str, str]]):
    t = {}
    for item in translations:
        if len(item) < 2:
            continue
        context = None if len(item) == 2 else item[2]
        source, translation = item[:2]
        t[(context, source)] = translation
    return t


def load_translations():
    translations_dir = Path(__file__).parent / "translations"
    translations_dict = {}

    for translation_file in translations_dir.glob("*.py"):
        if translation_file.stem == "__init__":
            continue
        language_code = translation_file.stem
        locale = language_code.replace("-", "_")
        translation_module = importlib.import_module(f".translations.{language_code}", package=__package__)
        if not hasattr(translation_module, "translations"):
            continue
        translations = getattr(translation_module, "translations")
        translations_dict[locale] = compile_translation(translations)

    return translations_dict


@lru_cache(maxsize=1)
def _catalog():
    return load_translations()


def translate_catalog(message: str, locale: str, context: str) -> str:
    """Resolve authored content for an explicit locale from the shared catalog.

    Unlike Blender's active-interface lookup this also works for role prompt
    compilation on workers and explicit-language content previews.
    """
    catalog = _catalog().get(normalize_locale(locale), {})
    return catalog.get((context, message), catalog.get((None, message), message))
