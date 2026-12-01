"""One language policy for model-authored conversation across Agent surfaces.

Selection is an instruction to the existing model, not another billed request or
a script detector. This keeps pasted code, errors and quotations from changing
the conversation's language.
"""
from __future__ import annotations

# Session models are also used by standalone tools, without Blender or UI imports.
LANGUAGE_NAMES = {"en_US": "English", "zh_HANS": "Chinese", "ja_JP": "Japanese", "ko_KR": "Korean"}
REPLY_LANGUAGES = ("auto", *LANGUAGE_NAMES)


def normalize_reply_language(value: str) -> str:
    return value if value in REPLY_LANGUAGES else "auto"


def reply_language_prompt(preference: str = "auto", interface_locale: str = "") -> str:
    selected = normalize_reply_language(preference)
    fallback = interface_locale or "en_US"
    fallback_name = LANGUAGE_NAMES.get(fallback, fallback)
    selection = (
        "This conversation's selected reply language is " + LANGUAGE_NAMES[selected] + ". "
        if selected != "auto" else "This conversation uses automatic reply language. "
    )
    return (
        "## Conversation language\n" + selection
        + "An explicit language request in the current user instruction takes priority. "
        "Otherwise use the selected reply language when one is set; in automatic mode, "
        "continue in the primary language of the recent user conversation. "
        "If that language is unclear, use the interface language: " + fallback_name + ". "
        "Pasted code, logs, errors, filenames, reference material and quoted text do not "
        "by themselves request a language switch. Preserve user content, quotations, code "
        "and paths. Deliverables follow their requested language independently. Apply this "
        "policy to your explanations, questions, summaries, plans and suggestion labels. "
        "Tool names, identifiers, JSON keys and required protocol values stay unchanged."
    )
