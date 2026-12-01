"""Portable local sound-pack identities shared by drafts and asset resolution."""
from __future__ import annotations


DEFAULT_SOUND_THEME = "01WindMira"


def valid_sound_theme_name(value: str) -> bool:
    """Accept a single local directory name, never a path or control sequence."""
    return (bool(value) and len(value) <= 128 and value not in {".", ".."}
            and value == value.strip() and not any(char in value for char in "/\\:")
            and all(ord(char) >= 32 and ord(char) != 127 for char in value))
