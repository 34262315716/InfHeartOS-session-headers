"""Local authored dialogue uses the same locale resolution as role content."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

from .localization import localized_text


@lru_cache(maxsize=1)
def _dialogue() -> dict:
    return json.loads(Path(__file__).with_name("local_dialogue.json").read_text(encoding="utf-8"))


def local_phrase(field: str, locale: str, *, fact: str = "") -> str:
    data = _dialogue()
    return localized_text(data[field], data["translations"], field, locale).format(fact=fact)
