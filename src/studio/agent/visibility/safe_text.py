"""The allowlist every name shown to the user passes: object names, labels, apps.

Code, commands, paths, markup and secrets read as nothing, so tool arguments and
results can never reach the interface through a name.
"""
from __future__ import annotations

import re
from typing import TypeAlias


JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


def safe_phrase(value: JsonValue, *, limit: int = 56) -> str:
    """A short display name, or \"\" when it could be code, a command, a path or a secret."""
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if not text or len(text) > 400 or any(char in text for char in "\r\n`{}[]()<>=/\\;#$|"):
        return ""
    if "--" in text or re.search(r"\b(?:import|def|class|return|lambda|raise)\s", text, re.I):
        return ""
    if re.match(r"(?:python\d*|powershell|cmd|bash|curl|wget|pip\d*|git|rm|del|exec|eval|print)(?:\s|$)", text, re.I):
        return ""
    if re.search(r"(?<![A-Za-z0-9_])(?:bpy|bmesh|mathutils)\s*\.", text, re.I):
        return ""
    if re.search(r"\b(?:api[_ -]?key|access[_ -]?token|password|secret)\s*[:=]", text, re.I):
        return ""
    if not all(char.isalnum() or char.isspace() or char in "_，。！？、：,.!?:-—·（）「」'\"" for char in text):
        return ""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"
