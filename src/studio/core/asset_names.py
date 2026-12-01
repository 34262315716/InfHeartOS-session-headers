"""Readable media names independent of content-addressed storage identities."""
from __future__ import annotations

import re


_GENERATED_NAME_RE = re.compile(
    r"(?:b2-)?(?:[0-9a-f]{16,}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})"
    r"(?:\.[a-z0-9]+)?(?:_(?:video_)?plane)?(?:\.\d{3})?",
    re.IGNORECASE,
)


def readable_asset_name(name: str, fallback: str = "") -> str:
    """Keep authored names; suppress complete generated hash/UUID names only."""
    candidate = name.strip()
    return candidate if candidate and _GENERATED_NAME_RE.fullmatch(candidate) is None else fallback
