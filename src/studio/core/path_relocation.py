"""Rewrite absolute paths after a storage folder moves.

Pure helpers shared by the asset library move and the stores that keep
absolute paths to library files (prompt asset lists, saved generation state).
"""
from __future__ import annotations

from pathlib import Path

JsonValue = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


def relocate_path(raw: str, previous: Path, target: Path) -> str:
    """``raw`` moved under ``target`` when it lies inside ``previous``; otherwise unchanged."""
    if not raw:
        return raw
    candidate = Path(raw)
    if not candidate.is_absolute():
        return raw
    try:
        relative = candidate.resolve(strict=False).relative_to(previous)
    except (OSError, RuntimeError, ValueError):
        return raw
    return str(target / relative)


def relocate_json(value: JsonValue, previous: Path, target: Path) -> JsonValue:
    """A copy of ``value`` with every path string inside ``previous`` moved under ``target``."""
    if isinstance(value, str):
        return relocate_path(value, previous, target)
    if isinstance(value, list):
        return [relocate_json(item, previous, target) for item in value]
    if isinstance(value, dict):
        return {key: relocate_json(item, previous, target) for key, item in value.items()}
    return value


__all__ = ["JsonValue", "relocate_json", "relocate_path"]
