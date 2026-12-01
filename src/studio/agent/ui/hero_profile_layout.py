"""Geometry and identity selection for the native hero collection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class HeroProfileLayout:
    split: bool
    collection_width: float
    detail_width: float
    gap: float
    columns: int


def hero_profile_layout(width: float, unit: float = 1.0) -> HeroProfileLayout:
    """Use a separate detail page when two readable columns cannot fit."""
    width, unit = max(1.0, width), max(.25, unit)
    gap = 14.0 * unit
    split = width >= 700.0 * unit
    collection = min(258.0 * unit, width * .32) if split else width
    detail = max(1.0, width - collection - gap) if split else width
    columns = max(1, int((collection + gap) / (180.0 * unit + gap)))
    return HeroProfileLayout(split, collection, detail, gap, columns)


def select_hero_identity(identities: Iterable[tuple[str, str]], role_id: str,
                         state_id: str, current_role_id: str = "",
                         current_state_id: str = "") -> tuple[str, str] | None:
    """Keep exact personal instances; use the current instance only for its role."""
    values = tuple(identities)
    desired = (role_id, state_id)
    if desired in values:
        return desired
    if role_id:
        current = (current_role_id, current_state_id)
        if current_role_id == role_id and current in values:
            return current
        return next((key for key in values if key[0] == role_id), None)
    current = (current_role_id, current_state_id)
    return current if current in values else next(iter(values), None)
