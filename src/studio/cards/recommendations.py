"""Shared offline recommendation policy; execution and personal decks stay owned.

Candidates are validated before ranking or limiting. A suppression belongs to
one frozen target revision, so another asset (or an edited asset) stays usable.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import TYPE_CHECKING, Mapping, Sequence

from .capabilities import Availability, normalize_availability

if TYPE_CHECKING:
    from .catalog import CatalogCard
    from ..gui.asset_drag_payload import AssetDragPayload


ARRANGEMENT_ACTIONS = ("arrange_grid", "arrange_row", "arrange_column")
READY_STATES = frozenset({"ready", "adaptable"})
# Old stored menu preferences retain their meaning after adopting cards.
ACTION_ALIASES = {
    "refine_model": "card:preserve_refine",
    "prepare_model": "card:summon_model",
    "prepare_video": "card:subtle_motion",
}


def canonical_action(action_id: str) -> str:
    return ACTION_ALIASES.get(action_id, action_id)


def recommendation_family(card_id: str) -> str:
    action = card_id.removeprefix("card:").removeprefix("local:")
    return "arrangement" if action in ARRANGEMENT_ACTIONS else card_id.removeprefix("card:")


def scope_key(value: dict | tuple) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def asset_scope(payload: AssetDragPayload, scene_identity: int) -> str:
    """Include every input and frozen frame, without probing the filesystem."""
    children = payload.items or payload.group_items
    return scope_key((scene_identity, payload.media_kind, payload.asset_id, payload.source,
        payload.source_list_id, payload.scene_object, payload.scene_objects, payload.path,
        payload.video_frame, payload.video_time, payload.local_reference,
        tuple(asset_scope(child, scene_identity) for child in children)))


def ranked_cards(cards: Sequence[CatalogCard], compatibility: Mapping[str, Availability], *,
                 equipped_card_ids: Sequence[str] = (), facts: Mapping[str, bool | str] | None = None,
                 suppressed_ids: Sequence[str] = (), arrangement: str = "arrange_grid",
                 include_unready: bool = False) -> tuple[CatalogCard, ...]:
    """Return one useful representative per family, without changing the deck."""
    facts = facts or {}
    equipped = {card_id: index for index, card_id in enumerate(equipped_card_ids)}
    suppressed = {recommendation_family(value) for value in suppressed_ids}
    statuses = {card.id: normalize_availability(compatibility.get(card.id)) for card in cards}
    meaningful = {"apply_scale": not facts.get("unit_scale", False),
                  "align_x": not facts.get("aligned_x", False),
                  "ground_assets": not facts.get("grounded", False)}
    candidates = [card for card in cards
                  if (include_unready or statuses[card.id].state in READY_STATES)
                  and meaningful.get(card.action_id, True)
                  and recommendation_family(card.id) not in suppressed]
    # Family selection precedes the limit: row/column never crowd out a
    # different action. Prefer the user's current direction, then grid.
    arrangements = [card for card in candidates if card.action_id in ARRANGEMENT_ACTIONS]
    if arrangements:
        chosen = min(arrangements, key=lambda card: (
            statuses[card.id].state not in READY_STATES,
            card.action_id != arrangement, card.action_id != "arrange_grid", card.id))
        candidates = [card for card in candidates if card not in arrangements or card is chosen]
    priority = {"ground_assets": 14, "apply_scale": 1, "arrange_grid": 2,
                "arrange_row": 2, "arrange_column": 2, "align_x": 3,
                "extract_subject": 4, "freeze_frame": 4, "reference_fusion": 5,
                "summon_model": 6, "preserve_refine": 6, "replicate": 7,
                "subtle_motion": 8, "accelerated_evolution": 9, "add_camera": 20}
    goal = (str(facts.get("goal", "")) + " " + str(facts.get("stage", ""))).casefold()
    keywords = {"ground_assets": ("落地", "地面", "ground"), "apply_scale": ("缩放", "scale"),
                "arrange_grid": ("整理", "参考墙", "排列", "arrang", "reference wall"),
                "arrange_row": ("整理", "参考墙", "排列", "arrang", "reference wall"),
                "arrange_column": ("整理", "参考墙", "排列", "arrang", "reference wall"),
                "extract_subject": ("去背景", "提取主体", "抠图", "background", "cutout"),
                "summon_model": ("建模", "模型", "立体", "3d", "model", "blockout"),
                "preserve_refine": ("精炼", "细节", "完善模型", "refin", "detail"),
                "subtle_motion": ("动画", "视频", "motion", "video", "animation"),
                "reference_fusion": ("融合", "统一风格", "fusion", "combine"),
                "add_camera": ("相机", "构图", "镜头", "camera", "composition")}
    scores = {card.id: sum(1 for word in keywords.get(card.action_id, ()) if word in goal) for card in candidates}
    return tuple(sorted(candidates, key=lambda card: (
        {"ready": 0, "adaptable": 1, "needs_input": 2, "blocked": 3}[statuses[card.id].state],
        -scores[card.id], priority.get(card.action_id, 10), card.id not in equipped,
        equipped.get(card.id, len(equipped)), card.id)))


@dataclass(frozen=True)
class _Suppression:
    scope: str
    family: str
    expires_at: float


class RecommendationMemory:
    """Small session memory; callers report actual success or explicit dismissal."""

    def __init__(self) -> None:
        self._entries: list[_Suppression] = []

    def suppress(self, scope: str, action_id: str, now: float, *, dismissed: bool = False) -> None:
        if not scope or not action_id:
            return
        family = recommendation_family(canonical_action(action_id))
        self._entries = [entry for entry in self._entries
                         if entry.expires_at > now and (entry.scope, entry.family) != (scope, family)]
        self._entries.append(_Suppression(scope, family, now + (300.0 if dismissed else 90.0)))
        self._entries = self._entries[-128:]

    def hidden(self, scope: str, now: float) -> tuple[str, ...]:
        self._entries = [entry for entry in self._entries if entry.expires_at > now]
        return tuple(entry.family for entry in self._entries if entry.scope == scope)
