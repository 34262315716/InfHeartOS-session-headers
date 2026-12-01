"""Deterministic behavior-to-card offers from immutable, host-owned snapshots.

Only an explicit action consumes an offer. Focus means actual input focus or an
active generation panel, not merely a visible editor. Personal deck order is
never changed by this module, and absent context never starts an AI request.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from types import MappingProxyType
from typing import Mapping

from .capabilities import AVAILABILITY_STATES, card_availability, normalize_availability
from .recommendations import READY_STATES, ranked_cards, recommendation_family


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("Context offers only accept plain snapshot values")


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class ContextOffer:
    id: str
    title: str
    description: str
    icon: str
    action: str
    card_id: str = ""
    state: str = "ready"
    reason: str = ""
    payload: Mapping = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self):
        if self.state not in AVAILABILITY_STATES:
            raise ValueError("Unknown card availability state")
        object.__setattr__(self, "payload", _freeze(self.payload or {}))


@dataclass(frozen=True)
class ContextSnapshot:
    label: str = "Context suggestions"
    offers: tuple[ContextOffer, ...] = ()
    signature: str = ""

    def __post_init__(self):
        object.__setattr__(self, "offers", tuple(self.offers))


def build_context_snapshot(cards=(), *, prompt_focused=False, prompt_key=(), prompt_label="",
                           selected_text="", selected_text_has_mentions=False, prompt_text="",
                           text_read_only=False,
                           can_undo_prompt=False, generation=None, selection_count=0,
                           selection_kinds=(), receipt=None, compatibility=None,
                           equipped_card_ids=(), facts=None, suppressed_ids=(),
                           arrangement="arrange_grid", limit=3) -> ContextSnapshot:
    """Recommend at most three actions that can use the current frozen inputs.

    ``generation`` accepts focused/generation_type/model_id/can_save/label/reason.
    ``receipt`` accepts card_id/state/can_repeat/can_locate/can_save/result_id.
    Completion actions are exposed only when the host advertises the matching
    route; a title or result name alone is never enough to promise navigation.
    ``compatibility`` supplies authoritative Availability values by card ID.
    """
    cards = tuple(cards)
    generation, receipt, compatibility = generation or {}, receipt or {}, compatibility or {}
    equipped = frozenset(equipped_card_ids)
    prompt_key = _freeze(prompt_key)
    selection_kinds = tuple(selection_kinds)
    selected_text, prompt_text = str(selected_text), str(prompt_text)
    prompt_kind = str(prompt_key[0]) if isinstance(prompt_key, tuple) and prompt_key else ""
    suggestions = []
    behavior = "scene_empty"
    label = "Scene actions"

    def availability(card):
        if card.id in compatibility:
            return normalize_availability(compatibility[card.id])
        return card_availability(card, selection_count=selection_count, selection_kinds=selection_kinds,
                                 prompt_focused=prompt_focused, prompt_kind=prompt_kind, generation=generation)

    def offer_card(card):
        status = availability(card)
        if status.state not in READY_STATES or recommendation_family(card.id) in suppressed_ids:
            return
        suggestions.append(ContextOffer("use:" + card.id, card.title, card.description, card.icon,
                                        "use_card", card.id, status.state, status.reason))

    def prompt_cards():
        return sorted((card for card in cards if card.kind == "prompt"
                       and (getattr(card, "source", "") != "command" or prompt_kind == "genesis")),
                      key=lambda card: (card.id not in equipped, getattr(card, "source", "") != "builtin", card.id))

    if prompt_focused and selected_text.strip():
        behavior, label = "prompt_selection", "Selected text"
        payload = {"prompt_key": prompt_key, "text": selected_text, "read_only": bool(text_read_only)}
        if not selected_text_has_mentions:
            suggestions.append(
                ContextOffer("save:selected_text", "Save text as prompt card", "Reuse this selected text from your card library",
                             "prompt_optimizer/style", "save_prompt_selection", payload=payload))
        suggestions.extend((
                ContextOffer("prepare:rewrite", "Rewrite selected text", "Replaces the selection when it returns; Undo restores it",
                             "context_menu/edit", "prepare_rewrite", payload=payload),
                ContextOffer("prepare:translate", "Translate selected text", "Replaces the selection when it returns; Undo restores it",
                             "tools/image/edit_text", "prepare_translate", payload=payload),
        ))
    elif prompt_focused:
        behavior, label = "prompt_focus", "Writing a prompt"
        if can_undo_prompt:
            suggestions.append(ContextOffer("undo:prompt", "Undo card insertion", "Restore the draft before the last card insertion",
                                            "prompt_optimizer/history", "undo_prompt", payload={"prompt_key": prompt_key}))
        for card in prompt_cards():
            offer_card(card)
    elif generation.get("focused"):
        behavior, label = "generation_parameters", "Generation parameters"
        if generation.get("can_save"):
            suggestions.append(ContextOffer("save:parameters", "Save parameter card", "Reuse this model and its current generation settings",
                                            "navigation/settings", "save_preset", payload={
                                                "generation_type": str(generation.get("generation_type", "")),
                                                "model_id": str(generation.get("model_id", "")),
                                            }))
        for card in sorted((card for card in cards if card.kind == "preset"), key=lambda card: (card.id not in equipped, card.id)):
            # A preset from another model is available from the library, but
            # is not a useful contextual recommendation for this active model.
            if availability(card).state in {"ready", "adaptable"}:
                offer_card(card)
    elif (receipt.get("state") in {"complete", "completed", "success"}
          and receipt.get("matches_context", not selection_count)):
        behavior, label = "completed_action", "Recent result"
        card_id = str(receipt.get("card_id", ""))
        card = next((card for card in cards if card.id == card_id), None)
        result_payload = {"card_id": card_id, "result_id": str(receipt.get("result_id", ""))}
        if receipt.get("can_open_result") and result_payload["result_id"]:
            suggestions.append(ContextOffer("result:open", "Open result", "Review this result and continue with its output",
                                            "history/cat_all", "open_result", card_id, payload=result_payload))
        if receipt.get("can_view_camera"):
            suggestions.append(ContextOffer("result:view_camera", "View camera", "Inspect the frame saved by this camera",
                                            "media/camera", "view_result_camera", card_id, payload=result_payload))
        if receipt.get("can_locate"):
            suggestions.append(ContextOffer("result:locate", "Locate result", "Find the objects created by this action",
                                            "navigation/fit", "locate_result", card_id, payload=result_payload))
        if card is not None and receipt.get("can_repeat") and availability(card).state in READY_STATES:
            suggestions.append(ContextOffer("result:repeat", "Use card again", "Prepare another use with the current context",
                                            card.icon, "repeat_card", card_id, payload=result_payload))
        if card is not None and receipt.get("can_save") and card_id not in equipped:
            suggestions.append(ContextOffer("result:pin", "Add to my deck", "Keep this action in your equipped deck",
                                            card.icon, "pin_card", card_id, payload=result_payload))
    elif selection_count:
        behavior, label = "scene_selection", "Selected assets"
        candidates = tuple(card for card in cards if card.kind in {"local", "generation", "image_edit"}
                           and card.action_id != "add_camera")
        ranked = ranked_cards(candidates, {card.id: availability(card) for card in candidates},
                              equipped_card_ids=equipped_card_ids, facts=facts,
                              suppressed_ids=suppressed_ids, arrangement=arrangement)
        for card in ranked:
            offer_card(card)
    else:
        for card in sorted(cards, key=lambda card: card.id):
            if card.kind == "local" and getattr(card, "action_id", "") == "add_camera":
                offer_card(card)

    suggestions = [offer for offer in suggestions if offer.id not in suppressed_ids]
    offers = tuple(suggestions[:max(0, min(3, int(limit)))])
    # Include semantic inputs, not clock or draw geometry. A changed draft or
    # selection invalidates a previously armed offer even if its title matches.
    fingerprint = {
        "behavior": behavior, "prompt_key": prompt_key if prompt_focused else (),
        "selected_text": selected_text if prompt_focused else "", "prompt_text": prompt_text if prompt_focused else "",
        "text_read_only": bool(text_read_only),
        "prompt_label": prompt_label if prompt_focused else "", "can_undo": bool(can_undo_prompt),
        "selection_count": int(selection_count), "selection_kinds": selection_kinds,
        "target_revision": (facts or {}).get("revision", ""),
        "generation": {key: generation.get(key) for key in ("focused", "generation_type", "model_id", "can_save", "reason")},
        "receipt": {key: receipt.get(key) for key in ("card_id", "state", "result_id", "can_repeat", "can_locate", "can_save")},
        "offers": [{"id": item.id, "title": item.title, "description": item.description, "icon": item.icon,
                    "action": item.action, "card_id": item.card_id, "state": item.state, "reason": item.reason,
                    "payload": item.payload} for item in offers],
    }
    signature = hashlib.sha256(json.dumps(_plain(fingerprint), sort_keys=True, ensure_ascii=False,
                                         separators=(",", ":")).encode("utf-8")).hexdigest()
    return ContextSnapshot(label, offers, signature)
