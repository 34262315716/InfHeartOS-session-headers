"""Frozen asset/card dispatch shared by both directions of an asset gesture.

Registry entries last one draw frame. Source validation, snapshot retention and
task creation run on the workspace queue; hover only inspects plain metadata.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from .catalog import CatalogCard
from .definitions import REFINEMENT_CARDS, get_card, payload_compatibility_reason
from .spending import SpendingPolicy, ACCOUNT_CHANGED
from .image_edit_actions import image_edit_payload_reason
from .capabilities import Availability
from .recommendations import asset_scope, ranked_cards
from ..gui.asset_drag_payload import AssetDragPayload, asset_payload_key, iter_asset_payloads
from ..scene_actions.input_hints import capture_viewport
from ..core.source_locations import merge_source_locations
from ..local_references.targets import focus_card_issue, visual_reference_payload

if TYPE_CHECKING:
    from bpy.types import Scene
    from ..scene_actions.models import SelectionSnapshot
    from ..scene_actions.models import FrozenViewport


@dataclass(frozen=True)
class CardAssetTarget:
    key: str
    payload: AssetDragPayload
    pmin: tuple[float, float]
    pmax: tuple[float, float]
    label: str = ""
    reason: str = ""


@dataclass(frozen=True)
class AssetCardOffer:
    accepts: bool
    count: int
    label: str
    reason: str = ""


def _card_kind(item: AssetDragPayload) -> str:
    """What a card sees: a point cloud in the scene reaches it as a model would, through a capture of its view."""
    return "model" if item.media_kind == "splat" and item.scene_object else item.media_kind


def asset_card_offer(card: CatalogCard, payload: AssetDragPayload) -> AssetCardOffer:
    """Cheap full-batch preflight; never turn a group into unrelated casts."""
    items = tuple(iter_asset_payloads(payload))
    count = len(items)
    if card.kind == "image_edit":
        reason = image_edit_payload_reason(payload)
        return AssetCardOffer(not reason, count, "Release to extract the subject", reason)
    reason = ""
    definition = get_card(card.action_id or card.id) if card.kind == "generation" else None
    if definition is None:
        reason = "Use this card with its input or scene object"
    elif definition.id == "reference_fusion" and (fusion_reason := payload_compatibility_reason(payload, definition.id)):
        reason = fusion_reason
    elif not items or count > 256:
        reason = "At most 256 assets can be dragged together"
    elif any(item.media_kind == "group" or item.group_items for item in items):
        reason = "This card handles separate assets. Add the resource group to an object draft to combine it."
    elif any(_card_kind(item) not in definition.input_kinds for item in items):
        reason = "This card does not support every selected asset type"
    elif any(item.source == "reference_virtual" for item in items):
        reason = "Save the asset before using this action"
    elif (issue := next((issue for item in items
                        if (issue := focus_card_issue(item.local_reference, action_id=definition.id))), "")):
        reason = issue
    elif any(item.source == "scene_empty" or item.model_structure == "empty" for item in items):
        reason = "Empty objects have no image to capture"
    elif definition.id in REFINEMENT_CARDS and any(item.media_kind == "splat" for item in items):
        reason = "This card does not support every selected asset type"
    elif definition.id in REFINEMENT_CARDS and any(not item.scene_object for item in items):
        reason = "Place this model in the scene before refining its editable geometry"
    elif any(not (item.path or item.scene_object or
                  (item.source == "online_history" and item.asset_id and item.source_list_id)) for item in items):
        reason = "The source reference is unavailable"
    label = ("Fuse {count} references into one image" if definition and definition.id == "reference_fusion" else
             "Process each of {count} assets" if count > 1 else "Release to use this card")
    if count == 1 and items[0].media_kind == "video" and definition and definition.output_kind != "video":
        label = "Use the current video frame"
    elif count == 1 and _card_kind(items[0]) == "model" and definition and definition.output_kind == "image":
        label = "Use the model view as an image reference"
    return AssetCardOffer(not reason, count, label, reason)


class CardAssetTargets:
    def _init_asset_targets(self) -> None:
        self._asset_targets: dict[str, CardAssetTarget] = {}
        self._asset_card_pending: dict[int, SelectionSnapshot] = {}
        self._asset_card_serial = 0

    def begin_asset_targets_frame(self) -> None:
        self._asset_targets.clear()

    def asset_target_at(self, position: tuple[float, float]) -> CardAssetTarget | None:
        return next((target for target in reversed(tuple(self._asset_targets.values()))
                     if target.pmin[0] <= position[0] < target.pmax[0]
                     and target.pmin[1] <= position[1] < target.pmax[1]), None)

    def asset_card_offer(self, card: CatalogCard, payload: AssetDragPayload) -> AssetCardOffer:
        offer = asset_card_offer(card, payload)
        if card.kind == "image_edit" and offer.accepts:
            reason = self.image_edit_asset_reason(card, payload)
            return AssetCardOffer(not reason, offer.count, offer.label, reason)
        return offer

    def asset_drop_cards(self, payload: AssetDragPayload) -> tuple[CatalogCard, ...]:
        """Read metadata once per drag revision; only usable targets are drawn."""
        if self.library is None:
            return ()
        state = self.__dict__
        equipped = tuple(self.library.active_deck.card_ids)
        facts = state.get("_recommendation_scene_facts", {})
        memory = state.get("_recommendation_memory")
        hidden = (memory.hidden(asset_scope(payload, int(self.app.context.scene.session_uid)), self._clock())
                  if memory is not None else ())
        key = (self.library.revision, equipped, self.app.context.mode,
               state.get("_image_edit_service_cache", (0., ""))[1], facts.get("revision", ""), hidden)
        cached = state.get("_asset_drop_cache")
        if cached is not None and cached[0] is payload and cached[1] == key:
            return cached[2]
        cards = tuple(card for card in self.library.cards if card.kind in {"generation", "image_edit"})
        offers = {card.id: self.asset_card_offer(card, payload) for card in cards}
        compatibility = {card.id: Availability("ready" if offers[card.id].accepts
                         and self.app.context.mode == "OBJECT" else "blocked", offers[card.id].reason)
                         for card in cards}
        ranked = ranked_cards(cards, compatibility, equipped_card_ids=equipped,
                              facts=facts, suppressed_ids=hidden)[:5]
        self._asset_drop_offers = offers
        self._asset_drop_cache = (payload, key, ranked)
        return ranked

    def enqueue_asset_card(self, card: CatalogCard, payload: AssetDragPayload, *,
                           snapshot: SelectionSnapshot | None = None,
                           spending_policy: SpendingPolicy | None = None) -> bool:
        """Freeze the card, source and authorization before optional download."""
        if self._closed:
            return False
        if card.kind == "image_edit":
            return self.enqueue_image_edit_asset(card, payload, snapshot=snapshot, spending_policy=spending_policy)
        offer = asset_card_offer(card, payload)
        if not offer.accepts:
            self._report(card, offer.reason, "error")
            return False
        scene = self.app.context.scene
        viewport = capture_viewport(self.app.context)
        engine = self.app.action_cards.service
        policy = spending_policy or engine.capture_spending_policy()
        payload = deepcopy(payload)
        owner = self.app.scene_actions.service
        if snapshot is not None and asset_payload_key(snapshot.payload) != asset_payload_key(payload):
            raise ValueError("The dropped asset changed; drag it again")
        remote = any(item.source == "online_history" for item in iter_asset_payloads(payload))
        retained = (owner.adopt_snapshot(snapshot) if snapshot is not None else
                    None if remote else owner.capture(self.app.context, payload=payload))
        if retained is not None:
            payload = deepcopy(retained.payload)
        self._asset_card_serial += 1
        serial = self._asset_card_serial
        if retained is not None:
            self._asset_card_pending[serial] = retained
        queued = False

        def valid() -> bool:
            return (not self._closed and self.app.context.scene == scene
                    and engine.spending_account_key() == policy.account_key)

        def ready(resolved: AssetDragPayload) -> bool:
            nonlocal queued
            if queued:
                return False
            if not valid():
                self._release_asset_card(serial)
                return False
            queued = True
            self._queue.append(("asset_card_start", serial, card, deepcopy(resolved), scene, viewport, policy))
            self._redraw()
            return True

        try:
            # Remote history payloads cannot own a captured scene snapshot.
            # The controller freezes its account, source lookup and cancellation.
            accepted = self.app.asset_drag.resolve_for_drop(payload, ready, label=card.title, valid=valid) if remote else ready(payload)
            if not accepted:
                self._release_asset_card(serial)
            return bool(accepted)
        except Exception:
            self._release_asset_card(serial)
            raise

    def _release_asset_card(self, serial: int) -> None:
        retained = self._asset_card_pending.pop(serial, None)
        if retained is not None:
            self.app.scene_actions.service.release(retained)

    def _execute_context_asset_card(self, card: CatalogCard, snapshot: SelectionSnapshot,
                                    spending_policy: SpendingPolicy) -> None:
        """The already queued context choice uses the same execution boundary."""
        if card.kind == "image_edit":
            if not self.enqueue_image_edit_asset(card, snapshot.payload, snapshot=snapshot, spending_policy=spending_policy):
                raise ValueError("Subject extraction could not be queued")
            return
        self._asset_card_serial += 1
        serial = self._asset_card_serial
        retained = self.app.scene_actions.service.adopt_snapshot(snapshot)
        self._asset_card_pending[serial] = retained
        self._start_asset_card(serial, card, retained.payload, self.app.context.scene, retained.viewport, spending_policy)

    def _start_asset_card(self, serial: int, card: CatalogCard, payload: AssetDragPayload,
                          scene: Scene, viewport: FrozenViewport, policy: SpendingPolicy) -> None:
        owner = self.app.scene_actions.service
        snapshots: list[SelectionSnapshot] = []
        try:
            if self._closed or self.app.context.scene != scene:
                raise ValueError("The source scene changed; select the asset again")
            engine = self.app.action_cards.service
            if policy.account_key != engine.spending_account_key():
                raise ValueError(ACCOUNT_CHANGED)
            offer = asset_card_offer(card, payload)
            if not offer.accepts:
                raise ValueError(offer.reason)
            retained = self._asset_card_pending.get(serial)
            if retained is not None:
                owner.validate_snapshot_source(retained)
            items = tuple(iter_asset_payloads(payload))
            for item in items:
                if item.local_reference:
                    item = visual_reference_payload(item)
                if item.path and not item.scene_object and not item.path.startswith("//") and not Path(item.path).is_file():
                    raise ValueError("Asset source is unavailable")
                # Capture the entire batch before accepting any task, retaining
                # each video's exact frame and all existing source provenance.
                if retained is not None:
                    identities = {item.asset_id, *(identity for _name, identity in item.scene_objects)}
                    selected = replace(retained, payload=item,
                        sources=tuple(source for source in retained.sources if source.identity in identities),
                        source_locations=item.source_locations or retained.source_locations)
                    captured = owner.adopt_snapshot(selected)
                else:
                    current_view = owner.capture(self.app.context, payload=item)
                    try:
                        captured = owner.adopt_snapshot(replace(current_view, viewport=viewport))
                    finally:
                        owner.release(current_view)
                snapshots.append(captured)
                owner.validate_snapshot_source(captured)
                if captured.issue:
                    raise ValueError(captured.issue)
            inputs = tuple(snapshots)
            if (card.action_id or card.id) == "reference_fusion":
                # Fusion owns one full input batch and one charge. Validation
                # above checks every original. Reuse the normalized frozen
                # members so local crops and exact video frames cannot revert
                # to whole objects or be recaptured at the current selection.
                base = retained if retained is not None else snapshots[0]
                combined = owner.adopt_snapshot(replace(
                    base,
                    payload=replace(payload, items=tuple(item.payload for item in snapshots)),
                    sources=retained.sources if retained is not None else tuple(dict.fromkeys(
                        source for item in snapshots for source in item.sources)),
                    source_locations=merge_source_locations(*(item.source_locations for item in snapshots)),
                ))
                snapshots.append(combined)
                inputs = (combined,)
            tasks = engine.start_batch(inputs, card.action_id or card.id,
                                       card_override=card, spending_policy=policy)
            if not tasks:
                raise ValueError(engine.last_start_error or "This card could not be queued")
            for task in tasks:
                self.generation_started(task, card.id)
        finally:
            for captured in snapshots:
                owner.release(captured)
            self._release_asset_card(serial)

    def _process_asset_card_event(self, event: tuple) -> bool:
        if event[0] != "asset_card_start":
            return False
        self._start_asset_card(*event[1:])
        return True

    def _close_asset_targets(self) -> None:
        for serial in tuple(self._asset_card_pending):
            self._release_asset_card(serial)
        self._asset_targets.clear()
