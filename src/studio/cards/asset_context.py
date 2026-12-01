"""Frozen reverse asset drops into contextual cards, owned by the host timer.

Dropping only stages an input. Choosing an offer uses the existing independent
card task or appends the complete batch to the existing conversation draft.
It never replaces generation prompts, reference lists or existing attachments.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace

from .context import ContextOffer, ContextSnapshot
from .asset_roles import default_asset_roles, with_role
from .asset_targets import asset_card_offer
from .capabilities import Availability
from .recommendations import ranked_cards, asset_scope
from ..gui.asset_drag_payload import asset_payload_key, iter_asset_leaves


@dataclass(frozen=True)
class _AssetContext:
    serial: int
    owner: object
    snapshot: object
    scene: object
    roles: tuple = ()


class CardAssetContext:
    def _init_asset_context(self):
        self._asset_context = None
        self._asset_context_serial = 0
        self._asset_pending = {}
        self._asset_context_inflight = None
        self.asset_context_snapshot = None

    @property
    def has_context_asset(self):
        return self._asset_context is not None

    @property
    def asset_context_roles(self):
        current = self._asset_context
        return current.roles if current is not None else ()

    @property
    def asset_context_identity(self):
        current = self._asset_context
        return (current.serial, current.snapshot.id) if current is not None else None

    @property
    def asset_context_busy(self):
        current = self._asset_context
        return bool(current and self._asset_context_inflight == (current.serial, current.snapshot.id))

    def set_context_asset_role(self, key, role):
        current = self._asset_context
        if self._closed or current is None or self.asset_context_busy:
            return False
        with_role(current.roles, key, role)  # Validate without mutating draw state.
        self._queue.append(("asset_context_role", current.serial, key, role))
        self._redraw()
        return True

    def accept_context_asset(self, payload, snapshot=None):
        """Stage a drop without capture, rendering, exporting or task execution.

        Internal drags already own a frozen snapshot. Retain its resources now,
        before the drag controller releases them at frame end; this does not
        recapture Blender data. OS drops only copy their plain payload now and
        capture on TIMER, with the destination scene frozen at drop time.
        """
        if self._closed or payload is None or not tuple(iter_asset_leaves(payload)):
            return False
        owner = self.app.scene_actions.service
        retained = None
        try:
            if snapshot is not None:
                if asset_payload_key(snapshot.payload) != asset_payload_key(payload):
                    raise ValueError("The dropped asset changed; drag it again")
                retained = owner.adopt_snapshot(deepcopy(snapshot))
            payload = deepcopy(retained.payload if retained is not None else payload)
            self._asset_context_serial += 1
            serial = self._asset_context_serial
            self._asset_pending[serial] = (owner, retained, payload, self.app.context.scene)
            self._queue.append(("asset_context_accept", serial))
            self._redraw()
            return True
        except Exception:
            if retained is not None:
                owner.release(retained)
            raise

    def release_context_asset(self, *, immediate=False):
        """Discard staged input only; existing drafts and running tasks survive."""
        self._asset_context_serial += 1
        if immediate:
            self._clear_asset_context()
        else:
            self._queue.append(("asset_context_release", self._asset_context_serial))
            self._redraw()

    def _clear_asset_context(self):
        current, self._asset_context = self._asset_context, None
        self.asset_context_snapshot = None
        self._asset_context_inflight = None
        pending, self._asset_pending = self._asset_pending, {}
        try:
            if current is not None:
                current.owner.release(current.snapshot)
        finally:
            for owner, snapshot, _payload, _scene in pending.values():
                if snapshot is not None:
                    owner.release(snapshot)

    def asset_context_offers(self):
        """Read cached offers; no source validation or file work during drawing."""
        snapshot = self.asset_context_snapshot
        return snapshot.offers if snapshot is not None else ()

    def use_context_asset(self, card_id):
        # This transient legacy shortcut is still accepted by older callers;
        # stored scene actions and historical object drafts keep their decoder.
        if card_id == "tool:write_intent":
            card_id = "tool:send_genesis"
        current = self._asset_context
        if self._closed or current is None:
            return False
        offer = next((item for item in self.asset_context_offers() if item.card_id == card_id
                      and item.action == "use_context_asset"), None)
        if offer is None or offer.state == "blocked":
            return False
        card = self.library.get_card(card_id) if not card_id.startswith("tool:") else None
        if card is None and card_id != "tool:send_genesis":
            return False
        policy = self.app.action_cards.service.capture_spending_policy() if card is not None else None
        session_id = self.app.agent_panel._session_id if card is None else ""
        self._queue.append(("asset_context_use", current.serial, current.snapshot.id, card_id, card, policy, session_id))
        self._redraw()
        return True

    def _asset_source_reason(self, current):
        try:
            if self.app.context.scene != current.scene:
                return "The source scene changed; select the asset again"
        except (ReferenceError, RuntimeError):
            return "The source scene changed; select the asset again"
        return str(getattr(current.snapshot, "issue", "") or "")

    def _refresh_asset_context(self):
        """Called only by the workspace timer; returns whether input is staged."""
        current = self._asset_context
        if current is None:
            self.asset_context_snapshot = None
            return False
        payload = current.snapshot.payload
        leaves = tuple(iter_asset_leaves(payload))
        reason = self._asset_source_reason(current)
        if any(getattr(item, "source", "") == "reference_virtual" for item in leaves):
            reason = reason or "Save the asset before using this action"
        multiple = len(leaves) != 1 or bool(payload.items or payload.group_items)
        offers = []
        memory = getattr(self, "_recommendation_memory", None)
        scope = asset_scope(payload, current.snapshot.scene_identity)
        hidden = memory.hidden(scope, self._clock()) if memory is not None else ()
        if not reason:
            equipped = tuple(getattr(self.library.active_deck, "card_ids", ()))
            candidates = tuple(card for card in self.library.cards if card.kind in {"generation", "image_edit"})
            compatibility = {}
            for card in candidates:
                mode_reason = "Switch to Object Mode to use this card" if getattr(self.app.context, "mode", "OBJECT") != "OBJECT" else ""
                detail = (self.image_edit_asset_reason(card, payload) if card.kind == "image_edit"
                          else asset_card_offer(card, payload).reason)
                mode_reason = mode_reason or detail
                compatibility[card.id] = Availability("blocked" if mode_reason else "ready", mode_reason)
            ranked = ranked_cards(candidates, compatibility, equipped_card_ids=tuple(equipped), suppressed_ids=hidden,
                                  facts=self.__dict__.get("_recommendation_scene_facts", {}))
            for card in ranked[:2]:
                offers.append(ContextOffer("asset:use:" + card.id, card.title, card.description, card.icon,
                                           "use_context_asset", card.id))
        # Every complete batch has an explicit append-to-draft path. Never
        # pretend that a one-asset generation card can process a mixed batch.
        actions, panel = self.app.scene_actions, self.app.agent_panel
        draft_reason = reason
        if actions._closed:
            draft_reason = draft_reason or "InfHeartOS is unavailable"
        elif actions._running or actions.service.busy:
            draft_reason = draft_reason or "Wait for the current scene action to finish"
        elif panel._session_id and (panel.service.get_session(panel._session_id) is None
                                   or panel.service.is_waiting_for_user(panel._session_id)):
            draft_reason = draft_reason or "Agent Mode cannot accept these attachments right now"
        if self.asset_context_busy:
            draft_reason = draft_reason or "Preparing these assets for the conversation"
        explanation = "Append references and asset roles without replacing your conversation draft"
        if not draft_reason and "tool:send_genesis" not in hidden:
            offers.append(ContextOffer("asset:tool:send_genesis", "Add to conversation", explanation,
                                       "navigation/roles", "use_context_asset", "tool:send_genesis"))
        offers.append(ContextOffer("asset:release", "Clear staged assets", "Keep your drafts and running tasks",
                                   "common/chrome/close", "release_context_asset"))
        label = reason or ("Actions for the dropped assets" if multiple else "Actions for the dropped asset")
        self.asset_context_snapshot = ContextSnapshot(label, tuple(offers),
            "asset:" + str(current.serial) + ":" + str(current.snapshot.id) + ":" +
            repr((tuple((offer.id, offer.state, offer.reason) for offer in offers),
                  tuple((item.key, item.role) for item in current.roles))))
        return True

    def _use_asset_context(self, serial, snapshot_id, card_id, card, spending_policy=None, session_id=""):
        current = self._asset_context
        if (current is None or current.serial != serial or current.snapshot.id != snapshot_id
                or serial != self._asset_context_serial):
            raise ValueError("The staged assets changed; choose an action again")
        reason = self._asset_source_reason(current)
        if reason:
            raise ValueError(reason)
        current.owner.validate_snapshot_source(current.snapshot)
        # Rebuild availability on the execution boundary (draft busy state,
        # scene mode and source semantics may have changed since the click).
        self._refresh_asset_context()
        offer = next((item for item in self.asset_context_offers() if item.card_id == card_id), None)
        if offer is None or offer.state == "blocked":
            raise ValueError(offer.reason if offer is not None else "This card does not support the staged assets")
        if card_id == "tool:send_genesis":
            if self.app.agent_panel._session_id != session_id:
                raise ValueError("The Agent Mode attachment target changed")
            self._asset_context_inflight = (serial, snapshot_id)

            def completed(result):
                if not self._closed:
                    self._queue.append(("asset_context_finished", serial, snapshot_id,
                                        result.status == "success", str(result.message)))
                    self._redraw()

            try:
                accepted = self.app.scene_actions.start_dropped_snapshot(current.snapshot, "send_genesis",
                    agent_session_id=session_id or None, asset_roles=current.roles, on_done=completed)
            except Exception:
                self._asset_context_inflight = None
                raise
            if not accepted:
                self._asset_context_inflight = None
                raise ValueError("The conversation could not accept these assets; your input is kept")
            # bool means the async preparation was accepted, not completed.
            # Keep this owner and its role choices until the callback succeeds.
            self._refresh_asset_context()
            self._report(None, "Preparing these assets for the conversation", "running")
            self._redraw()
            return
        else:
            if card is None or card.kind not in {"generation", "image_edit"}:
                raise ValueError("This card does not support the staged assets")
            pending = getattr(self, "_recommendation_pending_scopes", None)
            if pending is not None:
                pending[card.id] = asset_scope(current.snapshot.payload, current.snapshot.scene_identity)
            self._execute_context_asset_card(card, current.snapshot, spending_policy)
        # Targets adopt independently before returning success. Releasing this
        # UI owner cannot cancel their work or remove their retained previews.
        self._asset_context = None
        self.asset_context_snapshot = None
        current.owner.release(current.snapshot)
        self._redraw()

    def _process_asset_event(self, event):
        kind = event[0]
        if kind == "asset_context_accept":
            serial = event[1]
            pending = self._asset_pending.pop(serial, None)
            if pending is None:
                return True
            owner, retained, payload, scene = pending
            try:
                if self._closed or serial != self._asset_context_serial:
                    return True
                if scene != self.app.context.scene:
                    raise ValueError("The source scene changed; select the asset again")
                if retained is None:
                    retained = owner.capture(self.app.context, payload=payload)
                owner.validate_snapshot_source(retained)
                previous = self._asset_context
                self._asset_context = _AssetContext(serial, owner, retained, scene, default_asset_roles(retained.payload))
                retained = None
                if previous is not None:
                    previous.owner.release(previous.snapshot)
                cancel = getattr(self, "cancel_pending", None)
                if cancel is not None:
                    cancel()
                self._refresh_asset_context()
            except Exception:
                # A failed replacement must not leave the previous visible
                # input permanently invalidated by the newer serial number.
                if serial == self._asset_context_serial and self._asset_context is not None:
                    self._asset_context_serial = self._asset_context.serial
                raise
            finally:
                if retained is not None:
                    owner.release(retained)
        elif kind == "asset_context_release":
            if event[1] == self._asset_context_serial:
                self._clear_asset_context()
        elif kind == "asset_context_use":
            self._use_asset_context(*event[1:])
        elif kind == "asset_context_role":
            _, serial, key, role = event
            current = self._asset_context
            if current is not None and current.serial == serial and not self.asset_context_busy:
                self._asset_context = replace(current, roles=with_role(current.roles, key, role))
                self._refresh_asset_context()
        elif kind == "asset_context_finished":
            _, serial, snapshot_id, success, message = event
            if self._asset_context_inflight != (serial, snapshot_id):
                return True
            self._asset_context_inflight = None
            current = self._asset_context
            if current is None or (current.serial, current.snapshot.id) != (serial, snapshot_id):
                return True
            if success:
                self._asset_context = None
                self.asset_context_snapshot = None
                current.owner.release(current.snapshot)
                self._report(None, "Assets added to the conversation", "complete")
            else:
                self._report(None, message or "The conversation could not accept these assets; your input is kept", "error")
                self._refresh_asset_context()
        else:
            return False
        self._redraw()
        return True
