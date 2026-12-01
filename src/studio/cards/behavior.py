"""Behavior-to-capability routing shared by the hand, library and editors.

Context is sampled on the host timer. Draw code consumes immutable offers and
queues explicit actions; observing behavior never submits a task or saves data.
"""
from __future__ import annotations

from copy import deepcopy
import time
from typing import TYPE_CHECKING

from ...i18n import _T
from .recommendations import (ARRANGEMENT_ACTIONS, RecommendationMemory, READY_STATES,
                              ranked_cards, recommendation_family, scope_key, asset_scope)
from .capabilities import Availability
from ..gui.asset_drag_payload import iter_asset_leaves

if TYPE_CHECKING:
    from .catalog import CatalogCard
    from ..gui.asset_drag_payload import AssetDragPayload
    from .workspace import CardReceipt


def panel_kind(value):
    value = str(getattr(value, "value", value)).lower()
    return {"image_generation": "image", "video_generation": "video", "model_generation": "model",
            "image": "image", "video": "video", "model": "model", "ai_agent": "genesis"}.get(value, "")


class CardBehavior:
    def _init_behavior(self):
        self.pending_action = None
        self.pending_reason = ""
        self.pending_asset_payload = None
        self._destination_wait = None
        self._last_focus_at = -100.
        self.context_snapshot = None
        self._context_binding = None
        self._preset_undo = None
        self._local_result = None
        self.capabilities = {}
        self._capabilities_revision = None
        self._recommendation_memory = RecommendationMemory()
        self._recommendation_scope = ""
        self._recommendation_result_scope = ""
        self._recommendation_result_receipt = None
        self._recommendation_pending_scopes = {}
        self._recommendation_arrangement = "arrange_grid"
        self._recommendation_scene_facts = {}
        self._recommendation_task_states = {}
        self._recommendation_task_result = None
        self._recommendation_started_wall = time.time()

    def _scene_recommendation_context(self) -> tuple[str, dict]:
        """Read bounded real geometry on TIMER, never classify from names."""
        context = self.app.context
        objects = tuple(context.selected_objects)
        panel = self.app.agent_panel
        session = panel.service.get_session(panel._session_id) if panel._session_id else None
        goal = str(session.companion_squad.get("goal") or session.task_name or session.title) if session else ""
        stage = str(session.stage_id) if session else ""
        rows, positions, floors = [], [], []
        unit_scale = bool(objects)
        for obj in objects:
            scale = tuple(float(value) for value in obj.scale)
            unit_scale = unit_scale and all(abs(value - 1.) < 1e-5 for value in scale)
            matrix = obj.matrix_world
            transform = tuple(tuple(round(float(value), 6) for value in row) for row in matrix) if matrix is not None else ()
            if transform:
                positions.append(transform[0][3])
            bounds = obj.bound_box
            if transform and bounds and obj.type == "MESH":
                floors.append(min(sum(transform[2][index] * corner[index] for index in range(3))
                                  + transform[2][3] for corner in bounds))
            data = obj.data
            rows.append((int(obj.session_uid), scale, transform, int(data.session_uid) if data is not None else 0))
        scope = scope_key((int(context.scene.session_uid), str(context.mode), tuple(sorted(rows)), goal, stage))
        facts = {"unit_scale": unit_scale,
                 "aligned_x": len(positions) == len(objects) and len(positions) > 1
                              and max(positions) - min(positions) < 1e-5,
                 "grounded": len(floors) == len(objects) and bool(floors)
                             and all(abs(value) < 1e-5 for value in floors),
                 "revision": scope, "goal": goal, "stage": stage}
        return scope, facts

    def asset_recommendation_scope(self, payload: AssetDragPayload, scene_identity: int = 0) -> str:
        return asset_scope(payload, scene_identity or int(self.app.context.scene.session_uid))

    def _asset_card_availability(self, card: CatalogCard, payload: AssetDragPayload,
                                 selection_matches: bool) -> Availability:
        """Whether a scene, generation or image-edit card can take ``payload`` now."""
        if card.kind == "local":
            return (self.card_availability(card.id) if selection_matches else
                    Availability("blocked", "The source objects changed; select them again"))
        reason = (self.image_edit_asset_reason(card, payload) if card.kind == "image_edit"
                  else self.asset_card_offer(card, payload).reason)
        return Availability("blocked" if reason else "ready", reason)

    def asset_card_choices(self, payload: AssetDragPayload, *,
                           selected: bool) -> tuple[tuple[CatalogCard, Availability], ...]:
        """Every scene, generation and image-edit card with its availability for ``payload``, in library order.

        Unlike ``recommendation_cards`` nothing is ranked, limited or hidden, so
        Master Move's list of all moves stays put. ``selected`` says whether
        the payload is the current selection, which scene cards act on.
        """
        if self.library is None:
            return ()
        return tuple((card, self._asset_card_availability(card, payload, selected)) for card in self.library.cards
                     if card.kind in {"local", "generation", "image_edit"} and card.action_id != "add_camera")

    def recommendation_cards(self, cards: tuple[CatalogCard, ...], *, payload: AssetDragPayload | None = None,
                             snapshot=None, include_unready: bool = False) -> tuple[CatalogCard, ...]:
        """Shared candidates for the context tray and frozen object menu."""
        if payload is not None:
            scene_id = snapshot.scene_identity if snapshot is not None else 0
            scope = self.asset_recommendation_scope(payload, scene_id)
            names = {item.scene_object for item in iter_asset_leaves(payload) if item.scene_object}
            selection_matches = bool(names) and names == {obj.name for obj in self.app.context.selected_objects}
            scene_scope, facts = self._scene_recommendation_context()
            compatibility = {card.id: self._asset_card_availability(card, payload, selection_matches) for card in cards}
            hidden = (*self._recommendation_memory.hidden(scope, self._clock()),
                      *(self._recommendation_memory.hidden(scene_scope, self._clock()) if selection_matches else ()))
        else:
            scope, facts = self._scene_recommendation_context()
            compatibility = {card.id: self.card_availability(card.id) for card in cards}
            hidden = self._recommendation_memory.hidden(scope, self._clock())
        return ranked_cards(cards, compatibility, equipped_card_ids=self.library.active_deck.card_ids,
                            facts=facts, suppressed_ids=() if include_unready else hidden,
                            arrangement=self._recommendation_arrangement, include_unready=include_unready)

    def observe_recommendation_result(self, card: CatalogCard | None, receipt: CardReceipt) -> None:
        """Only actual completed executions create cooldowns, never clicks."""
        if card is None or (card.kind not in {"local", "generation", "image_edit"}
                            and card.id not in self._recommendation_pending_scopes):
            return
        if receipt.state == "running" and receipt.task_id:
            scope = self._scene_recommendation_context()[0]
            self._recommendation_task_states[receipt.task_id] = ("running", scope,
                self._recommendation_pending_scopes.pop(card.id, ""))
            return
        if receipt.state != "complete":
            if receipt.state == "error":
                self._recommendation_pending_scopes.pop(card.id, None)
            return
        # Reports about saving/pinning a card are library edits, not executions.
        if receipt.message in {"Added to your deck", "Prompt card saved to your library"}:
            return
        scope, facts = self._scene_recommendation_context()
        pending = self._recommendation_pending_scopes.pop(card.id, "")
        if receipt.task_id in self._recommendation_task_states:
            _phase, task_scene_scope, task_scope = self._recommendation_task_states.pop(receipt.task_id)
            if task_scope:
                self._recommendation_memory.suppress(task_scope, card.id, self._clock())
            if scope == task_scene_scope:
                self._recommendation_result_scope = scope
                self._recommendation_result_receipt = receipt
                self._recommendation_memory.suppress(scope, card.id, self._clock())
        local_matches = (card.kind == "local" and self._local_result is not None
                         and self._local_result[0] == int(self.app.context.scene.session_uid)
                         and set(self._local_result[1]) == {int(obj.session_uid) for obj in self.app.context.selected_objects})
        if local_matches:
            self._recommendation_memory.suppress(scope, card.id, self._clock())
            self._recommendation_result_scope = scope
            self._recommendation_result_receipt = receipt
        elif pending and pending == self._recommendation_scope:
            self._recommendation_result_scope = scope
            self._recommendation_result_receipt = receipt
        if pending:
            self._recommendation_memory.suppress(pending, card.id, self._clock())
        self._recommendation_scene_facts = facts

    def _poll_recommendation_tasks(self) -> None:
        """Successful generation outcomes, including hero casts, share cooldowns."""
        service = getattr(getattr(self.app, "action_cards", None), "service", None)
        tasks = getattr(service, "tasks", ())
        scene_scope, facts = self._scene_recommendation_context()
        self._recommendation_scene_facts = facts
        names = {obj.name for obj in self.app.context.selected_objects}
        for task in tasks:
            source = task.source_snapshot
            scope = self.asset_recommendation_scope(source.payload, source.scene_identity)
            source_names = {item.scene_object for item in iter_asset_leaves(source.payload) if item.scene_object}
            previous = self._recommendation_task_states.get(task.id)
            terminal = task.phase in {"ready", "preview", "error", "cancelled", "uncertain"}
            bound_scene = (previous[1] if previous else scene_scope if names and names == source_names else "")
            transitioned = (previous is not None and previous[0] not in {"ready", "preview", "error", "cancelled", "uncertain"})
            new_completion = previous is None and task.created_at >= self._recommendation_started_wall
            if terminal and (transitioned or new_completion):
                if task.phase in {"ready", "preview"} and task.results:
                    self._recommendation_memory.suppress(scope, task.card_id, self._clock())
                    if bound_scene and scene_scope == bound_scene:
                        self._recommendation_memory.suppress(scene_scope, task.card_id, self._clock())
                        store = self.result_store
                        record = next((item for item in store.records.values() if item.task_id == task.id
                                       and item.status == "complete"), None) if store is not None else None
                        if record is not None:
                            self._recommendation_task_result = dict(state="complete", card_id=task.card_id,
                                result_id=record.id, can_open_result=True, can_repeat=False, can_save=True,
                                scope=bound_scene, matches_context=True, created_at=self._clock())
            self._recommendation_task_states[task.id] = (task.phase, bound_scene, scope)
        # Tasks are bounded by the service; don't retain removed task identities.
        if len(self._recommendation_task_states) > 256:
            self._recommendation_task_states = dict(tuple(self._recommendation_task_states.items())[-128:])

    def dismiss_context_offers(self) -> None:
        if self.context_snapshot is None:
            return
        for offer in self.context_snapshot.offers:
            self._recommendation_memory.suppress(self._recommendation_scope,
                offer.card_id if offer.action in {"use_card", "use_context_asset"} else offer.id, self._clock(), dismissed=True)
        if self.context_snapshot.label == "Recent result":
            self._recommendation_result_scope = ""
            self._recommendation_task_result = None
        self._refresh_behavior(force=True)
        self._redraw()

    def cycle_recommendation_family(self, offer_id: str) -> None:
        offer = next((item for item in self.context_snapshot.offers if item.id == offer_id), None)
        if offer is None or recommendation_family(offer.card_id) != "arrangement":
            return
        action = offer.card_id.removeprefix("local:")
        self._recommendation_arrangement = ARRANGEMENT_ACTIONS[(ARRANGEMENT_ACTIONS.index(action) + 1) % 3]
        self._refresh_behavior(force=True)
        self._redraw()

    def prepare_intent(self, card_id, *, card=None):
        return self.prepare_use(card_id, card=card, allow_missing=True)

    def card_availability(self, card_id):
        from .capabilities import Availability, normalize_availability
        card = self.library.get_card(card_id) if self.library else None
        if card is None:
            return Availability("blocked", "This card is no longer available", "Unavailable")
        if card.kind == "workflow":
            return Availability("needs_input", "Review the steps and enter a goal before starting", "Prepare workflow")
        if card.kind == "prompt":
            target = self.current_prompt_target()
            if target is None or ((card.source == "command" or str(getattr(card, "base_card_id", "")).startswith("command:")) and target.key[0] != "genesis"):
                return Availability("needs_input", "Choose where to fill this prompt", "Choose input")
            return Availability("ready", "", "Fill draft")
        if card.kind == "preset":
            from .presets import preset_compatibility_reason
            reason = preset_compatibility_reason(getattr(self.app, "client", None), card)
            hidden = bool(getattr(self.app, "scene_mode", False)) or panel_kind(getattr(self.app, "active_panel", "")) not in {"image", "video", "model"}
            return Availability("needs_input" if reason or hidden else "ready", reason or ("Open saved model" if hidden else ""), "Apply settings")
        reason = self.reason(card_id)
        if reason:
            state = normalize_availability(reason).state
            return Availability(state, reason, "Choose target" if state == "needs_input" else "Unavailable")
        return Availability("ready", "", "Generate" if card.kind == "generation" else
                            "AI task" if card.kind == "agent" else "Execute")

    def _await_input(self, prepared, reason):
        self.pending_action, self.pending_reason = prepared, reason
        self.pending_asset_payload = None
        self._destination_wait = None
        self._redraw()
        return True

    def await_asset_card(self, card: CatalogCard, payload: AssetDragPayload, reason: str) -> bool:
        prepared = self.prepare_use(card.id, card=card, objects=(), allow_missing=True)
        if prepared is None:
            return False
        self._await_input(prepared, reason)
        self.pending_asset_payload = deepcopy(payload)
        return True

    def cancel_pending(self):
        self.pending_action = None
        self.pending_reason = ""
        self.pending_asset_payload = None
        self._destination_wait = None
        self._redraw()

    def request_use(self, card_id, *, prepared=None, capture_now=False, input_hints=None):
        prepared = prepared or self.prepare_intent(card_id)
        if prepared is None:
            return False
        reason = self._prepared_source_reason(prepared)
        if reason:
            self._report(prepared.card, reason, "error")
            return False
        card = prepared.card
        if card.kind == "workflow" and self.app.agent_panel.__dict__.get("hero_tasks") is not None:
            return self.request_task_drop(prepared, {})
        if card.kind == "prompt" and prepared.target is None:
            return self._await_input(prepared, "Choose where to fill this prompt")
        if card.kind == "local" and prepared.request is None:
            from .local_actions import compatibility_reason
            return self._await_input(prepared, compatibility_reason(self.app.context, card.action_id,
                                                                   targets=prepared.objects))
        if card.kind == "image_edit" and prepared.request is None:
            return self._await_input(prepared, self.image_edit_reason(card, prepared.objects))
        if card.kind == "generation":
            from .definitions import compatibility_reason
            reason = compatibility_reason(prepared.objects, card.action_id, scene=prepared.scene)
            if reason:
                return self._await_input(prepared, reason)
            if not capture_now:
                # ImGui callers only queue. Native release and TIMER callers
                # may capture media/provenance through the existing service.
                from ..scene_actions.input_hints import capture_input_hints
                try:
                    hints = capture_input_hints(self.app.context, prepared.objects)
                except (ValueError, RuntimeError, ReferenceError, AttributeError) as error:
                    self._report(card, str(error), "error")
                    return False
                self._queue.append(("behavior_request", prepared, hints))
                self.cancel_pending()
                return True
            # Capture at explicit click/release; the next timer must not use a
            # later video frame or a changed view for this generation request.
            owner = self.app.scene_actions.service
            try:
                options = {"input_hints": input_hints} if input_hints is not None else {}
                snapshot = owner.capture(self.app.context, objects=prepared.objects, **options)
            except (ValueError, RuntimeError, ReferenceError) as error:
                self._report(card, str(error), "error")
                return False
            self._queue.append(("behavior_generation", snapshot, card.action_id, prepared.scene, card,
                                prepared.spending_policy))
            self.cancel_pending()
            return True
        if card.kind == "preset":
            from .presets import capture_preset
            reason = self.card_availability(card.id).reason
            if reason:
                return self._await_input(prepared, reason)
            # Freeze owner/model before queuing; validation repeats on apply.
            client = self.app.client
            self._queue.append(("behavior_preset", prepared, client, client.current_model_name, capture_preset(client)))
            self.cancel_pending()
            return True
        accepted = self.enqueue_prepared(prepared)
        if accepted:
            self.cancel_pending()
        return accepted

    def choose_destination(self, kind):
        if self.pending_action is None:
            return False
        binding = {"session_id": self.app.agent_panel._session_id, "text": self.app.agent_panel._input_text}
        if kind == "selection":
            binding["prepared"] = self.prepare_intent(self.pending_action.card.id, card=self.pending_action.card)
            if binding["prepared"] is not None and self.pending_action.card.kind == "generation":
                from ..scene_actions.input_hints import capture_input_hints
                try:
                    binding["input_hints"] = capture_input_hints(self.app.context, binding["prepared"].objects)
                except (ValueError, RuntimeError, ReferenceError, AttributeError) as error:
                    self._report(self.pending_action.card, str(error), "error")
                    return False
        self._queue.append(("behavior_destination", self.pending_action, kind, binding))
        self._redraw()
        return True

    def drop_destination(self, prepared, kind):
        if prepared is None or prepared.card.kind != "prompt":
            return False
        self._await_input(prepared, "Choose where to fill this prompt")
        return self.choose_destination(kind)

    def drop_panel(self, prepared, kind):
        if prepared is None:
            return False
        if prepared.card.kind == "prompt":
            return self.drop_destination(prepared, kind)
        if prepared.card.kind == "preset":
            if panel_kind(prepared.card.preset.get("generation_type", "")) != kind:
                return False
            self._await_input(prepared, "Open saved model")
            return self.choose_destination("preset")
        if prepared.card.kind == "agent" and kind == "genesis":
            from ..panels.types import AIStudioPanelType
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
            return self.request_use(prepared.card.id, prepared=prepared)
        return False

    def _start_destination(self, prepared, kind, binding=None):
        if self.pending_action is not prepared:
            return  # Cancel/replaced intents must not revive through the queue.
        reason = self._prepared_source_reason(prepared)
        if reason:
            self.cancel_pending()
            raise ValueError(reason)
        if kind == "asset_retry":
            payload = self.pending_asset_payload
            if payload is not None and self.enqueue_asset_card(prepared.card, payload, spending_policy=prepared.spending_policy):
                self.cancel_pending()
            return
        if kind == "selection":
            if prepared.card.kind not in {"local", "generation", "image_edit"}:
                return
            current = binding.get("prepared") if binding else self.prepare_intent(prepared.card.id, card=prepared.card)
            if current is not None:
                self.request_use(current.card.id, prepared=current, capture_now=True,
                                 input_hints=binding.get("input_hints") if binding else None)
            return
        if kind == "preset":
            from ..panels.types import AIStudioPanelType
            data = prepared.card.preset
            value = str(data["generation_type"]).lower()
            kind = panel_kind(value)
            target = {"image": AIStudioPanelType.IMAGE_GENERATION, "video": AIStudioPanelType.VIDEO_GENERATION,
                      "model": AIStudioPanelType.MODEL_GENERATION}.get(kind)
            if target is None:
                raise ValueError("The saved model is unavailable")
            registry = getattr(getattr(self.app, "client", None), "_model_registry", None)
            if registry is not None:
                try:
                    model = registry.get_model(data["model_name"])
                    category = str(getattr(model.category, "value", model.category))
                    identity = category + ":" + str(getattr(model, "catalog_key", "") or model.model_id)
                    if identity != data["model_identity"]:
                        raise ValueError("The saved model is unavailable")
                except (KeyError, AttributeError, ValueError) as error:
                    raise ValueError("The saved model is unavailable") from error
            self.app.select_active_panel(target)
            self.app.select_active_client(data["model_name"], inherit=False)
            # Opening a model prepares the destination. Application still
            # validates the complete current schema before changing any value.
            self.request_use(prepared.card.id, prepared=prepared)
            return
        if prepared.card.kind != "prompt" or kind not in {"genesis", "image", "video", "model"}:
            return
        if (prepared.card.source == "command" or str(getattr(prepared.card, "base_card_id", "")).startswith("command:")) and kind != "genesis":
            raise ValueError("This command belongs in the Agent Mode input")
        from ..panels.types import AIStudioPanelType
        panel = self.app.agent_panel
        if panel._session_id != prepared.request["session_id"] or (binding is not None and (
                panel._session_id != binding["session_id"] or (kind == "genesis" and panel._input_text != binding["text"]))):
            raise ValueError("The prompt target changed; choose the input again")
        destinations = {"genesis": AIStudioPanelType.AI_AGENT, "image": AIStudioPanelType.IMAGE_GENERATION,
                        "video": AIStudioPanelType.VIDEO_GENERATION, "model": AIStudioPanelType.MODEL_GENERATION}
        self.app.select_active_panel(destinations[kind])
        if kind == "genesis":
            # This destination was explicitly chosen; preserve the existing
            # composer and insert the frozen card without sending anything.
            self._insert_prompt(prepared.card, None, None)
            self._report(prepared.card, "Inserted into draft", "complete", target=_T("Agent Mode draft"))
            self.cancel_pending()
            return
        self.pending_reason = "Opening the input; choose a model if needed"
        self._destination_wait = (prepared, kind, self._clock(), panel._session_id)

    def _poll_destination(self):
        pending = self._destination_wait
        if pending is None:
            return
        prepared, kind, started, session_id = pending
        if (self.pending_action is not prepared or self._prepared_source_reason(prepared)
                or self.app.agent_panel._session_id != session_id
                or panel_kind(getattr(self.app, "active_panel", "")) != kind):
            self.cancel_pending()
            return
        if self._clock() - started > 8.:
            self._destination_wait = None
            self.pending_reason = "Choose a model with a prompt input, then select the destination again"
            return
        target = next((item for item in self._prompt_targets.values() if item.key[0] == "generation"
                       and item.seen_at >= started and self._clock() - item.seen_at < .6 and item.valid()), None)
        if target is not None:
            ready = self.prepare_drop(prepared, prompt_target=target)
            self._destination_wait = None
            self.enqueue_prepared(ready)
            self.cancel_pending()

    def _refresh_behavior(self, *, force=False):
        from .context import build_context_snapshot
        from .definitions import object_media_kind
        self._poll_recommendation_tasks()
        if self._refresh_asset_context():
            snapshot = self.asset_context_snapshot
            current = self._asset_context
            self._recommendation_scope = self.asset_recommendation_scope(current.snapshot.payload,
                                                                         current.snapshot.scene_identity)
            if self.context_snapshot is None or self.context_snapshot.signature != snapshot.signature:
                self._redraw()
            self.context_snapshot = snapshot
            self._context_binding = None
            return
        cards_ui = getattr(self.app, "action_cards", None)
        context_ui = getattr(cards_ui, "context_ui", None) or getattr(cards_ui, "_context_ui", None)
        if not force and (bool(getattr(context_ui, "interacting", False)) or bool(getattr(cards_ui, "owns_pointer", False))
                or getattr(cards_ui, "_hovered", "")):
            return
        target = self.current_text_target()
        text = target.read() if target else ""
        selected = target.selection() if target else ""
        mentions = bool(selected and ("[[attachment:" in selected or "[[asset:" in selected
                       or any(text[a:b] and text[a:b] in selected for a, b in target.token_spans())))
        context = self.app.context
        objects = tuple(context.selected_objects)
        scene_scope, facts = self._scene_recommendation_context()
        self._recommendation_scene_facts = facts
        generation = None
        client = getattr(self.app, "client", None)
        kind = panel_kind(getattr(self.app, "active_panel", ""))
        if kind in {"image", "video", "model"} and client is not None and not getattr(self.app, "scene_mode", False):
            from .presets import capture_preset
            try:
                preset = capture_preset(client)
                generation = dict(focused=True, generation_type=kind, model_id=client.current_model_name,
                                  can_save=True, label="Generation settings")
            except ValueError:
                preset = None
            else:
                generation["preset"] = preset
        receipt = None
        if self._recommendation_result_scope and scene_scope != self._recommendation_result_scope:
            self._recommendation_result_scope = ""
        if self.receipt and self.receipt.state == "complete" and self._clock() - self.receipt.created_at < 60.:
            record = self.result_store.records.get(self.receipt.target) if self.result_store is not None else None
            receipt = dict(card_id=self.receipt.card_id, state="complete", title=self.receipt.title,
                           target=self.receipt.target, can_repeat=not bool(record and record.assets),
                           can_locate=self.can_locate_receipt, can_save=True,
                           can_view_camera=self.can_view_result_camera,
                           can_open_result=bool(record and record.status == "complete"),
                           result_id=record.id if record is not None else "",
                           matches_context=(self.receipt is self._recommendation_result_receipt
                                            and scene_scope == self._recommendation_result_scope))
        task_result = self._recommendation_task_result
        if task_result is not None:
            if task_result["scope"] != scene_scope or self._clock() - task_result["created_at"] >= 60.:
                self._recommendation_task_result = None
            elif receipt is None or not receipt["matches_context"]:
                receipt = dict(task_result)
        self._recommendation_scope = (scope_key((scene_scope, tuple(target.key), text, selected)) if target else
                                      scope_key((scene_scope, generation)) if generation else scene_scope)
        available = {card.id: self.card_availability(card.id) for card in self.library.cards}
        if self._capabilities_revision != self.library.revision:
            from .capabilities import build_capability_registry
            self.capabilities = build_capability_registry(self.library.cards)
            self._capabilities_revision = self.library.revision
        snapshot = build_context_snapshot(self.library.cards,
            prompt_focused=target is not None, prompt_key=target.key if target else (),
            prompt_label=target.label if target else "", selected_text=selected,
            text_read_only=bool(target and target.read_only),
            selected_text_has_mentions=mentions, prompt_text=text,
            can_undo_prompt=bool(target and self.can_undo_prompt(target.key)), generation=generation,
            selection_count=len(objects), selection_kinds=tuple(object_media_kind(obj) for obj in objects),
            receipt=receipt, compatibility=available, equipped_card_ids=self.library.active_deck.card_ids,
            facts=facts, suppressed_ids=self._recommendation_memory.hidden(self._recommendation_scope, self._clock()),
            arrangement=self._recommendation_arrangement)
        if self.context_snapshot is None or self.context_snapshot.signature != snapshot.signature:
            self._redraw()
        self.context_snapshot = snapshot
        self._context_binding = dict(target=target, text=text, selected=selected, scene=context.scene,
                                     client=client, generation=generation, objects=objects, receipt=self.receipt)

    def activate_offer(self, offer_id):
        snapshot = self.context_snapshot
        offer = next((item for item in snapshot.offers if item.id == offer_id), None) if snapshot else None
        if offer is None or offer.state == "blocked":
            return False
        if offer.action == "use_context_asset":
            return self.use_context_asset(offer.card_id)
        if offer.action == "release_context_asset":
            self.release_context_asset()
            return True
        if self._context_binding is None:
            return False
        binding = dict(self._context_binding)
        if offer.action in {"prepare_rewrite", "prepare_translate"}:
            from .continuity import capture_text_source
            try:
                binding["continuity_source"] = capture_text_source(binding["target"])
            except (ValueError, AttributeError) as error:
                self._report(None, str(error), "error")
                return False
            binding["session_id"] = self.app.agent_panel._session_id
            binding["genesis_text"] = self.app.agent_panel._input_text
        if offer.action in {"use_card", "repeat_card"}:
            self._recommendation_pending_scopes[offer.card_id] = self._recommendation_scope
            binding["prepared"] = self.prepare_use(offer.card_id, objects=binding["objects"],
                prompt_target=binding["target"], allow_missing=True)
            prepared = binding["prepared"]
            if prepared is not None and prepared.card.kind == "generation":
                from ..scene_actions.input_hints import capture_input_hints
                try:
                    binding["input_hints"] = capture_input_hints(self.app.context, prepared.objects)
                except (ValueError, RuntimeError, ReferenceError, AttributeError) as error:
                    self._report(prepared.card, str(error), "error")
                    return False
        self._queue.append(("behavior_offer", offer, binding))
        self._redraw()
        return True

    def _activate_offer(self, offer, binding):
        if self.app.context.scene != binding["scene"]:
            raise ValueError("The source scene changed; select the asset again")
        target = binding["target"]
        if target is not None and (not target.valid() or target.read() != binding["text"]):
            raise ValueError("The draft changed; use the prompt card again")
        action = offer.action
        if action in {"repeat_card", "pin_card", "locate_result", "view_result_camera"} and binding.get("receipt") is not self.receipt:
            raise ValueError("The action result is no longer available")
        if action == "save_prompt_selection":
            text = binding["selected"] or binding["text"]
            if not text.strip():
                raise ValueError("Select some prompt text first")
            self._queue.append(("save_prompt", text))
        elif action == "undo_prompt" and target:
            self.enqueue_undo_prompt(target.key)
        elif action in {"prepare_rewrite", "prepare_translate"}:
            # The run has its own conversation; the composer and the viewed chat stay as they are.
            if not binding["selected"]:
                raise ValueError("Select some prompt text first")
            self._prepare_text_result(offer, target, source=binding["continuity_source"])
        elif action == "save_preset":
            data = binding["generation"]
            client = binding["client"]
            if not data or client is not getattr(self.app, "client", None):
                raise ValueError("The generation settings changed; try again")
            from .presets import capture_preset
            if capture_preset(client) != data["preset"]:
                raise ValueError("The generation settings changed; try again")
            self.ui.open_preset_editor(data["preset"], title=_T("Settings") + " · " + client.current_model_name)
        elif action in {"use_card", "repeat_card"}:
            prepared = binding.get("prepared")
            if prepared:
                self.request_use(offer.card_id, prepared=prepared, capture_now=True, input_hints=binding.get("input_hints"))
        elif action == "pin_card":
            self.pin_card(offer.card_id)
        elif action == "locate_result":
            self._locate_result()
        elif action == "view_result_camera":
            self._view_result_camera()
        elif action == "open_result":
            result_id = str(offer.payload.get("result_id", ""))
            if self.result_store is None or result_id not in self.result_store.records:
                raise ValueError("The action result is no longer available")
            self.open_results(result_id)

    def pin_card(self, card_id):
        deck = self.library.active_deck
        if deck.readonly:
            deck = self.library.duplicate_deck(deck.id, _T("My deck"))
            self.library.equip_deck(deck.id)
        if card_id not in deck.card_ids:
            self.library.add_card(deck.id, card_id)
        self._report(self.library.get_card(card_id), "Added to your deck", "complete")

    @property
    def can_locate_receipt(self):
        if not self._local_result or not self.receipt or self.receipt.state != "complete":
            return False
        scene_uid, identities = self._local_result
        return (self.receipt.card_id.startswith("local:")
                and int(getattr(self.app.context.scene, "session_uid", -1)) == scene_uid)

    @property
    def can_view_result_camera(self) -> bool:
        if not self.can_locate_receipt or self.receipt.card_id != "local:add_camera":
            return False
        identities = self._local_result[1]
        return any(obj.session_uid in identities and obj.type == "CAMERA"
                   for obj in self.app.context.view_layer.objects)

    def _view_result_camera(self) -> None:
        if not self.can_view_result_camera:
            raise ValueError("The action result is no longer available")
        context = self.app.context
        space = context.space_data
        if space.type != "VIEW_3D" or space.region_3d is None:
            raise ValueError("Activate a 3D viewport before using this card")
        camera = next(obj for obj in context.view_layer.objects
                      if obj.session_uid in self._local_result[1] and obj.type == "CAMERA")
        space.use_local_camera = True
        space.camera = camera
        space.region_3d.view_perspective = "CAMERA"

    def enqueue_receipt_action(self, action):
        self._queue.append(("behavior_receipt", action, self.receipt))

    @property
    def can_undo_receipt(self):
        if not self.receipt or self.receipt.state != "complete" or not self._preset_undo:
            return False
        client, record, card_id = self._preset_undo
        from .presets import preset_undo_available
        return (self.receipt.card_id == card_id and client is getattr(self.app, "client", None)
                and preset_undo_available(client, record))

    def _locate_result(self):
        if not self.can_locate_receipt:
            raise ValueError("The action result is no longer available")
        context = self.app.context
        identities = self._local_result[1]
        objects = tuple(obj for obj in context.view_layer.objects if obj.session_uid in identities)
        if not objects:
            raise ValueError("The action result is no longer available")
        for obj in context.selected_objects:
            obj.select_set(False)
        for obj in objects:
            obj.select_set(True)
        context.view_layer.objects.active = objects[0]
        self.app.scene_focus.request_focus()

    def _process_behavior_event(self, event):
        kind = event[0]
        if kind == "behavior_offer":
            self._activate_offer(*event[1:])
        elif kind == "behavior_request":
            self.request_use(event[1].card.id, prepared=event[1], capture_now=True, input_hints=event[2])
        elif kind == "behavior_destination":
            self._start_destination(*event[1:])
        elif kind == "behavior_generation":
            if self.app.context.scene != event[3]:
                self.app.scene_actions.service.release(event[1])
                raise ValueError("The source scene changed; select the asset again")
            self.app.action_cards._start_snapshot(*event[1:3], card_override=event[4],
                                                  spending_policy=event[5] if len(event) > 5 else None)
        elif kind == "behavior_preset":
            prepared, client, model, baseline = event[1:]
            from .presets import capture_preset
            if (client is not self.app.client or client.current_model_name != model
                    or capture_preset(client) != baseline):
                raise ValueError("The generation settings changed; try again")
            self._use(prepared.card, prepared.scene, prepared.objects, None, None, None)
        elif kind == "behavior_receipt":
            if event[2] is self.receipt and event[1] == "locate":
                self._locate_result()
            elif event[2] is self.receipt and event[1] == "undo":
                if not self.can_undo_receipt:
                    raise ValueError("Generation settings changed; configuration undo is no longer available")
                from .presets import undo_preset
                client, record, card_id = self._preset_undo
                result = self._ensure_result_store().records.get(getattr(self, "_preset_result_id", ""))
                if result is not None:
                    self._configuration_action("undo_configuration", result)
                else:
                    undo_preset(client, record)
                self._preset_undo = None
                self._report(self.library.get_card(card_id), "Generation settings restored", "complete")
        else:
            return False
        return True

    def _poll_behavior(self):
        if self.pending_action is not None and self._prepared_source_reason(self.pending_action):
            self.cancel_pending()
        self._poll_destination()
        self._refresh_behavior()
