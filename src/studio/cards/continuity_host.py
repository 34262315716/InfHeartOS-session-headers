"""Main-thread handoffs between card results, persistent drafts and existing tools."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

from ...i18n import _T
from .continuity import (CardResultStore, capture_text_source, result_text_edit, reusable_result_text,
                         origin_identity, prepare_reference_text, restore_reference_text, translation_target,
                         TRANSLATE_INSTRUCTIONS)
from .continuity import rebase_reference_source
from .continuity_actions import CardContinuityActions


class CardContinuity(CardContinuityActions):
    def _init_continuity(self):
        self.result_store = None
        self.results_ui = None
        self._result_tasks = set()
        self._result_activities = set()
        self._result_previews = {}
        self.reference_choices = None
        self._preset_result_id = ""
        self._result_origin_index = {}
        self._result_message_index = {}
        self._result_task_index = {}
        self._result_index_revision = -1
        self._result_ui_revision = 0
        self._inline_result_expanded = set()
        self._inline_result_rects = {}

    def _remember_completed_action(self, method, card, result):
        try:
            return getattr(self, method)(card, result)
        except Exception:
            from ...logger import logger
            logger.exception("Completed card action could not save its result history")
            self.app.push_error_message(_T("Action completed, but its result history could not be saved"))
            return None

    def _ensure_result_store(self):
        if self.result_store is None:
            config = getattr(getattr(self.app.agent_panel, "service", None), "config", None)
            self.result_store = CardResultStore(getattr(config, "data_dir", None))
            self._result_tasks = {item.task_id for item in self.result_store.snapshot() if item.task_id}
        return self.result_store

    @property
    def result_count(self):
        return len(self.result_store.records) if self.result_store is not None else 0

    def open_results(self, result_id=""):
        self._queue.append(("results_open", str(result_id)))
        self._redraw()

    def _ensure_results_ui(self):
        if self.results_ui is None:
            from ..component.card_results import CardResultsUI
            self.results_ui = CardResultsUI(self.app, self)
        return self.results_ui

    def notice_result_visible(self, record):
        """Queue one acknowledgement for the actual visible generation result."""
        task_id = getattr(record, "task_id", "")
        attempt = record.origin.get("activity_attempt")
        cards = getattr(self.app, "action_cards", None)
        if not task_id or attempt is None or cards is None or cards.activity_is_read(task_id):
            return
        event = ("result_read", task_id, attempt)
        if event not in self._queue:
            self._queue.append(event)

    def enqueue_result(self, action, result_id, **options):
        self._queue.append(("result_action", str(action), str(result_id), deepcopy(options)))
        self._redraw()

    @property
    def result_revision(self):
        return (self.result_store.revision if self.result_store is not None else 0) + self._result_ui_revision

    def origin_results(self, origin):
        return self._result_origin_index.get(origin_identity(origin), ())

    def message_results(self, session_id, message_id):
        return self._result_message_index.get((session_id, message_id), ())

    def task_results(self, task_id):
        return self._result_task_index.get(str(task_id), ())

    def _index_results(self):
        store = self._ensure_result_store()
        if self._result_index_revision == store.revision:
            return
        origins, messages, tasks = {}, {}, {}
        for record in store.snapshot():
            if record.task_id:
                tasks.setdefault(record.task_id, []).append(record)
            key = origin_identity(record.origin)
            if key:
                origins.setdefault(key, []).append(record)
            destinations = {(record.session_id, record.message_id)} if record.message_id else set()
            if record.origin.get("kind") == "conversation":
                destinations.add((record.origin.get("session_id", ""), record.origin.get("message_id", "")))
            for destination in destinations:
                if all(destination):
                    messages.setdefault(destination, []).append(record)
        self._result_origin_index = {key: tuple(values) for key, values in origins.items()}
        self._result_message_index = {key: tuple(values) for key, values in messages.items()}
        self._result_task_index = {key: tuple(values) for key, values in tasks.items()}
        self._result_index_revision = store.revision

    def enqueue_conversation_selection(self, action, source):
        self._queue.append(("conversation_selection", str(action), deepcopy(source)))
        self._redraw()

    def _conversation_selection_action(self, action, source):
        from types import SimpleNamespace
        origin = source["origin"]
        session = self.app.agent_panel.service.get_session(origin.get("session_id", ""))
        if session is None or not any(getattr(message, "message_id", "") == origin.get("message_id")
                                     for message in session.transcript.messages):
            raise ValueError("The original conversation message is unavailable")
        text, span = source["text"], tuple(source["selection"])
        target = SimpleNamespace(read=lambda: text, selection=lambda: text[span[0]:span[1]],
            selection_range=lambda: span, origin=origin, token_spans=lambda: source.get("token_spans", ()))
        captured = capture_text_source(target)
        if action == "save_prompt":
            if any(span[0] < item["end"] and span[1] > item["start"] for item in origin.get("references", ())):
                raise ValueError("Choose text without resource mentions for a prompt card")
            self._queue.append(("save_prompt", text[span[0]:span[1]]))
        elif action in {"rewrite", "translate"}:
            from .context import ContextOffer
            self._prepare_text_result(ContextOffer("prepare:" + action,
                "Rewrite selected text" if action == "rewrite" else "Translate selected text", "", "",
                "prepare_" + action), target, source=captured)

    def _prepare_text_result(self, offer, target, *, source=None, content=None, upstream_id=""):
        """Rewrite or translate the selection now, in a text-only conversation of its own.

        The user stays where they are: no draft, no Send, no separate charge
        confirmation (it is billed like any message they send). The result
        replaces the selection when it returns and the input has not changed
        meanwhile (``_apply_text_result``); otherwise "Return to original
        input" stays available. The conversation is kept and opens from the
        result's More menu.
        """
        origin, source, selection = source or capture_text_source(target)
        origin = deepcopy(origin)
        if origin.get("kind") == "conversation":
            original = self.app.agent_panel.service.get_session(origin.get("session_id", ""))
            if original is None or not any(getattr(message, "message_id", "") == origin.get("message_id")
                    for message in original.transcript.messages):
                raise ValueError("The original conversation message is unavailable")
        input_text, references = prepare_reference_text(origin, source, selection)
        if references:
            origin["reference_contract"] = references
        attachments = ()
        if references and all(item.get("item") for item in references):
            from .conversation_sources import prepare_conversation_draft
            _unused, attachments = prepare_conversation_draft(origin, input_text, model_placeholders=True)
        rewrite = offer.action == "prepare_rewrite"
        if content is not None and references:
            for item in references:
                content = content.replace(item.get("raw_token") or item["label"], item["placeholder"], 1)
        body = content if content is not None else input_text
        if rewrite:
            instruction = _T("Rewrite the following text while preserving its meaning:")
        else:
            from ..agent.roles import active_locale
            language = translation_target(source[selection[0]:selection[1]] if selection else body, active_locale())
            instruction = _T(TRANSLATE_INSTRUCTIONS[language])
        text = instruction + "\n" + _T("Return only the resulting text, without explanations or quotation marks.")
        if references:
            text += "\n" + _T("Keep every resource placeholder exactly once and unchanged.")
        text += "\n\n" + body
        panel = self.app.agent_panel
        old_session = panel.service.get_session(panel._session_id)
        created = panel.service.create_session()
        if old_session is not None:
            created.model_key = getattr(old_session, "model_key", "")
        # Text in, text out: no plan, team or demo carried from new-chat settings, and no tools.
        created.interaction_mode, created.team_mode, created.demo_mode = "agent", False, False
        from ..refinement.tool_scope import bind_text_session
        bind_text_session(created)
        record = self._ensure_result_store().create(offer.id, offer.title, origin=origin,
            source_text=source, selection=selection, session_id=created.id, upstream_id=upstream_id,
            action="rewrite" if rewrite else "translate", status="queued")
        session_store = getattr(panel.service, "store", None)
        if session_store is not None:
            session_store.save(created)
        reason = panel.send_card_text_request(created.id, text, card_action_id=record.id,
                                              attachments=tuple(attachments))
        if reason:
            record.status, record.error = "error", reason
            self.result_store.save(record)
            self._report(None, reason, "error")
            return record
        record.status = "running"
        self.result_store.save(record)
        self._report(None, "Rewriting the selected text" if rewrite else "Translating the selected text", "running")
        return record

    def _apply_text_result(self, record):
        """A returned rewrite or translation replaces its selection in the live input, undoably.

        Only when the input is the one on screen and still holds the text the action
        started from; otherwise the result waits for "Return to original input".
        """
        if (not record.action or record.status != "complete" or not record.text or not record.references_valid
                or record.origin.get("kind") not in {"genesis", "generation"} or record.applied_after is not None):
            return False
        if not self._origin_is_live(record.origin):
            return False
        try:
            current = self._read_origin(record.origin)
            if current != record.source_text:
                return False
            updated = result_text_edit(record, current, "replace", expected=current)
            self._write_origin(record.origin, updated, expected=current, activate=False)
        except (ValueError, KeyError, AttributeError, ReferenceError):
            return False
        record.applied_before, record.applied_after = current, updated
        start = record.selection[0]
        record.applied_selection = (start, start + len(reusable_result_text(record)))
        self.result_store.save(record)
        return True

    def _origin_is_live(self, origin):
        """The origin input is the one on screen: its chat, or its panel and model."""
        if origin.get("kind") == "genesis":
            return self.app.agent_panel._session_id == origin.get("session_id")
        if origin.get("kind") == "generation":
            client = self.app.client
            return (self.app.active_panel == origin.get("panel") and client is not None
                    and client.current_model_name == origin.get("model_name"))
        return False

    def _origin_model(self, origin):
        from ..core.generation_state import model_identity
        registry = self.app.client._model_registry
        try:
            config = registry.get_model(origin["model_name"])
        except (ValueError, KeyError, AttributeError) as error:
            raise ValueError("The original generation model is unavailable") from error
        if model_identity(config) != origin.get("model_identity"):
            raise ValueError("The original generation model is unavailable")
        return config

    def _read_origin(self, origin):
        if origin.get("kind") == "genesis":
            panel = self.app.agent_panel
            session_id = origin.get("session_id", "")
            if panel.service.get_session(session_id) is None:
                raise ValueError("The original conversation is unavailable; choose another destination")
            return str(panel._input_text if panel._session_id == session_id else panel._input_drafts.get(session_id, ""))
        if origin.get("kind") == "generation":
            config = self._origin_model(origin)
            client = self.app.client
            if client.current_model_name == config.model_name:
                value = client.get_value(origin.get("field", "prompt"))
                if value is None:
                    raise ValueError("The original input field is unavailable")
                return str(value)
            from ..core.generation_state import decode_params
            store = self.app.generation_state_store
            saved = store.model_state(origin["generation_type"], origin["model_identity"])
            if not saved:
                raise ValueError("The original generation draft is unavailable")
            field = origin.get("field", "prompt")
            params = decode_params(saved.get("params", {}))
            if field not in params and field != "prompt":
                raise ValueError("The original input field is unavailable")
            return str(params.get(field, saved.get("prompt", "")) or "")
        raise ValueError("This result has no original input; choose a destination")

    def _write_origin(self, origin, text, *, expected, activate=True):
        """Write ``text`` into the origin input; ``activate`` first brings it on screen.

        Without ``activate`` the origin must already be the live input.
        """
        if self._read_origin(origin) != expected:
            raise ValueError("The draft changed again; review the latest text")
        from ..panels.types import AIStudioPanelType
        if not activate and not self._origin_is_live(origin):
            raise ValueError("The original input is not open")
        if origin.get("kind") == "genesis":
            panel = self.app.agent_panel
            if activate:
                panel._switch_session(origin["session_id"])
                self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
            panel._set_card_prompt_text(origin["session_id"], text, len(text))
        else:
            self._origin_model(origin)
            if activate:
                self.app.select_active_panel(AIStudioPanelType(origin["panel"]))
                self.app.select_active_client(origin["model_name"], inherit=False)
            if self._read_origin(origin) != expected:
                raise ValueError("The draft changed again; review the latest text")
            self.app.client.set_value(origin.get("field", "prompt"), text)
            self.app.ensure_client_descriptors()
            wrapper = self.app.client_wrapper
            descriptor = wrapper.widgets_by_name.get(wrapper.model_name, {}).get(origin.get("field", "prompt"))
            overlay = getattr(descriptor, "_overlay", None)
            if overlay is not None:
                overlay._finish_programmatic_input_edit(len(text))

    def result_preview(self, result_id):
        return self._result_previews.get(result_id, (None, ""))

    def _refresh_result_preview(self, record):
        try:
            if record.origin.get("kind") == "conversation" and not record.applied_origin:
                self._result_previews[record.id] = (None, "")
            else:
                self._result_previews[record.id] = (self._read_origin(record.applied_origin or record.origin), "")
        except (ValueError, KeyError, AttributeError, ReferenceError) as error:
            self._result_previews[record.id] = (None, str(error))

    def _payload_for_result(self, record):
        from ..gui.asset_drag_payload import AssetDragPayload, bundle_asset_payloads
        items = []
        for value in record.assets:
            payload = AssetDragPayload.from_bytes(json.dumps(value))
            if payload is None:
                raise ValueError("A result asset is no longer available")
            if payload.path and not payload.scene_object and not Path(payload.path).is_file():
                raise ValueError("A result asset is no longer available")
            items.append(payload)
        if not items:
            raise ValueError("This result has no reusable assets")
        return bundle_asset_payloads(items)

    def _send_result_reference(self, record, destination, *, field="", expected_model=""):
        from ..panels.types import AIStudioPanelType
        from ..gui.reference_drop_targets import drop_reference_asset, reference_drop_allowed
        from ..gui.asset_drag_payload import iter_asset_payloads
        destinations = {"image": AIStudioPanelType.IMAGE_GENERATION, "video": AIStudioPanelType.VIDEO_GENERATION,
                        "model": AIStudioPanelType.MODEL_GENERATION}
        payload = self._payload_for_result(record)
        if destination == "genesis":
            panel = self.app.agent_panel
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
            if not panel._drop_attachment_assets(panel._session_id, payload):
                raise ValueError("This result cannot be added to the Agent Mode draft")
            return
        if destination not in destinations:
            raise ValueError("Choose a result destination")
        self.app.select_active_panel(destinations[destination])
        self.app.ensure_client_descriptors()
        from ..core.generation_state import model_identity
        identity = model_identity(self.app.client.model_config)
        if expected_model and identity != expected_model:
            raise ValueError("The reference model changed; choose the destination again")
        wrapper = self.app.client_wrapper
        descriptors = tuple(wrapper.widgets_by_name.get(wrapper.model_name, {}).values())
        candidates = [item for item in descriptors if hasattr(getattr(item, "value", None), "snapshot_state")
                      and all(reference_drop_allowed(item, leaf) for leaf in iter_asset_payloads(payload))]
        if field:
            candidates = [item for item in candidates if item.widget_name == field]
        if not candidates:
            raise ValueError("This panel has no compatible reference area")
        if len(candidates) > 1:
            self.reference_choices = (record.id, destination, identity,
                tuple((item.widget_name, getattr(item, "label", None) or item.widget_name) for item in candidates))
            self._report(None, "Choose a reference area for this result", "complete")
            return
        self.reference_choices = None
        client, model_name = self.app.client, self.app.client.current_model_name
        accepted = drop_reference_asset(self.app, candidates[0], payload,
            valid=lambda: self.app.client is client and client.current_model_name == model_name
                and model_identity(client.model_config) == identity
                and self.app.active_panel == destinations[destination]
                and self.app.client_wrapper is wrapper)
        if accepted is False:
            raise ValueError("This reference area does not accept the result")

    def _run_result_action(self, action, record, options):
        store = self._ensure_result_store()
        if not record.references_valid and action in {"replace", "append", "replace_all", "new_draft",
                                                      "save_prompt", "send_text", "rewrite", "translate"}:
            raise ValueError("The result changed a resource reference; revise it before applying")
        if action in {"replace", "append", "replace_all"}:
            current = self._read_origin(record.origin)
            updated = result_text_edit(record, current, action, expected=options.get("expected"))
            self._write_origin(record.origin, updated, expected=current)
            record.applied_before, record.applied_after = current, updated
            start = (len(updated) - len(record.text.strip()) if action == "append" else
                     0 if action == "replace_all" else record.selection[0])
            record.applied_selection = (start, start + len(record.text.strip()))
            store.save(record)
            self._report(None, "Result returned to its original input", "complete")
        elif action == "undo":
            if record.applied_after is None or record.applied_before is None:
                raise ValueError("There is no result application to undo")
            self._write_origin(record.applied_origin or record.origin, record.applied_before, expected=record.applied_after)
            record.applied_before = record.applied_after = None
            record.applied_selection = ()
            record.applied_origin = {}
            store.save(record)
            # A rewrite or translation went in by itself; its undo brings the original text back.
            self._report(None, "Original text restored" if record.action else "Result application undone", "complete")
        elif action == "save_prompt":
            self._queue.append(("save_prompt", reusable_result_text(record)))
        elif action == "new_draft":
            panel = self.app.agent_panel
            if record.origin.get("reference_contract"):
                from .conversation_sources import prepare_conversation_draft
                text, attachments = prepare_conversation_draft(record.origin, record.text)
                created_id = panel.open_scene_draft(text, attachments)
            else:
                text = reusable_result_text(record)
                panel.start_creation(text)
                created_id = panel._session_id
            record.applied_origin = {"kind": "genesis", "session_id": created_id, "field": "prompt"}
            record.applied_before, record.applied_after = "", text
            record.applied_selection = (0, len(text))
            store.save(record)
            from ..panels.types import AIStudioPanelType
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
        elif action == "send_text":
            from .catalog import CatalogCard
            card = CatalogCard("result:" + record.id, record.title, "", "prompt", text=reusable_result_text(record))
            prepared = self.prepare_intent(card.id, card=card)
            self._await_input(prepared, "Choose where to fill this prompt")
            self.choose_destination(options.get("destination", "genesis"))
        elif action == "review_image_edit":
            handle = record.origin.get("image_edit_handle")
            if not handle:
                raise ValueError("This result has no image document")
            self.review_image_edit(handle)
        elif action == "continue":
            if record.origin.get("image_edit_handle"):
                self.leave_image_edit_for_result()
            if record.assets:
                self.accept_context_asset(self._payload_for_result(record))
                context_ui = getattr(self.app.action_cards, "_context_ui", None)
                if context_ui:
                    context_ui.tab, context_ui.collapsed = "context", False
            elif record.text:
                self._run_result_action("new_draft", record, options)
            else:
                raise ValueError("This result has no reusable content")
            if self.results_ui:
                self.results_ui.close()
        elif action in {"rewrite", "translate"}:
            from .context import ContextOffer
            offer = ContextOffer("prepare:" + action, "Rewrite selected text" if action == "rewrite"
                                 else "Translate selected text", "", "", "prepare_" + action)
            source = record.source_text
            selection = record.selection
            origin = deepcopy(record.origin)
            if not origin and record.text and record.session_id and record.message_id:
                origin = {"kind": "conversation", "session_id": record.session_id,
                          "message_id": record.message_id, "role": "assistant"}
                source, selection = record.text, (0, len(record.text))
            # A chained text action still returns to the user's original work.
            if (record.origin.get("kind") != "conversation" and record.applied_after is not None
                    and self._read_origin(record.origin) == record.applied_after):
                source = record.applied_after
                selection = record.applied_selection
                origin = rebase_reference_source(origin, source, selection)
            if not origin or not selection:
                raise ValueError("Choose an input before continuing this text result")
            self._prepare_text_result(offer, None, source=(origin, source, selection),
                                      content=record.text if record.origin.get("reference_contract") else reusable_result_text(record), upstream_id=record.id)
            if self.results_ui:
                self.results_ui.close()
        elif action == "place":
            from .results import place_result
            place_result(self.app, self._payload_for_result(record),
                lambda ok, error: self._report(None, error or "Result placed in the scene", "complete" if ok else "error"),
                alive=lambda: not self._closed)
        elif action == "send_reference":
            self._send_result_reference(record, options.get("destination", ""),
                field=options.get("field", ""), expected_model=options.get("expected_model", ""))
        elif action == "stop":
            if record.status not in {"prepared", "queued", "running"}:
                raise ValueError("This task is no longer running")
            self.app.agent_panel.service.stop(record.session_id)
            record.status, record.error = "cancelled", ""
            store.save(record)
        elif action == "open_session":
            if self.app.agent_panel.service.get_session(record.session_id) is None:
                raise ValueError("The task conversation is no longer available")
            self.app.agent_panel._switch_session(record.session_id)
            from ..panels.types import AIStudioPanelType
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
        elif action == "card_details":
            self.open_card_details(record.card_id)
        elif action == "locate_objects":
            self._local_result_action(record)
        elif action in {"apply_configuration", "undo_configuration", "save_configuration"}:
            self._configuration_action(action, record)
            self._report(None, "Configuration result updated", "complete")
        else:
            raise ValueError("Unknown result action")
        if record.origin.get("kind") in {"generation", "genesis", "conversation"}:
            self._refresh_result_preview(record)
        self._index_results()

    def _process_continuity_event(self, event):
        if event[0] == "result_read":
            cards = getattr(self.app, "action_cards", None)
            if cards is not None:
                cards.acknowledge_activity(event[1], attempt=event[2])
            return True

        if event[0] == "conversation_selection":
            self._conversation_selection_action(event[1], event[2])
            return True
        if event[0] == "results_open":
            self._ensure_result_store()
            ui = self._ensure_results_ui()
            ui.open(event[1])
            if self.ui:
                self.ui.close()
            return True
        if event[0] == "offer_details":
            self._ensure_results_ui().show_offer(event[1])
            return True
        if event[0] == "result_action":
            record = self._ensure_result_store().records.get(event[2])
            if record is None:
                raise ValueError("The action result is no longer available")
            self._run_result_action(event[1], record, event[3])
            return True
        return False

    def _poll_continuity(self):
        store = self._ensure_result_store()
        service = self.app.agent_panel.service
        snapshot = getattr(service, "card_results_snapshot", None) or getattr(service, "activity_results_snapshot", None)
        for result in snapshot() if snapshot else ():
            identifier = getattr(result, "card_action_id", "")
            record = store.records.get(identifier)
            key = (identifier, result.revision)
            if record is None or key in self._result_activities:
                continue
            self._result_activities.add(key)
            if record.action and record.status == "cancelled":
                # Stopped from the row under the prompt: a reply that still arrives is dropped.
                continue
            record.run_id = result.run_id
            record.message_id = getattr(result, "message_id", "")
            record.status = ("complete" if result.status == "completed"
                             else "cancelled" if result.status == "cancelled" and record.action else "error")
            record.text = getattr(result, "output_text", "")
            record.error = result.message if record.status == "error" else ""
            record.references_valid = True
            if record.text:
                try:
                    record.text = restore_reference_text(record.origin, record.text)
                except ValueError as error:
                    record.status, record.error = "error", str(error)
                    record.references_valid = False
            from ..gui.asset_drag_payload import AssetDragPayload
            from ..agent.messages import classify_reference_attachment
            record.assets = []
            for asset in getattr(result, "output_assets", ()):
                kind = asset.get("media_kind") or classify_reference_attachment(asset["path"])
                if kind not in {"image", "video", "audio", "model"}:
                    continue
                payload = AssetDragPayload(kind, asset["path"], label=asset.get("label", ""), source="card_result",
                    preview_path=asset.get("preview_path", ""), source_locations=asset.get("source_locations", []),
                    asset_id=asset.get("source_asset_id", "") or asset.get("attachment_id", ""),
                    video_frame=asset.get("video_frame", -1), video_time=asset.get("video_time", -1.),
                    model_structure=asset.get("model_structure", ""), task_id=asset.get("task_id", ""))
                record.assets.append(json.loads(payload.to_bytes()))
            if record.assets:
                record.kind = "assets"
            store.save(record)
            if record.action:
                # Rewrite and Translate land in their input; the row under it offers Undo.
                if self._apply_text_result(record):
                    self._report(None, "Selected text replaced", "complete")
                elif record.status == "complete":
                    self._report(None, "Result ready; return it to the original input", "complete")
                elif record.status == "error":
                    self._report(None, record.error or "AI task could not be completed", "error")
            elif not record.origin.get("hero_task"):
                self._report(None, "Card result is ready; return it or continue processing", record.status)
        for record in store.snapshot():
            if record.status in {"complete", "error"} and record.text:
                self._refresh_result_preview(record)
            if record.status in {"prepared", "queued"} and record.session_id:
                session = service.get_session(record.session_id)
                if session is not None and getattr(session, "_card_action_run_id", "") == record.id:
                    record.status = "running"
                    store.save(record)
        tasks = getattr(getattr(getattr(self.app, "action_cards", None), "service", None), "tasks", ())
        for task in tasks:
            if task.phase not in {"ready", "preview", "error", "cancelled", "uncertain"} or not task.results:
                continue
            assets = [json.loads(payload.to_bytes()) for payload in task.results]
            status = "complete" if task.phase in {"ready", "preview"} else "error"
            error = str(getattr(task, "error", "") or getattr(task, "message", "")) if status == "error" else ""
            existing = next((item for item in store.snapshot() if item.task_id == task.id), None)
            if existing:
                keys = {(value.get("media_kind"), value.get("path"), value.get("asset_id")) for value in existing.assets}
                added = [value for value in assets if (value.get("media_kind"), value.get("path"), value.get("asset_id")) not in keys]
                attempt = getattr(task, "activity_attempt", 1)
                if not added and (existing.status, existing.error) == (status, error) and existing.origin.get("activity_attempt") == attempt:
                    continue
                existing.assets.extend(added)
                existing.status, existing.error = status, error
                existing.origin["activity_attempt"] = attempt
                store.save(existing)
            else:
                store.create(getattr(task, "card_id", ""), getattr(task, "target_label", "Card result"),
                             kind="assets", status=status, error=error, assets=assets, task_id=task.id,
                             origin={"activity_attempt": getattr(task, "activity_attempt", 1)})
            self._result_tasks.add(task.id)
            self._redraw()
        if self.results_ui and self.results_ui.visible:
            record = store.records.get(self.results_ui.selected_id)
            if record:
                self._refresh_result_preview(record)
        self._index_results()

    def _draw_continuity(self):
        if self.results_ui is not None:
            self.results_ui.draw()

    def _continuity_hit_test(self, position):
        rect = getattr(self.results_ui, "window_rect", None)
        return bool(rect and rect[0] <= position[0] < rect[0] + rect[2]
                    and rect[1] <= position[1] < rect[1] + rect[3])

    def _close_continuity(self):
        if self.results_ui:
            self.results_ui.close()
