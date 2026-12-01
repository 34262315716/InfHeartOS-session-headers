"""Host-owned card library and dispatch boundary, polled on Blender's thread.

The library never owns a second generation or Agent runtime. UI mutations are
queued; reusable definitions, frozen uses and actual tasks remain distinct.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Hashable
from copy import deepcopy
from dataclasses import dataclass, replace
from types import MappingProxyType
import time
from typing import TYPE_CHECKING

from ...i18n import _T
from ...logger import logger
from .prompt_inputs import PromptTarget, insert_fragment, undo_insertion
from .behavior import CardBehavior
from .asset_context import CardAssetContext
from .asset_targets import CardAssetTargets, CardAssetTarget
from ..gui.asset_drag_payload import AssetDragPayload
from .continuity_host import CardContinuity
from .agent_spending import CardAgentSpending
from .task_bridge import CardTaskBridge
from .image_edit_actions import CardImageEditActions

if TYPE_CHECKING:
    from .text_menu import TextMenuSnapshot


@dataclass(frozen=True)
class CardReceipt:
    card_id: str
    title: str
    target: str
    message: str
    state: str
    created_at: float
    task_id: str = ""


@dataclass(frozen=True)
class PreparedCardUse:
    """A gesture's source is frozen at press; an explicit drop binds its target."""
    card: object
    scene: object
    objects: tuple
    active: object
    target: object = None
    cursor: object = None
    request: object = None
    spending_policy: object = None


def _clipboard_text() -> str:
    """Blender's text clipboard; empty when it holds no text (an image, files)."""
    try:
        import bpy
        return str(bpy.context.window_manager.clipboard or "")
    except (AttributeError, ImportError, RuntimeError):
        return ""


def _set_clipboard_text(value: str) -> None:
    try:
        import bpy
        bpy.context.window_manager.clipboard = value
    except (AttributeError, ImportError, RuntimeError):
        logger.exception("Cannot write the clipboard")

class CardWorkspace(CardBehavior, CardAssetContext, CardAssetTargets, CardContinuity, CardAgentSpending, CardTaskBridge, CardImageEditActions):
    def __init__(self, app, *, library=None, clock=None):
        self.app = app
        self.library = library
        self._clock = clock or time.monotonic
        self._queue = deque()
        self._closed = False
        self._next_poll = 0.
        self._registry_signature = None
        self._reasons = {}
        self._prompt_targets = {}
        self._last_prompt_key = None
        self._last_insertion = None
        self._library_prompt_target = None
        self.receipt = None
        self.ui = None
        self._init_behavior()
        self._init_asset_context()
        self._init_asset_targets()
        self._init_continuity()
        self._init_agent_spending()
        self._init_task_bridge()
        self._init_image_edit_actions()

    @property
    def initialized(self):
        return self.library is not None

    def register_asset_target(self, key: str, payload: AssetDragPayload,
                              pmin: tuple[float, float], pmax: tuple[float, float], *,
                              label: str = "", reason: str = "") -> None:
        """Register only visible, hoverable portions of actual asset tiles."""
        if self._closed:
            return
        geometry = self.app.action_cards.asset_target_geometry(pmin, pmax)
        if geometry is not None:
            self._asset_targets[key] = CardAssetTarget(key, payload, *geometry, label, reason)

    def _initialize(self):
        from .library import CardLibrary
        from ..agent.roles import active_locale
        service = self.app.agent_panel.service
        if self.library is None:
            self.library = CardLibrary(data_dir=service.config.data_dir,
                                       command_sets=service.role_system.command_sets(),
                                       workflows=service.role_system.workflows(), locale=active_locale())
            # Preserve existing equipped commands on first use. The migration
            # adds a personal deck; the old role and its slots remain intact.
            if not self.library.path.exists() and not self.library.read_only:
                slots = tuple(service.config.role_bar_slots())
                ids = tuple(dict.fromkeys("command:" + item for item in slots if item))
                if ids:
                    deck = self.library.create_deck(_T("My command deck"), ids)
                    self.library.equip_deck(deck.id)
        if self.ui is None:
            from ..component.card_library import CardLibraryUI
            self.ui = CardLibraryUI(self.app, self)
        self._registry_signature = (service.role_system.profile_revision(), active_locale())

    def open_library(self):
        if self.results_ui is not None:
            self.results_ui.close()
        if not getattr(self.ui, "visible", False):
            self._library_prompt_target = self.current_prompt_target()
        if self.ui is not None:
            self.ui.visible = True
        else:
            self._queue.append(("open",))
        self._redraw()

    def enqueue_library(self, method, *args, **kwargs):
        allowed = {"create_deck", "rename_deck", "duplicate_deck", "delete_deck", "equip_deck",
                   "add_card", "remove_card", "move_card", "create_prompt", "update_prompt", "delete_prompt",
                   "create_preset", "delete_preset", "refresh", "create_variant", "update_card", "delete_card"}
        if method not in allowed:
            raise ValueError("Unknown card library action")
        self._queue.append(("library", method, args, kwargs))
        self._redraw()

    def toggle_library(self):
        if getattr(self.ui, "visible", False):
            self.ui.close()
            self._redraw()
        else:
            self.open_library()

    def open_card_details(self, card_id):
        self._queue.append(("card_details", str(card_id)))
        self._redraw()

    def open_workflow_library(self) -> None:
        """Open the shared catalog filtered to reusable multi-step cards."""
        self._queue.append(("workflow_library",))
        self._redraw()

    def open_offer_details(self, offer_id):
        offer = next((item for item in getattr(self.context_snapshot, "offers", ()) if item.id == offer_id), None)
        if offer is not None:
            self._queue.append(("offer_details", offer))
            self._redraw()

    def enqueue_use(self, card_id, *, objects=None, prompt_target=None, card_snapshot=None):
        prepared = self.prepare_use(card_id, objects=objects, prompt_target=prompt_target, card=card_snapshot, allow_missing=True)
        return self.request_use(card_id, prepared=prepared) if prepared is not None else False

    def prepare_use(self, card_id, *, objects=None, prompt_target=None, card=None, allow_missing=False):
        """Freeze a click/press without executing, writing or starting a task."""
        if self._closed or self.library is None:
            return None
        card = card if card is not None else self.library.get_card(card_id)
        if card is None:
            self._report(None, "This card is no longer available", "error")
            return None
        context = self.app.context
        selected = tuple(context.selected_objects) if objects is None else tuple(objects)
        pinned = self._library_prompt_target if getattr(self.ui, "visible", False) else None
        if card.kind == "prompt" and prompt_target is None and pinned is not None and not pinned.valid():
            self._report(card, "The prompt target changed; choose the input again", "error")
            return None
        target = prompt_target or ((pinned or self.current_prompt_target()) if card.kind == "prompt" else None)
        if card.kind == "prompt" and target is not None and target.read_only:
            if prompt_target is not None:
                self._report(card, "Choose an editable input for this prompt card", "error")
                return None
            target = None
        if card.kind == "prompt" and (card.source == "command" or str(getattr(card, "base_card_id", "")).startswith("command:")) and target is not None and target.key[0] != "genesis":
            if prompt_target is not None:
                self._report(card, "This command belongs in the Agent Mode input", "error")
                return None
            target = None
        # RNA identities are sampled now; the TIMER must not substitute a new
        # selection, scene, prompt session, command definition or card text.
        request = None
        spending_policy = None
        if card.kind in {"agent", "generation", "image_edit"}:
            service = self._agent_spending_service()
            from .spending import SpendingPolicy
            spending_policy = (service.capture_spending_policy() if service and
                hasattr(service, "capture_spending_policy") else SpendingPolicy(account_key=self._agent_account_key()))
        if card.kind in {"prompt", "agent"}:
            panel = self.app.agent_panel
            request = {"session_id": panel._session_id,
                       "text": target.read() if target is not None else panel._input_text}
            if card.kind == "agent":
                request["spending_policy"] = spending_policy
            request = MappingProxyType(request)
        if card.kind == "local":
            from .local_actions import capture
            try:
                request = capture(context, card.action_id, targets=selected)
            except Exception as error:
                if not allow_missing:
                    self._report(card, str(error), "error")
                    return None
        if card.kind == "image_edit":
            try:
                request = self.prepare_image_edit(card, objects=selected)
                request = replace(request, spending_policy=spending_policy)
            except (OSError, ValueError, RuntimeError, ReferenceError) as error:
                if not allow_missing:
                    self._report(card, str(error), "error")
                    return None
        cursor = target.cursor() if target is not None else None
        active = getattr(getattr(context.view_layer, "objects", None), "active", None)
        return PreparedCardUse(card, context.scene, selected, active, target, cursor, request, spending_policy)

    def _prepared_source_reason(self, prepared):
        if self._closed:
            return "This card is no longer available"
        try:
            if self.app.context.scene != prepared.scene:
                return "The source scene changed; select the asset again"
        except (ReferenceError, RuntimeError):
            return "The source scene changed; select the asset again"
        return ""

    def prepare_drop(self, prepared, *, target_object=None, prompt_target=None):
        """Bind a release target while retaining the pressed card and sources.

        A local drop onto any object of the original selection means the whole
        frozen batch. A different object is an explicit single-object target.
        Prompt drops deliberately bind the destination draft at release.
        """
        reason = self._prepared_source_reason(prepared)
        if reason:
            raise ValueError(reason)
        card = prepared.card
        if card.kind == "prompt":
            if prompt_target is None or prompt_target.read_only or not prompt_target.valid():
                raise ValueError("Drop a prompt card into a text input")
            if (card.source == "command" or str(getattr(card, "base_card_id", "")).startswith("command:")) and prompt_target.key[0] != "genesis":
                raise ValueError("This command belongs in the Agent Mode input")
            request = MappingProxyType({"session_id": prepared.request["session_id"], "text": prompt_target.read()})
            return replace(prepared, target=prompt_target, cursor=prompt_target.cursor(), request=request)
        if card.kind == "local":
            from .local_actions import capture, request_reason
            if prepared.request is None and target_object is not None:
                targets = prepared.objects if target_object in prepared.objects else (target_object,)
                prepared = replace(prepared, objects=targets, request=capture(self.app.context, card.action_id, targets=targets))
            if card.action_id != "add_camera":
                if target_object is None:
                    raise ValueError("Drop onto an asset in the scene")
                if not any(target_object == source for source in prepared.objects):
                    request = replace(prepared.request, object_uids=(int(getattr(target_object, "session_uid", 0)),))
                    prepared = replace(prepared, objects=(target_object,), request=request)
            reason = request_reason(self.app.context, prepared.request)
            if reason:
                raise ValueError(reason)
            return prepared
        if card.kind == "image_edit":
            targets = prepared.objects if target_object is None or target_object in prepared.objects else (target_object,)
            if prepared.request is not None and targets == prepared.objects:
                reason = self.image_edit_request_reason(prepared.request)
                if reason:
                    raise ValueError(reason)
                return prepared
            return replace(prepared, objects=targets, request=self.prepare_image_edit(
                card, objects=targets, spending_policy=prepared.spending_policy))
        if card.kind == "generation":
            targets = prepared.objects if target_object is None or target_object in prepared.objects else (target_object,)
            return replace(prepared, objects=targets)
        raise ValueError("Click this card to send its task to Agent Mode")

    def enqueue_prepared(self, prepared):
        """Queue an already-frozen use; never look up the card or selection again."""
        if prepared is None:
            return False
        reason = self._prepared_source_reason(prepared)
        if not reason and prepared.card.kind == "local":
            from .local_actions import request_reason
            reason = request_reason(self.app.context, prepared.request)
        if not reason and prepared.card.kind == "image_edit":
            reason = self.image_edit_request_reason(prepared.request)
        if reason:
            self._report(prepared.card, reason, "error")
            return False
        self._queue.append(("use", prepared.card, prepared.scene, prepared.objects,
                            prepared.target, prepared.cursor, prepared.request))
        self._redraw()
        return True

    def reason(self, card_id):
        return self._reasons.get(card_id, "")

    def compatible_hand(self, objects):
        if self.library is None:
            return ()
        # Equipped positions are stable. Availability belongs on each card;
        # hiding incompatible cards makes the deck appear to lose content.
        return self.library.deck_cards()

    def register_prompt(self, key, label, rect, *, read, write, cursor, selection=lambda: "",
                        valid=lambda: True, focused=False, token_spans=lambda: (), origin=None, selection_range=lambda: None,
                        read_only=False, references=lambda: ()):
        target = PromptTarget(key, label, rect, read, write, cursor, selection, valid, self._clock(), token_spans, focused,
                              origin, selection_range, read_only, references)
        self._prompt_targets[key] = target
        if focused:
            self._last_prompt_key = key
            self._last_focus_at = self._clock()
        return target

    def register_text_selection(self, origin, text, selection, rect, *, focused=True):
        """Publish a visible message selection without making history editable."""
        origin, text = deepcopy(origin), str(text)
        start, end = sorted(map(int, selection))
        if origin.get("kind") != "conversation" or not (0 <= start < end <= len(text)):
            return None
        session_id, message_id = str(origin.get("session_id", "")), str(origin.get("message_id", ""))
        if not session_id or not message_id:
            return None
        key = ("conversation", session_id, message_id)
        references = tuple(deepcopy(origin.get("references", ())))
        token_spans = []
        for reference in references:
            if not isinstance(reference, dict):
                continue
            span = reference.get("span", (reference.get("start"), reference.get("end")))
            if (isinstance(span, (tuple, list)) and len(span) == 2
                    and all(isinstance(value, int) for value in span)
                    and 0 <= span[0] < span[1] <= len(text)):
                token_spans.append(tuple(span))
        def valid():
            panel = self.app.agent_panel
            return (not self._closed and panel._session_id == session_id
                    and panel.service.get_session(session_id) is not None)
        return self.register_prompt(key, _T("Conversation text"), rect,
            read=lambda: text, write=None, cursor=lambda: end,
            selection=lambda: text[start:end], selection_range=lambda: (start, end),
            valid=valid, focused=focused, origin=origin, read_only=True,
            token_spans=lambda: tuple(token_spans),
            references=lambda: references)

    def current_text_target(self):
        return self.current_prompt_target(include_readonly=True)

    def current_prompt_target(self, *, include_readonly=False):
        live = [target for target in self._prompt_targets.values()
                if self._clock() - target.seen_at < .6 and target.valid()
                and (include_readonly or not target.read_only)]
        active = next((target for target in live if target.focused and target.key == self._last_prompt_key), None)
        if active is None:
            active = next((target for target in live if target.focused), None)
        if active is not None:
            return active
        if self._clock() - self._last_focus_at < 1.5:
            return next((target for target in live if target.key == self._last_prompt_key), None)
        return None

    def prompt_at(self, position):
        return next((target for target in reversed(tuple(self._prompt_targets.values()))
                     if not target.read_only and self._clock() - target.seen_at < .6
                     and target.valid() and target.contains(position)), None)

    def save_prompt_selection(self, key):
        target = self._prompt_targets.get(key)
        if target is None or not target.valid():
            return
        text = target.selection().strip()
        if not text:
            text = target.read().strip()
        if not text:
            self._report(None, "Select some prompt text first", "error")
            return
        # Resource references are owned by the draft and cannot become a
        # reusable prompt fragment with dead attachment IDs.
        spans = tuple(target.token_spans())
        if "[[attachment:" in text or "[[asset:" in text or any(target.read()[a:b] in text for a, b in spans):
            self._report(None, "Choose text without resource mentions for a prompt card", "error")
            return
        self._queue.append(("save_prompt", text))
        self._redraw()

    def can_undo_prompt(self, key):
        if self._last_insertion is None:
            return False
        target, insertion = self._last_insertion
        return target.key == key and target.valid() and target.read() == insertion.after

    def enqueue_undo_prompt(self, key):
        if self.can_undo_prompt(key):
            self._queue.append(("undo_prompt", key))

    def draw_prompt_menu(self, key: Hashable, *, select: Callable[[int, int], None] | None = None,
                         over_reference: bool = False) -> TextMenuSnapshot | None:
        """The editor's right-click menu: Cut, Copy, Paste, Select all, then the card actions.

        ``select(start, end)`` selects a raw range in the editor; without it, Copy
        and Select all leave the editor's selection as it is. Return the frozen
        selection for the editor to paint while the popup is open.
        """
        # Drawing only: the workspace itself loads without the ImGui wheel (like the rest of this method).
        from slimgui import imgui
        from .text_menu import PromptTextMenu
        target = self._prompt_targets.get(key)
        if target is None:
            return None
        menus = self.__dict__.setdefault("_text_menus", {})
        menu = menus.get(key)
        if menu is None:
            menu = menus[key] = PromptTextMenu(str(key))

        def card_items(snapshot: TextMenuSnapshot) -> None:
            frozen = (replace(target, read=lambda: snapshot.text, selection=lambda: snapshot.selected,
                              selection_range=lambda: (snapshot.start, snapshot.end))
                      if snapshot.text else target)
            chosen = bool(snapshot.selected.strip())
            for action, label in (("prepare_rewrite", "Rewrite selected text"),
                                  ("prepare_translate", "Translate selected text")):
                if imgui.menu_item(_T(label), None, False, chosen)[0]:
                    self.enqueue_text_action(action, frozen)
            if imgui.menu_item(_T("Save text as prompt card"))[0]:
                self._prompt_targets[key] = frozen
                self.save_prompt_selection(key)
                self._prompt_targets[key] = target
            if imgui.menu_item(_T("Open card library"))[0]:
                self.open_library()
            if self.can_undo_prompt(key) and imgui.menu_item(_T("Undo card insertion"))[0]:
                self.enqueue_undo_prompt(key)

        return menu.draw(target, read_clipboard=_clipboard_text, write_clipboard=_set_clipboard_text,
                         select=select or (lambda _start, _end: None), card_items=card_items,
                         over_reference=over_reference)

    def enqueue_text_action(self, action, target):
        """Freeze a text action before a toolbar or popup takes editor focus."""
        from .context import ContextOffer
        from .continuity import capture_text_source
        if action not in {"prepare_rewrite", "prepare_translate"} or target is None:
            return False
        try:
            source = capture_text_source(target)
        except (ValueError, AttributeError) as error:
            self._report(None, str(error), "error")
            return False
        panel = self.app.agent_panel
        offer = ContextOffer(action, "Rewrite selected text" if action == "prepare_rewrite" else "Translate selected text",
                             "", "context_menu/edit", action)
        binding = dict(target=target, text=target.read(), selected=target.selection(),
                       scene=self.app.context.scene, continuity_source=source,
                       session_id=panel._session_id, genesis_text=panel._input_text)
        self._queue.append(("behavior_offer", offer, binding))
        self._redraw()
        return True

    def _insert_prompt(self, card, target, cursor):
        if target is None:
            panel = self.app.agent_panel
            session = panel._current_session()
            from ..panels.types import AIStudioPanelType
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
            panel.insert_card_prompt(session.id, card.text)
            return _T("Agent Mode draft")
        if not target.valid():
            raise ValueError("The prompt target changed; choose the input again")
        insertion = insert_fragment(target.read(), card.text, cursor, token_spans=target.token_spans())
        target.write(insertion.after, insertion.cursor)
        self._last_insertion = (target, insertion)
        return target.label

    def _use(self, card, scene, objects, target, cursor, request, *, execution_owner: dict | None = None):
        context = self.app.context
        if context.scene != scene:
            raise ValueError("The source scene changed; select the asset again")
        if card.kind == "workflow":
            if not any(plan.id == card.workflow_ref
                       for plan in self.app.agent_panel.service.role_system.workflows()):
                raise ValueError("This workflow is no longer available")
            # The existing preparation view owns goal drafts and explicit
            # start/prepare-only controls. Merely using a card never mounts a
            # job, sends a prompt or replaces the active hero/conversation.
            self.app.role_window.request_workflow(card.workflow_ref)
            if self.ui is not None:
                self.ui.close()
        elif card.kind == "prompt":
            if target is not None and target.read() != request["text"]:
                raise ValueError("The draft changed; use the prompt card again")
            if target is None and (self.app.agent_panel._session_id != request["session_id"]
                                   or self.app.agent_panel._input_text != request["text"]):
                raise ValueError("The prompt target changed; choose the input again")
            label = self._insert_prompt(card, target, cursor)
            if self.ui is not None:
                self.ui.close()
            self._report(card, "Inserted into draft", "complete", target=label)
        elif card.kind == "agent":
            panel = self.app.agent_panel
            session = panel.service.get_session(request["session_id"])
            if session is None:
                raise ValueError("The task conversation is no longer available")
            record = self._ensure_result_store().create(card.id, card.title, session_id=session.id)
            self.remember_agent_policy(record.id, policy=request.get("spending_policy"))
            self._dispatch_agent_card(card, record, card.text)
        elif card.kind == "local":
            from .local_actions import execute
            result = execute(context, request)
            self._local_result = (int(context.scene.session_uid), tuple(result.object_uids))
            record = self._remember_completed_action("_record_local_result", card, result)
            if execution_owner is not None:
                if record is not None:
                    record.origin["hero_task"] = dict(execution_owner)
                    record.task_id = execution_owner["job_id"]
                    record.session_id = execution_owner["session_id"]
                    self._ensure_result_store().save(record)
                return result, record
            self._report(card, "Local action complete; undo is available", "complete", target=", ".join(result.object_names[:2]))
        elif card.kind == "preset":
            from .presets import apply_preset
            self._preset_undo = (self.app.client, apply_preset(self.app.client, card), card.id)
            result = self._remember_completed_action("_record_configuration_result", card, self._preset_undo[1])
            self._preset_result_id = result.id if result is not None else ""
            self._report(card, "Generation settings applied; prompt and references kept", "complete")
        elif card.kind == "image_edit":
            if request is None:
                raise ValueError("Extract subject supports one image at a time; choose one image")
            self._process_image_edit_event(("image_edit_start", card, request))
        elif card.kind == "generation":
            if context.scene != scene:
                raise ValueError("The source scene changed; select the asset again")
            from .definitions import compatibility_reason
            reason = compatibility_reason(objects, card.action_id, scene=scene)
            if reason:
                raise ValueError(reason)
            owner = self.app.scene_actions.service
            snapshot = owner.capture(context, objects=objects)
            self.app.action_cards._start_snapshot(snapshot, card.action_id, card_override=card)
        else:
            raise ValueError("This card has no supported execution action")

    def generation_started(self, task, card_id):
        reveal = getattr(self.app.action_cards, "offer_drop_task", None)
        if reveal:
            reveal(task.id)
        card = self.library.get_card(card_id) if self.library is not None else None
        self._report(card, "Preparing the card task", "running", target=task.target_label, task_id=task.id)

    def _report(self, card, message, state, *, target="", task_id=""):
        for prefix in ("Cannot load card library: ", "Cannot save card library: "):
            if message.startswith(prefix):
                message = _T(prefix + "{error}").format(error=message[len(prefix):])
                break
        self.receipt = CardReceipt(getattr(card, "id", ""), getattr(card, "title", "Card library"),
                                   target, message, state, self._clock(), task_id)
        self.observe_recommendation_result(card, self.receipt)
        if state == "error":
            self.app.push_error_message(_T(message))
        self._redraw()

    def poll(self):
        if self._closed:
            return
        try:
            hero_tasks = self.app.agent_panel.__dict__.get("hero_tasks")
            if hero_tasks is not None:
                hero_tasks.poll()
            companion_talk = self.app.agent_panel.__dict__.get("companion_talk")
            if companion_talk is not None:
                companion_talk.poll()
            conversation = self.app.agent_panel.__dict__.get("_squad_conversation")
            if conversation is not None:
                conversation.poll()
            if self.library is None or self.ui is None:
                if self._clock() < self._next_poll:
                    return
                self._initialize()
            while self._queue:
                event = self._queue.popleft()
                try:
                    if (self._process_task_card(event) or self._process_owned_local(event) or self._process_agent_charge(event) or self._process_continuity_event(event)
                            or self._process_image_edit_event(event)
                            or self._process_asset_card_event(event)
                            or self._process_asset_event(event) or self._process_behavior_event(event)):
                        pass
                    elif event[0] == "card_details":
                        self.open_library()
                        self.ui.open_details(event[1])
                    elif event[0] == "open":
                        self.open_library()
                    elif event[0] == "workflow_library":
                        self.open_library()
                        self.ui.show_kind("workflow")
                    elif event[0] == "library":
                        kwargs = dict(event[3])
                        on_success = kwargs.pop("on_success", None)
                        args = event[2]
                        if event[1] == "duplicate_deck" and len(args) == 1:
                            original = self.library.get_deck(args[0])
                            if original is not None:
                                args = (*args, _T(original.title) + " · " + _T("Copy"))
                        result = getattr(self.library, event[1])(*args, **kwargs)
                        if event[1] in {"create_deck", "duplicate_deck"}:
                            self.library.equip_deck(result.id)
                        if on_success is not None:
                            on_success(result)
                    elif event[0] == "use":
                        self._use(*event[1:])
                    elif event[0] == "save_prompt":
                        card = self.library.create_prompt(event[1][:24], event[1])
                        self._report(card, "Prompt card saved to your library", "complete")
                        self.open_library()
                        reveal = getattr(self.ui, "reveal_card", None)
                        if reveal is not None:
                            reveal(card.id)
                    elif event[0] == "undo_prompt" and self.can_undo_prompt(event[1]):
                        target, insertion = self._last_insertion
                        target.write(undo_insertion(target.read(), insertion), insertion.start)
                        self._last_insertion = None
                    self._redraw()
                except Exception as error:
                    logger.exception("Card workspace action failed")
                    self._report(event[1] if event[0] == "use" else None, str(error), "error")
            if self._clock() < self._next_poll:
                return
            self._next_poll = self._clock() + .15
            from ..agent.roles import active_locale
            roles = self.app.agent_panel.service.role_system
            signature = (roles.profile_revision(), active_locale())
            if signature != self._registry_signature:
                self.library.refresh(command_sets=roles.command_sets(), workflows=roles.workflows(), locale=active_locale())
                self._registry_signature = signature
            from .definitions import compatibility_reason
            from .local_actions import compatibility_reason as local_reason
            context = self.app.context
            selected = tuple(context.selected_objects)
            self._refresh_image_edit_service()
            reasons = {}
            for card in self.library.cards:
                if card.kind == "generation":
                    reasons[card.id] = ("Switch to Object Mode to use this card" if context.mode != "OBJECT"
                                       else compatibility_reason(selected, card.action_id, scene=context.scene))
                elif card.kind == "local":
                    reasons[card.id] = local_reason(context, card.action_id, targets=selected)
                elif card.kind == "image_edit":
                    reasons[card.id] = self.image_edit_reason(card, selected)
                else:
                    reasons[card.id] = ""
            if reasons != self._reasons:
                self._reasons = reasons
                self._redraw()
            if self.receipt is not None and self._clock() - self.receipt.created_at < 8.:
                self._redraw()
            self._prompt_targets = {key: target for key, target in self._prompt_targets.items()
                                    if self._clock() - target.seen_at < 2.}
            self._poll_image_edit_actions()
            self._poll_continuity()
            self._poll_task_cards()
            self._poll_behavior()
        except Exception as error:
            logger.exception("Card workspace refresh failed")
            self._next_poll = self._clock() + 2.
            self._report(None, str(error), "error")

    @property
    def ordinary_surfaces_suppressed(self) -> bool:
        welcome = getattr(self.app, "welcome_hub", None)
        return bool(welcome is not None and welcome.visible)

    def _withdraw_ordinary_surfaces(self) -> None:
        """Withdraw geometry while retaining drafts, visibility and task ownership."""
        for surface in (self.ui, self.results_ui):
            if surface is not None:
                surface.window_rect = None
                surface.control_rects.clear()
        self.receipt_rect = None
        self.receipt_controls = {}
        overlay = getattr(self.app, "overlay_manager", None)
        if overlay is not None:
            for owner in ("cards:library", "cards:results", "scene:card-receipt"):
                overlay.invalidate_owner(owner)

    def draw(self) -> None:
        if self.ordinary_surfaces_suppressed:
            self._withdraw_ordinary_surfaces()
        else:
            if self.ui is not None:
                self.ui.draw()
            self._draw_receipt()
            self._draw_continuity()
        self._draw_agent_charges()

    def _draw_receipt(self):
        from ..component.card_context_ui import draw_card_receipt
        draw_card_receipt(self.app, self)

    def hit_test(self, position: tuple[float, float]) -> bool:
        if self.ordinary_surfaces_suppressed:
            self._withdraw_ordinary_surfaces()
            return self._agent_charge_hit_test(position)
        if self._agent_charge_hit_test(position) or self._continuity_hit_test(position):
            return True
        rect = getattr(self.ui, "window_rect", None)
        return bool(rect and rect[0] <= position[0] < rect[0] + rect[2]
                    and rect[1] <= position[1] < rect[1] + rect[3])

    def _redraw(self) -> None:
        try:
            self.app._tag_host_redraw()
        except (AttributeError, ReferenceError):
            pass

    def close(self):
        hero_tasks = self.app.agent_panel.__dict__.get("hero_tasks")
        if hero_tasks is not None:
            hero_tasks.close()
        companion_talk = self.app.agent_panel.__dict__.get("companion_talk")
        if companion_talk is not None:
            companion_talk.close()
        for cast in tuple(self._task_casts.values()):
            if cast.preparation is not None:
                self.release_task_preparation(cast.preparation)
        self._task_casts.clear()
        self._squad_card_waiting.clear()
        self._closed = True
        self._close_asset_targets()
        self.release_context_asset(immediate=True)
        for event in self._queue:
            if event[0] == "behavior_generation":
                self.app.scene_actions.service.release(event[1])
        self._queue.clear()
        self._prompt_targets.clear()
        getattr(self, "_text_action_targets", {}).clear()
        self._agent_charges.clear()
        self._agent_approved.clear()
        self._agent_intents.clear()
        self._agent_policies.clear()
        self._last_insertion = None
        self._library_prompt_target = None
        self.cancel_pending()
        self._close_continuity()
        if self.ui is not None:
            self.ui.close()
