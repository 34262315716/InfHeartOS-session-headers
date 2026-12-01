"""Owned local casts reuse the workspace dispatcher and its result journal."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Callable

from .local_actions import LocalActionRequest, LocalActionResult, request_from_dict, request_reason, compatibility_reason as local_reason
from .camera_view import CameraViewSnapshot, LEGACY_VIEW_REQUIRED
from .image_edit_actions import image_edit_payload_reason
from .capabilities import normalize_availability
from .definitions import REFINEMENT_CARDS, compatibility_reason, payload_compatibility_reason
from ..gui.asset_drag_payload import AssetDragPayload, bundle_asset_payloads
from ..scene_actions.models import FrozenViewport
from ...logger import logger

if TYPE_CHECKING:
    from .continuity import CardResult
    from .workspace import PreparedCardUse
    from ..scene_actions.models import SelectionSnapshot
    from bpy.types import Object
    from .catalog import CatalogCard


@dataclass(frozen=True)
class LocalTaskOutcome:
    result: LocalActionResult | None = None
    record: CardResult | None = None
    error: str = ""
    started: bool = False


@dataclass(frozen=True)
class TaskCardPreparation:
    prepared: PreparedCardUse | None = None
    state: str = "ready"
    reason: str = ""
    workflow_ref: str = ""
    snapshot: dict = field(default_factory=dict)
    selection_snapshot: SelectionSnapshot | None = None


@dataclass(frozen=True)
class TaskCardEvent:
    execution_key: str
    state: str
    reason: str = ""
    backend_task_id: str = ""
    result_ids: tuple[str, ...] = ()
    artifacts: tuple[dict, ...] = ()
    output: dict = field(default_factory=dict)
    started: bool = False


@dataclass
class _TaskCast:
    owner: dict
    preparation: TaskCardPreparation | None
    callback: Callable[[TaskCardEvent], None]
    validate: Callable[[], str]
    event: TaskCardEvent
    record_id: str = ""
    kind: str = ""


def _card_fingerprint(card: CatalogCard) -> str:
    data = {key: getattr(card, key, "") for key in
            ("id", "kind", "action_id", "text", "workflow_ref", "base_card_id")}
    data["parameters"] = dict(getattr(card, "parameters", {}))
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _stage_fingerprint(stage: dict) -> str:
    return hashlib.sha256(json.dumps(stage, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class CardTaskBridge:
    def _init_task_bridge(self) -> None:
        self._owned_local_keys: set[str] = set()
        self._task_casts: dict[str, _TaskCast] = {}
        self._task_drop_targets: dict[str, dict] = {}
        self._squad_card_waiting: list[tuple[PreparedCardUse, dict]] = []

    def register_task_drop_target(self, key: str, pmin: tuple[float, float], pmax: tuple[float, float], *,
                                  job_id: str, step_id: str = "", executor_hero_id: str = "",
                                  executor_state_id: str = "") -> None:
        """A task target chooses ownership; it never becomes an asset input."""
        self._task_drop_targets[key] = dict(key=key, pmin=tuple(pmin), pmax=tuple(pmax), job_id=job_id,
            step_id=step_id, executor_hero_id=executor_hero_id, executor_state_id=executor_state_id, seen_at=self._clock())
        if not job_id and executor_state_id:
            panel = self.app.agent_panel
            snapshot = panel.squad_snapshot()
            self._task_drop_targets[key].update(session_id=panel._session_id, squad_id=str(snapshot.get("id", "")),
                                                account_key=self._agent_account_key())

    def task_drop_target_at(self, position: tuple[float, float]) -> dict | None:
        self._task_drop_targets = {key: target for key, target in self._task_drop_targets.items()
                                   if self._clock() - target["seen_at"] < .6}
        panel = self.app.agent_panel
        if "hero_tasks" not in panel.__dict__ or not panel.companion_surface_visible():
            return None
        return next((dict(target) for target in reversed(tuple(self._task_drop_targets.values()))
                     if target["pmin"][0] <= position[0] < target["pmax"][0]
                     and target["pmin"][1] <= position[1] < target["pmax"][1]), None)

    def request_task_drop(self, prepared: PreparedCardUse, target: dict) -> bool:
        if prepared is None or self._prepared_source_reason(prepared):
            return False
        self._queue.append(("task_intent", prepared, dict(target)))
        self._redraw()
        return True

    def open_card_intent(self, card_id: str, *, payload: AssetDragPayload | None = None) -> bool:
        """Legacy entry adapter keeps the existing card and its source intact."""
        prepared = self.prepare_intent(card_id)
        if prepared is None:
            return False
        if payload is not None and prepared.card.kind == "generation":
            # Explicit source preservation is owned by the existing asset path.
            return self.enqueue_asset_card(prepared.card, payload, spending_policy=prepared.spending_policy)
        return self.request_use(card_id, prepared=prepared)

    def _task_workflow_stage(self, card: CatalogCard, reference: dict) -> dict | None:
        if card.kind != "workflow" or reference.get("workflow_id") != card.workflow_ref:
            return None
        workflow = self.app.agent_panel.service.role_system.registry.find_workflow(card.workflow_ref)
        if workflow is None:
            return None
        stage = next((item for item in workflow.stages if item.id == reference.get("stage_id")), None)
        return stage.to_dict() if stage is not None else None

    def _task_stage_reason(self, snapshot: dict) -> str:
        frozen = snapshot.get("workflow_stage")
        if not frozen:
            return ""
        card = self.library.get_card(snapshot.get("card_id", "")) if self.library is not None else None
        current = self._task_workflow_stage(card, frozen) if card is not None else None
        if current is None or _stage_fingerprint(current) != frozen.get("fingerprint"):
            return "The workflow stage changed; review this task before continuing"
        return ""

    def prepare_task_card(self, card_id: str, *, session_id: str = "", objects: tuple[Object, ...] | None = None,
                          inputs: dict | None = None) -> TaskCardPreparation:
        """Main-thread preflight freezes the same card/inputs as a manual use.

        Restored inputs never substitute the live selection. Generation uses a
        retained source snapshot; the caller releases unused preparations.
        """
        inputs = deepcopy(inputs or {})
        saved = inputs.get("snapshot", {})
        if saved:
            inputs = {**deepcopy(saved.get("inputs", {})), **inputs}
        card = self.library.get_card(card_id) if self.library is not None else None
        if card is None:
            return TaskCardPreparation(state="blocked", reason="This card is no longer available")
        context = self.app.context
        session_id = session_id or self.app.agent_panel._session_id
        if saved and (saved.get("card_fingerprint") != _card_fingerprint(card)
                      or saved.get("scene_uid") != int(context.scene.session_uid)
                      or saved.get("session_id") != session_id):
            return TaskCardPreparation(state="needs_input", reason="The saved card inputs changed; choose the inputs again", snapshot=saved)
        fingerprint = _card_fingerprint(card)
        if inputs.get("expected_card_fingerprint") and inputs["expected_card_fingerprint"] != fingerprint:
            return TaskCardPreparation(state="needs_input", reason="The saved card inputs changed; choose the inputs again", snapshot=saved)
        workflow_stage = None
        if inputs.get("workflow_stage"):
            reference = inputs["workflow_stage"]
            stage = self._task_workflow_stage(card, reference) if isinstance(reference, dict) else None
            if stage is None:
                return TaskCardPreparation(state="blocked", reason="This workflow stage is no longer available", snapshot=saved)
            if reference.get("definition") is not None and reference["definition"] != stage:
                return TaskCardPreparation(state="needs_input", reason="The workflow stage changed; review this task before continuing", snapshot=saved)
            workflow_stage = {"workflow_id": card.workflow_ref, "stage_id": stage["id"],
                              "fingerprint": _stage_fingerprint(stage), "stage": stage}
            if saved and saved.get("workflow_stage") != workflow_stage:
                return TaskCardPreparation(state="needs_input", reason="The workflow stage changed; review this task before continuing", snapshot=saved)
            # A workflow stage retains its catalog identity while using the
            # existing Agent consent and result path for its authored goal.
            card = replace(card, kind="agent", workflow_ref="", text=stage["goal"])
            inputs["expected_output_types"] = list(stage["output_types"])
            inputs.pop("accept_text_result", None)
        direction = str(inputs.get("creative_direction", "")).strip()
        if direction and card.kind in {"generation", "agent"}:
            card = replace(card, text=card.text + "\n\nUser direction:\n" + direction)
        selected_ids = saved.get("object_uids", inputs.get("object_uids"))
        if selected_ids is not None:
            by_uid = {int(item.session_uid): item for item in context.scene.objects}
            if any(int(uid) not in by_uid for uid in selected_ids):
                return TaskCardPreparation(state="needs_input", reason="The source objects changed; select them again", snapshot=saved)
            objects = tuple(by_uid[int(uid)] for uid in selected_ids)
        elif saved:
            objects = ()
        prepared = self.prepare_use(card_id, card=card, objects=objects, allow_missing=True)
        if prepared is None:
            return TaskCardPreparation(state="blocked", reason="This card is no longer available")
        if card.kind == "agent":
            prepared = replace(prepared, request=MappingProxyType(dict(prepared.request, session_id=session_id)))
        snapshot = {"schema": 1, "card_id": card.id, "card_fingerprint": fingerprint, "kind": card.kind,
                    "scene_uid": int(context.scene.session_uid), "session_id": session_id,
                    "object_uids": [int(item.session_uid) for item in prepared.objects],
                    "inputs": inputs.get("inputs", {key: value for key, value in inputs.items() if key != "snapshot"})}
        if workflow_stage is not None:
            snapshot["workflow_stage"] = workflow_stage
        if card.kind == "workflow":
            return TaskCardPreparation(prepared, "needs_input", "Review the steps and enter a goal before starting",
                                       card.workflow_ref, snapshot)
        if card.kind in {"prompt", "preset"}:
            if not inputs.get("apply_inputs"):
                return TaskCardPreparation(prepared, "needs_input", "This card prepares editable inputs; it does not execute a task", snapshot=snapshot)
            if card.kind == "preset":
                availability = self.card_availability(card.id)
                return TaskCardPreparation(prepared, availability.state, availability.reason, snapshot=snapshot)
            return TaskCardPreparation(prepared, snapshot=snapshot)
        if card.kind == "local":
            reason = request_reason(context, prepared.request) if prepared.request is not None else local_reason(context, card.action_id, targets=prepared.objects)
            candidate = inputs.get("local_request", {})
            frozen = saved.get("local_request") or (candidate if candidate.get("action_id") == card.action_id else None)
            if frozen:
                try:
                    request = request_from_dict(frozen)
                    if request.action_id != card.action_id or request.scene_uid != int(context.scene.session_uid):
                        raise ValueError("The saved card inputs changed; choose the inputs again")
                    prepared = replace(prepared, request=request)
                    reason = request_reason(context, request)
                except ValueError as error:
                    reason = str(error)
            elif card.action_id == "add_camera":
                if inputs.get("camera_view"):
                    try:
                        request = LocalActionRequest("add_camera", int(context.scene.session_uid),
                                                     camera_view=CameraViewSnapshot.from_dict(inputs["camera_view"]))
                        prepared = replace(prepared, request=request)
                        reason = request_reason(context, request)
                    except ValueError as error:
                        reason = str(error)
                elif saved or "cursor_location" in inputs:
                    # A queued legacy task must never acquire today's view.
                    reason = LEGACY_VIEW_REQUIRED
            if prepared.request is not None:
                snapshot["local_request"] = asdict(prepared.request)
            return TaskCardPreparation(prepared, normalize_availability(reason).state, reason, snapshot=snapshot)
        if card.kind == "agent":
            session = self.app.agent_panel.service.get_session(session_id)
            reason = "" if session is not None else "The task conversation is no longer available"
            if reason or not (prepared.objects or inputs.get("artifacts") or inputs.get("result_ids") or saved.get("payload")):
                return TaskCardPreparation(prepared, "blocked" if reason else "ready", reason, snapshot=snapshot)
        if card.kind not in {"generation", "agent", "image_edit"}:
            return TaskCardPreparation(prepared, "blocked", "This card has no supported execution action", snapshot=snapshot)
        owner = self.app.scene_actions.service
        captured = None
        try:
            artifacts = inputs.get("artifacts") or saved.get("inputs", {}).get("artifacts") or ([saved["payload"]] if saved.get("payload") else ())
            if not artifacts and inputs.get("result_ids"):
                artifacts = self.resolve_task_outputs(TaskCardEvent("", "completed", result_ids=tuple(inputs["result_ids"]))).get("artifacts", ())
            if artifacts:
                payloads = tuple(AssetDragPayload.from_bytes(json.dumps(dict(item, type="BAS_ASSET_DRAG"))) for item in artifacts)
                if any(item is None for item in payloads):
                    raise ValueError("The source reference is unavailable")
                payload = payloads[0] if len(payloads) == 1 else bundle_asset_payloads(payloads)
                reason = payload_compatibility_reason(payload, card.action_id) if card.kind == "generation" else ""
                if reason:
                    raise ValueError(reason)
                captured = owner.capture(context, payload=payload)
            else:
                reason = compatibility_reason(prepared.objects, card.action_id, scene=prepared.scene) if card.kind == "generation" else ""
                if reason:
                    return TaskCardPreparation(prepared, normalize_availability(reason).state, reason, snapshot=snapshot)
                captured = owner.capture(context, objects=prepared.objects)
            owner.validate_snapshot_source(captured)
            if captured.issue:
                raise ValueError(captured.issue)
            if card.kind == "image_edit":
                reason = image_edit_payload_reason(captured.payload)
                if reason:
                    raise ValueError(reason)
                reason = self.image_edit_asset_reason(card, captured.payload)
                if reason:
                    owner.release(captured)
                    return TaskCardPreparation(prepared, "blocked", reason, snapshot=snapshot)
                request = self.prepare_image_edit(card, payload=captured.payload, snapshot=captured)
                if saved.get("image_file_revision") and saved["image_file_revision"] != request.file_revision:
                    raise ValueError("The asset source changed; select it again")
                prepared = replace(prepared, request=request)
                snapshot["image_file_revision"] = request.file_revision
            if saved.get("viewport"):
                restored = owner.adopt_snapshot(replace(captured, viewport=FrozenViewport(**saved["viewport"])))
                owner.release(captured)
                captured = restored
            snapshot["source_locations"] = deepcopy(captured.source_locations)
            snapshot["payload"] = json.loads(captured.payload.to_bytes())
            snapshot["viewport"] = asdict(captured.viewport)
            return TaskCardPreparation(prepared, snapshot=snapshot, selection_snapshot=captured)
        except (ValueError, RuntimeError, ReferenceError, OSError) as error:
            if captured is not None:
                owner.release(captured)
            return TaskCardPreparation(prepared, "needs_input", str(error), snapshot=snapshot)

    def release_task_preparation(self, preparation: TaskCardPreparation) -> None:
        if preparation.selection_snapshot is not None:
            self.app.scene_actions.service.release(preparation.selection_snapshot)

    def enqueue_task_card(self, preparation: TaskCardPreparation, owner: dict,
                          on_event: Callable[[TaskCardEvent], None], validate: Callable[[], str]) -> bool:
        key = str(owner.get("execution_key", ""))
        if self._closed or not key or any(not owner.get(field) for field in ("job_id", "step_id", "session_id")):
            return False
        if key in self._task_casts:
            return False
        store = self._ensure_result_store()
        if any(record.origin.get("hero_task", {}).get("execution_key") == key for record in store.snapshot()):
            return False  # Durable identity requires recovery, never a second submit.
        if preparation.state != "ready" or preparation.prepared is None:
            on_event(TaskCardEvent(key, "needs_input" if preparation.state == "needs_input" else "failed", preparation.reason))
            return False
        cast = _TaskCast(dict(owner), preparation, on_event, validate, TaskCardEvent(key, "pending"), kind=preparation.prepared.card.kind)
        self._task_casts[key] = cast
        self._queue.append(("task_card", key))
        self._emit_task_event(cast, cast.event)
        self._redraw()
        return True

    def _emit_task_event(self, cast: _TaskCast, event: TaskCardEvent) -> None:
        changed = cast.event != event
        cast.event = event
        if cast.record_id:
            record = self._ensure_result_store().records[cast.record_id]
            record.origin["task_cast"] = asdict(event)
            self._ensure_result_store().save(record)
        if changed or event.state == "pending":
            try:
                cast.callback(event)
            except Exception:
                logger.exception("Card task event callback failed; execution will not replay")

    def _process_task_card(self, event: tuple) -> bool:
        if event[0] == "task_agent_ready":
            self._process_task_agent_ready(*event[1:])
            return True
        if event[0] == "task_intent":
            prepared, target = event[1:]
            reason = self._prepared_source_reason(prepared)
            if reason:
                self._await_input(prepared, reason)
                return True
            if target.get("squad_id"):
                panel = self.app.agent_panel
                snapshot = panel.squad_snapshot()
                if (panel._session_id != target.get("session_id")
                        or snapshot.get("id") != target["squad_id"]
                        or self._agent_account_key() != target.get("account_key")):
                    self._await_input(prepared, "The squad changed; drop this card on the current hero again")
                    return True
                if panel.service.is_running(panel._session_id):
                    if len(self._squad_card_waiting) >= 8:
                        self._await_input(prepared, "The squad card queue is full")
                    else:
                        self._squad_card_waiting.append((prepared, target))
                        self._report(prepared.card, "Your hero will use this card after the current work finishes", "pending")
                    return True
            host = self.app.agent_panel.__dict__.get("hero_tasks")
            if host is None or not host.accept_card_intent(prepared, **{field: target.get(field, "") for field in
                    ("job_id", "step_id", "executor_hero_id", "executor_state_id")}, auto_start=True):
                self._await_input(prepared, (host.__dict__.get("last_intent_error", "") if host is not None else "")
                                  or "Finish or pause the current task before adding this card")
            return True
        if event[0] != "task_card":
            return False
        cast = self._task_casts.get(event[1])
        if cast is None or cast.event.state != "pending" or cast.event.started:
            return True
        preparation = cast.preparation
        prepared = preparation.prepared
        key = cast.event.execution_key
        started = False
        retained = False
        try:
            reason = cast.validate() or self._prepared_source_reason(prepared) or self._task_stage_reason(preparation.snapshot)
            if reason:
                raise ValueError(reason)
            card = prepared.card
            store = self._ensure_result_store()
            journal = store.create(card.id, card.title, status="prepared", kind="task",
                                   session_id=cast.owner["session_id"],
                                   origin={"hero_task": dict(cast.owner), "inputs": deepcopy(preparation.snapshot)})
            cast.record_id = journal.id
            self._emit_task_event(cast, TaskCardEvent(key, "pending", result_ids=(journal.id,)))
            if card.kind == "local":
                request = replace(prepared.request, execution_key=key)
                reason = request_reason(self.app.context, request)
                if reason:
                    raise ValueError(reason)
                started = True
                self._emit_task_event(cast, TaskCardEvent(key, "running", result_ids=(journal.id,), started=True))
                result, record = self._use(card, prepared.scene, prepared.objects, prepared.target,
                                           prepared.cursor, request, execution_owner=cast.owner)
                if record is None:
                    raise RuntimeError("Action completed, but its result history could not be saved")
                output = self.resolve_task_outputs(TaskCardEvent(key, "completed", result_ids=(record.id,)))
                output.update(object_uids=list(result.object_uids), object_names=list(result.object_names))
                journal.status = "complete"
                store.save(journal)
                self._emit_task_event(cast, TaskCardEvent(key, "completed", result_ids=(record.id,), output=output, started=True))
            elif card.kind == "generation":
                source = preparation.selection_snapshot
                if source is None:
                    raise ValueError("Choose an asset for this card")
                self.app.scene_actions.service.validate_snapshot_source(source)
                engine = self.app.action_cards.service
                started = bool(engine.start(source, card.action_id, card_override=card, spending_policy=prepared.spending_policy))
                if not started:
                    raise ValueError(engine.last_start_error or "This card could not be queued")
                journal.task_id = engine.last_started_task_id
                journal.status = "queued"
                store.save(journal)
                self._emit_task_event(cast, TaskCardEvent(key, "pending", backend_task_id=journal.task_id, result_ids=(journal.id,), started=True))
                self.generation_started(engine.get_task(journal.task_id), card.id)
            elif card.kind == "agent":
                self.remember_agent_policy(journal.id, policy=prepared.spending_policy)
                started = True
                self._emit_task_event(cast, TaskCardEvent(key, "pending", result_ids=(journal.id,), started=True))
                if preparation.selection_snapshot is not None:
                    callback = lambda result, attachments: self._queue.append(("task_agent_ready", key, result, tuple(attachments)))
                    retained = self.app.scene_actions.service.prepare_attachments(preparation.selection_snapshot, callback)
                    if not retained:
                        raise ValueError("The reference preparation is busy; try this step again")
                else:
                    self._dispatch_agent_card(card, journal, self._task_agent_text(preparation))
            elif card.kind == "image_edit":
                # Approval owns this frozen source until dispatch or cancellation.
                # The shared image guard uses the existing card charge surface.
                retained = True
                self._dispatch_task_image_edit(key)
            elif card.kind in {"prompt", "preset"}:
                if cast.owner.get("executed_by") != "user" or not preparation.snapshot["inputs"].get("apply_inputs"):
                    raise ValueError("Confirm this draft or configuration step yourself")
                before = prepared.target.read() if prepared.target is not None else self.app.agent_panel._input_text
                started = True
                self._use(card, prepared.scene, prepared.objects, prepared.target, prepared.cursor, prepared.request)
                if card.kind == "prompt":
                    journal.kind, journal.status = "draft", "complete"
                    journal.source_text = before
                    journal.text = prepared.target.read() if prepared.target is not None else self.app.agent_panel._input_text
                    result_id = journal.id
                else:
                    result_id = self._preset_result_id
                    if not result_id:
                        raise RuntimeError("Action completed, but its result history could not be saved")
                    journal.status = "complete"
                store.save(journal)
                output = self.resolve_task_outputs(TaskCardEvent(key, "completed", result_ids=(result_id,)))
                output["effect"] = "fill_draft" if card.kind == "prompt" else "apply_parameters"
                self._emit_task_event(cast, TaskCardEvent(key, "completed", result_ids=(result_id,), output=output, started=True))
            else:
                raise ValueError("This card prepares editable inputs; it does not execute a task")
        except Exception as error:
            self._emit_task_event(cast, TaskCardEvent(key, "uncertain" if started and cast.kind in {"local", "generation", "image_edit"} else "failed",
                                                     str(error), backend_task_id=cast.event.backend_task_id,
                                                     result_ids=(cast.record_id,) if cast.record_id else (), started=started))
        finally:
            if preparation is not None and not retained:
                self.release_task_preparation(preparation)
                cast.preparation = None
        return True

    def _dispatch_task_image_edit(self, key: str) -> None:
        cast = self._task_casts.get(key)
        if self._closed or cast is None or cast.preparation is None or cast.event.state in {"failed", "cancelled", "completed"}:
            return
        preparation = cast.preparation
        prepared = preparation.prepared
        store = self._ensure_result_store()
        record = store.records[cast.record_id]
        submitted = False
        release = False
        try:
            reason = self._owned_agent_dispatch_reason(record) or self._prepared_source_reason(prepared)
            if reason:
                raise ValueError(reason)
            source = preparation.selection_snapshot
            if source is None:
                raise ValueError("Choose an image for this card")
            self.app.scene_actions.service.validate_snapshot_source(source)
            reason = self.image_edit_asset_reason(prepared.card, source.payload)
            if reason:
                raise ValueError(reason)
            if not self.guard_image_edit_start(prepared.card, prepared.request,
                    action_id=record.id, session_id=record.session_id,
                    spending_policy=prepared.spending_policy,
                    resume=lambda: self._dispatch_task_image_edit(key)):
                release = record.status in {"error", "cancelled"}
                return
            release = True
            submitted = True
            record.status = "running"
            store.save(record)
            self._emit_task_event(cast, TaskCardEvent(key, "running", result_ids=(record.id,), started=True))
            handle = self.start_image_edit(prepared.card, source.payload, snapshot=source, request=prepared.request)
            record.origin["image_edit_handle"] = dict(handle)
            record.task_id = str(handle["task_id"])
            store.save(record)
            self._emit_task_event(cast, TaskCardEvent(key, "running", backend_task_id=record.task_id,
                                                    result_ids=(record.id,), started=True))
        except Exception as error:
            release = True
            record.status, record.error = ("interrupted" if submitted else "error"), str(error)
            store.save(record)
            self._emit_task_event(cast, TaskCardEvent(key, "uncertain" if submitted else "failed", str(error),
                                                    result_ids=(record.id,), started=submitted))
        finally:
            if release:
                self.release_task_preparation(preparation)
                cast.preparation = None

    def _task_agent_text(self, preparation: TaskCardPreparation) -> str:
        text = preparation.prepared.card.text
        inputs = preparation.snapshot.get("inputs", {})
        if inputs.get("task_goal"):
            text += "\n\nOverall task goal:\n" + str(inputs["task_goal"])
        if inputs.get("text"):
            text += "\n\nPrevious step result:\n" + str(inputs["text"])
        if preparation.snapshot.get("workflow_stage"):
            outputs = inputs.get("expected_output_types", ())
            if outputs:
                text += "\n\nRequired outputs: " + ", ".join(str(item) for item in outputs)
        return text

    def _process_task_agent_ready(self, key: str, result: object, attachments: tuple) -> None:
        cast = self._task_casts.get(key)
        if self._closed or cast is None or cast.preparation is None or cast.event.state in {"failed", "cancelled", "completed"}:
            return
        preparation = cast.preparation
        record = self._ensure_result_store().records[cast.record_id]
        try:
            reason = self._owned_agent_dispatch_reason(record) or self._prepared_source_reason(preparation.prepared)
            if reason or result.status != "success":
                raise ValueError(reason or result.message or "The source reference is unavailable")
            record.origin["task_attachments"] = [asdict(item) for item in attachments]
            self._ensure_result_store().save(record)
            self._dispatch_agent_card(preparation.prepared.card, record, self._task_agent_text(preparation), attachments=attachments)
        except Exception as error:
            record.status, record.error = "error", str(error)
            self._ensure_result_store().save(record)
            self._emit_task_event(cast, TaskCardEvent(key, "failed", str(error), result_ids=(record.id,), started=True))
        finally:
            self.release_task_preparation(preparation)
            cast.preparation = None

    def task_card_event(self, execution_key: str) -> TaskCardEvent | None:
        cast = self._task_casts.get(execution_key)
        return cast.event if cast is not None else None

    def _owned_agent_dispatch_reason(self, record: CardResult) -> str:
        owner = record.origin.get("hero_task")
        if not owner:
            return ""
        cast = self._task_casts.get(owner.get("execution_key", ""))
        if cast is None:
            return "The owning task must be restored before this request can run"
        reason = cast.validate()
        if reason:
            return reason
        reason = self._task_stage_reason(record.origin.get("inputs", {}))
        if reason:
            return reason
        session = self.app.agent_panel.service.get_session(record.session_id)
        if session is None:
            return "The task conversation is no longer available"
        if any(owner.get(source) and session.__dict__.get(target, "") != owner[source]
               for source, target in (("executor_hero_id", "role_id"), ("executor_state_id", "role_state_id"))):
            return "The executing hero changed; review this task before continuing"
        return ""

    def resolve_task_outputs(self, event: TaskCardEvent) -> dict:
        output = deepcopy(event.output)
        artifacts = list(event.artifacts)
        objects, locations, texts = [], [], []
        store = self._ensure_result_store()
        for identifier in event.result_ids:
            record = store.records.get(identifier)
            if record is None or record.status != "complete":
                continue
            artifacts.extend(deepcopy(record.assets))
            objects.extend(deepcopy(record.objects))
            locations.extend(deepcopy(record.origin.get("source_locations", ())))
            if record.origin.get("location"):
                locations.append(deepcopy(record.origin["location"]))
            if record.text:
                texts.append(record.text)
        output.update(result_ids=list(event.result_ids), artifacts=artifacts, objects=objects,
                      source_locations=locations, text="\n\n".join(texts) or output.get("text", ""))
        return output

    def _poll_task_cards(self) -> None:
        if self._squad_card_waiting:
            panel = self.app.agent_panel
            waiting, self._squad_card_waiting = self._squad_card_waiting, []
            for prepared, target in waiting:
                session_id = str(target.get("session_id", ""))
                if (panel._session_id != session_id or not panel.service.session_matches_current_project(session_id)
                        or self._agent_account_key() != target.get("account_key")):
                    self._await_input(prepared, "Return to the card's original conversation before using it")
                elif panel.service.is_running(session_id):
                    self._squad_card_waiting.append((prepared, target))
                else:
                    self._queue.append(("task_intent", prepared, target))
        for cast in tuple(self._task_casts.values()):
            if not cast.record_id or cast.event.state in {"completed", "failed", "cancelled"}:
                continue
            store = self._ensure_result_store()
            record = store.records.get(cast.record_id)
            if record is None:
                continue
            key = cast.event.execution_key
            state, reason = cast.event.state, ""
            if cast.kind == "generation":
                task = self.app.action_cards.service.get_task(record.task_id)
                if task is None:
                    state, reason = self._query_task_history(record)
                else:
                    phase = task.phase
                    remote = {stage: child.task_id for stage in ("image", "model", "video")
                              if (child := task.engine.refinement.__dict__.get(stage)) is not None and child.task_id}
                    if remote and record.origin.get("generation_tasks") != remote:
                        record.origin["generation_tasks"] = remote
                        store.save(record)
                    state = ("completed" if phase in {"ready", "preview"} and task.results else
                             "approval" if phase == "confirm" else "failed" if phase == "error" else
                             "cancelled" if phase == "cancelled" else "uncertain" if phase == "uncertain" else
                             "running" if phase.endswith("running") else "pending")
                    reason = str(task.error or task.message or task.queue_reason or "")
                    if state == "uncertain":
                        state, reason = self._query_task_history(record)
            elif cast.kind == "agent":
                state = ("completed" if record.status == "complete" else "failed" if record.status == "error" else
                         "uncertain" if record.status == "interrupted" else
                         "cancelled" if record.status == "cancelled" else "approval" if record.id in self._agent_charges else
                         "running" if record.status == "running" else "pending")
                reason = record.error
            elif cast.kind == "image_edit":
                handle = record.origin.get("image_edit_handle")
                if record.status in {"error", "cancelled"}:
                    state, reason = ("failed" if record.status == "error" else "cancelled"), record.error
                    if cast.preparation is not None:
                        self.release_task_preparation(cast.preparation)
                        cast.preparation = None
                elif record.id in self._agent_charges:
                    state = "approval"
                elif record.id in self._agent_intents:
                    state = "pending"
                elif not handle:
                    state, reason = "uncertain", "The image edit submission is unresolved; check its existing document"
                else:
                    result = self.poll_image_edit(handle)
                    state = {"complete": "completed", "error": "failed", "cancelled": "cancelled",
                             "uncertain": "uncertain"}.get(result["state"], "running")
                    reason = str(result.get("reason", ""))
                    if state == "completed":
                        assets = list(result.get("artifacts", ()))
                        if not assets:
                            state, reason = "failed", "The task ended without a verifiable result"
                        else:
                            record.kind, record.status = "assets", "complete"
                            record.assets = deepcopy(assets)
                            record.origin["image_edit_result"] = {key: result.get(key, "")
                                                                  for key in ("document_id", "task_id", "candidate_id")}
                            store.save(record)
                    elif state == "failed":
                        record.status, record.error = "error", reason
                        store.save(record)
            else:
                continue
            output = self.resolve_task_outputs(TaskCardEvent(key, state, result_ids=(record.id,)))
            if cast.kind == "image_edit" and state == "completed":
                output.update(record.origin.get("image_edit_result", {}), review_required=True)
            if state == "completed" and not (output["artifacts"] or output["objects"] or output["text"]):
                state, reason = "failed", "The task ended without a verifiable result"
            if cast.kind == "agent" and state == "completed" and not (output["artifacts"] or output["objects"]):
                inputs = record.origin.get("inputs", {}).get("inputs", {})
                expected = frozenset(inputs.get("expected_output_types", ()))
                textual = frozenset({"text", "brief", "plan", "analysis", "report", "review", "acceptance-checks",
                                     "acceptance-decision", "product-shot-brief", "design-brief", "scene-plan"})
                if not inputs.get("accept_text_result") and not (expected and expected <= textual):
                    state, reason = "needs_input", "A reply is ready. Verify the required scene or asset output before completing this step"
            if cast.kind == "agent" and state == "completed" and record.origin.get("inputs", {}).get("workflow_stage", {}).get("stage", {}).get("review_required"):
                state, reason = "needs_input", "Review this workflow stage result before continuing"
            event = TaskCardEvent(key, state, reason, record.task_id, (record.id,), tuple(output["artifacts"]), output,
                                  cast.event.started if cast.kind == "image_edit" else True)
            if event != cast.event:
                self._emit_task_event(cast, event)

    def _query_task_history(self, record: CardResult) -> tuple[str, str]:
        """Reconcile known provider IDs through history; never submit or retry."""
        remote = record.origin.get("generation_tasks", {})
        if not remote:
            return "uncertain", "Submission status is unknown. Check generation history; this request will not be replayed"
        stage = "model" if "model" in remote else "video" if "video" in remote else "image"
        try:
            gateway = self.app.action_cards.service._engine._gateway
            result = gateway.get_existing_task(remote[stage])
        except (ValueError, RuntimeError, KeyError, OSError) as error:
            return "uncertain", str(error)
        if result.status in {"failed", "cancelled"}:
            return "failed" if result.status == "failed" else "cancelled", result.error_message
        if result.status != "success":
            return "running", result.progress_message
        artifacts = []
        for mime, path in result.outputs:
            kind = "model" if mime.startswith("model/") or Path(path).suffix.lower() in {".glb", ".gltf", ".fbx", ".blend"} else mime.split("/")[0]
            if kind in {"image", "video", "model", "audio"} and Path(path).is_file():
                payload = AssetDragPayload(kind, path, source="card_result", task_id=result.task_id,
                                           source_locations=result.source_locations)
                artifacts.append(json.loads(payload.to_bytes()))
        if not artifacts:
            return "needs_input", "The submitted task finished; download its results from generation history"
        record.assets = artifacts
        record.kind, record.status = "assets", "complete"
        self._ensure_result_store().save(record)
        if record.card_id in REFINEMENT_CARDS:
            return "needs_input", "Recovered refinement output. Review the model and retained version before continuing"
        return "completed", ""

    def recover_task_card(self, owner: dict, on_event: Callable[[TaskCardEvent], None],
                          validate: Callable[[], str]) -> bool:
        key = str(owner.get("execution_key", ""))
        if not key or key in self._task_casts or validate():
            return False
        records = [record for record in self._ensure_result_store().snapshot()
                   if record.origin.get("hero_task", {}).get("execution_key") == key
                   and "task_cast" in record.origin]
        if len(records) != 1:
            return False
        record = records[0]
        if any(record.origin["hero_task"].get(field) != owner.get(field) for field in ("job_id", "step_id", "session_id")):
            return False
        saved = dict(record.origin["task_cast"])
        saved["result_ids"] = tuple(saved.get("result_ids", ()))
        saved["artifacts"] = tuple(saved.get("artifacts", ()))
        event = TaskCardEvent(**saved)
        card = self.library.get_card(record.card_id) if self.library else None
        kind = record.origin.get("inputs", {}).get("kind", card.kind if card else "")
        cast = _TaskCast(dict(owner), None, on_event, validate, event, record.id, kind)
        if cast.kind == "agent" and record.status == "prepared" and record.id not in self._agent_charges and record.id not in self._agent_intents:
            session = self.app.agent_panel.service.get_session(record.session_id)
            if session is None or session.__dict__.get("_card_action_run_id") != record.id:
                record.status = "interrupted"
                record.error = "This request was interrupted. Verify its existing result before trying again"
                self._ensure_result_store().save(record)
                cast.event = event = replace(event, state="uncertain", reason=record.error)
        if cast.kind == "local" and event.state not in {"completed", "failed", "cancelled"}:
            cast.event = event = replace(event, state="uncertain", reason="Verify the existing scene result before continuing")
        self._task_casts[key] = cast
        on_event(event)
        self._poll_task_cards()
        return True

    def cancel_task_card(self, execution_key: str) -> bool:
        cast = self._task_casts.get(execution_key)
        if cast is None or cast.event.state in {"completed", "cancelled", "uncertain"}:
            return False
        record = self._ensure_result_store().records.get(cast.record_id)
        if cast.event.started and cast.kind == "generation" and record is not None:
            if not self.app.action_cards.service.cancel(record.task_id):
                return False
        elif cast.kind == "image_edit" and record is not None:
            handle = record.origin.get("image_edit_handle")
            if handle and not self.cancel_image_edit(handle):
                return False
            if not handle and (cast.event.started or record.status == "interrupted"):
                return False
            self._agent_charges.pop(record.id, None)
            self._agent_intents.pop(record.id, None)
            self._agent_approved.pop(record.id, None)
            record.status = "cancelled"
            self._ensure_result_store().save(record)
        elif cast.event.started and cast.kind == "agent" and record is not None:
            charge = self._agent_charges.pop(record.id, None)
            self._agent_intents.pop(record.id, None)
            if charge is None and record.status == "running":
                session = self.app.agent_panel.service.get_session(record.session_id)
                if session is None or session.__dict__.get("_card_action_run_id") != record.id:
                    return False
                self.app.agent_panel.service.stop(record.session_id)
            elif charge is None and record.status == "queued":
                service = self.app.agent_panel.service
                session = service.get_session(record.session_id)
                queued = next((item for item in session.queued_messages if item.get("card_action_id") == record.id), None) if session else None
                if queued is None or not service.revoke_queued_message(session.id, queued["id"]):
                    return False
            record.status = "cancelled"
            self._ensure_result_store().save(record)
        if cast.preparation is not None:
            self.release_task_preparation(cast.preparation)
            cast.preparation = None
        self._emit_task_event(cast, replace(cast.event, state="cancelled"))
        return True

    def retry_task_card(self, execution_key: str) -> bool:
        """Explicit repair retries the original engine, preserving partial work."""
        cast = self._task_casts.get(execution_key)
        if cast is None or cast.kind != "generation" or cast.event.state not in {"failed", "cancelled", "needs_input"} or cast.validate():
            return False
        record = self._ensure_result_store().records.get(cast.record_id)
        if record is None:
            return False
        service = self.app.action_cards.service
        task = service.get_task(record.task_id)
        if task is None or not task.engine.can_retry or not service.retry(record.task_id):
            return False
        self._emit_task_event(cast, replace(cast.event, state="pending", reason=""))
        return True

    def enqueue_owned_local(
        self, prepared: PreparedCardUse, owner: dict,
        on_complete: Callable[[LocalTaskOutcome], None],
        validate: Callable[[], str],
    ) -> bool:
        """Queue once; the host must persist its checkpoint before this call."""
        key = str(owner.get("execution_key", ""))
        if self._closed or not key or key in self._owned_local_keys:
            return False
        if prepared.card.kind != "local" or prepared.card.action_id != "add_camera" or prepared.request is None:
            return False
        prepared = replace(prepared, request=replace(prepared.request, execution_key=key))
        self._owned_local_keys.add(key)
        self._queue.append(("owned_local", prepared, dict(owner), on_complete, validate))
        self._redraw()
        return True

    def _process_owned_local(self, event: tuple) -> bool:
        if event[0] != "owned_local":
            return False
        _, prepared, owner, callback, validate = event
        started = False
        try:
            reason = (validate() or self._prepared_source_reason(prepared)
                      or request_reason(self.app.context, prepared.request))
            if reason:
                raise ValueError(reason)
            started = True
            result, record = self._use(
                prepared.card, prepared.scene, prepared.objects, prepared.target,
                prepared.cursor, prepared.request, execution_owner=owner,
            )
            outcome = LocalTaskOutcome(result, record, started=True)
        except Exception as error:
            outcome = LocalTaskOutcome(error=str(error), started=started)
            if not started:
                self._owned_local_keys.discard(str(owner["execution_key"]))
        # A failed callback must never trigger another native operation.
        callback(outcome)
        return True
