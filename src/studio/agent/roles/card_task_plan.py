"""Serial card checkpoints, shared by automatic and guided companion tasks.

This coordinates existing TaskJob records and card gateways. It owns neither
provider submission nor charging, and never infers scene success from prose.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import time
from typing import TYPE_CHECKING
from uuid import uuid4

from ....logger import logger
from ...cards.task_bridge import TaskCardEvent, _card_fingerprint
from ...cards.camera_view import capture_camera_view
from ...spaces.identity import OBJECT_ID_PROP, SCENE_ID_PROP, identity
from ...spaces.provenance import capture_source_locations
from ...spaces.store import cached_document_id
from .. import project_context
from .card_planning import MAX_STEPS, goal_card_ids, registered_plan
from .localization import active_locale
from .matcher import match_stage, score_role
from .models import RoleAssignment, StageRequirement, TaskJob, WorkflowPlan
from .presentation import hero_presentation
from .talents import role_talents

if TYPE_CHECKING:
    from ...cards.local_actions import LocalActionResult
    from ...cards.workspace import PreparedCardUse


_ACTIVE = frozenset({"preparing", "ready", "guiding", "pending", "running", "approval", "blocked", "paused", "partial", "uncertain"})
_IN_FLIGHT = frozenset({"pending", "running", "approval", "uncertain"})
_DONE = frozenset({"completed", "cancelled"})


def _planned(job: TaskJob | None) -> bool:
    return job is not None and job.card_task.get("schema") == 2


class CardPlanHostMixin:
    last_intent_error: str = ""

    def _reject_card_intent(self, reason: str) -> bool:
        self.last_intent_error = reason
        return False

    def select_task(self, job_id: str) -> bool:
        job = self._fresh(job_id)
        if (job is None or job.card_task.get("account_key") != self._account()
                or job.project_id != project_context.snapshot()[1]):
            return False
        key = (job.card_task["session_id"], job.card_task["account_key"])
        self.__dict__.setdefault("_task_view_overrides", {})[key] = job.id
        return True

    def current(self, session_id: str) -> TaskJob | None:
        key = (session_id, self._account())
        identifier = self.__dict__.get("_task_view_overrides", {}).get(key, "")
        selected = self._jobs.get(identifier)
        if selected is not None and selected.project_id == project_context.snapshot()[1]:
            return selected
        return super().current(session_id)

    def _active_for_session(self, session_id: str) -> TaskJob | None:
        return next((job for job in self.jobs_for_session(session_id) if job.status in _ACTIVE), None)

    def _load(self, *, refresh: bool = False) -> None:
        super()._load(refresh=refresh)
        candidates = self.__dict__.setdefault("_hero_candidate_cache", {})
        for job in self._jobs.values():
            if _planned(job) and job.id not in candidates:
                self._refresh_hero_candidates(job)

    def hero_candidates(self, job_id: str) -> tuple[dict, ...]:
        """Cached choices for draw; invitation never invents tool capability."""
        return tuple(deepcopy(self.__dict__.get("_hero_candidate_cache", {}).get(job_id, ())))

    def _refresh_hero_candidates(self, job: TaskJob) -> None:
        stage = job.current_stage
        if stage is None:
            return
        required = set(stage.required_tags)
        candidates: list[dict] = []
        for role in self.system.roles():
            if not role.enabled:
                continue
            states = tuple(state for state in self.system.role_states(role.id)
                           if not state.preferences.get("temporary_hero") or state.preferences.get("temporary_job_id") == job.id)
            for state in states or (None,):
                tags = set(role.routing_tags + role.stage_tags)
                if state is not None:
                    tags.update(tag for talent in role_talents(role, state) for tag in talent.routing_tags)
                missing = required-tags
                qualified = not missing and (not stage.required_slots or bool(set(stage.required_slots) & set(role.team_slots)))
                available = state is not None and self._executor_available(state.id, job.id)
                profile = hero_presentation(role, state, active_locale())
                reason = ("This template does not provide the step's required capabilities" if not qualified else
                          "This companion is busy; wait or explicitly invite a new instance" if not available else "Ready for this step")
                candidates.append(dict(role_id=role.id, state_id=state.id if state else "", title=profile.title,
                    name=profile.name, available=available, qualified=qualified, can_invite=not (required-set(role.routing_tags+role.stage_tags)),
                    reason=reason, missing_tags=sorted(missing)))
        candidates.sort(key=lambda item: (not item["qualified"], not item["available"], item["role_id"], item["state_id"]))
        self.__dict__.setdefault("_hero_candidate_cache", {})[job.id] = candidates

    def _executor_available(self, state_id: str, job_id: str = "") -> bool:
        if state_id in self.app.agent_panel.service.companion_reserved_state_ids():
            return False
        state = self.system.store.load_role_state(state_id)
        if state is None or (state.status not in {"available", "idle"} and state.current_job_id != job_id):
            return False
        active = self.system.get_job(state.current_job_id) if state.current_job_id else None
        return active is None or active.id == job_id or active.status not in _ACTIVE | {"queued"}

    def _automatic_assignment(self, stage: StageRequirement, job_id: str) -> RoleAssignment | None:
        roles = self.system.roles()
        states = tuple(state for role in roles for state in self.system.role_states(role.id)
                       if self._executor_available(state.id, job_id)
                       and (not state.preferences.get("temporary_hero") or state.preferences.get("temporary_job_id") == job_id))
        candidates = match_stage(roles, states, stage)
        if not candidates:
            return None
        candidate = candidates[0]
        return RoleAssignment(candidate.role.id, candidate.state.id, stage.id,
                              score=candidate.score, reasons=candidate.reasons)

    def _ensure_plan_executor(self, job: TaskJob, step: dict) -> bool:
        stage = job.current_stage
        if stage is None:
            return False
        role = self.system.registry.find_role(step["role_id"]) if step["role_id"] else None
        state = self.system.store.load_role_state(step["role_state_id"]) if step["role_state_id"] else None
        qualified = (role is not None and role.enabled and state is not None and state.role_id == role.id
                     and score_role(role, state, stage) is not None)
        if qualified and self._executor_available(state.id, job.id):
            step.pop("waiting_for_executor", None)
            return True
        if not step.get("explicit_executor"):
            assignment = self._automatic_assignment(stage, job.id)
            if assignment is not None:
                step.update(role_id=assignment.role_id, role_state_id=assignment.role_state_id)
                step.pop("waiting_for_executor", None)
                job.team = replace(job.team, assignments=tuple(item for item in job.team.assignments if item.stage_id != stage.id)
                                   + (assignment,))
                self._plan_event(job, "executor_matched", detail=assignment.role_id)
                return True
        reason = ("The selected hero is busy; wait for their current task to finish" if qualified else
                  "The selected hero does not provide this step's required capabilities" if step.get("explicit_executor") else
                  "No available hero provides this step's required capabilities")
        step["waiting_for_executor"] = qualified or any(item["qualified"] for item in self.hero_candidates(job.id))
        self._plan_block(job, reason, "preparing")
        return False

    def _scope_reason(self, job: TaskJob, *, allow_recovery: bool = False) -> str:
        reason = super()._scope_reason(job, allow_recovery=allow_recovery)
        if reason != "Wait for the conversation's current run to finish" or not _planned(job):
            return reason
        step = self._plan_step(job)
        if step is None or step["kind"] != "agent" or not step["submitted"]:
            return reason
        event = self.app.card_workspace.task_card_event(step["execution_key"])
        session = self.app.agent_panel.service.get_session(job.card_task["session_id"])
        if event is None or not event.result_ids or session.__dict__.get("_card_action_run_id") not in event.result_ids:
            return reason
        # The base checks account/project/scope before its busy check. Continue
        # scene and runtime checks while allowing this task's own Agent run.
        if self.app.agent_panel._session_id != session.id:
            return "Return to the task conversation before continuing"
        scene, data = self.app.context.scene, job.card_task
        if identity(scene, SCENE_ID_PROP) != data["scene_id"] or cached_document_id() != data["document_id"]:
            return "Return to the task's original scene before continuing"
        if not allow_recovery and (data["runtime_id"] != self._runtime_id or data["epoch"] != project_context.snapshot()[0]
                                   or data["scene_uid"] != int(scene.session_uid)):
            return "This task was interrupted; verify its existing result before creating a new task"
        return ""

    def _release_plan_preparation(self, job_id: str) -> None:
        preparation = self._plan_preparations.pop(job_id, None)
        if preparation is not None:
            self.app.card_workspace.release_task_preparation(preparation)

    def jobs_for_session(self, session_id: str) -> tuple[TaskJob, ...]:
        account = self._account()
        project = project_context.snapshot()[1]
        return tuple(sorted((job for job in self._jobs.values()
                             if job.card_task.get("session_id") == session_id
                             and job.card_task.get("account_key") == account and job.project_id == project),
                            key=lambda job: job.created_at, reverse=True))

    def current_step(self, job_id: str) -> dict:
        job = self._jobs.get(job_id)
        if not _planned(job):
            return deepcopy(job.card_task) if job is not None else {}
        steps = job.card_task["steps"]
        index = min(job.current_stage_index, len(steps)-1)
        return deepcopy(steps[index]) if steps else {}

    def task_summary(self, job_id: str) -> dict:
        job = self._jobs.get(job_id)
        if job is None:
            return {}
        data = job.card_task
        steps = data.get("steps", (data,))
        return dict(id=job.id, goal=job.goal, status=job.status, mode=data.get("mode", "auto"),
                    activity_key="companion:"+job.id, session_id=data.get("session_id", ""),
                    created_at=job.created_at, updated_at=job.updated_at,
                    finished_at=max((item.finished_at or 0 for item in job.checkpoints), default=0) if job.status in _DONE else 0,
                    source_locations=deepcopy(job.source_locations), settlement_notified=data.get("settlement_notified", False),
                    child_session_ids=list(dict.fromkeys(identifier for item in job.checkpoints for identifier in item.session_ids)),
                    pending_mode=data.get("pending_mode", ""), pause_requested=data.get("pause_requested", False),
                    current_stage_index=job.current_stage_index, current_step=self.current_step(job.id),
                    steps=deepcopy(list(steps)), team=[assignment.to_dict() for assignment in job.team.assignments],
                    completed_count=sum(step.get("status") == "completed" for step in steps) if _planned(job) else int(job.status=="completed"),
                    total=len(steps), artifacts=list(job.artifacts), result_ids=list(data.get("result_ids", ())),
                    temporary_hero_state_ids=list(data.get("temporary_hero_state_ids", ())),
                    events=deepcopy(data.get("events", ())), error=job.last_error, experience_awarded=data.get("experience_awarded", 0))

    def result_outputs(self, job_id: str) -> dict:
        job = self._fresh(job_id)
        if job is None or self.result_scope_reason(job_id):
            return {}
        identifiers = job.card_task.get("result_ids", ()) or (job.card_task.get("result_id", ""),)
        return self.app.card_workspace.resolve_task_outputs(TaskCardEvent("", "completed", result_ids=tuple(item for item in identifiers if item)))

    def activity_snapshot(self) -> tuple[dict, ...]:
        account = self._account()
        project = project_context.snapshot()[1]
        return tuple(self.task_summary(job.id) for job in self._jobs.values()
                     if job.card_task.get("account_key") == account and job.project_id == project)

    def try_prepare(self, text: str, session_id: str, mode: str = "", *, inputs: dict | None = None,
                    auto_start: bool = False) -> TaskJob | None:
        ids = goal_card_ids(text)
        if ids:
            self._load(refresh=True)
            active = self._active_for_session(session_id)
            if active is not None:
                self.select_task(active.id)
                return active
        # The old one-camera journal remains readable and executable. New
        # compound/card routes use schema 2; old histories are never rewritten.
        if ids == ("local:add_camera",) and inputs is None and not auto_start:
            job = super().try_prepare(text, session_id, mode)
            if job is not None:
                self.select_task(job.id)
            return job
        if not ids:
            return None
        return self.prepare_cards(ids, session_id, goal=text, mode=mode, inputs=inputs, auto_start=auto_start)

    def accept_card_intent(self, prepared: PreparedCardUse, *, job_id: str = "", step_id: str = "",
                           executor_hero_id: str = "", executor_state_id: str = "", auto_start: bool = False) -> bool:
        """Freeze a card intent; explicit execution starts through normal polling."""
        self.last_intent_error = ""
        workspace = self.app.card_workspace
        if self._closed:
            return self._reject_card_intent("The task workspace is closed")
        reason = workspace._prepared_source_reason(prepared)
        if reason:
            return self._reject_card_intent(reason)
        if prepared.card != workspace.library.get_card(prepared.card.id):
            return self._reject_card_intent("The card changed; use its current version")
        try:
            additions = registered_plan((prepared.card.id,), workspace.library, self.system)
        except ValueError as error:
            return self._reject_card_intent(str(error))
        if executor_hero_id or executor_state_id:
            role = self.system.registry.find_role(executor_hero_id)
            state = self.system.store.load_role_state(executor_state_id)
            if role is None or not role.enabled or state is None or state.role_id != role.id:
                return self._reject_card_intent("The selected hero instance is no longer available")
            try:
                self._ensure_executor_free(state.id, job_id)
            except ValueError as error:
                return self._reject_card_intent(str(error))
            if any(score_role(role, state, StageRequirement(item.id, item.title, item.goal,
                       required_tags=item.required_tags)) is None for item in additions):
                return self._reject_card_intent("This hero cannot use this card; choose a hero with the required capabilities")
        inputs = dict(object_uids=[int(obj.session_uid) for obj in prepared.objects],
                      source_locations=capture_source_locations(self.app.context, objects=prepared.objects, create=True))
        if prepared.card.kind == "local" and prepared.request is not None:
            inputs["cursor_location"] = list(prepared.request.cursor_location)
            if prepared.request.camera_view is not None:
                inputs["camera_view"] = prepared.request.camera_view.to_dict()
            inputs["local_request"] = {
                "action_id": prepared.request.action_id, "scene_uid": prepared.request.scene_uid,
                "object_uids": list(prepared.request.object_uids), "active_uid": prepared.request.active_uid,
                "cursor_location": list(prepared.request.cursor_location),
                "camera_view": prepared.request.camera_view.to_dict() if prepared.request.camera_view else None,
                "ground_members": list(prepared.request.ground_members), "ground_frame": prepared.request.ground_frame,
            }
        session_id = self.app.agent_panel._session_id
        self._load(refresh=True)
        job = self._fresh(job_id) if job_id else (self._active_for_session(session_id) or self.current(session_id))
        if job_id and job is None:
            return self._reject_card_intent("The task changed; use the current task")
        if job is None or job.status in _DONE | {"failed"}:
            try:
                job = self.prepare_cards((prepared.card.id,), session_id, goal=prepared.card.title, inputs=inputs,
                                         auto_start=auto_start, executor_hero_id=executor_hero_id,
                                         executor_state_id=executor_state_id)
            except ValueError as error:
                return self._reject_card_intent(str(error))
            if job is None:
                reason = ("Wait for the conversation's current run to finish" if self.app.agent_panel.service.is_running(session_id)
                          else "This conversation cannot accept the card; return to its original project and execution mode")
                return self._reject_card_intent(reason)
        else:
            if not _planned(job):
                return self._reject_card_intent("Finish or cancel the existing single-card task before adding another card")
            reason = self._scope_reason(job)
            if reason:
                return self._reject_card_intent(reason)
            if job.status == "uncertain":
                return self._reject_card_intent("The previous request is unresolved; check its result before adding another card")
            current = self._plan_step(job)
            if current is None or (step_id and step_id != current["id"]):
                return self._reject_card_intent("The task step changed; use the current step")
            offset = len(job.card_task["steps"])
            if offset + len(additions) > MAX_STEPS:
                return self._reject_card_intent("Split this workflow into at most sixteen steps")
            stages = list(job.workflow.stages)
            assignments = list(job.team.assignments)
            for item in additions:
                identifier = f"step-{len(stages)+1}"
                stage = StageRequirement(identifier, item.title, item.goal, required_tags=item.required_tags,
                    input_types=item.input_types, output_types=item.output_types, confirmation_required=item.confirmation_required)
                stages.append(stage)
                assignment = (RoleAssignment(executor_hero_id, executor_state_id, identifier) if executor_state_id
                              else self._automatic_assignment(stage, job.id))
                role_id, state_id = (assignment.role_id, assignment.role_state_id) if assignment else ("", "")
                if assignment is not None:
                    assignments.append(assignment)
                job.card_task["steps"].append(dict(id=identifier, card_id=item.card_id, title=item.title,
                    kind=item.kind, goal=item.goal, status="preparing", role_id=role_id, role_state_id=state_id,
                    attempt=0, execution_key="", backend_task_id="", inputs=dict(deepcopy(inputs), expected_output_types=list(item.output_types)), output={},
                    result_ids=[], artifacts=[], error="", executed_by="", started=False, submitted=False,
                    input_policy="frozen", preparation={}, verified=False, explicit_executor=bool(executor_state_id)))
                job.card_task["steps"][-1]["confirmation_required"] = item.confirmation_required
                if item.workflow_id:
                    job.card_task["steps"][-1]["inputs"]["workflow_stage"] = dict(workflow_id=item.workflow_id, stage_id=item.workflow_stage_id,
                                                                                definition=deepcopy(item.workflow_stage_definition))
                job.card_task["steps"][-1]["inputs"]["expected_card_fingerprint"] = _card_fingerprint(workspace.library.get_card(item.card_id))
            job.workflow = replace(job.workflow, stages=tuple(stages))
            job.team = replace(job.team, assignments=tuple(assignments))
            if auto_start and job.card_task["mode"] == "auto" and job.status != "paused" and not job.card_task["pause_requested"]:
                job.card_task.update(auto_start=True, auto_continue=True)
            self._plan_event(job, "card_added", detail=prepared.card.title)
            self._save(job)
        preparation = self._plan_preparations.get(job.id)
        if preparation is not None and preparation.prepared is not None and preparation.prepared.card.id == prepared.card.id:
            # Preserve input target and spending policy captured at mouse-down.
            frozen = replace(preparation.prepared, spending_policy=prepared.spending_policy,
                             target=prepared.target, cursor=prepared.cursor)
            self._plan_preparations[job.id] = replace(preparation, prepared=frozen)
        return True

    def prepare_cards(self, card_ids: tuple[str, ...] | list[str], session_id: str, *,
                      goal: str = "", mode: str = "", inputs: dict | None = None,
                      auto_start: bool = False, executor_hero_id: str = "",
                      executor_state_id: str = "") -> TaskJob | None:
        if self._closed:
            return None
        service = self.app.agent_panel.service
        session = service.get_session(session_id)
        epoch, project, _path = project_context.snapshot()
        if (session is None or session.project_id != project or session.kind != "chat"
                or session.training_scope_required or session.tool_scope or session.interaction_mode == "plan"
                or service.is_running(session_id) or self.app.agent_panel._session_id != session_id):
            return None
        self._load(refresh=True)
        previous = self._active_for_session(session_id)
        if previous is not None and previous.status in _ACTIVE:
            self.select_task(previous.id)
            return previous
        workspace = self.app.card_workspace
        if not workspace.initialized:
            workspace._initialize()
        plan = registered_plan(tuple(card_ids), workspace.library, self.system)
        selected_mode = mode if mode in {"auto", "guided"} else (
            "guided" if any(word in goal.lower() for word in ("教我", "带我", "teach me", "guide me")) else "auto")
        context = self.app.context
        objects = tuple(context.selected_objects)
        locations = capture_source_locations(context, objects=objects, create=True)
        if not locations:
            raise ValueError("The task scene identity is unavailable")
        initial = deepcopy(inputs or {})
        initial.setdefault("task_goal", goal)
        initial.setdefault("object_uids", [int(obj.session_uid) for obj in objects])
        initial.setdefault("source_locations", locations)
        initial.setdefault("cursor_location", list(context.scene.cursor.location))
        if any(item.card_id == "local:add_camera" for item in plan) and "camera_view" not in initial:
            initial["camera_view"] = capture_camera_view(context).to_dict()
        workflow = WorkflowPlan("cards-"+uuid4().hex, "Card task", goal or " → ".join(item.title for item in plan),
            tuple(StageRequirement(item.id, item.title, item.goal, required_tags=item.required_tags,
                                   input_types=item.input_types, output_types=item.output_types,
                                   confirmation_required=item.confirmation_required) for item in plan))
        job = self.system.mount_task(workflow.goal, workflow=workflow, project_id=project,
                                    auto_run=selected_mode=="auto", persist=False)
        assignments = {stage.id: assignment for stage in workflow.stages
                       if (assignment := self._automatic_assignment(stage, job.id)) is not None}
        # A card explicitly dropped on a portrait owns that executor. A hero
        # already present in the conversation is only a preferred lead: it
        # must not erase other specialists in a compound workflow.
        explicit_role_id = executor_hero_id
        explicit_state_id = executor_state_id
        if explicit_role_id:
            role = self.system.registry.find_role(explicit_role_id)
            state = (self.system.store.load_role_state(explicit_state_id) if explicit_state_id
                     else self.system.ensure_role_state(explicit_role_id))
            if role is None or not role.enabled or state is None or state.role_id != role.id:
                raise ValueError("The selected hero instance is no longer available")
            if state.preferences.get("temporary_hero"):
                raise ValueError("Keep this temporary companion before using them in another task")
            self._ensure_executor_free(state.id)
            if any(score_role(role, state, stage) is None for stage in workflow.stages):
                raise ValueError("The selected hero does not provide this step's required capabilities")
            assignments = {item.id: RoleAssignment(role.id, state.id, item.id,
                                                   reasons=("Explicit card recipient",)) for item in plan}
        elif session.role_id:
            role = self.system.registry.find_role(session.role_id)
            state = (self.system.store.load_role_state(session.role_state_id)
                     if session.role_state_id else
                     self.system.ensure_role_state(role.id) if role is not None and role.enabled else None)
            if (role is not None and role.enabled and state is not None
                    and state.role_id == role.id and not state.preferences.get("temporary_hero")
                    and self._executor_available(state.id, job.id)):
                for stage in workflow.stages:
                    candidate = score_role(role, state, stage)
                    if candidate is not None:
                        assignments[stage.id] = RoleAssignment(role.id, state.id, stage.id,
                            score=candidate.score, reasons=("Preferred conversation lead",))
                        break
        job.team = replace(job.team, assignments=tuple(assignments.values()))
        location = locations[0]
        steps = []
        for item in plan:
            assignment = assignments.get(item.id)
            steps.append(dict(id=item.id, card_id=item.card_id, title=item.title, kind=item.kind, goal=item.goal,
                status="preparing", role_id=assignment.role_id if assignment else "",
                role_state_id=assignment.role_state_id if assignment else "", attempt=0,
                execution_key="", backend_task_id="", inputs=dict(deepcopy(initial), expected_output_types=list(item.output_types)), output={}, result_ids=[],
                artifacts=[], error="", executed_by="", started=False, submitted=False,
                input_policy="previous" if len(steps) else "frozen", preparation={}, verified=False,
                explicit_executor=bool(explicit_role_id)))
            steps[-1]["confirmation_required"] = item.confirmation_required
            if item.workflow_id:
                steps[-1]["inputs"]["workflow_stage"] = dict(workflow_id=item.workflow_id, stage_id=item.workflow_stage_id,
                                                            definition=deepcopy(item.workflow_stage_definition))
            steps[-1]["inputs"]["expected_card_fingerprint"] = _card_fingerprint(workspace.library.get_card(item.card_id))
        job.source_locations = locations
        job.card_task = dict(schema=2, session_id=session_id, mode=selected_mode, pending_mode="", pause_requested=False,
            owner_host=self._host_id, runtime_id=self._runtime_id, epoch=epoch, account_key=self._account(),
            scene_uid=int(context.scene.session_uid), scene_id=location["scene_id"], document_id=location["document_id"],
            steps=steps, result_ids=[], temporary_hero_state_ids=[], events=[], settlement_notified=False,
            auto_start=bool(auto_start), auto_continue=bool(auto_start and selected_mode == "auto"),
            current_card_id=steps[0]["card_id"], card_id=steps[0]["card_id"],
            role_id=steps[0]["role_id"], role_state_id=steps[0]["role_state_id"])
        job.status = "preparing"
        self.__dict__.setdefault("_task_view_overrides", {}).pop((session_id, self._account()), None)
        self._save(job)
        self._plan_prepare(job)
        return job

    def _ensure_executor_free(self, state_id: str, job_id: str = "") -> None:
        if state_id in self.app.agent_panel.service.companion_reserved_state_ids():
            raise ValueError("The selected hero is busy; wait for their current task to finish")
        state = self.system.store.load_role_state(state_id)
        if state is None:
            raise ValueError("The selected hero instance is no longer available")
        active = self.system.get_job(state.current_job_id) if state.current_job_id else None
        if ((state.status == "working" and state.current_job_id != job_id)
                or (active is not None and active.id != job_id and active.status in {"queued", "running"})):
            raise ValueError("The selected hero is busy; wait for their current task to finish")

    def _plan_step(self, job: TaskJob) -> dict | None:
        steps = job.card_task["steps"]
        return steps[job.current_stage_index] if job.current_stage_index < len(steps) else None

    def _plan_event(self, job: TaskJob, kind: str, *, detail: str = "") -> None:
        step = self._plan_step(job)
        entry = dict(id=uuid4().hex, kind=kind, step_id=step["id"] if step else "", at=time.time(),
                     role_id=step["role_id"] if step else "", role_state_id=step["role_state_id"] if step else "",
                     detail=str(detail)[:2000])
        events = job.card_task["events"]
        if events and all(events[-1].get(key)==entry[key] for key in ("kind", "step_id", "detail")):
            return
        events.append(entry)
        del events[:-128]

    def _plan_working(self, job: TaskJob, step: dict, working: bool) -> None:
        state = self.system.store.load_role_state(step["role_state_id"])
        if state is None or (state.current_job_id and state.current_job_id != job.id):
            return
        state.status, state.current_job_id = ("working", job.id) if working else ("available", "")
        self.system.store.save_role_state(state)

    def _settle_completed_steps(self, job_id: str) -> None:
        """Persist observed completion rewards once, independently of quality."""
        with self.system.store.transaction():
            job = self._fresh(job_id)
            if job is None or job.card_task.get("account_key") != self._account():
                return
            data = job.card_task
            if not _planned(job):
                return
            changed = False
            for step in data["steps"]:
                if (step["status"] != "completed" or not step["verified"] or step["kind"] in {"prompt", "preset", "manual"}
                        or not step["result_ids"] or step.get("settled_event_id")):
                    continue
                key = "experience-"+hashlib.sha256((job.id+":"+step["id"]+":"+step["execution_key"]).encode()).hexdigest()
                stage = next(item for item in job.workflow.stages if item.id == step["id"])
                event = self.system.settle_stage(job, stage_id=step["id"], role_state_id=step["role_state_id"],
                    outcome="accepted", quality=0, reviewer_confidence=0, difficulty=0,
                    capability_tags=stage.required_tags, evidence=step["result_ids"], summary=step["title"],
                    event_id=key, reason="verified_card_completion", completion_experience=5)
                step.update(settled_event_id=event.id, experience_awarded=event.completion_experience)
                changed = True
            if changed:
                data["experience_awarded"] = sum(step.get("experience_awarded", 0) for step in data["steps"])
                self._save(job)

    def _save_finished_plan(self, job: TaskJob) -> None:
        self._save(job)
        try:
            self._settle_completed_steps(job.id)
        except OSError:
            logger.exception("Could not save card completion experience; the reward journal can recover it")

    def _complete(self, job: TaskJob, result: LocalActionResult, record_id: str = "") -> bool:
        if record_id and job.card_task.get("submitted"):
            job.card_task["completion_experience_pending"] = True
        accepted = super()._complete(job, result, record_id)
        if not accepted or not record_id or not job.card_task.get("submitted"):
            return accepted
        try:
            self._settle_camera_completion(job.id)
        except OSError:
            logger.exception("Could not save camera completion experience; its journal will recover it")
        return True

    def _settle_camera_completion(self, job_id: str) -> None:
        with self.system.store.transaction():
            fresh = self._fresh(job_id)
            if (fresh is None or fresh.status != "completed" or fresh.card_task.get("settled_event_id")
                    or not fresh.card_task.get("completion_experience_pending") or fresh.card_task.get("account_key") != self._account()):
                return
            key = "experience-"+hashlib.sha256((job_id+":add_camera:"+fresh.card_task["execution_key"]).encode()).hexdigest()
            event = self.system.settle_stage(fresh, stage_id="add_camera", role_state_id=fresh.card_task["role_state_id"],
                outcome="accepted", quality=0, reviewer_confidence=0, difficulty=0, evidence=(fresh.card_task["result_id"],),
                summary="Created camera", event_id=key, reason="verified_card_completion", completion_experience=5)
            fresh.card_task.update(settled_event_id=event.id, experience_awarded=event.completion_experience, completion_experience_pending=False)
            self._save(fresh)

    def _plan_block(self, job: TaskJob, reason: str, status: str = "blocked") -> None:
        step = self._plan_step(job)
        target_status = "partial" if job.artifacts and status in {"blocked", "failed"} else status
        if job.status == target_status and job.last_error == reason and step is not None and step["status"] == status:
            return
        if step is not None:
            step.update(error=reason, status=status)
            checkpoint = job.checkpoint_for(step["id"])
            checkpoint.status, checkpoint.error = status, reason
        job.status = target_status
        job.last_error = reason
        self._plan_event(job, status, detail=reason)
        self._save(job)

    def _plan_prepare(self, job: TaskJob) -> bool:
        step = self._plan_step(job)
        if step is None:
            return False
        self._refresh_hero_candidates(job)
        reason = self._scope_reason(job)
        if reason:
            self._plan_block(job, reason)
            return False
        if not self._ensure_plan_executor(job, step):
            return False
        if step["kind"] == "manual":
            step["status"] = "manual"
            job.status = "guiding"
            self._save(job)
            return True
        self._release_plan_preparation(job.id)
        frozen = deepcopy(step["inputs"])
        if step["input_policy"] == "previous" and job.current_stage_index:
            previous = job.card_task["steps"][job.current_stage_index-1]
            output = self.app.card_workspace.resolve_task_outputs(TaskCardEvent("", "completed",
                result_ids=tuple(previous["result_ids"]), artifacts=tuple(previous["artifacts"]), output=previous["output"]))
            frozen.update(result_ids=list(previous["result_ids"]), artifacts=deepcopy(output.get("artifacts", [])),
                          text=output.get("text", ""))
            if output.get("object_uids"):
                frozen["object_uids"] = list(output["object_uids"])
            elif output.get("artifacts"):
                frozen["object_uids"] = []
        if step["preparation"]:
            frozen["snapshot"] = deepcopy(step["preparation"])
        if step["kind"] in {"prompt", "preset"}:
            frozen["apply_inputs"] = True
        expected = set(frozen.get("object_uids", ()))
        objects = tuple(obj for obj in self.app.context.scene.objects if int(obj.session_uid) in expected)
        if expected and len(objects) != len(expected):
            self._plan_block(job, "The source objects changed; choose task inputs again", "preparing")
            return False
        preparation = self.app.card_workspace.prepare_task_card(step["card_id"], session_id=job.card_task["session_id"],
                                                               objects=objects, inputs=deepcopy(frozen))
        step["preparation"] = deepcopy(preparation.snapshot)
        self._plan_preparations[job.id] = preparation
        if preparation.state != "ready":
            self._plan_block(job, preparation.reason, "preparing" if preparation.state=="needs_input" else "blocked")
            return False
        step.update(status="guiding" if job.card_task["mode"]=="guided" or step["kind"] in {"prompt", "preset"} else "ready", error="")
        job.status, job.last_error = step["status"], ""
        job.card_task.update(card_id=step["card_id"], current_card_id=step["card_id"],
                             role_id=step["role_id"], role_state_id=step["role_state_id"])
        self._plan_event(job, "prepared")
        self._save(job)
        return True

    def apply_direction(self, job_id: str, text: str) -> bool:
        """Apply creative guidance only to gateways that actually consume it."""
        job = self._fresh(job_id)
        if not _planned(job) or job.status in _DONE or self._scope_reason(job, allow_recovery=True) or not text.strip():
            return False
        changed = False
        for step in job.card_task["steps"][job.current_stage_index:]:
            if not step["submitted"] and step["kind"] in {"generation", "agent"}:
                step["inputs"]["creative_direction"] = text.strip()[:4000]
                step["preparation"] = {}
                changed = True
        if changed:
            self._plan_event(job, "direction_changed", detail=text.strip()[:4000])
            self._save(job)
            current = self._plan_step(job)
            if current["kind"] in {"generation", "agent"} and not current["submitted"] and job.status != "paused":
                self._plan_prepare(job)
        return changed

    def supply_inputs(self, job_id: str, inputs: dict | None = None) -> bool:
        job = self._fresh(job_id)
        if not _planned(job) or job.status not in {"preparing", "blocked", "partial", "ready", "guiding", "paused"}:
            return False
        step = self._plan_step(job)
        if step is None or step["submitted"]:
            return False
        reason = self._scope_reason(job, allow_recovery=True)
        if reason:
            self._plan_block(job, reason)
            return False
        if inputs is None:
            context = self.app.context
            objects = tuple(context.selected_objects)
            inputs = dict(object_uids=[int(obj.session_uid) for obj in objects],
                          source_locations=capture_source_locations(context, objects=objects, create=True))
        paused = job.status == "paused"
        step["inputs"].update(deepcopy(inputs))
        step["input_policy"] = "frozen"
        step["preparation"] = {}
        job.card_task.update(runtime_id=self._runtime_id, epoch=project_context.snapshot()[0],
                             scene_uid=int(self.app.context.scene.session_uid), owner_host=self._host_id)
        self._plan_event(job, "inputs_updated")
        prepared = self._plan_prepare(job)
        if paused and prepared:
            job.status = "paused"
            self._save(job)
        return prepared

    def enqueue_run(self, job_id: str, *, by_user: bool = False, automatic: bool = False) -> bool:
        job = self._fresh(job_id)
        if not _planned(job):
            return super().enqueue_run(job_id, by_user=by_user)
        if self._closed or job.status not in {"ready", "guiding"}:
            return False
        step = self._plan_step(job)
        if step is None or step["kind"]=="manual" or step["submitted"] or (step["kind"] in {"prompt", "preset"} and not by_user):
            return False
        if automatic and step.get("confirmation_required"):
            return False
        reason = self._scope_reason(job)
        if reason:
            self._plan_block(job, reason)
            return False
        self._refresh_hero_candidates(job)
        if not self._ensure_plan_executor(job, step):
            return False
        try:
            self._ensure_executor_free(step["role_state_id"], job.id)
            if step["kind"] in {"agent", "image_edit"}:
                self.app.agent_panel.service.activate_role(job.card_task["session_id"], step["role_id"], step["role_state_id"])
        except ValueError as error:
            self._plan_block(job, str(error), "preparing")
            return False
        if job.id not in self._plan_preparations and not self._plan_prepare(job):
            return False
        preparation = self._plan_preparations[job.id]
        step["attempt"] += 1
        key = job.id+":"+step["id"]+":"+str(step["attempt"])
        step.update(execution_key=key, submitted=True, executed_by="user" if by_user else "hero", status="pending")
        job.card_task.update(dispatch_host=self._host_id, auto_continue=not by_user and job.card_task["mode"]=="auto")
        job.status = "pending"
        checkpoint = job.checkpoint_for(step["id"])
        checkpoint.status, checkpoint.attempt, checkpoint.started_at = "pending", step["attempt"], time.time()
        self._plan_event(job, "queued")
        self._save(job)
        owner = dict(job_id=job.id, step_id=step["id"], execution_key=key, session_id=job.card_task["session_id"],
                     executor_hero_id=step["role_id"], executor_state_id=step["role_state_id"], mode=job.card_task["mode"],
                     attempt=step["attempt"], executed_by=step["executed_by"],
                     account_key=job.card_task["account_key"], source_locations=deepcopy(job.source_locations))

        def validate() -> str:
            fresh = self._fresh(job.id)
            active = self._plan_step(fresh) if _planned(fresh) else None
            if (self._closed or active is None or active["execution_key"] != key
                    or fresh.status in _DONE or fresh.card_task.get("dispatch_host") != self._host_id):
                return "The task changed before the card ran"
            return self._scope_reason(fresh)

        accepted = self.app.card_workspace.enqueue_task_card(preparation, owner,
                    lambda event: self._plan_receive(job.id, step["id"], event), validate)
        if not accepted:
            step["submitted"] = False
            self._plan_block(job, "The card could not be queued; check its preparation")
            return False
        self._plan_pending.add(job.id)
        # The gateway owns and releases the retained snapshot after enqueue.
        self._plan_preparations.pop(job.id, None)
        return True

    def _plan_receive(self, job_id: str, step_id: str, event: TaskCardEvent) -> None:
        job = self._fresh(job_id)
        if not _planned(job):
            return
        step = next((value for value in job.card_task["steps"] if value["id"]==step_id), None)
        if step is None or step["execution_key"] != event.execution_key or step["status"]=="completed":
            return
        if job.status == "cancelled" and event.state != "completed":
            return
        signature = [event.state, event.reason, event.backend_task_id, list(event.result_ids), bool(event.started),
                     deepcopy(event.output), deepcopy(list(event.artifacts))]
        if step.get("last_event") == signature and event.state in {"pending", "running", "approval", "failed", "cancelled", "uncertain"}:
            return
        step["last_event"] = signature
        step.update(started=bool(step["started"] or event.started), backend_task_id=event.backend_task_id or step["backend_task_id"],
                    error=event.reason)
        if event.result_ids:
            step["result_ids"] = list(event.result_ids)
        if event.output or event.artifacts:
            step.update(output=deepcopy(event.output), artifacts=list(event.artifacts))
        if event.state != "completed" and (event.artifacts or any(event.output.get(key) for key in ("objects", "text", "artifacts"))):
            for identifier in event.result_ids:
                if identifier not in job.card_task["result_ids"]:
                    job.card_task["result_ids"].append(identifier)
                if identifier not in job.artifacts:
                    job.artifacts.append(identifier)
        if event.state in {"pending", "running", "approval"}:
            self._plan_working(job, step, True)
            step["status"] = event.state
            job.status = event.state
            self._plan_event(job, event.state, detail=event.reason)
            self._save(job)
            return
        self._plan_pending.discard(job.id)
        if event.state != "uncertain":
            self._plan_working(job, step, False)
        if event.state == "completed":
            output = deepcopy(event.output)
            if not event.result_ids and not event.artifacts:
                self._plan_block(job, "The card finished without a verifiable result", "uncertain")
                return
            step.update(result_ids=list(event.result_ids), artifacts=list(event.artifacts), output=output,
                        verified=True, status="completed", error="")
            self._finish_plan_step(job, step)
            return
        if event.state == "needs_input" and not event.started:
            step["submitted"] = False
            self._plan_block(job, event.reason, "preparing")
        elif event.state == "needs_input" and event.started:
            step.update(output=deepcopy(event.output), result_ids=list(event.result_ids), artifacts=list(event.artifacts),
                        review_required=True, status="review")
            job.status, job.last_error = "guiding", event.reason
            self._plan_event(job, "review_required", detail=event.reason)
            self._save(job)
        elif event.state == "cancelled":
            step["status"] = "cancelled"
            job.status = "cancelled"
            self._plan_event(job, "cancelled", detail=event.reason)
            self._save(job)
        else:
            self._plan_block(job, event.reason or "The card needs attention", event.state if event.state in {"failed", "uncertain"} else "blocked")

    def _finish_plan_step(self, job: TaskJob, step: dict) -> None:
        checkpoint = job.checkpoint_for(step["id"])
        checkpoint.status, checkpoint.error, checkpoint.finished_at = "completed", "", time.time()
        identifiers = list(step["result_ids"])
        if step["kind"] == "manual":
            identifiers.append("user-confirmation:"+job.id+":"+step["id"])
        checkpoint.artifacts = tuple(identifiers)
        checkpoint.output_summary = str(step["output"].get("summary", step["title"]))
        for identifier in identifiers:
            if identifier not in job.artifacts:
                job.artifacts.append(identifier)
        for identifier in step["result_ids"]:
            if identifier not in job.card_task["result_ids"]:
                job.card_task["result_ids"].append(identifier)
        self._plan_event(job, "step_completed", detail=checkpoint.output_summary)
        job.current_stage_index += 1
        self._release_plan_preparation(job.id)
        data = job.card_task
        if data.get("cancel_requested"):
            job.status, job.last_error = "cancelled", "Stopped after the completed step; its result is retained"
            data["auto_continue"] = False
            self._plan_event(job, "cancelled", detail=job.last_error)
            self._save_finished_plan(job)
            return
        if data["pending_mode"]:
            data["mode"], data["pending_mode"] = data["pending_mode"], ""
            job.auto_run = data["mode"]=="auto"
        if job.current_stage_index >= len(data["steps"]):
            job.status, job.last_error = "completed", ""
            data["auto_continue"] = False
            self._plan_event(job, "completed")
            self._save_finished_plan(job)
            return
        if data["pause_requested"]:
            data["pause_requested"] = False
            job.status = "paused"
            data["auto_continue"] = False
            self._plan_event(job, "paused")
            self._save_finished_plan(job)
            return
        self._save_finished_plan(job)
        self._plan_prepare(job)

    def confirm_manual(self, job_id: str, note: str) -> bool:
        job = self._fresh(job_id)
        if not _planned(job) or self._scope_reason(job):
            return False
        step = self._plan_step(job)
        if step is None or (step["kind"] != "manual" and not step.get("review_required")) or not str(note).strip():
            return False
        step.update(status="completed", verified=False, review_required=False,
                    output=dict(step["output"], summary=str(note).strip(), verification="user_confirmation"))
        if step["kind"] == "manual":
            step["executed_by"] = "user"
        self._finish_plan_step(job, step)
        return True

    def set_mode(self, job_id: str, mode: str) -> bool:
        job = self._fresh(job_id)
        if not _planned(job):
            return super().set_mode(job_id, mode)
        if mode not in {"auto", "guided"} or job.status in _DONE or self._scope_reason(job, allow_recovery=True):
            return False
        if job.status in _IN_FLIGHT:
            job.card_task["pending_mode"] = mode
        else:
            job.card_task["mode"] = mode
            job.auto_run = mode=="auto"
            if job.status in {"ready", "guiding"}:
                job.status = "guiding" if mode=="guided" or self._plan_step(job)["kind"] in {"prompt", "preset"} else "ready"
                self._plan_step(job)["status"] = job.status
        self._save(job)
        return True

    def pause(self, job_id: str) -> bool:
        job = self._fresh(job_id)
        if not _planned(job) or job.status not in _ACTIVE or self._scope_reason(job, allow_recovery=True):
            return False
        if job.status in _IN_FLIGHT:
            job.card_task["pause_requested"] = True
        else:
            job.status = "paused"
            job.card_task["auto_continue"] = False
            self._plan_event(job, "paused")
        self._save(job)
        return True

    def resume(self, job_id: str) -> bool:
        job = self._fresh(job_id)
        if not _planned(job):
            return super().retry(job_id)
        if job.status != "paused":
            return False
        job.card_task["pause_requested"] = False
        step = self._plan_step(job)
        if step is not None and step["submitted"]:
            self._save(job)
            return self.retry(job_id)
        reason = self._scope_reason(job)
        if reason:
            self._plan_block(job, reason)
            return False
        job.card_task["auto_continue"] = bool(job.card_task.get("auto_start") and job.card_task["mode"] == "auto")
        return self._plan_prepare(job)

    def advance(self, job_id: str) -> bool:
        return self.enqueue_run(job_id)

    def retry(self, job_id: str) -> bool:
        job = self._fresh(job_id)
        if not _planned(job):
            return super().retry(job_id)
        step = self._plan_step(job)
        if step is None or job.status not in {"preparing", "blocked", "failed", "partial", "uncertain", "paused"}:
            return False
        reason = self._scope_reason(job, allow_recovery=True)
        if reason:
            self._plan_block(job, reason)
            return False
        if step["submitted"]:
            owner = dict(job_id=job.id, step_id=step["id"], execution_key=step["execution_key"],
                         session_id=job.card_task["session_id"], attempt=step["attempt"])
            event = self.app.card_workspace.task_card_event(step["execution_key"])
            if event is None:
                self.app.card_workspace.recover_task_card(owner,
                    lambda event: self._plan_receive(job.id, step["id"], event),
                    lambda: self._scope_reason(job, allow_recovery=True))
                event = self.app.card_workspace.task_card_event(step["execution_key"])
            if event is not None and event.state in {"pending", "running", "approval", "completed"}:
                self._plan_receive(job.id, step["id"], event)
                return True
            if event is None or event.state not in {"failed", "cancelled", "needs_input"} or (event.state=="needs_input" and event.started):
                self._plan_block(job, "The previous request is unresolved; check its result before retrying", "uncertain")
                return False
            if step["kind"] == "generation" and event.started:
                if self.app.card_workspace.retry_task_card(step["execution_key"]):
                    self._plan_pending.add(job.id)
                    return True
                self._plan_block(job, "Review the existing generation result and repair its original request before retrying")
                return False
            if step["kind"] == "image_edit" and event.started:
                self._plan_block(job, "Review the existing image edit in its document before creating another request", "uncertain")
                return False
            # Only a definitive terminal gateway outcome permits another
            # explicit attempt. An interrupted submission is never replayed.
            step.update(submitted=False, started=False, preparation={}, last_event=[])
        reason = self._scope_reason(job)
        if reason:
            self._plan_block(job, reason)
            return False
        return self._plan_prepare(job)

    def cancel(self, job_id: str) -> bool:
        job = self._fresh(job_id)
        if not _planned(job):
            return super().cancel(job_id)
        if job.status not in _ACTIVE | {"failed"} or self._scope_reason(job, allow_recovery=True):
            return False
        step = self._plan_step(job)
        if step and step["submitted"] and step["status"] in _IN_FLIGHT:
            job.card_task["cancel_requested"] = True
            self._save(job)
            return self.app.card_workspace.cancel_task_card(step["execution_key"])
        job.status = "cancelled"
        self._release_plan_preparation(job.id)
        if step:
            step["status"] = "cancelled"
        self._plan_event(job, "cancelled")
        self._save(job)
        return True

    def replace_executor(self, job_id: str, role_id: str, state_id: str) -> bool:
        job = self._fresh(job_id)
        if not _planned(job) or job.status in _DONE or self._scope_reason(job, allow_recovery=True):
            return False
        role, state = self.system.registry.find_role(role_id), self.system.store.load_role_state(state_id)
        if role is None or not role.enabled or state is None or state.role_id != role.id:
            return False
        step = self._plan_step(job)
        index = job.current_stage_index + int(bool(step and step["submitted"]))
        if index >= len(job.card_task["steps"]):
            return False
        if any(score_role(role, state, stage) is None for stage in job.workflow.stages[index:]):
            return False
        self._ensure_executor_free(state_id, job.id)
        for item in job.card_task["steps"][index:]:
            item.update(role_id=role.id, role_state_id=state.id, explicit_executor=True)
        job.team = replace(job.team, assignments=tuple(RoleAssignment(item["role_id"], item["role_state_id"], item["id"])
                            for item in job.card_task["steps"] if item["role_state_id"]))
        self._plan_event(job, "executor_selected", detail=role.id)
        self._save(job)
        if index == job.current_stage_index and job.status=="preparing":
            self._plan_prepare(job)
        return True

    def add_temporary_hero(self, job_id: str, source_role_id: str) -> str:
        job = self._fresh(job_id)
        if not _planned(job) or job.status not in {"preparing", "ready", "guiding", "blocked", "paused"} or self._scope_reason(job):
            return ""
        self._refresh_hero_candidates(job)
        if not any(item["role_id"]==source_role_id and item["can_invite"] for item in self.hero_candidates(job.id)):
            return ""
        state = self.system.create_temporary_hero(job.id, source_role_id)
        if state.id not in job.card_task["temporary_hero_state_ids"]:
            job.card_task["temporary_hero_state_ids"].append(state.id)
            self._save(job)
        return state.id if self.replace_executor(job.id, source_role_id, state.id) else ""

    def verify_guided(self, job_id: str) -> bool:
        job = self._fresh(job_id)
        if not _planned(job):
            return super().verify_guided(job_id)
        # A manual step needs an explicit note; native card steps are checked by
        # the same card gateway rather than guessing from changed selections.
        return self.retry(job_id)

    def verify_result(self, job_id: str) -> bool:
        job = self._fresh(job_id)
        if not _planned(job):
            return super().verify_result(job_id)
        if self._scope_reason(job, allow_recovery=True):
            return False
        ok, verified = True, False
        for step in job.card_task["steps"]:
            if step["status"] != "completed" or not step["execution_key"]:
                continue
            owner = dict(job_id=job.id, step_id=step["id"], execution_key=step["execution_key"],
                         session_id=job.card_task["session_id"])
            event = self.app.card_workspace.task_card_event(step["execution_key"])
            if event is None:
                self.app.card_workspace.recover_task_card(owner, lambda _event: None,
                    lambda: self._scope_reason(job, allow_recovery=True))
                event = self.app.card_workspace.task_card_event(step["execution_key"])
            valid = event is not None and event.state == "completed" and bool(event.result_ids or event.artifacts)
            if valid and step["kind"] == "local":
                outputs = self.app.card_workspace.resolve_task_outputs(event)
                records = outputs.get("objects", [])
                valid = bool(records) and all(record.get("document_id")==job.card_task["document_id"]
                    and record.get("scene_id")==job.card_task["scene_id"] and any(identity(obj, OBJECT_ID_PROP)==record.get("object_id")
                    for obj in self.app.context.scene.objects) for record in records)
            verified = verified or valid
            ok = ok and valid
        return ok and verified

    def result_scope_reason(self, job_id: str) -> str:
        job = self._fresh(job_id)
        if not _planned(job):
            return super().result_scope_reason(job_id)
        return self._scope_reason(job, allow_recovery=True)

    def poll(self) -> None:
        # Schema-1 polling remains in the base. It must not apply its camera
        # checkpoint to schema-2 jobs, which have their own persisted steps.
        super().poll()
        now = time.monotonic()
        if self._closed or now < self.__dict__.get("_plan_next_poll", 0):
            return
        self._plan_next_poll = now + .25
        for cached in tuple(self._jobs.values()):
            if not _planned(cached):
                if cached.status=="completed" and cached.card_task.get("completion_experience_pending"):
                    try:
                        self._settle_camera_completion(cached.id)
                    except OSError:
                        logger.exception("Could not recover camera completion experience")
                continue
            if (cached.card_task.get("account_key") == self._account() and any(step.get("verified") and step["status"]=="completed"
                    and step["kind"] not in {"prompt", "preset", "manual"} and not step.get("settled_event_id")
                    for step in cached.card_task["steps"])):
                try:
                    self._settle_completed_steps(cached.id)
                except OSError:
                    logger.exception("Could not recover card completion experience")
            if cached.card_task.get("runtime_id") != self._runtime_id and cached.status in {"pending", "running", "approval"}:
                if cached.card_task.get("account_key") == self._account() and cached.project_id == project_context.snapshot()[1]:
                    interrupted = self._fresh(cached.id)
                    if _planned(interrupted):
                        self._plan_block(interrupted, "Task interrupted; query the existing card run before continuing", "uncertain")
                continue
            if cached.card_task.get("owner_host") != self._host_id:
                continue
            job = self._fresh(cached.id)
            if not _planned(job):
                continue
            step = self._plan_step(job)
            if step is None or job.status in _DONE:
                continue
            if step["submitted"] and step["status"] in _IN_FLIGHT:
                event = self.app.card_workspace.task_card_event(step["execution_key"])
                if event is not None:
                    self._plan_receive(job.id, step["id"], event)
            elif (job.status == "preparing" and step.get("waiting_for_executor")
                  and job.card_task.get("auto_continue") and not job.card_task["pause_requested"]):
                self._plan_prepare(job)
            elif (job.status == "ready" and job.card_task["mode"]=="auto"
                  and job.card_task["auto_continue"] and not job.card_task["pause_requested"]):
                self.enqueue_run(job.id, automatic=True)

    def close(self) -> None:
        for job_id in tuple(self._plan_pending):
            job = self._fresh(job_id)
            if _planned(job) and job.status in _IN_FLIGHT:
                self._plan_block(job, "Task interrupted; query the existing card run before continuing", "uncertain")
        self._plan_pending.clear()
        for job_id in tuple(self._plan_preparations):
            self._release_plan_preparation(job_id)
        super().close()


__all__ = ["CardPlanHostMixin"]
