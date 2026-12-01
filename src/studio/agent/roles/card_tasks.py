"""Finite, observed local-card tasks on the existing durable role job model.

The first route adds one camera from a frozen 3D viewport. Complex requests remain
with Genesis. Rendering reads cached jobs; preparation and polling run only on
the Studio main-thread action queue. No provider or second task runner is used.
"""
from __future__ import annotations

from dataclasses import replace
from copy import deepcopy
import re
import time
from typing import TYPE_CHECKING
from uuid import uuid4

from ....logger import logger
from ...cards.local_actions import LocalActionRequest, LocalActionResult, TASK_EXECUTION_PROP, request_reason
from ...cards.camera_view import (CameraViewSnapshot, CameraViewError, LEGACY_VIEW_REQUIRED,
                                 capture_camera_view, camera_matches_view)
from ...cards.task_bridge import LocalTaskOutcome
from ...spaces.identity import OBJECT_ID_PROP, SCENE_ID_PROP, identity
from ...spaces.provenance import capture_source_locations
from ...spaces.store import cached_document_id
from .. import project_context
from .models import RoleAssignment, StageRequirement, TaskJob, WorkflowPlan
from .card_planning import goal_card_ids
from .card_task_plan import CardPlanHostMixin

if TYPE_CHECKING:
    from ...cards.workspace import PreparedCardUse
    from ...gui.app.app import App
    from .manager import RoleSystem


_RUNTIME_ID = uuid4().hex
_STORE_REVISIONS: dict[str, int] = {}
_CAMERA_ZH = re.compile(
    r"^(?:(?:请|麻烦)(?:你)?)?(?:(?:帮我|给我|教我|带我)(?:在(?:当前)?场景(?:中|里))?|在(?:当前)?场景(?:中|里))?"
    r"(?:创建|添加|新建)(?:一个|一台|一架|个)?(?:相机|摄像机)(?:吧)?[。！!]?$")
_CAMERA_EN = re.compile(
    r"^(?:please )?(?:(?:help me|teach me to|guide me to) )?(?:add|create) (?:a|one) camera"
    r"(?: (?:in|to) (?:the )?(?:current )?scene)?[.!]?$", re.IGNORECASE)
_OPEN = frozenset({"preparing", "ready", "guiding", "running", "blocked", "paused"})


def recognize_goal(text: str) -> bool:
    """Full sentence matching intentionally rejects extra requirements."""
    value = str(text or "").strip()
    return bool(_CAMERA_ZH.fullmatch(value) or _CAMERA_EN.fullmatch(value) or goal_card_ids(value))


def preferred_mode(text: str) -> str:
    value = str(text or "").lower()
    return "guided" if any(word in value for word in ("教我", "带我", "teach me", "guide me")) else "auto"


class LocalCardTaskHost:
    def __init__(self, app: App) -> None:
        self.app = app
        self._jobs: dict[str, TaskJob] = {}
        self._sessions: dict[tuple[str, str], str] = {}
        self._prepared: dict[str, PreparedCardUse] = {}
        self._loaded = False
        self._closed = False
        self._next_poll = 0.0
        self._host_id = uuid4().hex
        self._pending: set[str] = set()
        self._revision = -1
        self._runtime_id = _RUNTIME_ID
        self._plan_preparations: dict = {}
        self._plan_pending: set[str] = set()

    @property
    def system(self) -> RoleSystem:
        return self.app.agent_panel.service.role_system

    def _account(self) -> str:
        return str(self.app.card_workspace._agent_account_key() or "guest")

    def _store_key(self) -> str:
        return str(self.system.store.jobs_root)

    def _cache(self, job: TaskJob) -> TaskJob:
        current = self._jobs.get(job.id)
        if current is not None and current is not job:
            current.__dict__.update(job.__dict__)
            job = current
        self._jobs[job.id] = job
        key = (str(job.card_task["session_id"]), str(job.card_task["account_key"]))
        selected = self._jobs.get(self._sessions.get(key, ""))
        if selected is None or job.created_at >= selected.created_at:
            self._sessions[key] = job.id
        return job

    def _fresh(self, job_id: str) -> TaskJob | None:
        """Main-thread mutations re-read the shared store before changing it."""
        job = self.system.get_job(job_id)
        if job is None or not job.card_task:
            return None
        return self._cache(job)

    def _load(self, *, refresh: bool = False) -> None:
        if self._loaded and not refresh:
            return
        self._loaded = True
        for job in reversed(self.system.jobs()):
            data = job.card_task
            if data.get("schema") not in {1, 2}:
                continue
            self._cache(job)
            self._remember_conversation_team(job)
        self._revision = _STORE_REVISIONS.get(self._store_key(), 0)

    def current(self, session_id: str) -> TaskJob | None:
        """Cached lookup, safe during draw; never repair or write here."""
        job = self._jobs.get(self._sessions.get((session_id, self._account()), ""))
        if job is None:
            return None
        if job.project_id != project_context.snapshot()[1]:
            return None
        return job

    def _save(self, job: TaskJob) -> None:
        self.system.save_job(job)
        key = self._store_key()
        _STORE_REVISIONS[key] = _STORE_REVISIONS.get(key, 0) + 1
        self._cache(job)
        self._remember_conversation_team(job)

    def _remember_conversation_team(self, job: TaskJob) -> None:
        """Sync identities only at owned task mutations or explicit load, never draw."""
        if (job.card_task.get("account_key") != self._account()
                or job.project_id != project_context.snapshot()[1]):
            return
        service = self.app.agent_panel.service
        # Partial lifecycle hosts and offline adapters may not expose the
        # conversation service yet. This optional boundary cannot execute work.
        remember = getattr(service, "remember_companion_card_team", None)
        if callable(remember):
            remember(job)

    def update_metadata(self, job_id: str, key: str, value: dict | list | str | bool | None) -> bool:
        if key not in {"dialogue", "conversation_preferences", "discussion_decisions", "settlement_notified"}:
            return False
        job = self._fresh(job_id)
        if job is None or job.card_task.get("account_key") != self._account():
            return False
        job.card_task[key] = deepcopy(value)
        self._save(job)
        return True

    def _block(self, job: TaskJob, message: str) -> None:
        if job.status == "blocked" and job.last_error == message:
            return
        job.status = "blocked"
        job.last_error = message
        job.card_task["error"] = message
        checkpoint = job.checkpoint_for("add_camera")
        checkpoint.status, checkpoint.error = "blocked", message
        self._save(job)

    def _scope_reason(self, job: TaskJob, *, allow_recovery: bool = False) -> str:
        data = job.card_task
        epoch, project, _path = project_context.snapshot()
        if data.get("account_key") != self._account():
            return "The task account changed; return to the original account"
        if job.project_id != project:
            return "The task belongs to another project"
        session = self.app.agent_panel.service.get_session(str(data.get("session_id", "")))
        if session is None or session.project_id != job.project_id:
            return "The task conversation is no longer available"
        if (session.kind != "chat" or session.training_scope_required or session.tool_scope
                or session.interaction_mode == "plan"):
            return "This conversation has a restricted tool scope"
        if self.app.agent_panel.service.is_running(session.id):
            return "Wait for the conversation's current run to finish"
        if self.app.agent_panel._session_id != data.get("session_id"):
            return "Return to the task conversation before continuing"
        scene = self.app.context.scene
        if (identity(scene, SCENE_ID_PROP) != data.get("scene_id")
                or cached_document_id() != data.get("document_id")):
            return "Return to the task's original scene before continuing"
        if not allow_recovery and (data.get("runtime_id") != _RUNTIME_ID or data.get("epoch") != epoch
                                   or data.get("scene_uid") != int(scene.session_uid)):
            return "This task was interrupted; verify its existing result before creating a new task"
        return ""

    def result_scope_reason(self, job_id: str) -> str:
        """Validate navigation/selection before the UI touches result objects."""
        job = self._fresh(job_id)
        if job is None:
            return "The task is no longer available"
        if job.status != "completed":
            return self._scope_reason(job)
        reason = self._scope_reason(job, allow_recovery=True)
        if reason:
            return reason
        data = job.card_task
        if (data.get("result_runtime_id") != _RUNTIME_ID
                or data.get("result_epoch") != project_context.snapshot()[0]
                or data.get("result_scene_uid") != int(self.app.context.scene.session_uid)):
            return "This task was interrupted; verify its existing result before creating a new task"
        return ""

    def try_prepare(self, text: str, session_id: str, mode: str = "") -> TaskJob | None:
        if self._closed or not recognize_goal(text):
            return None
        self._load(refresh=True)
        epoch, project, _path = project_context.snapshot()
        session = self.app.agent_panel.service.get_session(session_id)
        if session is None or session.project_id != project or self.app.agent_panel._session_id != session_id:
            return None
        if (session.kind != "chat" or session.training_scope_required or session.tool_scope
                or session.interaction_mode == "plan"
                or self.app.agent_panel.service.is_running(session_id)):
            return None
        previous = self.current(session_id)
        if previous is not None and previous.status in _OPEN:
            return previous
        selected_mode = mode if mode in {"auto", "guided"} else preferred_mode(text)
        selected_assignment = None
        if session.role_id:
            selected_role = self.system.registry.find_role(session.role_id)
            if selected_role is None or not selected_role.enabled:
                raise ValueError("The selected hero is no longer available")
            selected_state = (self.system.store.load_role_state(session.role_state_id) if session.role_state_id
                              else self.system.ensure_role_state(selected_role.id))
            if selected_state is None or selected_state.role_id != selected_role.id:
                raise ValueError("The selected hero instance is no longer available")
            if selected_state.preferences.get("temporary_hero"):
                raise ValueError("Keep this temporary companion before using them in another task")
            active_job = self.system.get_job(selected_state.current_job_id) if selected_state.current_job_id else None
            if selected_state.status == "working" or (active_job is not None and active_job.status in {"running", "queued"}):
                raise ValueError("The selected hero is busy; wait for their current task to finish")
            selected_assignment = RoleAssignment(selected_role.id, selected_state.id, "add_camera",
                                                  reasons=("Explicit conversation hero",))
        plan = WorkflowPlan(
            "local-camera", "Add camera", str(text).strip(),
            (StageRequirement("add_camera", "Add camera", "Add one camera from the captured viewport",
                              preferred_tags=("scene", "camera", "composition"), confirmation_required=True),),
            translations={"zh_HANS": {"name": "创建相机"}},
        )
        scene = self.app.context.scene
        camera_view = capture_camera_view(self.app.context)
        locations = capture_source_locations(self.app.context, objects=(), create=True)
        location = locations[0] if locations else {}
        # No ordinary role job is published until its local-card ownership and
        # checkpoint are complete. A crash here leaves no Agent-runnable job.
        job = self.system.mount_task(text, workflow=plan, project_id=project,
                                    auto_run=selected_mode == "auto", persist=False)
        if selected_assignment is not None:
            job.team = replace(job.team, assignments=(selected_assignment,))
        assignment = next(iter(job.team.assignments), None)
        job.source_locations = locations
        job.card_task = {
            "schema": 1, "session_id": session_id, "card_id": "local:add_camera", "step_id": "add_camera",
            "role_id": assignment.role_id if assignment else "", "role_state_id": assignment.role_state_id if assignment else "",
            "scene_uid": int(scene.session_uid), "scene_id": location.get("scene_id", ""),
            "document_id": location.get("document_id", ""), "account_key": self._account(),
            "runtime_id": _RUNTIME_ID, "epoch": epoch, "mode": selected_mode, "owner_host": self._host_id,
            "camera_view": camera_view.to_dict(),
            "baseline_uids": [int(obj.session_uid) for obj in scene.objects],
            "execution_key": job.id + ":add_camera", "executed_by": "", "submitted": False,
            "result_names": [], "result_uids": [], "result_id": "", "error": "",
        }
        if assignment is None:
            self._block(job, "No available hero can take this task")
        elif not location:
            self._block(job, "The task scene identity is unavailable")
        else:
            self._prepare(job)
        return job

    def _prepare(self, job: TaskJob) -> bool:
        workspace = self.app.card_workspace
        if not job.card_task.get("camera_view"):
            self._block(job, LEGACY_VIEW_REQUIRED)
            return False
        try:
            camera_view = CameraViewSnapshot.from_dict(job.card_task["camera_view"])
        except CameraViewError as error:
            self._block(job, str(error))
            return False
        if not workspace.initialized:
            workspace._initialize()
        prepared = workspace.prepare_use("local:add_camera", objects=(), allow_missing=True)
        if prepared is None:
            job.status = "preparing"
            job.last_error = "Switch to Object Mode in the original scene, then retry"
            job.card_task["error"] = job.last_error
            self._save(job)
            return False
        prepared = replace(prepared, request=LocalActionRequest(
            "add_camera", int(job.card_task["scene_uid"]), camera_view=camera_view))
        reason = request_reason(self.app.context, prepared.request)
        if reason:
            job.status, job.last_error = "preparing", reason
            job.card_task["error"] = reason
            self._save(job)
            return False
        self._prepared[job.id] = prepared
        job.status = "guiding" if job.card_task["mode"] == "guided" else "ready"
        job.last_error = ""
        job.card_task["error"] = ""
        self._save(job)
        return True

    def set_mode(self, job_id: str, mode: str) -> bool:
        job = self._fresh(job_id)
        if job is None or job.status not in {"ready", "guiding", "preparing"} or mode not in {"auto", "guided"}:
            return False
        if self._scope_reason(job):
            return False
        job.card_task["mode"] = mode
        job.auto_run = mode == "auto"
        if job.status != "preparing":
            job.status = "guiding" if mode == "guided" else "ready"
        self._save(job)
        return True

    def enqueue_run(self, job_id: str, *, by_user: bool = False) -> bool:
        job = self._fresh(job_id)
        if self._closed or job is None or job.status not in {"ready", "guiding"}:
            return False
        reason = self._scope_reason(job)
        if reason:
            self._block(job, reason)
            return False
        if job.card_task["submitted"]:
            self._block(job, "Verify the submitted card result before retrying")
            return False
        try:
            self._ensure_executor_free(str(job.card_task["role_state_id"]), job.id)
        except ValueError as error:
            self._block(job, str(error))
            return False
        prepared = self._prepared.get(job.id)
        if prepared is None and not self._prepare(job):
            return False
        prepared = self._prepared[job.id]
        job.status = "running"
        job.card_task["submitted"] = True
        job.card_task["executed_by"] = "user" if by_user else "hero"
        job.card_task["dispatch_host"] = self._host_id
        checkpoint = job.checkpoint_for("add_camera")
        checkpoint.status = "running"
        checkpoint.attempt += 1
        checkpoint.started_at = time.time()
        self._save(job)
        owner = {key: job.card_task[key] for key in
                 ("session_id", "card_id", "step_id", "role_id", "role_state_id", "scene_uid",
                  "scene_id", "document_id", "account_key", "execution_key", "executed_by")}
        owner["job_id"] = job.id

        def validate() -> str:
            fresh = self._fresh(job.id)
            if (self._closed or fresh is None or fresh.status != "running"
                    or fresh.card_task.get("dispatch_host") != self._host_id):
                return "The task was cancelled before the card ran"
            return self._scope_reason(job)

        def complete(outcome: LocalTaskOutcome) -> None:
            self._pending.discard(job.id)
            fresh = self._fresh(job.id)
            if fresh is None or fresh.status in {"cancelled", "completed"}:
                return
            if outcome.result is None:
                if not outcome.started:
                    job.card_task["submitted"] = False
                self._block(job, outcome.error or "The card did not return an object result")
                return
            self._complete(job, outcome.result, outcome.record.id if outcome.record is not None else "")

        if not self.app.card_workspace.enqueue_owned_local(prepared, owner, complete, validate):
            self._block(job, "The card could not be queued; verify before retrying")
            return False
        self._pending.add(job.id)
        return True

    def _complete(self, job: TaskJob, result: LocalActionResult, record_id: str = "") -> bool:
        if job.status == "completed":
            return True
        reason = self._scope_reason(job, allow_recovery=True)
        if reason:
            self._block(job, reason)
            return False
        requested = set(result.object_uids)
        objects = tuple(obj for obj in self.app.context.scene.objects if int(obj.session_uid) in requested)
        if result.action_id != "add_camera" or len(objects) != 1 or objects[0].type != "CAMERA":
            self._block(job, "The created camera could not be verified")
            return False
        data = job.card_task
        if ((data["submitted"] and objects[0].get(TASK_EXECUTION_PROP, "") != data["execution_key"])
                or (not data["submitted"] and int(objects[0].session_uid) in data["baseline_uids"])):
            self._block(job, "The created camera could not be verified")
            return False
        locations = capture_source_locations(self.app.context, objects=objects, create=True)
        if not locations or len(locations[0].get("selected", ())) != 1:
            self._block(job, "The created camera could not be verified")
            return False
        data.update(result_uids=list(result.object_uids), result_names=[objects[0].name], result_id=record_id,
                    result_locations=locations, result_runtime_id=_RUNTIME_ID,
                    result_epoch=project_context.snapshot()[0], result_scene_uid=int(self.app.context.scene.session_uid), error="")
        job.status, job.last_error = "completed", ""
        job.current_stage_index = 1
        evidence = record_id or "object:" + data["document_id"] + ":" + data["scene_id"] + ":" + locations[0]["selected"][0]
        job.artifacts = [evidence]
        checkpoint = job.checkpoint_for("add_camera")
        checkpoint.status, checkpoint.error = "accepted", ""
        checkpoint.artifacts = (evidence,)
        checkpoint.output_summary = "Created camera: " + objects[0].name
        checkpoint.finished_at = time.time()
        self._save(job)
        return True

    def verify_guided(self, job_id: str) -> bool:
        """An explicit learner check observes one new camera in the exact scene."""
        job = self._fresh(job_id)
        if job is None or job.status not in {"guiding", "ready", "blocked"}:
            return False
        reason = self._scope_reason(job)
        if reason:
            self._block(job, reason)
            return False
        baseline = set(job.card_task["baseline_uids"])
        candidates = tuple(obj for obj in self.app.context.scene.objects
                           if obj.type == "CAMERA" and int(obj.session_uid) not in baseline)
        if len(candidates) != 1:
            job.last_error = "Add exactly one camera in this scene, then check again"
            job.card_task["error"] = job.last_error
            self._save(job)
            return False
        camera = candidates[0]
        try:
            expected = CameraViewSnapshot.from_dict(job.card_task["camera_view"])
            matches = camera_matches_view(camera, expected)
        except (KeyError, CameraViewError):
            matches = False
        if not matches:
            job.last_error = "Match the camera to the captured view before checking"
            job.card_task["error"] = job.last_error
            self._save(job)
            return False
        job.card_task["executed_by"] = "user"
        result = LocalActionResult("add_camera", (int(camera.session_uid),), (camera.name,))
        return self._complete(job, result)

    def verify_result(self, job_id: str) -> bool:
        """Rebind a saved completion to its existing durable object, never cast."""
        job = self._fresh(job_id)
        if job is None or job.status != "completed":
            return False
        reason = self._scope_reason(job, allow_recovery=True)
        if reason:
            job.last_error = reason
            self._save(job)
            return False
        data = job.card_task
        locations = data.get("result_locations", ())
        identifiers = tuple(locations[0].get("selected", ())) if locations else ()
        objects = tuple(obj for obj in self.app.context.scene.objects
                        if obj.type == "CAMERA" and identity(obj, OBJECT_ID_PROP) in identifiers)
        if (len(identifiers) != 1 or len(objects) != 1
                or (data["submitted"] and objects[0].get(TASK_EXECUTION_PROP, "") != data["execution_key"])):
            job.last_error = "The created camera could not be verified"
            self._save(job)
            return False
        data.update(result_uids=[int(objects[0].session_uid)], result_names=[objects[0].name],
                    result_runtime_id=_RUNTIME_ID, result_epoch=project_context.snapshot()[0],
                    result_scene_uid=int(self.app.context.scene.session_uid), error="")
        job.last_error = ""
        self._save(job)
        return True

    def retry(self, job_id: str) -> bool:
        job = self._fresh(job_id)
        if job is None or job.status not in {"preparing", "blocked", "paused"}:
            return False
        reason = self._scope_reason(job, allow_recovery=True)
        if reason:
            self._block(job, reason)
            return False
        if job.card_task["submitted"]:
            matches = tuple(obj for obj in self.app.context.scene.objects if obj.type == "CAMERA"
                            and obj.get(TASK_EXECUTION_PROP, "") == job.card_task["execution_key"])
            if len(matches) == 1:
                result = LocalActionResult("add_camera", (int(matches[0].session_uid),), (matches[0].name,))
                return self._complete(job, result)
            self._block(job, "The previous execution has no unambiguous result; cancel and create a new task")
            return False
        reason = self._scope_reason(job)
        if reason:
            self._block(job, reason)
            return False
        return self._prepare(job)

    def cancel(self, job_id: str) -> bool:
        job = self._fresh(job_id)
        if job is None or job.status not in _OPEN:
            return False
        job.status, job.last_error = "cancelled", ""
        job.checkpoint_for("add_camera").status = "cancelled"
        self._prepared.pop(job.id, None)
        self._save(job)
        return True

    def poll(self) -> None:
        if self._closed or time.monotonic() < self._next_poll:
            return
        self._next_poll = time.monotonic() + 0.25
        self._load(refresh=self._revision != _STORE_REVISIONS.get(self._store_key(), 0))
        for job in tuple(self._jobs.values()):
            if job.card_task.get("schema") == 2:
                continue
            if job.status not in _OPEN:
                continue
            # One viewport cannot pause another viewport's queue merely by
            # looking at a different scene/conversation. Only its dispatch owner
            # or explicit controls may change an in-process task.
            if job.card_task.get("runtime_id") == _RUNTIME_ID:
                if job.status == "running" and job.id not in self._pending:
                    continue
                if job.status != "running" and job.card_task.get("owner_host") != self._host_id:
                    continue
            reason = self._scope_reason(job)
            if reason:
                self._block(job, reason)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for job_id in tuple(self._pending):
            job = self._fresh(job_id)
            if job is not None and job.status == "running" and job.card_task.get("dispatch_host") == self._host_id:
                try:
                    self._block(job, "Task interrupted; verify its result before continuing")
                except OSError:
                    logger.exception("Could not persist interrupted local card task")
        self._prepared.clear()
        self._pending.clear()


# Both formats share the TaskJob store. The mixin only coordinates checkpoints;
# the card workspace continues to own every operation and payment boundary.
class CardTaskHost(CardPlanHostMixin, LocalCardTaskHost):
    pass


__all__ = ["CardTaskHost", "recognize_goal", "preferred_mode"]
