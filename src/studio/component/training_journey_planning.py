"""Main-thread ownership of explicit route requests and reviewable course revisions."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from ...i18n import _T
from ...logger import logger
from ..agent import project_context
from ..gui.training_journey_layout import JourneyGoalView, JourneyRouteStepView
from ..training.course_schema import course_from_payload, course_to_payload
from ..training.curriculum import JourneyCourse
from ..training.chapter_catalog import course_presentation, recommended_course_id
from ..training.planner import TrainingPlanner
from ..training.capabilities import JsonValue
from ..training.native_curriculum import persisted_hint_level

if TYPE_CHECKING:
    from .training_journey import JourneyController
    from ..training.planner import PlannerModel

_GOAL_KINDS = frozenset({"image", "model", "scene", "print", "skills"})


class TrainingJourneyPlanning:
    def _init_planning(self: JourneyController) -> None:
        self._planner = TrainingPlanner(self.app.agent_panel.service.config)
        self._board_page = "basics"
        self._goal_text = ""
        self._goal_revision = 0
        self._route: JourneyCourse | None = None
        self._pending_revision: JourneyCourse | None = None
        self._planning_kind = ""
        self._planning_error = ""
        self._planning_notice = ""
        self._help_text = ""
        self._adjustment_text = ""
        self._shown_model_binding = ""
        self._training_model_override = ""
        self._goal_kind = ""
        self._planning_source: dict[str, JsonValue] = {}
        self._planning_phase = ""
        self._resume_attempt_id = ""
        path = self.store.directory / "goal.json"
        try:
            if path.is_file() and path.stat().st_size <= 20000:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and isinstance(payload.get("goal"), str):
                    self._goal_text = payload["goal"][:4000]
                    goal_kind = payload.get("goal_kind", "")
                    self._goal_kind = goal_kind if isinstance(goal_kind, str) and goal_kind in _GOAL_KINDS else ""
                    self._training_model_override = payload.get("model_key", "") if isinstance(payload.get("model_key"), str) else ""
        except (OSError, ValueError, UnicodeError) as exc:
            logger.warning("Training goal draft could not be read: %s", exc)

    def _save_goal(self: JourneyController) -> None:
        self.store.directory.mkdir(parents=True, exist_ok=True)
        path = self.store.directory / "goal.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"goal": self._goal_text, "goal_kind": self._goal_kind,
                                        "model_key": self._training_model_override}, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    def _training_source_context(self: JourneyController) -> dict[str, JsonValue]:
        """Overridden by the source host once explicit source evidence is ready."""
        return {}

    def _persist_training_source_result(self: JourneyController, course_id: str,
                                        context: dict[str, JsonValue]) -> None:
        """Source hosts persist their frozen evidence alongside the saved course."""

    def _training_course_source_context(self: JourneyController, course_id: str) -> dict[str, JsonValue]:
        """Source hosts reload the frozen evidence for help and route revisions."""
        return {}

    def _training_model_key(self: JourneyController) -> str:
        if self._training_model_override:
            return self._training_model_override
        session = self.app.agent_panel.current_session()
        return session.model_key if session is not None and session.model_key else self._planner.config.default_model_key

    def _training_model_status(self: JourneyController) -> PlannerModel:
        return self._planner.model_status(self._training_model_key())

    def select_training_model(self: JourneyController, key: str) -> None:
        if self._planner.busy:
            return
        if key and self._planner.config.resolve_model(key) is None:
            self._planning_error = "The selected training model is no longer available"
            return
        self._training_model_override = key
        self._shown_model_binding = ""
        self._planning_error = self.error = ""

    def set_training_goal_kind(self: JourneyController, value: str) -> None:
        if self._planner.busy or value not in _GOAL_KINDS | {""}:
            return
        if value != self._goal_kind:
            self._goal_kind = value
            self._goal_revision += 1
            self._route = None
            self._planning_notice = self._planning_error = self.error = ""
            self._planning_phase = ""

    def cancel_training_request(self: JourneyController) -> None:
        was_busy = self._planner.busy
        self._cancel_planning()
        if was_busy:
            self._planning_phase = "cancelled"
            self._planning_error = self.error = ""
            self._planning_notice = "Training request cancelled. You can edit the goal and try again."

    def set_board_page(self: JourneyController, page: str) -> None:
        if page in {"basics", "cases", "skills", "blender", "courses", "goal", "mine"}:
            self._board_page = "cases" if page == "courses" else page
            if self._board_page in {"basics", "cases", "skills", "blender"}:
                section = course_presentation(self.selected_course_id).section
                if section != self._board_page and not (section == "advanced" and self._board_page == "cases") and not (section == "blender_challenge" and self._board_page == "blender"):
                    completed = tuple(item.course_id for item in self.store.read().attempts if item.status == "completed")
                    self.selected_course_id = recommended_course_id(completed, section=self._board_page)

    def update_training_goal(self: JourneyController, text: str) -> None:
        if self._planner.busy:
            return
        self._goal_text = text[:4000]
        self._goal_revision += 1
        self._route = None
        self._planning_notice = self._planning_error = ""
        self._planning_phase = ""
        self.error = ""

    def update_training_adjustment(self: JourneyController, text: str) -> None:
        if not self._planner.busy:
            self._adjustment_text = text[:2000]
            self._pending_revision = None

    def _planning_identity(self: JourneyController) -> str:
        epoch, file_id = project_context.snapshot()[:2]
        attempt, step = self.attempt, self.step
        active = (attempt.attempt_id, step.id if step else "", attempt.course.revision) if self.running and attempt else ("", "", 0)
        return json.dumps([epoch, file_id, *active, self._goal_revision], separators=(",", ":"))

    def _cancel_planning(self: JourneyController) -> None:
        self._planner.cancel()
        self._planning_kind = ""
        self._pending_revision = None
        self._planning_source = {}

    def generate_training_route(self: JourneyController) -> None:
        binding = self._shown_model_binding
        model_key = self._training_model_key()
        def generate() -> None:
            if self.running:
                raise ValueError("Pause the current training before creating another route")
            self._planning_error = self._planning_notice = ""
            self._planning_phase = ""
            if self._goal_kind not in _GOAL_KINDS:
                self._planning_error = "Choose what you want to make or learn before creating a learning path"
                self._planning_phase = "error"
                return
            context = self._training_source_context()
            context["goal_kind"] = self._goal_kind
            # Keep source identity independent of edits made after submission.
            self._planning_source = json.loads(json.dumps(context, ensure_ascii=False, allow_nan=False))
            self._save_goal()
            if self._planner.start(kind="route", goal=self._goal_text, context=context,
                    identity=self._planning_identity(), model_key=model_key, expected_model_binding=binding):
                self._planning_kind = "route"
                self._route = None
            else:
                self._planning_error = self._planner.snapshot.error
        self._request(generate)

    def _goal_snapshot(self: JourneyController) -> JourneyGoalView:
        model = self._training_model_status()
        self._shown_model_binding = model.binding
        route = self._route
        service = (_T("Selected service: {name}. Creating a route or requesting help may incur fees.").format(name=model.label)
                   if model.ready else _T(model.reason))
        steps = () if route is None else tuple(JourneyRouteStepView(
            step.title, step.instruction,
            service=(_T("AI service · Submit explicitly") if step.capability_id in {"generation.image", "generation.model", "genesis.plan"} else
                     _T("Agent Mode execution · May incur fees") if step.capability_id in {"genesis.approve", "scene.create_primitive", "scene.transform_object"} else _T("Local operation")),
            verification=(_T("Confirmed by you; not automatically checked") if step.capability_id == 'manual.perform' else
                          _T("Verified task and result") if step.requires_task else _T("Observed operation or your confirmation")),
            optional=True) for step in route.steps)
        options = (("", _T("Follow current Agent Mode model")),
                   *((item.key, item.label) for item in self._planner.config.list_models()))
        error = self._planning_error or self.error or self._planner.snapshot.error
        phase = "error" if error else self._planning_phase or self._planner.snapshot.phase
        return JourneyGoalView(self._goal_text, service, model.ready, self._planner.busy,
            error,
            route_id=route.id if route else "", course_id=route.id if route else "",
            route_title=route.title if route else "", route_summary=route.summary if route else "",
            route_steps=steps, route_notice=self._planning_notice,
            phase=phase, elapsed=self._planner.elapsed, model_key=self._training_model_override,
            model_options=options, goal_kind=self._goal_kind, received_chars=self._planner.snapshot.received_chars)

    def start_generated_route(self: JourneyController) -> None:
        def start_route() -> None:
            if self._route is None or self._planner.busy or self.running:
                return
            self.store.register_course(self._route)
            self.selected_course_id = self._route.id
            self._start("practice", False)
        self._request(start_route)

    def select_saved_training(self: JourneyController, course_id: str) -> None:
        if course_id == 'legacy_canvas':
            if self._legacy_canvas_snapshot and self._legacy_canvas_snapshot.finished:
                self._request(lambda: self._present_completion(self._legacy_canvas_snapshot))
            else:
                self.start_legacy_canvas()
            return
        def select() -> None:
            if self.running:
                return
            if course_id.startswith("attempt:"):
                identity = course_id.split(":", 1)[1]
                attempt = next((item for item in self.store.read().attempts if item.attempt_id == identity and not item.finished), None)
                if attempt is None:
                    raise ValueError("The saved practice is no longer available")
                self._resume_attempt_id = identity
                self.selected_course_id = attempt.course_id
                self._start(attempt.mode, False)
                return
            if course_id.startswith("legacy:"):
                identity = course_id.split(":", 1)[1]
                attempt = next((item for item in self.store.legacy_pending_attempts() if item.attempt_id == identity), None)
                if attempt is None:
                    raise ValueError("The saved task is no longer pending")
                self._resume_attempt_id = identity
                self.selected_course_id = attempt.course_id
                self._start(attempt.mode, False)
                return
            self._route = self.store.course(course_id)
            self._goal_text = self._route.goal
            self._goal_revision += 1
            self.selected_course_id = course_id
            self._board_page = "goal"
        self._request(select)

    def request_training_help(self: JourneyController, kind: str) -> None:
        binding = self._shown_model_binding
        model_key = self._training_model_key()
        def request_help() -> None:
            if not self.running or self.step is None or kind not in {"explain", "stuck", "replan"}:
                return
            course, attempt = self.store.current_course(), self.attempt
            if kind == "replan" and course.source != "generated":
                self._help_text = "Guided lessons keep a fixed route. Create a personal goal to adjust its remaining steps."
                return
            locked = set(attempt.completed_steps) | {task.step_id for task in attempt.tasks if task.step_id}
            payload = course_to_payload(course)
            command = self.executor.prepare()
            context = {"course": payload, "step_id": self.step.id,
                "learner_message": self._adjustment_text,
                "completed_steps": list(attempt.completed_steps), "skipped_steps": list(attempt.skipped_steps),
                "locked_steps": [row for row in payload["steps"] if row["id"] in locked],
                "missing_inputs": list(command.issues), "last_error": self.error[:1000],
                "materials": [{"type": item.type, "source": item.source, "step_id": item.step_id,
                               "output_id": item.output_id} for item in self.store.materials_for_current()],
                "scene": self._scene.snapshot()}
            context.update(self._training_course_source_context(course.id))
            if self.native_identity() is not None:
                result = self._native_evaluate()
                context['native_observation'] = dict(matched=result.matched, reason=result.reason,
                                                    evidence=result.evidence)
                self._save_state(native_hint_level=max(1, persisted_hint_level(attempt.checkpoint)))
            context["goal_kind"] = self._goal_kind
            goal = course.goal or course.title
            if kind == "replan" and self._adjustment_text.strip():
                goal += "\n" + self._adjustment_text.strip()
            self._save_state(adjustment_text=self._adjustment_text)
            self._pending_revision = None
            if self._planner.start(kind=kind, goal=goal, context=context,
                    identity=self._planning_identity(), model_key=model_key, expected_model_binding=binding):
                self._planning_kind = kind
                self._help_text = ""
            else:
                self.error = self._planner.snapshot.error
        self._request(request_help)

    def _poll_planning(self: JourneyController) -> None:
        result = self._planner.poll(self._planning_identity())
        if result is None:
            if self._planning_kind and self._planner.snapshot.phase == "error":
                self._planning_error = self._planner.snapshot.error
                if self.running:
                    self.error = self._planning_error
                self._planning_kind = ""
            elif self._planning_kind and self._planner.snapshot.phase == "cancelled":
                self._planning_kind = ""
                self._planning_notice = "The training context changed, so the previous request was cancelled. Review the goal and try again."
            return
        self._planning_kind = ""
        try:
            if result.kind == "route":
                self._planning_notice = result.text
                if result.route:
                    route = course_from_payload(result.route)
                    self._planning_phase = "saving"
                    self._persist_training_source_result(route.id, self._planning_source)
                    self.store.register_course(route)
                    self._route = route
                    self._planning_phase = "complete"
                else:
                    self._route = None
                    self._planning_phase = "unsupported"
            elif result.kind == "replan" and result.route:
                self._pending_revision = course_from_payload(result.route)
                attempt = self.attempt
                completed = set(attempt.completed_steps) | set(attempt.skipped_steps)
                remaining = [step.title for step in self._pending_revision.steps if step.id not in completed]
                self._help_text = _T("Review the remaining steps before applying:") + "\n" + "\n".join(
                    f"{index + 1}. {title}" for index, title in enumerate(remaining))
            else:
                self._help_text = result.text
                if self.running:
                    self._save_state(help_text=result.text)
        except (ValueError, OSError, TypeError) as exc:
            self._planning_error = self.error = str(exc)
            self._planning_phase = "error"

    def _apply_training_revision(self: JourneyController) -> None:
        if self._pending_revision is None:
            return
        attempt = self.store.revise_course(self._pending_revision)
        if self._scene is not None and any(step.capability_id == "manual.perform"
                                           for step in self.store.course_for(attempt).steps):
            self._scene.manual = True
        self._pending_revision = None
        self._help_text = "Remaining steps updated. Completed work and submitted tasks are preserved."
        self._prepared = None
        self._submission_reviewed = False
        self._save_state(help_text=self._help_text)
