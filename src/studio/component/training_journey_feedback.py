"""Local teaching feedback from verified host transitions, never from clicks."""
from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING

from ...i18n import _T
from ..agent.runtime.training_narration import TrainingNarrationEvent, TrainingNarrationKind

if TYPE_CHECKING:
    from .training_journey import JourneyController
    from ..training.curriculum import JourneyStep
    from ..agent.runtime.training_narration import TrainingNarrationRhythm


_TASK_MESSAGES = {
    "submitted": ("waiting", "Request submitted. We will continue when its result is ready."),
    "waiting": ("waiting", "The request is still running. You can pause and return later."),
    "download": ("waiting", "Generation finished. Waiting for the usable result to download."),
    "failed": ("error", "The request did not finish successfully. Check its message before retrying."),
    "unknown": ("error", "The request status is unclear. Check the original task before submitting again."),
}
_NOTICE_MESSAGES = {
    "Waiting for the selected object reference to finish capturing.": ("waiting", "Capturing the reference. We will continue when it is attached."),
    "Waiting for the training reference to appear in the composer.": ("waiting", "Capturing the reference. We will continue when it is attached."),
    "Confirm the request review before submitting separately.": ("start", "Review the request and its cost, then confirm when you are ready."),
    "Send the bounded draft in Agent Mode, then review its actual plan card.": ("start", "The draft is ready. Send it in Agent Mode, then review the plan."),
    "Approve the reviewed plan in the Agent Mode plan card.": ("start", "Check the plan's scope, then approve it in Agent Mode."),
    "Close Studio and reopen it from the 3D View AI entry before continuing.": ("start", "Close Studio and reopen it from the 3D View AI entry before continuing."),
    "Use the navigation to open the requested workspace.": ("start", "Use the navigation to open the requested workspace."),
    "A training draft is ready. Review it before submitting.": ("start", "The draft is ready. Read or edit it before continuing."),
    "A practice draft is ready. Read or edit it, then review the brief.": ("start", "The draft is ready. Read or edit it before continuing."),
}
_OUTCOMES = {
    "ui.navigate": "The requested workspace is open. {instruction}",
    "material.reference": "The reference is attached. {instruction}",
    "scene.reference": "The reference is attached. {instruction}",
    "generation.image": "The image is ready and has been checked. {instruction}",
    "generation.model": "The model file is ready. {instruction}",
    "scene.create_primitive": "The requested object is in the practice scene. {instruction}",
    "scene.transform_object": "The object's changes have been checked. {instruction}",
    "genesis.approve": "The reviewed plan is approved. {instruction}",
}


class TrainingJourneyFeedback:
    def _init_feedback(self: JourneyController) -> None:
        self._feedback_owner = ""
        self._feedback_busy = False
        self._feedback_preserve_exit = False
        self._feedback_states: dict[str, tuple[str, str, int]] = {}

    def _clear_feedback(self: JourneyController) -> None:
        if self._feedback_owner:
            self.app.activity_island.clear_training(self._feedback_owner)
        self._feedback_owner = ""
        self._feedback_busy = False
        self._feedback_states.clear()

    def _feedback_state_token(self: JourneyController, channel: str, status: str) -> str:
        step_id = self.step.id if self.step else "finished"
        old_step, old_status, revision = self._feedback_states.get(channel, ("", "", 0))
        if (old_step, old_status) != (step_id, status):
            revision += 1
        self._feedback_states[channel] = (step_id, status, revision)
        return channel + ":" + status + ":" + str(revision)

    def _feedback_instruction(self: JourneyController) -> str:
        if self._material_need:
            return _T("Choose a starting material to continue this practice.")
        if self.step is None:
            return ""
        remaining = tuple(step for step in self.attempt.course.steps
                          if step.id not in self.attempt.completed_steps + self.attempt.skipped_steps)
        prefix = _T("Last step.") + " " if len(remaining) == 1 else ""
        return prefix + _T(self.step.instruction)

    def _feedback_scope(self: JourneyController) -> str:
        step = self.step
        scope = step.id if step else "finished"
        if step and (step.event == "workbench_map_viewed" or
                     step.capability_id == "ui.observe" and step.parameters.get("target") == "studio.regions"):
            scope += ":region:" + str(self._map_index)
        return scope

    def narration_rhythm(self: JourneyController, now: float) -> TrainingNarrationRhythm | None:
        if not self.running or self.attempt is None:
            return None
        return self.app.activity_island.training_narration_rhythm(
            self.attempt.attempt_id, self._feedback_scope(), now)

    def _feedback_emit(self: JourneyController, kind: TrainingNarrationKind, msgid: str, *, token: str = "",
                       kwargs: tuple[tuple[str, str], ...] = ()) -> None:
        attempt = self.attempt
        if attempt is None or self._closed:
            return
        if self._feedback_owner and self._feedback_owner != attempt.attempt_id:
            self._clear_feedback()
        self._feedback_owner = attempt.attempt_id
        scope = self._feedback_scope()
        self.app.activity_island.offer_training(TrainingNarrationEvent(
            owner_id=attempt.attempt_id, step_id=scope,
            event_id=kind + ":" + scope + ":" + sha256((token or msgid).encode("utf-8")).hexdigest()[:16],
            kind=kind, msgid=msgid, kwargs=tuple((key, value[:256]) for key, value in kwargs)))

    def _feedback_begin(self: JourneyController) -> None:
        self._clear_feedback()
        self._feedback_emit("start", "Let's begin. {instruction}",
                            kwargs=(("instruction", self._feedback_instruction()),))

    def _feedback_advance(self: JourneyController, previous: JourneyStep, *, skipped: bool = False) -> None:
        self._feedback_busy = False
        if not skipped:
            self.visuals.confirm_step()
        attempt = self.attempt
        if attempt.finished:
            msgid = ("Practice complete. Review your results and the steps you tried." if attempt.status == "completed"
                     else "Practice saved. Skipped steps are available to revisit.")
            self._feedback_emit("complete" if attempt.status == "completed" else "skipped", msgid)
            return
        kwargs = (("instruction", self._feedback_instruction()),)
        if skipped:
            self._feedback_emit("skipped", "This step is skipped. {instruction}", token=previous.id, kwargs=kwargs)
        else:
            msgid = _OUTCOMES.get(previous.capability_id, "Finished: {title}. {instruction}")
            self._feedback_emit("success", msgid, token=previous.id,
                                kwargs=kwargs + (("title", _T(previous.title)),))

    def _feedback_task(self: JourneyController, status: str) -> None:
        self._feedback_busy = status in {"submitted", "waiting", "download"}
        kind, message = _TASK_MESSAGES[status]
        self._feedback_emit(kind, message, token=self._feedback_state_token("task", status))

    def _feedback_genesis(self: JourneyController, status: str) -> None:
        self._feedback_busy = status in {"running", "pending", "preparing", "processing"}
        token = self._feedback_state_token("genesis", "working" if self._feedback_busy else status)
        if self._feedback_busy:
            self._feedback_emit("waiting", "Agent Mode is working on this step. We will check the actual result.", token=token)
        elif status in {"failed", "error", "cancelled"}:
            self._feedback_emit("error", "Agent Mode stopped before this step was verified. Check the conversation to continue.", token=token)

    def _sync_feedback(self: JourneyController) -> None:
        if not self.running or self._exit_pending or self.step is None:
            return
        if self.error:
            self._feedback_emit("error", "This action needs attention: {detail}",
                                token=self.error, kwargs=(("detail", _T(self.error)[:180]),))
        elif self._material_need:
            message = ("Choose an alternative material, or skip the dependent steps." if self._material_skip
                       else "Choose a starting material to continue this practice.")
            self._feedback_emit("start", message, token="material:" + self._material_need)
        elif self.notice in _NOTICE_MESSAGES:
            kind, message = _NOTICE_MESSAGES[self.notice]
            self._feedback_emit(kind, message)
