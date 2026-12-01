"""Pure dispatch/evidence contract for both built-in and AI-authored lessons."""
from __future__ import annotations

from dataclasses import dataclass

from .journey import JsonValue, JourneyAttempt, JourneyError, JourneyEvent, JourneyStore, MaterialRecord


@dataclass(frozen=True)
class StepCommand:
    attempt_id: str
    step_id: str
    capability_id: str
    parameters: dict[str, JsonValue]
    inputs: tuple[MaterialRecord, ...]
    output_id: str
    output_type: str
    event: str
    available: bool
    issues: tuple[str, ...]
    revision: int


@dataclass(frozen=True)
class SkipResult:
    skipped_step_id: str
    blocked_step_ids: tuple[str, ...]
    attempt: JourneyAttempt


class CourseExecutor:
    """Prepare immutable intent; only host observations can commit a step."""

    def __init__(self, store: JourneyStore) -> None:
        self.store = store

    def prepare(self) -> StepCommand | None:
        attempt, step = self.store.current_attempt(), self.store.current_step()
        if attempt is None or step is None:
            return None
        issues = self.store.dependency_issues(step, attempt)
        if attempt.status != 'active':
            issues = ('Resume practice before continuing', *issues)
        inputs = tuple(material for item in step.inputs
                       if (material := self.store.material_for_input(item.step_id, item.output_id)) is not None)
        return StepCommand(attempt.attempt_id, step.id, step.capability_id, step.parameters, inputs,
                           step.output_id, step.output_type, step.event_for(attempt.mode), not issues,
                           issues, self.store.course_for(attempt).revision)

    def commit(self, event: JourneyEvent, *, materials: tuple[MaterialRecord, ...] = ()) -> bool:
        command = self.prepare()
        if command is None or not command.available:
            return False
        return self.store.record_event(event, materials=materials)

    def skip(self) -> SkipResult:
        attempt = self.store.current_attempt()
        if attempt is None:
            raise JourneyError('Start a training lesson first')
        skipped = attempt.current_step_id
        updated = self.store.skip_step()
        blocked = tuple(step.id for step in self.store.course_for(updated).steps
                        if step.id not in updated.completed_steps + updated.skipped_steps
                        and self.store.dependency_issues(step, updated))
        return SkipResult(skipped, blocked, updated)
