"""The offline image workshop uses the same immutable course contract as chapters.

The stable canvas step IDs also identify existing document checkpoints. Individual
practice has a separate course/attempt, so repeating a step never rewrites a
completed lesson or invents completion of its other steps.
"""
from __future__ import annotations

from dataclasses import replace

from .catalog import FIRST_CANVAS, TrainingStep
from .course_types import JourneyCourse, JourneyStep


CANVAS_COURSE_ID = "skill_image_editing"
CANVAS_REPLAY_PREFIX = CANVAS_COURSE_ID + "_replay_"
_OUTPUTS = {"export": ("canvas_png", "image"), "save": ("canvas_project", "project"),
            "apply": ("canvas_board", "object")}


def _journey_step(step: TrainingStep) -> JourneyStep:
    output_id, output_type = _OUTPUTS.get(step.id, ("", ""))
    return JourneyStep(
        id=step.id, title=step.title, instruction=step.instruction, hint=step.hint,
        event=step.event, target_id="image_edit." + step.id,
        action_label=step.action_label, capability_id="image_edit." + step.id,
        output_id=output_id, output_type=output_type, requires_artifact=bool(output_id),
    )


CANVAS_COURSE = JourneyCourse(
    id=CANVAS_COURSE_ID, number="SKILL", title=FIRST_CANVAS.title,
    summary=FIRST_CANVAS.summary, duration=FIRST_CANVAS.duration, cover="day",
    steps=tuple(_journey_step(step) for step in FIRST_CANVAS.steps),
    goal=FIRST_CANVAS.summary,
)


def is_canvas_course(course_id: str) -> bool:
    """Recognize only the built-in workshop and its finite replay identities."""
    return (course_id == CANVAS_COURSE_ID or any(
        course_id == CANVAS_REPLAY_PREFIX + step.id for step in CANVAS_COURSE.steps))


def canvas_replay_step(course_id: str) -> str:
    if course_id.startswith(CANVAS_REPLAY_PREFIX) and is_canvas_course(course_id):
        return course_id[len(CANVAS_REPLAY_PREFIX):]
    return ""


def canvas_replay_course(step_id: str) -> JourneyCourse:
    """One actual action, with its real output requirement and no fake prerequisites."""
    step = next((item for item in CANVAS_COURSE.steps if item.id == step_id), None)
    if step is None:
        raise ValueError("Unknown training step")
    return replace(CANVAS_COURSE, id=CANVAS_REPLAY_PREFIX + step.id,
                   steps=(step,), goal=step.instruction)
