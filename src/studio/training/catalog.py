"""Versioned offline lessons; strings are translated by their UI owner."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingStep:
    id: str
    title: str
    instruction: str
    hint: str
    event: str
    action_label: str


@dataclass(frozen=True)
class Course:
    id: str
    version: int
    title: str
    summary: str
    duration: str
    steps: tuple[TrainingStep, ...]
    offline: bool = True


FIRST_CANVAS = Course(
    id="first_canvas",
    version=1,
    title="Your first creative canvas",
    summary="Edit a practice image, recover a change, and keep your work.",
    duration="About 5 minutes",
    steps=(
        TrainingStep(
            "prepare", "Enter the practice space",
            "Create a separate practice scene with a sample image.",
            "You can return to your original scene when you leave training.",
            "prepare", "Prepare practice space",
        ),
        TrainingStep(
            "select", "Find your reference",
            "Select the practice image and bring it into view.",
            "Focus centers the view on the selected image.",
            "select", "Select and focus image",
        ),
        TrainingStep(
            "open", "Open the image workspace",
            "Open the practice image in the image editor.",
            "The editor keeps a history of your image changes.",
            "open", "Open image editor",
        ),
        TrainingStep(
            "change", "Make a visible change",
            "Adjust the brightness, then click Apply adjustments.",
            "Use Show me where to open Image adjustments. Drag Brightness, then apply the preview. A committed paint stroke also counts.",
            "change", "Find local editing tools",
        ),
        TrainingStep(
            "undo", "Recover your previous image",
            "Undo the change and watch the image return to its previous appearance.",
            "Undo lets you explore a local edit without losing the previous version.",
            "undo", "Undo change",
        ),
        TrainingStep(
            "redo", "Bring your change back",
            "Redo the change to restore your edited image.",
            "Redo restores the change you just undid.",
            "redo", "Redo change",
        ),
        TrainingStep(
            "export", "Keep a finished image",
            "Export a PNG of the practice image.",
            "An exported PNG can be used outside the editor. It does not contain the editable project.",
            "export", "Export practice PNG",
        ),
        TrainingStep(
            "save", "Keep your editable project",
            "Save an image editing project so you can continue later.",
            "The .ihoedit project preserves editable image resources and history.",
            "save", "Save practice project",
        ),
        TrainingStep(
            "apply", "Use your result in the scene",
            "Apply the edited image to the practice board in Blender.",
            "Apply updates the scene image. Saving a project and exporting a PNG keep separate files.",
            "apply", "Find Apply to Blender",
        ),
        TrainingStep(
            "finish", "Return to the training center",
            "Finish your practice and return to the training center.",
            "You can repeat any step from the training center whenever you need it.",
            "finish", "Finish practice",
        ),
    ),
)

COURSES = (FIRST_CANVAS,)


def get_course(course_id: str = "first_canvas") -> Course:
    for course in COURSES:
        if course.id == course_id:
            return course
    raise ValueError("Unknown training course")


def get_step(step_id: str, course_id: str = "first_canvas") -> TrainingStep:
    for step in get_course(course_id).steps:
        if step.id == step_id:
            return step
    raise ValueError("Unknown training step")
