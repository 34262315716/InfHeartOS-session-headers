"""Read-only presentation of retained image lessons in the shared training UI.

The synthetic attempt is never registered with JourneyStore. The old progress
store and document host remain the owners of these lessons, including replay
and checkpoint recovery. Existing files are exposed as saved materials; old
completion flags do not become fresh output or task evidence.
"""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from .canvas_course import CANVAS_COURSE, CANVAS_COURSE_ID
from .catalog import FIRST_CANVAS
from .course_schema import course_to_payload
from .journey import JourneyAttempt, MaterialRecord
from .progress import CourseProgress


LEGACY_CANVAS_VIEW = "legacy_canvas_view"
_COURSE_JSON = json.dumps(course_to_payload(CANVAS_COURSE), ensure_ascii=False,
                          allow_nan=False, sort_keys=True)
_STEP_IDS = frozenset(step.id for step in CANVAS_COURSE.steps)


def _validate_progress(progress: CourseProgress) -> None:
    """Refuse unknown versions or impossible states instead of inventing a route."""
    if (progress.course_id != FIRST_CANVAS.id or progress.version != FIRST_CANVAS.version
            or progress.status not in {"not_started", "active", "paused", "completed", "review_needed"}
            or type(progress.attempts) is not int or progress.attempts < 0):
        raise ValueError("Unsupported legacy image lesson")
    completed, skipped = set(progress.completed_steps), set(progress.skipped_steps)
    if (len(completed) != len(progress.completed_steps) or len(skipped) != len(progress.skipped_steps)
            or completed & skipped or (completed | skipped) - _STEP_IDS
            or progress.replay_step_id not in _STEP_IDS | {""}):
        raise ValueError("Invalid legacy image lesson progress")
    if progress.finished:
        if (progress.current_step_id or completed | skipped != _STEP_IDS
                or (progress.status == "completed") != (not skipped) or progress.replay_step_id):
            raise ValueError("Invalid completed legacy image lesson")
    elif (progress.current_step_id not in _STEP_IDS
            or progress.current_step_id in completed | skipped
            or progress.replay_step_id and progress.current_step_id != progress.replay_step_id):
        raise ValueError("Invalid active legacy image lesson")


def _existing_file(value: str, suffix: str) -> str:
    if not value:
        return ""
    path = Path(value)
    if not path.is_absolute() or path.suffix.lower() != suffix:
        return ""
    try:
        resolved = path.resolve(strict=True)
        return str(resolved) if resolved.is_file() and resolved.stat().st_size > 0 else ""
    except (OSError, ValueError, RuntimeError):
        return ""


def make_legacy_canvas_attempt(progress: CourseProgress, *, owner_id: str = "",
                               file_id: str = "", export_path: str = "",
                               project_path: str = "") -> JourneyAttempt | None:
    """Project one validated old lesson without changing its progress or files.

    Not-started lessons have no attempt. All real statuses, step results and
    replay context remain unchanged. Identity depends on the old visit and
    attempt count, never the currently completed step or an output path.
    Existing outputs receive ``checkpoint`` provenance because their original
    successful production event was not retained by the old progress format.
    """
    _validate_progress(progress)
    if progress.status == "not_started":
        return None
    identity = json.dumps((progress.course_id, progress.version, progress.attempts,
                           owner_id, file_id), ensure_ascii=False)
    digest = sha256(identity.encode("utf-8")).hexdigest()[:32]
    attempt_id = "legacy_canvas:" + digest
    materials: list[MaterialRecord] = []
    for step_id, supplied_path, suffix in (("export", export_path, ".png"),
                                            ("save", project_path, ".ihoedit")):
        path = _existing_file(supplied_path, suffix)
        if not path:
            continue
        step = next(item for item in CANVAS_COURSE.steps if item.id == step_id)
        materials.append(MaterialRecord(
            id="legacy_canvas_" + step_id + "_" + digest, type=step.output_type,
            uri=path, source="checkpoint", step_id=step_id, output_id=step.output_id,
            attempt_id=attempt_id,
        ))
    checkpoint = {
        "canvas_legacy_view": True,
        "canvas_legacy_course_id": progress.course_id,
        "canvas_legacy_version": progress.version,
        "canvas_legacy_attempts": progress.attempts,
        "canvas_replay_step_id": progress.replay_step_id,
    }
    return JourneyAttempt(
        attempt_id=attempt_id, course_id=CANVAS_COURSE_ID, mode="practice",
        owner_id=owner_id or "locallegacy_" + digest, file_id=file_id,
        version=CANVAS_COURSE.version, status=progress.status,
        current_step_id=progress.current_step_id, completed_steps=progress.completed_steps,
        skipped_steps=progress.skipped_steps, checkpoint_json=json.dumps(checkpoint, sort_keys=True),
        course_json=_COURSE_JSON, materials=tuple(materials), migrated_from=LEGACY_CANVAS_VIEW,
    )


def legacy_canvas_replay_step(attempt: JourneyAttempt | None) -> str:
    """Read old single-step practice without pretending it is a new replay course."""
    if attempt is None or attempt.migrated_from != LEGACY_CANVAS_VIEW:
        return ""
    value = attempt.checkpoint.get("canvas_replay_step_id", "")
    return value if isinstance(value, str) and value in _STEP_IDS else ""
