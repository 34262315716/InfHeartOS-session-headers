"""Reconstruct honest completion records from one persisted training attempt.

The host builds this snapshot on completion or explicit history opening, never
on every draw. Files are checked individually; no directory or Blender scene is
scanned. Object entries describe verified producer-time records, not live scene
availability, which the host must check before offering an object action.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .chapter_catalog import course_display_title
from .curriculum import JourneyStep
from .journey import JourneyAttempt, MaterialRecord, TaskBinding
from .native_curriculum import course_identity, persisted_hint_level

_FILE_KINDS = {"image": "image", "model": "model", "project": "file", "report": "file"}
_COURSE_ASSETS = Path(__file__).resolve().parents[3] / "assets" / "training"


@dataclass(frozen=True)
class CompletionArtifact:
    id: str
    kind: str
    uri: str
    title: str
    source: str
    generated: bool = False
    step_id: str = ""
    preview_path: str = ""
    is_result: bool = False


@dataclass(frozen=True)
class CompletionSummary:
    attempt_id: str
    course_id: str
    course_title: str
    ready: bool
    completed: int
    total: int
    skipped: int
    achievements: tuple[str, ...] = ()
    artifacts: tuple[CompletionArtifact, ...] = ()
    missing_artifacts: int = 0
    status: str = ""


def _file_path(uri: str) -> str:
    """Return only an existing, nonempty absolute local file, without opening it."""
    if not uri or not Path(uri).is_absolute():
        return ""
    try:
        path = Path(uri).resolve(strict=True)
        return str(path) if path.is_file() and path.stat().st_size > 0 else ""
    except (OSError, ValueError, RuntimeError):
        return ""


def _task_for(attempt: JourneyAttempt, material: MaterialRecord) -> TaskBinding | None:
    return next((task for task in attempt.tasks
                 if task.task_id == material.task_id and task.status == "succeeded"
                 and (not task.step_id or task.step_id == material.step_id)
                 and (not task.artifact_id or task.artifact_id == material.uri)), None)


def _object_title(material: MaterialRecord, fallback: str) -> str:
    try:
        snapshot = json.loads(material.snapshot_json)
    except (TypeError, ValueError):
        return ""
    if not isinstance(snapshot, dict) or snapshot.get("id") != material.uri or not snapshot.get("type"):
        return ""
    name = snapshot.get("name")
    return name if isinstance(name, str) and name else fallback


def _source(attempt: JourneyAttempt, material: MaterialRecord, step: JourneyStep | None,
            path: str) -> tuple[str, bool]:
    if material.source == "generated":
        return ("Practice object" if material.type == "object" else "Generated result", True)
    if material.source == "builtin":
        return "Course material", False
    if material.source == "imported":
        checkpoint = attempt.checkpoint
        previous = checkpoint.get("previous_material_id")
        selected = checkpoint.get("selected_artifact")
        if previous and isinstance(selected, str) and _file_path(selected) == path:
            return "Previous chapter result", False
        return "Selected image" if material.type == "image" else "Selected material", False
    if material.source == "exported" or step and step.capability_id.startswith("export."):
        return "Exported result", True
    if material.source == "scene":
        return ("Practice object" if material.type == "object" else "Practice result", True)
    return "Saved training material", False


def _legacy_selected(attempt: JourneyAttempt, path: str) -> CompletionArtifact | None:
    checkpoint = attempt.checkpoint
    origin = checkpoint.get("material_source", "")
    task = next((task for task in attempt.tasks if task.status == "succeeded"
                 and (not task.step_id or task.step_id in attempt.completed_steps)
                 and _file_path(task.artifact_id) == path), None)
    if origin == "generated" and task is None:
        return None
    if task is not None:
        source, generated, step_id = "Generated result", True, task.step_id
    else:
        generated, step_id = False, ""
        source = {"builtin": "Course material", "imported": "Selected image",
                  "previous": "Previous chapter result"}.get(str(origin), "Saved training material")
        if Path(path).is_relative_to(_COURSE_ASSETS):
            source = "Course material"
    return CompletionArtifact("checkpoint:selected_artifact", "image", path,
                              "Training image", source, generated, step_id, path, generated)


def summarize_completion(attempt: JourneyAttempt) -> CompletionSummary:
    """Build a truthful immutable record; unfinished/pending attempts cannot settle."""
    course = attempt.course
    steps = {step.id: step for step in course.steps}
    completed = set(attempt.completed_steps) & steps.keys()
    skipped = set(attempt.skipped_steps) & steps.keys()
    ready = (attempt.finished and not attempt.pending_tasks and not (completed & skipped)
             and (completed | skipped) == steps.keys())
    base = dict(attempt_id=attempt.attempt_id, course_id=course.id, course_title=course_display_title(course),
                ready=ready, completed=len(completed), total=len(steps), skipped=len(skipped),
                status=attempt.status)
    if not ready:
        return CompletionSummary(**base)

    artifacts: dict[tuple[str, str], CompletionArtifact] = {}
    missing: set[str] = set()
    represented: set[str] = set()
    for material in attempt.materials:
        # A fallback checkpoint must not override a newer rejected material.
        represented.add(material.uri)
        if material.type in _FILE_KINDS:
            represented.add(_file_path(material.uri))
        if not material.verified or material.attempt_id != attempt.attempt_id:
            continue
        if material.source not in {"generated", "imported", "builtin", "scene", "exported", "checkpoint"}:
            continue
        step = steps.get(material.step_id)
        if material.step_id and (step is None or material.output_id != step.output_id
                                 or material.type != step.output_type):
            continue
        if material.source == "generated" and (_task_for(attempt, material) is None
                                                or material.step_id not in completed):
            continue
        if material.source in {"scene", "exported"} and material.step_id not in completed:
            continue
        title = step.title if step is not None else "Training material"
        if material.type == "object":
            title = _object_title(material, title)
            if not title:
                continue
            path, kind = material.uri, "object"
        elif material.type in _FILE_KINDS:
            path, kind = _file_path(material.uri), _FILE_KINDS[material.type]
            if not path:
                missing.add(material.uri)
                continue
        else:
            continue
        source, is_result = _source(attempt, material, step, path)
        artifact = CompletionArtifact(material.id, kind, path, title, source,
                                      material.source == "generated", material.step_id,
                                      path if kind == "image" else "", is_result)
        key = ("object" if kind == "object" else "file", path)
        previous = artifacts.get(key)
        if previous is None or artifact.is_result and not previous.is_result:
            artifacts[key] = artifact

    checkpoint = attempt.checkpoint
    selected = checkpoint.get("selected_artifact")
    if isinstance(selected, str) and selected and selected not in represented:
        path = _file_path(selected)
        if path:
            artifact = _legacy_selected(attempt, path) if path not in represented else None
            if artifact is not None:
                artifacts.setdefault(("file", path), artifact)
        else:
            missing.add(selected)
    exports = (("preview", "image", "preview_saved", "Your preview"),
               ("project", "file", "project_saved", "Editable practice project"),
               ("stl", "model", "stl_saved", "Exported model"))
    for key, kind, event, title in exports:
        raw = checkpoint.get(key)
        step = next((step for step in course.steps if step.id in completed
                     and step.event_for(attempt.mode) == event), None)
        if not isinstance(raw, str) or not raw or step is None or raw in represented:
            continue
        path = _file_path(raw)
        if not path:
            missing.add(raw)
            continue
        if path in represented:
            continue
        artifacts.setdefault(("file", path), CompletionArtifact("checkpoint:" + key, kind, path,
            title, "Exported result", step_id=step.id, preview_path=path if kind == "image" else "",
            is_result=True))
    achievements = tuple(step.title for step in course.steps if step.id in completed)[-3:]
    native = course_identity(course.id) if course.source == 'builtin' else None
    if native is not None and 'observe' in completed:
        verified = checkpoint.get('native_verified', {})
        if isinstance(verified, dict) and verified.get('verification') == 'observed':
            assisted = bool(persisted_hint_level(checkpoint))
            label = ('Independent challenge completed with help' if assisted else 'Independent challenge completed') if native[1] else 'Guided Blender practice completed'
            achievements = (label, 'The real practice scene met the lesson goal.', 'One exercise is a learning record, not a mastery certificate.')
            receipt = checkpoint.get('native_render', {})
            if native[0] == 'render' and isinstance(receipt, dict) and receipt.get('completed'):
                raw = str(receipt.get('image_path', ''))
                path = _file_path(raw)
                try:
                    valid = bool(path and all(receipt.get(key) == expected for key, expected in (
                        ('owner_id', attempt.owner_id), ('attempt_id', attempt.attempt_id),
                        ('scene_id', checkpoint.get('scene_id'))))
                        and hashlib.sha256(Path(path).read_bytes()).hexdigest() == receipt.get('image_sha256'))
                except OSError:
                    valid = False
                if valid:
                    artifacts[('file', path)] = CompletionArtifact('native:render', 'image', path,
                        'Your rendered PNG', 'Exported result', step_id='observe', preview_path=path, is_result=True)
                elif raw:
                    missing.add(raw)
    # Prefer this attempt's actual outputs; inputs remain explicitly labelled.
    ordered = tuple(sorted(artifacts.values(), key=lambda item: not item.is_result))
    return CompletionSummary(**base, achievements=achievements, artifacts=ordered,
                             missing_artifacts=len(missing))
