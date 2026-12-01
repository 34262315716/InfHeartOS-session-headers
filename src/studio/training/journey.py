"""Durable per-attempt learning state; no transition submits a remote request.

Outcomes are accepted only from a matching host-owned identity. Pending task
bindings survive pause and restart, so the host can query them instead of
repeating a request. The legacy canvas progress file is deliberately untouched.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import threading
from typing import TypeAlias
from uuid import uuid4

from .curriculum import JOURNEY_COURSES, JourneyCourse, JourneyStep, get_journey_course, get_legacy_journey_course, is_capability_course
from .course_schema import course_from_payload, course_to_payload, validate_course
from .capabilities import ARTIFACT_TYPES, valid_id

JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
SCHEMA_VERSION = 2
MAX_PROGRESS_BYTES = 4 * 1024 * 1024
_TASK_STATES = {"reserved", "pending", "unknown", "succeeded", "failed", "cancelled"}
_STATUSES = {"active", "paused", "completed", "review_needed"}


class JourneyError(ValueError):
    """A refused transition leaves the previous durable state intact."""


@dataclass(frozen=True)
class TaskBinding:
    submission_key: str
    task_id: str = ""
    session_id: str = ""
    plan_id: str = ""
    status: str = "reserved"
    artifact_id: str = ""
    step_id: str = ""
    revision: int = 1


@dataclass(frozen=True)
class MaterialRecord:
    id: str
    type: str
    uri: str
    source: str
    step_id: str = ""
    output_id: str = ""
    task_id: str = ""
    attempt_id: str = ""
    verified: bool = True
    snapshot_json: str = ""

    @property
    def snapshot(self) -> dict[str, JsonValue]:
        """Return the immutable producer-time object facts as a fresh mapping."""
        return json.loads(self.snapshot_json) if self.snapshot_json else {}


@dataclass(frozen=True)
class JourneyAttempt:
    attempt_id: str
    course_id: str
    mode: str
    owner_id: str
    file_id: str
    version: int = 1
    status: str = "active"
    current_step_id: str = ""
    completed_steps: tuple[str, ...] = ()
    skipped_steps: tuple[str, ...] = ()
    session_id: str = ""
    plan_id: str = ""
    tasks: tuple[TaskBinding, ...] = ()
    event_ids: tuple[str, ...] = ()
    checkpoint_json: str = "{}"
    course_json: str = ""
    revision_history: tuple[str, ...] = ()
    materials: tuple[MaterialRecord, ...] = ()
    migrated_from: str = ""

    @property
    def course(self) -> JourneyCourse:
        return course_from_payload(json.loads(self.course_json), allow_builtin=True) if self.course_json else get_journey_course(self.course_id)

    @property
    def finished(self) -> bool:
        return self.status in {"completed", "review_needed"}

    @property
    def pending_tasks(self) -> tuple[TaskBinding, ...]:
        return tuple(task for task in self.tasks if task.status in {"reserved", "pending", "unknown"})

    @property
    def checkpoint(self) -> dict[str, JsonValue]:
        return json.loads(self.checkpoint_json)


@dataclass(frozen=True)
class JourneyProgress:
    invitation: str = "unseen"
    active_attempt_id: str = ""
    attempts: tuple[JourneyAttempt, ...] = ()
    course_snapshots: tuple[str, ...] = ()

    def latest(self, course_id: str, mode: str = "practice") -> JourneyAttempt | None:
        return next((item for item in reversed(self.attempts)
                     if item.course_id == course_id and item.mode == mode), None)


@dataclass(frozen=True)
class JourneyEvent:
    attempt_id: str
    file_id: str
    event: str
    event_id: str
    session_id: str = ""
    task_id: str = ""
    plan_id: str = ""
    artifact_id: str = ""
    success: bool = True
    verified: bool = True


def _string(value: JsonValue, *, empty: bool = True, limit: int = 512) -> str:
    if not isinstance(value, str) or len(value) > limit or (not empty and not value):
        raise JourneyError("Invalid training identity")
    return value


def _strings(value: JsonValue) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > 2048:
        raise JourneyError("Invalid training records")
    result = tuple(_string(item, empty=False) for item in value)
    if len(set(result)) != len(result):
        raise JourneyError("Duplicate training records")
    return result



def _serialize_course(course: JourneyCourse) -> str:
    return json.dumps(course_to_payload(validate_course(course)), ensure_ascii=False, allow_nan=False, sort_keys=True)


def _parse_history(value: JsonValue, course: JourneyCourse) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > 32:
        raise JourneyError("Invalid course revision history")
    history = tuple(_string(item, empty=False, limit=64 * 1024) for item in value)
    previous = 0
    for item in history:
        revision = course_from_payload(json.loads(item), allow_builtin=True)
        if revision.id != course.id or not previous < revision.revision < course.revision:
            raise JourneyError("Invalid course revision sequence")
        previous = revision.revision
    return history


def _validate_material_snapshot(material: MaterialRecord) -> None:
    value = material.snapshot_json
    if not isinstance(value, str):
        raise JourneyError("Invalid training object snapshot")
    if not value:
        return
    try:
        if material.type != "object" or len(value.encode("utf-8")) > 8192:
            raise JourneyError("Invalid training object snapshot")
        snapshot = json.loads(value)
        vectors = {"location", "rotation", "scale", "dimensions"}
        required = {"id", "type"} | vectors
        if (not isinstance(snapshot, dict) or not required.issubset(snapshot)
                or set(snapshot) - (required | {"name", "role"})
                or snapshot["id"] != material.uri):
            raise JourneyError("Training object snapshot does not match its material")
        for key in ("id", "type", "name", "role"):
            if key in snapshot:
                _string(snapshot[key], empty=key in {"name", "role"})
        for key in vectors:
            values = snapshot[key]
            if (not isinstance(values, list) or len(values) != 3
                    or any(type(item) not in {int, float} or not math.isfinite(item) for item in values)
                    or (key == "dimensions" and any(item < 0 for item in values))):
                raise JourneyError("Invalid training object snapshot geometry")
    except JourneyError:
        raise
    except (TypeError, OverflowError, UnicodeError, ValueError, RecursionError) as exc:
        raise JourneyError("Invalid training object snapshot") from exc


def _validate_material(material: MaterialRecord, course: JourneyCourse, attempt_id: str) -> MaterialRecord:
    if (not valid_id(material.id) or material.type not in ARTIFACT_TYPES
            or material.source not in {"generated", "imported", "builtin", "scene", "exported", "checkpoint"}
            or type(material.verified) is not bool or not material.verified
            or material.attempt_id != attempt_id or not isinstance(material.uri, str)
            or not material.uri or len(material.uri) > 4096):
        raise JourneyError("Invalid verified training material")
    if material.step_id:
        step = next((item for item in course.steps if item.id == material.step_id), None)
        if step is None or material.output_id != step.output_id or material.type != step.output_type:
            raise JourneyError("Training material does not match the declared output")
    elif material.output_id:
        raise JourneyError("An output material must name its producing step")
    if material.source == "generated" and not material.task_id:
        raise JourneyError("Generated material must retain its task identity")
    _validate_material_snapshot(material)
    return material


def _parse_materials(value: JsonValue, course: JourneyCourse, attempt_id: str) -> tuple[MaterialRecord, ...]:
    if not isinstance(value, list) or len(value) > 128:
        raise JourneyError("Invalid training material collection")
    result = []
    for row in value:
        if not isinstance(row, dict) or set(row) - MaterialRecord.__dataclass_fields__.keys():
            raise JourneyError("Invalid training material record")
        result.append(_validate_material(MaterialRecord(**row), course, attempt_id))
    if len({item.id for item in result}) != len(result):
        raise JourneyError("Duplicate training material identity")
    return tuple(result)

def _parse(payload: JsonValue) -> JourneyProgress:
    if not isinstance(payload, dict) or type(payload.get("schema")) is not int or payload["schema"] not in {1, SCHEMA_VERSION}:
        raise JourneyError("Unsupported training journey schema; the original is preserved")
    records = payload.get("attempts", [])
    if not isinstance(records, list) or len(records) > 1000:
        raise JourneyError("Invalid training attempts")
    attempts: list[JourneyAttempt] = []
    for row in records:
        if not isinstance(row, dict):
            raise JourneyError("Invalid training attempt")
        course_id = _string(row.get("course_id"), empty=False)
        snapshot = _string(row.get("course_json", ""), limit=64 * 1024)
        course = course_from_payload(json.loads(snapshot), allow_builtin=True) if snapshot else get_legacy_journey_course(course_id)
        if course.id != course_id:
            raise JourneyError("Course snapshot identity does not match its attempt")
        snapshot = snapshot or _serialize_course(course)
        version = row.get("version")
        if type(version) is not int or version != course.version:
            raise JourneyError("Unsupported training course version; the original is preserved")
        mode, status = _string(row.get("mode")), _string(row.get("status"))
        if mode not in {"demo", "live", "practice"} or status not in _STATUSES or (mode == "live" and not course.live_supported):
            raise JourneyError("Invalid training attempt mode or status")
        completed, skipped = _strings(row.get("completed_steps", [])), _strings(row.get("skipped_steps", []))
        ids = {step.id for step in course.steps}
        step = _string(row.get("current_step_id", ""))
        if set(completed) & set(skipped) or not set(completed + skipped).issubset(ids):
            raise JourneyError("Invalid training step progress")
        if status in {"completed", "review_needed"}:
            if step or set(completed + skipped) != ids or ((status == "completed") != (not skipped)):
                raise JourneyError("Incomplete training cannot be marked completed")
        elif step not in ids or step in completed + skipped:
            raise JourneyError("Invalid active training step")
        raw_tasks = row.get("tasks", [])
        if not isinstance(raw_tasks, list) or len(raw_tasks) > 256:
            raise JourneyError("Invalid training task bindings")
        tasks: list[TaskBinding] = []
        for task in raw_tasks:
            if not isinstance(task, dict) or task.get("status") not in _TASK_STATES:
                raise JourneyError("Invalid training task binding")
            task_step = _string(task.get("step_id", ""))
            if not task_step and payload["schema"] == 1:
                key = task.get("submission_key", "")
                task_step = key if key in ids else (step if task.get("status") in {"reserved", "pending", "unknown"} else "")
            revision = task.get("revision", 1)
            if (task_step and task_step not in ids) or type(revision) is not int or not 1 <= revision <= course.revision:
                raise JourneyError("Invalid training task step or revision")
            item = TaskBinding(*(_string(task.get(key, "")) for key in
                                 ("submission_key", "task_id", "session_id", "plan_id", "status", "artifact_id")), task_step, revision)
            if not item.submission_key or (item.status not in {"reserved", "unknown"} and not item.task_id):
                raise JourneyError("Invalid training task identity")
            # Restoring a task never means it is safe to submit again.
            tasks.append(replace(item, status="unknown") if item.status in {"reserved", "pending"} else item)
        task_ids = [task.task_id for task in tasks if task.task_id]
        if len(set(task_ids)) != len(task_ids):
            raise JourneyError("Duplicate training task identity")
        if len({task.submission_key for task in tasks}) != len(tasks):
            raise JourneyError("Duplicate training submission identity")
        checkpoint = _string(row.get("checkpoint_json", "{}"), limit=512 * 1024)
        if not isinstance(json.loads(checkpoint), dict):
            raise JourneyError("Invalid training checkpoint")
        attempt = JourneyAttempt(
            _string(row.get("attempt_id"), empty=False), course.id, mode,
            _string(row.get("owner_id"), empty=False), _string(row.get("file_id")), version,
            "paused" if status == "active" else status, step, completed, skipped,
            _string(row.get("session_id", "")), _string(row.get("plan_id", "")),
            tuple(tasks), _strings(row.get("event_ids", [])), checkpoint,
            snapshot, _parse_history(row.get("revision_history", []), course),
            _parse_materials(row.get("materials", []), course, _string(row.get("attempt_id"))),
            _string(row.get("migrated_from", "schema1:" + mode if payload["schema"] == 1 else "")))
        for material in attempt.materials:
            if material.source == "generated":
                task = next((item for item in attempt.tasks if item.task_id == material.task_id), None)
                if task is None or task.status != "succeeded" or (task.step_id and task.step_id != material.step_id):
                    raise JourneyError("Persisted generated material lost its task evidence")
        attempts.append(attempt)
    if len({item.attempt_id for item in attempts}) != len(attempts) or len({item.owner_id for item in attempts}) != len(attempts):
        raise JourneyError("Duplicate training attempt identity")
    active = _string(payload.get("active_attempt_id", ""))
    if active and active not in {item.attempt_id for item in attempts}:
        raise JourneyError("Unknown active training attempt")
    invitation = _string(payload.get("invitation", "unseen"))
    if invitation not in {"unseen", "offered", "dismissed", "accepted"}:
        raise JourneyError("Invalid training invitation")
    snapshots = payload.get("course_snapshots", [])
    if not isinstance(snapshots, list) or len(snapshots) > 128:
        raise JourneyError("Too many saved training courses")
    courses = tuple(_string(item, empty=False, limit=64 * 1024) for item in snapshots)
    parsed = [course_from_payload(json.loads(item), allow_builtin=True) for item in courses]
    if len({item.id for item in parsed}) != len(parsed):
        raise JourneyError("Duplicate saved training course")
    return JourneyProgress(invitation, active, tuple(attempts), courses)


class JourneyStore:
    """The host sends verified outcomes; draw paths use the memory-only accessors."""

    def __init__(self, data_dir: str | Path) -> None:
        self.directory = Path(data_dir) / "training_journey"
        self.path = self.directory / "progress.json"
        self.load_error = ""
        self.read_only = False
        self._progress = JourneyProgress()
        self._original: bytes | None = None
        self._loaded = False
        self._lock = threading.RLock()
        self._course_cache: dict[str, JourneyCourse] = {}
        self._catalog_progress: JourneyProgress | None = None
        self._catalog_courses: tuple[JourneyCourse, ...] = ()

    def load(self) -> JourneyProgress:
        with self._lock:
            self._loaded = True
            self._progress, self._original, self.load_error, self.read_only = JourneyProgress(), None, "", False
            try:
                if self.path.exists():
                    if self.path.stat().st_size > MAX_PROGRESS_BYTES:
                        raise JourneyError("Training progress is too large; the original is preserved")
                    self._original = self.path.read_bytes()
                    self._progress = _parse(json.loads(self._original.decode("utf-8")))
            except (OSError, ValueError, TypeError, UnicodeError, RecursionError) as exc:
                self.load_error, self.read_only = str(exc) or "Training progress could not be read", True
            return self._progress

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def read(self) -> JourneyProgress:
        return self._progress

    def current_attempt(self) -> JourneyAttempt | None:
        return next((item for item in self._progress.attempts if item.attempt_id == self._progress.active_attempt_id), None)

    def current_step(self) -> JourneyStep | None:
        attempt = self.current_attempt()
        return next((step for step in self.course_for(attempt).steps if step.id == attempt.current_step_id), None) if attempt else None

    def current_course(self) -> JourneyCourse | None:
        attempt = self.current_attempt()
        return self.course_for(attempt) if attempt else None

    def course_for(self, attempt: JourneyAttempt) -> JourneyCourse:
        key = attempt.course_json or attempt.course_id
        if key not in self._course_cache:
            self._course_cache[key] = attempt.course
        return self._course_cache[key]

    def list_courses(self) -> tuple[JourneyCourse, ...]:
        if self._catalog_progress is self._progress:
            return self._catalog_courses
        courses = {course.id: course for course in JOURNEY_COURSES}
        for snapshot in self._progress.course_snapshots:
            course = course_from_payload(json.loads(snapshot), allow_builtin=True)
            courses[course.id] = course
        for attempt in self._progress.attempts:
            if attempt.course_id not in courses:
                courses[attempt.course_id] = attempt.course
        self._catalog_courses = tuple(courses.values())
        self._catalog_progress = self._progress
        return self._catalog_courses

    def course(self, course_id: str) -> JourneyCourse:
        for course in self.list_courses():
            if course.id == course_id:
                return course
        raise JourneyError("Unknown saved training course")

    def register_course(self, course: JourneyCourse) -> JourneyCourse:
        with self._lock:
            self._ensure_loaded()
            course = validate_course(course)
            if course.source != "builtin" and course.id in {item.id for item in JOURNEY_COURSES}:
                raise JourneyError("A generated course cannot replace a built-in course")
            serialized = _serialize_course(course)
            snapshots = []
            for old in self._progress.course_snapshots:
                previous = course_from_payload(json.loads(old), allow_builtin=True)
                if previous.id == course.id:
                    if previous.revision > course.revision or (previous.revision == course.revision and old != serialized):
                        raise JourneyError("A saved course revision cannot be silently replaced")
                else:
                    snapshots.append(old)
            self._write(replace(self._progress, course_snapshots=(*snapshots, serialized)))
            return course

    def start_course(self, course: JourneyCourse, *, file_id: str = "", mode: str = "practice", session_id: str = "") -> JourneyAttempt:
        self.register_course(course)
        return self.start(course.id, mode, file_id=file_id, session_id=session_id)

    def legacy_pending_attempts(self) -> tuple[JourneyAttempt, ...]:
        return tuple(item for item in self._progress.attempts if item.mode in {"demo", "live"} and item.pending_tasks)

    def activate_attempt(self, attempt_id: str, *, file_id: str) -> JourneyAttempt:
        with self._lock:
            self._ensure_loaded()
            attempt = next((item for item in self._progress.attempts if item.attempt_id == attempt_id), None)
            if attempt is None or attempt.file_id != file_id:
                raise JourneyError("This practice belongs to another Blender file")
            self.pause()
            return self._set_attempt(replace(attempt, status="active" if not attempt.finished else attempt.status))

    def _write(self, progress: JourneyProgress) -> None:
        if (len(progress.attempts) > 1000 or len(progress.course_snapshots) > 128
                or any(len(item.tasks) > 256 or len(item.materials) > 128 or len(item.event_ids) > 2048
                       or len(item.revision_history) > 32 for item in progress.attempts)):
            raise JourneyError("Training history has reached its safe record limit")
        if self.read_only:
            raise JourneyError(self.load_error or "Training progress is read-only")
        existing = self.path.read_bytes() if self.path.exists() else None
        if existing != self._original:
            raise JourneyError("Training progress changed elsewhere; reopen the training center")
        content = (json.dumps(dict(schema=SCHEMA_VERSION, **asdict(progress)), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        if len(content) > MAX_PROGRESS_BYTES:
            raise JourneyError("Training history is full; preserve it before starting more attempts")
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.directory / f".progress-{uuid4().hex}.tmp"
        try:
            with temporary.open("xb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self._progress, self._original = progress, content

    def _set_attempt(self, attempt: JourneyAttempt) -> JourneyAttempt:
        found = any(item.attempt_id == attempt.attempt_id for item in self._progress.attempts)
        rows = tuple(attempt if item.attempt_id == attempt.attempt_id else item for item in self._progress.attempts)
        self._write(replace(self._progress, invitation="accepted", active_attempt_id=attempt.attempt_id,
                            attempts=rows if found else (*rows, attempt)))
        return attempt

    def invitation(self, state: str) -> None:
        if state not in {"offered", "dismissed", "accepted"}:
            raise JourneyError("Invalid training invitation")
        with self._lock:
            self._ensure_loaded()
            self._write(replace(self._progress, invitation=state))

    def start(self, course_id: str = "workbench", mode: str = "practice", *,
              file_id: str = "", session_id: str = "") -> JourneyAttempt:
        with self._lock:
            self._ensure_loaded()
            course = self.course(course_id)
            if mode in {"demo", "live"} and course.source == "builtin" and is_capability_course(course):
                raise JourneyError("Chapter courses use real practice; legacy demonstration modes are unavailable")
            if mode in {"demo", "live"} and course.source == "builtin":
                course = get_legacy_journey_course(course_id)
            if mode not in {"demo", "live", "practice"} or (mode == "live" and not course.live_supported):
                raise JourneyError("This lesson does not support this practice mode")
            self.pause()
            previous = self._progress.latest(course_id, mode)
            if previous and not previous.finished and previous.file_id == file_id:
                return self._set_attempt(replace(previous, status="active"))
            return self._set_attempt(JourneyAttempt(uuid4().hex, course_id, mode, uuid4().hex,
                                     file_id, course.version, current_step_id=course.steps[0].id,
                                     session_id=session_id, course_json=_serialize_course(course)))

    def restart(self, course_id: str | None = None, mode: str | None = None, *,
                file_id: str | None = None, session_id: str = "") -> JourneyAttempt:
        with self._lock:
            self._ensure_loaded()
            old = self.current_attempt()
            chosen_id = course_id or (old.course_id if old else "workbench")
            chosen_mode = mode or (old.mode if old else "practice")
            chosen_file = file_id if file_id is not None else (old.file_id if old else "")
            course = self.course(chosen_id)
            if chosen_mode in {"demo", "live"} and course.source == "builtin" and is_capability_course(course):
                raise JourneyError("Chapter courses use real practice; legacy demonstration modes are unavailable")
            if chosen_mode in {"demo", "live"} and course.source == "builtin":
                course = get_legacy_journey_course(chosen_id)
            if chosen_mode not in {"demo", "live", "practice"} or (chosen_mode == "live" and not course.live_supported):
                raise JourneyError("This lesson does not support this practice mode")
            self.pause()
            return self._set_attempt(JourneyAttempt(uuid4().hex, chosen_id, chosen_mode, uuid4().hex,
                                     chosen_file, course.version, current_step_id=course.steps[0].id,
                                     session_id=session_id, course_json=_serialize_course(course)))

    def pause(self) -> JourneyAttempt | None:
        with self._lock:
            self._ensure_loaded()
            attempt = self.current_attempt()
            return self._set_attempt(replace(attempt, status="paused")) if attempt and attempt.status == "active" else attempt

    def resume(self, *, file_id: str | None = None) -> JourneyAttempt:
        with self._lock:
            self._ensure_loaded()
            attempt = self._require_attempt()
            if file_id is not None and attempt.file_id != file_id:
                raise JourneyError("This practice belongs to another Blender file")
            return self._set_attempt(replace(attempt, status="active")) if not attempt.finished else attempt

    def _require_attempt(self) -> JourneyAttempt:
        attempt = self.current_attempt()
        if attempt is None:
            raise JourneyError("Start a training lesson first")
        return attempt

    def bind_identity(self, *, session_id: str = "", plan_id: str = "") -> JourneyAttempt:
        with self._lock:
            attempt = self._require_attempt()
            if attempt.session_id and session_id and session_id != attempt.session_id:
                raise JourneyError("A training attempt cannot change its conversation identity")
            return self._set_attempt(replace(attempt, session_id=session_id or attempt.session_id,
                                             plan_id=plan_id or attempt.plan_id))

    def reserve_submission(self, submission_key: str) -> TaskBinding:
        """Persist intent BEFORE the host submits. Existing intent must be queried."""
        with self._lock:
            attempt = self._require_attempt()
            if attempt.status != "active" or attempt.mode not in {"live", "practice"}:
                raise JourneyError("Only active live practice can submit a task")
            step = self.current_step()
            if step is None or self.dependency_issues(step, attempt):
                raise JourneyError("Resolve the step prerequisites before submitting")
            _string(submission_key, empty=False)
            if any(task.submission_key == submission_key for task in attempt.tasks):
                raise JourneyError("This submission already exists; query its task before retrying")
            if any((task.step_id == attempt.current_step_id and task.status in {"reserved", "pending", "unknown", "succeeded"})
                   or (not task.step_id and task.status in {"reserved", "pending", "unknown"}) for task in attempt.tasks):
                raise JourneyError("This step already owns a task; inspect its status before retrying")
            binding = TaskBinding(submission_key, session_id=attempt.session_id, plan_id=attempt.plan_id,
                                  step_id=attempt.current_step_id, revision=self.course_for(attempt).revision)
            self._set_attempt(replace(attempt, tasks=(*attempt.tasks, binding)))
            return binding

    def bind_task(self, task_id: str, *, submission_key: str = "", session_id: str = "", plan_id: str = "") -> TaskBinding:
        with self._lock:
            attempt = self._require_attempt()
            if attempt.mode not in {"live", "practice"}:
                raise JourneyError("Demo practice cannot own live service tasks")
            _string(task_id, empty=False)
            key = submission_key or attempt.current_step_id
            previous = next((item for item in attempt.tasks if item.submission_key == key), None)
            if previous and previous.task_id and previous.task_id != task_id:
                raise JourneyError("A submitted task cannot be silently replaced")
            if any(item.task_id == task_id and item.submission_key != key for item in attempt.tasks):
                raise JourneyError("This task is already bound to a different step")
            if attempt.session_id and session_id and attempt.session_id != session_id:
                raise JourneyError("Training task belongs to another conversation")
            if previous and previous.task_id == task_id and previous.status in {"succeeded", "failed", "cancelled"}:
                return previous
            binding = TaskBinding(key, task_id, session_id or attempt.session_id,
                                  plan_id or attempt.plan_id, "pending", step_id=previous.step_id if previous else attempt.current_step_id,
                                  revision=previous.revision if previous else self.course_for(attempt).revision)
            tasks = tuple(binding if item.submission_key == key else item for item in attempt.tasks)
            self._set_attempt(replace(attempt, tasks=tasks if previous else (*tasks, binding)))
            return binding

    def set_task_status(self, task_id: str, status: str, *, artifact_id: str = "") -> TaskBinding:
        with self._lock:
            if status not in _TASK_STATES - {"reserved"}:
                raise JourneyError("Invalid training task status")
            attempt = self._require_attempt()
            previous = next((item for item in attempt.tasks if item.task_id == task_id and task_id), None)
            if previous is None:
                raise JourneyError("Unknown training task")
            if previous.status in {"succeeded", "failed", "cancelled"} and previous.status != status:
                raise JourneyError("A finished task cannot change its result")
            if previous.artifact_id and artifact_id and previous.artifact_id != artifact_id:
                raise JourneyError("A finished task artifact cannot be silently replaced")
            binding = replace(previous, status=status, artifact_id=artifact_id or previous.artifact_id)
            self._set_attempt(replace(attempt, tasks=tuple(binding if item == previous else item for item in attempt.tasks)))
            return binding

    def save_checkpoint(self, payload: dict[str, JsonValue]) -> Path:
        with self._lock:
            attempt = self._require_attempt()
            serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False)
            if len(serialized) > 512 * 1024:
                raise JourneyError("Training checkpoint is too large")
            self._set_attempt(replace(attempt, checkpoint_json=serialized))
            return self.checkpoint_dir()

    def checkpoint_dir(self, attempt_id: str | None = None) -> Path:
        chosen = attempt_id or self._require_attempt().attempt_id
        if chosen not in {item.attempt_id for item in self._progress.attempts}:
            raise JourneyError("Unknown training attempt")
        # Use our generated identity, never a path received from event payloads.
        if not chosen.isalnum():
            raise JourneyError("Invalid training checkpoint identity")
        return self.directory / "attempts" / chosen

    def materials_for_current(self) -> tuple[MaterialRecord, ...]:
        attempt = self.current_attempt()
        return attempt.materials if attempt else ()

    def material_for_input(self, input_step: str, output_id: str, *, attempt: JourneyAttempt | None = None) -> MaterialRecord | None:
        attempt = attempt or self.current_attempt()
        return next((item for item in reversed(attempt.materials) if item.step_id == input_step and item.output_id == output_id and item.verified), None) if attempt else None

    def dependency_issues(self, step: JourneyStep, attempt: JourneyAttempt | None = None) -> tuple[str, ...]:
        attempt = attempt or self._require_attempt()
        issues = []
        for dependency in step.depends_on:
            if dependency in attempt.completed_steps:
                continue
            replacements = [item for item in step.inputs if item.step_id == dependency]
            if dependency not in attempt.skipped_steps or not replacements or any(
                    self.material_for_input(item.step_id, item.output_id, attempt=attempt) is None for item in replacements):
                issues.append("Complete or replace prerequisite: " + dependency)
        for item in step.inputs:
            material = self.material_for_input(item.step_id, item.output_id, attempt=attempt)
            if material is None or material.type != item.type:
                issues.append("Missing material: " + item.name)
        return tuple(issues)

    def record_material(self, material: MaterialRecord) -> MaterialRecord:
        """Attach a host-verified existing resource; never mark its producer done."""
        with self._lock:
            attempt = self._require_attempt()
            if attempt.status != "active":
                raise JourneyError("Resume practice before adding materials")
            material = _validate_material(material, self.course_for(attempt), attempt.attempt_id)
            if material.source == "generated":
                task = next((item for item in attempt.tasks if item.task_id == material.task_id), None)
                if task is None or task.status != "succeeded" or (task.step_id and task.step_id != material.step_id):
                    raise JourneyError("Generated materials require a successful matching task")
            previous = next((item for item in attempt.materials if item.id == material.id), None)
            if previous and previous != material:
                raise JourneyError("A material identity cannot be silently replaced")
            if previous:
                return previous
            self._set_attempt(replace(attempt, materials=(*attempt.materials, material)))
            return material

    def revise_course(self, course: JourneyCourse) -> JourneyAttempt:
        """Replace only future instructions. Submitted work and outputs stay bound."""
        with self._lock:
            attempt = self._require_attempt()
            previous = self.course_for(attempt)
            course = validate_course(course)
            if course.id != previous.id or course.version != previous.version or course.source != previous.source or course.revision != previous.revision + 1:
                raise JourneyError("A changed goal must create the next course revision")
            if len(attempt.revision_history) >= 32:
                raise JourneyError("This attempt has reached its revision limit")
            old_steps = {item.id: item for item in previous.steps}
            new_steps = {item.id: item for item in course.steps}
            protected = set(attempt.completed_steps) | {task.step_id for task in attempt.tasks if task.step_id}
            # Old bindings did not carry step IDs. Preserve the active legacy
            # step whenever an unresolved task could still finish against it.
            if any(not task.step_id for task in attempt.pending_tasks):
                protected.add(attempt.current_step_id)
            if any(step_id not in new_steps or old_steps[step_id] != new_steps[step_id] for step_id in protected):
                raise JourneyError("A course revision cannot change completed or submitted steps")
            for material in attempt.materials:
                _validate_material(material, course, attempt.attempt_id)
            if set(attempt.skipped_steps) - new_steps.keys():
                raise JourneyError("A revision must retain the record of skipped steps")
            pending = [item.id for item in course.steps if item.id not in attempt.completed_steps + attempt.skipped_steps]
            next_step = attempt.current_step_id if attempt.current_step_id in pending else (pending[0] if pending else "")
            serialized = _serialize_course(course)
            updated = replace(attempt, course_json=serialized,
                revision_history=(*attempt.revision_history, attempt.course_json or _serialize_course(previous)),
                current_step_id=next_step, status=("paused" if attempt.status == "paused" else "active") if pending else ("review_needed" if attempt.skipped_steps else "completed"))
            snapshots = tuple(snapshot for snapshot in self._progress.course_snapshots
                if course_from_payload(json.loads(snapshot), allow_builtin=True).id != course.id)
            progress = replace(self._progress, course_snapshots=(*snapshots, serialized),
                attempts=tuple(updated if item.attempt_id == attempt.attempt_id else item for item in self._progress.attempts))
            self._write(progress)
            return updated

    def _advance(self, attempt: JourneyAttempt, *, skipped: bool, event_id: str = "") -> JourneyAttempt:
        step_id = attempt.current_step_id
        completed = attempt.completed_steps + (() if skipped else (step_id,))
        skipped_steps = attempt.skipped_steps + ((step_id,) if skipped else ())
        pending = [step.id for step in self.course_for(attempt).steps if step.id not in completed + skipped_steps]
        projected = replace(attempt, completed_steps=completed, skipped_steps=skipped_steps)
        ready = [step.id for step in self.course_for(attempt).steps if step.id in pending and not self.dependency_issues(step, projected)]
        return self._set_attempt(replace(projected,
                     current_step_id=ready[0] if ready else (pending[0] if pending else ""),
                     status="active" if pending else ("review_needed" if skipped_steps else "completed"),
                     event_ids=(*attempt.event_ids, event_id) if event_id else attempt.event_ids))

    def skip_step(self) -> JourneyAttempt:
        with self._lock:
            attempt = self._require_attempt()
            if attempt.status != "active" or not attempt.current_step_id:
                return attempt
            if any((not task.step_id or task.step_id == attempt.current_step_id) and task.status in {"reserved", "pending", "unknown"} for task in attempt.tasks):
                raise JourneyError("Resolve the submitted task before skipping this step")
            return self._advance(attempt, skipped=True)

    def record_event(self, event: JourneyEvent, *, materials: tuple[MaterialRecord, ...] = ()) -> bool:
        with self._lock:
            self._ensure_loaded()
            attempt, step = self.current_attempt(), self.current_step()
            if (attempt is None or step is None or attempt.status != "active" or not event.success
                    or not event.verified or not event.event_id or event.event_id in attempt.event_ids
                    or event.attempt_id != attempt.attempt_id or event.file_id != attempt.file_id
                    or event.event != step.event_for(attempt.mode)):
                return False
            if attempt.session_id and event.session_id != attempt.session_id:
                return False
            if attempt.plan_id and (step.id in {"approve", "build", "adjust"} or step.capability_id == "genesis.approve") and event.plan_id != attempt.plan_id:
                return False
            if attempt.mode in {"live", "practice"} and step.requires_task:
                task = next((item for item in attempt.tasks if item.task_id == event.task_id and item.task_id), None)
                if task is None or task.status != "succeeded" or (task.step_id and task.step_id != step.id):
                    return False
                if task.session_id and task.session_id != event.session_id:
                    return False
                if task.plan_id and task.plan_id != event.plan_id:
                    return False
                if step.requires_artifact and (not event.artifact_id or task.artifact_id != event.artifact_id):
                    return False
            if self.dependency_issues(step, attempt):
                return False
            if materials:
                try:
                    validated = tuple(_validate_material(item, self.course_for(attempt), attempt.attempt_id) for item in materials)
                except (ValueError, TypeError):
                    return False
                if any(item.step_id != step.id or item.task_id != event.task_id for item in validated):
                    return False
                if any(item.id in {old.id for old in attempt.materials} for item in validated):
                    return False
                attempt = replace(attempt, materials=(*attempt.materials, *validated))
            if step.output_id and not any(item.step_id == step.id and item.output_id == step.output_id
                                          and item.type == step.output_type and (not step.requires_task or (item.task_id == event.task_id and item.source not in {"imported", "builtin"})) for item in attempt.materials):
                return False
            self._advance(attempt, skipped=False, event_id=event.event_id)
            return True
