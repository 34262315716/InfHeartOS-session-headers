"""File-only lesson transitions with atomic, version-aware persistence.

The host reports verified outcomes through ``record_event``. Reading progress
never performs IO. Reopening a process pauses a running lesson until the host
has restored its practice context and explicitly resumes it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import threading
from typing import TypeAlias
from uuid import uuid4

from .catalog import COURSES, TrainingStep, get_course, get_step


JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
SCHEMA_VERSION = 1
MAX_PROGRESS_BYTES = 256 * 1024
_INVITATIONS = {"unseen", "offered", "dismissed", "accepted"}
_STATUSES = {"not_started", "active", "paused", "completed", "review_needed"}


class TrainingProgressError(ValueError):
    """A progress change needs user-visible recovery rather than data loss."""


@dataclass(frozen=True)
class CourseProgress:
    course_id: str = "first_canvas"
    version: int = 1
    status: str = "not_started"
    current_step_id: str = "prepare"
    completed_steps: tuple[str, ...] = ()
    skipped_steps: tuple[str, ...] = ()
    attempts: int = 0
    replay_step_id: str = ""

    @property
    def finished(self) -> bool:
        return self.status in {"completed", "review_needed"}


@dataclass(frozen=True)
class TrainingProgress:
    invitation: str = "unseen"
    courses: tuple[CourseProgress, ...] = ()
    active_course_id: str = "first_canvas"

    @property
    def should_invite(self) -> bool:
        return self.invitation == "unseen" and not self.courses

    def course(self, course_id: str = "first_canvas", version: int | None = None) -> CourseProgress:
        catalog = get_course(course_id)
        selected_version = catalog.version if version is None else version
        for progress in self.courses:
            if progress.course_id == course_id and progress.version == selected_version:
                return progress
        return CourseProgress(course_id, selected_version, current_step_id=catalog.steps[0].id)


def _read_string(value: JsonValue, allowed: set[str] | None = None) -> str:
    if not isinstance(value, str) or len(value) > 128 or (allowed is not None and value not in allowed):
        raise ValueError("Invalid training progress")
    return value


def _read_steps(value: JsonValue) -> tuple[str, ...]:
    if not isinstance(value, list) or len(value) > 128:
        raise ValueError("Invalid training step progress")
    values = tuple(_read_string(item) for item in value)
    if len(set(values)) != len(values):
        raise ValueError("Duplicate training step progress")
    return values


def _parse_progress(value: JsonValue) -> TrainingProgress:
    if not isinstance(value, dict):
        raise ValueError("Invalid training progress")
    if type(value.get("schema")) is not int:
        raise ValueError("Invalid training progress version")
    if value["schema"] != SCHEMA_VERSION:
        raise TrainingProgressError("This training progress was saved by an unsupported version")
    invitation = _read_string(value.get("invitation", "unseen"), _INVITATIONS)
    active_id = _read_string(value.get("active_course_id", "first_canvas"))
    records = value.get("courses", [])
    if not isinstance(records, list) or len(records) > 128:
        raise ValueError("Invalid training course progress")
    courses: list[CourseProgress] = []
    identities: set[tuple[str, int]] = set()
    catalog_by_id = {course.id: course for course in COURSES}
    if active_id not in catalog_by_id:
        raise TrainingProgressError("This training progress contains an unsupported course")
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Invalid training course progress")
        course_id = _read_string(record.get("course_id"))
        version, attempts = record.get("version"), record.get("attempts", 0)
        if type(version) is not int or version < 1 or type(attempts) is not int or attempts < 0:
            raise ValueError("Invalid training course version")
        identity = (course_id, version)
        if identity in identities:
            raise ValueError("Duplicate training course progress")
        identities.add(identity)
        status = _read_string(record.get("status"), _STATUSES)
        current_step = _read_string(record.get("current_step_id", ""))
        completed, skipped = _read_steps(record.get("completed_steps", [])), _read_steps(record.get("skipped_steps", []))
        replay = _read_string(record.get("replay_step_id", ""))
        if set(completed) & set(skipped):
            raise ValueError("A training step cannot be both completed and skipped")
        catalog = catalog_by_id.get(course_id)
        if catalog is None:
            raise TrainingProgressError("This training progress contains an unsupported course")
        if catalog is not None and version > catalog.version:
            raise TrainingProgressError("This course progress was saved by a newer version")
        if catalog is not None and version == catalog.version:
            ids = {step.id for step in catalog.steps}
            if not set((*completed, *skipped)).issubset(ids) or current_step not in ids | {""} or replay not in ids | {""}:
                raise ValueError("Invalid training course steps")
            if status in {"active", "paused", "not_started"} and not current_step:
                raise ValueError("The training course has no current step")
            if status == "completed" and (set(completed) != ids or skipped or current_step):
                raise ValueError("Incomplete training cannot be marked completed")
            if status == "review_needed" and (set((*completed, *skipped)) != ids or not skipped or current_step):
                raise ValueError("Invalid skipped training progress")
        courses.append(CourseProgress(course_id, version, "paused" if status == "active" else status,
                                      current_step, completed, skipped, attempts, replay))
    return TrainingProgress(invitation, tuple(courses), active_id)


class TrainingProgressStore:
    """One host-owned store; explicit transitions persist before changing memory."""

    def __init__(self, data_dir: str | Path, *, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else Path(data_dir) / "training_progress.json"
        self.load_error = ""
        self.read_only = False
        self.backup_path: Path | None = None
        self._progress = TrainingProgress()
        self._lock = threading.RLock()
        self._loaded = False
        self._original: bytes | None = None
        self._corrupt = False

    def load(self) -> TrainingProgress:
        with self._lock:
            self._progress, self.load_error, self.read_only = TrainingProgress(), "", False
            self._original, self._corrupt = None, False
            self.backup_path = None
            self._loaded = True
            try:
                if not self.path.exists():
                    return self._progress
                if self.path.stat().st_size > MAX_PROGRESS_BYTES:
                    self.read_only = True
                    self.load_error = "Training progress is too large to load safely"
                    return self._progress
                self._original = self.path.read_bytes()
                self._progress = _parse_progress(json.loads(self._original.decode("utf-8")))
            except TrainingProgressError as exc:
                self.read_only, self.load_error = True, str(exc)
            except (OSError, UnicodeError, ValueError, TypeError, RecursionError):
                self.load_error = "Training progress could not be loaded; the original will be preserved"
                self._corrupt = self._original is not None
                self.read_only = self._original is None
            return self._progress

    def read(self) -> TrainingProgress:
        with self._lock:
            return self._progress

    def current_course(self) -> CourseProgress:
        with self._lock:
            return self._progress.course(self._progress.active_course_id)

    def current_step(self) -> TrainingStep | None:
        progress = self.current_course()
        return get_step(progress.current_step_id, progress.course_id) if progress.current_step_id else None

    def _write(self, progress: TrainingProgress) -> TrainingProgress:
        if self.read_only:
            raise TrainingProgressError(self.load_error or "Training progress is read-only")
        existing = self.path.read_bytes() if self.path.exists() else None
        if existing != self._original:
            raise TrainingProgressError("Training progress changed elsewhere; reopen the training center")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._corrupt and existing is not None:
            backup = self.path.with_name(f"{self.path.name}.corrupt-{uuid4().hex}.bak")
            with backup.open("xb") as handle:
                handle.write(existing)
                handle.flush()
                os.fsync(handle.fileno())
            self.backup_path = backup
        payload = dict(schema=SCHEMA_VERSION, **asdict(progress))
        content = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        temporary = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self._progress, self._original, self._corrupt, self.load_error = progress, content, False, ""
        return progress

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def _write_course(self, progress: CourseProgress) -> TrainingProgress:
        courses = tuple(item for item in self._progress.courses
                        if (item.course_id, item.version) != (progress.course_id, progress.version))
        return self._write(replace(self._progress, invitation="accepted", courses=(*courses, progress), active_course_id=progress.course_id))

    def invite_seen(self) -> TrainingProgress:
        with self._lock:
            self._ensure_loaded()
            if self._progress.invitation != "unseen":
                return self._progress
            return self._write(replace(self._progress, invitation="offered"))

    def skip_invitation(self) -> TrainingProgress:
        with self._lock:
            self._ensure_loaded()
            return self._write(replace(self._progress, invitation="dismissed"))

    def start(self, course_id: str = "first_canvas") -> TrainingProgress:
        with self._lock:
            self._ensure_loaded()
            course = self._progress.course(course_id)
            if course.finished:
                return self._progress
            updated = replace(course, status="active", attempts=max(1, course.attempts))
            courses = tuple(item for item in self._progress.courses
                            if (item.course_id, item.version) != (updated.course_id, updated.version))
            return self._write(replace(self._progress, invitation="accepted", courses=(*courses, updated), active_course_id=course_id))

    def pause(self) -> TrainingProgress:
        with self._lock:
            self._ensure_loaded()
            course = self.current_course()
            return self._write_course(replace(course, status="paused")) if course.status == "active" else self._progress

    def resume(self) -> TrainingProgress:
        with self._lock:
            self._ensure_loaded()
            return self.start(self._progress.active_course_id)

    def _advance(self, course: CourseProgress, *, skipped: bool) -> TrainingProgress:
        step_id = course.current_step_id
        completed = tuple(item for item in course.completed_steps if item != step_id)
        skipped_steps = tuple(item for item in course.skipped_steps if item != step_id)
        completed += () if skipped else (step_id,)
        skipped_steps += (step_id,) if skipped else ()
        catalog = get_course(course.course_id)
        pending = tuple(step.id for step in catalog.steps if step.id not in (*completed, *skipped_steps))
        status = ("paused" if course.replay_step_id else "active") if pending else ("review_needed" if skipped_steps else "completed")
        return self._write_course(replace(course, completed_steps=completed, skipped_steps=skipped_steps,
                                          current_step_id=pending[0] if pending else "", status=status, replay_step_id=""))

    def record_event(self, event: str) -> TrainingProgress:
        """Accept only a verified outcome matching the current active step."""
        with self._lock:
            self._ensure_loaded()
            course = self.current_course()
            if course.status != "active" or not course.current_step_id:
                return self._progress
            if get_step(course.current_step_id, course.course_id).event != event:
                return self._progress
            return self._advance(course, skipped=False)

    def skip_step(self) -> TrainingProgress:
        with self._lock:
            self._ensure_loaded()
            course = self.current_course()
            return self._advance(course, skipped=True) if course.status == "active" else self._progress

    def restart(self, course_id: str = "first_canvas") -> TrainingProgress:
        with self._lock:
            self._ensure_loaded()
            course = self._progress.course(course_id)
            return self._write_course(CourseProgress(course_id, get_course(course_id).version, "active",
                                                     get_course(course_id).steps[0].id, attempts=course.attempts + 1))

    def replay_step(self, step_id: str, course_id: str = "first_canvas") -> TrainingProgress:
        """Reopen just this step; other results survive and the lesson pauses after it."""
        with self._lock:
            self._ensure_loaded()
            get_step(step_id, course_id)
            course = self._progress.course(course_id)
            return self._write_course(replace(course, status="active", current_step_id=step_id, replay_step_id=step_id,
                                              attempts=max(1, course.attempts),
                                              completed_steps=tuple(item for item in course.completed_steps if item != step_id),
                                              skipped_steps=tuple(item for item in course.skipped_steps if item != step_id)))
