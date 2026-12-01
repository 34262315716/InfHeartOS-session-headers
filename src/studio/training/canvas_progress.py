"""Adapt the existing offline document host to verified JourneyStore attempts.

This facade never writes the legacy ``training_progress.json`` or fabricates
materials from old completion flags. The host can retain that store to resume
old practice in place, while all new workshops use CourseExecutor. The shared
JourneyStore stays the single writer of new progress and output evidence.
"""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from .canvas_course import (CANVAS_COURSE, CANVAS_COURSE_ID, canvas_replay_course,
                            canvas_replay_step, is_canvas_course)
from .catalog import FIRST_CANVAS, TrainingStep, get_step
from .executor import CourseExecutor
from .journey import JsonValue, JourneyAttempt, JourneyError, JourneyEvent, JourneyStore, MaterialRecord
from .progress import CourseProgress, TrainingProgress


class CanvasProgressAdapter:
    """A memory-readable legacy host interface bound to one new-format attempt.

    ``start`` returns the legacy view for the editor host. ``attempt`` exposes
    the durable record for the shared coach and completion page. Events are
    accepted only while this exact file/attempt is the store's active owner.
    """

    def __init__(self, store: JourneyStore, *, file_id: str, attempt_id: str = "") -> None:
        self.journey_store = store
        self.executor = CourseExecutor(store)
        self.file_id = file_id
        self.attempt_id = attempt_id
        self.last_accepted = False
        if attempt_id:
            self._require_attempt()

    def _owns(self, attempt: JourneyAttempt) -> bool:
        return (attempt.file_id == self.file_id and attempt.mode == "practice"
                and is_canvas_course(attempt.course_id)
                and self.journey_store.course_for(attempt).source == "builtin")

    @property
    def attempt(self) -> JourneyAttempt | None:
        return next((item for item in self.journey_store.read().attempts
                     if item.attempt_id == self.attempt_id and self._owns(item)), None)

    @property
    def path(self) -> Path:
        return self.journey_store.path

    @property
    def read_only(self) -> bool:
        return self.journey_store.read_only

    @property
    def load_error(self) -> str:
        return self.journey_store.load_error

    def _require_attempt(self) -> JourneyAttempt:
        attempt = self.attempt
        if attempt is None:
            raise JourneyError("This practice belongs to another Blender file")
        return attempt

    def _active_attempt(self) -> JourneyAttempt | None:
        attempt = self.attempt
        current = self.journey_store.current_attempt()
        return attempt if (attempt is not None and current is not None
                           and current.attempt_id == attempt.attempt_id
                           and attempt.status == "active") else None

    @staticmethod
    def _check_course(course_id: str) -> None:
        if course_id not in {FIRST_CANVAS.id, CANVAS_COURSE_ID}:
            raise JourneyError("Unknown training course")

    def load(self) -> TrainingProgress:
        """Reload shared progress only when the host explicitly reopens the board."""
        self.journey_store.load()
        self.last_accepted = False
        return self.read()

    def current_course(self) -> CourseProgress:
        attempt = self.attempt
        if attempt is None:
            return CourseProgress()
        count = sum(item.course_id == attempt.course_id and item.file_id == self.file_id
                    for item in self.journey_store.read().attempts)
        return CourseProgress(
            course_id=FIRST_CANVAS.id, version=FIRST_CANVAS.version,
            status=attempt.status, current_step_id=attempt.current_step_id,
            completed_steps=attempt.completed_steps, skipped_steps=attempt.skipped_steps,
            attempts=count, replay_step_id=(canvas_replay_step(attempt.course_id)
                                           if not attempt.finished else ""),
        )

    def current_step(self) -> TrainingStep | None:
        progress = self.current_course()
        return get_step(progress.current_step_id) if progress.current_step_id else None

    def read(self) -> TrainingProgress:
        return TrainingProgress(
            invitation=self.journey_store.read().invitation,
            courses=(self.current_course(),) if self.attempt is not None else (),
            active_course_id=FIRST_CANVAS.id,
        )

    def start(self, course_id: str = FIRST_CANVAS.id) -> TrainingProgress:
        self._check_course(course_id)
        attempt = self.attempt
        if attempt is None:
            attempt = self.journey_store.start_course(CANVAS_COURSE, file_id=self.file_id)
            self.attempt_id = attempt.attempt_id
        elif not attempt.finished:
            self.journey_store.activate_attempt(attempt.attempt_id, file_id=self.file_id)
        return self.read()

    def restart(self, course_id: str = FIRST_CANVAS.id) -> TrainingProgress:
        self._check_course(course_id)
        self.journey_store.register_course(CANVAS_COURSE)
        attempt = self.journey_store.restart(CANVAS_COURSE_ID, "practice", file_id=self.file_id)
        self.attempt_id = attempt.attempt_id
        self.last_accepted = False
        return self.read()

    def pause(self) -> TrainingProgress:
        if self._active_attempt() is not None:
            self.journey_store.pause()
        return self.read()

    def resume(self) -> TrainingProgress:
        return self.start()

    def begin_replay(self, step_id: str, *, source_attempt_id: str = "") -> JourneyAttempt:
        """Create independent practice; the source history and outputs stay intact."""
        course = canvas_replay_course(step_id)
        source = self.attempt
        if source_attempt_id:
            source = next((item for item in self.journey_store.read().attempts
                           if item.attempt_id == source_attempt_id and self._owns(item)), None)
        if source is None or not source.finished or source.course_id != CANVAS_COURSE_ID:
            raise JourneyError("Finish this lesson before practicing an individual step")
        self.journey_store.register_course(course)
        attempt = self.journey_store.restart(course.id, "practice", file_id=self.file_id)
        self.attempt_id = attempt.attempt_id
        self.journey_store.save_checkpoint({"canvas_replay_step_id": step_id,
                                           "canvas_source_attempt_id": source.attempt_id})
        self.last_accepted = False
        return self._require_attempt()

    def replay_step(self, step_id: str, course_id: str = FIRST_CANVAS.id) -> TrainingProgress:
        self._check_course(course_id)
        self.begin_replay(step_id)
        return self.read()

    def skip_step(self) -> TrainingProgress:
        self.last_accepted = False
        if self._active_attempt() is not None:
            self.executor.skip()
        return self.read()

    def record_event(self, event: str, *, output_path: str = "", object_id: str = "",
                     object_snapshot: dict[str, JsonValue] | None = None,
                     event_id: str = "", success: bool = True, verified: bool = True,
                     attempt_id: str | None = None, file_id: str | None = None) -> TrainingProgress:
        """Commit only matching successful host observations and real output records.

        File existence is checked after the editor reports success. Object
        existence remains the Blender host's responsibility; its immutable
        object snapshot is validated by JourneyStore before atomic commitment.
        """
        self.last_accepted = False
        attempt = self._active_attempt()
        command = self.executor.prepare() if attempt is not None else None
        if (attempt is None or command is None or not command.available or not success
                or not verified or event != command.event
                or attempt_id is not None and attempt_id != attempt.attempt_id
                or file_id is not None and file_id != self.file_id):
            return self.read()
        materials: tuple[MaterialRecord, ...] = ()
        if command.output_id:
            uri, snapshot_json = "", ""
            if event in {"export", "save"}:
                uri = _verified_file(output_path, ".png" if event == "export" else ".ihoedit")
                source = "exported"
            elif event == "apply":
                if object_id and object_snapshot is not None and object_snapshot.get("id") == object_id:
                    try:
                        snapshot_json = json.dumps(object_snapshot, allow_nan=False, sort_keys=True)
                        uri = object_id
                    except (TypeError, ValueError, OverflowError):
                        return self.read()
                source = "scene"
            else:
                return self.read()
            if not uri:
                return self.read()
            materials = (MaterialRecord(
                id="canvas_" + uuid4().hex, type=command.output_type, uri=uri, source=source,
                step_id=command.step_id, output_id=command.output_id,
                attempt_id=attempt.attempt_id, snapshot_json=snapshot_json,
            ),)
        evidence = JourneyEvent(attempt.attempt_id, self.file_id, event,
                                event_id or uuid4().hex, success=success, verified=verified)
        self.last_accepted = self.executor.commit(evidence, materials=materials)
        return self.read()


def _verified_file(value: str, suffix: str) -> str:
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
