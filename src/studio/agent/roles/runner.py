"""Resumable background execution for mounted role tasks."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Iterable

from .manager import RoleSystem
from .models import RoleAssignment, StageRequirement, TaskJob
from ...inbox.milestones import record_milestone


@dataclass(frozen=True)
class StageResult:
    """Result returned by the host AgentService for one role assignment."""

    status: str = "accepted"
    summary: str = ""
    artifacts: tuple[str, ...] = ()
    session_ids: tuple[str, ...] = ()
    quality: float = 0.0
    reviewer_confidence: float = 0.0
    difficulty: float = 0.5
    memory: str = ""
    memory_tags: tuple[str, ...] = ()
    error: str = ""
    evidence_verified: bool = False
    retryable: bool = False


StageExecutor = Callable[
    [TaskJob, StageRequirement, RoleAssignment, threading.Event],
    StageResult,
]
JobUpdate = Callable[[TaskJob], None]


class RoleJobRunner:
    """Run mounted jobs without touching Blender RNA from the worker thread."""

    def __init__(
        self,
        system: RoleSystem,
        execute_stage: StageExecutor,
        *,
        on_update: JobUpdate | None = None,
    ) -> None:
        self.system = system
        self.execute_stage = execute_stage
        self.on_update = on_update
        self._lock = threading.RLock()
        self._stop_events: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}

    def _notify(self, job: TaskJob) -> None:
        self.system.save_job(job)
        if self.on_update is not None:
            try:
                self.on_update(job)
            except Exception:
                pass

    def is_running(self, job_id: str) -> bool:
        with self._lock:
            thread = self._threads.get(job_id)
            return bool(thread is not None and thread.is_alive())

    def start(self, job_id: str) -> TaskJob:
        job = self.system.get_job(job_id)
        if job is None:
            raise ValueError(f"Unknown task job: {job_id}")
        if job.card_task:
            raise ValueError("Local card tasks must resume through their originating conversation")
        with self._lock:
            current = self._threads.get(job.id)
            if current is not None and current.is_alive():
                return job
            if job.status in {"completed", "failed", "cancelled"}:
                raise ValueError(f"Task job is terminal: {job.status}")
            if job.status == "partial":
                raise ValueError("Review this stage's existing output before starting another run")
            cancel = threading.Event()
            self._stop_events[job.id] = cancel
            job.status = "queued"
            job.last_error = ""
            self._notify(job)
            thread = threading.Thread(
                target=self._run,
                args=(job, cancel),
                name=f"role-job-{job.id[:12]}",
                daemon=True,
            )
            self._threads[job.id] = thread
            thread.start()
        return job

    def stop(self, job_id: str) -> bool:
        with self._lock:
            cancel = self._stop_events.get(job_id)
        if cancel is None:
            return False
        cancel.set()
        return True

    def resume(self, job_id: str) -> TaskJob:
        return self.start(job_id)

    def shutdown(self) -> None:
        with self._lock:
            events = list(self._stop_events.values())
            threads = list(self._threads.values())
        for event in events:
            event.set()
        for thread in threads:
            thread.join(timeout=1.0)

    def _assignments_for(self, job: TaskJob, stage_id: str) -> list[RoleAssignment]:
        return [item for item in job.team.assignments if item.stage_id == stage_id]

    def _set_state_working(self, state_id: str, job_id: str, working: bool) -> None:
        state = self.system.store.load_role_state(state_id)
        if state is None:
            return
        state.status = "working" if working else "available"
        state.current_job_id = job_id if working else ""
        state.updated_at = time.time()
        self.system.store.save_role_state(state)

    def _run(self, job: TaskJob, cancel: threading.Event) -> None:
        try:
            job.status = "running"
            self._notify(job)
            while job.current_stage_index < len(job.workflow.stages):
                if cancel.is_set():
                    job.status = "paused"
                    job.last_error = "Task was stopped; resume from the last checkpoint."
                    self._notify(job)
                    return
                stage = job.workflow.stages[job.current_stage_index]
                checkpoint = job.checkpoint_for(stage.id)
                assignments = self._assignments_for(job, stage.id)
                if not assignments:
                    checkpoint.status = "blocked"
                    checkpoint.error = "No role assignment is available for this stage."
                    job.status = "blocked"
                    job.last_error = checkpoint.error
                    self._notify(job)
                    return

                checkpoint.status = "running"
                checkpoint.attempt += 1
                checkpoint.started_at = time.time()
                checkpoint.error = ""
                self._notify(job)
                results: list[StageResult] = []
                for assignment in assignments:
                    if cancel.is_set():
                        checkpoint.status = "paused"
                        checkpoint.error = "Task was stopped during this stage."
                        job.status = "paused"
                        job.last_error = checkpoint.error
                        self._notify(job)
                        return
                    self._set_state_working(assignment.role_state_id, job.id, True)
                    try:
                        result = self.execute_stage(job, stage, assignment, cancel)
                    except Exception as exc:
                        result = StageResult(
                            status="failed",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    finally:
                        self._set_state_working(assignment.role_state_id, job.id, False)
                    results.append(result)
                    if cancel.is_set() or result.status == "paused":
                        checkpoint.status = "paused"
                        checkpoint.error = result.error or "Task was stopped during this stage."
                        job.status = "paused"
                        job.last_error = checkpoint.error
                        self._notify(job)
                        return
                    if result.status not in {"accepted", "partial"}:
                        break

                failed = next(
                    (result for result in results if result.status not in {"accepted", "partial"}),
                    None,
                )
                if failed is not None:
                    if failed.retryable and checkpoint.attempt <= job.retry_limit:
                        checkpoint.status = "retry"
                        checkpoint.error = failed.error or "Stage did not pass."
                        self._notify(job)
                        continue
                    checkpoint.status = "failed"
                    checkpoint.error = failed.error or "Stage did not pass."
                    checkpoint.finished_at = time.time()
                    job.status = "failed"
                    job.last_error = checkpoint.error
                    self._notify(job)
                    for assignment in assignments:
                        self.system.settle_stage(
                            job,
                            stage_id=stage.id,
                            role_state_id=assignment.role_state_id,
                            outcome="failed",
                            quality=0.0,
                            reviewer_confidence=0.5,
                            difficulty=0.5,
                            capability_tags=stage.required_tags,
                            summary=checkpoint.error,
                        )
                    return

                summary = "\n".join(result.summary for result in results if result.summary).strip()
                artifacts = tuple(
                    item
                    for result in results
                    for item in result.artifacts
                    if item
                )
                session_ids = tuple(
                    item
                    for result in results
                    for item in result.session_ids
                    if item
                )
                checkpoint.status = "completed"
                checkpoint.output_summary = summary
                checkpoint.artifacts = artifacts
                checkpoint.session_ids = session_ids
                checkpoint.finished_at = time.time()
                job.artifacts.extend(item for item in artifacts if item not in job.artifacts)
                if any(result.status != "accepted" or not result.evidence_verified or not result.artifacts for result in results):
                    checkpoint.status = "partial"
                    checkpoint.error = "Review the stage result before continuing; completion evidence is missing or partial."
                    job.status, job.last_error = "partial", checkpoint.error
                    self._notify(job)
                    return
                for assignment, result in zip(assignments, results):
                    self.system.settle_stage(
                        job,
                        stage_id=stage.id,
                        role_state_id=assignment.role_state_id,
                        outcome=result.status,
                        quality=result.quality,
                        reviewer_confidence=result.reviewer_confidence,
                        difficulty=result.difficulty,
                        capability_tags=stage.required_tags,
                        evidence=result.artifacts,
                        summary=result.summary,
                    )
                    if result.memory.strip():
                        self.system.add_memory(
                            assignment.role_state_id,
                            result.memory,
                            kind="episodic",
                            scope="role",
                            tags=result.memory_tags or stage.required_tags,
                            source_job_id=job.id,
                            source_artifacts=result.artifacts,
                            confidence=result.reviewer_confidence,
                            approved=False,
                        )
                job.current_stage_index += 1
                job.touch()
                self._notify(job)

            job.status = "completed"
            job.last_error = ""
            self._notify(job)
            if (len(job.workflow.stages) > 1
                    and all(job.checkpoint_for(stage.id).status == "completed"
                            for stage in job.workflow.stages)):
                record_milestone(job.inbox_owner_key, "workflow_completed", job.id)
        finally:
            with self._lock:
                self._stop_events.pop(job.id, None)
                self._threads.pop(job.id, None)


__all__ = ["RoleJobRunner", "StageExecutor", "StageResult"]
