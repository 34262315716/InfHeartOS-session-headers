"""Bounded recognition jobs owned by the conversation, not the picker window."""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections.abc import Callable
from pathlib import Path
import time
from typing import TYPE_CHECKING

from .models import normalize_local_reference, normalize_local_reference_semantic
from .discovery import DiscoveryGrant, DiscoveryRequest
from .recognition_settings import RecognitionSettingsStore
from .focus_store import EVIDENCE_KEYS
from .performance import FOCUS_PERFORMANCE
from .semantics import LocalRecognitionService, RecognitionCache, RecognitionResult, RecognitionStatus, RecognitionTimings, _main_thread, _stamp, reference_identity_digest

if TYPE_CHECKING:
    from ..agent.attachment_inputs import PendingAttachment
    from ..agent.sessions.session import Session
    from ..panels.app import AIStudio


@dataclass(frozen=True)
class RecognitionQueueState:
    state: str = "idle"
    reason: str = ""
    reference_id: str = ""
    timings: RecognitionTimings | None = None


@dataclass
class _Job:
    session: Session
    session_id: str
    attachment_id: str
    reference_id: str
    digest: str
    binding: RecognitionStatus
    deadline: float
    force: bool = False
    state: str = "queued"
    reason: str = ""
    service: LocalRecognitionService | None = None
    timings: RecognitionTimings | None = None
    owned_item: PendingAttachment | None = None
    focus_digest: str = ""
    completion_pending: bool = False
    evidence_path: str = ""
    evidence_stamp: tuple[int, int, int] | None = None


@dataclass
class _DiscoveryJob:
    request: DiscoveryRequest
    grant: DiscoveryGrant
    binding: RecognitionStatus
    session: Session
    complete: Callable[[RecognitionResult], None]
    error: Callable[[str], None]
    current: Callable[[], bool]
    deadline: float
    automatic: bool = False
    force: bool = False
    state: str = "queued"
    reason: str = ""
    service: LocalRecognitionService | None = None
    timings: RecognitionTimings | None = None
    completion_pending: bool = False
    evidence_stamp: tuple[int, int, int] | None = None


class LocalRecognitionQueue:
    """At most two actual workers, including cancelled uploads still exiting."""
    def __init__(self, app: AIStudio, max_concurrent: int = 2) -> None:
        self.app = app
        self.max_concurrent = min(2, max(1, max_concurrent))
        self.settings = RecognitionSettingsStore(app.agent_panel.service.config.data_dir)
        self.settings.load()
        self.cache = RecognitionCache()
        self._probe = LocalRecognitionService(app, settings=self.settings, cache=self.cache)
        self._jobs: dict[tuple[str, str], _Job] = {}
        self._aliases: dict[tuple[str, str], tuple[str, str]] = {}
        self._discoveries: dict[str, _DiscoveryJob] = {}
        self._retiring: list[LocalRecognitionService] = []
        self._automatic_retiring: set[LocalRecognitionService] = set()
        self._scheduled = False
        self._closed = False
        self._reconcile_queued = False
        self._completed: list[tuple[_Job | _DiscoveryJob, RecognitionResult]] = []

    def reconcile_settings(self) -> bool:
        """Legacy callback retained; missing routes require an explicit selection."""
        self._reconcile_queued = False
        return False

    def status(self, session_id: str) -> RecognitionStatus:
        return self._probe.status(session_id)

    def _item(self, attachment_id: str, session_id: str) -> PendingAttachment | None:
        job = self._jobs.get((session_id, attachment_id))
        if job is not None and job.owned_item is not None:
            owned = job.owned_item
            record = self.app.asset_focus.get(owned.local_reference["focus_id"], resolve=False)
            if record is None:
                return None
            reference = record.reference()
            if reference_identity_digest(reference) != job.focus_digest:
                return None
            # Use the frozen worker's resolved evidence paths only while the
            # entire durable source identity still matches. Polling never
            # extracts packed images, scans image datablocks or hashes files.
            def resolved_paths(value: dict, frozen: dict) -> dict:
                value = dict(value)
                for key in EVIDENCE_KEYS:
                    if key in frozen:
                        value[key] = frozen[key]
                if isinstance(value.get("sample_reference"), dict):
                    value["sample_reference"] = resolved_paths(value["sample_reference"], frozen.get("sample_reference", {}))
                return value
            reference = resolved_paths(reference, owned.local_reference)
            return replace(owned, local_reference=reference)
        return next((item for item in self.app.agent_panel._pending_attachments.get(session_id, ())
                     if attachment_id in (item.id, *item.reference_aliases)), None)

    def state(self, attachment_id: str, session_id: str) -> RecognitionQueueState:
        # Painting a status badge must never resolve focus evidence or touch disk.
        # Jobs are reconciled by the main-thread poll, not by the drawing caller.
        key = (session_id, attachment_id)
        job = self._jobs.get(self._aliases.get(key, key))
        return (RecognitionQueueState(job.state, job.reason, job.reference_id, job.timings)
                if job is not None else RecognitionQueueState())

    def enqueue(self, item: PendingAttachment, session_id: str, *, force: bool = False) -> bool:
        _main_thread()
        if self._closed:
            return False
        current = self._item(item.id, session_id)
        if current is None and item.local_reference.get("focus_id") and "asset_focus" in self.app.__dict__:
            record = self.app.asset_focus.get(item.local_reference["focus_id"])
            if record is not None:
                current = replace(item, local_reference=record.reference())
        if current is None:
            return False
        reference = normalize_local_reference(current.local_reference)
        if not reference:
            return False
        binding = self.status(session_id)
        session = self.app.agent_panel.service.get_session(session_id)
        if session is None:
            return False
        key, digest = (session_id, current.id), reference_identity_digest(reference)
        previous = self._jobs.get(key)
        if (previous is not None and not force and previous.digest == digest
                and previous.binding.binding_id == binding.binding_id
                and previous.state in {"queued", "running", "succeeded", "failed", "cancelled"}):
            return False
        if previous is not None:
            self._cancel_job(previous)
        job = _Job(session, session_id, current.id, reference["id"], digest, binding,
                   time.monotonic() + self.settings.read().deadline_seconds, force)
        if reference.get("focus_id") and "asset_focus" in self.app.__dict__:
            job.owned_item = current
            record = self.app.asset_focus.get(reference["focus_id"], resolve=False)
            if record is None:
                return False
            job.focus_digest = reference_identity_digest(record.reference())
        self._jobs[key] = job
        self._aliases = {alias: owner for alias, owner in self._aliases.items() if owner != key}
        for alias in current.reference_aliases:
            self._aliases[(session_id, alias)] = key
        if not binding.ready:
            job.state, job.reason = "failed", binding.reason
            self._focus_state(job, "failed")
            return False
        self._focus_state(job, "queued")
        self._schedule()
        return True

    def discovery_state(self, request_id: str) -> RecognitionQueueState:
        job = self._discoveries.get(request_id)
        return RecognitionQueueState(job.state, job.reason, request_id, job.timings) if job else RecognitionQueueState()

    def enqueue_discovery(self, request: DiscoveryRequest, grant: DiscoveryGrant,
                          on_complete: Callable[[RecognitionResult], None], on_error: Callable[[str], None],
                          *, current: Callable[[], bool], automatic: bool = False, force: bool = False) -> bool:
        _main_thread()
        if self._closed:
            return False
        binding = self.status(request.session_id)
        session = self.app.agent_panel.service.get_session(request.session_id)
        if session is None:
            return False
        previous = self._discoveries.get(request.id)
        if (previous is not None and not force and previous.request.version_key == request.version_key
                and previous.binding.binding_id == binding.binding_id
                and previous.state in {"queued", "running", "succeeded", "failed", "cancelled"}):
            return False
        if previous is not None:
            self._cancel_discovery(previous)
        job = _DiscoveryJob(request, grant, binding, session, on_complete, on_error, current,
            time.monotonic() + self.settings.read().deadline_seconds, automatic, force)
        self._discoveries[request.id] = job
        if not binding.ready or not grant.allows(request, binding.binding_id):
            job.state = "failed"
            job.reason = binding.reason or "Local discovery authorization expired or its budget was exhausted"
            return False
        self._schedule()
        return True

    def _discovery_current(self, job: _DiscoveryJob) -> bool:
        panel = self.app.agent_panel
        status = self.status(job.request.session_id)
        return (not self._closed and panel._session_id == job.request.session_id
                and panel.service.get_session(job.request.session_id) is job.session
                and status.ready and status.binding_id == job.binding.binding_id and job.current())

    def _cancel_discovery(self, job: _DiscoveryJob) -> None:
        if job.service is not None:
            service, job.service = job.service, None
            service.cancel()
            if service.worker_running:
                self._retiring.append(service)
                if job.automatic:
                    self._automatic_retiring.add(service)
        job.state, job.reason = "cancelled", ""

    def cancel_discovery(self, request_id: str) -> None:
        _main_thread()
        job = self._discoveries.get(request_id)
        if job is not None:
            self._cancel_discovery(job)
        self._schedule()

    def _discovery_complete(self, job: _DiscoveryJob, result: RecognitionResult) -> None:
        if job.state == "running" and not job.completion_pending:
            job.completion_pending = True
            self._completed.append((job, result))
            self._schedule()

    def _apply_discovery_complete(self, job: _DiscoveryJob, result: RecognitionResult) -> None:
        if job.state != "running" or not self._discovery_current(job):
            job.state = "cancelled"
            return
        if not self._evidence_unchanged(job.request.evidence_path, job.evidence_stamp):
            self._discovery_failed(job, "The frozen local reference evidence changed; capture it again")
            return
        job.state = "succeeded"
        job.complete(result)
        self.app._tag_host_redraw()
        self._schedule()

    def _discovery_failed(self, job: _DiscoveryJob, reason: str) -> None:
        if job.state == "running" and self._discovery_current(job):
            job.state, job.reason = "failed", reason
            job.error(reason)
        else:
            job.state = "cancelled"
        self.app._tag_host_redraw()
        self._schedule()

    def _current(self, job: _Job) -> PendingAttachment | None:
        with FOCUS_PERFORMANCE.measure("recognition_validate"):
            return self._current_item(job)

    def _current_item(self, job: _Job) -> PendingAttachment | None:
        panel = self.app.agent_panel
        if (self._closed or (job.owned_item is None and panel._session_id != job.session_id)
                or panel.service.get_session(job.session_id) is not job.session):
            return None
        binding = self.status(job.session_id)
        if not binding.ready or binding.binding_id != job.binding.binding_id:
            return None
        item = self._item(job.attachment_id, job.session_id)
        if (item is None or item.local_reference.get("id") != job.reference_id
                or reference_identity_digest(item.local_reference) != job.digest):
            return None
        return item

    def _cancel_job(self, job: _Job) -> None:
        if job.state in {"queued", "running"}:
            self._focus_state(job, "unrecognized")
        if job.service is not None:
            service, job.service = job.service, None
            service.cancel()
            if service.worker_running:
                self._retiring.append(service)
        job.state, job.reason = "cancelled", ""

    def _focus_state(self, job: _Job, state: str) -> None:
        """Update only the still-owned focus through its revision guarded store."""
        panel = self.app.agent_panel
        if panel.service.get_session(job.session_id) is not job.session:
            return
        if job.owned_item is not None:
            item = self._item(job.attachment_id, job.session_id)
            if item is None or reference_identity_digest(item.local_reference) != job.digest:
                return
            if item.local_reference.get("focus_state") == state:
                return
            try:
                reference = self.app.asset_focus.update_state(item.local_reference, state)
            except (ValueError, RuntimeError, OSError):
                return
            job.owned_item = replace(item, local_reference=reference)
            job.digest = reference_identity_digest(reference)
            panel.sync_focus_reference(reference, persist=False)
            return
        if panel._session_id != job.session_id:
            return
        item = self._item(job.attachment_id, job.session_id)
        update = getattr(panel, "_update_pending_local_reference", None)
        if (item is None or not item.local_reference.get("focus_id") or update is None
                or item.local_reference.get("id") != job.reference_id
                or reference_identity_digest(item.local_reference) != job.digest):
            return
        if item.local_reference.get("focus_state") != state:
            before = dict(item.local_reference)
            applied = update(job.attachment_id, {"focus_state": state}, job.session_id,
                             expected_reference_id=job.reference_id)
            current = self._item(job.attachment_id, job.session_id)
            if applied and current is not None:
                # Some owners may revise their persisted record during this
                # presentation update. Adopt only our own revision advance;
                # a new generation/target must still invalidate the job.
                after = dict(current.local_reference)
                before.pop("focus_revision", None)
                after.pop("focus_revision", None)
                if reference_identity_digest(before) == reference_identity_digest(after):
                    job.digest = reference_identity_digest(current.local_reference)

    def _job_focus(self, job: _Job) -> str:
        """The marker a job recognizes: its frozen item's, or its draft reference's; memory only."""
        if job.owned_item is not None:
            return str(job.owned_item.local_reference.get("focus_id") or "")
        item = next((value for value in self.app.agent_panel._pending_attachments.get(job.session_id, ())
                     if job.attachment_id in (value.id, *value.reference_aliases)), None)
        return str(item.local_reference.get("focus_id") or "") if item is not None else ""

    def focus_state(self, focus_id: str) -> RecognitionQueueState:
        """A marker's latest recognition, whichever capture, draft or retry started it; draw-safe."""
        state = RecognitionQueueState()
        if focus_id:
            for job in self._jobs.values():
                if self._job_focus(job) == focus_id:
                    state = RecognitionQueueState(job.state, job.reason, job.reference_id, job.timings)
        return state

    def cancel_focus(self, focus_id: str) -> None:
        """Stop a marker's recognition; it keeps the name it has."""
        _main_thread()
        for job in tuple(self._jobs.values()):
            if job.state in {"queued", "running"} and self._job_focus(job) == focus_id:
                self._cancel_job(job)
        self._schedule()

    def cancel(self, attachment_id: str, session_id: str) -> None:
        _main_thread()
        item = self._item(attachment_id, session_id)
        job = self._jobs.get((session_id, item.id if item is not None else attachment_id))
        if job is not None:
            self._cancel_job(job)
        self._schedule()

    def _schedule(self) -> None:
        if self._closed or self._scheduled:
            return
        self._scheduled = True
        self.app.schedule_action(lambda _context: self.poll())

    def _complete(self, job: _Job, result: RecognitionResult) -> None:
        # Worker callbacks can all arrive through Timer in the same event. Only
        # queue the frozen result here; persistence runs one result per tick.
        if job.state == "running" and not job.completion_pending:
            job.completion_pending = True
            self._completed.append((job, result))
            self._schedule()

    def _apply_complete(self, job: _Job, result: RecognitionResult) -> None:
        if job.state != "running" or self._current(job) is None:
            job.state = "cancelled"
            return
        if not self._evidence_unchanged(job.evidence_path, job.evidence_stamp):
            self._failed(job, "The frozen local reference evidence changed; capture it again")
            return
        if job.owned_item is not None:
            item = self._current(job)
            updated = self.app.agent_panel.apply_focus_recognition(item,
                result.to_dict(model_key=job.binding.model_key), job.session_id) if item is not None else None
            applied = updated is not None
            if applied:
                job.owned_item = updated
                record = self.app.asset_focus.get(updated.local_reference["focus_id"], resolve=False)
                if record is not None:
                    job.focus_digest = reference_identity_digest(record.reference())
        else:
            applied = self.app.agent_panel.apply_local_reference_recognition(
                job.attachment_id, result.to_dict(model_key=job.binding.model_key), job.session_id,
                expected_reference_id=job.reference_id)
        job.state = "succeeded" if applied else "cancelled"
        # Auto naming may add a target snapshot; retain dedup against that exact
        # current presentation after successful application.
        current = self._item(job.attachment_id, job.session_id)
        if applied and current is not None:
            job.digest = reference_identity_digest(current.local_reference)
            self._focus_state(job, "ready")
        self.app._tag_host_redraw()
        self._schedule()

    def _failed(self, job: _Job, reason: str) -> None:
        if job.state == "running" and self._current(job) is not None:
            job.state, job.reason = "failed", reason
            self._focus_state(job, "failed")
        else:
            job.state = "cancelled"
        self.app._tag_host_redraw()
        self._schedule()

    def poll(self) -> None:
        with FOCUS_PERFORMANCE.measure("recognition_poll"):
            self._poll()

    @staticmethod
    def _evidence_unchanged(path: str, stamp: tuple[int, int, int] | None) -> bool:
        try:
            return bool(stamp is not None and _stamp(Path(path)) == stamp)
        except (OSError, ValueError):
            return False

    def _poll(self) -> None:
        _main_thread()
        self._scheduled = False
        if self._closed:
            return
        for job in tuple(self._jobs.values()):
            if job.state in {"queued", "running"} and self._current(job) is None:
                self._cancel_job(job)
            service = job.service
            if service is not None:
                service.poll()
                if not service.busy and not service.worker_running:
                    job.timings = service.last_timings
                    job.service = None
                    if job.state == "running" and not job.completion_pending:
                        job.state = "cancelled"
        self._retiring[:] = [service for service in self._retiring if service.worker_running]
        for discovery in tuple(self._discoveries.values()):
            if discovery.state in {"queued", "running"} and not self._discovery_current(discovery):
                self._cancel_discovery(discovery)
            service = discovery.service
            if service is not None:
                service.poll()
                if not service.busy and not service.worker_running:
                    discovery.timings = service.last_timings
                    discovery.service = None
                    if discovery.state == "running" and not discovery.completion_pending:
                        discovery.state = "cancelled"
        self._automatic_retiring.intersection_update(self._retiring)
        active = (len(self._retiring) + sum(job.service is not None or job.completion_pending for job in self._jobs.values())
                  + sum(job.service is not None or job.completion_pending for job in self._discoveries.values()))
        for job in tuple(self._jobs.values()):
            if active >= self.max_concurrent:
                break
            if job.state != "queued":
                continue
            if time.monotonic() >= job.deadline:
                job.state, job.reason = "failed", "Local recognition reached its total time limit; retry explicitly"
                self._focus_state(job, "failed")
                self.app._tag_host_redraw()
                continue
            item = self._current(job)
            if item is None:
                self._cancel_job(job)
                continue
            try:
                if job.owned_item is not None:
                    # Resolve authoritative packed bytes once when starting a
                    # worker, including repair of a changed extraction cache.
                    record = self.app.asset_focus.get(item.local_reference["focus_id"])
                    if record is None:
                        self._cancel_job(job)
                        continue
                    item = replace(item, local_reference=record.reference())
                    job.owned_item = item
                    job.digest = reference_identity_digest(item.local_reference)
                job.evidence_path = item.local_reference.get("evidence_path", "")
                job.evidence_stamp = _stamp(Path(job.evidence_path))
            except (OSError, ValueError):
                job.state, job.reason = "failed", "The frozen local reference evidence is unavailable or too large"
                self._focus_state(job, "failed")
                continue
            job.service = LocalRecognitionService(self.app, settings=self.settings, cache=self.cache)
            job.state = "running"
            self._focus_state(job, "recognizing")
            item = self._current(job)
            if item is None:
                self._cancel_job(job)
                continue
            started = job.service.start(item, job.session_id,
                lambda result, target=job: self._complete(target, result),
                lambda reason, target=job: self._failed(target, reason), deadline=job.deadline, bypass_cache=job.force,
                **({"current": lambda target=job: self._current(target) is not None} if job.owned_item is not None else {}))
            if started:
                active += 1
            elif job.state == "running":
                job.state, job.reason = "failed", "Local reference recognition could not start; try again"
                self._focus_state(job, "failed")
        automatic_active = len(self._automatic_retiring) + sum(
            job.automatic and job.service is not None for job in self._discoveries.values())
        for discovery in sorted(tuple(self._discoveries.values()), key=lambda job: job.automatic):
            if active >= self.max_concurrent:
                break
            if discovery.state != "queued" or (discovery.automatic and automatic_active >= 1):
                continue
            if time.monotonic() >= discovery.deadline:
                discovery.state = "running"
                self._discovery_failed(discovery, "Local recognition reached its total time limit; retry explicitly")
                continue
            if not self._discovery_current(discovery):
                self._cancel_discovery(discovery)
                continue
            try:
                discovery.evidence_stamp = _stamp(Path(discovery.request.evidence_path))
            except (OSError, ValueError):
                discovery.state = "running"
                self._discovery_failed(discovery, "The frozen local reference evidence is unavailable or too large")
                continue
            discovery.service = LocalRecognitionService(self.app, settings=self.settings, cache=self.cache)
            discovery.state = "running"
            started = discovery.service.start_discovery(discovery.request,
                lambda result, target=discovery: self._discovery_complete(target, result),
                lambda reason, target=discovery: self._discovery_failed(target, reason),
                current=lambda target=discovery: self._discovery_current(target),
                on_dispatch=lambda target=discovery: target.grant.consume(target.request, target.binding.binding_id),
                deadline=discovery.deadline, bypass_cache=discovery.force)
            if started:
                active += 1
                automatic_active += int(discovery.automatic)
            elif discovery.state == "running":
                self._discovery_failed(discovery, "Local reference recognition could not start; try again")
        if self._completed:
            # Manual clicks retain priority over optional automatic discovery.
            self._completed.sort(key=lambda value: isinstance(value[0], _DiscoveryJob) and value[0].automatic)
            completed, result = self._completed.pop(0)
            completed.completion_pending = False
            with FOCUS_PERFORMANCE.measure("recognition_apply"):
                if isinstance(completed, _DiscoveryJob):
                    self._apply_discovery_complete(completed, result)
                else:
                    self._apply_complete(completed, result)
        if (self._completed or self._retiring or any(job.state in {"queued", "running"} or job.service for job in self._jobs.values())
                or any(job.state in {"queued", "running"} or job.service for job in self._discoveries.values())):
            self._schedule()
        # Completed records are only UI status, never session history.
        if len(self._jobs) > 256:
            for key, job in tuple(self._jobs.items()):
                if len(self._jobs) <= 256:
                    break
                if job.service is None and job.state not in {"queued", "running"}:
                    self._jobs.pop(key, None)
                    self._aliases = {alias: owner for alias, owner in self._aliases.items() if owner != key}
        if len(self._discoveries) > 128:
            for key, discovery in tuple(self._discoveries.items()):
                if len(self._discoveries) <= 128:
                    break
                if discovery.service is None and discovery.state not in {"queued", "running"}:
                    self._discoveries.pop(key, None)

    def shutdown(self) -> None:
        _main_thread()
        self._closed = True
        for job in tuple(self._jobs.values()):
            self._cancel_job(job)
        for discovery in tuple(self._discoveries.values()):
            self._cancel_discovery(discovery)
            discovery.grant.invalidate()
        for service in self._retiring:
            service.shutdown()
        self._retiring.clear()
        self._automatic_retiring.clear()
        self._probe.shutdown()
        self._jobs.clear()
        self._aliases.clear()
        self._discoveries.clear()
        self._completed.clear()
        self.cache.clear()
