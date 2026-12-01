"""Independent bounded evidence preparation; closing a picker does not cancel it."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from time import monotonic
from typing import Callable, ParamSpec, TypeVar
from uuid import uuid4

from ..agent.attachment_inputs import CapturePlaceholder


Parameters = ParamSpec("Parameters")
Result = TypeVar("Result")
MAX_CAPTURE_JOBS = 16


@dataclass
class CaptureJob:
    session_id: str
    placeholder: CapturePlaceholder
    file_id: str = ""
    generation: str = field(default_factory=lambda: uuid4().hex)
    created_at: float = field(default_factory=monotonic)
    future: Future | None = None
    cancelled: bool = False
    recognize: bool = True
    video_path: str = ""
    metadata: dict = field(default_factory=dict)
    draft_epoch: int = 0
    attach_to_draft: bool = True
    portable: bool = False
    project_snapshot: tuple[int, str, str] | None = None


@dataclass(frozen=True)
class CaptureHandle:
    """Stable batch identity; focus identity becomes available after scene pick."""
    capture_id: str
    session_id: str
    draft_epoch: int
    job: CaptureJob | None = field(default=None, repr=False, compare=False)
    existing_focus_id: str = ""

    @property
    def attachment_id(self) -> str:
        return self.capture_id

    @property
    def focus_id(self) -> str:
        return self.job.metadata.get("focus_id", "") if self.job is not None else self.existing_focus_id

    @property
    def attached(self) -> bool:
        return self.job.attach_to_draft if self.job is not None else True


class CaptureQueue:
    """Workers return values only; the owner applies them on its main-thread timer."""

    def __init__(self) -> None:
        self.jobs: dict[str, CaptureJob] = {}
        self._executor: ThreadPoolExecutor | None = None
        self.closed = False

    def reserve(self, session_id: str, metadata: dict, *, file_id: str = "", attachment_id: str = "") -> CaptureJob:
        if self.closed:
            raise ValueError("Local reference preparation has stopped")
        if sum(not job.cancelled for job in self.jobs.values()) >= MAX_CAPTURE_JOBS:
            raise ValueError("Too many local references are being prepared")
        if attachment_id and attachment_id in self.jobs:
            raise ValueError("This local reference is still stopping; retry shortly")
        placeholder = CapturePlaceholder(attachment_id or uuid4().hex, deepcopy(metadata))
        job = CaptureJob(session_id, placeholder, file_id=file_id, metadata=deepcopy(metadata))
        self.jobs[placeholder.id] = job
        return job

    def submit(self, job: CaptureJob, function: Callable[Parameters, Result],
               *args: Parameters.args, **kwargs: Parameters.kwargs) -> None:
        if job.cancelled or self.closed or self.jobs.get(job.placeholder.id) is not job:
            return
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="iho-local-evidence")
        job.future = self._executor.submit(function, *args, **kwargs)

    def cancel(self, attachment_id: str) -> None:
        job = self.jobs.get(attachment_id)
        if job is not None:
            job.cancelled = True
            if job.future is not None:
                job.future.cancel()

    def retire(self, job: CaptureJob) -> None:
        if self.jobs.get(job.placeholder.id) is job:
            self.jobs.pop(job.placeholder.id)

    def shutdown(self) -> None:
        self.closed = True
        for identity in tuple(self.jobs):
            self.cancel(identity)
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
