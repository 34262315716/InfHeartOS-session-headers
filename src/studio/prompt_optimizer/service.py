"""Asynchronous lifecycle for prompt optimization.

Workers receive plain Python data only and never touch ``bpy``, RNA,
preferences, or ImGui. Results return to Blender's main thread through the
Timer bridge; a generation counter plus per-job cancel events invalidate late
results after shutdown, reload, or add-on unregister.
"""

from __future__ import annotations

import threading
import uuid
from typing import Callable

from . import client as optimizer_client
from .models import HistoryRecord, OptimizationRequest, UpstreamConfig
from .store import PromptHistoryStore, PromptLibraryStore


# callback(model_ids, error)
ModelListCallback = Callable[[list[str], Exception | None], None]
# callback(record, history_warning, error); record is None on failure.
OptimizeCallback = Callable[[HistoryRecord | None, str, Exception | None], None]


class PromptOptimizationBusy(RuntimeError):
    pass


class PromptOptimizationService:
    _instance: "PromptOptimizationService | None" = None

    def __init__(
        self,
        store: PromptHistoryStore | None = None,
        *,
        library: PromptLibraryStore | None = None,
        dispatcher: Callable[[tuple], None] | None = None,
    ):
        self.store = store or PromptHistoryStore()
        self.library = library or PromptLibraryStore(self.store.root)
        self._dispatcher = dispatcher
        self._generation = 0
        self._stopping = False
        self._cancel_events: dict[str, threading.Event] = {}
        self._optimize_callbacks: dict[str, OptimizeCallback] = {}
        self._model_callbacks: dict[str, ModelListCallback] = {}
        self._model_job_owners: dict[str, str] = {}
        self._owner_jobs: dict[str, str] = {}

    @classmethod
    def get_instance(cls) -> "PromptOptimizationService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def shutdown_instance(cls) -> None:
        if cls._instance is not None:
            cls._instance.shutdown()
            cls._instance = None

    def _dispatch(self, item: tuple) -> None:
        if self._dispatcher is not None:
            self._dispatcher(item)
            return
        from ...timer import Timer

        Timer.put(item)

    def is_optimizing(self, owner_id: str) -> bool:
        return owner_id in self._owner_jobs

    def fetch_models_async(
        self,
        config: UpstreamConfig,
        callback: ModelListCallback,
        *,
        owner_id: str = "",
    ) -> str:
        if self._stopping:
            raise PromptOptimizationBusy("Prompt optimization is stopping")
        job_id = uuid.uuid4().hex
        generation = self._generation
        cancel_event = threading.Event()
        self._cancel_events[job_id] = cancel_event
        self._model_callbacks[job_id] = callback
        if owner_id:
            self._model_job_owners[job_id] = owner_id

        def worker() -> None:
            model_ids: list[str] = []
            error: Exception | None = None
            try:
                model_ids = optimizer_client.fetch_model_ids(config)
            except Exception as exc:
                error = exc
            if cancel_event.is_set():
                return
            self._dispatch(
                (self._finish_models, generation, job_id, model_ids, error)
            )

        threading.Thread(
            target=worker, name="BASPromptOptimizerModels", daemon=True
        ).start()
        return job_id

    def _finish_models(
        self,
        generation: int,
        job_id: str,
        model_ids: list[str],
        error: Exception | None,
    ) -> None:
        callback = self._model_callbacks.pop(job_id, None)
        self._cancel_events.pop(job_id, None)
        self._model_job_owners.pop(job_id, None)
        if self._stopping or generation != self._generation or callback is None:
            return
        callback(model_ids, error)

    def optimize_async(
        self,
        owner_id: str,
        request: OptimizationRequest,
        callback: OptimizeCallback,
    ) -> str:
        if self._stopping:
            raise PromptOptimizationBusy("Prompt optimization is stopping")
        if owner_id in self._owner_jobs:
            raise PromptOptimizationBusy("An optimization is already running")
        job_id = uuid.uuid4().hex
        generation = self._generation
        cancel_event = threading.Event()
        self._cancel_events[job_id] = cancel_event
        self._optimize_callbacks[job_id] = callback
        self._owner_jobs[owner_id] = job_id
        store = self.store

        def worker() -> None:
            record: HistoryRecord | None = None
            history_warning = ""
            error: Exception | None = None
            try:
                optimized = optimizer_client.optimize_prompt(
                    request, cancel_event=cancel_event
                )
                if cancel_event.is_set():
                    return
                record = HistoryRecord(
                    mode=request.mode,
                    source_prompt=request.source_prompt,
                    direction=request.direction,
                    points=request.point_ids(),
                    optimized_text=optimized,
                )
                try:
                    store.add_record(record)
                except Exception as exc:
                    history_warning = str(exc)
            except Exception as exc:
                error = exc
            if cancel_event.is_set():
                return
            self._dispatch(
                (
                    self._finish_optimize,
                    generation,
                    job_id,
                    owner_id,
                    record,
                    history_warning,
                    error,
                )
            )

        threading.Thread(
            target=worker, name="BASPromptOptimizer", daemon=True
        ).start()
        return job_id

    def cancel_owner(self, owner_id: str) -> None:
        """Cancel and detach every callback owned by one live UI instance."""

        job_id = self._owner_jobs.pop(owner_id, None)
        if job_id is not None:
            event = self._cancel_events.pop(job_id, None)
            if event is not None:
                event.set()
            self._optimize_callbacks.pop(job_id, None)

        model_job_ids = tuple(
            job_id
            for job_id, model_owner in self._model_job_owners.items()
            if model_owner == owner_id
        )
        for model_job_id in model_job_ids:
            event = self._cancel_events.pop(model_job_id, None)
            if event is not None:
                event.set()
            self._model_callbacks.pop(model_job_id, None)
            self._model_job_owners.pop(model_job_id, None)

    def _finish_optimize(
        self,
        generation: int,
        job_id: str,
        owner_id: str,
        record: HistoryRecord | None,
        history_warning: str,
        error: Exception | None,
    ) -> None:
        callback = self._optimize_callbacks.pop(job_id, None)
        self._cancel_events.pop(job_id, None)
        if self._owner_jobs.get(owner_id) == job_id:
            self._owner_jobs.pop(owner_id, None)
        if self._stopping or generation != self._generation or callback is None:
            return
        callback(record, history_warning, error)

    def shutdown(self) -> None:
        self._stopping = True
        self._generation += 1
        for event in self._cancel_events.values():
            event.set()
        self._cancel_events.clear()
        self._optimize_callbacks.clear()
        self._model_callbacks.clear()
        self._model_job_owners.clear()
        self._owner_jobs.clear()
