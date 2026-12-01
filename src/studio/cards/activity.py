"""Cached activity projections; execution and results remain owned by card tasks.

``observe`` runs on the host TIMER. UI readers only consume the resulting plain
snapshots, and every completion surface shares this tracker for acknowledgement.
"""
from __future__ import annotations

from ..core.task_steps import TaskStep


_FINAL = frozenset({"completed", "error", "cancelled"})
_FINISHED_PHASES = frozenset({"ready", "preview", "error", "uncertain", "cancelled"})
_MESSAGES = {
    "preparing": "Preparing the card reference", "quoting": "Checking the total card cost",
    "confirm": "Review the card cost before generating", "queued": "Queued",
    "image_running": "Generating the reference image", "model_preparing": "Preparing the refined model reference",
    "model_quoting": "Checking the refined model cost", "model_running": "Generating the refined model",
    "video_running": "Generating the card result", "ready": "Your new version is ready",
    "preview": "Compare model versions", "cancelled": "Card cancelled",
}
_REFINEMENT_STEPS = (
    ("reference", "Preparing the card reference"),
    ("image_cost", "Checking the total card cost"),
    ("image", "Generating the reference image"),
    ("model_reference", "Preparing the refined model reference"),
    ("model_cost", "Checking the refined model cost"),
    ("model", "Generating the refined model"),
)


def _identity(task):
    return str(task.id), int(getattr(task, "activity_attempt", 1))


def _status(task):
    phase = task.phase
    cancelling = phase == "cancelled" and (task.engine.busy or not task.finished_at)
    if cancelling:
        return "running", True
    return ({"ready": "completed", "preview": "completed", "cancelled": "cancelled",
             "error": "error", "uncertain": "error", "confirm": "waiting_for_user",
             "idle": "idle"}.get(phase, "running"), False)


def _step_index(task, previous):
    engine, phase = task.engine, task.phase
    if engine.card_id == "freeze_frame":
        return 0
    if not engine.is_refinement:
        if phase in {"error", "uncertain", "cancelled"} and getattr(getattr(engine, "child", None), "task_id", ""):
            return max(2, previous)
        return {"preparing": 0, "quoting": 1, "confirm": 1, "queued": 2,
                "image_running": 2, "model_running": 2, "video_running": 2}.get(phase, previous)
    if phase in {"error", "uncertain", "cancelled"}:
        refinement = getattr(engine, "refinement", None)
        model = getattr(refinement, "model", None)
        image = getattr(refinement, "image", None)
        if getattr(model, "task_id", ""):
            return max(5, previous)
        if not getattr(engine, "_image_complete", False) and getattr(image, "task_id", ""):
            return max(2, previous)
    stage = getattr(task, "pending_stage", "") or getattr(engine, "_confirm_stage", "image")
    return {"preparing": 0, "quoting": 1, "image_running": 2, "model_preparing": 3,
            "model_quoting": 4, "model_running": 5, "confirm": 4 if stage == "model" else 1,
            "queued": 5 if stage == "model" else 2}.get(phase, previous)


def _steps(task, index, status, cancelling, translate):
    engine = task.engine
    if engine.card_id == "freeze_frame":
        definitions = (("frame", "Freeze frame"),)
    elif engine.is_refinement:
        definitions = _REFINEMENT_STEPS
    else:
        stage = getattr(engine, "stage", "model")
        label = {"model": "3D generation", "image": "Image generation", "video": "Video generation"}.get(stage, "Generation task")
        definitions = (("reference", "Preparing the card reference"),
                       ("cost", "Checking generation cost"), (stage, label))
    values = []
    for position, (identifier, label) in enumerate(definitions):
        if task.phase == "confirm" and position == index and engine.card_id != "freeze_frame":
            label = "Review the card cost before generating"
        if status == "completed" or position < index:
            step_status = "completed"
        elif status == "cancelled" or cancelling:
            step_status = "cancelled"
        elif position == index and status == "error":
            step_status = "failed"
        elif position == index and status not in {"idle", "error"}:
            step_status = "pending" if task.phase == "queued" else "in_progress"
        else:
            step_status = "pending"
        values.append(TaskStep(identifier, translate(label), step_status))
    return tuple(values)


def _measured_progress(task, status):
    # The old refinement bar adds fixed stage weights to provider progress.
    # The island instead shows real stage states, without implying a measured
    # percentage for the complete image -> model pipeline.
    if status == "completed":
        return 1.0
    if task.engine.is_refinement or not task.phase.endswith("_running"):
        return None
    child = getattr(task.engine, "child", None)
    if getattr(child, "task_status", "") in {"submitted", "unknown"}:
        return None
    value = getattr(child, "task_progress", None)
    if type(value) not in (int, float):
        return None
    from math import isfinite
    return min(1., max(0., value / 100 if value > 1 else value)) if isfinite(value) else None


class CardActivityTracker:
    """One host-owned source of card completion read state and cached steps."""

    def __init__(self, *, translate=None):
        self.translate = translate or (lambda value: value)
        self._snapshots = {}
        self._identities = {}
        self._step_indices = {}
        self._generation_ids = {}
        self._acknowledged = set()

    def observe(self, tasks):
        live = set()
        for task in tasks:
            identifier, attempt = _identity(task)
            live.add(identifier)
            status, cancelling = _status(task)
            previous = self._step_indices.get(identifier, 0) if self._identities.get(identifier) == attempt else 0
            # A model-stage retry deliberately retains the completed image.
            if task.engine.is_refinement and getattr(task.engine, "_image_complete", False):
                previous = max(3, previous)
            index = _step_index(task, previous)
            self._step_indices[identifier], self._identities[identifier] = index, attempt
            refinement = getattr(task.engine, "refinement", None)
            owned = self._generation_ids.setdefault(identifier, [])
            for stage in ("image", "model", "video"):
                generation_id = getattr(getattr(refinement, stage, None), "task_id", "")
                if generation_id and generation_id not in owned:
                    owned.append(generation_id)
            acknowledged = (identifier, attempt, status) in self._acknowledged
            terminal = status in _FINAL
            engine = task.engine
            results = tuple(getattr(task, "results", ()))
            ready = bool(results or getattr(refinement, "version_id", "")) if terminal else None
            self._snapshots[identifier] = dict(
                id=identifier, task_id=identifier, title=task.title, status=status,
                message=(self.translate("Canceling") if cancelling else
                         engine.error or task.queue_reason or engine.message or self.translate(_MESSAGES.get(task.phase, ""))),
                created_at=task.created_at, finished_at=task.finished_at,
                source_snapshot=task.source_snapshot,
                progress=_measured_progress(task, status), generation_task_ids=tuple(owned),
                attachments=tuple(task.attachments), results=results,
                result_id=f"{identifier}:attempt:{attempt}",
                can_cancel=task.phase not in _FINISHED_PHASES | {"idle"} and not cancelling,
                task_steps=_steps(task, index, status, cancelling, self.translate),
                result_ready=ready, unread=terminal and status != "cancelled" and not acknowledged,
                acknowledged=acknowledged,
            )
        for cache in (self._snapshots, self._identities, self._step_indices, self._generation_ids):
            for identifier in cache.keys() - live:
                del cache[identifier]

    def acknowledge(self, task_id):
        task_id = str(task_id).removeprefix("action_card:")
        value = self._snapshots.get(task_id)
        if value is None or value["status"] not in _FINAL:
            return False
        token = task_id, self._identities[task_id], value["status"]
        changed = token not in self._acknowledged
        self._acknowledged.add(token)
        if changed:
            self._snapshots[task_id] = dict(value, acknowledged=True, unread=False)
        return changed

    def is_read(self, task_id):
        return bool(self._snapshots.get(task_id, {}).get("acknowledged", False))

    def unread(self, task_id):
        return bool(self._snapshots.get(task_id, {}).get("unread", False))

    def clear(self):
        self._snapshots.clear()
        self._identities.clear()
        self._step_indices.clear()
        self._generation_ids.clear()
        self._acknowledged.clear()


def card_activity_status(task, tracker):
    """Return a read-only cached projection; callers must not mutate its dict."""
    return tracker._snapshots.get(str(task.id))
