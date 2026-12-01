"""Whole 3D assets made and placed in the scene, several per call.

``create_3d_assets`` (see GenerationTools) plans a batch: each asset gets a
clean reference image (unless the user gave one), a 3D model made from it, and
an import placed at the requested size. One approval covers the batch, and
its reservation is settled with what the batch actually submitted.

The batch runs on its own thread, so a wait that ends early for a new user
message does not stop it: later steps still run and finished assets are placed
when ready, and calling the tool again with the batch ID waits for it again.
A stop of a run that waits for the batch stops its later steps; work already
submitted keeps its cost. This module does not import bpy.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

from ...core.generation_placeholders import Landing

# How a generated reference image should look so the 3D service can read the whole object.
IMAGE_PROMPT = (
    "{description}. One complete object only, centered and fully visible with some margin, three-quarter "
    "view from slightly above, plain light gray background, soft even light, no text, no other objects."
)
_POLL_SECONDS = 1.0
# A task whose state cannot be read this many times in a row fails its asset.
_POLL_ERROR_LIMIT = 60
# Batches kept for a later call to wait for them again.
_KEEP_BATCHES = 32
_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


@dataclass(frozen=True)
class AssetRequest:
    """One asset as the model asked for it; ``reference`` is a bound local image path or ""."""

    name: str
    description: str
    reference: str
    size: float | None
    location: tuple[float, float, float]
    rotation_z: float
    collection: str
    # The world matrices (16 numbers each) of its box's copies and of its box: the asset is copied to each copy,
    # moved from where it stands as the copy is moved from the box.
    copies: tuple[tuple[float, ...], ...] = ()
    box: tuple[float, ...] = ()


@dataclass
class AssetState:
    request: AssetRequest
    # queued, image, model, placing, placed, failed, cancelled, kept (generated, the user kept it out of the scene)
    stage: str = "queued"
    image_task: str = ""
    model_task: str = ""
    error: str = ""
    placed: dict = field(default_factory=dict)
    spent: float = 0.0
    # The current task's progress (0–1), as the service reports it.
    progress: float = 0.0
    poll_errors: int = 0
    # The latest snapshot of each task, for the conversation's generated assets.
    snapshots: dict[str, dict] = field(default_factory=dict)

    @property
    def finished(self) -> bool:
        return self.stage in {"placed", "failed", "cancelled", "kept"}

    def to_dict(self) -> dict:
        value = {"name": self.request.name, "status": self.stage, "credits": self.spent}
        if self.image_task:
            value["image_task_id"] = self.image_task
        if self.model_task:
            value["model_task_id"] = self.model_task
        if self.placed:
            value.update(self.placed)
        if self.error:
            value["error"] = self.error
        return value


class Snapshot(Protocol):
    task_id: str
    status: str
    outputs: tuple[tuple[str, str], ...]
    error_message: str
    # "downloading" or "processing" while a finished task's outputs are saved locally.
    local_stage: str

    @property
    def is_terminal(self) -> bool: ...

    def to_dict(self) -> dict: ...


class Prepared(Protocol):
    estimated_credits: int | float | None


class Generation(Protocol):
    """The parts of GenerationService a batch uses."""

    def submit_prepared_image(self, prepared: Prepared) -> Snapshot: ...

    def submit_prepared_model(self, prepared: Prepared) -> Snapshot: ...

    def get_task(self, task_id: str) -> Snapshot: ...

    def import_model_result(self, task_id: str, *, provider_front: bool = False) -> list[str]: ...


def image_output(snapshot: Snapshot) -> str:
    """The first image a finished image task produced, or ""."""
    for mime_type, path in snapshot.outputs:
        if mime_type.startswith("image/") or path.lower().endswith(_IMAGE_SUFFIXES):
            return path
    return ""


class AssetBatch:
    """One batch of assets, advanced by its own thread (see module docstring).

    ``images`` holds the prepared reference image of each asset that needs one
    and ``models`` the prepared 3D model of each asset with the user's image,
    both by asset index. ``budget`` is the approved credits, or None when the
    price was unknown and approved once.
    """

    def __init__(
        self,
        service: Generation,
        requests: list[AssetRequest],
        *,
        images: dict[int, Prepared],
        models: dict[int, Prepared],
        prepare_model: Callable[[str], Prepared],
        place: Callable[[list[str], AssetRequest], dict],
        settle: Callable[[float], None],
        file_unchanged: Callable[[], bool],
        budget: float | None,
        session_id: str,
        observe: Callable[[int, str, float, str], None] | None = None,
        landing: Callable[[int], Landing] | None = None,
    ) -> None:
        self.id = uuid.uuid4().hex[:12]
        # Each asset's stage, its task's progress (0–1) and error, as it changes (the scene's placeholder box).
        self._observe = observe
        # Where and at what turn an asset lands now (None: as asked) and whether to place it at all (its box).
        self._landing = landing
        self.session_id = session_id
        self.assets = [AssetState(request) for request in requests]
        self._service = service
        self._images = images
        self._models = models
        self._prepare_model = prepare_model
        self._place = place
        self._settle = settle
        self._file_unchanged = file_unchanged
        self._budget = budget
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._cancels: list[threading.Event] = []
        self.done = False
        self.stopped = False
        self._reported = False
        self._thread = threading.Thread(target=self._run, name=f"InfHeartOSAssetBatch-{self.id}", daemon=True)

    def start(self, cancel: threading.Event) -> None:
        self.watch(cancel)
        self._thread.start()

    def watch(self, cancel: threading.Event) -> None:
        """A stop of this run stops the batch's later steps."""
        with self._condition:
            self._cancels.append(cancel)

    @property
    def spent(self) -> float:
        with self._condition:
            return sum(asset.spent for asset in self.assets)

    def snapshot(self) -> list[dict]:
        with self._condition:
            return [asset.to_dict() for asset in self.assets]

    def task_payloads(self) -> list[dict]:
        with self._condition:
            return [dict(payload) for asset in self.assets for payload in asset.snapshots.values()]

    def report_finished(self) -> bool:
        """True once, for the first call that sees the finished batch."""
        with self._condition:
            first = self.done and not self._reported
            self._reported = self._reported or self.done
            return first

    def wait(self, cancel: threading.Event, deadline: float, interrupted: Callable[[], bool]) -> str:
        """Wait for the batch: "done", "cancelled", "interrupted" (a new message) or "timeout"."""
        while True:
            with self._condition:
                if self.done:
                    return "cancelled" if self.stopped else "done"
            if cancel.is_set():
                self._stop.set()
                with self._condition:
                    self._condition.wait_for(lambda: self.done, timeout=10.0)
                return "cancelled"
            if interrupted():
                return "interrupted"
            if time.monotonic() >= deadline:
                return "timeout"
            with self._condition:
                self._condition.wait(timeout=0.25)

    # ------------------------------------------------------------------ worker thread
    def _stopping(self) -> bool:
        if not self._stop.is_set():
            with self._condition:
                if any(cancel.is_set() for cancel in self._cancels):
                    self._stop.set()
        return self._stop.is_set()

    def _changed(self) -> None:
        with self._condition:
            self._condition.notify_all()
            reports = [(index, asset.stage, asset.progress, asset.error) for index, asset in enumerate(self.assets)]
        if self._observe is not None:
            for report in reports:
                try:
                    self._observe(*report)
                except Exception:  # A placeholder never stops the batch.
                    pass

    def _run(self) -> None:
        try:
            for index, asset in enumerate(self.assets):
                if self._stopping():
                    break
                if index in self._models:
                    self._submit_model(asset, self._models[index])
                else:
                    self._submit_image(asset, self._images[index])
                self._changed()
            while not self._stopping() and not all(asset.finished for asset in self.assets):
                for asset in self.assets:
                    if self._stopping():
                        break
                    if asset.stage in {"image", "model"}:
                        self._poll(asset)
                    self._changed()
                self._stop.wait(_POLL_SECONDS)
        except Exception as exc:  # A defect fails the unfinished assets, never the thread silently.
            with self._condition:
                for asset in self.assets:
                    if not asset.finished:
                        asset.stage, asset.error = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            with self._condition:
                self.stopped = self._stop.is_set()
                for asset in self.assets:
                    if not asset.finished:
                        asset.stage = "cancelled"
            try:
                self._settle(self.spent)
            finally:
                with self._condition:
                    self.done = True
                    self._condition.notify_all()

    def _record(self, asset: AssetState, snapshot: Snapshot) -> None:
        with self._condition:
            asset.snapshots[snapshot.task_id] = snapshot.to_dict()

    def _fail(self, asset: AssetState, error: str) -> None:
        with self._condition:
            asset.stage, asset.error = "failed", error

    def _submit_image(self, asset: AssetState, prepared: Prepared) -> None:
        try:
            snapshot = self._service.submit_prepared_image(prepared)
        except Exception as exc:
            self._fail(asset, f"The reference image could not be submitted: {exc}")
            return
        self._record(asset, snapshot)
        with self._condition:
            asset.image_task, asset.stage = snapshot.task_id, "image"
            asset.spent += float(prepared.estimated_credits or 0)

    def _submit_model(self, asset: AssetState, prepared: Prepared) -> None:
        cost = prepared.estimated_credits
        if self._budget is not None and (cost is None or self.spent + float(cost) > self._budget + 1e-6):
            self._fail(asset, "The 3D model would cost more than was approved, so it was not submitted.")
            return
        try:
            snapshot = self._service.submit_prepared_model(prepared)
        except Exception as exc:
            self._fail(asset, f"The 3D model could not be submitted: {exc}")
            return
        self._record(asset, snapshot)
        with self._condition:
            asset.model_task, asset.stage = snapshot.task_id, "model"
            asset.spent += float(cost or 0)

    def _poll(self, asset: AssetState) -> None:
        task = asset.image_task if asset.stage == "image" else asset.model_task
        try:
            snapshot = self._service.get_task(task)
        except Exception as exc:
            # Blender may be busy for a while; only a lasting failure ends the asset.
            asset.poll_errors += 1
            if asset.poll_errors >= _POLL_ERROR_LIMIT:
                self._fail(asset, f"The task state could not be read: {exc}")
            return
        asset.poll_errors = 0
        self._record(asset, snapshot)
        task_progress = snapshot.to_dict().get("progress", 0.0)
        if isinstance(task_progress, (int, float)) and not isinstance(task_progress, bool):
            with self._condition:
                asset.progress = max(0.0, min(1.0, float(task_progress) / (100.0 if task_progress > 1.0 else 1.0)))
        if not snapshot.is_terminal or snapshot.local_stage:
            return
        if asset.stage == "image":
            self._image_finished(asset, snapshot)
        else:
            self._model_finished(asset, snapshot)

    def _image_finished(self, asset: AssetState, snapshot: Snapshot) -> None:
        if snapshot.status != "success":
            self._fail(asset, snapshot.error_message or f"The reference image ended as {snapshot.status}")
            return
        image = image_output(snapshot)
        if not image or not Path(image).is_file():
            self._fail(asset, "The reference image task finished without a local image")
            return
        try:
            prepared = self._prepare_model(image)
        except Exception as exc:
            self._fail(asset, f"The 3D model could not be prepared: {exc}")
            return
        self._submit_model(asset, prepared)

    def _model_finished(self, asset: AssetState, snapshot: Snapshot) -> None:
        if snapshot.status != "success":
            self._fail(asset, snapshot.error_message or f"The 3D model ended as {snapshot.status}")
            return
        if not self._file_unchanged():
            self._fail(asset, "Another Blender file was opened, so the model was not imported. "
                              "Import it later with import_generated_model.")
            return
        index = self.assets.index(asset)
        landing = self._landing(index) if self._landing is not None else Landing()
        if not landing.wanted:
            # The user closed the asset's box: the model stays in the asset library, out of the scene.
            with self._condition:
                asset.stage, asset.error = "kept", "The user removed its box, so it was kept in the asset library"
            return
        with self._condition:
            asset.stage = "placing"
        self._changed()
        request = asset.request
        if landing.location is not None:
            request = replace(request, location=landing.location)
        if landing.rotation_z is not None:
            request = replace(request, rotation_z=landing.rotation_z)
        if landing.size is not None:
            # The user scaled its placeholder object: the model takes that size.
            request = replace(request, size=landing.size)
        if landing.copies:
            # The user duplicated its box: the asset lands at each copy as well.
            request = replace(request, copies=landing.copies, box=landing.origin)
        try:
            # A batch's models are the provider's own (front +X): they land facing the Front view.
            objects = self._service.import_model_result(asset.model_task, provider_front=True)
            placed = self._place(objects, request)
        except Exception as exc:
            self._fail(asset, f"The model could not be imported or placed: {exc}")
            return
        with self._condition:
            asset.placed, asset.stage = placed, "placed"


class AssetBatches:
    """The batches of this add-on session, so a later call can wait for one again."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._batches: dict[str, AssetBatch] = {}

    def add(self, batch: AssetBatch) -> None:
        with self._lock:
            self._batches[batch.id] = batch
            for old in list(self._batches)[:-_KEEP_BATCHES]:
                if self._batches[old].done:
                    del self._batches[old]

    def get(self, batch_id: str, session_id: str) -> AssetBatch | None:
        """A batch of this conversation; another conversation's batch is not found."""
        with self._lock:
            batch = self._batches.get(batch_id)
        return batch if batch is not None and batch.session_id == session_id else None


__all__ = ["IMAGE_PROMPT", "AssetBatch", "AssetBatches", "AssetRequest", "AssetState", "Prepared", "image_output"]
