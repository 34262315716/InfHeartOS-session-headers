"""Bounded, cancellable preparation of frozen asset drops before dispatch."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import time
from uuid import uuid4

from .asset_drag_payload import AssetDragPayload, iter_asset_leaves

Ready = Callable[[AssetDragPayload], bool | None]
Resolve = Callable[[AssetDragPayload, Callable[[AssetDragPayload], None], Callable[[str], None]], str]
Recover = Callable[[AssetDragPayload, Callable[[bool], None]], bool]


def needs_asset_preparation(payload: AssetDragPayload) -> bool:
    return any(item.source == "online_history" for item in iter_asset_leaves(payload))


@dataclass
class AssetPreparation:
    id: str
    payload: AssetDragPayload
    label: str
    ready: Ready
    valid: Callable[[], bool]
    created_at: float
    keep_valid: Callable[[], bool]
    recover: Recover | None = None
    prepared_payload: AssetDragPayload | None = None
    status: str = "preparing"
    message: str = "Preparing source assets"
    token: str = ""
    attempt: int = 0
    finished_at: float = 0.0
    acknowledged: bool = False


class AssetPreparationQueue:
    """Callbacks enter on the host thread. Cancellation never executes a drop."""

    def __init__(self, resolve: Resolve, cancel: Callable[[str], bool], redraw: Callable[[], None]) -> None:
        self._resolve, self._cancel, self._redraw = resolve, cancel, redraw
        self.records: dict[str, AssetPreparation] = {}
        self.closed = False
        self._epoch = 0

    def submit(self, payload: AssetDragPayload, ready: Ready, *, label: str,
               valid: Callable[[], bool], recover: Recover | None = None,
               keep_valid: Callable[[], bool] | None = None) -> bool:
        if self.closed:
            return False
        if sum(item.status == "preparing" for item in self.records.values()) >= 16:
            raise ValueError("Too many assets are being prepared; wait or cancel a preparation")
        self._reserve_record_slot()
        # Recovery separates source/file authority from the original destination.
        # A caller that does not supply that guard retains the stricter old guard.
        record = AssetPreparation(uuid4().hex, payload, label, ready, valid, time.time(),
                                  keep_valid if keep_valid is not None else valid, recover)
        self.records[record.id] = record
        self._start(record)
        for key in tuple(self.records):
            if len(self.records) <= 32:
                break
            if self.records[key].status in {"completed", "cancelled"}:
                del self.records[key]
        return True

    def _reserve_record_slot(self) -> None:
        if len(self.records) >= 64:
            disposable = next((key for key, value in self.records.items() if value.acknowledged or value.status in {"completed", "cancelled"}), None)
            if disposable is None:
                raise ValueError("Review or dismiss previous asset preparations before starting another")
            del self.records[disposable]

    def retain_prepared(self, payload: AssetDragPayload, *, label: str,
                        recover: Recover, keep_valid: Callable[[], bool]) -> bool:
        """Retain an authorized local handoff that lost its destination later."""
        if self.closed:
            return False
        if needs_asset_preparation(payload):
            raise ValueError("The source assets are not ready")
        self._reserve_record_slot()
        record = AssetPreparation(uuid4().hex, payload, label, lambda _payload: False,
                                  lambda: False, time.time(), keep_valid, recover,
                                  prepared_payload=payload, attempt=1)
        self.records[record.id] = record
        try:
            self._check_authority(record)
            self._check_prepared(record)
            self._waiting(record)
        except Exception as error:
            record.status, record.message = "error", str(error)
            record.finished_at = time.time()
            self._redraw()
        return True

    def _start(self, record: AssetPreparation) -> None:
        record.attempt += 1
        attempt = record.attempt
        epoch = self._epoch
        record.status, record.message = "preparing", "Preparing source assets"
        record.finished_at, record.acknowledged = 0.0, False

        def active() -> bool:
            return self._active(record, attempt, epoch, "preparing")

        def failed(message: str) -> None:
            if active():
                record.status, record.message = "error", message or "Could not prepare the source assets"
                record.finished_at, record.token = time.time(), ""
                self._redraw()

        def prepared(payload: AssetDragPayload) -> None:
            if not active():
                return
            try:
                if record.recover is not None:
                    self._check_authority(record)
                if needs_asset_preparation(payload):
                    raise ValueError("The source assets are not ready")
                record.prepared_payload = payload
                if record.recover is not None:
                    self._check_prepared(record)
                if not record.valid():
                    if record.recover is not None:
                        self._waiting(record)
                        return
                    raise ValueError("The drop destination changed; drag the asset again")
                if record.ready(payload) is False:
                    if record.recover is not None:
                        self._waiting(record)
                        return
                    raise ValueError("The destination could not accept the prepared assets")
            except Exception as error:
                failed(str(error))
                return
            if active():
                self._completed(record)

        try:
            if record.recover is not None:
                self._check_authority(record)
            elif not record.valid():
                raise ValueError("The drop destination changed; drag the asset again")
            if record.prepared_payload is not None and self._prepared_available(record):
                prepared(record.prepared_payload)
            else:
                record.prepared_payload = None
                token = self._resolve(record.payload, prepared, failed)
                if active():
                    record.token = token
        except Exception as error:
            failed(str(error))
        self._redraw()

    def _active(self, record: AssetPreparation, attempt: int, epoch: int, status: str) -> bool:
        return (not self.closed and self._epoch == epoch and self.records.get(record.id) is record
                and record.attempt == attempt and record.status == status)

    @staticmethod
    def _check_authority(record: AssetPreparation) -> None:
        if not record.keep_valid():
            record.prepared_payload = None
            raise ValueError("The source context changed; drag the asset again")

    @staticmethod
    def _prepared_available(record: AssetPreparation) -> bool:
        payload = record.prepared_payload
        if payload is None or needs_asset_preparation(payload):
            return False
        try:
            return all(item.scene_object or (item.path and Path(item.path).is_file()
                                             and Path(item.path).stat().st_size > 0)
                       for item in iter_asset_leaves(payload))
        except (OSError, ValueError):
            return False

    def _check_prepared(self, record: AssetPreparation) -> None:
        if not self._prepared_available(record):
            record.prepared_payload = None
            raise ValueError("Prepared assets are no longer available; retry preparation")

    def _waiting(self, record: AssetPreparation) -> None:
        record.status, record.message = "waiting", "Assets ready; choose a new destination"
        record.finished_at, record.token = 0.0, ""
        self._redraw()

    def _completed(self, record: AssetPreparation) -> None:
        record.status, record.message = "completed", "Assets prepared and handed to the destination"
        record.finished_at, record.token = time.time(), ""
        record.prepared_payload = None
        self._redraw()

    def reposition(self, identifier: str, *, attempt: int | None = None) -> bool:
        record = self.records.get(identifier)
        if (self.closed or record is None or record.status != "waiting" or record.recover is None
                or (attempt is not None and record.attempt != attempt)):
            return False
        record.attempt += 1
        current_attempt, epoch = record.attempt, self._epoch
        record.status, record.message = "placing", "Choose a destination; Esc to cancel placement"
        record.finished_at, record.acknowledged = 0.0, False

        def active() -> bool:
            return self._active(record, current_attempt, epoch, "placing")

        def finished(accepted: bool) -> None:
            if not active():
                return
            try:
                self._check_authority(record)
            except Exception as error:
                record.status, record.message = "error", str(error)
                record.finished_at = time.time()
                self._redraw()
                return
            if accepted:
                self._completed(record)
            else:
                self._waiting(record)

        try:
            self._check_authority(record)
            self._check_prepared(record)
            if not record.recover(record.prepared_payload, finished) and active():
                self._waiting(record)
        except Exception as error:
            if active():
                record.status, record.message = "error", str(error)
                record.finished_at = time.time()
        self._redraw()
        return True

    def cancel(self, identifier: str, *, attempt: int | None = None) -> bool:
        record = self.records.get(identifier)
        if record is None or record.status not in {"preparing", "waiting"} or (attempt is not None and record.attempt != attempt):
            return False
        record.status, record.message = "cancelled", "Asset preparation cancelled"
        record.finished_at = time.time()
        record.prepared_payload = None
        if record.token:
            self._cancel(record.token)
            record.token = ""
        self._redraw()
        return True

    def retry(self, identifier: str, *, attempt: int | None = None) -> bool:
        record = self.records.get(identifier)
        if self.closed or record is None or record.status != "error" or (attempt is not None and record.attempt != attempt):
            return False
        if sum(item.status == "preparing" for item in self.records.values()) >= 16:
            record.message = "Too many assets are being prepared; wait or cancel a preparation"
            self._redraw()
            return False
        self._start(record)
        return True

    def invalidate(self) -> None:
        self._epoch += 1
        for record in tuple(self.records.values()):
            self.cancel(record.id)
            record.prepared_payload = None
        # A retry must never resume an operation belonging to another file.
        self.records.clear()

    def close(self) -> None:
        self.invalidate()
        self.closed = True
