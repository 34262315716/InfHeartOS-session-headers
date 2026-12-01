"""Frozen visual discovery and bounded run grants; no Blender scans or mutations."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .recognition_queue import LocalRecognitionQueue
    from .semantics import RecognitionResult


@dataclass(frozen=True)
class DiscoveryRequest:
    id: str
    session_id: str
    file_id: str
    source_id: str
    source_revision: str
    evidence_path: str
    source_kind: str = "image"
    view_key: str = ""
    excluded_targets: tuple[tuple[str, tuple[float, float, float, float]], ...] = ()

    def __post_init__(self) -> None:
        if (not all(isinstance(value, str) and value for value in (self.id, self.session_id,
                self.file_id, self.source_id, self.source_revision, self.evidence_path))
                or self.source_kind not in {"image", "video", "model"}
                or not isinstance(self.view_key, str)):
            raise ValueError("Discovery needs a frozen source, file identity and conversation")
        for label, rect in self.excluded_targets:
            if (not isinstance(label, str) or not label or len(rect) != 4
                    or any(type(value) not in (int, float) or not math.isfinite(value) for value in rect)
                    or not (0 <= rect[0] < rect[2] <= 1 and 0 <= rect[1] < rect[3] <= 1)):
                raise ValueError("Invalid previously discovered region")

    @property
    def version_key(self) -> str:
        return hashlib.sha256(json.dumps((self.file_id, self.source_id, self.source_revision,
            self.source_kind, self.view_key, self.excluded_targets), ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class DiscoveryBudget:
    remaining: int
    spent: float
    cost_unknown: bool
    valid: bool


class DiscoveryGrant:
    """A short-lived consent batch, never durable blanket background authority."""
    def __init__(self, *, file_id: str, source_ids: tuple[str, ...], binding_id: str,
                 max_requests: int = 5, expires_at: float | None = None,
                 cost_per_request: float | None = None, max_cost: float | None = None,
                 allow_unknown_cost: bool = False) -> None:
        if not file_id or not source_ids or not all(source_ids) or not binding_id:
            raise ValueError("Discovery authorization needs the current file, assets and model")
        if type(max_requests) is not int or not 1 <= max_requests <= 5:
            raise ValueError("Discovery authorization allows at most 5 requests")
        if cost_per_request is None:
            if not allow_unknown_cost:
                raise ValueError("Confirm the request count when discovery cost is unknown")
        elif (type(cost_per_request) not in (int, float) or not math.isfinite(cost_per_request)
                or cost_per_request < 0 or type(max_cost) not in (int, float)
                or not math.isfinite(max_cost) or max_cost < 0):
            raise ValueError("Discovery authorization needs a valid quote and spending limit")
        now = time.monotonic()
        if expires_at is not None and (not math.isfinite(expires_at) or expires_at <= now):
            raise ValueError("Discovery authorization has expired")
        self.file_id, self.source_ids, self.binding_id = file_id, tuple(source_ids), binding_id
        self.max_requests = max_requests
        self.expires_at = min(expires_at if expires_at is not None else now + 300, now + 600)
        self.cost_per_request, self.max_cost = cost_per_request, max_cost
        self._used, self._spent, self._invalid = 0, 0.0, False
        self._lock = threading.RLock()

    def invalidate(self) -> None:
        with self._lock:
            self._invalid = True

    def read(self) -> DiscoveryBudget:
        with self._lock:
            affordable = self.cost_per_request is None or self._spent + self.cost_per_request <= self.max_cost + 1e-9
            valid = not self._invalid and time.monotonic() < self.expires_at and self._used < self.max_requests and affordable
            return DiscoveryBudget(max(0, self.max_requests - self._used), self._spent,
                                   self.cost_per_request is None, valid)

    def allows(self, request: DiscoveryRequest, binding_id: str) -> bool:
        with self._lock:
            return (self.file_id == request.file_id and request.source_id in self.source_ids
                    and self.binding_id == binding_id and self.read().valid)

    def consume(self, request: DiscoveryRequest, binding_id: str) -> bool:
        """Called immediately before the first actual network dispatch; no refunds."""
        with self._lock:
            if not self.allows(request, binding_id):
                return False
            self._used += 1
            self._spent += self.cost_per_request or 0
            return True


@dataclass(frozen=True)
class DiscoveryState:
    state: str = "idle"
    reason: str = ""
    request_id: str = ""
    version_key: str = ""
    candidates: tuple[dict, ...] = ()
    requests_remaining: int = 0
    cost_unknown: bool = True
    paused: bool = False


class DiscoveryController:
    """Main-thread idle policy; callers supply already frozen visible evidence."""
    def __init__(self, queue: LocalRecognitionQueue) -> None:
        self.queue = queue
        self.grant: DiscoveryGrant | None = None
        self._request: DiscoveryRequest | None = None
        self._binding_id = ""
        self._stable_since = 0.0
        self._last_failure = -math.inf
        self._failures = 0
        self._paused = False
        self._state = DiscoveryState()
        self._terminal: OrderedDict[str, str] = OrderedDict()
        self._active_id = ""

    def read(self) -> DiscoveryState:
        budget = self.grant.read() if self.grant else DiscoveryBudget(0, 0, True, False)
        state = self._state
        queue_state = self.queue.discovery_state(self._active_id) if self._active_id else None
        phase = queue_state.state if queue_state and queue_state.state in {"queued", "running"} else state.state
        return DiscoveryState(phase, state.reason, state.request_id, state.version_key,
            deepcopy(state.candidates), budget.remaining, budget.cost_unknown, self._paused)

    def authorize(self, grant: DiscoveryGrant) -> None:
        if self.grant is not None and self.grant is not grant:
            self.grant.invalidate()
        self.grant = grant

    def _key(self, request: DiscoveryRequest) -> str:
        return request.version_key + ":" + self._binding_id

    def _remember(self, key: str, state: str) -> None:
        self._terminal[key] = state
        self._terminal.move_to_end(key)
        while len(self._terminal) > 128:
            self._terminal.popitem(last=False)

    def observe(self, request: DiscoveryRequest | None, *, busy: bool = False) -> DiscoveryState:
        binding = self.queue.status(request.session_id) if request is not None else None
        binding_id = binding.binding_id if binding else ""
        changed = (request is None or self._request is None or request.version_key != self._request.version_key
                   or request.session_id != self._request.session_id or binding_id != self._binding_id)
        if changed:
            if self._active_id:
                self.cancel()
            if self.grant is not None and (request is None or request.file_id != self.grant.file_id
                    or request.source_id not in self.grant.source_ids or binding_id != self.grant.binding_id):
                self.grant.invalidate()
            self._request, self._binding_id = request, binding_id
            self._stable_since = time.monotonic()
            self._state = DiscoveryState("waiting" if request else "idle")
        if busy:
            self._stable_since = time.monotonic()
        return self.tick(busy=busy)

    def tick(self, *, busy: bool = False) -> DiscoveryState:
        request = self._request
        if request is None:
            return self.read()
        binding = self.queue.status(request.session_id)
        if binding.binding_id != self._binding_id or not binding.ready:
            if self._active_id:
                self.cancel()
            if self.grant:
                self.grant.invalidate()
            self._state = DiscoveryState("unavailable", binding.reason or "The recognition model or account changed")
            return self.read()
        if self._active_id:
            if self.queue.discovery_state(self._active_id).state == "cancelled":
                self.cancel()
            return self.read()
        if busy:
            self._stable_since = time.monotonic()
        if self._paused or busy or not self.queue.settings.read().discovery_enabled:
            return self.read()
        if self._key(request) in self._terminal:
            return self.read()
        if time.monotonic() - self._stable_since < 1.5:
            return self.read()
        if time.monotonic() - self._last_failure < 60:
            self._state = DiscoveryState("cooldown", "Discovery is cooling down after a failed request")
            return self.read()
        if self.grant is None or not self.grant.allows(request, self._binding_id):
            self._state = DiscoveryState("authorization", "Authorize up to 5 discovery requests; cost may be unknown")
            return self.read()
        self._enqueue(request, automatic=True, force=False)
        return self.read()

    def request_now(self, request: DiscoveryRequest, grant: DiscoveryGrant | None = None, *, force: bool = False) -> bool:
        self.observe(request, busy=True)
        if grant is not None:
            self.authorize(grant)
        if self._active_id or (not force and self._key(request) in self._terminal):
            return False
        return self._enqueue(request, automatic=False, force=force)

    def _enqueue(self, request: DiscoveryRequest, *, automatic: bool, force: bool) -> bool:
        binding = self.queue.status(request.session_id)
        if not binding.ready:
            self._state = DiscoveryState("unavailable", binding.reason)
            return False
        if self.grant is None or not self.grant.allows(request, binding.binding_id):
            self._state = DiscoveryState("authorization", "Authorize up to 5 discovery requests; cost may be unknown")
            return False
        key = self._key(request)
        def current() -> bool:
            return (self._request is not None and self._key(self._request) == key
                    and self._active_id == request.id)
        def complete(result: RecognitionResult) -> None:
            if not current():
                return
            self._active_id, self._failures = "", 0
            self._remember(key, "succeeded")
            self._state = DiscoveryState("succeeded", request_id=request.id, version_key=request.version_key,
                                         candidates=deepcopy(result.candidates))
        def failed(reason: str) -> None:
            if not current():
                return
            self._active_id = ""
            self._failures += 1
            self._last_failure = time.monotonic()
            self._paused = self._failures >= 3
            self._remember(key, "failed")
            self._state = DiscoveryState("failed", reason, request.id, request.version_key)
        self._active_id = request.id
        self._state = DiscoveryState("queued", request_id=request.id, version_key=request.version_key)
        started = self.queue.enqueue_discovery(request, self.grant, complete, failed,
            current=current, automatic=automatic, force=force)
        if not started:
            self._active_id = ""
            self._state = DiscoveryState("unavailable", self.queue.discovery_state(request.id).reason)
        return started

    def cancel(self) -> None:
        if self._active_id:
            self.queue.cancel_discovery(self._active_id)
            self._active_id = ""
        if self._request is not None:
            self._remember(self._key(self._request), "cancelled")
            self._state = DiscoveryState("cancelled", request_id=self._request.id, version_key=self._request.version_key)

    def ignore(self) -> None:
        self.cancel()
        if self._request is not None:
            self._remember(self._key(self._request), "ignored")
            self._state = DiscoveryState("ignored", request_id=self._request.id, version_key=self._request.version_key)

    def resume(self) -> None:
        self._paused, self._failures = False, 0
        self._last_failure = -math.inf

    def shutdown(self) -> None:
        self.cancel()
        if self.grant is not None:
            self.grant.invalidate()
        self._request = None

    def end_run(self) -> None:
        """Stop and revoke the current batch while retaining visible source data."""
        self.cancel()
        if self.grant is not None:
            self.grant.invalidate()
