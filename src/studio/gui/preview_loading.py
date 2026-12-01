"""Viewport demand scheduling. Workers never own Blender or GPU state."""
from __future__ import annotations

import base64
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Generic, Literal, TypeVar


T = TypeVar("T")


@dataclass(frozen=True)
class PreviewRequest:
    key: str
    path: str
    dimension: int = 512
    revision: int = 0
    signature: tuple[int, int] | None = None
    kind: Literal["image", "video"] = "image"


@dataclass
class _Demand:
    request: PreviewRequest
    priority: int
    frame: int
    order: int


class PreviewQueue(Generic[T]):
    """Bound disk reads and decoded results to two slots shared by consumers.

    Call request while drawing, then end_frame after all consumers have drawn.
    A finished Future occupies its slot until the UI accepts its result, so
    slow GPU uploads apply backpressure to decoding too.
    """

    def __init__(self, load: Callable[[PreviewRequest], T], *, workers: int = 2,
                 capacity: int = 256) -> None:
        self._load = load
        self.workers = workers
        self.capacity = capacity
        self.frame = 0
        self._order = 0
        self._pending: dict[str, _Demand] = {}
        self._active: dict[str, tuple[_Demand, Future[T]]] = {}
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="AssetPreview")

    def request(self, request: PreviewRequest, *, priority: int = 0) -> None:
        active = self._active.get(request.key)
        if active is not None and active[0].request == request:
            active[0].frame = self.frame
            active[0].priority = min(active[0].priority, priority)
            return
        demand = self._pending.get(request.key)
        if demand is not None and demand.request == request:
            demand.priority = min(demand.priority, priority) if demand.frame == self.frame else priority
            demand.frame = self.frame
            return
        self._order += 1
        self._pending[request.key] = _Demand(request, priority, self.frame, self._order)
        if len(self._pending) > self.capacity:
            worst = max(self._pending, key=lambda key: (
                self._pending[key].priority, -self._pending[key].frame, -self._pending[key].order))
            self._pending.pop(worst)

    def pop_ready(self) -> tuple[PreviewRequest, T] | None:
        for key, (demand, future) in tuple(self._active.items()):
            if not future.done():
                continue
            self._active.pop(key)
            if demand.frame < self.frame - 1 or key in self._pending:
                continue
            return demand.request, future.result()
        return None

    def contains(self, key: str) -> bool:
        return key in self._active or key in self._pending

    def visible_work_pending(self) -> bool:
        return (any(demand.priority <= 0 for demand in self._pending.values())
                or any(demand.priority <= 0 for demand, _future in self._active.values()))

    def end_frame(self) -> None:
        self._pending = {key: demand for key, demand in self._pending.items()
                         if demand.frame == self.frame}
        slots = self.workers - len(self._active)
        eligible = (item for key, item in self._pending.items() if key not in self._active)
        for demand in sorted(eligible, key=lambda item: (item.priority, item.order))[:slots]:
            key = demand.request.key
            self._pending.pop(key)
            self._active[key] = (demand, self._executor.submit(self._load, demand.request))
        self.frame += 1

    def shutdown(self) -> None:
        self._pending.clear()
        self._active.clear()
        self._executor.shutdown(wait=False, cancel_futures=True)


def thumbnail_cache_path(root: Path, request: PreviewRequest, signature: tuple[int, int]) -> Path:
    """Encode source identity directly; keep path components below OS limits."""
    identity = os.path.normcase(os.path.abspath(request.path)).encode("utf-8")
    encoded = base64.urlsafe_b64encode(identity).decode("ascii")
    parts = [encoded[index:index + 120] for index in range(0, len(encoded), 120)]
    return root.joinpath(*parts, f"{signature[0]}-{signature[1]}-{request.dimension}.png")
