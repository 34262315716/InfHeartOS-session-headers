"""Plugin-level timer service that dispatches ordinary Agent messages."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from ..config import default_data_dir
from .calculator import next_fire_at, skip_past_occurrences
from .models import (
    CreateScheduledTaskRequest,
    OnceSchedule,
    ScheduledTask,
    UpdateScheduledTaskRequest,
    create_task_model,
)
from .store import ScheduledTaskStore, ScheduledTaskStoreError


_DUE_LIMIT = 10
_MIN_TIMER_SECONDS = 0.25
_MAX_TIMER_SECONDS = 60.0

# UI 层在插件注册时挂接, 回调参数为 (任务名, 错误信息); 调用发生在
# bpy 定时器 (主线程), 监听器须自行捕获异常 (本模块保持无 UI 依赖)。
delivery_failed_listeners: list[Callable[[str, str], None]] = []


@dataclass(frozen=True)
class _FailedDelivery:
    status: str = "failed"
    session_id: str = ""
    error: str = ""


def _default_agent_service_factory():
    from ..runtime.service import AgentService

    return AgentService.get_instance()


class ScheduledMessageService:
    _instance: "ScheduledMessageService | None" = None
    _instance_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "ScheduledMessageService":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @classmethod
    def shutdown_instance(cls) -> None:
        with cls._instance_lock:
            instance, cls._instance = cls._instance, None
        if instance is not None:
            instance.unregister()

    def __init__(
        self,
        *,
        store: ScheduledTaskStore | None = None,
        agent_service_factory: Callable[[], object] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.store = store or ScheduledTaskStore(
            Path(default_data_dir()) / "scheduled_tasks.json"
        )
        self._agent_service_factory = (
            agent_service_factory or _default_agent_service_factory
        )
        self._clock = clock or time.time
        self._lock = threading.RLock()
        self._tasks: dict[str, ScheduledTask] = {}
        self._loaded = False
        self._load_error = ""
        self._timer_callback_handle = self._timer_callback
        self._timer_registered = False

    @property
    def load_error(self) -> str:
        with self._lock:
            return self._load_error

    def _ensure_loaded_locked(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            loaded = self.store.load()
        except ScheduledTaskStoreError as exc:
            self._load_error = str(exc)
            self._tasks = {}
            return

        now = self._clock()
        tasks = {task.id: skip_past_occurrences(task, now=now) for task in loaded}
        changed = any(tasks[task.id] != task for task in loaded)
        if changed:
            try:
                self.store.save(tasks.values())
            except ScheduledTaskStoreError as exc:
                self._load_error = str(exc)
                self._tasks = {}
                return
        self._tasks = tasks

    def _require_healthy_locked(self) -> None:
        self._ensure_loaded_locked()
        if self._load_error:
            raise ScheduledTaskStoreError(self._load_error)

    def _commit_locked(self, tasks: dict[str, ScheduledTask]) -> None:
        self.store.save(tasks.values())
        self._tasks = tasks

    def register(self) -> None:
        with self._lock:
            self._ensure_loaded_locked()
        try:
            import bpy
        except ImportError:
            return
        timers = bpy.app.timers
        if not timers.is_registered(self._timer_callback_handle):
            timers.register(
                self._timer_callback_handle,
                first_interval=_MIN_TIMER_SECONDS,
                persistent=True,
            )
        self._timer_registered = True

    def unregister(self) -> None:
        try:
            import bpy
        except ImportError:
            bpy = None
        if bpy is not None:
            timers = bpy.app.timers
            if timers.is_registered(self._timer_callback_handle):
                timers.unregister(self._timer_callback_handle)
        self._timer_registered = False

    def _timer_callback(self) -> float:
        try:
            return self.tick()
        except Exception as exc:
            with self._lock:
                self._load_error = f"Scheduled timer error: {type(exc).__name__}: {exc}"
            return _MAX_TIMER_SECONDS

    def list_tasks(self) -> tuple[ScheduledTask, ...]:
        with self._lock:
            self._ensure_loaded_locked()
            return tuple(
                sorted(
                    self._tasks.values(),
                    key=lambda task: (task.created_at, task.id),
                    reverse=True,
                )
            )

    def get_task(self, task_id: str) -> ScheduledTask | None:
        with self._lock:
            self._ensure_loaded_locked()
            return self._tasks.get(task_id)

    def create_task(self, request: CreateScheduledTaskRequest) -> ScheduledTask:
        with self._lock:
            self._require_healthy_locked()
            now = self._clock()
            fire_at = next_fire_at(
                request.schedule,
                request.timezone,
                strictly_after=now,
            )
            if request.enabled and fire_at is None:
                raise ValueError("The schedule has no future occurrence")
            task = create_task_model(
                request,
                now=now,
                next_fire_at=fire_at,
            )
            tasks = dict(self._tasks)
            tasks[task.id] = task
            self._commit_locked(tasks)
            return task

    def update_task(
        self,
        task_id: str,
        patch: UpdateScheduledTaskRequest,
    ) -> ScheduledTask:
        with self._lock:
            self._require_healthy_locked()
            current = self._tasks.get(task_id)
            if current is None:
                raise ValueError(f"Unknown scheduled task: {task_id}")
            values = {
                "name": current.name if patch.name is None else patch.name,
                "prompt": current.prompt if patch.prompt is None else patch.prompt,
                "target_mode": (
                    current.target_mode
                    if patch.target_mode is None
                    else patch.target_mode
                ),
                "target_session_id": (
                    current.target_session_id
                    if patch.target_session_id is None
                    else patch.target_session_id
                ),
                "schedule": (
                    current.schedule if patch.schedule is None else patch.schedule
                ),
                "timezone": (
                    current.timezone if patch.timezone is None else patch.timezone
                ),
                "enabled": current.enabled if patch.enabled is None else patch.enabled,
            }
            if values["target_mode"] == "new_session":
                values["target_session_id"] = ""
            now = self._clock()
            schedule_changed = (
                values["schedule"] != current.schedule
                or values["timezone"] != current.timezone
            )
            enabling = bool(values["enabled"] and not current.enabled)
            fire_at = current.next_fire_at
            if schedule_changed or enabling:
                fire_at = next_fire_at(
                    values["schedule"],
                    values["timezone"],
                    strictly_after=now,
                )
            if values["enabled"] and fire_at is None:
                raise ValueError("The schedule has no future occurrence")
            updated = replace(
                current,
                **values,
                next_fire_at=fire_at,
                updated_at=now,
            )
            tasks = dict(self._tasks)
            tasks[task_id] = updated
            self._commit_locked(tasks)
            return updated

    def set_enabled(self, task_id: str, enabled: bool) -> ScheduledTask:
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean")
        return self.update_task(
            task_id,
            UpdateScheduledTaskRequest(enabled=enabled),
        )

    def delete_task(self, task_id: str) -> bool:
        with self._lock:
            self._require_healthy_locked()
            if task_id not in self._tasks:
                return False
            tasks = dict(self._tasks)
            tasks.pop(task_id)
            self._commit_locked(tasks)
            return True

    def _deliver(self, task: ScheduledTask):
        try:
            service = self._agent_service_factory()
            return service.deliver_scheduled_message(
                prompt=task.prompt,
                target_session_id=task.target_session_id,
                create_new_session=task.target_mode == "new_session",
                origin_label=task.name,
            )
        except Exception as exc:
            return _FailedDelivery(error=f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _notify_failure(task: ScheduledTask) -> None:
        if task.last_delivery_status != "failed":
            return
        for listener in tuple(delivery_failed_listeners):
            listener(task.name, task.last_error)

    @staticmethod
    def _record_result(
        task: ScheduledTask,
        result: object,
        *,
        now: float,
    ) -> ScheduledTask:
        status = str(getattr(result, "status", "failed") or "failed")
        session_id = str(getattr(result, "session_id", "") or "")
        error = str(getattr(result, "error", "") or "")
        if status in {"delivered", "queued"}:
            return replace(
                task,
                last_delivery_status=status,
                last_error="",
                last_created_session_id=(
                    session_id
                    if task.target_mode == "new_session"
                    else task.last_created_session_id
                ),
                updated_at=now,
            )
        messages = {
            "missing_session": "Target session does not exist",
            "queue_full": "Target session followup queue is full",
            "failed": "Message delivery failed",
        }
        return replace(
            task,
            enabled=False if status == "missing_session" else task.enabled,
            last_delivery_status="failed",
            last_error=error or messages.get(status, f"Message delivery failed: {status}"),
            updated_at=now,
        )

    def send_now(self, task_id: str):
        with self._lock:
            self._require_healthy_locked()
            task = self._tasks.get(task_id)
            if task is None:
                raise ValueError(f"Unknown scheduled task: {task_id}")
        result = self._deliver(task)
        now = self._clock()
        updated: ScheduledTask | None = None
        with self._lock:
            current = self._tasks.get(task_id)
            if current is not None:
                updated = self._record_result(
                    replace(current, last_fire_at=now, updated_at=now),
                    result,
                    now=now,
                )
                tasks = dict(self._tasks)
                tasks[task_id] = updated
                self._commit_locked(tasks)
        if updated is not None:
            self._notify_failure(updated)
        return result

    def tick(self) -> float:
        now = self._clock()
        with self._lock:
            self._ensure_loaded_locked()
            if self._load_error:
                return _MAX_TIMER_SECONDS
            due = sorted(
                (
                    task
                    for task in self._tasks.values()
                    if task.enabled
                    and task.next_fire_at is not None
                    and task.next_fire_at <= now
                ),
                key=lambda task: (task.next_fire_at, task.created_at, task.id),
            )[:_DUE_LIMIT]
            if due:
                # Persist occurrence claims before side effects.  A crash can lose
                # a delivery, but it cannot repeat one after Blender restarts.
                claimed = dict(self._tasks)
                for task in due:
                    scheduled_for = task.next_fire_at
                    if isinstance(task.schedule, OnceSchedule):
                        following = None
                        enabled = False
                    else:
                        following = next_fire_at(
                            task.schedule,
                            task.timezone,
                            strictly_after=now,
                        )
                        enabled = task.enabled
                    claimed[task.id] = replace(
                        task,
                        enabled=enabled,
                        next_fire_at=following,
                        last_fire_at=scheduled_for,
                        updated_at=now,
                    )
                self._commit_locked(claimed)
                claimed_due = tuple(claimed[task.id] for task in due)
            else:
                claimed_due = ()

        results = [(task.id, self._deliver(task)) for task in claimed_due]
        if results:
            completed_at = self._clock()
            recorded: list[ScheduledTask] = []
            with self._lock:
                updated_tasks = dict(self._tasks)
                for task_id, result in results:
                    current = updated_tasks.get(task_id)
                    if current is not None:
                        updated_tasks[task_id] = self._record_result(
                            current,
                            result,
                            now=completed_at,
                        )
                        recorded.append(updated_tasks[task_id])
                self._commit_locked(updated_tasks)
            for task in recorded:
                self._notify_failure(task)

        with self._lock:
            future = [
                task.next_fire_at
                for task in self._tasks.values()
                if task.enabled and task.next_fire_at is not None
            ]
        if not future:
            return _MAX_TIMER_SECONDS
        delay = min(future) - self._clock()
        return max(_MIN_TIMER_SECONDS, min(_MAX_TIMER_SECONDS, delay))
