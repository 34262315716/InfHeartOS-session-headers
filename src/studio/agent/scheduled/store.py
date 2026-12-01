"""Strict atomic JSON persistence for scheduled messages."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Iterable

from .models import ScheduledTask


STORE_VERSION = 1


class ScheduledTaskStoreError(RuntimeError):
    """The task file could not be read, validated, or written."""


class ScheduledTaskStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._io_lock = threading.RLock()

    def load(self) -> tuple[ScheduledTask, ...]:
        with self._io_lock:
            if not self.path.exists():
                return ()
            try:
                value = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ScheduledTaskStoreError(
                    f"Unable to read scheduled tasks: {exc}"
                ) from exc
            if not isinstance(value, dict) or set(value) != {"version", "tasks"}:
                raise ScheduledTaskStoreError(
                    "Scheduled task file must contain only version and tasks"
                )
            if (
                isinstance(value["version"], bool)
                or not isinstance(value["version"], int)
                or value["version"] != STORE_VERSION
            ):
                raise ScheduledTaskStoreError(
                    f"Unsupported scheduled task file version: {value['version']!r}"
                )
            if not isinstance(value["tasks"], list):
                raise ScheduledTaskStoreError("Scheduled task list must be an array")
            try:
                tasks = tuple(ScheduledTask.from_dict(item) for item in value["tasks"])
            except (TypeError, ValueError) as exc:
                raise ScheduledTaskStoreError(
                    f"Invalid scheduled task file: {exc}"
                ) from exc
            ids = [task.id for task in tasks]
            if len(ids) != len(set(ids)):
                raise ScheduledTaskStoreError("Scheduled task ids must be unique")
            return tasks

    def save(self, tasks: Iterable[ScheduledTask]) -> None:
        snapshot = tuple(tasks)
        ids = [task.id for task in snapshot]
        if len(ids) != len(set(ids)):
            raise ScheduledTaskStoreError("Scheduled task ids must be unique")
        payload = {
            "version": STORE_VERSION,
            "tasks": [task.to_dict() for task in snapshot],
        }
        with self._io_lock:
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                os.replace(temporary, self.path)
            except OSError as exc:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
                raise ScheduledTaskStoreError(
                    f"Unable to save scheduled tasks: {exc}"
                ) from exc
