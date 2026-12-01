from __future__ import annotations

import time

from typing import TYPE_CHECKING

from ..account import Account

if TYPE_CHECKING:
    from .history import StudioHistory


class TaskStatusSync:
    def __init__(self, interval: float = 1):
        self._last_fetch_timestamp = 0.0
        self._fetch_interval = interval

    def should_fetch(self) -> bool:
        return time.time() - self._last_fetch_timestamp > self._fetch_interval

    def fetch(self, history: StudioHistory) -> None:
        if not self.should_fetch():
            return
        grouped = history.remote_task_queries_by_backend(history.find_all_needs_status_sync_items())
        self._last_fetch_timestamp = time.time()
        if not grouped:
            return
        account = Account.get_instance()
        for backend, queries in grouped.items():
            account.add_task_queries_to_fetch_status_threaded(queries, backend)
