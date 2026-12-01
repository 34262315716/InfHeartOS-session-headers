"""A hard limit on the model tokens of one task, for when prices are unknown.

A task is everything that runs for one message of the user: its runs and
automatic continuations, its subagents, retries and context summaries. It is
keyed by the id of its chat. Before each model request the task reserves the
request's upper bound (estimated input plus its output limit). A request whose
reservation would pass the limit is not sent; the run pauses until the user
continues, and every message of the user starts a new allowance.

After the request its reservation is settled at the tokens the service reported
or, without a report, at an estimate of what was sent and received. It is
released when the service refused the request, and kept whole when a response
broke off with its usage unknown. Reservations are committed to the run log
(SQLite in WAL mode), so the requests an exit interrupted still count after a
restart.

A token limit is not a spending limit: what a token costs depends on the model.
This module does not import bpy.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from .call_journal import enable_wal

try:
    from ...logger import logger
except (ImportError, ValueError):  # Isolated test packages load this module without the add-on root.
    logger = logging.getLogger(__name__)

# Records older than this are dropped when the budget opens.
_KEEP_SECONDS = 14 * 24 * 3600.0


class TokenLimitReached(Exception):
    """A request would pass its task's token limit, so it was not sent."""

    def __init__(self, limit: int) -> None:
        super().__init__(f"The task used its limit of {limit} tokens.")
        self.limit = limit


class TokenBudget:
    """Tokens used and reserved per task. Thread-safe; every change is committed before it returns."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._connection: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._connection is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path, timeout=5.0, check_same_thread=False, isolation_level=None)
            try:
                enable_wal(connection)
                connection.execute("PRAGMA synchronous=NORMAL")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS task_tokens (task TEXT NOT NULL, request TEXT NOT NULL, "
                    "tokens INTEGER NOT NULL, settled INTEGER NOT NULL DEFAULT 0, at REAL NOT NULL, "
                    "PRIMARY KEY (task, request))")
                connection.execute("DELETE FROM task_tokens WHERE at < ?", (time.time() - _KEEP_SECONDS,))
            except BaseException:
                connection.close()
                raise
            self._connection = connection
        return self._connection

    def reserve(self, task: str, tokens: int, limit: int) -> str | None:
        """Reserve ``tokens`` for one request of ``task``; returns the reservation, or None
        when what the task used and reserved plus these would pass ``limit``.

        Raises sqlite3.Error or OSError when the reservation cannot be recorded.
        """
        request = uuid.uuid4().hex
        with self._lock:
            connection = self._connect()
            # One transaction, so another Blender process cannot reserve in between.
            connection.execute("BEGIN IMMEDIATE")
            try:
                used = connection.execute(
                    "SELECT COALESCE(SUM(tokens), 0) FROM task_tokens WHERE task = ?", (task,)).fetchone()[0]
                if used + tokens > limit:
                    connection.execute("ROLLBACK")
                    return None
                connection.execute("INSERT INTO task_tokens (task, request, tokens, at) VALUES (?, ?, ?, ?)",
                                   (task, request, max(0, int(tokens)), time.time()))
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        return request

    def _write(self, statement: str, values: tuple) -> None:
        try:
            with self._lock:
                self._connect().execute(statement, values)
        except (OSError, sqlite3.Error):
            logger.exception("Cannot write the task token budget at %s", self.path)

    def settle(self, task: str, request: str, tokens: int) -> None:
        """The request used ``tokens``; the rest of its reservation is free again."""
        self._write("UPDATE task_tokens SET tokens = ?, settled = 1 WHERE task = ? AND request = ?",
                    (max(0, int(tokens)), task, request))

    def release(self, task: str, request: str) -> None:
        """The service refused the request: it used nothing."""
        self._write("DELETE FROM task_tokens WHERE task = ? AND request = ?", (task, request))

    def reset(self, task: str) -> None:
        """The user sent a message: the task starts a new allowance."""
        self._write("DELETE FROM task_tokens WHERE task = ?", (task,))

    def used(self, task: str) -> int:
        """Tokens the task used, or reserved for requests in flight or of unknown usage."""
        try:
            with self._lock:
                row = self._connect().execute(
                    "SELECT COALESCE(SUM(tokens), 0) FROM task_tokens WHERE task = ?", (task,)).fetchone()
        except (OSError, sqlite3.Error):
            logger.exception("Cannot read the task token budget at %s", self.path)
            return 0
        return int(row[0])

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None


_BUDGETS: dict[Path, TokenBudget] = {}
_BUDGETS_LOCK = threading.Lock()


def budget_for(data_dir: str | Path) -> TokenBudget:
    """The shared token budget of one Agent data directory, kept in its run log."""
    path = Path(data_dir) / "runs.sqlite3"
    with _BUDGETS_LOCK:
        budget = _BUDGETS.get(path)
        if budget is None:
            budget = _BUDGETS[path] = TokenBudget(path)
        return budget


@dataclass(frozen=True)
class TaskAllowance:
    """The token limit of the task a run belongs to."""

    budget: TokenBudget
    task: str
    limit: int


_allowance: ContextVar[TaskAllowance | None] = ContextVar("infheartos_task_token_allowance", default=None)


@contextmanager
def bound(allowance: TaskAllowance | None) -> Iterator[None]:
    """Count the model requests made inside this block toward ``allowance``; None counts nothing."""
    token = _allowance.set(allowance)
    try:
        yield
    finally:
        _allowance.reset(token)


@dataclass
class Reservation:
    """The reserved upper bound of one model request; settle or release it once."""

    budget: TokenBudget
    task: str
    request: str

    def settle(self, tokens: int) -> None:
        self.budget.settle(self.task, self.request, tokens)

    def release(self) -> None:
        self.budget.release(self.task, self.request)


def reserve_request(tokens: int) -> Reservation | None:
    """Reserve one model request's upper bound in the bound task; None when it has no limit.

    Raises TokenLimitReached when the request would pass the limit, and
    sqlite3.Error or OSError when the reservation cannot be recorded; the request
    must not be sent then.
    """
    allowance = _allowance.get()
    if allowance is None or allowance.limit <= 0:
        return None
    request = allowance.budget.reserve(allowance.task, tokens, allowance.limit)
    if request is None:
        raise TokenLimitReached(allowance.limit)
    return Reservation(allowance.budget, allowance.task, request)


__all__ = [
    "Reservation",
    "TaskAllowance",
    "TokenBudget",
    "TokenLimitReached",
    "budget_for",
    "bound",
    "reserve_request",
]
