"""A durable record of Agent tool calls that may change the scene, and of file saves.

An interrupted run must resume without repeating a scene change that already
happened, and without assuming one that never happened or was lost. For every
call that may change the scene the Agent loop records its intent before
dispatch, the provider records that it started on Blender's main thread right
before the operation (the operation does not run if that record cannot be
written), and the loop records its result. Each file save is recorded too.

After an exit or a file switch, ``reconcile`` tells for one call whether it did
not run, may or may not have run, ran and is in the scene, or ran but is
probably lost because the file was reopened from an earlier save.

Records are kept in a SQLite database in WAL mode, so a committed record
survives a crash of Blender. This module does not import bpy.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

try:
    from ...logger import logger
except (ImportError, ValueError):  # Isolated test packages load this module without the add-on root.
    logger = logging.getLogger(__name__)

# Identify the scene in memory across add-on reloads: the Blender process and
# how many files it has loaded. The environment lasts as long as the process.
_PROCESS_KEY = "INFHEARTOS_AGENT_PROCESS"
_LOADS_KEY = "INFHEARTOS_AGENT_FILE_LOADS"
# Results are kept for the model; very long ones are cut.
_RESULT_CHARS = 4000
# Records older than this are dropped when the journal opens.
_KEEP_SECONDS = 14 * 24 * 3600.0
# How long opening waits for another connection that is switching the log to WAL.
_WAL_SWITCH_WAIT_SECONDS = 5.0


def enable_wal(connection: sqlite3.Connection) -> None:
    """Switch to WAL, waiting out another connection doing the same.

    SQLite reports a concurrent journal-mode switch as locked at once instead of
    using the busy timeout, so two connections opening a new log together (the
    journal and the token budget, or two Blender processes) would otherwise fail.
    """
    deadline = time.monotonic() + _WAL_SWITCH_WAIT_SECONDS
    while True:
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as error:
            if "locked" not in str(error) or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


# Outcomes of ``reconcile`` for one interrupted call.
NOT_RUN = "not_run"
UNKNOWN = "unknown"
DONE = "done"
LOST = "lost"


def file_session() -> str:
    """The scene in memory: this Blender process and the number of files it loaded."""
    process = os.environ.setdefault(_PROCESS_KEY, uuid.uuid4().hex)
    return f"{process}:{os.environ.get(_LOADS_KEY, '0')}"


def note_file_loaded() -> None:
    """A file was loaded: changes made before are no longer in memory unless saved."""
    os.environ[_LOADS_KEY] = str(int(os.environ.get(_LOADS_KEY, "0") or 0) + 1)


@dataclass(frozen=True)
class CallRecord:
    session_id: str
    call_id: str
    tool: str
    file: str
    intent_at: float
    started_at: float | None
    finished_at: float | None
    status: str
    result: str


def reconcile(record: CallRecord | None, *, precise_start: bool, current_file: str,
              saved_after: float | None) -> str:
    """What happened to one call that may have changed the scene.

    ``precise_start`` says the call's provider records the start right before the
    operation, so a missing start means it did not run, even when the call
    returned (e.g. refused or cancelled first). ``saved_after`` is the time of
    the first save of the call's file at or after the call, or None.
    """
    if record is None:
        return UNKNOWN
    if record.started_at is None and precise_start:
        return NOT_RUN
    # A change made in memory is gone once the file is reopened, unless a save kept it.
    kept = record.file == current_file or saved_after is not None
    if record.finished_at is not None:
        return DONE if kept else LOST
    if record.started_at is None:
        return UNKNOWN
    return UNKNOWN if kept else LOST


class CallJournal:
    """Thread-safe; every write is committed before it returns."""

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
                    "CREATE TABLE IF NOT EXISTS calls (session_id TEXT NOT NULL, call_id TEXT NOT NULL, "
                    "tool TEXT NOT NULL, file TEXT NOT NULL, intent_at REAL NOT NULL, started_at REAL, "
                    "finished_at REAL, status TEXT NOT NULL DEFAULT '', result TEXT NOT NULL DEFAULT '', "
                    "PRIMARY KEY (session_id, call_id))")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS saves (project_id TEXT NOT NULL, file TEXT NOT NULL, saved_at REAL NOT NULL)")
                connection.execute("CREATE INDEX IF NOT EXISTS saves_by_file ON saves (file, saved_at)")
                cutoff = time.time() - _KEEP_SECONDS
                connection.execute("DELETE FROM calls WHERE intent_at < ?", (cutoff,))
                connection.execute("DELETE FROM saves WHERE saved_at < ?", (cutoff,))
            except BaseException:
                connection.close()
                raise
            self._connection = connection
        return self._connection

    def _write(self, statement: str, values: tuple) -> bool:
        try:
            with self._lock:
                self._connect().execute(statement, values)
            return True
        except (OSError, sqlite3.Error):
            logger.exception("Cannot write the Agent call journal at %s", self.path)
            return False

    def intent(self, session_id: str, call_id: str, tool: str) -> bool:
        """Before dispatch: this call may change the scene."""
        return self._write(
            "INSERT OR REPLACE INTO calls (session_id, call_id, tool, file, intent_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, call_id, tool, file_session(), time.time()))

    def started(self, session_id: str, call_id: str) -> bool:
        """On Blender's main thread right before the operation; False means do not run it."""
        return self._write("UPDATE calls SET started_at = ?, file = ? WHERE session_id = ? AND call_id = ?",
                           (time.time(), file_session(), session_id, call_id))

    def finished(self, session_id: str, call_id: str, status: str, result: str) -> None:
        self._write("UPDATE calls SET finished_at = ?, status = ?, result = ? WHERE session_id = ? AND call_id = ?",
                    (time.time(), status, result[:_RESULT_CHARS], session_id, call_id))

    def saved(self, project_id: str) -> None:
        """The scene in memory was saved to its file."""
        self._write("INSERT INTO saves (project_id, file, saved_at) VALUES (?, ?, ?)",
                    (project_id, file_session(), time.time()))

    def calls(self, session_id: str) -> dict[str, CallRecord]:
        try:
            with self._lock:
                rows = self._connect().execute(
                    "SELECT session_id, call_id, tool, file, intent_at, started_at, finished_at, status, result "
                    "FROM calls WHERE session_id = ?", (session_id,)).fetchall()
        except (OSError, sqlite3.Error):
            logger.exception("Cannot read the Agent call journal at %s", self.path)
            return {}
        return {row[1]: CallRecord(*row) for row in rows}

    def saved_after(self, record: CallRecord) -> float | None:
        """The first save of the record's file at or after the call, or None."""
        moment = record.finished_at or record.started_at or record.intent_at
        try:
            with self._lock:
                row = self._connect().execute(
                    "SELECT MIN(saved_at) FROM saves WHERE file = ? AND saved_at >= ?", (record.file, moment)).fetchone()
        except (OSError, sqlite3.Error):
            logger.exception("Cannot read the Agent call journal at %s", self.path)
            return None
        return row[0] if row and row[0] is not None else None

    def forget(self, session_id: str) -> None:
        self._write("DELETE FROM calls WHERE session_id = ?", (session_id,))

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None


_JOURNALS: dict[Path, CallJournal] = {}
_JOURNALS_LOCK = threading.Lock()


def journal_for(data_dir: str | Path) -> CallJournal:
    """The shared journal of one Agent data directory."""
    path = Path(data_dir) / "runs.sqlite3"
    with _JOURNALS_LOCK:
        journal = _JOURNALS.get(path)
        if journal is None:
            journal = _JOURNALS[path] = CallJournal(path)
        return journal


__all__ = [
    "DONE",
    "LOST",
    "NOT_RUN",
    "UNKNOWN",
    "CallJournal",
    "CallRecord",
    "file_session",
    "journal_for",
    "note_file_loaded",
    "reconcile",
]
