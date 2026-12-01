"""Durable storage for role state, memories, experience, and task jobs."""

from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Iterable, Iterator

from .models import ExperienceEvent, MemoryItem, RoleState, TaskJob

_STORE_LOCKS: dict[str, threading.RLock] = {}

class RoleStateStore:
    """Small file-backed store with atomic snapshots and append-only ledgers."""

    def __init__(self, root: Path):
        self.root = Path(root).expanduser()
        self.role_states_root = self.root / "role_states"
        self.memories_root = self.root / "memories"
        self.experience_root = self.root / "experience"
        self.jobs_root = self.root / "jobs"
        for directory in (
            self.role_states_root,
            self.memories_root,
            self.experience_root,
            self.jobs_root,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self._lock = _STORE_LOCKS.setdefault(str(self.root.resolve()), threading.RLock())

    @staticmethod
    def _safe_id(value: str) -> str:
        value = str(value or "").strip()
        if not value or Path(value).name != value or value in {".", ".."}:
            raise ValueError("invalid persisted identifier")
        return value

    @staticmethod
    def _write_json(path: Path, payload: dict) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, path)
        except OSError:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    @staticmethod
    def _read_json(path: Path) -> dict | None:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        return value if isinstance(value, dict) else None

    def save_role_state(self, state: RoleState) -> None:
        identifier = self._safe_id(state.id)
        with self._lock:
            self._write_json(self.role_states_root / f"{identifier}.json", state.to_dict())

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Keep a read/modify/write series on this store under one reentrant lock."""
        with self._lock:
            yield

    def save_profile_state(self, state: RoleState) -> None:
        """Keep an exact pre-edit snapshot before atomically replacing a profile."""
        identifier = self._safe_id(state.id)
        path = self.role_states_root / f"{identifier}.json"
        with self._lock:
            if path.exists():
                original = path.read_bytes()
                backup = self.root / "backups" / "hero-profiles-v2"
                backup.mkdir(parents=True, exist_ok=True)
                target = backup / f"{identifier}-{sha256(original).hexdigest()[:16]}.json"
                if not target.exists():
                    temporary = target.with_suffix(".tmp")
                    try:
                        temporary.write_bytes(original)
                        os.replace(temporary, target)
                    finally:
                        temporary.unlink(missing_ok=True)
                else:
                    target.touch()
            self.save_role_state(state)

    def previous_profile_state(self, state_id: str) -> RoleState | None:
        """Read the most recently backed-up dossier for this exact instance."""
        identifier = self._safe_id(state_id)
        directory = self.root / "backups" / "hero-profiles-v2"
        with self._lock:
            current = self.load_role_state(state_id)
            keys = ("hero_profile", "hero_profile_schema", "hero_personality", "hero_card_ids")
            current_profile = {key: current.preferences[key] for key in keys
                               if current is not None and key in current.preferences}
            paths = sorted(directory.glob(f"{identifier}-*.json"),
                           key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True)
            for path in paths:
                raw = self._read_json(path)
                if raw is None:
                    continue
                state = RoleState.from_dict(raw)
                profile = {key: state.preferences[key] for key in keys if key in state.preferences}
                if state.id == state_id and profile != current_profile:
                    return state
        return None

    def update_memory(self, state_id: str, memory_id: str, *, content: str, approved: bool) -> MemoryItem:
        path = self.memories_root / f"{self._safe_id(memory_id)}.json"
        with self._lock:
            raw = self._read_json(path)
            if raw is None:
                raise ValueError("This memory is no longer available")
            memory = MemoryItem.from_dict(raw)
            if memory.role_state_id != state_id:
                raise ValueError("This memory belongs to another hero")
            memory.content, memory.approved = content, approved
            self._write_json(path, memory.to_dict())
            return memory

    def delete_memory(self, state_id: str, memory_id: str) -> bool:
        path = self.memories_root / f"{self._safe_id(memory_id)}.json"
        with self._lock:
            raw = self._read_json(path)
            if raw is None:
                return False
            memory = MemoryItem.from_dict(raw)
            if memory.role_state_id != state_id:
                raise ValueError("This memory belongs to another hero")
            path.unlink()
            return True

    def load_role_state(self, state_id: str) -> RoleState | None:
        identifier = self._safe_id(state_id)
        with self._lock:
            raw = self._read_json(self.role_states_root / f"{identifier}.json")
        if raw is None:
            return None
        try:
            return RoleState.from_dict(raw)
        except (TypeError, ValueError, KeyError):
            return None

    def list_role_states(self, role_id: str = "") -> list[RoleState]:
        wanted = str(role_id or "").strip()
        result: list[RoleState] = []
        with self._lock:
            paths = sorted(self.role_states_root.glob("*.json"), key=lambda p: p.name.lower())
            raw_values = [self._read_json(path) for path in paths]
        for raw in raw_values:
            if raw is None:
                continue
            try:
                state = RoleState.from_dict(raw)
            except (TypeError, ValueError, KeyError):
                continue
            if not wanted or state.role_id == wanted:
                result.append(state)
        return result

    def append_memory(self, memory: MemoryItem) -> None:
        identifier = self._safe_id(memory.id)
        with self._lock:
            self._write_json(self.memories_root / f"{identifier}.json", memory.to_dict())

    def list_memories(
        self,
        role_state_id: str,
        *,
        tags: Iterable[str] = (),
        scope: str = "",
        approved_only: bool = False,
    ) -> list[MemoryItem]:
        wanted_tags = {str(tag).strip().lower() for tag in tags if str(tag).strip()}
        wanted_scope = str(scope or "").strip().lower()
        result: list[MemoryItem] = []
        with self._lock:
            raw_values = [
                self._read_json(path)
                for path in sorted(self.memories_root.glob("*.json"), key=lambda p: p.name.lower())
            ]
        for raw in raw_values:
            if raw is None:
                continue
            try:
                memory = MemoryItem.from_dict(raw)
            except (TypeError, ValueError, KeyError):
                continue
            if memory.role_state_id != role_state_id:
                continue
            if wanted_scope and memory.scope.lower() != wanted_scope:
                continue
            if approved_only and not memory.approved:
                continue
            if wanted_tags and not wanted_tags.intersection({tag.lower() for tag in memory.tags}):
                continue
            result.append(memory)
        result.sort(key=lambda item: (item.confidence, item.created_at), reverse=True)
        return result

    def append_experience(self, event: ExperienceEvent) -> None:
        identifier = self._safe_id(event.role_state_id)
        with self._lock:
            path = self.experience_root / f"{identifier}.jsonl"
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")

    def list_experience(self, role_state_id: str) -> list[ExperienceEvent]:
        identifier = self._safe_id(role_state_id)
        path = self.experience_root / f"{identifier}.jsonl"
        result: list[ExperienceEvent] = []
        with self._lock:
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                return []
        for line in lines:
            try:
                raw = json.loads(line)
                result.append(ExperienceEvent.from_dict(raw))
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
        return result

    def save_job(self, job: TaskJob) -> None:
        identifier = self._safe_id(job.id)
        with self._lock:
            self._write_json(self.jobs_root / f"{identifier}.json", job.to_dict())

    def load_job(self, job_id: str) -> TaskJob | None:
        identifier = self._safe_id(job_id)
        with self._lock:
            raw = self._read_json(self.jobs_root / f"{identifier}.json")
        if raw is None:
            return None
        try:
            return TaskJob.from_dict(raw)
        except (TypeError, ValueError, KeyError):
            return None

    def list_jobs(self, *, active_only: bool = False) -> list[TaskJob]:
        active = {"mounted", "queued", "running", "paused", "review"}
        with self._lock:
            raw_values = [
                self._read_json(path)
                for path in sorted(self.jobs_root.glob("*.json"), key=lambda p: p.name.lower())
            ]
        result: list[TaskJob] = []
        for raw in raw_values:
            if raw is None:
                continue
            try:
                job = TaskJob.from_dict(raw)
            except (TypeError, ValueError, KeyError):
                continue
            if active_only and job.status not in active:
                continue
            result.append(job)
        result.sort(key=lambda job: job.updated_at, reverse=True)
        return result

    def mark_running_jobs_paused(self) -> list[TaskJob]:
        """Convert jobs interrupted by an add-on restart into resumable jobs."""

        changed: list[TaskJob] = []
        for job in self.list_jobs(active_only=True):
            if job.status != "running":
                continue
            job.status = "paused"
            job.last_error = "Execution was interrupted; resume from the last checkpoint."
            job.touch()
            self.save_job(job)
            changed.append(job)
        return changed


__all__ = ["RoleStateStore"]
