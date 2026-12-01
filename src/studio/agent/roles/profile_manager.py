"""One personal dossier API for voice, memories, card references and temporary heroes."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Mapping
import time
import uuid
import re

from .models import MemoryItem, RoleState
from .presentation import PROFILE_FIELDS, PROFILE_PREFERENCE, PROFILE_SCHEMA
from .registry import RoleRegistry
from .store import RoleStateStore


@dataclass(frozen=True)
class SharedHeroWork:
    job_id: str
    goal: str
    status: str
    artifacts: tuple[str, ...]
    updated_at: float


class HeroProfileManager:
    """Composed into RoleSystem; all changes use the existing state store."""
    registry: RoleRegistry
    store: RoleStateStore
    _profile_revision: int

    def _editable_hero(self, role_id: str, state_id: str) -> RoleState:
        if self.registry.find_role(role_id) is None:
            raise ValueError(f"Unknown role: {role_id}")
        if not state_id:
            raise ValueError("Choose a hero instance before editing its personality")
        state = self.store.load_role_state(state_id)
        if state is None or state.role_id != role_id:
            raise ValueError("Role state does not belong to the selected role")
        job = self.store.load_job(state.current_job_id) if state.current_job_id else None
        if state.status == "working" or (job is not None and job.status in {"queued", "running"}):
            raise ValueError("Your draft is kept. Save after this hero finishes working.")
        return state

    def update_hero_profile(
        self, role_id: str, *, state_id: str, fields: Mapping[str, str],
        card_ids: Iterable[str] | None = None,
    ) -> RoleState:
        """Save explicit draft fields, including intentional empty strings."""
        values: dict[str, str] = {}
        for key, value in fields.items():
            if key not in PROFILE_FIELDS or not isinstance(value, str):
                raise ValueError("Unsupported hero profile field")
            if len(value) > (12000 if key == "story" else 4000):
                raise ValueError("This hero profile field is too long")
            values[key] = value.strip()
        with self.store.transaction():
            state = self._editable_hero(role_id, state_id)
            preferences = dict(state.preferences)
            saved = preferences.get(PROFILE_PREFERENCE)
            profile = dict(saved) if isinstance(saved, dict) else {}
            profile.update(values)
            preferences.update(hero_profile=profile, hero_profile_schema=PROFILE_SCHEMA)
            if "personality" in values:
                preferences.pop("hero_personality", None)
            if card_ids is not None:
                ids = tuple(dict.fromkeys(value.strip() for value in card_ids if isinstance(value, str) and value.strip()))
                if len(ids) > 64 or any(not re.fullmatch(r"[A-Za-z0-9_./:-]{1,256}", value) for value in ids):
                    raise ValueError("Choose valid card references from the card library")
                preferences["hero_card_ids"] = list(ids)
            if preferences == state.preferences:
                return state
            updated = replace(state, preferences=preferences, updated_at=time.time())
            self.store.save_profile_state(updated)
            self._profile_revision += 1
            return updated

    def reset_hero_profile_fields(self, role_id: str, *, state_id: str, fields: Iterable[str]) -> RoleState:
        keys = tuple(fields)
        if any(key not in PROFILE_FIELDS for key in keys):
            raise ValueError("Unsupported hero profile field")
        with self.store.transaction():
            state = self._editable_hero(role_id, state_id)
            preferences = dict(state.preferences)
            raw = preferences.get(PROFILE_PREFERENCE)
            profile = dict(raw) if isinstance(raw, dict) else {}
            for key in keys:
                profile.pop(key, None)
            if "personality" in keys:
                preferences.pop("hero_personality", None)
            if profile:
                preferences[PROFILE_PREFERENCE] = profile
            else:
                preferences.pop(PROFILE_PREFERENCE, None)
            if preferences == state.preferences:
                return state
            updated = replace(state, preferences=preferences, updated_at=time.time())
            self.store.save_profile_state(updated)
            self._profile_revision += 1
            return updated

    def update_hero_memory(self, state_id: str, memory_id: str, *, content: str, approved: bool) -> MemoryItem:
        if not isinstance(content, str) or not content.strip() or len(content) > 12000:
            raise ValueError("Memory text must contain between 1 and 12000 characters")
        with self.store.transaction():
            state = self.store.load_role_state(state_id)
            if state is None:
                raise ValueError("This hero is no longer available")
            self._editable_hero(state.role_id, state.id)
            result = self.store.update_memory(state_id, memory_id, content=content.strip(), approved=bool(approved))
            self._profile_revision += 1
            return result

    def restore_previous_hero_profile(self, role_id: str, *, state_id: str) -> RoleState:
        """Undo the last dossier edit or upgrade without rolling back live progress."""
        with self.store.transaction():
            state = self._editable_hero(role_id, state_id)
            previous = self.store.previous_profile_state(state_id)
            if previous is None or previous.role_id != role_id:
                raise ValueError("No previous saved profile is available")
            preferences = dict(state.preferences)
            for key in (PROFILE_PREFERENCE, "hero_profile_schema", "hero_personality", "hero_card_ids"):
                if key in previous.preferences:
                    preferences[key] = previous.preferences[key]
                else:
                    preferences.pop(key, None)
            if preferences == state.preferences:
                return state
            updated = replace(state, preferences=preferences, updated_at=time.time())
            self.store.save_profile_state(updated)
            self._profile_revision += 1
            return updated

    def add_hero_memory(self, state_id: str, content: str) -> MemoryItem:
        """Remember an explicitly entered preference on one editable instance."""
        if not isinstance(content, str) or not content.strip() or len(content) > 12000:
            raise ValueError("Memory text must contain between 1 and 12000 characters")
        with self.store.transaction():
            state = self.store.load_role_state(state_id)
            if state is None:
                raise ValueError("This hero is no longer available")
            self._editable_hero(state.role_id, state.id)
            memory = MemoryItem(id=f"memory-{uuid.uuid4().hex}", role_state_id=state.id,
                content=content.strip(), approved=True, kind="user_preference", scope="role")
            self.store.append_memory(memory)
            self._profile_revision += 1
            return memory

    def delete_hero_memory(self, state_id: str, memory_id: str) -> bool:
        with self.store.transaction():
            state = self.store.load_role_state(state_id)
            if state is None:
                raise ValueError("This hero is no longer available")
            self._editable_hero(state.role_id, state.id)
            changed = self.store.delete_memory(state_id, memory_id)
            if changed:
                self._profile_revision += 1
            return changed

    def shared_hero_works(self, state_id: str) -> tuple[SharedHeroWork, ...]:
        works: list[SharedHeroWork] = []
        for job in self.store.list_jobs():
            if not any(assignment.role_state_id == state_id for assignment in job.team.assignments):
                continue
            # A claimed completion without persisted evidence is not a shared work.
            artifacts = tuple(dict.fromkeys((*job.artifacts, *(artifact for checkpoint in job.checkpoints
                if checkpoint.status == "accepted" for artifact in checkpoint.artifacts))))
            if artifacts:
                works.append(SharedHeroWork(job.id, job.goal, job.status, artifacts, job.updated_at))
        return tuple(works)

    def create_temporary_hero(
        self, job_id: str, source_role_id: str, *, title: str = "", personal_name: str = "", personality: str = "",
    ) -> RoleState:
        with self.store.transaction():
            job = self.store.load_job(job_id)
            if job is None or job.status in {"queued", "running", "completed", "cancelled", "failed"}:
                raise ValueError("Prepare a task before inviting a temporary hero")
            role = self.registry.find_role(source_role_id)
            if role is None or not role.enabled:
                raise ValueError("Choose an available hero capability to adapt")
            for existing in self.store.list_role_states(source_role_id):
                if existing.preferences.get("temporary_job_id") == job_id:
                    return existing
            fields = {key: value.strip() for key, value in (
                ("title", title), ("personal_name", personal_name), ("personality", personality)) if value.strip()}
            if any(len(value) > 4000 for value in fields.values()):
                raise ValueError("This hero profile field is too long")
            state = RoleState.new(role.id)
            state.preferences = {"temporary_hero": True, "temporary_job_id": job_id,
                                 PROFILE_PREFERENCE: fields, "hero_profile_schema": PROFILE_SCHEMA}
            self.store.save_profile_state(state)
            self._profile_revision += 1
            return state

    def retain_temporary_hero(self, job_id: str, state_id: str) -> RoleState:
        """Explicitly retain the same identity after a task reaches settlement."""
        with self.store.transaction():
            job = self.store.load_job(job_id)
            state = self.store.load_role_state(state_id)
            if job is None or job.status not in {"completed", "failed", "cancelled"}:
                raise ValueError("Finish the task before keeping this hero")
            if state is None or state.preferences.get("temporary_job_id") != job_id:
                raise ValueError("This temporary hero belongs to another task")
            if not state.preferences.get("temporary_hero"):
                return state
            preferences = dict(state.preferences)
            preferences["temporary_hero"] = False
            updated = replace(state, preferences=preferences, updated_at=time.time())
            self.store.save_profile_state(updated)
            self._profile_revision += 1
            return updated


__all__ = ["HeroProfileManager", "SharedHeroWork"]
