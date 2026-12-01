"""High-level role, team, and task APIs used by AgentService and the UI."""

from __future__ import annotations

import uuid
import time
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Mapping

from .matcher import compose_team
from .models import (
    ExperienceEvent,
    MemoryItem,
    RoleDefinition,
    RoleState,
    StageRequirement,
    TaskJob,
    TeamDefinition,
    WorkflowPlan,
)
from .registry import RoleRegistry
from .presentation import MAX_PERSONALITY_LENGTH, PERSONALITY_PREFERENCE
from .profile_manager import HeroProfileManager
from .profile_migration import migrate_hero_profiles
from .talents import effective_behavior, role_talents, talent_by_id


class RoleSystem(HeroProfileManager):
    """Owns role definitions plus persistent role/task state."""

    def __init__(self, data_dir: Path, *, package_root: Path | None = None) -> None:
        self.registry = RoleRegistry(data_dir, package_root=package_root)
        self.store = self.registry.state_store
        self._profile_revision = 0
        self.profile_migration_error = ""
        try:
            migrate_hero_profiles(self.store)
        except OSError as exc:
            # Individual snapshots remain valid; a later startup resumes safely.
            self.profile_migration_error = str(exc)
        self.store.mark_running_jobs_paused()

    def reload(self) -> None:
        self.registry.reload()
        self._profile_revision += 1

    def profile_revision(self) -> int:
        return self._profile_revision

    def roles(self) -> list[RoleDefinition]:
        return self.registry.roles()

    def workflows(self) -> list[WorkflowPlan]:
        return self.registry.workflows()

    def command_sets(self):
        return self.registry.command_sets()

    def teams(self) -> list[TeamDefinition]:
        return self.registry.teams()

    def resolve_command_slots(self, slots):
        return self.registry.resolve_command_slots(slots)

    def role_states(self, role_id: str = "") -> list[RoleState]:
        return self.registry.role_states(role_id)

    def jobs(self, *, active_only: bool = False) -> list[TaskJob]:
        return self.store.list_jobs(active_only=active_only)

    def get_job(self, job_id: str) -> TaskJob | None:
        return self.store.load_job(job_id)

    def ensure_role_state(self, role_id: str, display_name: str = "") -> RoleState:
        existing = self.registry.role_states(role_id)
        state = self.registry.ensure_role_state(role_id, display_name)
        if not existing:
            self._profile_revision += 1
        return state

    def role_profile(self, role_id: str, state_id: str = ""):
        """Return the effective behavior and equipped talent definitions."""

        role = self.registry.find_role(role_id)
        if role is None:
            raise ValueError(f"Unknown role: {role_id}")
        state = self.store.load_role_state(state_id) if state_id else self.ensure_role_state(role.id)
        if state is None or state.role_id != role.id:
            raise ValueError("Role state does not belong to the selected role")
        return effective_behavior(role, state), role_talents(role, state)

    def update_role_profile(
        self,
        role_id: str,
        *,
        state_id: str = "",
        selected_talent_ids: Iterable[str] | None = None,
        behavior_overrides: Mapping[str, object] | None = None,
    ) -> RoleState:
        """Persist user customizations without mutating the reusable role."""

        role = self.registry.find_role(role_id)
        if role is None:
            raise ValueError(f"Unknown role: {role_id}")
        state = self.store.load_role_state(state_id) if state_id else self.ensure_role_state(role.id)
        if state is None or state.role_id != role.id:
            raise ValueError("Role state does not belong to the selected role")
        if selected_talent_ids is not None:
            if isinstance(selected_talent_ids, str):
                selected_talent_ids = (selected_talent_ids,)
            selected: list[str] = []
            for identifier in selected_talent_ids:
                key = str(identifier or "").strip()
                if key and key not in selected and talent_by_id(key) is not None:
                    selected.append(key)
            state.selected_talent_ids = tuple(selected)
        if behavior_overrides is not None:
            allowed = {
                "initiative",
                "planning",
                "creativity",
                "risk_tolerance",
                "verification",
                "communication",
            }
            normalized: dict[str, float] = {}
            for key, value in behavior_overrides.items():
                if str(key) not in allowed:
                    continue
                try:
                    normalized[str(key)] = max(0.0, min(1.0, float(value)))
                except (TypeError, ValueError):
                    continue
            state.behavior_overrides = normalized
        state.updated_at = time.time()
        self.store.save_role_state(state)
        self._profile_revision += 1
        return state

    def update_hero_personality(
        self,
        role_id: str,
        *,
        state_id: str,
        personality: str,
    ) -> RoleState:
        """Save voice for one explicit instance; failed writes change no live state."""

        if not isinstance(personality, str):
            raise ValueError("Hero personality must be text")
        value = personality.strip()
        if len(value) > MAX_PERSONALITY_LENGTH:
            raise ValueError("Hero personality must be at most 4000 characters")
        with self.store.transaction():
            state = self._editable_hero(role_id, state_id)
            preferences = dict(state.preferences)
            if value:
                preferences[PERSONALITY_PREFERENCE] = value
            else:
                preferences.pop(PERSONALITY_PREFERENCE, None)
            # Keep callers of the original editor coherent after migration.
            saved = preferences.get("hero_profile")
            if isinstance(saved, dict):
                profile = dict(saved)
                if value:
                    profile["personality"] = value
                else:
                    profile.pop("personality", None)
                if profile:
                    preferences["hero_profile"] = profile
                else:
                    preferences.pop("hero_profile", None)
            if preferences == state.preferences:
                return state
            updated = replace(state, preferences=preferences, updated_at=time.time())
            self.store.save_profile_state(updated)
            self._profile_revision += 1
            return updated

    def reset_role_profile(self, role_id: str, *, state_id: str = "") -> RoleState:
        """Return one role instance to its reusable definition defaults."""
        role = self.registry.find_role(role_id)
        if role is None:
            raise ValueError(f"Unknown role: {role_id}")
        state = self.store.load_role_state(state_id) if state_id else self.ensure_role_state(role.id)
        if state is None or state.role_id != role.id:
            raise ValueError("Role state does not belong to the selected role")
        state.selected_talent_ids = None
        state.behavior_overrides = {}
        state.updated_at = time.time()
        self.store.save_role_state(state)
        self._profile_revision += 1
        return state

    def _states_for_matching(self) -> list[RoleState]:
        states = [state for state in self.role_states() if not state.preferences.get("temporary_hero")]
        by_role = {state.role_id for state in states}
        for role in self.roles():
            if role.enabled and role.id not in by_role:
                states.append(self.ensure_role_state(role.id))
        return states

    @staticmethod
    def default_workflow(goal: str) -> WorkflowPlan:
        """Create a generic plan for a natural-language goal without old content."""

        text = str(goal or "").strip()
        if not text:
            raise ValueError("Task goal cannot be empty")
        return WorkflowPlan(
            id=f"ad-hoc-{uuid.uuid4().hex[:12]}",
            name="Ad hoc role team task",
            goal=text,
            translations={"zh_HANS": {"name": "临时角色团队任务"}},
            stages=(
                StageRequirement(
                    id="understand",
                    name="Understand goal",
                    goal="Turn the user's brief into a concrete plan and acceptance checks.",
                    required_tags=("analysis",),
                    output_types=("plan",),
                    role_count=1,
                    required_slots=("lead",),
                    review_required=False,
                    confirmation_required=False,
                    translations={
                        "zh_HANS": {
                            "name": "理解目标",
                            "goal": "将用户需求整理为具体计划和验收检查项。",
                        }
                    },
                ),
                StageRequirement(
                    id="execute",
                    name="Execute work",
                    goal=text,
                    required_tags=("execution",),
                    input_types=("plan",),
                    output_types=("result",),
                    role_count=1,
                    required_slots=("worker",),
                    review_required=False,
                    confirmation_required=True,
                    translations={"zh_HANS": {"name": "执行工作"}},
                ),
                StageRequirement(
                    id="review",
                    name="Review result",
                    goal="Verify the result against the goal and report remaining gaps.",
                    required_tags=("review",),
                    input_types=("result",),
                    output_types=("report",),
                    role_count=1,
                    required_slots=("reviewer",),
                    review_required=True,
                    confirmation_required=False,
                    translations={
                        "zh_HANS": {
                            "name": "审查结果",
                            "goal": "根据任务目标验证结果并报告剩余缺口。",
                        }
                    },
                ),
            ),
        )

    def mount_task(
        self,
        goal: str,
        *,
        workflow: WorkflowPlan | None = None,
        workflow_id: str = "",
        team_id: str = "",
        project_id: str = "",
        auto_run: bool = True,
        retry_limit: int = 1,
        team_name: str = "",
        translations: Mapping[str, Mapping[str, str]] | None = None,
        persist: bool = True,
    ) -> TaskJob:
        plan = workflow
        if plan is None and workflow_id:
            plan = self.registry.find_workflow(workflow_id)
            if plan is None:
                raise ValueError(f"Unknown workflow: {workflow_id}")
        plan = plan or self.default_workflow(goal)
        selected_team_id = str(team_id or plan.default_team_id).strip()
        team_template = None
        if selected_team_id:
            team_template = self.registry.find_team(selected_team_id)
            if team_template is None or not team_template.enabled:
                raise ValueError(f"Unknown or disabled team: {selected_team_id}")
        states = self._states_for_matching()
        team = compose_team(
            plan,
            self.roles(),
            states,
            name=team_name or f"Team for {plan.name}",
            template=team_template,
        )
        job_translations: Mapping[str, Mapping[str, str]] | None = translations
        if not job_translations and str(goal or "").strip() in {"", plan.goal}:
            job_translations = {
                locale: {"goal": fields["goal"]}
                for locale, fields in plan.translations.items()
                if fields.get("goal")
            }
        job = TaskJob(
            id=f"job-{uuid.uuid4().hex}",
            goal=str(goal or plan.goal).strip(),
            workflow=plan,
            team=team,
            project_id=project_id,
            auto_run=bool(auto_run),
            retry_limit=retry_limit,
            translations=dict(job_translations or {}),
        )
        assigned_stage_ids = {assignment.stage_id for assignment in team.assignments}
        missing_stage_ids = [
            stage.id for stage in plan.stages if stage.id not in assigned_stage_ids
        ]
        if missing_stage_ids:
            job.status = "blocked"
            job.last_error = (
                "No available role matched workflow stages: "
                + ", ".join(missing_stage_ids)
            )
        if persist:
            self.store.save_job(job)
        return job

    def save_job(self, job: TaskJob) -> None:
        job.touch()
        self.store.save_job(job)

    def add_memory(
        self,
        role_state_id: str,
        content: str,
        *,
        kind: str = "semantic",
        scope: str = "role",
        tags: Iterable[str] = (),
        source_job_id: str = "",
        source_artifacts: Iterable[str] = (),
        confidence: float = 0.5,
        approved: bool = False,
    ) -> MemoryItem:
        memory = MemoryItem(
            id=f"memory-{uuid.uuid4().hex}",
            role_state_id=role_state_id,
            kind=kind,
            scope=scope,
            content=content,
            tags=tuple(tags),
            source_job_id=source_job_id,
            source_artifacts=tuple(source_artifacts),
            confidence=confidence,
            approved=approved,
        )
        self.store.append_memory(memory)
        return memory

    def memories_for_role(
        self,
        role_state_id: str,
        *,
        tags: Iterable[str] = (),
        scope: str = "",
        approved_only: bool = False,
    ) -> list[MemoryItem]:
        return self.store.list_memories(
            role_state_id,
            tags=tags,
            scope=scope,
            approved_only=approved_only,
        )

    def settle_stage(
        self,
        job: TaskJob,
        *,
        stage_id: str,
        role_state_id: str,
        outcome: str,
        quality: float,
        reviewer_confidence: float,
        difficulty: float = 0.5,
        capability_tags: Iterable[str] = (),
        evidence: Iterable[str] = (),
        summary: str = "",
        event_id: str = "",
        reason: str = "",
        completion_experience: int = 0,
    ) -> ExperienceEvent:
        event = ExperienceEvent(
            id=event_id or f"experience-{uuid.uuid4().hex}",
            role_state_id=role_state_id,
            job_id=job.id,
            stage_id=stage_id,
            outcome=outcome,
            quality=quality,
            reviewer_confidence=reviewer_confidence,
            difficulty=difficulty,
            capability_tags=tuple(capability_tags),
            evidence=tuple(evidence),
            summary=summary,
            reason=reason,
            completion_experience=completion_experience,
        )
        if reason == "verified_card_completion":
            with self.store.transaction():
                state = self.store.load_role_state(role_state_id)
                if state is None:
                    raise ValueError(f"Unknown role state: {role_state_id}")
                previous = next((item for item in self.store.list_experience(role_state_id) if item.id==event.id), None)
                if previous is not None:
                    if (previous.job_id, previous.stage_id, previous.reason) != (event.job_id, event.stage_id, event.reason):
                        raise ValueError("Completion experience identity belongs to another task")
                    event = previous
                else:
                    # Journal first. Recovery can finish the atomic state write
                    # using its applied-event ledger without awarding twice.
                    self.store.append_experience(event)
                awarded = state.apply_experience(event)
                self.store.save_role_state(state)
                if awarded:
                    self._profile_revision += 1
                return event
        state = self.store.load_role_state(role_state_id)
        if state is None:
            raise ValueError(f"Unknown role state: {role_state_id}")
        state.apply_experience(event)
        self.store.append_experience(event)
        self.store.save_role_state(state)
        return event


__all__ = ["RoleSystem"]
