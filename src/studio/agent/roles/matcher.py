"""Deterministic role matching and team composition."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Iterable, Sequence

from .models import (
    RoleAssignment,
    RoleDefinition,
    RoleState,
    StageRequirement,
    TeamDefinition,
    TeamPlan,
    WorkflowPlan,
)
from .talents import effective_behavior, role_talents


def _team_plan_translations(
    workflow: WorkflowPlan,
    template: TeamDefinition | None,
) -> dict[str, dict[str, str]]:
    translations: dict[str, dict[str, str]] = {}
    locales = set(workflow.translations)
    if template is not None:
        locales.update(template.translations)
    for locale in locales:
        fields: dict[str, str] = {}
        workflow_fields = workflow.translations.get(locale, {})
        template_fields = template.translations.get(locale, {}) if template else {}
        translated_workflow_name = workflow_fields.get("name", "")
        if template_fields.get("name"):
            fields["name"] = template_fields["name"]
        elif locale == "zh_HANS" and translated_workflow_name:
            fields["name"] = f"{translated_workflow_name}团队"
        if workflow_fields.get("goal"):
            fields["goal"] = workflow_fields["goal"]
        if fields:
            translations[locale] = fields
    return translations


@dataclass(frozen=True)
class RoleCandidate:
    role: RoleDefinition
    state: RoleState
    score: float
    reasons: tuple[str, ...]


def _overlap(left: Iterable[str], right: Iterable[str]) -> set[str]:
    return {str(value).strip().lower() for value in left if str(value).strip()} & {
        str(value).strip().lower() for value in right if str(value).strip()
    }


def score_role(
    role: RoleDefinition,
    state: RoleState,
    stage: StageRequirement,
) -> RoleCandidate | None:
    """Score one role/state pair; missing required tags make it ineligible."""

    talents = role_talents(role, state)
    talent_tags = tuple(tag for talent in talents for tag in talent.routing_tags)
    routing_tags = role.routing_tags + role.stage_tags + talent_tags
    behavior = effective_behavior(role, state)
    required = _overlap(stage.required_tags, routing_tags)
    missing = _overlap(stage.required_tags, stage.required_tags) - required
    if missing:
        return None
    if stage.required_slots and not _overlap(stage.required_slots, role.team_slots):
        return None

    reasons: list[str] = []
    score = 0.25
    if stage.required_tags:
        score += 0.30
        reasons.append("required capabilities matched")

    preferred = _overlap(stage.preferred_tags, routing_tags)
    if preferred:
        score += min(0.18, 0.06 * len(preferred))
        reasons.append("preferred stage tags matched")

    input_match = _overlap(stage.input_types, role.input_types)
    output_match = _overlap(stage.output_types, role.output_types)
    if stage.input_types and input_match:
        score += 0.08
        reasons.append("input contract matched")
    if stage.output_types and output_match:
        score += 0.10
        reasons.append("output contract matched")

    if stage.review_required:
        if "reviewer" in role.team_slots or behavior.verification >= 0.75:
            score += 0.10
            reasons.append("strong verification fit")
        else:
            score -= 0.08

    competency_values = [
        float(state.competencies.get(tag, {}).get("confidence", 0.0))
        for tag in stage.required_tags + stage.preferred_tags
        if tag in state.competencies
    ]
    if competency_values:
        score += min(0.12, sum(competency_values) / len(competency_values) * 0.12)
        reasons.append("verified role history available")

    score += max(-0.05, min(0.08, (state.reliability - 0.5) * 0.16))
    if state.status not in {"available", "idle"}:
        score -= 0.20
        reasons.append("currently occupied")
    else:
        reasons.append("currently available")
    return RoleCandidate(role, state, max(0.0, min(1.0, score)), tuple(reasons))


def match_stage(
    roles: Sequence[RoleDefinition],
    states: Sequence[RoleState],
    stage: StageRequirement,
    *,
    exclude_state_ids: Iterable[str] = (),
) -> list[RoleCandidate]:
    excluded = {str(value) for value in exclude_state_ids}
    by_role: dict[str, list[RoleState]] = {}
    for state in states:
        if state.id not in excluded:
            by_role.setdefault(state.role_id, []).append(state)
    candidates: list[RoleCandidate] = []
    for role in roles:
        if not role.enabled:
            continue
        for state in by_role.get(role.id, ()):
            candidate = score_role(role, state, stage)
            if candidate is not None:
                candidates.append(candidate)
    candidates.sort(key=lambda item: (-item.score, item.role.id, item.state.id))
    return candidates


def compose_team(
    workflow: WorkflowPlan,
    roles: Sequence[RoleDefinition],
    states: Sequence[RoleState],
    *,
    name: str = "Auto team",
    coordination_mode: str = "sequential",
    template: TeamDefinition | None = None,
) -> TeamPlan:
    """Choose a role/state for every stage, preserving state uniqueness per stage."""

    assignments: list[RoleAssignment] = []
    role_by_id = {role.id: role for role in roles}
    for stage in workflow.stages:
        # A persistent role may own several stages in one workflow.  Avoid
        # duplicate assignment only within the same stage.
        stage_members = (
            tuple(member for member in template.members if member.supports_stage(stage.id))
            if template is not None
            else ()
        )
        allowed_role_ids = {member.role_id for member in stage_members}
        candidate_roles = (
            tuple(role for role in roles if role.id in allowed_role_ids)
            if template is not None
            else roles
        )
        candidates = match_stage(candidate_roles, states, stage)
        if not candidates:
            # A stage can still be mounted; execution will stop with an explicit
            # matching blocker instead of silently assigning the wrong role.
            continue
        selected = candidates[: stage.role_count]
        for index, candidate in enumerate(selected):
            requested_slot = stage.required_slots[index] if index < len(stage.required_slots) else ""
            role = role_by_id[candidate.role.id]
            template_slot = next(
                (
                    member.slot
                    for member in stage_members
                    if member.role_id == candidate.role.id
                ),
                "",
            )
            slot = requested_slot or template_slot or next(
                (value for value in role.team_slots if value in {"lead", "worker", "reviewer", "specialist"}),
                "worker",
            )
            assignments.append(
                RoleAssignment(
                    role_id=candidate.role.id,
                    role_state_id=candidate.state.id,
                    stage_id=stage.id,
                    slot=slot,
                    score=candidate.score,
                    reasons=candidate.reasons,
                )
            )

    return TeamPlan(
        id=f"team-{uuid.uuid4().hex}",
        name=template.name if template is not None else name,
        goal=workflow.goal,
        assignments=tuple(assignments),
        coordination_mode=(
            template.coordination_mode if template is not None else coordination_mode
        ),
        translations=_team_plan_translations(workflow, template),
    )


__all__ = ["RoleCandidate", "compose_team", "match_stage", "score_role"]
