"""Reusable role talents and the effective-profile helpers.

Talents are intentionally smaller than roles: they describe one repeatable
working habit, while a role owns the mission and tool boundary.  The catalog
is code-backed for the first MVP; user-authored catalogs can be added without
changing the role/state contract later.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

from .localization import (
    DEFAULT_LOCALE,
    active_locale,
    localized_text,
    normalize_locale,
    normalize_translations,
)
from .models import BehaviorPolicy


def _text(value: object) -> str:
    return str(value or "").strip()


def _items(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, (list, tuple, set)):
        return ()
    result: list[str] = []
    for item in value:
        text = _text(item)
        if text and text not in result:
            result.append(text)
    return tuple(result)


@dataclass(frozen=True)
class TalentDefinition:
    """One selectable role talent.

    ``behavior_modifiers`` are bounded additive deltas.  They affect matching
    and prompt compilation, but never override the permission system.
    """

    id: str
    name: str
    description: str = ""
    category: str = "general"
    icon: str = "common/status/none"
    prompt: str = ""
    behavior_modifiers: Mapping[str, float] = field(default_factory=dict)
    routing_tags: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    translations: dict[str, dict[str, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _text(self.id))
        object.__setattr__(self, "name", _text(self.name) or self.id)
        object.__setattr__(self, "description", _text(self.description))
        object.__setattr__(self, "category", _text(self.category) or "general")
        object.__setattr__(self, "icon", _text(self.icon) or "common/status/none")
        object.__setattr__(self, "prompt", _text(self.prompt))
        modifiers: dict[str, float] = {}
        if isinstance(self.behavior_modifiers, Mapping):
            for key, value in self.behavior_modifiers.items():
                try:
                    modifiers[_text(key)] = max(-1.0, min(1.0, float(value)))
                except (TypeError, ValueError):
                    continue
        object.__setattr__(self, "behavior_modifiers", modifiers)
        object.__setattr__(self, "routing_tags", _items(self.routing_tags))
        object.__setattr__(self, "requires", _items(self.requires))
        object.__setattr__(self, "conflicts", _items(self.conflicts))
        object.__setattr__(self, "translations", normalize_translations(self.translations))

    def localized(self, field: str, locale: object | None = None) -> str:
        target = normalize_locale(active_locale() if locale is None else locale)
        text = localized_text(
            getattr(self, field, ""),
            self.translations,
            field,
            target,
        )
        if (
            target == DEFAULT_LOCALE
            or self.translations.get(target, {}).get(field)
            or self.translations.get(DEFAULT_LOCALE, {}).get(field)
        ):
            return text
        # Code-backed talent labels use the same catalog as the rest of Studio.
        # Explicit language lookups also work during worker prompt compilation.
        from ....i18n.loader import translate_catalog
        from ....i18n.translations.zh_HANS import STUDIO_TCTX

        return translate_catalog(text, target, STUDIO_TCTX)


def _talent(
    identifier: str,
    name: str,
    description: str,
    *,
    category: str,
    icon: str,
    prompt: str,
    modifiers: Mapping[str, float] = (),
    tags: Iterable[str] = (),
) -> TalentDefinition:
    return TalentDefinition(
        id=identifier,
        name=name,
        description=description,
        category=category,
        icon=icon,
        prompt=prompt,
        behavior_modifiers=dict(modifiers),
        routing_tags=tuple(tags),
    )


BUILTIN_TALENTS: tuple[TalentDefinition, ...] = (
    _talent(
        "reference-first",
        "Reference First",
        "Establish and check the visual target before production.",
        category="creative",
        icon="commands/create_reference_board",
        prompt="Treat approved references as the source of truth and compare each major result against them.",
        modifiers={"planning": 0.08, "verification": 0.08},
        tags=("reference-analysis",),
    ),
    _talent(
        "tripo-first",
        "Tripo First",
        "Prefer the configured 3D generation service over primitive modeling.",
        category="production",
        icon="commands/generate_scene_assets",
        prompt="Prefer the configured 3D generation service for asset creation; use primitive modeling only when it is clearly necessary.",
        modifiers={"creativity": 0.04, "risk_tolerance": -0.04},
        tags=("3d-generation", "asset-generation"),
    ),
    _talent(
        "reversible-edits",
        "Reversible Edits",
        "Preserve the user's source and prefer non-destructive changes.",
        category="safety",
        icon="commands/clean_scene",
        prompt="Preserve source data, use non-destructive operations, and ask before destructive changes.",
        modifiers={"risk_tolerance": -0.12, "verification": 0.08},
        tags=("reversibility", "non-destructive"),
    ),
    _talent(
        "evidence-first",
        "Evidence First",
        "Use observable scene or artifact evidence before making a claim.",
        category="quality",
        icon="commands/health_check",
        prompt="Base decisions and completion claims on observable evidence from the scene or produced artifacts.",
        modifiers={"planning": 0.04, "verification": 0.12},
        tags=("review", "evidence"),
    ),
    _talent(
        "preview-before-final",
        "Preview Before Final",
        "Use a cheap preview and inspect it before expensive final output.",
        category="quality",
        icon="commands/render_review",
        prompt="Produce a preview and inspect it before starting an expensive final render or export.",
        modifiers={"planning": 0.05, "risk_tolerance": -0.05},
        tags=("preview", "render"),
    ),
    _talent(
        "global-before-local",
        "Global Before Local",
        "Solve composition, scale, and route structure before detail work.",
        category="planning",
        icon="commands/blockout_environment",
        prompt="Resolve global composition, scale, and connectivity before refining local details.",
        modifiers={"planning": 0.10, "creativity": 0.03},
        tags=("worldbuilding", "scene-assembly"),
    ),
    _talent(
        "checkpointed-progress",
        "Checkpointed Progress",
        "Keep meaningful intermediate results that can be reviewed or resumed.",
        category="workflow",
        icon="commands/plan_stages",
        prompt="Create a clear checkpoint after each meaningful stage so the work can be reviewed or resumed.",
        modifiers={"planning": 0.08, "communication": 0.05},
        tags=("checkpoint", "workflow"),
    ),
    _talent(
        "acceptance-checks",
        "Acceptance Checks",
        "Translate the goal into explicit checks before execution.",
        category="quality",
        icon="commands/write_acceptance",
        prompt="Turn the user's goal into explicit acceptance checks and verify them before reporting completion.",
        modifiers={"planning": 0.08, "verification": 0.10},
        tags=("acceptance", "review"),
    ),
    _talent(
        "one-variable-iteration",
        "One-Variable Iteration",
        "Change one major lookdev variable at a time for readable feedback.",
        category="creative",
        icon="commands/compare_lookdev",
        prompt="When iterating on look development, change one major variable at a time and compare the result.",
        modifiers={"verification": 0.06, "creativity": 0.05},
        tags=("lookdev", "iteration"),
    ),
    _talent(
        "scope-control",
        "Scope Control",
        "Protect the requested deliverable from unapproved expansion.",
        category="workflow",
        icon="commands/define_goal",
        prompt="Keep work inside the agreed deliverable and call out scope expansion before doing it.",
        modifiers={"risk_tolerance": -0.05, "communication": 0.06},
        tags=("planning", "scope"),
    ),
    _talent(
        "independent-review",
        "Independent Review",
        "Review the result against the goal with a separate quality pass.",
        category="quality",
        icon="commands/blocker_scan",
        prompt="Perform a separate quality pass and report blockers independently from the creation step.",
        modifiers={"verification": 0.14, "communication": 0.04},
        tags=("review", "independent-review"),
    ),
)


_BUILTIN_BY_ID = {item.id: item for item in BUILTIN_TALENTS}


# Lightweight role habits retain their own descriptions without changing
# their prompt behavior or adding profile modifiers.
_ROLE_TALENT_DESCRIPTIONS = {
    "block-on-missing-output": "Pause acceptance when required outputs or evidence are missing.",
    "blocking-to-polish": "Advance animation through blocking, curve adjustment, and polish.",
    "blockout-first": "Block out placement, scale, and camera framing before refining any element.",
    "camera-matching": "Match the target camera before adjusting scene scale and composition.",
    "checkpoint-after-stage": "Keep a reviewable, resumable checkpoint after each meaningful stage.",
    "control-first": "Prefer clear, recoverable controls for posing and animation.",
    "deformation-aware": "Check and preserve deformation quality throughout production.",
    "deterministic-scatter": "Scatter assets using repeatable rules and seeds.",
    "explicit-export-contract": "Define the target format, scope, and delivery constraints before export.",
    "manufacturing-logic": "Make structure, assembly, and details follow real manufacturing logic.",
    "measure-before-optimize": "Measure observable data before applying evidence-based optimizations.",
    "modifier-preservation": "Keep editable modifiers and source parts; avoid applying them without justification.",
    "neutral-light-diagnosis": "Separate geometry, material, and lighting problems under neutral light.",
    "neutral-light-review": "Review forms, normals, topology, and details under neutral light.",
    "non-destructive-replica": "Isolate the replica scene and preserve source assets and editable relationships.",
    "non-destructive-sculpt": "Keep the source mesh and recoverable levels; prefer non-destructive sculpting.",
    "non-destructive-staging": "Prepare the scene in layers without overwriting source data.",
    "one-asset-per-reference": "Create a focused, traceable asset for each visible reference.",
    "playblast-review": "Review animation deliverables through viewport playback and targeted previews.",
    "post-export-verification": "Verify the exported artifact's integrity and delivery requirements.",
    "primary-forms-first": "Resolve purpose, scale, silhouette, and primary volumes before adding details.",
    "region-refinement": "Refine important or camera-visible regions after the global structure is stable.",
    "reference-comparison": "Continuously compare production results with the target reference.",
    "render-feedback": "Use matching low-cost render feedback to guide further changes.",
    "rest-pose-protection": "Protect the rig's rest pose and editable animation data.",
    "selective-refinement": "Refine only the elements the reference makes important; leave the rest blocked out.",
    "silhouette-first": "Resolve silhouette and proportions before surface and local details.",
    "source-preservation": "Preserve editable source data during optimization and delivery.",
    "terrain-aware-placement": "Place assets using slope, height, spacing, and visibility rules.",
}


def _fallback_talent(identifier: str) -> TalentDefinition:
    words = _text(identifier).replace("_", "-").split("-")
    label = " ".join(word.capitalize() for word in words if word) or "Talent"
    return TalentDefinition(
        id=identifier,
        name=label,
        description=_ROLE_TALENT_DESCRIPTIONS.get(identifier, "Role-specific working habit."),
        prompt=f"Apply the role habit '{label}' consistently when it is relevant.",
    )


def talent_by_id(identifier: object) -> TalentDefinition | None:
    key = _text(identifier)
    if not key:
        return None
    return _BUILTIN_BY_ID.get(key) or _fallback_talent(key)


def role_talent_ids(role: object, state: object | None = None) -> tuple[str, ...]:
    """Resolve state selection, falling back to the role's default talents."""

    selected = getattr(state, "selected_talent_ids", None) if state is not None else None
    if selected is None:
        selected = getattr(role, "talent_ids", ()) or getattr(role, "behavior_modules", ())
    result: list[str] = []
    for item in _items(selected):
        if item not in result:
            result.append(item)
    return tuple(result)


def role_talents(role: object, state: object | None = None) -> tuple[TalentDefinition, ...]:
    return tuple(
        talent
        for identifier in role_talent_ids(role, state)
        for talent in (talent_by_id(identifier),)
        if talent is not None
    )


def effective_behavior(
    role: object,
    state: object | None = None,
) -> BehaviorPolicy:
    """Merge role defaults, state overrides, and selected talent modifiers."""

    behavior = getattr(role, "behavior", BehaviorPolicy())
    overrides = getattr(state, "behavior_overrides", {}) if state is not None else {}
    values: dict[str, Any] = {
        key: getattr(behavior, key)
        for key in (
            "initiative",
            "planning",
            "creativity",
            "risk_tolerance",
            "verification",
            "communication",
        )
    }
    if isinstance(overrides, Mapping):
        for key, value in overrides.items():
            if key in values:
                try:
                    values[key] = max(0.0, min(1.0, float(value)))
                except (TypeError, ValueError):
                    continue
    for talent in role_talents(role, state):
        for key, delta in talent.behavior_modifiers.items():
            if key in values:
                values[key] = max(0.0, min(1.0, values[key] + float(delta)))
    return replace(behavior, **values)


def talent_prompt_lines(role: object, state: object | None = None) -> tuple[str, ...]:
    lines: list[str] = []
    for talent in role_talents(role, state):
        if talent.prompt:
            lines.append(f"- {talent.localized('name')}: {talent.prompt}")
    return tuple(lines)


__all__ = [
    "BUILTIN_TALENTS",
    "TalentDefinition",
    "effective_behavior",
    "role_talent_ids",
    "role_talents",
    "talent_by_id",
    "talent_prompt_lines",
]
