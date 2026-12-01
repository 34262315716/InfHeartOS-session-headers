"""Discovery and state access for the role-centered content model."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .models import (
    Command,
    CommandSet,
    RoleDefinition,
    RoleState,
    TeamDefinition,
    WorkflowPlan,
)
from .parser import parse_content_file
from .store import RoleStateStore


@dataclass(frozen=True)
class RoleDiagnostic:
    level: str
    message: str
    path: str = ""


class RoleRegistry:
    """Scan bundled and user role/workflow definitions with user overrides."""

    def __init__(
        self,
        data_dir: Path,
        *,
        package_root: Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir).expanduser()
        package = Path(package_root) if package_root else Path(__file__).resolve().parent.parent
        self.bundled_roles_root = package / "bundled_roles"
        self.bundled_workflows_root = package / "bundled_workflows"
        self.bundled_command_sets_root = package / "bundled_command_sets"
        self.bundled_teams_root = package / "bundled_teams"
        self.user_roles_root = self.data_dir / "roles"
        self.user_workflows_root = self.data_dir / "workflows"
        self.user_command_sets_root = self.data_dir / "command_sets"
        self.user_teams_root = self.data_dir / "teams"
        self.state_store = RoleStateStore(self.data_dir)
        self._lock = threading.RLock()
        self._roles: tuple[RoleDefinition, ...] = ()
        self._workflows: tuple[WorkflowPlan, ...] = ()
        self._command_sets: tuple[CommandSet, ...] = ()
        self._teams: tuple[TeamDefinition, ...] = ()
        self._diagnostics: tuple[RoleDiagnostic, ...] = ()
        self.reload()

    @staticmethod
    def _files(root: Path) -> list[Path]:
        if not root.is_dir():
            return []
        try:
            return sorted(
                (path for path in root.iterdir() if path.is_file() and path.suffix.lower() == ".json"),
                key=lambda path: path.name.lower(),
            )
        except OSError:
            return []

    def _scan_roles(self, root: Path, diagnostics: list[RoleDiagnostic]) -> dict[str, RoleDefinition]:
        found: dict[str, RoleDefinition] = {}
        for path in self._files(root):
            try:
                content = parse_content_file(path)
                if not isinstance(content, RoleDefinition):
                    raise ValueError("expected a role definition")
                if content.id in found:
                    diagnostics.append(RoleDiagnostic("warning", f"duplicate role id ignored: {content.id}", str(path)))
                    continue
                found[content.id] = content
            except (OSError, ValueError) as exc:
                diagnostics.append(RoleDiagnostic("error", str(exc), str(path)))
        return found

    def _scan_workflows(self, root: Path, diagnostics: list[RoleDiagnostic]) -> dict[str, WorkflowPlan]:
        found: dict[str, WorkflowPlan] = {}
        for path in self._files(root):
            try:
                content = parse_content_file(path)
                if not isinstance(content, WorkflowPlan):
                    raise ValueError("expected a workflow definition")
                if content.id in found:
                    diagnostics.append(RoleDiagnostic("warning", f"duplicate workflow id ignored: {content.id}", str(path)))
                    continue
                found[content.id] = content
            except (OSError, ValueError) as exc:
                diagnostics.append(RoleDiagnostic("error", str(exc), str(path)))
        return found

    def _scan_command_sets(self, root: Path, diagnostics: list[RoleDiagnostic]) -> dict[str, CommandSet]:
        found: dict[str, CommandSet] = {}
        for path in self._files(root):
            try:
                content = parse_content_file(path)
                if not isinstance(content, CommandSet):
                    raise ValueError("expected a command set")
                if content.id in found:
                    diagnostics.append(RoleDiagnostic("warning", f"duplicate command set id ignored: {content.id}", str(path)))
                    continue
                found[content.id] = content
            except (OSError, ValueError) as exc:
                diagnostics.append(RoleDiagnostic("error", str(exc), str(path)))
        return found

    def _scan_teams(
        self,
        root: Path,
        diagnostics: list[RoleDiagnostic],
    ) -> dict[str, TeamDefinition]:
        found: dict[str, TeamDefinition] = {}
        for path in self._files(root):
            try:
                content = parse_content_file(path)
                if not isinstance(content, TeamDefinition):
                    raise ValueError("expected a team definition")
                if content.id in found:
                    diagnostics.append(
                        RoleDiagnostic(
                            "warning",
                            f"duplicate team id ignored: {content.id}",
                            str(path),
                        )
                    )
                    continue
                found[content.id] = content
            except (OSError, ValueError) as exc:
                diagnostics.append(RoleDiagnostic("error", str(exc), str(path)))
        return found

    def reload(self) -> None:
        self.user_roles_root.mkdir(parents=True, exist_ok=True)
        self.user_workflows_root.mkdir(parents=True, exist_ok=True)
        self.user_command_sets_root.mkdir(parents=True, exist_ok=True)
        self.user_teams_root.mkdir(parents=True, exist_ok=True)
        diagnostics: list[RoleDiagnostic] = []
        bundled_roles = self._scan_roles(self.bundled_roles_root, diagnostics)
        user_roles = self._scan_roles(self.user_roles_root, diagnostics)
        bundled_workflows = self._scan_workflows(self.bundled_workflows_root, diagnostics)
        user_workflows = self._scan_workflows(self.user_workflows_root, diagnostics)
        bundled_command_sets = self._scan_command_sets(self.bundled_command_sets_root, diagnostics)
        user_command_sets = self._scan_command_sets(self.user_command_sets_root, diagnostics)
        bundled_teams = self._scan_teams(self.bundled_teams_root, diagnostics)
        user_teams = self._scan_teams(self.user_teams_root, diagnostics)
        bundled_roles.update(user_roles)
        bundled_workflows.update(user_workflows)
        bundled_command_sets.update(user_command_sets)
        bundled_teams.update(user_teams)
        self._validate_references(
            tuple(bundled_roles.values()),
            tuple(bundled_workflows.values()),
            tuple(bundled_command_sets.values()),
            tuple(bundled_teams.values()),
            diagnostics,
        )
        with self._lock:
            self._roles = tuple(sorted(bundled_roles.values(), key=lambda item: item.id))
            self._workflows = tuple(sorted(bundled_workflows.values(), key=lambda item: item.id))
            self._command_sets = tuple(sorted(bundled_command_sets.values(), key=lambda item: item.id))
            self._teams = tuple(sorted(bundled_teams.values(), key=lambda item: item.id))
            self._diagnostics = tuple(diagnostics)

    @staticmethod
    def _validate_references(
        roles: tuple[RoleDefinition, ...],
        workflows: tuple[WorkflowPlan, ...],
        command_sets: tuple[CommandSet, ...],
        teams: tuple[TeamDefinition, ...],
        diagnostics: list[RoleDiagnostic],
    ) -> None:
        role_ids = {role.id for role in roles}
        command_ids = {
            command_set.qualified_id(command)
            for command_set in command_sets
            for command in command_set.commands
        }
        command_set_ids = {command_set.id for command_set in command_sets}
        team_ids = {team.id for team in teams}
        for role in roles:
            missing_sets = sorted(set(role.command_sets) - command_set_ids)
            missing_commands = sorted(
                slot for slot in role.command_slots if slot and slot not in command_ids
            )
            if missing_sets:
                diagnostics.append(
                    RoleDiagnostic(
                        "error",
                        f"role '{role.id}' references missing command sets: "
                        + ", ".join(missing_sets),
                    )
                )
            if missing_commands:
                diagnostics.append(
                    RoleDiagnostic(
                        "error",
                        f"role '{role.id}' references missing commands: "
                        + ", ".join(missing_commands),
                    )
                )
        for team in teams:
            missing_roles = sorted(
                {member.role_id for member in team.members} - role_ids
            )
            if missing_roles:
                diagnostics.append(
                    RoleDiagnostic(
                        "error",
                        f"team '{team.id}' references missing roles: "
                        + ", ".join(missing_roles),
                    )
                )
        for workflow in workflows:
            if workflow.default_team_id and workflow.default_team_id not in team_ids:
                diagnostics.append(
                    RoleDiagnostic(
                        "error",
                        f"workflow '{workflow.id}' references missing team: "
                        f"{workflow.default_team_id}",
                    )
                )

    def roles(self) -> list[RoleDefinition]:
        with self._lock:
            return list(self._roles)

    def workflows(self) -> list[WorkflowPlan]:
        with self._lock:
            return list(self._workflows)

    def command_sets(self) -> list[CommandSet]:
        with self._lock:
            return list(self._command_sets)

    def teams(self) -> list[TeamDefinition]:
        with self._lock:
            return list(self._teams)

    def find_role(self, role_id: str) -> RoleDefinition | None:
        identifier = str(role_id or "").strip()
        with self._lock:
            return next((role for role in self._roles if role.id == identifier), None)

    def find_workflow(self, workflow_id: str) -> WorkflowPlan | None:
        identifier = str(workflow_id or "").strip()
        with self._lock:
            return next((workflow for workflow in self._workflows if workflow.id == identifier), None)

    def find_command_set(self, command_set_id: str) -> CommandSet | None:
        identifier = str(command_set_id or "").strip()
        with self._lock:
            return next(
                (item for item in self._command_sets if item.id == identifier),
                None,
            )

    def find_team(self, team_id: str) -> TeamDefinition | None:
        identifier = str(team_id or "").strip()
        with self._lock:
            return next((team for team in self._teams if team.id == identifier), None)

    def find_command(self, qualified_id: str) -> tuple[CommandSet, Command] | None:
        raw = str(qualified_id or "").strip()
        if "/" not in raw:
            return None
        set_id, command_id = raw.split("/", 1)
        with self._lock:
            command_set = next((item for item in self._command_sets if item.id == set_id), None)
        if command_set is None:
            return None
        command = next((item for item in command_set.commands if item.id == command_id), None)
        return (command_set, command) if command is not None else None

    def resolve_command_slots(
        self,
        slots: Iterable[str | None],
    ) -> list[tuple[str, Command | None] | None]:
        resolved: list[tuple[str, Command | None] | None] = []
        for slot in slots:
            if not slot:
                resolved.append(None)
                continue
            found = self.find_command(str(slot))
            resolved.append((str(slot), found[1]) if found is not None else (str(slot), None))
        return resolved

    def diagnostics(self) -> list[RoleDiagnostic]:
        with self._lock:
            return list(self._diagnostics)

    def role_states(self, role_id: str = "") -> list[RoleState]:
        return self.state_store.list_role_states(role_id)

    def ensure_role_state(self, role_id: str, display_name: str = "") -> RoleState:
        existing = [state for state in self.role_states(role_id) if not state.preferences.get("temporary_hero")]
        if existing:
            return existing[0]
        if self.find_role(role_id) is None:
            raise ValueError(f"Unknown role: {role_id}")
        state = RoleState.new(role_id, display_name)
        self.state_store.save_role_state(state)
        return state


__all__ = ["RoleDiagnostic", "RoleRegistry"]
