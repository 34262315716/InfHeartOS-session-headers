"""Strict JSON parsing for the new role-centered content model."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from .models import (
    CommandSet,
    RoleDataError,
    RoleDefinition,
    StageRequirement,
    TeamDefinition,
    WorkflowPlan,
)

_ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
MAX_FILE_BYTES = 512 * 1024


def _check_id(value: object, field_name: str) -> str:
    result = str(value or "").strip()
    if not _ID_RE.fullmatch(result):
        raise RoleDataError(f"{field_name} must be a lowercase kebab-case id")
    return result


def parse_role_payload(data: object) -> RoleDefinition:
    if not isinstance(data, Mapping):
        raise RoleDataError("role content must be an object")
    if data.get("kind") not in (None, "role"):
        raise RoleDataError("content kind must be 'role'")
    schema = data.get("schema", 1)
    if schema != 1:
        raise RoleDataError("unsupported role schema")
    payload = dict(data)
    payload["id"] = _check_id(payload.get("id"), "role id")
    return RoleDefinition.from_dict(payload)


def parse_command_set_payload(data: object) -> CommandSet:
    if not isinstance(data, Mapping):
        raise RoleDataError("command set content must be an object")
    if data.get("kind") != "command_set":
        raise RoleDataError("command set content kind must be 'command_set'")
    if data.get("schema", 1) != 1:
        raise RoleDataError("unsupported command set schema")
    payload = dict(data)
    payload["id"] = _check_id(payload.get("id"), "command set id")
    command_set = CommandSet.from_dict(payload)
    seen: set[str] = set()
    for index, command in enumerate(command_set.commands):
        _check_id(command.id, f"commands[{index}].id")
        if command.id in seen:
            raise RoleDataError(f"duplicate command id: {command.id}")
        seen.add(command.id)
        if not command.prompt and not command.skill_ref:
            raise RoleDataError(
                f"commands[{index}] must provide prompt or skill_ref"
            )
    return command_set


def parse_team_payload(data: object) -> TeamDefinition:
    if not isinstance(data, Mapping):
        raise RoleDataError("team content must be an object")
    if data.get("kind") != "team":
        raise RoleDataError("team content kind must be 'team'")
    if data.get("schema", 1) != 1:
        raise RoleDataError("unsupported team schema")
    payload = dict(data)
    payload["id"] = _check_id(payload.get("id"), "team id")
    team = TeamDefinition.from_dict(payload)
    for index, member in enumerate(team.members):
        _check_id(member.role_id, f"members[{index}].role_id")
        for stage_id in member.stage_ids:
            _check_id(stage_id, f"members[{index}].stage_ids")
    return team


def parse_workflow_payload(data: object) -> WorkflowPlan:
    if not isinstance(data, Mapping):
        raise RoleDataError("workflow content must be an object")
    if data.get("kind") != "workflow":
        raise RoleDataError("workflow content kind must be 'workflow'")
    if data.get("schema", 1) != 1:
        raise RoleDataError("unsupported workflow schema")
    identifier = _check_id(data.get("id"), "workflow id")
    raw_stages = data.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        raise RoleDataError("workflow stages must be a non-empty list")
    stages: list[StageRequirement] = []
    seen: set[str] = set()
    for index, raw_stage in enumerate(raw_stages):
        if not isinstance(raw_stage, Mapping):
            raise RoleDataError(f"stages[{index}] must be an object")
        stage = StageRequirement.from_dict(raw_stage)
        if not _ID_RE.fullmatch(stage.id):
            raise RoleDataError(f"stages[{index}].id must be a lowercase kebab-case id")
        if stage.id in seen:
            raise RoleDataError(f"duplicate workflow stage id: {stage.id}")
        seen.add(stage.id)
        stages.append(stage)
    return WorkflowPlan(
        id=identifier,
        name=data.get("name", ""),
        goal=data.get("goal", data.get("intent", "")),
        description=str(data.get("description") or "").strip(),
        default_team_id=str(data.get("default_team_id") or "").strip(),
        stages=tuple(stages),
        translations=data.get("translations", data.get("i18n", {})),
    )


def parse_content_payload(
    data: object,
) -> RoleDefinition | CommandSet | TeamDefinition | WorkflowPlan:
    if not isinstance(data, Mapping):
        raise RoleDataError("content must be an object")
    kind = data.get("kind")
    if kind == "command_set":
        return parse_command_set_payload(data)
    if kind == "workflow":
        return parse_workflow_payload(data)
    if kind == "team":
        return parse_team_payload(data)
    return parse_role_payload(data)


def parse_content_file(
    path: Path,
) -> RoleDefinition | CommandSet | TeamDefinition | WorkflowPlan:
    path = Path(path).expanduser()
    if not path.is_file() or path.is_symlink():
        raise RoleDataError("content path must be a regular file")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise RoleDataError("content file is too large")
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise RoleDataError("content file must be UTF-8") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise RoleDataError(f"unable to read content file: {exc}") from exc
    return parse_content_payload(data)


__all__ = [
    "MAX_FILE_BYTES",
    "parse_content_file",
    "parse_content_payload",
    "parse_command_set_payload",
    "parse_role_payload",
    "parse_team_payload",
    "parse_workflow_payload",
]
