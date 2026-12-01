"""Preview and install role-centered Agent content safely.

The authoring boundary is intentionally small: roles, command sets, workflows,
and reusable teams. Every write is preceded by schema and reference validation,
an immutable preview, and an explicit user confirmation in the same chat.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..mcp import MCPToolResult
from ..roles.models import (
    CommandSet,
    RoleDefinition,
    StageRequirement,
    TeamDefinition,
    WorkflowPlan,
)
from ..roles.parser import MAX_FILE_BYTES, parse_content_file, parse_content_payload
from ..roles.talents import role_talents

if TYPE_CHECKING:
    from ..roles import RoleRegistry, RoleSystem
    from ..sessions import Session
    from ..skills import SkillRegistry


PREVIEW_AGENT_CONTENT_TOOL = "preview_agent_content"
INSTALL_AGENT_CONTENT_TOOL = "install_agent_content"
AGENT_CONTENT_TOOL_NAMES = frozenset(
    {PREVIEW_AGENT_CONTENT_TOOL, INSTALL_AGENT_CONTENT_TOOL}
)

_MAX_PREVIEW_ITEMS = 8
_MAX_PREVIEWS = 32
_PREVIEW_TTL_SECONDS = 30 * 60
_KINDS = ("role", "command_set", "workflow", "team")
_CONFLICT_POLICIES = ("create_only", "replace")

AgentContent = RoleDefinition | CommandSet | WorkflowPlan | TeamDefinition


class AgentContentAuthoringError(ValueError):
    """Raised when a preview or installation violates the authoring boundary."""


@dataclass(frozen=True)
class _PreparedItem:
    kind: str
    content: AgentContent
    payload: dict[str, Any]
    target: Path
    collision: str
    target_state: tuple


@dataclass(frozen=True)
class _Preview:
    session_id: str
    created_at: float
    user_message_count: int
    items: tuple[_PreparedItem, ...]


def _canonical_payload(content: AgentContent) -> dict[str, Any]:
    return content.to_dict()


def _payload_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode(
        "utf-8"
    )


def _path_state(path: Path) -> tuple:
    try:
        if path.is_symlink():
            return ("symlink",)
        if not path.exists():
            return ("missing",)
        if not path.is_file():
            return ("not-file",)
        stat = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(64 * 1024):
                digest.update(chunk)
        return ("file", stat.st_size, stat.st_mtime_ns, digest.hexdigest())
    except OSError as exc:
        return ("error", type(exc).__name__, str(exc))


def _stage_matches(role: RoleDefinition, stage: StageRequirement) -> bool:
    talent_tags = tuple(tag for talent in role_talents(role) for tag in talent.routing_tags)
    tags = {value.lower() for value in role.routing_tags + role.stage_tags + talent_tags}
    if any(value.lower() not in tags for value in stage.required_tags):
        return False
    slots = {value.lower() for value in role.team_slots}
    if stage.required_slots and not any(
        value.lower() in slots for value in stage.required_slots
    ):
        return False
    return role.enabled


class AgentContentTools:
    """Validate content first, then install the exact confirmed preview."""

    def __init__(
        self,
        roles: "RoleSystem | RoleRegistry",
        skills: "SkillRegistry | None" = None,
    ) -> None:
        registry = getattr(roles, "registry", roles)
        self._registry: "RoleRegistry" = registry
        self._skills = skills
        self._lock = threading.RLock()
        self._previews: dict[str, _Preview] = {}

    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name in AGENT_CONTENT_TOOL_NAMES

    def get_openai_tools(
        self,
        _session: "Session | None" = None,
    ) -> list[dict[str, Any]]:
        item_schema = {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": list(_KINDS)},
                "payload": {
                    "type": "object",
                    "description": (
                        "Complete schema-1 role, command set, workflow, or team "
                        "JSON object matching kind. User-visible text should keep "
                        "an English base value and provide translations.zh_HANS; "
                        "nested commands and workflow stages use the same shape."
                    ),
                    "additionalProperties": True,
                },
            },
            "required": ["kind", "payload"],
            "additionalProperties": False,
        }
        return [
            {
                "type": "function",
                "function": {
                    "name": PREVIEW_AGENT_CONTENT_TOOL,
                    "description": (
                        "Validate and preview InfHeartOS roles, command "
                        "sets, workflows, and teams without writing files. "
                        "Cross-content references and Agent Skill references are "
                        "checked. Use this before asking the user to install."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "items": {
                                "type": "array",
                                "items": item_schema,
                                "minItems": 1,
                                "maxItems": _MAX_PREVIEW_ITEMS,
                            }
                        },
                        "required": ["items"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": INSTALL_AGENT_CONTENT_TOOL,
                    "description": (
                        "Install the exact previously validated preview into the "
                        "InfHeartOS user content directories. Call only "
                        "after the user explicitly confirms the shown preview."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "preview_id": {"type": "string"},
                            "confirm": {
                                "type": "boolean",
                                "description": (
                                    "Must be true only after explicit user confirmation."
                                ),
                            },
                            "conflict_policy": {
                                "type": "string",
                                "enum": list(_CONFLICT_POLICIES),
                                "default": "create_only",
                            },
                        },
                        "required": ["preview_id", "confirm"],
                        "additionalProperties": False,
                    },
                },
            },
        ]

    def call(
        self,
        session: "Session | None",
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        del timeout
        if tool_name not in AGENT_CONTENT_TOOL_NAMES:
            return MCPToolResult(f"Unknown internal tool: {tool_name}", is_error=True)
        if cancel.is_set():
            return MCPToolResult("Agent content tool call cancelled", is_error=True)
        try:
            arguments = self._parse_arguments(arguments_json)
            session_id = self._session_id(session)
            user_messages = self._user_messages(session)
            if tool_name == PREVIEW_AGENT_CONTENT_TOOL:
                result = self._preview(
                    session_id,
                    len(user_messages),
                    arguments,
                )
            else:
                result = self._install(
                    session_id,
                    user_messages,
                    arguments,
                    cancel,
                )
            return MCPToolResult(json.dumps(result, ensure_ascii=False, indent=2))
        except (OSError, TypeError, ValueError) as exc:
            return MCPToolResult(str(exc), is_error=True)

    @staticmethod
    def _parse_arguments(arguments_json: str) -> dict[str, Any]:
        try:
            arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError as exc:
            raise AgentContentAuthoringError(
                f"Invalid tool arguments (not JSON): {exc}"
            ) from exc
        if not isinstance(arguments, dict):
            raise AgentContentAuthoringError(
                "Invalid tool arguments: expected a JSON object"
            )
        return arguments

    @staticmethod
    def _session_id(session: "Session | None") -> str:
        session_id = str(getattr(session, "id", "")).strip()
        if not session_id:
            raise AgentContentAuthoringError(
                "Agent content authoring requires an active chat session"
            )
        if str(getattr(session, "kind", "chat")) != "chat":
            raise AgentContentAuthoringError(
                "Agent content authoring is available only in a user chat session"
            )
        return session_id

    @staticmethod
    def _user_messages(session: "Session | None") -> list[str]:
        transcript = getattr(session, "transcript", None)
        lock = getattr(transcript, "lock", None)
        messages = getattr(transcript, "messages", None)
        if lock is None or not isinstance(messages, list):
            raise AgentContentAuthoringError(
                "Agent content authoring requires a readable chat transcript"
            )
        with lock:
            return [
                "\n".join(
                    str(getattr(block, "text", ""))
                    for block in getattr(message, "blocks", ())
                    if getattr(block, "kind", "") == "text" or hasattr(block, "text")
                ).strip()
                for message in messages
                if getattr(message, "role", "") == "user"
            ]

    def _preview(
        self,
        session_id: str,
        user_message_count: int,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        if set(arguments) != {"items"}:
            raise AgentContentAuthoringError(
                "preview_agent_content accepts only 'items'"
            )
        raw_items = arguments.get("items")
        if not isinstance(raw_items, list) or not (
            1 <= len(raw_items) <= _MAX_PREVIEW_ITEMS
        ):
            raise AgentContentAuthoringError(
                f"items must contain 1 to {_MAX_PREVIEW_ITEMS} content objects"
            )

        self._registry.reload()
        prepared: list[_PreparedItem] = []
        seen: set[tuple[str, str]] = set()
        for index, raw_item in enumerate(raw_items):
            if not isinstance(raw_item, dict) or set(raw_item) != {"kind", "payload"}:
                raise AgentContentAuthoringError(
                    f"items[{index}] must contain only 'kind' and 'payload'"
                )
            kind = raw_item.get("kind")
            if kind not in _KINDS:
                raise AgentContentAuthoringError(
                    f"items[{index}].kind must be one of: {', '.join(_KINDS)}"
                )
            content = parse_content_payload(raw_item.get("payload"))
            expected = self._expected_type(kind)
            if not isinstance(content, expected):
                raise AgentContentAuthoringError(
                    f"items[{index}].payload does not match kind '{kind}'"
                )
            key = (kind, content.id)
            if key in seen:
                raise AgentContentAuthoringError(
                    f"duplicate preview content: {kind}/{content.id}"
                )
            seen.add(key)
            canonical = _canonical_payload(content)
            if len(_payload_bytes(canonical)) > MAX_FILE_BYTES:
                raise AgentContentAuthoringError(
                    f"{kind}/{content.id} exceeds the "
                    f"{MAX_FILE_BYTES // 1024} KiB limit"
                )
            target, collision = self._target_for(kind, content.id)
            prepared.append(
                _PreparedItem(
                    kind=kind,
                    content=content,
                    payload=canonical,
                    target=target,
                    collision=collision,
                    target_state=_path_state(target),
                )
            )

        self._validate_references(prepared)
        preview_id = uuid.uuid4().hex
        preview = _Preview(
            session_id=session_id,
            created_at=time.monotonic(),
            user_message_count=user_message_count,
            items=tuple(prepared),
        )
        with self._lock:
            self._purge_previews_locked()
            while len(self._previews) >= _MAX_PREVIEWS:
                self._previews.pop(next(iter(self._previews)))
            self._previews[preview_id] = preview

        return {
            "status": "preview_ready",
            "preview_id": preview_id,
            "expires_in_seconds": _PREVIEW_TTL_SECONDS,
            "items": [self._preview_item(item) for item in prepared],
            "next_step": (
                "Show this preview to the user. Install only after an explicit "
                "numbered confirmation."
            ),
        }

    def _install(
        self,
        session_id: str,
        user_messages: list[str],
        arguments: dict[str, Any],
        cancel: threading.Event,
    ) -> dict[str, Any]:
        allowed = {"preview_id", "confirm", "conflict_policy"}
        if not set(arguments).issubset(allowed):
            raise AgentContentAuthoringError(
                "install_agent_content accepts preview_id, confirm, and conflict_policy"
            )
        preview_id = arguments.get("preview_id")
        if not isinstance(preview_id, str) or not preview_id.strip():
            raise AgentContentAuthoringError("preview_id must be a non-empty string")
        if arguments.get("confirm") is not True:
            raise AgentContentAuthoringError(
                "Installation requires confirm=true after explicit user confirmation"
            )
        conflict_policy = arguments.get("conflict_policy", "create_only")
        if conflict_policy not in _CONFLICT_POLICIES:
            raise AgentContentAuthoringError(
                "conflict_policy must be 'create_only' or 'replace'"
            )

        with self._lock:
            self._purge_previews_locked()
            preview = self._previews.get(preview_id.strip())
            if preview is None:
                raise AgentContentAuthoringError(
                    "Preview not found or expired; create and show a new preview"
                )
            if preview.session_id != session_id:
                raise AgentContentAuthoringError(
                    "Preview belongs to a different chat session"
                )
            if len(user_messages) <= preview.user_message_count:
                raise AgentContentAuthoringError(
                    "Installation requires a new user message explicitly confirming "
                    "the displayed preview"
                )
            conflicts = [
                f"{item.kind}/{item.content.id} ({item.collision})"
                for item in preview.items
                if item.collision != "new"
            ]
            if conflicts and conflict_policy != "replace":
                raise AgentContentAuthoringError(
                    "Existing content requires the user's explicit Replace choice: "
                    + ", ".join(conflicts)
                )
            self._validate_confirmation(
                user_messages[preview.user_message_count :],
                replacing=bool(conflicts),
            )

            self._registry.reload()
            if self._skills is not None:
                self._skills.reload()
            for item in preview.items:
                target, collision = self._target_for(item.kind, item.content.id)
                if target != item.target or collision != item.collision:
                    raise AgentContentAuthoringError(
                        "Content state changed after preview; create and show a new preview"
                    )
                if _path_state(target) != item.target_state:
                    raise AgentContentAuthoringError(
                        f"Target changed after preview: {target}"
                    )
                if target.is_symlink():
                    raise AgentContentAuthoringError(
                        f"Refusing to replace a symlink target: {target}"
                    )
            self._validate_references(list(preview.items))
            installed = self._install_transaction(preview.items, cancel)
            self._previews.pop(preview_id.strip(), None)

        return {
            "status": "installed",
            "items": installed,
            "next_step": (
                "The role content registry has been refreshed. The new roles, "
                "command sets, workflows, and teams are ready in the Role Center."
            ),
        }

    @staticmethod
    def _expected_type(kind: str) -> type:
        return {
            "role": RoleDefinition,
            "command_set": CommandSet,
            "workflow": WorkflowPlan,
            "team": TeamDefinition,
        }[kind]

    def _root_for(self, kind: str) -> Path:
        return {
            "role": self._registry.user_roles_root,
            "command_set": self._registry.user_command_sets_root,
            "workflow": self._registry.user_workflows_root,
            "team": self._registry.user_teams_root,
        }[kind]

    def _current_items(self, kind: str) -> list[AgentContent]:
        return {
            "role": self._registry.roles,
            "command_set": self._registry.command_sets,
            "workflow": self._registry.workflows,
            "team": self._registry.teams,
        }[kind]()

    def _target_for(self, kind: str, identifier: str) -> tuple[Path, str]:
        root = self._root_for(kind)
        expected = self._expected_type(kind)
        user_matches: list[Path] = []
        if root.is_dir():
            for path in sorted(root.glob("*.json"), key=lambda item: item.name.lower()):
                try:
                    content = parse_content_file(path)
                except ValueError:
                    continue
                if isinstance(content, expected) and content.id == identifier:
                    user_matches.append(path)
        if len(user_matches) > 1:
            raise AgentContentAuthoringError(
                f"Multiple user files already define {kind}/{identifier}; "
                "resolve the duplicates before replacing it"
            )
        if user_matches:
            return user_matches[0], "replace_user"

        target = root / f"{identifier}.json"
        if target.is_symlink():
            raise AgentContentAuthoringError(
                f"Target path is a symlink and cannot be replaced: {target}"
            )
        if target.exists() and not target.is_file():
            raise AgentContentAuthoringError(
                f"Target path is not a regular file: {target}"
            )
        if target.is_file() and target.stat().st_size > MAX_FILE_BYTES:
            raise AgentContentAuthoringError(
                f"Target file exceeds {MAX_FILE_BYTES // 1024} KiB and cannot be "
                f"replaced automatically: {target}"
            )
        if target.exists() and target.is_file() and not target.is_symlink():
            try:
                target_content = parse_content_file(target)
            except ValueError:
                target_content = None
            if target_content is not None:
                raise AgentContentAuthoringError(
                    f"Target path '{target}' already defines different content "
                    f"'{target_content.id}'; choose another ID or resolve that file first"
                )
        if target.exists() or target.is_symlink():
            return target, "replace_path"
        current = next(
            (item for item in self._current_items(kind) if item.id == identifier),
            None,
        )
        return (target, "override_bundled") if current is not None else (target, "new")

    def _validate_references(self, items: list[_PreparedItem]) -> None:
        projected: dict[str, dict[str, AgentContent]] = {
            kind: {item.id: item for item in self._current_items(kind)}
            for kind in _KINDS
        }
        for item in items:
            projected[item.kind][item.content.id] = item.content

        roles = {
            key: value
            for key, value in projected["role"].items()
            if isinstance(value, RoleDefinition)
        }
        command_sets = {
            key: value
            for key, value in projected["command_set"].items()
            if isinstance(value, CommandSet)
        }
        workflows = {
            key: value
            for key, value in projected["workflow"].items()
            if isinstance(value, WorkflowPlan)
        }
        teams = {
            key: value
            for key, value in projected["team"].items()
            if isinstance(value, TeamDefinition)
        }

        for command_set in command_sets.values():
            for command in command_set.commands:
                if not command.skill_ref:
                    continue
                if self._skills is None:
                    raise AgentContentAuthoringError(
                        "Agent Skill registry is unavailable; cannot validate skill_ref"
                    )
                try:
                    self._skills.resolve(command.skill_ref)
                except ValueError as exc:
                    raise AgentContentAuthoringError(
                        f"Command {command_set.id}/{command.id} references unavailable "
                        f"Agent Skill '{command.skill_ref}': {exc}"
                    ) from exc

        command_ids = {
            command_set.qualified_id(command)
            for command_set in command_sets.values()
            for command in command_set.commands
        }
        for role in roles.values():
            missing_sets = sorted(set(role.command_sets) - set(command_sets))
            missing_commands = sorted(
                slot for slot in role.command_slots if slot and slot not in command_ids
            )
            if missing_sets or missing_commands:
                details: list[str] = []
                if missing_sets:
                    details.append("command sets: " + ", ".join(missing_sets))
                if missing_commands:
                    details.append("commands: " + ", ".join(missing_commands))
                raise AgentContentAuthoringError(
                    f"Role '{role.id}' references unavailable " + "; ".join(details)
                )

        for team in teams.values():
            missing_roles = sorted(
                {member.role_id for member in team.members} - set(roles)
            )
            if missing_roles:
                raise AgentContentAuthoringError(
                    f"Team '{team.id}' references unavailable roles: "
                    + ", ".join(missing_roles)
                )

        for workflow in workflows.values():
            team = teams.get(workflow.default_team_id) if workflow.default_team_id else None
            if workflow.default_team_id and team is None:
                raise AgentContentAuthoringError(
                    f"Workflow '{workflow.id}' references unavailable team: "
                    f"{workflow.default_team_id}"
                )
            allowed_roles = list(roles.values())
            if team is not None:
                allowed_ids = {member.role_id for member in team.members}
                allowed_roles = [role for role in allowed_roles if role.id in allowed_ids]
            missing_stages = [
                stage.id
                for stage in workflow.stages
                if not any(_stage_matches(role, stage) for role in allowed_roles)
            ]
            if missing_stages:
                raise AgentContentAuthoringError(
                    f"Workflow '{workflow.id}' has no matching role for stages: "
                    + ", ".join(missing_stages)
                )

    @staticmethod
    def _validate_confirmation(messages: list[str], *, replacing: bool) -> None:
        text = next(
            (message.strip().casefold() for message in reversed(messages) if message.strip()),
            "",
        )
        compact = text.rstrip(".! ")
        if replacing:
            exact = {"2"}
            phrases = (
                "confirm replace",
                "replace existing",
                "yes, replace",
                "确认替换",
                "同意替换",
                "覆盖现有",
            )
            negations = (
                "do not replace",
                "don't replace",
                "不要替换",
                "不要覆盖",
            )
            instruction = "Reply 2 or explicitly confirm replacing existing content"
        else:
            exact = {"1"}
            phrases = (
                "confirm install",
                "install it",
                "yes, install",
                "确认安装",
                "同意安装",
                "可以安装",
            )
            negations = (
                "do not install",
                "don't install",
                "不要安装",
                "不安装",
            )
            instruction = "Reply 1 or explicitly confirm installing the preview"
        if any(phrase in text for phrase in negations):
            raise AgentContentAuthoringError(instruction)
        if compact not in exact and not any(phrase in text for phrase in phrases):
            raise AgentContentAuthoringError(instruction)

    @staticmethod
    def _preview_item(item: _PreparedItem) -> dict[str, Any]:
        content = item.content
        summary: dict[str, Any] = {}
        if isinstance(content, RoleDefinition):
            summary = {
                "command_sets": list(content.command_sets),
                "talent_ids": list(content.talent_ids),
                "routing_tags": list(content.routing_tags),
                "team_slots": list(content.team_slots),
            }
        elif isinstance(content, CommandSet):
            summary = {
                "command_count": len(content.commands),
                "commands": [command.id for command in content.commands],
            }
        elif isinstance(content, WorkflowPlan):
            summary = {
                "stage_count": len(content.stages),
                "stages": [stage.id for stage in content.stages],
                "default_team_id": content.default_team_id,
            }
        elif isinstance(content, TeamDefinition):
            summary = {
                "coordination_mode": content.coordination_mode,
                "roles": [member.role_id for member in content.members],
            }
        return {
            "kind": item.kind,
            "id": content.id,
            "name": content.name,
            "collision": item.collision,
            "target": str(item.target),
            "summary": summary,
            "payload": item.payload,
        }

    def _install_transaction(
        self,
        items: tuple[_PreparedItem, ...],
        cancel: threading.Event,
    ) -> list[dict[str, str]]:
        staged: list[tuple[_PreparedItem, Path]] = []
        replaced: list[Path] = []
        previous: dict[Path, bytes | None] = {}
        try:
            for item in items:
                if cancel.is_set():
                    raise AgentContentAuthoringError(
                        "Agent content installation cancelled"
                    )
                item.target.parent.mkdir(parents=True, exist_ok=True)
                if item.target.exists() and not item.target.is_file():
                    raise AgentContentAuthoringError(
                        f"Target is not a regular file: {item.target}"
                    )
                temp_path = item.target.with_name(
                    f".{item.target.name}.{uuid.uuid4().hex}.tmp"
                )
                data = _payload_bytes(item.payload)
                with temp_path.open("xb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                staged.append((item, temp_path))
                parsed = parse_content_file(temp_path)
                if not isinstance(parsed, self._expected_type(item.kind)):
                    raise AgentContentAuthoringError(
                        f"Staged content changed type for {item.kind}/{item.content.id}"
                    )

            for item, temp_path in staged:
                if _path_state(item.target) != item.target_state:
                    raise AgentContentAuthoringError(
                        f"Target changed while installing: {item.target}"
                    )
                previous[item.target] = (
                    item.target.read_bytes() if item.target.exists() else None
                )
                os.replace(temp_path, item.target)
                replaced.append(item.target)

            self._registry.reload()
            self._verify_installed(items)
        except Exception:
            for target in reversed(replaced):
                old_data = previous[target]
                if old_data is None:
                    try:
                        target.unlink()
                    except FileNotFoundError:
                        pass
                else:
                    restore = target.with_name(
                        f".{target.name}.{uuid.uuid4().hex}.restore"
                    )
                    restore.write_bytes(old_data)
                    os.replace(restore, target)
            self._registry.reload()
            raise
        finally:
            for _item, temp_path in staged:
                try:
                    temp_path.unlink()
                except FileNotFoundError:
                    pass

        return [
            {"kind": item.kind, "id": item.content.id, "path": str(item.target)}
            for item in items
        ]

    def _verify_installed(self, items: tuple[_PreparedItem, ...]) -> None:
        for item in items:
            parsed = parse_content_file(item.target)
            if not isinstance(parsed, self._expected_type(item.kind)):
                raise AgentContentAuthoringError(
                    f"Installed content has the wrong type: {item.target}"
                )
            if parsed.id != item.content.id:
                raise AgentContentAuthoringError(
                    f"Installed content id changed: {item.target}"
                )
            current = next(
                (
                    entry
                    for entry in self._current_items(item.kind)
                    if entry.id == item.content.id
                ),
                None,
            )
            if current is None:
                raise AgentContentAuthoringError(
                    f"Installed content was not selected by the registry: {item.target}"
                )

    def _purge_previews_locked(self) -> None:
        now = time.monotonic()
        expired = [
            preview_id
            for preview_id, preview in self._previews.items()
            if now - preview.created_at > _PREVIEW_TTL_SECONDS
        ]
        for preview_id in expired:
            self._previews.pop(preview_id, None)


__all__ = [
    "AGENT_CONTENT_TOOL_NAMES",
    "AgentContentAuthoringError",
    "AgentContentTools",
    "INSTALL_AGENT_CONTENT_TOOL",
    "PREVIEW_AGENT_CONTENT_TOOL",
]
