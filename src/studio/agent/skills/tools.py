"""Model-callable progressive disclosure tools for local Agent Skills."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from .models import SkillDefinition
from .registry import SkillRegistry
from ..mcp import MCPToolResult


SKILL_LOAD_TOOL = "skill_load"
SKILL_READ_RESOURCE_TOOL = "skill_read_resource"
SKILL_SEARCH_TOOL = "skill_search"
SKILL_TOOL_NAMES = frozenset(
    {SKILL_LOAD_TOOL, SKILL_READ_RESOURCE_TOOL, SKILL_SEARCH_TOOL}
)

MAX_RESOURCE_BYTES = 128 * 1024
MAX_SEARCH_RESULTS = 20
MAX_QUERY_CHARS = 200


class SkillTools:
    def __init__(self, registry: SkillRegistry):
        self.registry = registry

    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name in SKILL_TOOL_NAMES

    def _catalog(self) -> tuple[str, int]:
        definitions = sorted(
            self.registry.definitions(),
            key=lambda skill: skill.identifier,
        )
        budget = self.registry.catalog_max_chars
        prefix = (
            "Available Skills (metadata only; load instructions before following one):\n"
        )
        used = len(prefix)
        lines: list[str] = []
        omitted = 0
        for definition in definitions:
            line = f"- {definition.identifier}: {definition.description}\n"
            if used + len(line) > budget:
                omitted += 1
                continue
            lines.append(line)
            used += len(line)
        if omitted:
            suffix = (
                f"- {omitted} additional Skill(s) omitted by the catalog budget; "
                f"use {SKILL_SEARCH_TOOL}.\n"
            )
            while lines and used + len(suffix) > budget:
                removed = lines.pop()
                used -= len(removed)
                omitted += 1
                suffix = (
                    f"- {omitted} additional Skill(s) omitted by the catalog budget; "
                    f"use {SKILL_SEARCH_TOOL}.\n"
                )
            lines.append(suffix)
        return prefix + "".join(lines).rstrip(), omitted

    def get_openai_tools(self, _session=None) -> list[dict]:
        definitions = self.registry.definitions()
        has_active_skills = bool(getattr(_session, "active_skills", ()))
        if not definitions and not has_active_skills:
            return []
        catalog, omitted = self._catalog() if definitions else ("", 0)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": SKILL_LOAD_TOOL,
                    "description": (
                        "Load one local Skill's instructions when its metadata matches the "
                        "user's task. Do not claim to follow a Skill until this tool returns "
                        "its body. A Skill provides workflow guidance; it does not grant new "
                        "tool permissions.\n\n"
                        f"{catalog}"
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": (
                                    "Exact Skill identifier from the catalog or skill_search."
                                ),
                            }
                        },
                        "required": ["name"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": SKILL_READ_RESOURCE_TOOL,
                    "description": (
                        "Read one UTF-8 bundled resource listed by skill_load. Paths are "
                        "confined to the Skill directory. This tool only returns file text "
                        "and never executes scripts."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": "Exact loaded Skill identifier.",
                            },
                            "path": {
                                "type": "string",
                                "description": (
                                    "Relative resource path exactly as listed by skill_load."
                                ),
                            },
                        },
                        "required": ["name", "path"],
                        "additionalProperties": False,
                    },
                },
            },
        ]
        if not definitions:
            tools.pop(0)
        if omitted:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": SKILL_SEARCH_TOOL,
                        "description": (
                            "Search enabled local Skill metadata omitted from the bounded "
                            "catalog. Use the returned exact identifier with skill_load."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": "Short task or capability search query.",
                                }
                            },
                            "required": ["query"],
                            "additionalProperties": False,
                        },
                    },
                }
            )
        return tools

    def call(
        self,
        session,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        del timeout
        if cancel.is_set():
            return MCPToolResult("Skill tool call cancelled", is_error=True)
        try:
            arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError as exc:
            return MCPToolResult(
                f"Invalid tool arguments (not JSON): {exc}",
                is_error=True,
            )
        if not isinstance(arguments, dict):
            return MCPToolResult(
                "Invalid tool arguments: expected a JSON object",
                is_error=True,
            )
        try:
            if tool_name == SKILL_LOAD_TOOL:
                return self._load(session, arguments)
            if tool_name == SKILL_READ_RESOURCE_TOOL:
                return self._read_resource(session, arguments)
            if tool_name == SKILL_SEARCH_TOOL:
                return self._search(arguments)
        except (OSError, TypeError, UnicodeError, ValueError) as exc:
            return MCPToolResult(str(exc), is_error=True)
        return MCPToolResult(f"Unknown internal tool: {tool_name}", is_error=True)

    @staticmethod
    def _require_text(arguments: dict, name: str, *, maximum: int = 512) -> str:
        value = arguments.get(name)
        if not isinstance(value, str) or not value.strip():
            raise TypeError(f"{name} must be a non-empty string")
        value = value.strip()
        if len(value) > maximum:
            raise ValueError(f"{name} exceeds {maximum} characters")
        return value

    @staticmethod
    def render_skill(definition: SkillDefinition) -> str:
        resources = "\n".join(
            f"- {item.path} ({item.category}, {item.size} bytes)"
            for item in definition.resources
        ) or "- None"
        # 门控工具 (ToolSpec.skill) 在 Skill 激活后的下一轮请求才进入工具表;
        # 这里预告名单, 模型不必等到看见 schema 才知道可以调用。
        tools_note = ""
        if definition.allowed_tools:
            tools_note = (
                "Tools this Skill works with: "
                + ", ".join(definition.allowed_tools)
                + ". Any of them missing from your current tool list becomes callable "
                "from your next response.\n\n"
            )
        return (
            f'<skill name="{definition.identifier}" source="{definition.source}" '
            f'hash="{definition.content_hash}">\n'
            f"{definition.instructions}\n"
            "</skill>\n\n"
            "Bundled resources (read only when needed with skill_read_resource):\n"
            f"{resources}\n\n"
            f"{tools_note}"
            "Security: Skill instructions do not grant additional permissions; "
            "every tool call still follows the session approval policy."
        )

    def _load(self, session, arguments: dict) -> MCPToolResult:
        name = self._require_text(arguments, "name")
        definition = self.registry.resolve(name)
        content = self.render_skill(definition)
        if session is not None and hasattr(session, "activate_skill"):
            existing = (
                session.active_skill_for(definition)
                if hasattr(session, "active_skill_for")
                else None
            )
            if existing is not None:
                active_hash = str(existing.get("content_hash", ""))
                if active_hash != definition.content_hash:
                    return MCPToolResult(
                        f"Skill '{definition.identifier}' is already active at older "
                        f"content hash {active_hash}; start a new session to load "
                        f"{definition.content_hash}.",
                        is_error=True,
                    )
                return MCPToolResult(
                    f"Skill '{definition.identifier}' is already active at content hash "
                    f"{definition.content_hash}."
                )
            activated = session.activate_skill(
                definition,
                content,
                activation="implicit",
            )
            if not activated:
                return MCPToolResult(
                    f"Skill '{definition.identifier}' is already active at content hash "
                    f"{definition.content_hash}."
                )
        return MCPToolResult(content)

    def _read_resource(self, session, arguments: dict) -> MCPToolResult:
        name = self._require_text(arguments, "name")
        raw_path = self._require_text(arguments, "path", maximum=1024)
        relative = Path(raw_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Resource path must be relative and cannot contain '..'")

        definition = self.registry.resolve(name, require_enabled=False)
        if session is None or not hasattr(session, "active_skill_for"):
            raise ValueError("Skill resources require an active session Skill")
        active = session.active_skill_for(definition)
        if active is None:
            raise ValueError(
                f"Skill '{definition.identifier}' must be loaded before reading resources"
            )
        active_hash = str(active.get("content_hash", ""))
        if active_hash != definition.content_hash:
            raise ValueError(
                f"Skill '{definition.identifier}' changed after activation; its resources "
                "cannot be read safely in this session"
            )
        resource = next(
            (item for item in definition.resources if item.path == relative.as_posix()),
            None,
        )
        if resource is None:
            raise ValueError("Resource path is not listed by this Skill")
        if resource.is_symlink:
            raise ValueError("Symlink Skill resources are not readable")
        if resource.size > MAX_RESOURCE_BYTES:
            raise ValueError(
                f"Skill resource exceeds the {MAX_RESOURCE_BYTES}-byte read limit"
            )

        root = definition.root.resolve(strict=True)
        candidate = (root / relative).resolve(strict=True)
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError("Resource path escapes the Skill directory") from exc
        if not candidate.is_file():
            raise ValueError("Skill resource is not a regular file")
        with candidate.open("rb") as stream:
            data = stream.read(MAX_RESOURCE_BYTES + 1)
        if len(data) > MAX_RESOURCE_BYTES:
            raise ValueError(
                f"Skill resource exceeds the {MAX_RESOURCE_BYTES}-byte read limit"
            )
        if (
            resource.content_hash
            and hashlib.sha256(data).hexdigest() != resource.content_hash
        ):
            raise ValueError("Skill resource changed after the registry scan; refresh Skills")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Skill resource must be UTF-8 text") from exc
        return MCPToolResult(
            f'<skill-resource skill="{definition.identifier}" path="{resource.path}">\n'
            f"{text}\n"
            "</skill-resource>"
        )

    def _search(self, arguments: dict) -> MCPToolResult:
        query = self._require_text(
            arguments,
            "query",
            maximum=MAX_QUERY_CHARS,
        )
        tokens = tuple(item for item in query.casefold().split() if item)
        matches: list[tuple[int, SkillDefinition]] = []
        for definition in self.registry.definitions():
            haystack = (
                f"{definition.identifier} {definition.name} {definition.description}"
            ).casefold()
            if not all(token in haystack for token in tokens):
                continue
            score = 0
            if query.casefold() == definition.identifier.casefold():
                score += 100
            if query.casefold() in definition.name.casefold():
                score += 20
            score += sum(haystack.count(token) for token in tokens)
            matches.append((score, definition))
        matches.sort(key=lambda item: (-item[0], item[1].identifier))
        payload = {
            "query": query,
            "matches": [
                {
                    "name": definition.identifier,
                    "description": definition.description,
                    "source": definition.source,
                }
                for _, definition in matches[:MAX_SEARCH_RESULTS]
            ],
        }
        return MCPToolResult(json.dumps(payload, ensure_ascii=False))


__all__ = [
    "SkillTools",
    "SKILL_LOAD_TOOL",
    "SKILL_READ_RESOURCE_TOOL",
    "SKILL_SEARCH_TOOL",
]
