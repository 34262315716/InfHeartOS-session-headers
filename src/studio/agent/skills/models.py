"""Data models shared by the Skill parser, registry, tools, and UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class SkillSource(str, Enum):
    """Trust/source boundary used when presenting and resolving Skills."""

    BUNDLED = "bundled"
    USER = "user"
    SHARED = "shared"
    ADDITIONAL = "additional"


class SkillParseError(ValueError):
    """Raised when a SKILL.md cannot be parsed or safely validated."""


class SkillResolutionError(ValueError):
    """Raised when a requested Skill is unavailable, disabled, or ambiguous."""


@dataclass(frozen=True)
class SkillDiagnostic:
    level: str
    message: str
    code: str = ""


@dataclass(frozen=True)
class SkillResource:
    """A bundled file advertised by a Skill without loading its contents."""

    path: str
    category: str
    size: int
    is_symlink: bool = False
    content_hash: str = ""


@dataclass(frozen=True)
class SkillDefinition:
    """Validated Skill metadata plus its lazily disclosed instructions."""

    name: str
    description: str
    root: Path
    manifest_path: Path
    source: str
    instructions: str
    content_hash: str
    resources: tuple[SkillResource, ...] = ()
    license: str = ""
    compatibility: str = ""
    allowed_tools: tuple[str, ...] = ()
    metadata: dict[str, str] = field(default_factory=dict)
    extra_fields: dict[str, Any] = field(default_factory=dict)
    identifier: str = ""
    enabled: bool = True
    diagnostics: tuple[SkillDiagnostic, ...] = ()

    def __post_init__(self) -> None:
        if not self.identifier:
            object.__setattr__(self, "identifier", self.name)

    @property
    def resource_count(self) -> int:
        return len(self.resources)

    @property
    def valid(self) -> bool:
        return not any(item.level == "error" for item in self.diagnostics)
