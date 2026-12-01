"""Thread-safe discovery, diagnostics, resolution, and enable state for Skills."""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

from .models import (
    SkillDefinition,
    SkillDiagnostic,
    SkillParseError,
    SkillResolutionError,
    SkillSource,
)
from .parser import parse_skill_file


@dataclass(frozen=True)
class _RootSpec:
    path: Path
    source: str
    key: str


@dataclass(frozen=True)
class _RegistryEntry:
    identifier: str
    name: str
    source: str
    source_key: str
    root: Path
    manifest_path: Path
    configured_enabled: bool
    definition: SkillDefinition | None = None
    diagnostics: tuple[SkillDiagnostic, ...] = ()

    @property
    def valid(self) -> bool:
        return self.definition is not None and not any(
            item.level == "error" for item in self.diagnostics
        )


def _stable_path(path: Path | str) -> str:
    return str(Path(path).expanduser().resolve(strict=False))


def _additional_root_key(path: Path) -> str:
    digest = hashlib.sha256(_stable_path(path).encode("utf-8")).hexdigest()[:12]
    return f"additional-{digest}"


class SkillRegistry:
    """Discover local Skills without loading their bodies into LLM context."""

    def __init__(
        self,
        config,
        *,
        bundled_root: Path | None = None,
        home: Path | None = None,
    ):
        self.config = config
        self.bundled_root = Path(bundled_root) if bundled_root else (
            Path(__file__).resolve().parents[1] / "bundled_skills"
        )
        self.home = Path(home) if home else Path.home()
        self._lock = threading.RLock()
        self._entries: tuple[_RegistryEntry, ...] = ()
        self._overall_enabled = True
        self._catalog_max_chars = 8000
        self.reload()

    @property
    def catalog_max_chars(self) -> int:
        with self._lock:
            return self._catalog_max_chars

    @property
    def overall_enabled(self) -> bool:
        with self._lock:
            return self._overall_enabled

    def _root_specs(self, settings: dict) -> tuple[_RootSpec, ...]:
        specs = [
            _RootSpec(self.bundled_root, SkillSource.BUNDLED.value, "bundled"),
            _RootSpec(
                Path(self.config.data_dir) / "skills",
                SkillSource.USER.value,
                "user",
            ),
        ]
        if settings.get("include_shared_agents_root", True):
            specs.append(
                _RootSpec(
                    self.home / ".agents" / "skills",
                    SkillSource.SHARED.value,
                    "shared",
                )
            )
        roots = settings.get("roots", ())
        if isinstance(roots, (list, tuple)):
            for raw_path in roots:
                if not isinstance(raw_path, str) or not raw_path.strip():
                    continue
                path = Path(raw_path).expanduser()
                specs.append(
                    _RootSpec(
                        path,
                        SkillSource.ADDITIONAL.value,
                        _additional_root_key(path),
                    )
                )

        unique: list[_RootSpec] = []
        seen: set[str] = set()
        for spec in specs:
            identity = _stable_path(spec.path)
            if identity in seen:
                continue
            seen.add(identity)
            unique.append(spec)
        return tuple(unique)

    @staticmethod
    def _override_enabled(settings: dict, root: Path) -> bool:
        overrides = settings.get("overrides", {})
        if not isinstance(overrides, dict):
            return True
        entry = overrides.get(_stable_path(root), {})
        if isinstance(entry, bool):
            return entry
        if isinstance(entry, dict) and isinstance(entry.get("enabled"), bool):
            return bool(entry["enabled"])
        return True

    @staticmethod
    def _iter_skill_manifests(root: Path) -> Iterable[Path]:
        if not root.is_dir():
            return ()
        try:
            children = sorted(root.iterdir(), key=lambda item: item.name.lower())
        except OSError:
            return ()
        return tuple(
            child / "SKILL.md"
            for child in children
            if child.is_dir() and (child / "SKILL.md").is_file()
        )

    def _scan(self, settings: dict) -> tuple[_RegistryEntry, ...]:
        entries: list[_RegistryEntry] = []
        user_root = Path(self.config.data_dir) / "skills"
        try:
            user_root.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

        for root_spec in self._root_specs(settings):
            for manifest in self._iter_skill_manifests(root_spec.path):
                configured_enabled = self._override_enabled(settings, manifest.parent)
                try:
                    definition = parse_skill_file(
                        manifest,
                        source=root_spec.source,
                    )
                    entries.append(
                        _RegistryEntry(
                            identifier=definition.name,
                            name=definition.name,
                            source=root_spec.source,
                            source_key=root_spec.key,
                            root=manifest.parent,
                            manifest_path=manifest,
                            configured_enabled=configured_enabled,
                            definition=definition,
                        )
                    )
                except SkillParseError as exc:
                    entries.append(
                        _RegistryEntry(
                            identifier=manifest.parent.name,
                            name=manifest.parent.name,
                            source=root_spec.source,
                            source_key=root_spec.key,
                            root=manifest.parent,
                            manifest_path=manifest,
                            configured_enabled=configured_enabled,
                            diagnostics=(
                                SkillDiagnostic(
                                    level="error",
                                    code="parse_error",
                                    message=str(exc),
                                ),
                            ),
                        )
                    )

        groups: dict[str, list[int]] = {}
        for index, entry in enumerate(entries):
            groups.setdefault(entry.name, []).append(index)
        for name, indexes in groups.items():
            if len(indexes) < 2:
                continue
            for index in indexes:
                entry = entries[index]
                diagnostic = SkillDiagnostic(
                    level="warning",
                    code="name_collision",
                    message=(
                        f"Skill name '{name}' exists in multiple sources; "
                        "use the qualified identifier"
                    ),
                )
                identifier = f"{entry.source_key}/{name}"
                definition = entry.definition
                if definition is not None:
                    definition = replace(
                        definition,
                        identifier=identifier,
                        diagnostics=definition.diagnostics + (diagnostic,),
                    )
                entries[index] = replace(
                    entry,
                    identifier=identifier,
                    definition=definition,
                    diagnostics=entry.diagnostics + (diagnostic,),
                )
        return tuple(entries)

    def reload(self) -> None:
        settings = self.config.skill_settings()
        overall_enabled = settings.get("enabled", True)
        if not isinstance(overall_enabled, bool):
            overall_enabled = True
        raw_budget = settings.get("catalog_max_chars", 8000)
        budget = raw_budget if isinstance(raw_budget, int) else 8000
        budget = max(1000, min(32000, budget))
        entries = self._scan(settings)
        with self._lock:
            self._overall_enabled = overall_enabled
            self._catalog_max_chars = budget
            self._entries = entries

    def definitions(self, *, include_disabled: bool = False) -> list[SkillDefinition]:
        with self._lock:
            overall_enabled = self._overall_enabled
            entries = self._entries
        definitions: list[SkillDefinition] = []
        for entry in entries:
            if entry.definition is None or not entry.valid:
                continue
            enabled = overall_enabled and entry.configured_enabled
            if not include_disabled and not enabled:
                continue
            definitions.append(replace(entry.definition, enabled=enabled))
        return definitions

    def resolve(
        self,
        identifier: str,
        *,
        require_enabled: bool = True,
    ) -> SkillDefinition:
        key = str(identifier).strip()
        with self._lock:
            entries = self._entries
            overall_enabled = self._overall_enabled

        exact = [entry for entry in entries if entry.identifier == key and entry.valid]
        if not exact:
            by_name = [entry for entry in entries if entry.name == key and entry.valid]
            if len(by_name) > 1:
                qualified = ", ".join(entry.identifier for entry in by_name)
                raise SkillResolutionError(
                    f"Skill name '{key}' is ambiguous; use one of: {qualified}"
                )
            exact = by_name
        if not exact:
            raise SkillResolutionError(f"Skill '{key}' was not found")
        entry = exact[0]
        enabled = overall_enabled and entry.configured_enabled
        if require_enabled and not enabled:
            raise SkillResolutionError(f"Skill '{entry.identifier}' is disabled")
        assert entry.definition is not None
        return replace(entry.definition, enabled=enabled)

    def set_enabled(self, path: Path | str, enabled: bool) -> None:
        stable_path = _stable_path(path)
        with self._lock:
            known_paths = {_stable_path(entry.root) for entry in self._entries}
        if stable_path not in known_paths:
            raise SkillResolutionError(f"Skill path is not registered: {stable_path}")
        self.config.set_skill_enabled(stable_path, bool(enabled))
        self.reload()

    def snapshot(self) -> list[dict]:
        with self._lock:
            entries = self._entries
            overall_enabled = self._overall_enabled
        snapshots: list[dict] = []
        for entry in entries:
            definition = entry.definition
            diagnostics = entry.diagnostics
            if definition is not None:
                diagnostics = definition.diagnostics
            snapshots.append(
                {
                    "identifier": entry.identifier,
                    "name": entry.name,
                    "description": definition.description if definition else "",
                    "source": entry.source,
                    "path": str(entry.root),
                    "manifest_path": str(entry.manifest_path),
                    "enabled": overall_enabled and entry.configured_enabled,
                    "configured_enabled": entry.configured_enabled,
                    "valid": entry.valid,
                    "error": "\n".join(
                        item.message for item in diagnostics if item.level == "error"
                    ),
                    "diagnostics": [
                        {
                            "level": item.level,
                            "code": item.code,
                            "message": item.message,
                        }
                        for item in diagnostics
                    ],
                    "resource_count": definition.resource_count if definition else 0,
                    "content_hash": definition.content_hash if definition else "",
                    "allowed_tools": list(definition.allowed_tools) if definition else [],
                    # English, translated by the interface (i18n/translations/skills.py).
                    "display_name": (definition.metadata.get("display_name", "") if definition else "") or entry.name,
                    "short_description": definition.metadata.get("short_description", "") if definition else "",
                }
            )
        return snapshots
