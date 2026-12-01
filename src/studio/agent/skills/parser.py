"""Restricted, dependency-free parser for the Agent Skills SKILL.md format.

Only plain YAML scalars, block scalars, and the ``metadata`` string mapping are
accepted. This intentionally avoids YAML tags, constructors, aliases, and other
features that are unnecessary for Skill discovery.
"""

from __future__ import annotations

import hashlib
import json
import re
from itertools import islice
from pathlib import Path
from typing import Any

from .models import SkillDefinition, SkillParseError, SkillResource


MAX_SKILL_FILE_BYTES = 512 * 1024
MAX_FRONTMATTER_BYTES = 64 * 1024
MAX_NAME_LENGTH = 64
MAX_DESCRIPTION_LENGTH = 1024
MAX_COMPATIBILITY_LENGTH = 500
MAX_METADATA_ENTRIES = 64
MAX_METADATA_VALUE_LENGTH = 2048
MAX_RESOURCE_ENTRIES = 500
MAX_RESOURCE_SCAN_ENTRIES = 2000
MAX_HASHED_RESOURCE_BYTES = 128 * 1024

_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_RESOURCE_DIRS = ("scripts", "references", "assets")


def _parse_quoted_scalar(value: str, *, line_number: int) -> str:
    if value.startswith('"'):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError) as exc:
            raise SkillParseError(
                f"Invalid double-quoted scalar on frontmatter line {line_number}"
            ) from exc
        if not isinstance(parsed, str):
            raise SkillParseError(
                f"Expected a string on frontmatter line {line_number}"
            )
        return parsed

    if len(value) < 2 or not value.endswith("'"):
        raise SkillParseError(
            f"Invalid single-quoted scalar on frontmatter line {line_number}"
        )
    return value[1:-1].replace("''", "'")


def _strip_plain_comment(value: str) -> str:
    for index, character in enumerate(value):
        if character == "#" and (index == 0 or value[index - 1].isspace()):
            return value[:index].rstrip()
    return value.rstrip()


def _parse_scalar(value: str, *, line_number: int) -> Any:
    value = value.strip()
    if not value:
        return ""
    if value[0] in "'\"":
        return _parse_quoted_scalar(value, line_number=line_number)

    value = _strip_plain_comment(value)
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "~"}:
        return None
    if value.startswith(("[", "{", "!", "&", "*")):
        raise SkillParseError(
            f"Unsupported YAML value on frontmatter line {line_number}"
        )
    return value


def _consume_block_scalar(
    lines: list[str],
    start: int,
    style: str,
) -> tuple[str, int]:
    block: list[str] = []
    index = start
    minimum_indent: int | None = None
    while index < len(lines):
        line = lines[index]
        if line and not line[0].isspace():
            break
        if not line.strip():
            block.append("")
            index += 1
            continue
        indent = len(line) - len(line.lstrip(" "))
        if "\t" in line[:indent] or indent == 0:
            raise SkillParseError(
                f"Invalid block indentation on frontmatter line {index + 1}"
            )
        minimum_indent = indent if minimum_indent is None else min(minimum_indent, indent)
        block.append(line)
        index += 1

    if minimum_indent is None:
        return "", index
    normalized = [
        item[minimum_indent:] if item else ""
        for item in block
    ]
    if style == ">":
        paragraphs: list[str] = []
        current: list[str] = []
        for item in normalized:
            if item:
                current.append(item)
            else:
                if current:
                    paragraphs.append(" ".join(current))
                    current = []
        if current:
            paragraphs.append(" ".join(current))
        return "\n\n".join(paragraphs), index
    return "\n".join(normalized).rstrip("\n"), index


def _parse_frontmatter(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    result: dict[str, Any] = {}
    index = 0
    while index < len(lines):
        raw_line = lines[index]
        line_number = index + 1
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            index += 1
            continue
        if raw_line[0].isspace():
            raise SkillParseError(
                f"Unexpected indentation on frontmatter line {line_number}"
            )
        if ":" not in raw_line:
            raise SkillParseError(
                f"Expected 'key: value' on frontmatter line {line_number}"
            )
        key, raw_value = raw_line.split(":", 1)
        key = key.strip()
        if not _KEY_RE.fullmatch(key):
            raise SkillParseError(
                f"Invalid key '{key}' on frontmatter line {line_number}"
            )
        if key in result:
            raise SkillParseError(f"Duplicate frontmatter key: {key}")

        value = raw_value.strip()
        if value in {"|", ">"}:
            parsed, index = _consume_block_scalar(lines, index + 1, value)
            result[key] = parsed
            continue
        if key == "metadata" and not value:
            metadata: dict[str, str] = {}
            index += 1
            while index < len(lines):
                nested = lines[index]
                nested_number = index + 1
                if not nested.strip():
                    index += 1
                    continue
                if not nested[0].isspace():
                    break
                if "\t" in nested[: len(nested) - len(nested.lstrip())]:
                    raise SkillParseError(
                        f"Tabs are not allowed on frontmatter line {nested_number}"
                    )
                stripped = nested.strip()
                if stripped.startswith("#"):
                    index += 1
                    continue
                if ":" not in stripped:
                    raise SkillParseError(
                        f"Expected metadata 'key: value' on line {nested_number}"
                    )
                nested_key, nested_value = stripped.split(":", 1)
                nested_key = nested_key.strip()
                if not _KEY_RE.fullmatch(nested_key):
                    raise SkillParseError(
                        f"Invalid metadata key '{nested_key}' on line {nested_number}"
                    )
                if nested_key in metadata:
                    raise SkillParseError(f"Duplicate metadata key: {nested_key}")
                scalar = _parse_scalar(nested_value, line_number=nested_number)
                if not isinstance(scalar, str):
                    raise SkillParseError(
                        f"Metadata value '{nested_key}' must be a string"
                    )
                metadata[nested_key] = scalar
                index += 1
            result[key] = metadata
            continue

        result[key] = _parse_scalar(value, line_number=line_number)
        index += 1
    return result


def _split_manifest(text: str) -> tuple[str, str]:
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise SkillParseError("SKILL.md must start with a YAML frontmatter delimiter")
    closing_index = next(
        (index for index, line in enumerate(lines[1:], start=1) if line.strip() == "---"),
        -1,
    )
    if closing_index < 0:
        raise SkillParseError("SKILL.md is missing the closing frontmatter delimiter")
    frontmatter = "".join(lines[1:closing_index])
    if len(frontmatter.encode("utf-8")) > MAX_FRONTMATTER_BYTES:
        raise SkillParseError("SKILL.md frontmatter exceeds the size limit")
    instructions = "".join(lines[closing_index + 1 :]).strip()
    if not instructions:
        raise SkillParseError("SKILL.md instructions cannot be empty")
    return frontmatter, instructions


def _require_string(
    values: dict[str, Any],
    key: str,
    *,
    maximum: int,
    required: bool = False,
) -> str:
    value = values.get(key, "")
    if not isinstance(value, str):
        raise SkillParseError(f"Frontmatter field '{key}' must be a string")
    value = value.strip()
    if required and not value:
        raise SkillParseError(f"Frontmatter field '{key}' is required")
    if len(value) > maximum:
        raise SkillParseError(
            f"Frontmatter field '{key}' exceeds {maximum} characters"
        )
    return value


def _validate_metadata(value: Any) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise SkillParseError("Frontmatter field 'metadata' must be a string mapping")
    if len(value) > MAX_METADATA_ENTRIES:
        raise SkillParseError("Frontmatter metadata has too many entries")
    result: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise SkillParseError("Frontmatter metadata must contain only strings")
        if len(item) > MAX_METADATA_VALUE_LENGTH:
            raise SkillParseError(f"Metadata value '{key}' exceeds the size limit")
        result[key] = item
    return result


def _parse_allowed_tools(value: Any) -> tuple[str, ...]:
    if value in (None, ""):
        return ()
    if not isinstance(value, str):
        raise SkillParseError("Frontmatter field 'allowed-tools' must be a string")
    return tuple(item for item in value.split() if item)


def _small_file_hash(path: Path, size: int) -> str:
    """Hash resources that skill_read_resource can return without unbounded IO."""

    if size > MAX_HASHED_RESOURCE_BYTES:
        return ""
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_HASHED_RESOURCE_BYTES + 1)
    except OSError as exc:
        raise SkillParseError(f"Unable to read Skill resource: {path}") from exc
    if len(data) > MAX_HASHED_RESOURCE_BYTES:
        raise SkillParseError(f"Skill resource changed while being scanned: {path}")
    if len(data) != size:
        raise SkillParseError(f"Skill resource changed while being scanned: {path}")
    return hashlib.sha256(data).hexdigest()


def _resource_entry(root: Path, item: Path, category: str) -> SkillResource:
    try:
        stat = item.lstat()
    except OSError as exc:
        raise SkillParseError(f"Unable to inspect Skill resource: {item}") from exc
    is_symlink = item.is_symlink()
    return SkillResource(
        path=item.relative_to(root).as_posix(),
        category=category,
        size=stat.st_size,
        is_symlink=is_symlink,
        content_hash=(
            "" if is_symlink else _small_file_hash(item, stat.st_size)
        ),
    )


def _collect_resources(root: Path) -> tuple[SkillResource, ...]:
    resources: list[SkillResource] = []
    scanned = 0
    for category in _RESOURCE_DIRS:
        directory = root / category
        if directory.is_symlink():
            resources.append(_resource_entry(root, directory, category))
            continue
        if not directory.is_dir():
            continue
        pending = [directory]
        while pending:
            current = pending.pop()
            remaining = MAX_RESOURCE_SCAN_ENTRIES - scanned
            if remaining <= 0:
                raise SkillParseError("Skill resource tree exceeds the scan limit")
            try:
                iterator = current.iterdir()
                children = list(islice(iterator, remaining + 1))
            except OSError as exc:
                raise SkillParseError(
                    f"Unable to scan Skill resource directory: {current}"
                ) from exc
            if len(children) > remaining:
                raise SkillParseError("Skill resource tree exceeds the scan limit")
            children.sort(key=lambda path: path.name.casefold())
            scanned += len(children)

            directories: list[Path] = []
            for item in children:
                try:
                    is_symlink = item.is_symlink()
                    is_directory = item.is_dir() if not is_symlink else False
                    is_file = item.is_file() if not is_symlink else False
                except OSError as exc:
                    raise SkillParseError(
                        f"Unable to inspect Skill resource: {item}"
                    ) from exc
                if is_directory:
                    directories.append(item)
                    continue
                if not is_file and not is_symlink:
                    continue
                resources.append(_resource_entry(root, item, category))
                if len(resources) > MAX_RESOURCE_ENTRIES:
                    raise SkillParseError("Skill contains too many bundled resources")
            pending.extend(reversed(directories))
    return tuple(resources)


def _package_hash(raw_manifest: bytes, resources: tuple[SkillResource, ...]) -> str:
    """Hash all model-readable parts of a Skill package deterministically."""

    if not resources:
        # Preserve hashes written by the initial implementation for Skills whose
        # complete package is just SKILL.md.
        return hashlib.sha256(raw_manifest).hexdigest()
    digest = hashlib.sha256()
    digest.update(b"SKILL.md\0")
    digest.update(raw_manifest)
    for resource in resources:
        digest.update(b"\0resource\0")
        digest.update(resource.path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(resource.size).encode("ascii"))
        digest.update(b"\0")
        digest.update(b"1" if resource.is_symlink else b"0")
        digest.update(b"\0")
        digest.update(resource.content_hash.encode("ascii"))
    return digest.hexdigest()


def parse_skill_file(
    manifest_path: Path | str,
    *,
    source: str = "user",
    require_directory_name: bool = True,
) -> SkillDefinition:
    """Read, parse, and validate one SKILL.md without executing any resource."""

    path = Path(manifest_path)
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise SkillParseError(f"Unable to read Skill manifest: {path}") from exc
    if size > MAX_SKILL_FILE_BYTES:
        raise SkillParseError("SKILL.md exceeds the size limit")
    try:
        raw_bytes = path.read_bytes()
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SkillParseError("SKILL.md must be valid UTF-8") from exc
    except OSError as exc:
        raise SkillParseError(f"Unable to read Skill manifest: {path}") from exc

    frontmatter_text, instructions = _split_manifest(text)
    values = _parse_frontmatter(frontmatter_text)
    name = _require_string(
        values,
        "name",
        maximum=MAX_NAME_LENGTH,
        required=True,
    )
    if not _NAME_RE.fullmatch(name):
        raise SkillParseError(
            "Skill name must contain lowercase letters, digits, and single hyphens only"
        )
    if require_directory_name and path.parent.name != name:
        raise SkillParseError(
            f"Skill directory '{path.parent.name}' must match frontmatter name '{name}'"
        )
    description = _require_string(
        values,
        "description",
        maximum=MAX_DESCRIPTION_LENGTH,
        required=True,
    )
    license_name = _require_string(values, "license", maximum=256)
    compatibility = _require_string(
        values,
        "compatibility",
        maximum=MAX_COMPATIBILITY_LENGTH,
    )
    metadata = _validate_metadata(values.get("metadata"))
    allowed_tools = _parse_allowed_tools(values.get("allowed-tools"))
    known_fields = {
        "name",
        "description",
        "license",
        "compatibility",
        "allowed-tools",
        "metadata",
    }
    extra_fields = {
        key: value
        for key, value in values.items()
        if key not in known_fields
    }

    resources = _collect_resources(path.parent)
    return SkillDefinition(
        name=name,
        description=description,
        root=path.parent,
        manifest_path=path,
        source=str(source),
        instructions=instructions,
        content_hash=_package_hash(raw_bytes, resources),
        resources=resources,
        license=license_name,
        compatibility=compatibility,
        allowed_tools=allowed_tools,
        metadata=metadata,
        extra_fields=extra_fields,
    )
