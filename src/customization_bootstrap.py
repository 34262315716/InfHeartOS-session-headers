"""Capture plugin-owned upgrade evidence before this run creates any files."""
from __future__ import annotations

from pathlib import Path

_existing_installation: bool | None = None


def prior_installation_evidence(*, log_directory: Path, user_home: Path,
                                legacy_migration: bool = False) -> tuple[str, ...]:
    """Read bounded, plugin-specific markers; never inspect general userprefs.

    A successful old registration log or local Agent config distinguishes an
    unchanged old RNA block from a genuine installation. A completely erased
    profile has no such evidence and necessarily follows the new-user path.
    """
    evidence = []
    if legacy_migration:
        evidence.append("legacy-addon-record")
    if (user_home / ".blender_ai_studio" / "agent" / "agent_config.json").is_file():
        evidence.append("agent-config")
    for marker in ("library_location.json", "assets/library.json"):
        if (log_directory.parent / marker).is_file():
            evidence.append("local-library")
            break
    try:
        for index, path in enumerate(log_directory.glob("blender-*.log*")):
            if index >= 64:
                break
            if not path.is_file():
                continue
            with path.open("rb") as handle:
                handle.seek(0, 2)
                size = handle.tell()
                handle.seek(max(0, size - 65536))
                tail = handle.read(65536)
            if b".src registered" in tail:
                evidence.append("completed-registration-log")
                break
    except OSError:
        # An unreadable diagnostic directory is not evidence of a new user;
        # callers still fall back to explicit saved RNA values.
        pass
    return tuple(evidence)


def capture_existing_installation(*, log_directory: Path, user_home: Path,
                                  legacy_migration: bool = False) -> None:
    global _existing_installation
    # Blender may import and then reload the root while enabling an add-on.
    # Keep the first result; service imports between those calls create files.
    if _existing_installation is not None:
        return
    _existing_installation = bool(prior_installation_evidence(
        log_directory=log_directory, user_home=user_home, legacy_migration=legacy_migration))


def include_legacy_migration(pending: bool) -> None:
    global _existing_installation
    if pending:
        _existing_installation = True


def existing_installation_hint() -> bool | None:
    # False must retain the model's RNA fallback; True also covers empty RNA.
    return True if _existing_installation else None
