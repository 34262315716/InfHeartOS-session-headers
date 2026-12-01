"""Metadata-only conversation discovery across Blender files."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .index import history_record, history_visible
from .session import Session

HISTORY_SCOPES = ("all", "current", "file", "unassigned")
HISTORY_TYPES = ("all", "creative", "training", "scoped")


@dataclass(frozen=True)
class HistoryProject:
    """One stable file identity; labels are translated by the presentation layer."""

    id: str
    path: str
    label: str
    count: int
    is_current: bool


def _filename(path: str) -> str:
    # History can be copied between platforms; pathlib on the current platform
    # does not recognize the other platform's path separator.
    return path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _source_name(project_id: str, path: str) -> str:
    if not project_id:
        return "Unassigned file"
    return _filename(path) if path else "Unsaved file"


def source_label(session: Session, current_project_id: str, current_path: str) -> str:
    """Use the live path after Save As without changing historical ownership."""

    owner = str(session.project_id or "")
    path = current_path if owner and owner == current_project_id else str(session.project_path or "")
    return _source_name(owner, path)


def history_type(record: dict) -> str:
    """Classify cached metadata without loading a conversation body."""

    value = record.get("history_kind")
    return value if value in HISTORY_TYPES[1:] else "creative"


def query_sessions(
    sessions: Iterable[Session],
    current_project_id: str,
    *,
    scope: str = "all",
    search: str = "",
    project_id: str = "",
    include_archived: bool = False,
    current_path: str = "",
    conversation_type: str = "all",
) -> list[Session]:
    """Filter index fields without reading bodies, serializing or touching disk.

    ``archived`` is retained for callers of the former history API. New callers
    use a file scope plus ``include_archived`` instead. Search words can span a
    title, its bounded summary and the source file's path in any order.
    """

    if scope not in (*HISTORY_SCOPES, "archived"):
        raise ValueError("Unknown conversation history scope")
    if conversation_type not in HISTORY_TYPES:
        raise ValueError("Unknown conversation history type")
    words = tuple(search.casefold().split())
    result: list[Session] = []
    for session in sessions:
        if session.kind != "chat":
            continue
        if scope == "archived":
            if not session.archived:
                continue
        elif session.archived and not include_archived:
            continue
        owner = str(session.project_id or "")
        if scope == "current" and (not current_project_id or owner != current_project_id):
            continue
        if scope == "file" and (not project_id or owner != project_id):
            continue
        if scope == "unassigned" and owner:
            continue
        record = history_record(session)
        if not record["history_visible"]:
            continue
        if conversation_type != "all" and history_type(record) != conversation_type:
            continue
        if words:
            searchable = " ".join((str(record.get("title") or ""),
                                   str(record.get("full_title") or ""),
                                   str(record.get("summary") or ""),
                                   str(record.get("project_path") or ""),
                                   current_path if owner and owner == current_project_id else "")).casefold()
            if not all(word in searchable for word in words):
                continue
        result.append(session)
    result.sort(key=lambda session: (
        bool(scope == "all" and current_project_id and session.project_id == current_project_id),
        bool(session.pinned), float(session.updated_at or 0),
    ), reverse=True)
    return result


def project_options(
    sessions: Iterable[Session], current_project_id: str, current_path: str,
) -> tuple[HistoryProject, ...]:
    """Count discoverable conversations once per file ID, including archives.

    The newest known path names another file; the live path always names the
    current file, including an unsaved file. An empty ID is its own unassigned
    group even when an old record happens to contain a path.
    """

    counts: dict[str, int] = {}
    paths: dict[str, tuple[float, str]] = {}
    for session in sessions:
        if session.kind != "chat" or not history_visible(session):
            continue
        owner = str(session.project_id or "")
        counts[owner] = counts.get(owner, 0) + 1
        path = str(session.project_path or "")
        updated = float(session.updated_at or 0)
        if path and (owner not in paths or updated >= paths[owner][0]):
            paths[owner] = (updated, path)
    if current_project_id:
        counts.setdefault(current_project_id, 0)
        paths[current_project_id] = (0.0, current_path)
    projects = []
    for owner, count in counts.items():
        path = paths.get(owner, (0.0, ""))[1] if owner else ""
        projects.append(HistoryProject(owner, path, _source_name(owner, path), count,
                                       bool(owner and owner == current_project_id)))
    projects.sort(key=lambda project: (not project.is_current, not bool(project.id),
                                      project.label.casefold(), project.path.casefold(), project.id))
    return tuple(projects)
