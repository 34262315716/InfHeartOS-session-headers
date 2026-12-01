"""Read-only map task cards and explicit navigation to existing task details."""
from __future__ import annotations

from dataclasses import dataclass

from ..core.source_locations import (mentions_document, normalize_source_locations, normalize_source_runs,
                                     runs_mention_document)


@dataclass(frozen=True)
class SpaceTask:
    key: str
    kind: str
    title: str
    status: str
    target_id: str
    source_locations: tuple
    created_at: float = 0.0
    finished_at: float = 0.0


def task_snapshots(app, *, document=None):
    """Return persisted history plus Genesis tasks belonging to this document."""
    from .store import document_id
    doc = document or document_id(create=False)
    if not doc:
        return ()
    result = []
    history = getattr(getattr(app, "history_panel", None), "_history", None)
    if history is not None:
        for item in history.items:
            if not item.task_id or getattr(item, "is_debug_fixture", False) or not getattr(item, "show_in_panel", True):
                continue
            raw_locations = getattr(item.spec, "source_locations", ())
            if not mentions_document(raw_locations, doc):
                continue
            locations = tuple(value for value in normalize_source_locations(raw_locations)
                              if value["document_id"] == doc)
            if locations:
                result.append(SpaceTask("generation:" + item.task_id, "generation", item.model or "Generation task",
                    item.status, item.task_id, locations, item.created_at, item.finished_at))
    service = getattr(getattr(app, "agent_panel", None), "service", None)
    sessions = service.list_sessions() if service is not None else ()
    if isinstance(sessions, dict):
        sessions = sessions.values()
    for session in sessions or ():
        source_runs = getattr(session, "source_runs", ())
        if not (runs_mention_document(source_runs, doc)
                or mentions_document(getattr(session, "source_locations", ()), doc)):
            continue
        runs = normalize_source_runs(source_runs)
        if runs:
            for index, run in enumerate(runs):
                locations = tuple(value for value in run["source_locations"] if value["document_id"] == doc)
                if locations:
                    status = session.run_status if index == len(runs) - 1 else run["status"]
                    result.append(SpaceTask("agent:" + session.id + ":" + run["id"], "agent",
                        session.display_title or "AGENT", status, session.id, locations,
                        run["created_at"], run["finished_at"]))
            continue
        locations = tuple(value for value in normalize_source_locations(getattr(session, "source_locations", ()))
                          if value["document_id"] == doc)
        if locations:
            result.append(SpaceTask("agent:" + session.id, "agent", session.display_title or "AGENT",
                session.run_status, session.id, locations, float(session.started_at or session.created_at),
                float(session.finished_at or 0)))
    return tuple(sorted(result, key=lambda item: (-item.created_at, item.key)))


def open_task(app, task):
    """Open an existing task without generating, re-running, or changing scenes."""
    from ..panels.types import AIStudioPanelType
    from ...i18n import _T
    if task.kind == "generation":
        panel = app.history_panel
        item = panel._history.find_by_task_id(task.target_id)
        if item is not None:
            app.set_scene_mode(False)
            panel._content_view, panel._active_tab = "history", None
            panel._viewer.selected_indices = {item.index}
            panel._viewer._detail_item = item
            panel._viewer._detail_popup_requested = True
            return True
    elif task.kind == "agent":
        panel = app.agent_panel
        session = panel.service.get_session(task.target_id)
        if session is not None:
            if session.kind == "subagent":
                root = panel.service.get_session(session.root_session_id)
                if root is not None:
                    panel._switch_session(root.id)
                    panel._open_subagent_window(session.id)
                else:
                    return False
            else:
                panel._switch_session(session.id)
            app.select_active_panel(AIStudioPanelType.AI_AGENT)
            return True
    app.push_error_message(_T("The activity target is no longer available"))
    return False
