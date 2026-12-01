"""Blend-owned Genesis run navigation, independent of the local session folder."""
from dataclasses import asdict
import json

from ..core.source_locations import normalize_source_locations

MARKER = "infheartos_task_sources"
VERSION = 1


class InvalidTaskSourceIndexError(ValueError):
    """A persisted task-source Text block cannot be trusted or decoded."""


def sync_task_snapshots(tasks, document):
    """Called by the main-thread space service; drawing consumes its snapshot.

    Session transcripts remain owned by Genesis. This small file record keeps
    their run identities, state and source locations navigable after reopening
    the blend even when the original session folder is unavailable.

    Invalid persisted records raise ``InvalidTaskSourceIndexError`` so the
    service layer can fall back to live snapshots without hiding other parser
    failures.
    """
    import bpy
    from .tasks import SpaceTask
    marked = [text for text in bpy.data.texts if text.get(MARKER) and text.library is None]
    if len(marked) > 1:
        raise InvalidTaskSourceIndexError("The saved task source index is invalid")
    text = marked[0] if marked else None
    records = {}
    if text is not None:
        try:
            data = json.loads(text.as_string())
            if (text.get(MARKER) != VERSION or data.get("version") != VERSION
                    or data.get("document_id") != document or not isinstance(data.get("tasks"), list)):
                raise InvalidTaskSourceIndexError
            for item in data["tasks"]:
                origins = tuple(value for value in normalize_source_locations(item.get("source_locations"))
                                if value["document_id"] == document)
                if item.get("kind") != "agent" or not origins:
                    continue
                record = SpaceTask(str(item["key"]), "agent", str(item["title"]), str(item["status"]),
                                   str(item["target_id"]), origins, float(item.get("created_at", 0)),
                                   float(item.get("finished_at", 0)))
                records[record.key] = record
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise InvalidTaskSourceIndexError("The saved task source index is invalid") from error
    for task in tasks:
        if task.kind == "agent":
            records[task.key] = task
    if records:
        data = {"version": VERSION, "document_id": document,
                "tasks": [asdict(record) for record in sorted(records.values(), key=lambda item: item.key)]}
        raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        if text is None:
            text = bpy.data.texts.new(".InfHeartOS.TaskSources")
            text[MARKER] = VERSION
        if text.as_string() != raw:
            text.clear()
            text.write(raw)
        text.use_fake_user = True
    return tuple(sorted((*[task for task in tasks if task.kind != "agent"], *records.values()),
                        key=lambda item: (-item.created_at, item.key)))
