"""Bounded JSON provenance shared by persisted assets and task inputs."""
from __future__ import annotations

import copy
import math
from functools import lru_cache
from uuid import UUID


@lru_cache(maxsize=4096)
def _canonical_uuid(value: str) -> str:
    # Periodic task-map refreshes re-normalize the same persisted identities;
    # parsing each UUID once keeps that refresh off the draw-frame budget.
    try:
        return str(UUID(value))
    except ValueError:
        return ""


def _uuid(value):
    return _canonical_uuid(value) if isinstance(value, str) else ""


def normalize_source_locations(values):
    """Discard invalid optional provenance without rejecting an older asset."""
    if not isinstance(values, (list, tuple)):
        return []
    result = []
    for value in values[:256]:
        if not isinstance(value, dict):
            continue
        document_id, scene_id = _uuid(value.get("document_id")), _uuid(value.get("scene_id"))
        if not document_id or not scene_id:
            continue
        selected = value.get("selected", value.get("object_ids", ()))
        selected = list(dict.fromkeys(key for item in selected[:256] if (key := _uuid(item)))) if isinstance(selected, (list, tuple)) else []
        entry = dict(document_id=document_id, scene_id=scene_id,
                     scene_name=str(value.get("scene_name", ""))[:1024],
                     view_layer=str(value.get("view_layer", ""))[:1024],
                     selected=selected, active=_uuid(value.get("active")))
        view = value.get("view")
        if isinstance(view, dict):
            clean = {}
            for key, size in (("rotation", 4), ("location", 3), ("camera_offset", 2)):
                raw = view.get(key)
                if isinstance(raw, (list, tuple)) and len(raw) == size:
                    if all(type(number) in (float, int) and math.isfinite(number) for number in raw):
                        clean[key] = list(raw)
            for key in ("distance", "lens", "camera_zoom"):
                number = view.get(key)
                if type(number) in (float, int) and math.isfinite(number) and (key == "camera_zoom" or number > 0):
                    clean[key] = number
            if view.get("perspective") in {"PERSP", "ORTHO", "CAMERA"}:
                clean["perspective"] = view["perspective"]
            for key in ("lock_rotation", "use_local_camera"):
                if type(view.get(key)) is bool:
                    clean[key] = view[key]
            if camera := _uuid(view.get("camera_id")):
                clean["camera_id"] = camera
            entry["view"] = clean
        for key in ("task_id", "session_id", "job_id", "stage_id"):
            if isinstance(value.get(key), str) and value[key]:
                entry[key] = value[key][:256]
        result.append(entry)
    return result


def mentions_document(values: list[dict] | tuple[dict, ...] | None, document_id: str) -> bool:
    """Whether ``normalize_source_locations(values)`` could keep a location of this document.

    A cheap necessary test: callers filtering by document skip normalizing
    provenance that never names it.
    """
    if not document_id or not isinstance(values, (list, tuple)):
        return False
    return any(isinstance(value, dict) and _uuid(value.get("document_id")) == document_id
               for value in values[:256])


def runs_mention_document(values: list[dict] | tuple[dict, ...] | None, document_id: str) -> bool:
    """Whether any run in ``normalize_source_runs(values)`` could keep this document."""
    if not document_id or not isinstance(values, (list, tuple)):
        return False
    return any(isinstance(value, dict) and mentions_document(value.get("source_locations"), document_id)
               for value in values)


def merge_source_locations(*groups):
    """Keep the first captured view and combine object identities per source."""
    merged = {}
    for group in groups:
        for value in normalize_source_locations(group):
            key = (value["document_id"], value["scene_id"], value["view_layer"],
                   value.get("task_id", ""), value.get("session_id", ""))
            if key not in merged:
                if len(merged) >= 256:
                    continue
                merged[key] = copy.deepcopy(value)
            else:
                item = merged[key]
                item["selected"] = list(dict.fromkeys((*item["selected"], *value["selected"])))[:256]
                item["active"] = item["active"] or value["active"]
    return list(merged.values())


def payload_source_locations(payload):
    if payload is None:
        return []
    children = getattr(payload, "items", ()) or getattr(payload, "group_items", ())
    return merge_source_locations(getattr(payload, "source_locations", ()),
                                  *(payload_source_locations(item) for item in children))


def parameter_source_locations(params):
    groups = []
    for value in (params or {}).values():
        if isinstance(value, dict) and value.get("__asset_list__"):
            values = value.get("items", ())
        elif isinstance(value, (list, tuple)) or hasattr(value, "to_dict_list"):
            values = value
        else:
            continue
        for item in values:
            groups.append(item.get("source_locations", ()) if isinstance(item, dict) else getattr(item, "source_locations", ()))
    return merge_source_locations(*groups)


def result_source_locations(values, task_id):
    return [dict(value, task_id=str(task_id)) for value in normalize_source_locations(values)]


def normalize_source_runs(values):
    """Persist each Genesis run separately from the session's source index."""
    if not isinstance(values, (list, tuple)):
        return []
    result = []
    for value in values:
        if not isinstance(value, dict) or not (identifier := _uuid(value.get("id"))):
            continue
        locations = normalize_source_locations(value.get("source_locations"))
        if not locations:
            continue
        entry = dict(id=identifier, source_locations=locations, status=str(value.get("status", "unknown"))[:64])
        for key in ("created_at", "finished_at"):
            raw = value.get(key)
            entry[key] = float(raw) if type(raw) in (int, float) and math.isfinite(raw) and raw >= 0 else 0.0
        result.append(entry)
    return result
