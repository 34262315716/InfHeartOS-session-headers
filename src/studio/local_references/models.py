"""Bounded, JSON-safe local references shared by attachments and drag payloads.

Image coordinates are normalized after EXIF orientation with a top-left origin.
Names are presentation only; source identities and the revision guard retargeting.
Normalization intentionally does not touch paths, Blender data, or the network.
"""

from __future__ import annotations

import math
from typing import TypeAlias


JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]
Point: TypeAlias = tuple[float, float]
Rect: TypeAlias = tuple[float, float, float, float]

_KINDS = frozenset(("point", "region", "surface", "material"))
_SOURCE_KINDS = frozenset(("image", "video", "model"))
_CANDIDATE_KINDS = frozenset(("entity", "part", "appearance", "material"))
_CANDIDATE_RELATIONS = frozenset(("hit", "nearby", "alternative"))
_TEXT_LIMITS = {
    "focus_id": 256,
    "focus_owner": 512,
    "focus_parent_id": 256,
    "crop_path": 4096,
    "projection_reason": 512,
    "label": 160,
    "label_base": 24,
    "selected_candidate_id": 64,
    "source_path": 4096,
    "source_asset_id": 256,
    "parent_attachment_id": 256,
    "source_object": 256,
    "source_object_id": 256,
    "source_mesh_id": 256,
    "source_scene_id": 256,
    "source_file_id": 256,
    "source_revision": 256,
    "mesh_signature": 256,
    "material_name": 256,
    "material_id": 256,
    "image_id": 256,
    "context_path": 4096,
    "preview_path": 4096,
    "evidence_path": 4096,
    "source_snapshot_path": 4096,
}


def _finite(value: JsonValue) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _text(value: JsonValue, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return "".join(character for character in value[:limit] if ord(character) >= 32).strip()


def normalize_local_reference_semantic(data: dict | None) -> dict:
    """Bound suggested names independently of the immutable spatial reference."""
    if not isinstance(data, dict) or not data:
        return {}
    result = {}
    for key, limit in (("label", 24), ("description", 1024), ("model_key", 256)):
        if text := _text(data.get(key), limit):
            result[key] = text
    alternatives = data.get("alternatives")
    if isinstance(alternatives, (list, tuple)):
        names = []
        for value in alternatives[:24]:
            name = _text(value, 24)
            if name and name != result.get("label") and name not in names:
                names.append(name)
            if len(names) == 6:
                break
        if names:
            result["alternatives"] = names
    if result or type(data.get("uncertain")) is bool:
        result["uncertain"] = data["uncertain"] if type(data.get("uncertain")) is bool else True
    candidates = data.get("candidates")
    if isinstance(candidates, (list, tuple)):
        clean, seen = [], set()
        for raw in candidates[:16]:
            candidate = normalize_local_reference_candidate(raw)
            if not candidate or candidate["id"] in seen:
                continue
            seen.add(candidate["id"])
            clean.append(candidate)
            if len(clean) == 8:
                break
        if clean:
            for candidate in clean:
                if candidate.get("parent_id") not in seen or candidate.get("parent_id") == candidate["id"]:
                    candidate.pop("parent_id", None)
            result["candidates"] = clean
            primary = data.get("primary_id")
            if isinstance(primary, str) and primary in seen:
                result["primary_id"] = primary
    return result


def normalize_local_reference_candidate(data: dict | None) -> dict:
    """Copy bounded visual suggestions; their rectangle never implies a mask."""
    if not isinstance(data, dict):
        return {}
    identifier = _text(data.get("id"), 64)
    kind, relation = data.get("kind"), data.get("relation")
    if (not identifier or not isinstance(kind, str) or kind not in _CANDIDATE_KINDS
            or not isinstance(relation, str) or relation not in _CANDIDATE_RELATIONS):
        return {}
    result = dict(id=identifier, kind=kind, relation=relation,
                  label=_text(data.get("label"), 24), description=_text(data.get("description"), 1024),
                  uncertain=data["uncertain"] if type(data.get("uncertain")) is bool else True)
    if parent := _text(data.get("parent_id"), 64):
        result["parent_id"] = parent
    raw_rect = data.get("rect")
    if (isinstance(raw_rect, (list, tuple)) and len(raw_rect) == 4
            and all(_finite(value) and 0 <= value <= 1 for value in raw_rect)
            and raw_rect[0] < raw_rect[2] and raw_rect[1] < raw_rect[3]):
        result["rect"] = [float(value) for value in raw_rect]
    if isinstance(data.get("scope"), str) and data["scope"] in {"sample", "context", "candidate"}:
        result["scope"] = data["scope"]
    if isinstance(data.get("source"), str) and data["source"] in {"local", "vision"}:
        result["source"] = data["source"]
    if kind == "material" and data.get("source") == "local":
        if material_id := _text(data.get("material_id"), 256):
            result["material_id"] = material_id
    return result


def normalize_point(value: list | tuple | None) -> Point | None:
    """Clamp a finite UV point; malformed input is not silently made a target."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    if not all(_finite(number) for number in value):
        return None
    return tuple(max(0.0, min(1.0, float(number))) for number in value)


def normalize_rect(value: list | tuple | None) -> Rect | None:
    """Return an ordered nonempty UV rectangle, including reversed gestures."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    first, second = normalize_point(value[:2]), normalize_point(value[2:])
    if first is None or second is None:
        return None
    left, right = sorted((first[0], second[0]))
    top, bottom = sorted((first[1], second[1]))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def point_crop_rect(point: list | tuple, radius: float = 0.12) -> Rect:
    """A click captures a bounded neighborhood; it does not imply segmentation."""
    location = normalize_point(point)
    if location is None or not _finite(radius) or not 0 < radius <= 0.5:
        raise ValueError("A local reference needs a valid point and crop radius.")
    u, v = location
    return max(0.0, u - radius), max(0.0, v - radius), min(1.0, u + radius), min(1.0, v + radius)


def _vector(value: list | tuple | None) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    if not all(_finite(number) and abs(number) <= 1.0e12 for number in value):
        return None
    return [float(number) for number in value]


def _numeric_list(value: list | tuple | None, size: int, limit: float = 1.0e12) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != size:
        return None
    if not all(_finite(number) and abs(number) <= limit for number in value):
        return None
    return [float(number) for number in value]


def _anchor(value: dict) -> dict:
    result = {}
    for key in ("local_position", "local_normal", "world_position"):
        if (vector := _vector(value.get(key))) is not None:
            result[key] = vector
    for key in ("triangle_vertices", "triangle_loops"):
        indices = value.get(key)
        if isinstance(indices, (list, tuple)) and len(indices) == 3:
            if all(type(number) is int and 0 <= number <= 2**31 - 1 for number in indices):
                result[key] = list(indices)
    weights = _numeric_list(value.get("barycentric"), 3, 1.000001)
    if weights is not None and all(number >= -0.000001 for number in weights) and abs(sum(weights) - 1.0) <= 0.00001:
        result["barycentric"] = weights
    if (point := normalize_point(value.get("image_point"))) is not None:
        result["image_point"] = list(point)
    for key in ("polygon_index", "point_index"):
        index = value.get(key)
        if type(index) is int and 0 <= index <= 2**31 - 1:
            result[key] = index
    return result


def _part_box(value: object) -> dict:
    """A discovered model part's 3D box in its object's local space: a centre and positive half sizes."""
    if not isinstance(value, dict):
        return {}
    center, half = _vector(value.get("center")), _vector(value.get("half"))
    if center is None or half is None or not all(0. < number <= 1.0e6 for number in half):
        return {}
    return {"center": center, "half": half}


def _view(value: dict) -> dict:
    result = {}
    if layer := _text(value.get("view_layer"), 256):
        result["view_layer"] = layer
    for key in ("view_matrix", "projection_matrix"):
        raw = value.get(key)
        if isinstance(raw, (list, tuple)) and len(raw) == 4:
            rows = [_numeric_list(row, 4) for row in raw]
            if all(row is not None for row in rows):
                result[key] = rows
    size = value.get("viewport_size")
    if isinstance(size, (list, tuple)) and len(size) == 2:
        if all(type(number) is int and 0 < number <= 65536 for number in size):
            result["viewport_size"] = list(size)
    if (point := normalize_point(value.get("point"))) is not None:
        result["point"] = list(point)
    frame = value.get("frame")
    if type(frame) is int and -(2**31) <= frame <= 2**31 - 1:
        result["frame"] = frame
    state = value.get("state")
    if isinstance(state, dict):
        clean = {}
        for key, count in (("rotation", 4), ("location", 3), ("camera_offset", 2)):
            if (vector := _numeric_list(state.get(key), count)) is not None:
                clean[key] = vector
        for key in ("distance", "lens", "camera_zoom"):
            number = state.get(key)
            if _finite(number) and abs(number) <= 1.0e12 and (key == "camera_zoom" or number > 0):
                clean[key] = number
        if isinstance(state.get("perspective"), str) and state["perspective"] in {"PERSP", "ORTHO", "CAMERA"}:
            clean["perspective"] = state["perspective"]
        for key in ("lock_rotation", "use_local_camera"):
            if type(state.get(key)) is bool:
                clean[key] = state[key]
        if camera_id := _text(state.get("camera_id"), 256):
            clean["camera_id"] = camera_id
        result["state"] = clean
    return result


def _details(value: JsonValue, depth: int, budget: list[int]) -> JsonValue:
    """Bound nested material metadata by depth, count and aggregate text size."""
    if budget[0] <= 0:
        return None
    budget[0] -= 1
    if value is None or type(value) is bool:
        return value
    if _finite(value):
        return value if abs(value) <= 1.0e12 else None
    if isinstance(value, str):
        return _text(value, 512)
    # A Principled observation includes shader -> inputs -> socket -> color
    # vector.  Keep that bounded hierarchy instead of silently dropping inputs.
    if depth >= 6:
        return None
    if isinstance(value, (list, tuple)):
        return [_details(item, depth + 1, budget) for item in value[:16] if budget[0] > 0]
    if isinstance(value, dict):
        result = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= 64 or len(result) >= 32 or budget[0] <= 0:
                break
            if isinstance(key, str) and (name := _text(key, 80)):
                result[name] = _details(item, depth + 1, budget)
        return result
    return None


def normalize_local_reference(data: dict | None, *, _include_sample: bool = True) -> dict:
    """Copy version-1 known fields or return ``{}`` for an invalid identity.

    Missing optional information stays missing.  No identity is generated here:
    callers create a UUID once at capture, and all later copies retain it.
    Unsupported versions are rejected rather than silently reinterpreted.
    """
    if not isinstance(data, dict) or type(data.get("version", 1)) is not int or data.get("version", 1) != 1:
        return {}
    identifier = _text(data.get("id"), 256)
    kind, source_kind = data.get("kind"), data.get("source_kind")
    if not identifier or not isinstance(kind, str) or kind not in _KINDS:
        return {}
    if not isinstance(source_kind, str) or source_kind not in _SOURCE_KINDS:
        return {}
    if kind in {"surface", "material"} and source_kind != "model":
        return {}
    result = {"version": 1, "id": identifier, "kind": kind, "source_kind": source_kind}
    for key, limit in _TEXT_LIMITS.items():
        if text := _text(data.get(key), limit):
            result[key] = text
    for key in ("focus_revision", "focus_generation", "focus_ordinal"):
        number = data.get(key)
        if type(number) is int and 1 <= number <= 2**31 - 1:
            result[key] = number
    if isinstance(data.get("focus_state"), str) and data["focus_state"] in {
        "preparing", "queued", "ready", "recognizing", "failed", "cancelled", "unrecognized", "invalid",
    }:
        result["focus_state"] = data["focus_state"]
    if isinstance(data.get("label_origin"), str) and data["label_origin"] in {"auto", "manual"}:
        result["label_origin"] = data["label_origin"]
    if type(data.get("label_index")) is int and 1 <= data["label_index"] <= 1_000_000:
        result["label_index"] = data["label_index"]
    if candidate := normalize_local_reference_candidate(data.get("target_candidate")):
        result["target_candidate"] = candidate
    if _include_sample and isinstance(data.get("sample_reference"), dict):
        sample = normalize_local_reference(data["sample_reference"], _include_sample=False)
        for key in ("semantic", "target_candidate", "selected_candidate_id", "label", "label_base", "label_index", "label_origin"):
            sample.pop(key, None)
        if sample:
            result["sample_reference"] = sample
    if point := normalize_point(data.get("point")):
        result["point"] = list(point)
    if rect := normalize_rect(data.get("rect")):
        result["rect"] = list(rect)
    for key in ("local_position", "normal"):
        if (vector := _vector(data.get(key))) is not None:
            result[key] = vector
    for key, minimum in (("video_frame", 0), ("source_frame", 0), ("face_index", -1), ("material_slot", -1)):
        number = data.get(key)
        if type(number) is int and minimum <= number <= 2**31 - 1:
            result[key] = number
    number = data.get("video_time")
    if _finite(number) and 0 <= number <= 1.0e9:
        result["video_time"] = float(number)
    if isinstance(data.get("material_details"), dict):
        result["material_details"] = _details(data["material_details"], 0, [256])
    if isinstance(data.get("discovery"), dict):
        result["discovery"] = _details(data["discovery"], 0, [1024])
    if isinstance(data.get("anchor"), dict):
        result["anchor"] = _anchor(data["anchor"])
    if (box := _part_box(data.get("part_box"))) and kind in {"surface", "region"} and source_kind == "model":
        result["part_box"] = box
    if isinstance(data.get("view"), dict):
        result["view"] = _view(data["view"])
    if semantic := normalize_local_reference_semantic(data.get("semantic")):
        result["semantic"] = semantic
    revision = data.get("source_file_revision")
    if isinstance(revision, dict):
        clean = {}
        for key in ("size", "mtime_ns"):
            number = revision.get(key)
            if type(number) is int and 0 <= number <= 2**63 - 1:
                clean[key] = number
        if len(clean) == 2:
            result["source_file_revision"] = clean
    return result
