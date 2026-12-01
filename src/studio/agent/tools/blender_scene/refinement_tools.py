"""Structured reference-scene tools dispatched by the existing main-thread runner."""
from __future__ import annotations

import json

from .spec import INSPECT_ACTION, ToolOutcome, ToolSpec, integer_param, object_schema, string_param

CREATE_ACTION = "blender.scene.create"


def _slot_summary(slot):
    # Source paths and full source_locations stay in the blend-owned record.
    # Repeating them for every slot can exceed the Provider text cap and break
    # JSON, including the trusted scene-ID response used by session tool scope.
    return {key: slot.get(key) for key in (
        "slot_id", "object_id", "key", "name", "source_region", "support_slot_id",
        "refinement_priority", "refinement_reason")}


def _page(slots, offset=0, limit=20):
    page = []
    for slot in slots[offset:offset + limit]:
        candidate = [*page, _slot_summary(slot)]
        if len(json.dumps(candidate, ensure_ascii=False)) > 20_000:
            break
        page = candidate
    return {"slots": page, "slot_count": len(slots),
            "next_offset": offset + len(page) if offset + len(page) < len(slots) else None}


def create_scene_from_reference(args, _context):
    from ....refinement.image_scene import create_scene
    try:
        result = create_scene(str(args["request_id"]), args["plan"])
        return ToolOutcome(data={**{key: result[key] for key in ("scene_id", "scene_name", "request_id", "already_created")},
            **_page(result["slots"]), "recommended": [_slot_summary(item) for item in result.get("recommended", ())]})
    except (OSError, ValueError, RuntimeError) as exc:
        return ToolOutcome.error(str(exc))


def inspect_scene_refinement_slots(args, _context):
    from ....refinement.image_scene import list_scene_slots, recommended_slots
    try:
        slots = list_scene_slots(str(args["scene_id"]))
        return ToolOutcome(data={**_page(slots, int(args.get("offset", 0)), int(args.get("limit", 20))),
                                 "recommended": [_slot_summary(item) for item in recommended_slots(slots)],
                                 "generation_submitted": False})
    except (ValueError, RuntimeError) as exc:
        return ToolOutcome.error(str(exc))


def _vector(description, count=3, minimum=-10000, maximum=10000):
    return {"type": "array", "description": description, "minItems": count, "maxItems": count,
            "items": {"type": "number", "minimum": minimum, "maximum": maximum}}


_PART = object_schema({
    "primitive": string_param("Editable primitive shape", enum=("cube", "sphere", "cylinder", "cone")),
    "location": _vector("Local center relative to the object root in meters"),
    "rotation": _vector("Local XYZ Euler rotation in degrees", minimum=-360, maximum=360),
    "dimensions": _vector("Local bounding dimensions in meters", minimum=.001),
    "color": _vector("sRGB base color", minimum=0, maximum=1),
}, required=("primitive", "location", "dimensions"))

_OBJECT = object_schema({
    "key": string_param("Unique stable ASCII object key, e.g. sofa_1; do not reuse names as identity"),
    "name": string_param("Human-readable object name"),
    "location": _vector("World root center in meters, Z up"),
    "rotation": _vector("World XYZ Euler rotation in degrees", minimum=-360, maximum=360),
    "parts": {"type": "array", "description": "Primitive parts forming one recognizable editable object",
              "minItems": 1, "maxItems": 256, "items": _PART},
    "source_region": _vector("Original image normalized [left, top, right, bottom], top-left origin", 4, 0, 1),
    "support_key": string_param("Key of the support object, e.g. table for a cup; empty for none"),
    "refinement_priority": {"type": "integer", "description": "0=structure/no recommendation; 1..3=key asset importance",
                            "minimum": 0, "maximum": 3},
    "refinement_reason": string_param("Short reason why this object benefits from high-detail generation"),
}, required=("key", "name", "location", "parts", "source_region"))

_CAMERA = object_schema({
    "location": _vector("World camera position"), "target": _vector("World look-at target"),
    "lens": {"type": "number", "description": "Focal length in mm", "minimum": 10, "maximum": 200},
    "type": string_param("Projection type", enum=("PERSP", "ORTHO")),
    "ortho_scale": {"type": "number", "description": "Orthographic vertical scale", "minimum": .01, "maximum": 10000},
    "resolution": _vector("Output [width, height]; match source aspect ratio", 2, 64, 4096),
}, required=("location", "target"))

_LIGHT = object_schema({
    "location": _vector("World area-light position"), "target": _vector("World look-at target"),
    "energy": {"type": "number", "description": "Area light power in watts", "minimum": 0, "maximum": 100000},
    "size": {"type": "number", "description": "Area light size in meters", "minimum": .01, "maximum": 1000},
    "color": _vector("RGB light color", minimum=0, maximum=1),
}, required=("location", "target"))

_PLAN = object_schema({
    "name": string_param("New associated space name"),
    "objects": {"type": "array", "description": "1–64 stable object slots; at most 256 parts in the whole scene",
                "minItems": 1, "maxItems": 64, "items": _OBJECT},
    "camera": dict(_CAMERA, description="Reference-composition camera"),
    "lights": {"type": "array", "description": "1–8 area lights", "minItems": 1, "maxItems": 8, "items": _LIGHT},
    "world_color": _vector("Ambient RGB world color", minimum=0, maximum=1),
}, required=("name", "objects", "camera"))

SPECS = (
    ToolSpec(name="create_scene_from_reference",
        description="Build an editable scene from a frozen image-board request ID and a structured scene plan. "
                    "Creates a NEW associated Blender Scene with persistent object slots, source regions, camera and lights. "
                    "Z up, meters, rotations in degrees. Preserves source geometry and selection. Atomic rollback on failure; "
                    "retrying the same successful request returns its existing scene. Does not submit paid generation or "
                    "switch the current scene. Requires a request ID prepared by InfHeartOS Image to scene UI.",
        parameters=object_schema({
            "request_id": string_param("Frozen request ID supplied by the user's Image to scene action"),
            "plan": dict(_PLAN, description="Bounded scene decomposition with normalized source-image regions"),
        }, required=("request_id", "plan")),
        action=CREATE_ACTION, handler=create_scene_from_reference, timeout_seconds=60,
        approval_title="Create associated scene"),
    ToolSpec(name="inspect_scene_refinement_slots",
        description="Read persistent object slots and up to three key-asset recommendations in an associated scene. "
                    "Returns original image regions, support relationships and provenance. Does not generate models.",
        parameters=object_schema({"scene_id": string_param("Stable Scene UUID returned by create_scene_from_reference"),
            "offset": integer_param("First slot offset; use returned next_offset for the next page", minimum=0, maximum=64, default=0),
            "limit": integer_param("Maximum slots in this page", minimum=1, maximum=20, default=20)},
                                 required=("scene_id",)),
        action=INSPECT_ACTION, handler=inspect_scene_refinement_slots,
        approval_title="Inspect scene refinement slots"),
)
