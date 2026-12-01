"""Deterministic scene contracts with optional visual evidence.

Hard criteria are evaluated from current Blender data.  Visual criteria are
never guessed by this tool: they remain ``review_required`` and, when an
interactive window is available, the tool attaches the requested editor image.
In an Agent run the runtime then checks them against that image with a model
that reads images (see ``agent.runtime.appearance_check``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping

from . import capture_tools, runtime
from .json_types import JsonObject, JsonValue
from .spec import (
    INSPECT_ACTION,
    ToolContext,
    ToolOutcome,
    ToolSpec,
    boolean_param,
    int_arg,
    integer_param,
    object_schema,
)

if TYPE_CHECKING:
    from bpy.types import Object, Scene, ViewLayer


VERIFY_SCENE_CONTRACT = "verify_scene_contract"

_MAX_CRITERIA = 64
_DEFAULT_TOLERANCE = 1e-4
# Sizes are usually asked for in centimeters, so one centimeter is close enough by default.
_DEFAULT_SIZE_TOLERANCE = 0.01
_COMMON_FIELDS = ("id", "type", "description")


@dataclass(frozen=True)
class _CriterionContract:
    """Shared field ownership for public schemas and runtime validation."""

    fields: tuple[str, ...]
    required: tuple[str, ...]
    description: str
    alternatives: tuple[str, ...] = ()


_CRITERION_CONTRACTS: dict[str, _CriterionContract] = {
    "object_exists": _CriterionContract(
        ("name", "exists", "object_type"), ("name",),
        "Check an exact object name; exists defaults to true. Optionally require its object type.",
    ),
    "object_count": _CriterionContract(
        ("object_type", "collection", "min", "max"), (),
        "Count scene objects, optionally filtered by type and collection. Min defaults to 0; max is unbounded.",
    ),
    "transform": _CriterionContract(
        ("name", "location", "rotation_degrees", "scale", "tolerance"), ("name",),
        "Check local transforms. Provide at least one non-null location, rotation_degrees, or scale.",
        ("location", "rotation_degrees", "scale"),
    ),
    "dimensions": _CriterionContract(
        ("name", "dimensions", "tolerance"), ("name", "dimensions"),
        "Check an object's size in meters along its local X, Y and Z, scale included (Blender's dimensions). "
        "Tolerance defaults to 0.01.",
    ),
    "visibility": _CriterionContract(
        ("name", "visible", "render_visible", "selected"), ("name",),
        "Check visibility or selection. Provide at least one non-null visible, render_visible, or selected.",
        ("visible", "render_visible", "selected"),
    ),
    "material_assigned": _CriterionContract(
        ("name", "material"), ("name", "material"),
        "Check that the named object has the exact material assigned.",
    ),
    "modifier_present": _CriterionContract(
        ("name", "modifier_type", "modifier_name"), ("name", "modifier_type"),
        "Check for a modifier type, optionally restricted to an exact modifier name.",
    ),
    "visual": _CriterionContract(
        ("name",), ("description",),
        "Describe how something should look when data cannot show it. The runtime checks it against a "
        "viewport screenshot; it stays review_required when that is not possible.",
    ),
}
_KNOWN_CRITERION_FIELDS = frozenset(_COMMON_FIELDS).union(
    *(contract.fields for contract in _CRITERION_CONTRACTS.values())
)


class SceneContractError(ValueError):
    """A verification contract is malformed."""


@dataclass(frozen=True)
class SceneCriterion:
    """One normalized deterministic or visual acceptance criterion."""

    identifier: str
    kind: str
    description: str
    values: JsonObject


def _number(raw: JsonValue, field: str, *, minimum: float | None = None) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise SceneContractError(f"{field} must be a number")
    value = float(raw)
    if not math.isfinite(value):
        raise SceneContractError(f"{field} must be finite")
    if minimum is not None and value < minimum:
        raise SceneContractError(f"{field} must be at least {minimum}")
    return value


def _integer(raw: JsonValue, field: str, *, minimum: int = 0) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < minimum:
        raise SceneContractError(f"{field} must be an integer >= {minimum}")
    return raw


def _text(raw: JsonValue, field: str, *, required: bool = False) -> str:
    if not isinstance(raw, str):
        raise SceneContractError(f"{field} must be a string")
    value = raw.strip()
    if required and not value:
        raise SceneContractError(f"{field} must not be empty")
    return value


def _bool(raw: JsonValue, field: str) -> bool:
    if not isinstance(raw, bool):
        raise SceneContractError(f"{field} must be a boolean")
    return raw


def _vector(raw: JsonValue, field: str) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise SceneContractError(f"{field} must contain exactly three numbers")
    return (
        _number(raw[0], field),
        _number(raw[1], field),
        _number(raw[2], field),
    )


def _known_fields(
    raw: Mapping[str, JsonValue],
    allowed: set[str],
    index: int,
) -> None:
    unknown = sorted(str(key) for key in raw if key not in allowed)
    if unknown:
        raise SceneContractError(
            f"criteria[{index}] has unsupported field(s): {', '.join(unknown)}"
        )


def _criterion_fields(raw: JsonObject, kind: str, index: int) -> JsonObject:
    """Treat known optional nulls as omissions, including legacy union padding.

    Keep unknown keys and non-null fields from other types so validation still
    rejects typos and acceptance conditions that would otherwise be discarded.
    """
    contract = _CRITERION_CONTRACTS[kind]
    required = {"id", "type", *contract.required}
    values = {
        field: value
        for field, value in raw.items()
        if value is not None or field in required or field not in _KNOWN_CRITERION_FIELDS
    }
    _known_fields(values, set(_COMMON_FIELDS).union(contract.fields), index)
    return values


def normalize_criteria(raw_criteria: JsonValue) -> tuple[SceneCriterion, ...]:
    """Validate public contract JSON into bounded typed criteria."""
    if not isinstance(raw_criteria, list) or not 1 <= len(raw_criteria) <= _MAX_CRITERIA:
        raise SceneContractError(f"criteria must contain 1 to {_MAX_CRITERIA} items")
    result: list[SceneCriterion] = []
    identifiers: set[str] = set()
    for index, raw in enumerate(raw_criteria):
        if not isinstance(raw, dict):
            raise SceneContractError(f"criteria[{index}] must be an object")
        identifier = _text(raw.get("id"), f"criteria[{index}].id", required=True)
        kind = _text(raw.get("type"), f"criteria[{index}].type", required=True)
        if identifier in identifiers:
            raise SceneContractError(f"duplicate criterion id '{identifier}'")
        if kind not in _CRITERION_CONTRACTS:
            raise SceneContractError(
                f"criteria[{index}].type must be one of: {', '.join(sorted(_CRITERION_CONTRACTS))}"
            )
        identifiers.add(identifier)
        raw = _criterion_fields(raw, kind, index)
        description = _text(
            raw.get("description", ""),
            "description",
            required=kind == "visual",
        )
        values: JsonObject = {}
        if kind == "object_exists":
            values["name"] = _text(raw.get("name"), "name", required=True)
            values["exists"] = _bool(raw.get("exists", True), "exists")
            values["object_type"] = _text(
                raw.get("object_type", ""),
                "object_type",
            ).upper()
        elif kind == "object_count":
            values["object_type"] = _text(raw.get("object_type", ""), "object_type").upper()
            values["collection"] = _text(raw.get("collection", ""), "collection")
            minimum = _integer(raw.get("min", 0), "min")
            maximum_raw = raw.get("max")
            maximum = (
                _integer(maximum_raw, "max")
                if maximum_raw is not None
                else None
            )
            if maximum is not None and maximum < minimum:
                raise SceneContractError("max must be greater than or equal to min")
            values.update(min=minimum, max=maximum)
        elif kind == "transform":
            values["name"] = _text(raw.get("name"), "name", required=True)
            for field in ("location", "rotation_degrees", "scale"):
                if field in raw:
                    values[field] = list(_vector(raw[field], field))
            if not any(field in values for field in ("location", "rotation_degrees", "scale")):
                raise SceneContractError("transform criterion needs location, rotation_degrees, or scale")
            values["tolerance"] = _number(
                raw.get("tolerance", _DEFAULT_TOLERANCE),
                "tolerance",
                minimum=0.0,
            )
        elif kind == "dimensions":
            values["name"] = _text(raw.get("name"), "name", required=True)
            size = _vector(raw.get("dimensions"), "dimensions")
            if any(value < 0 for value in size):
                raise SceneContractError("dimensions must not be negative")
            values["dimensions"] = list(size)
            values["tolerance"] = _number(
                raw.get("tolerance", _DEFAULT_SIZE_TOLERANCE),
                "tolerance",
                minimum=0.0,
            )
        elif kind == "visibility":
            values["name"] = _text(raw.get("name"), "name", required=True)
            for field in ("visible", "render_visible", "selected"):
                if field in raw:
                    values[field] = _bool(raw[field], field)
            if len(values) == 1:
                raise SceneContractError(
                    "visibility criterion needs visible, render_visible, or selected"
                )
        elif kind == "material_assigned":
            values["name"] = _text(raw.get("name"), "name", required=True)
            values["material"] = _text(raw.get("material"), "material", required=True)
        elif kind == "modifier_present":
            values["name"] = _text(raw.get("name"), "name", required=True)
            values["modifier_type"] = _text(
                raw.get("modifier_type"),
                "modifier_type",
                required=True,
            ).upper()
            values["modifier_name"] = _text(
                raw.get("modifier_name", ""),
                "modifier_name",
            )
        else:
            values["name"] = _text(raw.get("name", ""), "name")
        result.append(SceneCriterion(identifier, kind, description, values))
    return tuple(result)


def _close(actual: tuple[float, ...], expected: tuple[float, ...], tolerance: float) -> bool:
    return len(actual) == len(expected) and all(
        abs(left - right) <= tolerance
        for left, right in zip(actual, expected)
    )


def _object(scene: Scene, name: str) -> Object | None:
    return scene.objects.get(name)


def _result(
    criterion: SceneCriterion,
    *,
    status: str,
    expected: JsonValue,
    actual: JsonValue,
    detail: str = "",
) -> JsonObject:
    return {
        "id": criterion.identifier,
        "type": criterion.kind,
        "description": criterion.description,
        "status": status,
        "passed": status == "passed",
        "expected": expected,
        "actual": actual,
        "detail": detail,
    }


def _evaluate(
    criterion: SceneCriterion,
    scene: Scene,
    view_layer: ViewLayer,
) -> JsonObject:
    values = criterion.values
    kind = criterion.kind
    if kind == "visual":
        expected: JsonObject = {"description": criterion.description}
        if values["name"]:
            expected["object"] = values["name"]
        return _result(
            criterion,
            status="review_required",
            expected=expected,
            actual=None,
            detail="Inspect the attached visual evidence; this criterion is not auto-passed.",
        )
    if kind == "object_exists":
        name = str(values["name"])
        expected_exists = bool(values["exists"])
        expected_type = str(values["object_type"])
        obj = _object(scene, name)
        actual_exists = obj is not None
        actual_type = obj.type if obj is not None else ""
        passed = actual_exists == expected_exists
        if expected_exists and expected_type:
            passed = passed and actual_type == expected_type
        return _result(
            criterion,
            status="passed" if passed else "failed",
            expected={
                "exists": expected_exists,
                "object_type": expected_type or None,
            },
            actual={
                "exists": actual_exists,
                "object_type": actual_type or None,
            },
        )
    if kind == "object_count":
        object_type = str(values["object_type"])
        collection = str(values["collection"])
        matches = [
            obj
            for obj in scene.objects
            if (not object_type or obj.type == object_type)
            and (
                not collection
                or collection in {item.name for item in obj.users_collection}
            )
        ]
        actual = len(matches)
        minimum = int(values["min"])
        maximum = values["max"]
        passed = actual >= minimum and (
            maximum is None or actual <= int(maximum)
        )
        return _result(
            criterion,
            status="passed" if passed else "failed",
            expected={"min": minimum, "max": maximum},
            actual=actual,
        )

    name = str(values["name"])
    obj = _object(scene, name)
    if obj is None:
        return _result(
            criterion,
            status="failed",
            expected={"object": name},
            actual=None,
            detail="Object not found.",
        )
    if kind == "transform":
        tolerance = float(values["tolerance"])
        actual: JsonObject = {}
        expected: JsonObject = {}
        passed = True
        if "location" in values:
            location = tuple(float(value) for value in obj.location)
            expected_location = _vector(values["location"], "location")
            actual["location"] = list(location)
            expected["location"] = list(expected_location)
            passed = passed and _close(location, expected_location, tolerance)
        if "rotation_degrees" in values:
            rotation = tuple(math.degrees(float(value)) for value in obj.rotation_euler)
            expected_rotation = _vector(
                values["rotation_degrees"],
                "rotation_degrees",
            )
            actual["rotation_degrees"] = list(rotation)
            expected["rotation_degrees"] = list(expected_rotation)
            passed = passed and _close(rotation, expected_rotation, tolerance)
        if "scale" in values:
            scale = tuple(float(value) for value in obj.scale)
            expected_scale = _vector(values["scale"], "scale")
            actual["scale"] = list(scale)
            expected["scale"] = list(expected_scale)
            passed = passed and _close(scale, expected_scale, tolerance)
        return _result(
            criterion,
            status="passed" if passed else "failed",
            expected=expected,
            actual=actual,
            detail=f"Tolerance: {tolerance:g}",
        )
    if kind == "dimensions":
        tolerance = float(values["tolerance"])
        size = tuple(float(value) for value in obj.dimensions)
        expected_size = _vector(values["dimensions"], "dimensions")
        return _result(
            criterion,
            status="passed" if _close(size, expected_size, tolerance) else "failed",
            expected=list(expected_size),
            actual=[round(value, 6) for value in size],
            detail=f"Tolerance: {tolerance:g} m",
        )
    if kind == "visibility":
        in_layer = obj.name in view_layer.objects
        actual = {}
        expected = {}
        passed = True
        if "visible" in values:
            value = obj.visible_get(view_layer=view_layer) if in_layer else False
            actual["visible"] = value
            expected["visible"] = values["visible"]
            passed = passed and value == values["visible"]
        if "render_visible" in values:
            value = not bool(obj.hide_render)
            actual["render_visible"] = value
            expected["render_visible"] = values["render_visible"]
            passed = passed and value == values["render_visible"]
        if "selected" in values:
            value = obj.select_get(view_layer=view_layer) if in_layer else False
            actual["selected"] = value
            expected["selected"] = values["selected"]
            passed = passed and value == values["selected"]
        return _result(
            criterion,
            status="passed" if passed else "failed",
            expected=expected,
            actual=actual,
        )
    if kind == "material_assigned":
        actual = [
            slot.material.name
            for slot in obj.material_slots
            if slot.material is not None
        ]
        expected = str(values["material"])
        return _result(
            criterion,
            status="passed" if expected in actual else "failed",
            expected=expected,
            actual=actual,
        )

    modifier_type = str(values["modifier_type"])
    modifier_name = str(values["modifier_name"])
    matches = [
        modifier
        for modifier in obj.modifiers
        if modifier.type == modifier_type
        and (not modifier_name or modifier.name == modifier_name)
    ]
    return _result(
        criterion,
        status="passed" if matches else "failed",
        expected={
            "modifier_type": modifier_type,
            "modifier_name": modifier_name or None,
        },
        actual=[{"name": modifier.name, "type": modifier.type} for modifier in matches],
    )


def _capture_viewport(context: ToolContext, size_limit: int) -> ToolOutcome:
    window = runtime.resolve_required_window(VERIFY_SCENE_CONTRACT)
    if isinstance(window, str):
        return ToolOutcome.error(window)
    return capture_tools.get_clean_view3d_as_image(
        {
            "size_limit_in_bytes": size_limit,
        },
        ToolContext(workspace_root=context.workspace_root, window=window),
    )


def verify_scene_contract(args: JsonObject, context: ToolContext) -> ToolOutcome:
    """Evaluate a bounded contract and attach review evidence when available."""
    try:
        criteria = normalize_criteria(args["criteria"])
    except (KeyError, SceneContractError) as exc:
        return ToolOutcome.error(str(exc))
    scene, view_layer = runtime.resolve_scene_and_view_layer()
    results = [_evaluate(criterion, scene, view_layer) for criterion in criteria]
    failed = [value for value in results if value["status"] == "failed"]
    visual = [value for value in results if value["status"] == "review_required"]
    capture_requested = bool(args["capture_viewport"]) or bool(visual)
    images = ()
    evidence: JsonObject = {
        "requested": capture_requested,
        "available": False,
        "detail": "",
    }
    text = ""
    if capture_requested:
        try:
            captured = _capture_viewport(
                context,
                int_arg(args, "size_limit_in_bytes"),
            )
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            evidence["detail"] = detail
            text = "Visual evidence unavailable: " + detail
        else:
            if captured.is_error:
                evidence["detail"] = captured.text
                text = "Visual evidence unavailable: " + captured.text
            else:
                evidence.update(available=True, detail=captured.text)
                images = tuple(captured.images)
                text = captured.text
    status = "failed" if failed else "review_required" if visual else "passed"
    if visual and evidence["available"]:
        next_step = (
            "Inspect the attached image against every review_required criterion, then "
            "report pass/fail with concrete visual evidence."
        )
    elif visual:
        next_step = (
            "Visual review is still required, but no interactive VIEW_3D evidence was "
            "available. Capture evidence before reporting completion."
        )
    elif failed:
        next_step = "Fix failed criteria before reporting completion."
    else:
        next_step = "All deterministic criteria passed."
    data: JsonObject = {
        "scene": scene.name,
        "view_layer": view_layer.name,
        "status": status,
        "deterministic_passed": not failed,
        "visual_review_required": bool(visual),
        "passed_count": sum(value["status"] == "passed" for value in results),
        "failed_count": len(failed),
        "review_count": len(visual),
        "criteria": results,
        "visual_evidence": evidence,
        "next_step": next_step,
    }
    while results and len(runtime.dumps(data)) > runtime.MAX_DATA_CHARS:
        results.pop()
    data["criteria_listed"] = len(results)
    return ToolOutcome(text=text, data=data, images=images)


_VECTOR_SCHEMA: JsonObject = {
    "type": "array",
    "description": "Three XYZ numbers.",
    "minItems": 3,
    "maxItems": 3,
    "items": {"type": "number"},
}
_CRITERION_PROPERTIES: dict[str, JsonObject] = {
    "id": {"type": "string", "description": "Stable result identifier."},
    "type": {"type": "string", "description": "Criterion type."},
    "name": {"type": "string", "description": "Exact object name."},
    "exists": {"type": "boolean", "description": "Expected existence."},
    "object_type": {"type": "string", "description": "Blender object type."},
    "collection": {"type": "string", "description": "Exact collection name."},
    "min": {"type": "integer", "minimum": 0, "description": "Minimum count."},
    "max": {"type": "integer", "minimum": 0, "description": "Maximum count."},
    "location": dict(_VECTOR_SCHEMA, description="Expected local XYZ location."),
    "rotation_degrees": dict(
        _VECTOR_SCHEMA,
        description="Expected XYZ Euler rotation in degrees.",
    ),
    "scale": dict(_VECTOR_SCHEMA, description="Expected local XYZ scale."),
    "dimensions": dict(_VECTOR_SCHEMA, description="Expected XYZ size in meters."),
    "tolerance": {"type": "number", "minimum": 0, "description": "Absolute numeric tolerance."},
    "visible": {"type": "boolean", "description": "Expected viewport visibility."},
    "render_visible": {"type": "boolean", "description": "Expected render visibility."},
    "selected": {"type": "boolean", "description": "Expected selection state."},
    "material": {"type": "string", "description": "Required material name."},
    "modifier_type": {"type": "string", "description": "Required modifier type."},
    "modifier_name": {"type": "string", "description": "Optional exact modifier name."},
    "description": {
        "type": "string",
        "description": (
            "Human-readable criterion context; required for visual criteria and "
            "accepted as a label for deterministic criteria."
        ),
    },
}


def _field_schema(field: str) -> JsonObject:
    """A field's type and bounds; its meaning is in the criterion's description and the legend."""
    return {key: value for key, value in _CRITERION_PROPERTIES[field].items() if key != "description"}


def _criterion_schema(kind: str, contract: _CriterionContract) -> JsonObject:
    required = ["id", "type", *contract.required]
    properties: JsonObject = {}
    for field in (*_COMMON_FIELDS, *contract.fields):
        schema = _field_schema(field)
        if field == "type":
            schema["enum"] = [kind]
        if field not in required:
            schema["type"] = [str(schema["type"]), "null"]
        elif schema["type"] == "string":
            schema["minLength"] = 1
        properties[field] = schema
    result: JsonObject = {
        "type": "object",
        "description": contract.description,
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }
    if contract.alternatives:
        result["anyOf"] = [
            {"required": [field], "properties": {field: _field_schema(field)}}
            for field in contract.alternatives
        ]
    return result


_CRITERION_SCHEMA: JsonObject = {
    "description": (
        "One typed criterion; omit optional fields or set them to null. id is a stable result identifier; "
        "name an exact object name; collection an exact collection name; object_type a Blender object type; "
        "location (meters), rotation_degrees and scale are local XYZ; dimensions is the XYZ size in meters; "
        "tolerance is absolute; material and modifier_type are exact names or types; description labels the "
        "criterion and is required for visual criteria."
    ),
    "anyOf": [
        _criterion_schema(kind, contract)
        for kind, contract in _CRITERION_CONTRACTS.items()
    ],
}

SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=VERIFY_SCENE_CONTRACT,
        description=(
            "Evaluate an explicit acceptance contract against the active scene. "
            "Deterministic criteria cover existence, counts, local transforms, sizes, visibility/"
            "selection, assigned materials and modifiers; write every requirement that can be "
            "measured this way. Use visual criteria only for appearance that data cannot show: "
            "they request a VIEW_3D screenshot, and in an Agent run the runtime checks them "
            "against it and reports each as passed or failed with what it saw; otherwise they "
            "remain review_required. Returns per-criterion expected/actual evidence and an "
            "overall failed, review_required, or passed status. "
            "Each criterion uses only fields for its type; omit optional fields or set them "
            "to null. Read-only."
        ),
        parameters=object_schema(
            {
                "criteria": {
                    "type": "array",
                    "description": "One to 64 acceptance criteria.",
                    "minItems": 1,
                    "maxItems": _MAX_CRITERIA,
                    "items": _CRITERION_SCHEMA,
                },
                "capture_viewport": boolean_param(
                    "Attach VIEW_3D evidence even when no visual criterion is present.",
                    default=False,
                ),
                "size_limit_in_bytes": integer_param(
                    "Maximum returned screenshot bytes; 0 uses the default.",
                    minimum=0,
                    maximum=runtime.MAX_IMAGE_BYTES_LIMIT,
                    default=0,
                ),
            },
            required=["criteria"],
        ),
        action=INSPECT_ACTION,
        handler=verify_scene_contract,
        approval_title="Verify scene contract",
    ),
)


__all__ = [
    "SPECS",
    "VERIFY_SCENE_CONTRACT",
    "SceneContractError",
    "SceneCriterion",
    "normalize_criteria",
    "verify_scene_contract",
]
