"""Frozen, undoable scene edits for the built-in Agent.

``apply_scene_changes`` validates and applies a batch in one main-thread call
and returns each change's before and after state. A batch that needs the
user's approval is previewed first: ``preview_scene_changes`` returns a
fingerprint that binds exact scene/object identities and their relevant state,
and applying with it means approval latency or a model retry cannot silently
retarget a different object.

The op vocabulary lives in ``action_ops.OPS`` (transform / properties / delete,
hierarchy and collections, modifiers, materials, light and camera data, new
primitives and duplicates, constraints, custom properties).  ``run_python``
remains the escape hatch for unsupported work.

Failure semantics match the other batch editors: the first failing change stops
the batch, everything applied before it stays as one native undo step and the
error names the failing index.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import runtime
from .action_ops import AREA_SHAPES, DISPLAY_TYPES, OPS, PRIMITIVES, ApplyScope
from .action_types import (
    MAX_ID_NAME_CHARS,
    UNLOCK_FIELD,
    drop_null_fields,
    SceneChange,
    SceneChangeError,
    locked,
    locked_message,
    state,
    uid,
    unlock_asset,
)
from .json_types import JsonObject, JsonValue
from .spec import (
    INSPECT_ACTION,
    SCENE_EDIT_ACTION,
    ToolContext,
    ToolOutcome,
    ToolSpec,
    object_schema,
    string_param,
)

if TYPE_CHECKING:
    from bpy.types import Context, ID, Object, Scene, ViewLayer


PREVIEW_SCENE_CHANGES = "preview_scene_changes"
APPLY_SCENE_CHANGES = "apply_scene_changes"

_MAX_CHANGES = 64
_COMMON_FIELDS = frozenset({"op", "object", UNLOCK_FIELD})
# null 有语义的字段: parent=null 清除父级。
_NULLABLE_FIELDS = frozenset({"parent"})
# Ops that read their target without changing it, so a locked object allows them.
_LEAVES_TARGET = frozenset({"duplicate"})


@dataclass(frozen=True)
class ResolvedChange:
    """A normalized edit bound to one live object (None for creating ops) during a main-thread call."""

    change: SceneChange
    obj: Object | None
    refs: JsonObject


@dataclass(frozen=True)
class SceneChangePlan:
    """Immutable preview data for one exact scene state."""

    scene: Scene
    view_layer: ViewLayer
    changes: tuple[ResolvedChange, ...]
    fingerprint: str
    preview: tuple[JsonObject, ...]
    warnings: tuple[str, ...]


IDRemover = Callable[[Sequence["ID"]], None]


def normalize_changes(raw_changes: JsonValue) -> tuple[SceneChange, ...]:
    """Validate public JSON and return the bounded scene-edit vocabulary."""
    if not isinstance(raw_changes, list) or not 1 <= len(raw_changes) <= _MAX_CHANGES:
        raise SceneChangeError(f"changes must contain 1 to {_MAX_CHANGES} items")
    changes: list[SceneChange] = []
    seen: set[tuple[str, str]] = set()
    deleted: set[str] = set()
    created: set[str] = set()
    claimed_names: set[str] = set()
    for index, raw in enumerate(raw_changes):
        where = f"changes[{index}]"
        if not isinstance(raw, dict):
            raise SceneChangeError(f"{where} must be an object")
        op = raw.get("op")
        if not isinstance(op, str) or op not in OPS:
            raise SceneChangeError(f"{where}.op must be one of: {', '.join(OPS)}")
        definition = OPS[op]
        name = raw.get("object")
        if not isinstance(name, str) or not name.strip():
            raise SceneChangeError(f"{where}.object must be a non-empty string")
        name = name.strip()
        if len(name) > MAX_ID_NAME_CHARS:
            raise SceneChangeError(f"{where}.object is longer than {MAX_ID_NAME_CHARS} characters")
        unknown = sorted(str(key) for key in raw if key not in _COMMON_FIELDS | definition.fields)
        if unknown:
            raise SceneChangeError(f"{where} has unsupported field(s): {', '.join(unknown)}")
        raw = drop_null_fields(raw, _NULLABLE_FIELDS)
        params = definition.normalize(raw, where)
        unlock = raw.get(UNLOCK_FIELD)
        if unlock is not None and not isinstance(unlock, bool):
            raise SceneChangeError(f"{where}.{UNLOCK_FIELD} must be true or false")
        if unlock:
            params = dict(params, **{UNLOCK_FIELD: True})

        key = (op, name)
        if not definition.repeatable and key in seen:
            raise SceneChangeError(f"duplicate {op} change for object '{name}'")
        if name in deleted or (definition.deletes and any(item.object_name == name for item in changes)):
            raise SceneChangeError(f"delete cannot be combined with other changes for '{name}'")
        new_name = name if definition.creates else params.get("new_name")
        if isinstance(new_name, str) and new_name:
            if new_name in claimed_names:
                raise SceneChangeError(f"Two changes request the same new object name '{new_name}'")
            claimed_names.add(new_name)
        if name in created:
            raise SceneChangeError(
                f"'{name}' is created earlier in this batch; edit it in a following batch once it exists"
            )
        if definition.spawns and isinstance(new_name, str):
            created.add(new_name)
        seen.add(key)
        if definition.deletes:
            deleted.add(name)
        changes.append(SceneChange(op, name, params))
    return tuple(changes)


def _editable(obj: Object) -> bool:
    return obj.library is None and obj.override_library is None and bool(obj.is_editable)


def _check_params(change: SceneChange) -> JsonObject:
    return dict(change.params, object=change.object_name)


def _resolve(changes: Sequence[SceneChange], scope: ApplyScope) -> tuple[ResolvedChange, ...]:
    resolved: list[ResolvedChange] = []
    for change in changes:
        definition = OPS[change.op]
        obj: Object | None = None
        if not definition.creates:
            obj = scope.object(change.object_name, what="Object")
            if not uid(obj):
                raise SceneChangeError(
                    f"Object '{obj.name}' has no stable session identity; retry after Blender updates the scene"
                )
            if not _editable(obj):
                raise SceneChangeError(f"Object '{obj.name}' is linked or not editable")
            if (locked(obj) and change.op not in _LEAVES_TARGET
                    and not change.params.get(UNLOCK_FIELD)):
                raise SceneChangeError(locked_message(obj.name))
        refs = definition.check(scope, obj, _check_params(change))
        resolved.append(ResolvedChange(change, obj, refs))
    return tuple(resolved)


def _fingerprint(scene: Scene, changes: Sequence[ResolvedChange], befores: Sequence[JsonObject]) -> str:
    payload: JsonObject = {
        "scene": {"session_uid": uid(scene), "name": scene.name},
        "changes": [
            {"request": item.change.to_dict(), "before": before, "refs": item.refs}
            for item, before in zip(changes, befores)
        ],
    }
    raw = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_scene_change_plan(raw_changes: JsonValue) -> SceneChangePlan:
    """Bind normalized edits to the current scene and compute a stale-state guard."""
    if runtime.current_mode() != "OBJECT":
        raise SceneChangeError("Scene changes require Object Mode")
    scene, view_layer = runtime.resolve_scene_and_view_layer()
    changes = normalize_changes(raw_changes)
    scope = ApplyScope(scene=scene, view_layer=view_layer)
    resolved = _resolve(changes, scope)
    warnings: list[str] = []
    preview: list[JsonObject] = []
    befores: list[JsonObject] = []
    projected: dict[int, JsonObject] = {}
    for item in resolved:
        definition = OPS[item.change.op]
        if item.obj is None:
            live_before: JsonObject = {"exists": False, "name": item.change.object_name}
        else:
            live_before = state(item.obj)
        # 同一对象的后续修改基于前面修改推出的状态预演; 指纹只认活状态。
        before = projected.get(uid(item.obj), live_before) if item.obj is not None else live_before
        after = definition.hypothetical(before, item.change.params, item.refs)
        if item.change.params.get(UNLOCK_FIELD) and item.obj is not None and locked(item.obj):
            after = dict(after, hide_select=False)
        if item.obj is not None:
            projected[uid(item.obj)] = after
        entry: JsonObject = {
            "op": item.change.op,
            "object": item.change.object_name,
            "session_uid": uid(item.obj),
            "before": before,
            "after": after,
        }
        if definition.deletes:
            entry["impact"] = item.refs
            children = item.refs.get("children")
            if (isinstance(children, list) and children) or item.refs.get("is_scene_camera"):
                warnings.append(f"Deleting '{item.change.object_name}' affects children or the active scene camera")
        elif item.refs:
            entry["refs"] = item.refs
        if item.refs.get("creates_material"):
            warnings.append(f"Material '{item.change.params.get('material')}' will be created")
        preview.append(entry)
        befores.append(live_before)
    return SceneChangePlan(
        scene=scene,
        view_layer=view_layer,
        changes=resolved,
        fingerprint=_fingerprint(scene, resolved, befores),
        preview=tuple(preview),
        warnings=tuple(warnings),
    )


def preview_scene_changes(args: JsonObject, _context: ToolContext) -> ToolOutcome:
    """Return a read-only before/after preview and exact scene fingerprint."""
    try:
        plan = build_scene_change_plan(args["changes"])
    except (KeyError, SceneChangeError) as exc:
        return ToolOutcome.error(str(exc))
    return ToolOutcome(
        data={
            "scene": plan.scene.name,
            "fingerprint": plan.fingerprint,
            "changes": list(plan.preview),
            "warnings": list(plan.warnings),
            "next_step": (
                "Review this exact preview, then call apply_scene_changes with the same "
                "changes and expected_fingerprint."
            ),
        }
    )


def _run_operator(
    changes: Sequence[SceneChange],
    expected_fingerprint: str,
) -> JsonObject:
    # Importing the registered operator here avoids the src.ops -> Agent tools
    # registration cycle.
    from .....ops.agent_scene_action import run_agent_scene_action

    return run_agent_scene_action(
        [change.to_dict() for change in changes],
        expected_fingerprint,
    )


def apply_scene_changes(args: JsonObject, _context: ToolContext) -> ToolOutcome:
    """Apply a batch through the native undo operator: the previewed one, or validated now in one step."""
    expected = str(args.get("expected_fingerprint") or "")
    one_step = not expected
    if not one_step and (len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected)):
        return ToolOutcome.error("expected_fingerprint must be the 64-character value from preview_scene_changes")
    try:
        plan = build_scene_change_plan(args["changes"])
        if not one_step and plan.fingerprint != expected:
            raise SceneChangeError(
                "The scene or target objects changed after preview; preview the batch again"
            )
        # In one step the plan was built in this same main-thread call, so it is still current.
        result = _run_operator(
            tuple(item.change for item in plan.changes),
            plan.fingerprint,
        )
    except (KeyError, OSError, RuntimeError, SceneChangeError, TypeError, ValueError) as exc:
        return ToolOutcome.error(str(exc))
    if one_step:
        result["changes"] = [{"op": entry["op"], "object": entry["object"], "before": entry["before"],
                              "after": entry["after"]} for entry in plan.preview]
        if plan.warnings:
            result["warnings"] = list(plan.warnings)
    return ToolOutcome(data=result, is_error=result.get("error") is not None)


def _entry(obj: Object) -> JsonObject:
    return {"name": obj.name, "session_uid": uid(obj), "type": obj.type, "state": state(obj)}


def execute_scene_changes(
    context: Context,
    raw_changes: JsonValue,
    expected_fingerprint: str,
    remove_ids: IDRemover,
) -> JsonObject:
    """Operator body. The registered operator supplies Blender's native undo boundary.

    Changes run in order; the first failure stops the batch and is reported in
    ``error`` while earlier changes stay applied (one undo step). Deletions are
    collected and removed together after the other applied changes.
    """
    plan = build_scene_change_plan(raw_changes)
    if plan.fingerprint != expected_fingerprint:
        raise SceneChangeError(
            "The scene or target objects changed after preview; preview the batch again"
        )
    scope = ApplyScope(scene=plan.scene, view_layer=plan.view_layer)
    changed: list[JsonObject] = []
    created: list[JsonObject] = []
    deleted: list[JsonObject] = []
    to_delete: list[Object] = []
    error: str | None = None
    for position, item in enumerate(plan.changes):
        definition = OPS[item.change.op]
        try:
            if item.change.params.get(UNLOCK_FIELD) and item.obj is not None and locked(item.obj):
                # The user agreed: unlock the whole asset, in this change's undo step.
                unlock_asset(item.obj)
            result = definition.apply(scope, item.obj, _check_params(item.change))
        except (AttributeError, KeyError, RuntimeError, SceneChangeError, TypeError, ValueError) as exc:
            error = f"changes[{position}] ({item.change.op} '{item.change.object_name}') failed: {exc}"
            break
        if result is None:
            continue
        if definition.deletes:
            deleted.append({"name": result.name, "session_uid": uid(result), "type": result.type})
            to_delete.append(result)
        elif definition.spawns:
            created.append(_entry(result))
        else:
            changed.append(_entry(result))
    plan.view_layer.update()
    survivors = [item.obj for item in plan.changes if item.obj is not None and item.obj not in to_delete]
    survivors.extend(scope.created)
    if survivors and (changed or created):
        try:
            # Delayed to avoid the spaces -> Agent tool registration cycle.
            from ....spaces.provenance import capture_source_locations

            capture_source_locations(context, objects=tuple(survivors), create=True)
        except Exception:
            # The scene edit succeeded; missing provenance must not destroy
            # the native undo result.
            pass
    if to_delete:
        remove_ids(tuple(to_delete))
        plan.view_layer.update()
    applied = len(changed) + len(created) + len(deleted)
    result: JsonObject = {
        "scene": plan.scene.name,
        "fingerprint": expected_fingerprint,
        "changed": changed,
        "created": created,
        "deleted": deleted,
        "applied": applied,
        "total": len(plan.changes),
        "error": error,
        "undoable": applied > 0,
        "verification_hint": (
            "Inspect the changed objects and capture VIEW_3D before reporting completion."
        ),
    }
    if error is not None and applied:
        result["note"] = (
            f"{applied} of {len(plan.changes)} changes were applied before the failure; they form one "
            "undo step. Preview again (the fingerprint is now stale), fix the failing change and resend the rest."
        )
    return result


# 工具表每轮随请求重发, 两个工具又共用同一份变更 schema; 这里只声明 op / object,
# 其余字段按 op 在 op.description 里列出, 取值格式集中在 description 的一段图例里,
# 类型与枚举校验由 action_ops 在预览期完成并在错误里回显合法字段。图例只随
# apply_scene_changes 发送一次: 常见修改直接一步应用, 预览沿用同一格式。
_OP_LEGEND = (
    "transform(location|rotation_degrees|scale) | properties(new_name|hide_viewport|hide_render|hide_select|display_type) | "
    "delete(confirm_delete) | reparent(parent, keep_transform?) | move_to_collection(collection, unlink_others?) | "
    "add_modifier(type, name?, settings?) | edit_modifier(name, settings?, new_name?) | remove_modifier(name) | "
    "assign_material(material, slot?, create?, color?, metallic?, roughness?, alpha?, emission?, emission_strength?) | "
    "set_light(type|color|energy|spot_size_degrees|spot_blend|shadow_soft_size|size|size_y|shape) | "
    "set_camera(type|lens|ortho_scale|clip_start|clip_end|sensor_width|dof|make_active) | "
    "add_primitive(primitive, size?, segments?, rings?, subdivisions?, location?, rotation_degrees?, scale?, collection?; "
    "object = the new object's name) | duplicate(new_name, linked?, location?, collection?) | "
    "add_constraint(type, name?, target?, subtarget?, settings?) | remove_constraint(name) | "
    "set_custom_prop(key, value | remove)"
)
_VALUE_LEGEND = (
    "Values: location / rotation_degrees / scale / color / emission are 3-number lists (absolute local values; "
    "rotation in degrees switches the object to XYZ Euler; color and emission are linear RGB 0..1); "
    "assign_material color / metallic / roughness / alpha (0..1) / emission / emission_strength (0..1000) set the "
    "material's Principled BSDF and its viewport color, also for other objects that use the material; "
    f"display_type {'|'.join(DISPLAY_TYPES)}; light type POINT|SUN|SPOT|AREA with shape {'|'.join(AREA_SHAPES)} "
    "and size / size_y for AREA, spot_size_degrees 1-180 and spot_blend 0-1 for SPOT, energy in watts; "
    "camera type PERSP|ORTHO|PANO, lens / sensor_width in mm, dof = {enabled, focus_distance, focus_object (name or null), fstop}; "
    f"primitive {'|'.join(PRIMITIVES)} (size = edge / diameter / height, default 2; segments default 32, rings 16, "
    "subdivisions 1-6); settings = RNA property name -> value (numbers, booleans, strings, enum identifiers, lists); "
    "parent = object name or null; collection = name in this scene ('Scene Collection' = root); slot equal to the slot "
    "count appends; type = modifier / constraint identifier (SUBSURF, BEVEL, TRACK_TO ...); linked shares the data-block; "
    "value = number, boolean, string or list of numbers; confirm_delete must be true; "
    "unlock = true only after the user agreed to change an object they locked (hide_select)."
)
_CHANGE_SCHEMA = {
    "type": "object",
    "description": "One frozen object edit: op, object and only the fields listed for that op. " + _VALUE_LEGEND,
    "properties": {
        "op": {"type": "string", "enum": list(OPS), "description": _OP_LEGEND},
        "object": {"type": "string", "description": "Exact object name (for add_primitive: the name of the new object)."},
    },
    "required": ["op", "object"],
    "additionalProperties": True,
}
_CHANGES_PARAM = {
    "type": "array",
    "description": (
        "One to 64 object changes, applied in order. A target may receive several changes, "
        "but delete cannot be combined with another change, and objects created by "
        "add_primitive / duplicate can only be edited in a later batch."
    ),
    "minItems": 1,
    "maxItems": _MAX_CHANGES,
    "items": _CHANGE_SCHEMA,
}
# 预览与 apply 用同一格式; 图例在 apply 的 schema 里, 这里不重复。
_PREVIEW_CHANGES_PARAM = {
    "type": "array",
    "description": "One to 64 object changes in the format of apply_scene_changes.",
    "minItems": 1,
    "maxItems": _MAX_CHANGES,
    "items": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": list(OPS)},
            "object": {"type": "string"},
        },
        "required": ["op", "object"],
        "additionalProperties": True,
    },
}

SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=PREVIEW_SCENE_CHANGES,
        description=(
            "Validate a batch of apply_scene_changes changes without modifying Blender and return "
            "exact before/after data, dependency warnings and a fingerprint that freezes the scene "
            "and target state. Needed when apply_scene_changes says the change needs approval; "
            "otherwise use it only to inspect a risky batch before applying it."
        ),
        parameters=object_schema(
            {
                "changes": _PREVIEW_CHANGES_PARAM,
            },
            required=["changes"],
        ),
        action=INSPECT_ACTION,
        handler=preview_scene_changes,
        approval_title="Preview scene changes",
    ),
    ToolSpec(
        name=APPLY_SCENE_CHANGES,
        description=(
            "Apply a batch of structured object changes as one native Blender undo step: "
            "transforms, visibility / display / rename, delete, parenting, collections, modifiers "
            "(add / edit / remove), materials with their color, metallic, roughness, transparency "
            "and emission, light and camera settings, new primitives (meshes, empties, lights, "
            "cameras), duplicates, constraints and custom properties. Without expected_fingerprint "
            "it validates and applies in one step and returns each change's before and after state. "
            "When the change needs the user's approval it asks you to preview first: call "
            "preview_scene_changes and pass its fingerprint here. On the first failing change the "
            "earlier ones stay applied as that undo step and the error names the change. Returns "
            "structured changed / created / deleted objects."
        ),
        parameters=object_schema(
            {
                "changes": _CHANGES_PARAM,
                "expected_fingerprint": string_param(
                    "Fingerprint from preview_scene_changes, to apply exactly what was previewed. "
                    "Omit it to apply in one step.",
                    default="",
                ),
            },
            required=["changes"],
        ),
        action=SCENE_EDIT_ACTION,
        handler=apply_scene_changes,
        approval_title="Apply scene changes",
    ),
)


__all__ = [
    "APPLY_SCENE_CHANGES",
    "PREVIEW_SCENE_CHANGES",
    "SCENE_EDIT_ACTION",
    "SPECS",
    "ResolvedChange",
    "SceneChange",
    "SceneChangeError",
    "SceneChangePlan",
    "apply_scene_changes",
    "build_scene_change_plan",
    "execute_scene_changes",
    "normalize_changes",
    "preview_scene_changes",
]
