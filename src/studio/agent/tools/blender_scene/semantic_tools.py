"""Bounded semantic scene search and object-relation subgraphs.

The cache retains plain immutable values only, never Blender RNA proxies.  A
content signature covers the searchable object state, so undo, rename,
selection, visibility, transform, material, modifier, or relationship changes
rebuild the snapshot before the next query.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from . import runtime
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
    string_param,
)

if TYPE_CHECKING:
    from bpy.types import Constraint, ID, Modifier, Object, Scene, ViewLayer


SEARCH_SCENE_ENTITIES = "search_scene_entities"
GET_SCENE_ENTITY_RELATIONS = "get_scene_entity_relations"

_MAX_RESULTS = 50
_MAX_QUERY_NAMES = 20
_MAX_RELATION_ENTITIES = 80
_MAX_CUSTOM_KEYS = 32
_MAX_COLLECTIONS = 16
_MAX_MATERIALS = 16
_MAX_STACK_ITEMS = 32


class SceneSemanticError(ValueError):
    """A semantic query is malformed or names a missing entity."""


@dataclass(frozen=True)
class Relation:
    """One directed object relationship retained in the plain-value index."""

    kind: str
    target_key: str
    detail: str = ""


@dataclass(frozen=True)
class SceneEntity:
    """Searchable plain-value projection of one Blender object."""

    key: str
    session_uid: int
    name: str
    object_type: str
    data_key: str
    data_name: str
    parent_key: str
    parent_name: str
    children: tuple[str, ...]
    collections: tuple[str, ...]
    materials: tuple[str, ...]
    modifiers: tuple[str, ...]
    constraints: tuple[str, ...]
    custom_properties: tuple[str, ...]
    relations: tuple[Relation, ...]
    selected: bool
    visible: bool
    in_view_layer: bool
    location: tuple[float, float, float]
    dimensions: tuple[float, float, float]

    @property
    def search_text(self) -> str:
        values = (
            self.name,
            self.object_type,
            self.data_name,
            *self.collections,
            *self.materials,
            *self.modifiers,
            *self.constraints,
            *self.custom_properties,
        )
        return "\n".join(value.casefold() for value in values if value)

    def summary(self) -> JsonObject:
        return {
            "key": self.key,
            "session_uid": self.session_uid,
            "name": self.name,
            "type": self.object_type,
            "data_name": self.data_name or None,
            "parent": self.parent_name or None,
            "child_count": len(self.children),
            "collections": list(self.collections),
            "materials": list(self.materials),
            "modifiers": list(self.modifiers),
            "constraints": list(self.constraints),
            "custom_property_keys": list(self.custom_properties),
            "selected": self.selected,
            "visible": self.visible,
            "in_view_layer": self.in_view_layer,
            "location": list(self.location),
            "dimensions": list(self.dimensions),
        }


@dataclass(frozen=True)
class SceneSemanticIndex:
    """One revision-keyed scene snapshot without retained RNA proxies."""

    scene_name: str
    view_layer_name: str
    revision: str
    entities: tuple[SceneEntity, ...]

    def by_key(self) -> dict[str, SceneEntity]:
        return {entity.key: entity for entity in self.entities}

    def by_name(self) -> dict[str, SceneEntity]:
        return {entity.name: entity for entity in self.entities}


_CACHE_SIGNATURE = ""
_CACHE_INDEX: SceneSemanticIndex | None = None


def _uid(item: ID | None) -> int:
    if item is None:
        return 0
    value = item.session_uid
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else 0


def _key(item: ID | None, fallback_name: str) -> str:
    identifier = _uid(item)
    return f"uid:{identifier}" if identifier else f"name:{fallback_name}"


def _floats(values: Iterable[float]) -> tuple[float, float, float]:
    result = tuple(float(value) for value in values)
    return (
        result[0] if len(result) > 0 else 0.0,
        result[1] if len(result) > 1 else 0.0,
        result[2] if len(result) > 2 else 0.0,
    )


def _target(struct: Modifier | Constraint) -> Object | None:
    properties = struct.bl_rna.properties
    for field in ("object", "target"):
        if field not in properties:
            continue
        try:
            value = struct.path_resolve(field)
        except (AttributeError, RuntimeError, ValueError):
            continue
        if value is not None:
            return cast("Object", value)
    return None


def _scene_objects(scene: Scene) -> list[Object]:
    """The scene's objects by name, without generation placeholder objects (where results will land)."""
    return sorted((obj for obj in scene.objects if not runtime.is_placeholder(obj)), key=lambda item: item.name)


def _signature(scene: Scene, view_layer: ViewLayer) -> str:
    values: list[JsonValue] = [_uid(scene), scene.name, view_layer.name]
    for obj in _scene_objects(scene):
        in_layer = obj.name in view_layer.objects
        values.append(
            [
                _uid(obj),
                obj.name,
                obj.type,
                _uid(obj.data) if obj.data is not None else 0,
                obj.data.name if obj.data is not None else "",
                _uid(obj.parent) if obj.parent is not None else 0,
                [_uid(child) for child in obj.children],
                [collection.name for collection in obj.users_collection],
                [
                    slot.material.name if slot.material is not None else ""
                    for slot in obj.material_slots
                ],
                [
                    [modifier.name, modifier.type, _uid(_target(modifier))]
                    for modifier in obj.modifiers
                ],
                [
                    [constraint.name, constraint.type, _uid(_target(constraint))]
                    for constraint in obj.constraints
                ],
                sorted(str(name) for name in obj.keys()),
                [round(value, 7) for value in _floats(obj.location)],
                [round(value, 7) for value in _floats(obj.dimensions)],
                bool(obj.hide_viewport),
                bool(obj.hide_render),
                bool(obj.hide_select),
                obj.select_get(view_layer=view_layer) if in_layer else False,
                obj.visible_get(view_layer=view_layer) if in_layer else False,
            ]
        )
    raw = json.dumps(values, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _stack_names(
    values: Iterable[Modifier | Constraint],
) -> tuple[str, ...]:
    result = tuple(f"{value.name}:{value.type}" for value in values)
    return result[:_MAX_STACK_ITEMS]


def _build_entity(obj: Object, view_layer: ViewLayer) -> SceneEntity:
    own_key = _key(obj, obj.name)
    in_layer = obj.name in view_layer.objects
    relations: list[Relation] = []
    if obj.parent is not None:
        relations.append(Relation("parent", _key(obj.parent, obj.parent.name)))
    relations.extend(
        Relation("child", _key(child, child.name)) for child in obj.children
    )
    for modifier in obj.modifiers:
        target = _target(modifier)
        if target is not None:
            relations.append(
                Relation(
                    "modifier_target",
                    _key(target, target.name),
                    f"{modifier.name}:{modifier.type}",
                )
            )
    for constraint in obj.constraints:
        target = _target(constraint)
        if target is not None:
            relations.append(
                Relation(
                    "constraint_target",
                    _key(target, target.name),
                    f"{constraint.name}:{constraint.type}",
                )
            )
    data_key = _key(obj.data, obj.data.name) if obj.data is not None else ""
    return SceneEntity(
        key=own_key,
        session_uid=_uid(obj),
        name=obj.name,
        object_type=obj.type,
        data_key=data_key,
        data_name=obj.data.name if obj.data is not None else "",
        parent_key=_key(obj.parent, obj.parent.name) if obj.parent is not None else "",
        parent_name=obj.parent.name if obj.parent is not None else "",
        children=tuple(_key(child, child.name) for child in obj.children),
        collections=tuple(
            collection.name for collection in obj.users_collection
        )[:_MAX_COLLECTIONS],
        materials=tuple(
            slot.material.name
            for slot in obj.material_slots
            if slot.material is not None
        )[:_MAX_MATERIALS],
        modifiers=_stack_names(obj.modifiers),
        constraints=_stack_names(obj.constraints),
        custom_properties=tuple(sorted(str(name) for name in obj.keys()))[:_MAX_CUSTOM_KEYS],
        relations=tuple(relations),
        selected=obj.select_get(view_layer=view_layer) if in_layer else False,
        visible=obj.visible_get(view_layer=view_layer) if in_layer else False,
        in_view_layer=in_layer,
        location=_floats(obj.location),
        dimensions=_floats(obj.dimensions),
    )


def build_scene_semantic_index() -> SceneSemanticIndex:
    """Return the current plain-value index, rebuilding when its revision changes."""
    global _CACHE_INDEX, _CACHE_SIGNATURE

    scene, view_layer = runtime.resolve_scene_and_view_layer()
    signature = _signature(scene, view_layer)
    if _CACHE_INDEX is not None and _CACHE_SIGNATURE == signature:
        return _CACHE_INDEX
    index = SceneSemanticIndex(
        scene_name=scene.name,
        view_layer_name=view_layer.name,
        revision=signature,
        entities=tuple(_build_entity(obj, view_layer) for obj in _scene_objects(scene)),
    )
    _CACHE_SIGNATURE = signature
    _CACHE_INDEX = index
    return index


def _string_array(raw: JsonValue, field: str, limit: int) -> tuple[str, ...]:
    if not isinstance(raw, list) or len(raw) > limit:
        raise SceneSemanticError(f"{field} must be an array of at most {limit} strings")
    values: list[str] = []
    for value in raw:
        if not isinstance(value, str) or not value.strip():
            raise SceneSemanticError(f"{field} must contain non-empty strings")
        text = value.strip()
        if text not in values:
            values.append(text)
    return tuple(values)


def _score(entity: SceneEntity, tokens: tuple[str, ...]) -> int:
    if not tokens:
        return 0
    name = entity.name.casefold()
    score = 0
    for token in tokens:
        if token not in entity.search_text:
            return -1
        if name == token:
            score += 100
        elif name.startswith(token):
            score += 70
        elif token in name:
            score += 50
        elif entity.data_name and token in entity.data_name.casefold():
            score += 30
        else:
            score += 10
    return score


def _fit_result(data: JsonObject, field: str) -> None:
    values = data.get(field)
    if not isinstance(values, list):
        return
    data[f"{field}_listed"] = len(values)
    while values and len(runtime.dumps(data)) > runtime.MAX_DATA_CHARS:
        values.pop()
        data[f"{field}_listed"] = len(values)


def search_scene_entities(args: JsonObject, _context: ToolContext) -> ToolOutcome:
    """Search the active scene index with deterministic filters and ranking."""
    try:
        object_types = {
            value.upper()
            for value in _string_array(args["object_types"], "object_types", 32)
        }
    except (KeyError, SceneSemanticError) as exc:
        return ToolOutcome.error(str(exc))
    query = str(args["query"]).strip().casefold()
    tokens = tuple(token for token in query.split() if token)
    collection = str(args["collection"]).strip().casefold()
    material = str(args["material"]).strip().casefold()
    selected_only = bool(args["selected_only"])
    visible_only = bool(args["visible_only"])
    index = build_scene_semantic_index()
    matches: list[tuple[int, SceneEntity]] = []
    for entity in index.entities:
        if object_types and entity.object_type.upper() not in object_types:
            continue
        if collection and collection not in {value.casefold() for value in entity.collections}:
            continue
        if material and material not in {value.casefold() for value in entity.materials}:
            continue
        if selected_only and not entity.selected:
            continue
        if visible_only and not entity.visible:
            continue
        score = _score(entity, tokens)
        if score >= 0:
            matches.append((score, entity))
    matches.sort(key=lambda item: (-item[0], item[1].name.casefold()))
    total = len(matches)
    results = [
        dict(entity.summary(), score=score)
        for score, entity in matches[: int_arg(args, "max_results")]
    ]
    data: JsonObject = {
        "scene": index.scene_name,
        "view_layer": index.view_layer_name,
        "index_revision": index.revision,
        "scanned_count": len(index.entities),
        "matched_count": total,
        "results": results,
    }
    _fit_result(data, "results")
    return ToolOutcome(data=data)


def _relation_edges(
    entities: dict[str, SceneEntity],
    selected: set[str],
) -> list[JsonObject]:
    edges: list[JsonObject] = []
    seen: set[tuple[str, str, str, str]] = set()
    for key in sorted(selected):
        entity = entities[key]
        for relation in entity.relations:
            if relation.target_key not in selected:
                continue
            edge = (key, relation.target_key, relation.kind, relation.detail)
            if edge in seen:
                continue
            seen.add(edge)
            edges.append(
                {
                    "source": key,
                    "target": relation.target_key,
                    "relation": relation.kind,
                    "detail": relation.detail or None,
                }
            )
    by_data: dict[str, list[str]] = {}
    for key in selected:
        data_key = entities[key].data_key
        if data_key:
            by_data.setdefault(data_key, []).append(key)
    for keys in by_data.values():
        ordered = sorted(keys)
        for source, target in zip(ordered, ordered[1:]):
            edges.append(
                {
                    "source": source,
                    "target": target,
                    "relation": "shared_data",
                    "detail": entities[source].data_name,
                }
            )
    return edges


def get_scene_entity_relations(
    args: JsonObject,
    _context: ToolContext,
) -> ToolOutcome:
    """Return a bounded object subgraph around exact scene object names."""
    try:
        names = _string_array(args["names"], "names", _MAX_QUERY_NAMES)
    except (KeyError, SceneSemanticError) as exc:
        return ToolOutcome.error(str(exc))
    if not names:
        return ToolOutcome.error("names must contain at least one exact object name")
    index = build_scene_semantic_index()
    by_name = index.by_name()
    missing = [name for name in names if name not in by_name]
    if missing:
        return ToolOutcome.error(
            f"Object(s) not found: {', '.join(missing)}. "
            + runtime.name_hints(by_name, label="Objects")
        )
    entities = index.by_key()
    depth = int_arg(args, "depth")
    limit = int_arg(args, "max_entities")
    if limit < len(names):
        return ToolOutcome.error(
            f"max_entities must be at least the number of root names ({len(names)})"
        )
    selected = {by_name[name].key for name in names}
    roots = [by_name[name].key for name in names]
    frontier = set(selected)
    for _level in range(depth):
        next_frontier: set[str] = set()
        for key in sorted(frontier):
            entity = entities[key]
            next_frontier.update(
                relation.target_key
                for relation in entity.relations
                if relation.target_key in entities
            )
            if entity.data_key:
                next_frontier.update(
                    candidate.key
                    for candidate in index.entities
                    if candidate.data_key == entity.data_key
                )
        next_frontier.difference_update(selected)
        room = max(0, limit - len(selected))
        chosen = set(sorted(next_frontier)[:room])
        selected.update(chosen)
        frontier = chosen
        if not frontier or len(selected) >= limit:
            break
    ordered_entities = sorted(
        selected,
        key=lambda value: (
            value not in roots,
            entities[value].name.casefold(),
        ),
    )
    data: JsonObject = {
        "scene": index.scene_name,
        "view_layer": index.view_layer_name,
        "index_revision": index.revision,
        "roots": roots,
        "entities": [
            entities[key].summary()
            for key in ordered_entities
        ],
        "edges": [],
        "truncated": len(selected) >= limit,
    }
    _fit_result(data, "entities")
    retained = {
        str(value["key"])
        for value in data["entities"]
        if isinstance(value, dict) and "key" in value
    }
    data["edges"] = _relation_edges(entities, retained)
    _fit_result(data, "edges")
    return ToolOutcome(data=data)


_STRING_ARRAY = {
    "type": "array",
    "description": "A bounded array of strings.",
    "items": {"type": "string"},
}

SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=SEARCH_SCENE_ENTITIES,
        description=(
            "Search a cached plain-value index of every object in the active scene. "
            "Matches name, type, data name, collections, materials, modifiers, "
            "constraints and custom-property keys; filters by object type, exact "
            "collection/material, selection and visibility. Returns compact ranked "
            "entities with a revision hash. Read-only and suitable for large scenes; "
            "use this before requesting detailed reports for the relevant objects."
        ),
        parameters=object_schema(
            {
                "query": string_param(
                    "Case-insensitive whitespace-separated terms; every term must match.",
                    default="",
                ),
                "object_types": dict(
                    _STRING_ARRAY,
                    description="Optional Blender object types such as MESH, LIGHT, CAMERA.",
                    default=[],
                    maxItems=32,
                ),
                "collection": string_param(
                    "Optional exact collection name.",
                    default="",
                ),
                "material": string_param(
                    "Optional exact material name.",
                    default="",
                ),
                "selected_only": boolean_param(
                    "Return selected objects only.",
                    default=False,
                ),
                "visible_only": boolean_param(
                    "Return visible objects in the active view layer only.",
                    default=False,
                ),
                "max_results": integer_param(
                    "Maximum ranked matches.",
                    minimum=1,
                    maximum=_MAX_RESULTS,
                    default=20,
                ),
            }
        ),
        action=INSPECT_ACTION,
        handler=search_scene_entities,
        approval_title="Search scene entities",
    ),
    ToolSpec(
        name=GET_SCENE_ENTITY_RELATIONS,
        description=(
            "Return a bounded object subgraph around exact object names from the semantic "
            "scene index. Edges include parent/child, modifier target, constraint target "
            "and shared data-block relationships. Nodes include compact materials, "
            "collections, stack summaries, selection, visibility and transforms. Read-only."
        ),
        parameters=object_schema(
            {
                "names": dict(
                    _STRING_ARRAY,
                    description="One to 20 exact object names.",
                    minItems=1,
                    maxItems=_MAX_QUERY_NAMES,
                ),
                "depth": integer_param(
                    "Relationship traversal depth.",
                    minimum=0,
                    maximum=3,
                    default=1,
                ),
                "max_entities": integer_param(
                    "Maximum objects in the returned subgraph.",
                    minimum=1,
                    maximum=_MAX_RELATION_ENTITIES,
                    default=40,
                ),
            },
            required=["names"],
        ),
        action=INSPECT_ACTION,
        handler=get_scene_entity_relations,
        approval_title="Inspect scene relationships",
    ),
)


__all__ = [
    "GET_SCENE_ENTITY_RELATIONS",
    "SEARCH_SCENE_ENTITIES",
    "SPECS",
    "SceneEntity",
    "SceneSemanticError",
    "SceneSemanticIndex",
    "build_scene_semantic_index",
    "get_scene_entity_relations",
    "search_scene_entities",
]
