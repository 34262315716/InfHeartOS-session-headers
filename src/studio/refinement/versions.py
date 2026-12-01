"""Main-thread, blend-owned static model refinement transactions.

A generated asset is a separate version, never a replacement of user datablocks.
Only stable IDs resolve targets. In-flight captures additionally belong to one
file-load session; completed versions can be inspected after reopening the file.
"""
from __future__ import annotations

from array import array
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import threading
from uuid import uuid4

import bpy
from mathutils import Matrix, Vector

from ..core.exception import TranslatableExceptionMixin
from ..spaces.identity import IDENTITIES, OBJECT_ID_PROP, SCENE_ID_PROP
from ..spaces.store import document_id
from .eligibility import ANCHOR_PROP, VERSION_PROP, animated as _animated, static_structure_reason


TEXT_NAME = ".InfHeartOS.ModelVersions"
TEXT_MARKER = "infheartos_model_versions"
SCHEMA_VERSION = 1
_SESSION_TOKEN = str(uuid4())


class RefinementError(TranslatableExceptionMixin, RuntimeError):
    pass


def _main_thread():
    if threading.current_thread() is not threading.main_thread():
        raise RefinementError("Model refinement must run on Blender's main thread")


@bpy.app.handlers.persistent
def reset_session(*_args):
    global _SESSION_TOKEN
    _SESSION_TOKEN = str(uuid4())


def register():
    if reset_session not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(reset_session)


def unregister():
    while reset_session in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(reset_session)
    reset_session()


def _store_text(create=False):
    texts = [text for text in bpy.data.texts if TEXT_MARKER in text and text.library is None]
    if len(texts) > 1:
        raise RefinementError("Multiple model refinement records were found")
    if texts:
        if texts[0].get(TEXT_MARKER) != SCHEMA_VERSION:
            raise RefinementError("This model refinement format is not supported")
        return texts[0]
    if create:
        text = bpy.data.texts.new(TEXT_NAME)
        text[TEXT_MARKER] = SCHEMA_VERSION
        text.use_fake_user = True
        return text
    return None


def _read():
    text = _store_text()
    if text is None:
        return {"schema_version": SCHEMA_VERSION, "versions": {}}
    try:
        data = json.loads(text.as_string())
        if data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("versions"), dict):
            raise ValueError()
        return data
    except (ValueError, TypeError, AttributeError) as error:
        raise RefinementError("The saved model refinement record is invalid") from error


def _write(data):
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    text = _store_text(True)
    text.clear()
    text.write(raw)
    text.use_fake_user = True


def snapshot(version_id=""):
    """Plain persisted snapshots; callers cache these outside per-frame drawing."""
    _main_thread()
    versions = _read()["versions"]
    return deepcopy(versions.get(version_id)) if version_id else tuple(deepcopy(list(versions.values())))


def lookup_for_target(target):
    """Newest retained version of the exact object set, including after reopen."""
    _main_thread()
    identifiers = set(target.get("object_ids", ()))
    for record in reversed(tuple(_read()["versions"].values())):
        source = record["target"]
        if (source["document_id"] == target.get("document_id") and
                source["scene_id"] == target.get("scene_id") and
                set(source["object_ids"]) == identifiers):
            return deepcopy(record)
    return None


def record_for_object(obj):
    """Resolve a saved original/candidate without changing IDs or trusting names."""
    _main_thread()
    try:
        identifier = obj.get(OBJECT_ID_PROP, "") if obj else ""
        if not identifier or sum(item.get(OBJECT_ID_PROP) == identifier for item in bpy.data.objects) != 1:
            return None
        document = document_id()
        records = tuple(_read()["versions"].values())
        own_version = obj.get(VERSION_PROP) or obj.get(ANCHOR_PROP)
        for record in reversed(records):
            if own_version and record["id"] != own_version:
                continue
            target = record["target"]
            if target.get("document_id") != document:
                continue
            if identifier not in (*target.get("object_ids", ()), *record.get("candidate_ids", ())):
                continue
            scenes = [scene for scene in bpy.data.scenes if scene.get(SCENE_ID_PROP) == target.get("scene_id")]
            if len(scenes) == 1 and obj.name in scenes[0].objects:
                return deepcopy(record)
        return None
    except (ReferenceError, TypeError, AttributeError):
        return None


def run_stage_operator(context, target, filepath, mode="preview"):
    from ...ops.model_refinement import run_stage_operator as run
    return run(context, target, filepath, mode=mode)


def run_version_operator(context, version_id, mode="preview"):
    from ...ops.model_refinement import run_version_operator as run
    return run(context, version_id, mode)


def _objects_index():
    return IDENTITIES.ensure(bpy.data.objects, OBJECT_ID_PROP)


def _scene(identifier):
    scenes = IDENTITIES.ensure(bpy.data.scenes, SCENE_ID_PROP)
    scene = scenes.get(identifier)
    if scene is None or scene.library is not None:
        raise RefinementError("The refinement source space no longer exists")
    return scene


def _validate_static(objects, scene):
    meshes = []
    for obj in objects:
        reason = static_structure_reason(obj, scene)
        if reason:
            raise RefinementError(reason)
        if obj.type == "MESH":
            meshes.append(obj)
    if not meshes:
        raise RefinementError("Select at least one static mesh to refine")
    return tuple(meshes)


def _signature(obj):
    """Geometry and modifier settings may not silently change during generation."""
    digest = hashlib.sha256()
    digest.update(obj.type.encode())
    if obj.type == "MESH":
        coords = array("f", [0.0]) * (len(obj.data.vertices) * 3)
        obj.data.vertices.foreach_get("co", coords)
        digest.update(coords.tobytes())
        vertices = array("i", [0]) * len(obj.data.loops)
        obj.data.loops.foreach_get("vertex_index", vertices)
        digest.update(vertices.tobytes())
        digest.update(str((len(obj.data.edges), len(obj.data.polygons))).encode())
        for modifier in obj.modifiers:
            values = []
            for prop in modifier.bl_rna.properties:
                if prop.identifier == "rna_type" or prop.type in {"POINTER", "COLLECTION"}:
                    continue
                value = getattr(modifier, prop.identifier)
                if prop.is_array:
                    value = list(value)
                elif isinstance(value, set):
                    value = sorted(value)
                values.append((prop.identifier, value))
            digest.update(json.dumps(values, sort_keys=True, default=str).encode())
    return digest.hexdigest()


def _frame(obj):
    location, rotation, _scale = obj.matrix_world.decompose()
    if abs(obj.matrix_world.determinant()) < 1e-10:
        raise RefinementError("The refinement model has a zero scale")
    return Matrix.Translation(location) @ rotation.to_matrix().to_4x4()


def _bounds(objects, frame, depsgraph):
    inverse = frame.inverted()
    points = [inverse @ obj.matrix_world @ Vector(corner)
              for obj in objects if obj.type == "MESH"
              for corner in obj.evaluated_get(depsgraph).bound_box]
    if not points:
        raise RefinementError("The refinement model has no visible mesh geometry")
    low = Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
    high = Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
    if any(not math.isfinite(value) for value in (*low, *high)) or max(high - low) < 1e-7:
        raise RefinementError("The refinement model has invalid dimensions")
    return low, high


def _matrix_plain(matrix):
    return [list(row) for row in matrix]


def capture_target(context, objects=None):
    """Freeze source identity and geometry; transforms may change while generating."""
    _main_thread()
    if context.mode != "OBJECT":
        raise RefinementError("Switch to Object Mode before refining a model")
    selected = tuple(objects if objects is not None else context.selected_objects)
    if not selected:
        raise RefinementError("Select at least one static mesh to refine")
    members = tuple(dict.fromkeys(obj for root in selected for obj in (root, *root.children_recursive)
                                 if not obj.get(VERSION_PROP) and not obj.get(ANCHOR_PROP)))
    # Refining a generated version would conceal its retained source parent.
    if any(obj.get(VERSION_PROP) or obj.get(ANCHOR_PROP) for obj in selected):
        raise RefinementError("Return to the original model before starting another refinement")
    meshes = _validate_static(members, context.scene)
    _objects_index()
    IDENTITIES.ensure(bpy.data.scenes, SCENE_ID_PROP)
    active = context.active_object if context.active_object in selected else selected[0]
    # Prefer a root so retained hierarchy movement also moves the version.
    anchor = active
    while anchor.parent in members:
        anchor = anchor.parent
    for version in _read()["versions"].values():
        if version.get("mode") in {"preview", "apply"} and any(
                obj.get(OBJECT_ID_PROP) in version["target"]["object_ids"] for obj in members):
            raise RefinementError("Return to the original model before starting another refinement")
    context.view_layer.update()
    frame = _frame(anchor)
    low, high = _bounds(meshes, frame, context.evaluated_depsgraph_get())
    return {"schema_version": SCHEMA_VERSION, "document_id": document_id(create=True),
            "session_token": _SESSION_TOKEN, "scene_id": context.scene.get(SCENE_ID_PROP),
            "object_ids": [obj.get(OBJECT_ID_PROP) for obj in members],
            "anchor_id": anchor.get(OBJECT_ID_PROP), "label": anchor.name,
            "parents": {obj.get(OBJECT_ID_PROP): obj.parent.get(OBJECT_ID_PROP, "") if obj.parent else ""
                        for obj in members},
            "source_visibility": _visible_state(members, context.scene),
            "signatures": {obj.get(OBJECT_ID_PROP): _signature(obj) for obj in members},
            "matrices": {obj.get(OBJECT_ID_PROP): _matrix_plain(obj.matrix_world) for obj in members},
            "bounds": [list(low), list(high)], "frame": _matrix_plain(frame)}


def _resolve_target(target, *, inflight=False, geometry=True):
    if not isinstance(target, dict) or target.get("schema_version") != SCHEMA_VERSION:
        raise RefinementError("The refinement target is invalid")
    if (target.get("document_id") != document_id() or
            (inflight and target.get("session_token") != _SESSION_TOKEN)):
        raise RefinementError("The refinement belongs to another file or an earlier file session")
    scene = _scene(target.get("scene_id"))
    index = _objects_index()
    objects = tuple(index.get(identifier) for identifier in target.get("object_ids", ()))
    if not objects or any(obj is None or obj.name not in scene.objects for obj in objects):
        raise RefinementError("The original refinement model no longer exists")
    anchor = index.get(target.get("anchor_id"))
    if anchor not in objects:
        raise RefinementError("The refinement anchor no longer exists")
    if geometry or inflight:
        _validate_static(objects, scene)
    if geometry:
        members = set(objects)
        if any((obj.parent.get(OBJECT_ID_PROP, "") if obj.parent else "") !=
               target.get("parents", {}).get(obj.get(OBJECT_ID_PROP), "") for obj in objects):
            raise RefinementError("The original model hierarchy changed during refinement")
        if any(child not in members and not child.get(VERSION_PROP) and not child.get(ANCHOR_PROP)
               for obj in objects for child in obj.children):
            raise RefinementError("The original model hierarchy changed during refinement")
    if geometry and any(_signature(obj) != target.get("signatures", {}).get(obj.get(OBJECT_ID_PROP)) for obj in objects):
        raise RefinementError("The original model changed during refinement; prepare a new reference")
    return scene, objects, anchor


def validate_target(target):
    """Main-thread validation for quote/submit before starting paid work."""
    _main_thread()
    _resolve_target(target, inflight=True)
    return True


def _data_snapshot():
    return {prop.identifier: {item.as_pointer() for item in getattr(bpy.data, prop.identifier)}
            for prop in bpy.data.bl_rna.properties if prop.type == "COLLECTION"
            and hasattr(getattr(bpy.data, prop.identifier), "remove")}


def _new_ids(before):
    return tuple(item for name, old in before.items() for item in getattr(bpy.data, name)
                 if item.as_pointer() not in old)


def _rollback(before):
    created = _new_ids(before)
    if created:
        bpy.data.batch_remove(created)


def _visible_state(objects, scene):
    return {obj.get(OBJECT_ID_PROP): {"render": bool(obj.hide_render),
            "layers": {layer.name: bool(obj.hide_get(view_layer=layer))
                       for layer in scene.view_layers if obj.name in layer.objects}}
            for obj in objects}


def _restore_source(objects, scene, states):
    for obj in objects:
        state = states.get(obj.get(OBJECT_ID_PROP), {})
        obj.hide_render = bool(state.get("render", False))
        for layer in scene.view_layers:
            if obj.name in layer.objects:
                obj.hide_set(bool(state.get("layers", {}).get(layer.name, False)), view_layer=layer)


def _show_version(objects, scene, show):
    for obj in objects:
        obj.hide_render = not show
        for layer in scene.view_layers:
            if obj.name in layer.objects:
                obj.hide_set(not show, view_layer=layer)


def _isolate_material_dependencies(objects, before):
    """Importers may reuse a loaded image. Keep candidate edits independent."""
    copies = {}
    visited = set()

    def owned(item, collection):
        if item is None or item.as_pointer() not in before.get(collection, ()):
            return item
        pointer = item.as_pointer()
        if pointer not in copies:
            copies[pointer] = item.copy()
        return copies[pointer]

    def nodes(tree):
        if tree is None or tree.as_pointer() in visited:
            return
        visited.add(tree.as_pointer())
        for node in tree.nodes:
            if hasattr(node, "image") and node.image is not None:
                node.image = owned(node.image, "images")
            if hasattr(node, "node_tree") and node.node_tree is not None:
                node.node_tree = owned(node.node_tree, "node_groups")
                nodes(node.node_tree)

    for obj in objects:
        if obj.type != "MESH":
            continue
        obj.data = owned(obj.data, "meshes")
        for slot in obj.material_slots:
            if slot.material is None:
                continue
            slot.material = owned(slot.material, "materials")
            nodes(slot.material.node_tree)


def stage_result(context, target, filepath, *, mode="original"):
    """Atomically import a hidden candidate; source visibility/selection stay intact."""
    _main_thread()
    if mode not in {"original", "preview"}:
        raise RefinementError("Unknown model refinement version action")
    scene, originals, source_anchor = _resolve_target(target, inflight=True)
    from ..core.model_import import _resolve_model_import, _run_scene_importer
    path, kind = _resolve_model_import(str(filepath))
    before = _data_snapshot()
    layer = scene.view_layers[0]
    previous = _read()
    selection = tuple(obj for obj in context.view_layer.objects if obj and obj.select_get())
    active = context.view_layer.objects.active
    try:
        staging = bpy.data.scenes.new(".InfHeartOS Refinement Staging")
        with bpy.context.temp_override(scene=staging, view_layer=staging.view_layers[0],
                                       collection=staging.collection, selected_objects=[],
                                       active_object=None, object=None):
            _run_scene_importer(path, kind, context=bpy.context)
            staging.view_layers[0].update()
            imported = tuple(obj for obj in bpy.data.objects if obj.as_pointer() not in before["objects"])
            models = tuple(obj for obj in imported if obj.type not in {"CAMERA", "LIGHT"})
            _validate_static(models, staging)
            _isolate_material_dependencies(models, before)
            # Validate the imported dependency closure too. Native libraries may
            # contain linked data or drivers that cannot be retained safely.
            for item in _new_ids(before):
                if item.library is not None or _animated(item):
                    raise RefinementError("The generated model contains unsupported linked or animated data")
            for obj in models:
                if obj.parent is not None and obj.parent not in models:
                    raise RefinementError("The generated model depends on objects outside its asset")
            normalization = Matrix.Identity(4) if kind == "blend" else Matrix.Rotation(-math.pi / 2, 4, "Z")
            roots = tuple(obj for obj in models if obj.parent not in models)
            for obj in roots:
                obj.matrix_world = normalization @ obj.matrix_world
            staging.view_layers[0].update()
            imported_low, imported_high = _bounds(models, Matrix.Identity(4), bpy.context.evaluated_depsgraph_get())
            worlds = {obj: obj.matrix_world.copy() for obj in roots}
        # Re-resolve after importer execution; never trust current selection.
        scene, originals, source_anchor = _resolve_target(target, inflight=True)
        with bpy.context.temp_override(scene=scene, view_layer=layer):
            layer.update()
            frame = _frame(source_anchor)
            low, high = _bounds(originals, frame, bpy.context.evaluated_depsgraph_get())
        target_size, incoming_size = high - low, imported_high - imported_low
        ratios = [target_size[axis] / incoming_size[axis] for axis in range(3)
                  if incoming_size[axis] > 1e-7 and target_size[axis] > 1e-7]
        if not ratios:
            raise RefinementError("The generated model cannot be fitted to this object")
        scale = min(ratios)  # Uniform fit never distorts the generated geometry.
        incoming_base = Vector(((imported_low.x + imported_high.x) / 2,
                                (imported_low.y + imported_high.y) / 2, imported_low.z))
        target_base = Vector(((low.x + high.x) / 2, (low.y + high.y) / 2, low.z))
        transform = frame @ Matrix.Translation(target_base) @ Matrix.Scale(scale, 4) @ Matrix.Translation(-incoming_base)
        version_id = str(uuid4())
        anchor = bpy.data.objects.new("Refinement · " + target.get("label", "Model"), None)
        scene.collection.objects.link(anchor)
        anchor.parent = source_anchor
        anchor.matrix_parent_inverse = source_anchor.matrix_world.inverted()
        anchor.matrix_world = transform
        anchor[ANCHOR_PROP] = version_id
        anchor[OBJECT_ID_PROP] = str(uuid4())
        anchor.empty_display_size = .15
        for obj in models:
            scene.collection.objects.link(obj)
            for collection in tuple(obj.users_collection):
                if collection != scene.collection:
                    collection.objects.unlink(obj)
            obj[VERSION_PROP] = version_id
            obj[OBJECT_ID_PROP] = str(uuid4())
            obj["infheartos_refinement_sources"] = json.dumps(target.get("source_locations", []), ensure_ascii=False)
            obj["infheartos_refinement_task"] = str(target.get("task_id", ""))
        for obj in roots:
            obj.parent = anchor
            obj.matrix_parent_inverse = Matrix.Identity(4)
            obj.matrix_basis = worlds[obj]
        for obj in imported:
            if obj not in models:
                bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.scenes.remove(staging)
        # Imported authoring collections are now empty and exclusively ours.
        new_collections = [collection for collection in bpy.data.collections
                           if collection.as_pointer() not in before["collections"]]
        if new_collections:
            bpy.data.batch_remove(new_collections)
        for image in bpy.data.images:
            if image.as_pointer() not in before["images"] and image.source == "FILE" and image.has_data:
                image.pack()
        layer.update()
        candidate = (*models, anchor)
        _show_version(candidate, scene, False)
        _objects_index()
        record = {"id": version_id, "target": deepcopy(target), "mode": "original",
                  "filepath": str(Path(path)), "label": target.get("label", "Model"),
                  "candidate_ids": [obj.get(OBJECT_ID_PROP) for obj in candidate],
                  "anchor_id": anchor.get(OBJECT_ID_PROP),
                  "source_visibility": deepcopy(target.get("source_visibility") or _visible_state(originals, scene)),
                  "fit": {"scale": scale, "target_bounds": [list(low), list(high)],
                          "incoming_bounds": [list(imported_low), list(imported_high)]}}
        data = deepcopy(previous)
        data["versions"][version_id] = record
        _write(data)
        if mode == "preview":
            set_version(context, version_id, "preview")
        return version_id
    except Exception:
        _rollback(before)
        # A write failure may have modified an existing record, which is not a
        # newly imported ID and therefore needs its original content restored.
        if _store_text() is not None:
            _write(previous)
        raise
    finally:
        context.view_layer.update()
        available = set(obj for obj in context.view_layer.objects if obj)
        for obj in available:
            obj.select_set(obj in selection)
        if active in available:
            context.view_layer.objects.active = active


def set_version(context, version_id, mode="preview"):
    """Switch retained versions. Call through the undoable operator from the UI."""
    _main_thread()
    if mode not in {"original", "preview", "apply", "revert"}:
        raise RefinementError("Unknown model refinement version action")
    data = _read()
    previous = deepcopy(data)
    record = data["versions"].get(str(version_id))
    if record is None:
        raise RefinementError("This refinement version no longer exists")
    scene, originals, _anchor = _resolve_target(record["target"], geometry=mode in {"preview", "apply"})
    index = _objects_index()
    candidates = tuple(index.get(identifier) for identifier in record["candidate_ids"])
    show = mode in {"preview", "apply"}
    if show and any(obj is None or obj.name not in scene.objects for obj in candidates):
        raise RefinementError("The generated refinement model no longer exists")
    candidates = tuple(obj for obj in candidates if obj is not None and obj.name in scene.objects)
    all_touched = tuple(dict.fromkeys((*originals, *candidates)))
    visible_before = _visible_state(all_touched, scene)
    try:
        # A source can have many completed versions, but only one is shown.
        for other in data["versions"].values():
            if other["id"] == version_id or not set(other["target"]["object_ids"]).intersection(record["target"]["object_ids"]):
                continue
            if other.get("mode") in {"preview", "apply"}:
                other_objects = tuple(index[uid] for uid in other["candidate_ids"] if uid in index)
                all_touched += other_objects
                visible_before.update(_visible_state(other_objects, scene))
                _show_version(other_objects, scene, False)
                other["mode"] = "original"
        _restore_source(originals, scene, record["source_visibility"])
        if show:
            _show_version(tuple(obj for obj in originals if obj.type == "MESH"), scene, False)
        _show_version(candidates, scene, show)
        record["mode"] = mode
        _write(data)
        if mode == "apply" and context.scene == scene:
            for obj in context.selected_objects:
                obj.select_set(False)
            meshes = [obj for obj in candidates if obj.type == "MESH" and obj.name in context.view_layer.objects]
            for obj in meshes:
                obj.select_set(True)
            if meshes:
                context.view_layer.objects.active = meshes[0]
        for layer in scene.view_layers:
            layer.update()
        return deepcopy(record)
    except Exception:
        _restore_source(all_touched, scene, visible_before)
        _write(previous)
        raise
