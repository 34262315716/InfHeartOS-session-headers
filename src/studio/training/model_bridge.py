"""Transactional static model imports into an owned practice scene only."""
from __future__ import annotations

import math
from pathlib import Path
from uuid import uuid4

import bpy

from .journey_scene import (ATTEMPT_PROP, BASE_SCALE_PROP, OBJECT_ID_PROP, OWNER_PROP,
                            JourneyScene, JourneySceneError, _clear_custom_properties,
                            _data_collections, _main_thread, _mark, validate_scene)
from .model_contract import inspect_model

MODEL_TASK_PROP = "iho_training_model_task"
MODEL_HASH_PROP = "iho_training_model_sha256"


def _new_blocks(before: set[int]) -> tuple[bpy.types.ID, ...]:
    return tuple(block for collection in _data_collections() for block in collection
                 if block.as_pointer() not in before)


def _remove_blocks(pointers: set[int]) -> None:
    for collection in _data_collections():
        for block in tuple(collection):
            if block.as_pointer() in pointers:
                collection.remove(block, do_unlink=True)


def _copy_model_mesh(source: bpy.types.Object, practice: JourneyScene, task_id: str,
                     sha256: str) -> bpy.types.Object:
    if (source.animation_data is not None or source.constraints or source.modifiers
            or source.data.animation_data is not None or source.data.shape_keys is not None
            or len(source.data.vertices) > 200000 or not source.data.polygons):
        raise JourneySceneError("The downloaded model is not a supported static mesh")
    clone = bpy.data.objects.new("Practice · " + source.name, source.data.copy())
    _clear_custom_properties(clone.data)
    # Applying world geometry removes imported parent chains and nonuniform scale
    # while preserving the exact visible source placement.
    clone.data.transform(source.matrix_world)
    if any(not math.isfinite(value) or abs(value) > 100 for vertex in clone.data.vertices for value in vertex.co):
        raise JourneySceneError("The imported model exceeds the training scene bounds")
    for block in (clone, clone.data):
        _mark(block, practice.owner_id, practice.attempt_id, "generated-model")
    clone[OBJECT_ID_PROP], clone[BASE_SCALE_PROP] = uuid4().hex, [1., 1., 1.]
    clone[MODEL_TASK_PROP], clone[MODEL_HASH_PROP] = task_id, sha256
    for index, original in enumerate(source.data.materials):
        if original is None:
            continue
        material = original.copy()
        _clear_custom_properties(material)
        _mark(material, practice.owner_id, practice.attempt_id, "material")
        if material.use_nodes and material.node_tree is not None:
            _clear_custom_properties(material.node_tree)
            for node in material.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image is not None:
                    image = node.image.copy()
                    _clear_custom_properties(image)
                    _mark(image, practice.owner_id, practice.attempt_id, "model-image")
                    image.pack()
                    node.image = image
        clone.data.materials[index] = material
    practice.scene.collection.objects.link(clone)
    return clone


def import_training_model(context: bpy.types.Context, practice: JourneyScene, path: str | Path,
                          *, task_id: str, expected_sha256: str) -> tuple[str, ...]:
    """Import in a temporary scene, then copy and validate before retaining anything."""
    _main_thread()
    artifact = inspect_model(path)
    if not task_id or artifact.sha256 != expected_sha256:
        raise JourneySceneError("The model no longer matches the result approved for this task")
    scene = practice.ensure()
    validate_scene(scene, practice.owner_id, practice.attempt_id)
    if context.window is None or context.window.scene != scene:
        raise JourneySceneError("Return to this practice scene before importing its model")
    existing = [obj for obj in scene.objects if obj.get(MODEL_TASK_PROP) == task_id]
    if existing:
        if any(obj.get(MODEL_HASH_PROP) != artifact.sha256 for obj in existing):
            raise JourneySceneError("This task already imported a different model result")
        validate_scene(scene, practice.owner_id, practice.attempt_id)
        return tuple(str(obj[OBJECT_ID_PROP]) for obj in existing)
    before = {block.as_pointer() for collection in _data_collections() for block in collection}
    window, layer = context.window, context.window.view_layer
    selected = tuple(obj for obj in layer.objects if obj.select_get(view_layer=layer))
    active = layer.objects.active
    staging = bpy.data.scenes.new("Training model import · temporary")
    retained: set[int] = set()
    imported: list[bpy.types.Object] = []
    succeeded = False
    try:
        window.scene = staging
        with context.temp_override(window=window, scene=staging, view_layer=staging.view_layers[0]):
            result = bpy.ops.import_scene.gltf(filepath=artifact.path, import_pack_images=True)
        if result != {"FINISHED"}:
            raise JourneySceneError("The model could not be imported")
        meshes = [obj for obj in staging.objects if obj.type == "MESH"]
        if not 1 <= len(meshes) <= 32 or sum(len(obj.data.vertices) for obj in meshes) > 600000:
            raise JourneySceneError("The downloaded model exceeds the training mesh limits")
        # The importer must never reuse mutable user data or link into another scene.
        if any(obj.as_pointer() in before or obj.data.as_pointer() in before or tuple(obj.users_scene) != (staging,) for obj in meshes):
            raise JourneySceneError("The model importer unexpectedly reused existing scene data")
        for source in meshes:
            imported.append(_copy_model_mesh(source, practice, task_id, artifact.sha256))
        window.scene, window.view_layer = scene, layer
        for view_layer in scene.view_layers:
            view_layer.update()
        validate_scene(scene, practice.owner_id, practice.attempt_id)
        retained = {block.as_pointer() for block in _new_blocks(before)
                    if block.get(OWNER_PROP) == practice.owner_id and block.get(ATTEMPT_PROP) == practice.attempt_id}
        succeeded = True
        return tuple(str(obj[OBJECT_ID_PROP]) for obj in imported)
    finally:
        window.scene, window.view_layer = scene, layer
        # Remove staging and all resources produced by a failed import. Existing
        # objects and datablocks are excluded by identity, including on rollback.
        discard = {block.as_pointer() for block in _new_blocks(before)} - (retained if succeeded else set())
        _remove_blocks(discard)
        for obj in layer.objects:
            obj.select_set(obj in selected, view_layer=layer)
        layer.objects.active = active
