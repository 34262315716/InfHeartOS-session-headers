"""Owned street-corner practice data, mutated only on Blender's main thread.

A practice Scene is an ownership boundary for these explicitly bounded actions,
not a Python sandbox. Every write validates objects and their mutable resources.
No operation here submits generation, executes arbitrary code, or saves the
user's current project in place.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import threading
from typing import TypeAlias
from uuid import uuid4

import bpy
from idprop.types import IDPropertyGroup
from mathutils import Quaternion, Vector

from .primitive_geometry import SHAPES, Vector3, primitive_geometry, vector3

OWNER_PROP = "iho_training_owner"
ATTEMPT_PROP = "iho_training_attempt"
ROLE_PROP = "iho_training_role"
SCENE_ID_PROP = "iho_training_scene_id"
OBJECT_ID_PROP = "iho_training_object_id"
BASE_SCALE_PROP = "iho_training_base_scale"
PRIMITIVE_REQUEST_PROP = "iho_training_primitive_request"
PRIMITIVE_FINGERPRINT_PROP = "iho_training_primitive_fingerprint"
SCENE_ROLE = "journey-practice"
STATIC_MATERIAL_NODES = frozenset({"BSDF_PRINCIPLED", "OUTPUT_MATERIAL", "TEX_IMAGE",
    "NORMAL_MAP", "SEPARATE_COLOR", "MATH", "MIX", "MIX_RGB", "VALUE", "RGB",
    "UV_MAP", "MAPPING", "TEX_COORD", "VECTOR_MATH", "CLAMP"})
JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


class JourneySceneError(ValueError):
    """Practice scope is invalid; no mutation is permitted."""


@dataclass(frozen=True)
class _View:
    space: bpy.types.SpaceView3D
    rotation: tuple[float, float, float, float]
    location: tuple[float, float, float]
    distance: float
    perspective: str
    color_type: str
    shading_type: str
    use_scene_world: bool
    use_scene_lights: bool


@dataclass
class _Visit:
    window: bpy.types.Window
    source_scene: bpy.types.Scene
    source_layer: bpy.types.ViewLayer
    selected: tuple[bpy.types.Object, ...]
    active: bpy.types.Object | None
    views: tuple[_View, ...]


def _main_thread() -> None:
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Training scene actions require Blender's main thread")


def _mark(block: bpy.types.ID, owner_id: str, attempt_id: str, role: str) -> None:
    block[OWNER_PROP], block[ATTEMPT_PROP], block[ROLE_PROP] = owner_id, attempt_id, role


def _data_collections() -> tuple:
    return (bpy.data.scenes, bpy.data.objects, bpy.data.collections, bpy.data.meshes,
            bpy.data.materials, bpy.data.images, bpy.data.worlds, bpy.data.cameras,
            bpy.data.lights, bpy.data.node_groups)


def _discard_new_ids(before: set[int]) -> None:
    for collection in _data_collections():
        for block in tuple(collection):
            if block.as_pointer() not in before:
                collection.remove(block, do_unlink=True)


def _clear_custom_properties(block: bpy.types.ID) -> None:
    for key in tuple(block.keys()):
        del block[key]


def _copyable_mesh(obj: bpy.types.Object) -> None:
    if (obj.type != "MESH" or obj.mode != "OBJECT" or obj.parent is not None or obj.constraints
            or obj.instance_type != "NONE" or obj.library is not None or obj.override_library is not None
            or obj.animation_data is not None or obj.data.animation_data is not None
            or obj.data.shape_keys is not None or len(obj.data.vertices) > 200000
            or any(slot.link != "DATA" for slot in obj.material_slots)
            or any(modifier.type != "BEVEL" for modifier in obj.modifiers)):
        raise JourneySceneError("Training copies support static meshes in Object Mode with data-linked materials, without parents, constraints, animation or modifiers other than Bevel")
    for material in obj.data.materials:
        if material is None:
            continue
        if material.library is not None or material.animation_data is not None:
            raise JourneySceneError("Linked or animated materials cannot be copied into this training")
        if material.use_nodes and material.node_tree is not None:
            if material.node_tree.animation_data is not None:
                raise JourneySceneError("Animated material nodes cannot be copied into this training")
            for node in material.node_tree.nodes:
                if node.type not in STATIC_MATERIAL_NODES:
                    raise JourneySceneError("Training copies support Principled materials and image textures; simplify this material first")
                if node.type == "TEX_IMAGE" and node.image is not None and (
                        node.image.library is not None or node.image.animation_data is not None
                        or node.image.source not in {"FILE", "GENERATED"}):
                    raise JourneySceneError("Training copies support static local image textures only")


def _owned(block: bpy.types.ID, owner_id: str, attempt_id: str) -> None:
    if block.library is not None or block.override_library is not None or block.get(OWNER_PROP) != owner_id or block.get(ATTEMPT_PROP) != attempt_id:
        raise JourneySceneError("This resource does not belong to the active practice attempt")
    if "animation_data" in block.bl_rna.properties and block.animation_data is not None:
        raise JourneySceneError("Animated or driven resources are not supported in bounded practice")
    groups: list[bpy.types.ID | IDPropertyGroup] = [block]
    while groups:
        for value in groups.pop().values():
            if isinstance(value, bpy.types.ID):
                raise JourneySceneError("Linked custom properties are outside the practice scope")
            if isinstance(value, IDPropertyGroup):
                groups.append(value)


def _material_resources(material: bpy.types.Material, owner_id: str, attempt_id: str) -> None:
    _owned(material, owner_id, attempt_id)
    if material.use_nodes and material.node_tree is not None:
        tree = material.node_tree
        if tree.animation_data is not None:
            raise JourneySceneError("Driven material nodes are outside the practice scope")
        for node in tree.nodes:
            if node.type not in STATIC_MATERIAL_NODES:
                raise JourneySceneError("External material nodes are outside the practice scope")
            if node.type == "TEX_IMAGE" and node.image is not None:
                _owned(node.image, owner_id, attempt_id)
                if not node.image.packed_file:
                    raise JourneySceneError("Practice image resources must be packed")
            if node.type in {"TEX_ENVIRONMENT", "SCRIPT"}:
                raise JourneySceneError("External material resources are outside the practice scope")


def validate_object(scene: bpy.types.Scene, obj: bpy.types.Object, owner_id: str, attempt_id: str) -> None:
    """Reject shared data, links, constraints, and dependencies before a write."""
    _main_thread()
    _owned(obj, owner_id, attempt_id)
    if obj.name not in scene.objects or tuple(obj.users_scene) != (scene,):
        raise JourneySceneError("Practice objects cannot be shared with another Scene")
    if obj.parent is not None or obj.constraints or obj.instance_type != "NONE":
        raise JourneySceneError("Parented, constrained, or instanced objects are outside practice scope")
    if obj.type not in {"MESH", "LIGHT", "CAMERA"} or obj.data is None:
        raise JourneySceneError("Unsupported practice object type")
    _owned(obj.data, owner_id, attempt_id)
    if obj.data.users != 1:
        raise JourneySceneError("Practice geometry cannot share mutable data")
    if obj.type == "MESH":
        if any(slot.link != "DATA" for slot in obj.material_slots):
            raise JourneySceneError("Object-linked material overrides are outside the practice scope")
        if obj.data.shape_keys is not None:
            raise JourneySceneError("Shape keys are outside the practice scope")
        for modifier in obj.modifiers:
            if modifier.type != "BEVEL":
                raise JourneySceneError("External modifiers are outside the practice scope")
        for material in obj.data.materials:
            if material is not None:
                _material_resources(material, owner_id, attempt_id)
                for other in bpy.data.objects:
                    if other.type == "MESH" and any(slot == material for slot in other.data.materials):
                        if (other.get(OWNER_PROP) != owner_id or other.get(ATTEMPT_PROP) != attempt_id
                                or tuple(other.users_scene) != (scene,)):
                            raise JourneySceneError("Practice materials cannot be shared with user objects")
    if obj.type == "CAMERA" and obj.data.dof.focus_object is not None:
        raise JourneySceneError("External camera targets are outside the practice scope")
    if obj.type == "CAMERA" and obj.data.background_images:
        raise JourneySceneError("Camera background resources are outside the practice scope")


def validate_scene(scene: bpy.types.Scene, owner_id: str, attempt_id: str) -> None:
    _main_thread()
    if not owner_id or not attempt_id:
        raise JourneySceneError("Missing practice ownership")
    _owned(scene, owner_id, attempt_id)
    if scene.get(ROLE_PROP) != SCENE_ROLE or not scene.get(SCENE_ID_PROP):
        raise JourneySceneError("The selected Scene is not a practice scene")
    if scene.sequence_editor is not None or scene.compositing_node_group is not None:
        raise JourneySceneError("Sequencer and compositor data are outside the practice scope")
    if scene.collection.children:
        raise JourneySceneError("Nested collections are outside the practice scope")
    _owned(scene.collection, owner_id, attempt_id)
    if any(layer.material_override is not None for layer in scene.view_layers):
        raise JourneySceneError("Material overrides are outside the practice scope")
    if scene.world is not None:
        _owned(scene.world, owner_id, attempt_id)
        if scene.world.users != 1:
            raise JourneySceneError("Shared worlds are outside the practice scope")
        tree = scene.world.node_tree
        if tree is not None and (tree.animation_data is not None or any(
                node.type not in {"BACKGROUND", "OUTPUT_WORLD"} for node in tree.nodes)):
            raise JourneySceneError("External world resources are outside the practice scope")
    for obj in scene.objects:
        validate_object(scene, obj, owner_id, attempt_id)
    if scene.camera is not None and scene.camera.name not in scene.objects:
        raise JourneySceneError("The practice camera is outside its Scene")


def _resolve(owner_id: str, attempt_id: str, scene_id: str) -> bpy.types.Scene:
    _main_thread()
    candidates = [scene for scene in bpy.data.scenes
                  if scene.get(SCENE_ID_PROP) == scene_id and scene.get(OWNER_PROP) == owner_id
                  and scene.get(ATTEMPT_PROP) == attempt_id]
    if len(candidates) != 1:
        raise JourneySceneError("The practice scene identity is missing or ambiguous")
    validate_scene(candidates[0], owner_id, attempt_id)
    return candidates[0]


def _object_snapshot(obj: bpy.types.Object) -> dict[str, JsonValue]:
    return dict(id=str(obj.get(OBJECT_ID_PROP, "")), name=obj.name, role=str(obj.get(ROLE_PROP, "")),
                type=obj.type, location=list(obj.location), rotation=list(obj.rotation_euler),
                scale=list(obj.scale), dimensions=list(obj.dimensions))


def inspect_scene(owner_id: str, attempt_id: str, scene_id: str) -> dict[str, JsonValue]:
    scene = _resolve(owner_id, attempt_id, scene_id)
    return dict(scene_id=scene_id, owner_id=owner_id, attempt_id=attempt_id,
                objects=[_object_snapshot(obj) for obj in scene.objects])


def _material(owner_id: str, attempt_id: str, name: str,
              color: tuple[float, float, float, float]) -> bpy.types.Material:
    material = bpy.data.materials.new(f"Training · {name}")
    _mark(material, owner_id, attempt_id, "material")
    material.diffuse_color = color
    material.use_nodes = True
    shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Roughness"].default_value = .65
    return material


def _box(scene: bpy.types.Scene, owner: str, attempt: str, role: str,
         position: tuple[float, float, float], size: tuple[float, float, float],
         color: tuple[float, float, float, float]) -> bpy.types.Object:
    x, y, z = (value / 2 for value in size)
    mesh = bpy.data.meshes.new(f"Training · {role}")
    _mark(mesh, owner, attempt, role)
    mesh.from_pydata([(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)], [],
                     [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
    mesh.update()
    obj = bpy.data.objects.new(f"Practice · {role}", mesh)
    _mark(obj, owner, attempt, role)
    obj[OBJECT_ID_PROP] = uuid4().hex
    obj[BASE_SCALE_PROP] = [1.0, 1.0, 1.0]
    obj.location = position
    mesh.materials.append(_material(owner, attempt, role, color))
    bevel = obj.modifiers.new("Soft edges", "BEVEL")
    bevel.width, bevel.segments = .025, 2
    scene.collection.objects.link(obj)
    return obj


def create_blocks(owner_id: str, attempt_id: str, scene_id: str,
                  stage: str = "blockout", *, request_id: str = "") -> dict[str, JsonValue]:
    """Idempotent creation: existing complete practice blocks are never duplicated."""
    scene = _resolve(owner_id, attempt_id, scene_id)
    if stage not in {"blockout", "day", "night", "oversized"}:
        raise JourneySceneError("Unknown practice storefront stage")
    roles = {str(obj.get(ROLE_PROP)) for obj in scene.objects}
    required = {"body", "awning", "sign", "door", "window", "platform"}
    if required & roles:
        if not required.issubset(roles):
            raise JourneySceneError("The existing storefront is incomplete; restore its checkpoint")
        return inspect_scene(owner_id, attempt_id, scene_id)
    gray = stage == "blockout"
    body = (.52,.55,.57,1) if gray else (.60,.68,.61,1)
    dark = (.20,.22,.24,1) if gray else (.035,.06,.075,1)
    accent = (.66,.68,.70,1) if gray else (.85,.30,.12,1)
    _box(scene,owner_id,attempt_id,"platform",(0,0,-.15),(7,5,.3),dark)
    _box(scene,owner_id,attempt_id,"body",(0,.45,1.6),(4.8,2.8,3.2),body)
    _box(scene,owner_id,attempt_id,"awning",(0,-1.25,2.45),(5.1,1.15,.23),accent)
    sign = _box(scene,owner_id,attempt_id,"sign",(0,-1.00,3.02),(3.8,.20,.65),dark)
    _box(scene,owner_id,attempt_id,"door",(-1.35,-.975,1.05),(1,.12,2.1),dark)
    _box(scene,owner_id,attempt_id,"window",(.8,-.975,1.35),(2.1,.12,1.35),(.22,.55,.58,1) if not gray else body)
    _box(scene,owner_id,attempt_id,"record-display",(.8,-1.15,.43),(1.9,.35,.65),accent)
    if stage == "oversized":
        sign.scale = (1.55, 1.0, 1.55)
    if stage == "night":
        scene.world.color = (.025,.035,.07)
    bpy.context.view_layer.update()
    return inspect_scene(owner_id, attempt_id, scene_id)


def adjust_sign(owner_id: str, attempt_id: str, scene_id: str, scale: float = 1.0, *,
                target_object_id: str = "", request_id: str = "") -> dict[str, JsonValue]:
    """Set an absolute sign scale; retries cannot repeatedly shrink the object."""
    scene = _resolve(owner_id, attempt_id, scene_id)
    if not math.isfinite(scale) or not .35 <= scale <= 1.75:
        raise JourneySceneError("Sign scale must be between 0.35 and 1.75")
    signs = [obj for obj in scene.objects if obj.get(ROLE_PROP) == "sign"]
    if len(signs) != 1:
        raise JourneySceneError("The practice sign is missing or ambiguous")
    sign = signs[0]
    if not target_object_id or sign.get(OBJECT_ID_PROP) != target_object_id:
        raise JourneySceneError("The requested object is not the practice sign")
    sign.scale = (scale, 1.0, scale)
    bpy.context.view_layer.update()
    result = inspect_scene(owner_id, attempt_id, scene_id)
    result["modified_object_id"] = target_object_id
    return result


def create_primitive(owner_id: str, attempt_id: str, scene_id: str, *, shape: str,
                     name: str, dimensions: Vector3, location: Vector3,
                     request_id: str) -> dict[str, JsonValue]:
    scene = _resolve(owner_id, attempt_id, scene_id)
    dimensions, location = vector3(dimensions, .05, 20), vector3(location, -50, 50)
    if (shape not in SHAPES or not isinstance(name, str) or not 1 <= len(name.strip()) <= 64
            or any(ord(char) < 32 for char in name)
            or not isinstance(request_id, str) or not 1 <= len(request_id) <= 128):
        raise JourneySceneError("Choose a supported primitive and a short display name")
    fingerprint = json.dumps([shape, name, dimensions, location], ensure_ascii=False)
    existing = [obj for obj in scene.objects if obj.get(PRIMITIVE_REQUEST_PROP) == request_id]
    if existing:
        if len(existing) != 1 or existing[0].get(PRIMITIVE_FINGERPRINT_PROP) != fingerprint:
            raise JourneySceneError("This primitive request already has different arguments")
        result = inspect_scene(owner_id, attempt_id, scene_id)
        result["created_object_id"] = str(existing[0][OBJECT_ID_PROP])
        return result
    if sum(obj.get(ROLE_PROP) == "primitive" for obj in scene.objects) >= 32:
        raise JourneySceneError("This practice scene already contains 32 training primitives")
    vertices, faces = primitive_geometry(shape, dimensions)
    mesh = bpy.data.meshes.new(f"Training · {name}")
    _mark(mesh, owner_id, attempt_id, "primitive")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(f"Practice · {name}", mesh)
    _mark(obj, owner_id, attempt_id, "primitive")
    obj[OBJECT_ID_PROP], obj[BASE_SCALE_PROP] = uuid4().hex, [1., 1., 1.]
    obj[PRIMITIVE_REQUEST_PROP], obj[PRIMITIVE_FINGERPRINT_PROP] = request_id, fingerprint
    obj.location = location
    scene.collection.objects.link(obj)
    for layer in scene.view_layers:
        layer.update()
    result = inspect_scene(owner_id, attempt_id, scene_id)
    result["created_object_id"] = str(obj[OBJECT_ID_PROP])
    return result


def transform_object(owner_id: str, attempt_id: str, scene_id: str, *, target_object_id: str,
                     location: Vector3, rotation: Vector3, scale: Vector3) -> dict[str, JsonValue]:
    scene = _resolve(owner_id, attempt_id, scene_id)
    location, rotation, scale = vector3(location, -50, 50), vector3(rotation, -math.tau, math.tau), vector3(scale, .1, 10)
    targets = [obj for obj in scene.objects if obj.get(OBJECT_ID_PROP) == target_object_id and obj.type == "MESH"]
    if len(targets) != 1:
        raise JourneySceneError("Inspect and choose exactly one owned mesh object")
    obj = targets[0]
    if obj.data.vertices and any(max(abs(vertex.co[axis]) for vertex in obj.data.vertices) * scale[axis] > 100
                                 for axis in range(3)):
        raise JourneySceneError("The requested mesh size exceeds the training limits")
    obj.location, obj.rotation_euler, obj.scale = location, rotation, scale
    for layer in scene.view_layers:
        layer.update()
    result = inspect_scene(owner_id, attempt_id, scene_id)
    result["modified_object_id"] = target_object_id
    return result


class JourneyScene:
    def __init__(self, owner_id: str, attempt_id: str, *, scene_id: str = "", manual: bool = False) -> None:
        if not owner_id or not attempt_id:
            raise JourneySceneError("Missing practice identity")
        self.owner_id, self.attempt_id, self.scene_id = owner_id, attempt_id, scene_id
        # Native lessons may contain learner-created curves, nodes and other
        # unmarked resources. Reading/checkpointing them does not grant the
        # bounded training tools permission to mutate them.
        self.manual = manual
        self.scene: bpy.types.Scene | None = None
        self._visit: _Visit | None = None

    def _validate_read(self, scene: bpy.types.Scene) -> None:
        if not self.manual:
            validate_scene(scene, self.owner_id, self.attempt_id)
            return
        _main_thread()
        _owned(scene, self.owner_id, self.attempt_id)
        _owned(scene.collection, self.owner_id, self.attempt_id)
        if scene.get(ROLE_PROP) != SCENE_ROLE or not scene.get(SCENE_ID_PROP):
            raise JourneySceneError("The selected Scene is not a practice scene")

    def _editable_scene(self) -> bpy.types.Scene:
        scene = self.ensure()
        validate_scene(scene, self.owner_id, self.attempt_id)
        return scene

    def import_checkpoint(self, path: str | Path) -> bpy.types.Scene:
        """Append a previous owned practice before enter; create new ownership throughout."""
        _main_thread()
        if self.scene is not None or self.scene_id or self._visit is not None:
            raise JourneySceneError("Import the preceding practice before opening the new training scene")
        source = Path(path)
        if not source.is_file() or source.stat().st_size > 1024 * 1024:
            raise JourneySceneError("The previous practice checkpoint is unavailable")
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or any(not isinstance(payload.get(key), str) or not payload[key]
                for key in ("scene_id", "owner_id", "attempt_id")):
            raise JourneySceneError("The previous practice checkpoint has invalid ownership")
        project = source.with_suffix(".blend")
        if not project.is_file():
            raise JourneySceneError("The previous editable practice is unavailable")
        before = {block.as_pointer() for collection in _data_collections() for block in collection}
        try:
            with bpy.data.libraries.load(str(project), link=False) as (available, loaded):
                if len(available.scenes) != 1:
                    raise JourneySceneError("A practice checkpoint must contain exactly one scene")
                loaded.scenes = available.scenes
            scene = loaded.scenes[0]
            if scene is None or scene.get(SCENE_ID_PROP) != payload["scene_id"]:
                raise JourneySceneError("The previous practice scene identity does not match")
            validate_scene(scene, payload["owner_id"], payload["attempt_id"])
            for collection in _data_collections():
                for block in collection:
                    if block.as_pointer() not in before and block.get(OWNER_PROP) == payload["owner_id"]:
                        if block.get(ATTEMPT_PROP) != payload["attempt_id"]:
                            raise JourneySceneError("The previous checkpoint contains mixed practice ownership")
                        _mark(block, self.owner_id, self.attempt_id, str(block.get(ROLE_PROP, "")))
                        # These copied UUIDs identify the old reference sources;
                        # the ordinary reference index allocates fresh ones.
                        for key in ("bas_space_uuid", "bas_space_object_uuid", "bas_local_reference_material_uuid",
                                    "bas_local_reference_image_uuid", "bas_local_reference_mesh_uuid"):
                            if key in block:
                                del block[key]
            # A Scene's master collection is not always enumerated in bpy.data.collections.
            if scene.collection.as_pointer() in before:
                raise JourneySceneError("The appended practice unexpectedly shares a collection")
            _mark(scene.collection, self.owner_id, self.attempt_id, "collection")
            new_id = uuid4().hex
            scene[SCENE_ID_PROP] = new_id
            for obj in scene.objects:
                if obj.as_pointer() in before or obj.data.as_pointer() in before:
                    raise JourneySceneError("The appended practice unexpectedly shares user data")
                obj[OBJECT_ID_PROP] = uuid4().hex
                for key in (PRIMITIVE_REQUEST_PROP, PRIMITIVE_FINGERPRINT_PROP):
                    if key in obj:
                        del obj[key]
            validate_scene(scene, self.owner_id, self.attempt_id)
            if scene.camera is not None:
                for layer in scene.view_layers:
                    scene.camera.hide_set(True, view_layer=layer)
            self.scene, self.scene_id = scene, new_id
            return scene
        except Exception:
            _discard_new_ids(before)
            raise

    def copy_selected(self, objects: tuple[bpy.types.Object, ...]) -> tuple[bpy.types.Object, ...]:
        """Deep-copy supported user meshes; failures remove only newly created resources."""
        _main_thread()
        if not objects or len(objects) > 32 or len({obj.as_pointer() for obj in objects}) != len(objects):
            raise JourneySceneError("Choose one to 32 static mesh objects for this practice")
        for obj in objects:
            _copyable_mesh(obj)
        scene = self._editable_scene()
        if any(obj.get(ROLE_PROP) == "target" for obj in scene.objects):
            raise JourneySceneError("This practice already has a copied target")
        before = {block.as_pointer() for collection in _data_collections() for block in collection}
        copied: list[bpy.types.Object] = []
        try:
            for index, source in enumerate(objects):
                role = "target" if index == 0 else f"target-{index + 1}"
                clone = source.copy()
                _clear_custom_properties(clone)
                clone.data = source.data.copy()
                _clear_custom_properties(clone.data)
                _mark(clone, self.owner_id, self.attempt_id, role)
                _mark(clone.data, self.owner_id, self.attempt_id, role)
                clone[OBJECT_ID_PROP], clone[BASE_SCALE_PROP] = uuid4().hex, list(source.scale)
                clone.matrix_world = source.matrix_world.copy()
                for material_index, original in enumerate(source.data.materials):
                    if original is None:
                        continue
                    material = original.copy()
                    _clear_custom_properties(material)
                    _mark(material, self.owner_id, self.attempt_id, "material")
                    if material.use_nodes and material.node_tree is not None:
                        _clear_custom_properties(material.node_tree)
                        for node in material.node_tree.nodes:
                            if node.type == "TEX_IMAGE" and node.image is not None:
                                image = node.image.copy()
                                _clear_custom_properties(image)
                                _mark(image, self.owner_id, self.attempt_id, "copied-image")
                                image.pack()
                                node.image = image
                    clone.data.materials[material_index] = material
                scene.collection.objects.link(clone)
                copied.append(clone)
            validate_scene(scene, self.owner_id, self.attempt_id)
            return tuple(copied)
        except Exception:
            _discard_new_ids(before)
            raise

    def ensure(self) -> bpy.types.Scene:
        _main_thread()
        if self.scene_id:
            candidates = [scene for scene in bpy.data.scenes
                          if scene.get(SCENE_ID_PROP) == self.scene_id
                          and scene.get(OWNER_PROP) == self.owner_id
                          and scene.get(ATTEMPT_PROP) == self.attempt_id]
            if len(candidates) != 1:
                raise JourneySceneError("The practice scene identity is missing or ambiguous")
            self._validate_read(candidates[0])
            self.scene = candidates[0]
            return self.scene
        existing = [scene for scene in bpy.data.scenes if scene.get(OWNER_PROP) == self.owner_id
                    and scene.get(ATTEMPT_PROP) == self.attempt_id and scene.get(ROLE_PROP) == SCENE_ROLE]
        if len(existing) > 1:
            raise JourneySceneError("The practice scene identity is ambiguous")
        if existing:
            self._validate_read(existing[0])
            self.scene, self.scene_id = existing[0], str(existing[0][SCENE_ID_PROP])
            return self.scene
        scene = bpy.data.scenes.new("InfHeartOS · Street corner practice")
        _mark(scene, self.owner_id, self.attempt_id, SCENE_ROLE)
        _mark(scene.collection, self.owner_id, self.attempt_id, "collection")
        self.scene_id = uuid4().hex
        scene[SCENE_ID_PROP] = self.scene_id
        world = bpy.data.worlds.new("Training · world")
        _mark(world, self.owner_id, self.attempt_id, "world")
        world.color = (.12,.15,.20)
        scene.world = world
        camera_data = bpy.data.cameras.new("Training · camera")
        _mark(camera_data, self.owner_id, self.attempt_id, "camera")
        camera = bpy.data.objects.new("Training · camera", camera_data)
        _mark(camera, self.owner_id, self.attempt_id, "camera")
        camera[OBJECT_ID_PROP] = uuid4().hex
        camera.location = (8,-12,8)
        camera.rotation_euler = (Vector((0,0,1.3))-camera.location).to_track_quat("-Z","Y").to_euler()
        camera_data.type, camera_data.ortho_scale = "ORTHO", 9.0
        scene.collection.objects.link(camera)
        scene.camera = camera
        for layer in scene.view_layers:
            layer.update()
            camera.hide_set(True, view_layer=layer)
        # The existing image-board preview requires material-preview support.
        # Exports temporarily use Workbench below for a fast offline preview.
        scene.render.engine = "BLENDER_EEVEE"
        # Blender 5.x exposes the compositor through an explicit node group.
        scene.compositing_node_group = None
        scene.display.shading.light = "STUDIO"
        # Workbench uses material colors for meshes without active textures and
        # the packed illustration for sample boards.
        scene.display.shading.color_type = "TEXTURE"
        scene.display.shading.show_shadows = True
        scene.display.shading.show_cavity = True
        scene.display.shading.background_type = "WORLD"
        scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 1200, 800, 100
        self.scene = scene
        validate_scene(scene, self.owner_id, self.attempt_id)
        return scene

    def enter(self, context: bpy.types.Context) -> bpy.types.Scene:
        _main_thread()
        if context.window is None or context.mode != "OBJECT":
            raise JourneySceneError("Open a 3D View in Object Mode to start practice")
        scene = self.ensure()
        if self._visit is not None:
            if self._visit.window != context.window or context.window.scene != scene:
                raise JourneySceneError("The practice context changed; leave it before continuing")
            return scene
        window, layer = context.window, context.window.view_layer
        views: list[_View] = []
        for area in window.screen.areas:
            if area.type == "VIEW_3D" and area.spaces.active.region_3d is not None:
                space, region = area.spaces.active, area.spaces.active.region_3d
                views.append(_View(space, tuple(region.view_rotation), tuple(region.view_location),
                                   region.view_distance, region.view_perspective, space.shading.color_type,
                                   space.shading.type, space.shading.use_scene_world,
                                   space.shading.use_scene_lights))
        self._visit = _Visit(window, window.scene, layer,
                             tuple(obj for obj in layer.objects if obj.select_get(view_layer=layer)),
                             layer.objects.active, tuple(views))
        window.scene = scene
        for view in views:
            region = view.space.region_3d
            if scene.camera is not None:
                region.view_rotation = scene.camera.rotation_euler.to_quaternion()
            region.view_location, region.view_distance, region.view_perspective = (0,0,1.4), 11, "ORTHO"
            view.space.shading.color_type = "TEXTURE"
            view.space.shading.type = "MATERIAL"
            view.space.shading.use_scene_world = False
            view.space.shading.use_scene_lights = False
        return scene

    def create_storefront(self, stage: str = "blockout") -> dict[str, JsonValue]:
        self.ensure()
        return create_blocks(self.owner_id, self.attempt_id, self.scene_id, stage)

    def add_sample(self, path: str | Path) -> bpy.types.Object:
        scene = self._editable_scene()
        existing = [obj for obj in scene.objects if obj.get(ROLE_PROP) == "sample"]
        if existing:
            return existing[0]
        source = Path(path)
        if not source.is_file() or source.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            raise JourneySceneError("The local training image is unavailable")
        image = bpy.data.images.load(str(source), check_existing=False)
        _mark(image, self.owner_id, self.attempt_id, "sample-image")
        image.pack()
        width, height = image.size
        board = _box(scene,self.owner_id,self.attempt_id,"sample",(0,-1.4,2),(4,.05,4*height/max(width,1)),(.8,.8,.8,1))
        material = board.data.materials[0]
        texture = material.node_tree.nodes.new("ShaderNodeTexImage")
        texture.image = image
        shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
        material.node_tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
        material.node_tree.nodes.active = texture
        if "blender_ai_studio_property" in board.bl_rna.properties:
            board.blender_ai_studio_property.canvas_type = "IMAGE"
        board["iho_training_sample_path"] = str(source)
        # Box front loops receive explicit UVs, all other faces harmlessly repeat.
        uv = board.data.uv_layers.new(name="UVMap")
        for polygon in board.data.polygons:
            for index, coordinate in zip(polygon.loop_indices, ((0,0),(1,0),(1,1),(0,1))):
                uv.data[index].uv = coordinate
        validate_scene(scene, self.owner_id, self.attempt_id)
        return board

    def object_for_role(self, role: str) -> bpy.types.Object:
        scene = self.ensure()
        objects = [obj for obj in scene.objects if obj.get(ROLE_PROP) == role]
        if len(objects) != 1:
            raise JourneySceneError("The requested practice object is unavailable")
        return objects[0]

    def object_for_id(self, object_id: str) -> bpy.types.Object:
        objects = [obj for obj in self.ensure().objects if obj.get(OBJECT_ID_PROP) == object_id]
        if len(objects) != 1:
            raise JourneySceneError("The requested practice object is unavailable")
        return objects[0]

    def select_and_focus(self, context: bpy.types.Context, role: str = "", *, focus: bool = True,
                         object_id: str = "") -> bpy.types.Object:
        scene = self.ensure()
        if context.window is None or context.window.scene != scene or context.mode != "OBJECT":
            raise JourneySceneError("Return to the practice scene in Object Mode first")
        obj = self.object_for_id(object_id) if object_id else self.object_for_role(role)
        layer = context.window.view_layer
        for item in layer.objects:
            item.select_set(item == obj, view_layer=layer)
        layer.objects.active = obj
        if focus:
            layer.update()
            for area in context.window.screen.areas:
                if area.type == "VIEW_3D" and area.spaces.active.region_3d is not None:
                    region = area.spaces.active.region_3d
                    region.view_location = obj.matrix_world.translation
                    region.view_distance = max(3.0, max(obj.dimensions)*2.0)
        return obj

    def adjust_sign(self, scale: float = 1.0) -> dict[str, JsonValue]:
        sign = self.object_for_role("sign")
        return adjust_sign(self.owner_id,self.attempt_id,self.scene_id,scale,
                           target_object_id=str(sign[OBJECT_ID_PROP]))

    def snapshot(self) -> dict[str, JsonValue]:
        scene = self.ensure()
        snapshot: dict[str, JsonValue] = dict(
            scene_id=self.scene_id, owner_id=self.owner_id, attempt_id=self.attempt_id,
            objects=[_object_snapshot(obj) for obj in scene.objects])
        if self.manual:
            snapshot["manual"] = True
        return snapshot

    def save_checkpoint(self, path: str | Path) -> Path:
        snapshot = self.snapshot()
        target = Path(path)
        target.parent.mkdir(parents=True,exist_ok=True)
        self.export_project(target.with_suffix(".blend"), overwrite=True)
        temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(json.dumps(snapshot,ensure_ascii=False,allow_nan=False),encoding="utf-8")
            os.replace(temporary,target)
        finally:
            temporary.unlink(missing_ok=True)
        return target

    def reopen(self, path: str | Path) -> bpy.types.Scene:
        """Recover a persisted practice Scene without replacing the current file.

        This is an explicit local checkpoint recovery. It never starts or
        resubmits a service task and does not activate the imported Scene.
        """
        _main_thread()
        source = Path(path)
        if source.stat().st_size > 1024 * 1024:
            raise JourneySceneError("The practice checkpoint is too large")
        payload = json.loads(source.read_text(encoding="utf-8"))
        if (not isinstance(payload, dict) or payload.get("owner_id") != self.owner_id
                or payload.get("attempt_id") != self.attempt_id
                or not isinstance(payload.get("scene_id"), str) or not payload["scene_id"]
                or (self.scene_id and self.scene_id != payload["scene_id"])):
            raise JourneySceneError("This checkpoint belongs to another practice attempt")
        if payload.get("manual") and not self.manual:
            raise JourneySceneError("A manual practice checkpoint requires a manual lesson")
        scene_id = payload["scene_id"]
        existing = [scene for scene in bpy.data.scenes if scene.get(SCENE_ID_PROP) == scene_id]
        if existing:
            self.scene_id = scene_id
            return self.ensure()
        project = source.with_suffix(".blend")
        if not project.is_file():
            raise JourneySceneError("The saved practice scene is unavailable")
        # Native lessons can append curves, actions, and other ID types too.
        before = set(bpy.data.user_map())
        try:
            with bpy.data.libraries.load(str(project), link=False) as (available, loaded):
                if len(available.scenes) != 1:
                    raise JourneySceneError("The checkpoint must contain exactly one practice Scene")
                loaded.scenes = available.scenes
            if len(loaded.scenes) != 1 or loaded.scenes[0] is None:
                raise JourneySceneError("The saved practice scene could not be opened")
            scene = loaded.scenes[0]
            if scene.get(SCENE_ID_PROP) != scene_id:
                raise JourneySceneError("The saved scene identity does not match its checkpoint")
            self._validate_read(scene)
            if scene.camera is not None:
                for layer in scene.view_layers:
                    scene.camera.hide_set(True, view_layer=layer)
            self.scene_id, self.scene = scene_id, scene
            return scene
        except Exception:
            # Remove only IDs introduced by this append; unrelated orphan data
            # and current user work are deliberately left alone.
            bpy.data.batch_remove(set(bpy.data.user_map()) - before)
            raise

    def restore_checkpoint(self, path: str | Path) -> dict[str, JsonValue]:
        scene = self._editable_scene()
        source = Path(path)
        if source.stat().st_size > 1024*1024:
            raise JourneySceneError("The practice checkpoint is too large")
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload,dict) or any(payload.get(key) != value for key,value in
            (("scene_id",self.scene_id),("owner_id",self.owner_id),("attempt_id",self.attempt_id))):
            raise JourneySceneError("This checkpoint belongs to another practice attempt")
        rows = payload.get("objects")
        if not isinstance(rows,list):
            raise JourneySceneError("The checkpoint has no object records")
        objects = {str(obj.get(OBJECT_ID_PROP,"")):obj for obj in scene.objects}
        if len(rows) != len(objects):
            raise JourneySceneError("The practice objects changed; this checkpoint cannot be restored safely")
        changes: list[tuple[bpy.types.Object,list[float],list[float],list[float]]] = []
        seen: set[str] = set()
        for row in rows:
            if not isinstance(row,dict) or row.get("id") not in objects or row["id"] in seen:
                raise JourneySceneError("The checkpoint object identity is invalid")
            obj = objects[row["id"]]
            if row.get("role") != obj.get(ROLE_PROP):
                raise JourneySceneError("The checkpoint object role changed")
            values = [row.get(key) for key in ("location","rotation","scale")]
            if any(not isinstance(v,list) or len(v) != 3 or any(type(n) not in {int,float} or not math.isfinite(n) or abs(n)>10000 for n in v) for v in values):
                raise JourneySceneError("The checkpoint transform is invalid")
            seen.add(row["id"])
            changes.append((obj,*values))
        for obj,location,rotation,scale in changes:
            obj.location,obj.rotation_euler,obj.scale = location,rotation,scale
        bpy.context.view_layer.update()
        return self.snapshot()

    def export_preview(self, path: str | Path, *, overwrite: bool = False) -> Path:
        scene = self.ensure()
        target = Path(path)
        if target.suffix.lower() != ".png" or (target.exists() and not overwrite):
            raise JourneySceneError("Choose a new PNG path or confirm overwrite")
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary = target.with_name(f".{target.stem}.{uuid4().hex}.png")
        old_path, old_format, old_engine = scene.render.filepath, scene.render.image_settings.file_format, scene.render.engine
        try:
            scene.render.engine = "BLENDER_WORKBENCH"
            scene.render.filepath,scene.render.image_settings.file_format = str(temporary),"PNG"
            bpy.ops.render.render(write_still=True,scene=scene.name)
            if not temporary.is_file() or temporary.stat().st_size <= 8:
                raise JourneySceneError("The preview image could not be saved")
            os.replace(temporary,target)
        finally:
            scene.render.filepath,scene.render.image_settings.file_format = old_path,old_format
            scene.render.engine = old_engine
            temporary.unlink(missing_ok=True)
        return target

    def export_project(self, path: str | Path, *, overwrite: bool = False) -> Path:
        scene = self.ensure()
        target = Path(path)
        if target.suffix.lower() != ".blend" or (target.exists() and not overwrite):
            raise JourneySceneError("Choose a new blend path or confirm overwrite")
        if bpy.data.filepath and target.resolve() == Path(bpy.data.filepath).resolve():
            raise JourneySceneError("The practice export cannot replace your current project")
        target.parent.mkdir(parents=True,exist_ok=True)
        temporary = target.with_name(f".{target.stem}.{uuid4().hex}.blend")
        try:
            # libraries.write serializes Mesh datablocks, not the live BMesh.
            # Keep the learner in Edit Mode while flushing only this practice's
            # edited meshes; otherwise an accepted extrusion reopens as a cube.
            for obj in scene.objects:
                if obj.type == "MESH" and obj.mode == "EDIT":
                    if not obj.update_from_editmode():
                        raise JourneySceneError("The current mesh edit could not be synchronized for saving")
            # Write this one Scene's dependency graph; never call save_as_mainfile.
            bpy.data.libraries.write(str(temporary),{scene},path_remap="RELATIVE",fake_user=False,compress=True)
            if not temporary.is_file() or temporary.stat().st_size <= 12:
                raise JourneySceneError("The practice project could not be saved")
            os.replace(temporary,target)
        finally:
            temporary.unlink(missing_ok=True)
        return target

    def export(self, directory: str | Path) -> dict[str, str]:
        root = Path(directory)
        # Identity-specific names retain outputs from previous lesson attempts.
        stem = f"training-{self.attempt_id[:12]}"
        preview = self.export_preview(root / f"{stem}.png")
        project = self.export_project(root / f"{stem}.blend")
        return {"preview":str(preview),"project":str(project)}

    def leave(self, context: bpy.types.Context) -> bool:
        _main_thread()
        visit = self._visit
        if visit is None:
            return False
        try:
            if visit.window not in tuple(context.window_manager.windows) or visit.window.scene != self.scene:
                self._visit = None
                return False
            if any(obj.mode != "OBJECT" for obj in visit.window.view_layer.objects):
                raise JourneySceneError("Return to Object Mode before leaving practice")
            visit.source_scene.name
            visit.window.scene = visit.source_scene
            if visit.source_layer in tuple(visit.source_scene.view_layers):
                visit.window.view_layer = visit.source_layer
            layer = visit.window.view_layer
            valid = {obj.as_pointer() for obj in layer.objects}
            selected: set[int] = set()
            for obj in visit.selected:
                try:
                    if obj.as_pointer() in valid:
                        selected.add(obj.as_pointer())
                except ReferenceError:
                    continue
            for obj in layer.objects:
                obj.select_set(obj.as_pointer() in selected,view_layer=layer)
            try:
                layer.objects.active = visit.active if visit.active and visit.active.as_pointer() in valid else None
            except ReferenceError:
                layer.objects.active = None
            live_spaces = {space.as_pointer() for area in visit.window.screen.areas for space in area.spaces}
            for view in visit.views:
                try:
                    if view.space.as_pointer() not in live_spaces or view.space.region_3d is None:
                        continue
                    region = view.space.region_3d
                    region.view_rotation,region.view_location = Quaternion(view.rotation),view.location
                    region.view_distance,region.view_perspective = view.distance,view.perspective
                    view.space.shading.color_type = view.color_type
                    view.space.shading.type = view.shading_type
                    view.space.shading.use_scene_world = view.use_scene_world
                    view.space.shading.use_scene_lights = view.use_scene_lights
                except ReferenceError:
                    continue
            self._visit = None
            return True
        except ReferenceError:
            self._visit = None
            return False
