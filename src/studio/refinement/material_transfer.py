"""Freeze a scene material target and adopt only a verified candidate material."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import struct

import bpy
from idprop.types import IDPropertyGroup
import numpy as np

from . import versions
from .eligibility import static_structure_reason
from .material_surface import MaterialSurface, compare_surfaces
from ..core.model_import import _run_scene_importer
from ..core.retexture_request import MaterialTarget
from ..spaces.identity import IDENTITIES, MATERIAL_ID_PROP, OBJECT_ID_PROP, SCENE_ID_PROP, identity
from ..spaces.store import document_id
from ...utils.model_reference_render import _model_import_context


_APPLIED_VERSION = "bas_applied_material_version"


def applied_binding(obj: bpy.types.Object, current: MaterialTarget, owner: str) -> dict:
    binding = obj.get(_APPLIED_VERSION)
    if (isinstance(binding, IDPropertyGroup) and binding.get("owner") == owner
            and binding.get("object") == current.object_id and binding.get("document") == current.document_id
            and binding.get("scene") == current.scene_id and binding.get("geometry") == current.geometry
            and binding.get("material") == current.material):
        return binding.to_dict()
    return {}


def version_target(context: bpy.types.Context, quoted: MaterialTarget, owner: str) -> MaterialTarget:
    """Allow moving from a version we applied, while still detecting user edits to its shader or UV."""
    obj = target_object(context, quoted)
    current = capture_target(context, obj)
    if current == quoted:
        return current
    if current.geometry == quoted.geometry and applied_binding(obj, current, owner):
        return current
    raise ValueError("The model, UV map or material changed.")


def single_target(objects: Sequence[bpy.types.Object]) -> bpy.types.Object:
    meshes = {child for obj in objects for child in (obj, *obj.children_recursive) if child.type == "MESH"}
    if len(meshes) != 1:
        raise ValueError("Select one static mesh to retexture")
    return meshes.pop()


def _slot_signature(obj: bpy.types.Object) -> str:
    """Guard the specific material binding and common in-place shader edits across file reopen."""
    digest = hashlib.sha256()
    visited: set[int] = set()

    def image_signature(image: bpy.types.Image) -> None:
        if image.as_pointer() in visited:
            return
        visited.add(image.as_pointer())
        digest.update(repr((image.name_full, image.filepath, image.colorspace_settings.name)).encode())
        if image.is_dirty:
            pixels = np.empty(len(image.pixels), dtype=np.float32)
            image.pixels.foreach_get(pixels)
            digest.update(pixels)

    def visit(tree: bpy.types.NodeTree) -> None:
        if tree.as_pointer() in visited:
            return
        visited.add(tree.as_pointer())
        for node in tree.nodes:
            digest.update(repr((node.name, node.bl_idname, node.mute)).encode())
            for socket in node.inputs:
                if socket.type in {"VALUE", "INT", "BOOLEAN", "RGBA", "VECTOR", "STRING"} and hasattr(socket, "default_value"):
                    value = socket.default_value
                    if not isinstance(value, (float, int, str)):
                        value = tuple(value)
                    digest.update(repr((socket.identifier, value)).encode())
            if isinstance(node, bpy.types.ShaderNodeTexImage) and node.image:
                digest.update(repr((node.image.name_full, node.interpolation, node.extension, node.projection)).encode())
                image_signature(node.image)
            if isinstance(node, bpy.types.ShaderNodeUVMap):
                digest.update(node.uv_map.encode())
            if isinstance(node, bpy.types.ShaderNodeValToRGB):
                ramp = node.color_ramp
                digest.update(repr((ramp.color_mode, ramp.interpolation,
                                    [(stop.position, tuple(stop.color)) for stop in ramp.elements])).encode())
            if isinstance(node, (bpy.types.ShaderNodeMath, bpy.types.ShaderNodeVectorMath)):
                digest.update(node.operation.encode())
            if node.type == "GROUP" and node.node_tree:
                visit(node.node_tree)
        for link in tree.links:
            digest.update(repr((link.from_node.name, link.from_socket.identifier,
                                link.to_node.name, link.to_socket.identifier)).encode())

    IDENTITIES.ensure([slot.material for slot in obj.material_slots if slot.material], MATERIAL_ID_PROP)
    for slot in obj.material_slots:
        mat = slot.material
        digest.update(repr((slot.link, identity(mat, MATERIAL_ID_PROP),
                            (mat.name_full, tuple(mat.diffuse_color)) if mat else None)).encode())
        if mat and mat.node_tree:
            visit(mat.node_tree)
    return digest.hexdigest()


def _surface(context: bpy.types.Context, obj: bpy.types.Object) -> MaterialSurface:
    return MaterialSurface.read(obj.evaluated_get(context.evaluated_depsgraph_get()).data)


def capture_target(context: bpy.types.Context, obj: bpy.types.Object) -> MaterialTarget:
    if context.mode != "OBJECT" or obj.type != "MESH":
        raise ValueError("Select one static mesh in Object Mode")
    reason = static_structure_reason(obj, context.scene)
    if reason:
        raise ValueError(reason)
    IDENTITIES.ensure(bpy.data.scenes, SCENE_ID_PROP)
    IDENTITIES.ensure(bpy.data.objects, OBJECT_ID_PROP)
    return MaterialTarget(document_id(create=True), identity(context.scene, SCENE_ID_PROP), identity(obj, OBJECT_ID_PROP),
                          _surface(context, obj).fingerprint(), _slot_signature(obj))


def target_object(context: bpy.types.Context, target: MaterialTarget) -> bpy.types.Object:
    obj = IDENTITIES.ensure(bpy.data.objects, OBJECT_ID_PROP).get(target.object_id)
    if (document_id() != target.document_id or identity(context.scene, SCENE_ID_PROP) != target.scene_id
            or obj is None or obj.name not in context.scene.objects):
        raise ValueError("Return to the original file and model before applying this material")
    return obj


def resolve_target(context: bpy.types.Context, target: MaterialTarget) -> bpy.types.Object:
    obj = target_object(context, target)
    if capture_target(context, obj) != target:
        raise ValueError("The model, UV map or material changed.")
    return obj


def check_embedded_glb(path: Path) -> None:
    with path.open("rb") as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise ValueError("The texture result is not a self-contained GLB")
        magic, version, total, size, kind = struct.unpack("<4sIIII", header)
        if (magic != b"glTF" or version != 2 or total != path.stat().st_size or kind != 0x4e4f534a
                or size > min(total - 20, 16 << 20)):
            raise ValueError("The texture result is not a self-contained GLB")
        manifest = json.loads(stream.read(size))
    for resource in (*manifest.get("buffers", ()), *manifest.get("images", ())):
        uri = resource.get("uri")
        if uri and not uri.startswith("data:"):
            raise ValueError("The texture result requires external files")


@contextmanager
def _staged_mesh(context: bpy.types.Context, path: Path) -> Iterator[tuple[bpy.types.Object, set[int]]]:
    check_embedded_glb(path)
    before = versions._data_snapshot()
    retained: set[int] = set()
    try:
        staging = bpy.data.scenes.new(".InfHeartOS Texture Preview")
        with _model_import_context(context, staging) as staged:
            _run_scene_importer(path, "gltf", context=staged, weld=True)
            staged.view_layer.update()
            meshes = [obj for obj in staging.objects if obj.type == "MESH"]
            if len(meshes) != 1:
                raise ValueError("Direct application requires one mesh and one material in the candidate")
            versions._isolate_material_dependencies(meshes, before)
            obj = meshes[0]
        yield obj, retained
    finally:
        discard = [item for item in versions._new_ids(before) if item.as_pointer() not in retained]
        if discard:
            bpy.data.batch_remove(discard)


def _check_match(context: bpy.types.Context, source: bpy.types.Object, candidate: bpy.types.Object) -> None:
    if len(candidate.material_slots) != 1 or not candidate.material_slots[0].material:
        raise ValueError("Direct application requires one mesh and one material in the candidate")
    if len(source.material_slots) > 1 or (not source.material_slots and source.data.users > 1):
        raise ValueError("Direct application requires one object-specific material slot")
    if candidate.data.color_attributes:
        raise ValueError("The candidate uses vertex colors; keep it as a model asset")
    compare_surfaces(_surface(context, source), MaterialSurface.read(candidate.data, candidate.matrix_world))


def check_material(context: bpy.types.Context, obj: bpy.types.Object, path: Path) -> None:
    with _staged_mesh(context, path) as (candidate, _):
        _check_match(context, obj, candidate)


def verify_original_model(context: bpy.types.Context, obj: bpy.types.Object, path: Path) -> None:
    """An untextured Tripo original can still own the reviewed mesh and UV layout."""
    with _staged_mesh(context, path) as (original, _):
        current = obj.evaluated_get(context.evaluated_depsgraph_get()).data
        if len(current.uv_layers) != len(original.data.uv_layers) or len(current.uv_layers) > 1:
            raise ValueError("The original model has a different UV layout")
        compare_surfaces(MaterialSurface.read(current), MaterialSurface.read(original.data, original.matrix_world),
                         require_uv=bool(current.uv_layers))


def _pack_material(mat: bpy.types.Material, source_uv: str) -> set[int]:
    keep = {mat.as_pointer()}

    def visit(tree: bpy.types.NodeTree) -> None:
        for node in tree.nodes:
            if isinstance(node, (bpy.types.ShaderNodeUVMap, bpy.types.ShaderNodeNormalMap)) and node.uv_map:
                # glTF's TEXCOORD_0 and the artist's sole UV layer can have different names.
                node.uv_map = source_uv
            if isinstance(node, bpy.types.ShaderNodeTexImage) and node.image:
                image = node.image
                # The GLB importer may leave its packed image lazily decoded.
                if min(image.size) <= 0:
                    raise ValueError("A candidate texture could not be loaded")
                if not image.packed_file:
                    image.pack()
                if not image.packed_file:
                    raise ValueError("A candidate texture could not be packed")
                keep.add(image.as_pointer())
            if node.type == "GROUP" and node.node_tree and node.node_tree.as_pointer() not in keep:
                keep.add(node.node_tree.as_pointer())
                visit(node.node_tree)
    if mat.node_tree:
        visit(mat.node_tree)
    return keep


def apply_material(context: bpy.types.Context, target: MaterialTarget, path: Path, *, owner: str = "",
                   task_id: str = "") -> None:
    obj = resolve_target(context, target)
    initial_count = len(obj.material_slots)
    old_link, old_mat = ((obj.material_slots[0].link, obj.material_slots[0].material)
                         if initial_count else ("DATA", None))
    binding = applied_binding(obj, target, owner) if owner else {}
    previous = obj.get(_APPLIED_VERSION)
    previous = previous.to_dict() if isinstance(previous, IDPropertyGroup) else previous
    recorded = False
    if owner and not binding:
        binding = {"owner": owner, "object": target.object_id, "scene": target.scene_id, "document": target.document_id,
                   "geometry": target.geometry, "original_signature": target.material,
                   "original_slots": initial_count, "original_link": old_link, "original_bound": old_mat is not None}
        if old_mat is not None:
            binding["original_material"] = old_mat
    try:
        with _staged_mesh(context, path) as (candidate, retained):
            _check_match(context, obj, candidate)
            new = candidate.material_slots[0].material
            keep = _pack_material(new, obj.evaluated_get(context.evaluated_depsgraph_get()).data.uv_layers[0].name)
            if not initial_count:
                obj.data.materials.append(None)
            slot = obj.material_slots[0]
            slot.link = "OBJECT"
            slot.material = new
            if owner:
                binding.update(material=_slot_signature(obj), task=task_id)
                obj[_APPLIED_VERSION] = binding
                recorded = True
            retained.update(keep)
    except Exception:
        if recorded:
            if previous is None:
                del obj[_APPLIED_VERSION]
            else:
                obj[_APPLIED_VERSION] = previous
        if initial_count:
            slot = obj.material_slots[0]
            slot.link = old_link
            slot.material = old_mat
        elif obj.material_slots:
            obj.data.materials.pop(index=0)
        raise


def restore_material(context: bpy.types.Context, target: MaterialTarget, owner: str, task_id: str) -> None:
    obj = resolve_target(context, target)
    binding = applied_binding(obj, target, owner)
    if binding.get("task") != task_id or len(obj.material_slots) != 1:
        raise ValueError("The current material has changed. Review it again.")
    original = binding.get("original_material")
    if binding.get("original_bound") and original is None:
        raise ValueError("The original material slot has changed")
    if not binding["original_slots"]:
        if obj.data.users > 1 or obj.data.materials[0] is not None:
            raise ValueError("The original material slot has changed")
        obj.data.materials.pop(index=0)
    elif binding["original_link"] == "DATA":
        if obj.data.materials[0] != original:
            raise ValueError("The original material slot has changed")
        obj.material_slots[0].link = "DATA"
    else:
        obj.material_slots[0].material = original
    del obj[_APPLIED_VERSION]
