"""Resolve and publish an image document to one explicit Blender object slot.

This module runs on Blender's main thread. A document target identifies its
object, material, image node and source image by persistent UUID; names and
current selection are never used to choose where the result is applied.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import current_thread, main_thread
from uuid import UUID, uuid4

import bpy
import numpy as np

from ...utils import save_image_to_temp_folder
from ...utils.canvas_type import CANVAS_TYPE_IMAGE, CANVAS_TYPE_NONE, CANVAS_TYPE_WHITEBOARD, get_canvas_type
from ...utils.image_processor import ImageProcessor
from ..spaces.identity import OBJECT_ID_PROP, editable, identity
from .document import ImageDocument
from .publishing import export_png


_MATERIAL_ID_PROP = "bas_local_reference_material_uuid"
_IMAGE_ID_PROP = "bas_local_reference_image_uuid"
_NODE_ID_PROP = "bas_image_editor_node_uuid"
_SLOT_FIELDS = frozenset({"slot", "material_id", "node_id", "image_id"})


class TargetConflict(ValueError):
    """The saved target or its source image no longer matches the document."""


@dataclass(frozen=True)
class TargetPreview:
    target_kind: str
    object_name: str
    material_name: str
    image_name: str
    slot_index: int
    shared_material_objects: tuple[str, ...]
    shared_image_objects: tuple[str, ...]
    shared_mesh_objects: tuple[str, ...]
    affected_objects: tuple[str, ...]


@dataclass(frozen=True)
class AppliedTarget:
    object_name: str
    material_name: str
    image_name: str
    png_path: Path


@dataclass(frozen=True)
class _ResolvedTarget:
    obj: bpy.types.Object
    slot_index: int
    material: bpy.types.Material
    node: bpy.types.Node
    image: bpy.types.Image


def _main_thread() -> None:
    if current_thread() is not main_thread():
        raise RuntimeError("Blender image targets must be accessed on the main thread")


def _uuid(value: object, label: str) -> str:
    if type(value) is not str:
        raise TargetConflict(f"Invalid {label} UUID")
    try:
        normalized = str(UUID(value))
    except (ValueError, AttributeError) as error:
        raise TargetConflict(f"Invalid {label} UUID") from error
    if value != normalized:
        raise TargetConflict(f"Invalid {label} UUID")
    return value


def _slot_record(value: str) -> dict:
    def unique_pairs(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise TargetConflict("Duplicate fields in image target slot")
            result[key] = item
        return result

    try:
        record = json.loads(value, object_pairs_hook=unique_pairs)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise TargetConflict("Invalid image target slot") from error
    if type(record) is not dict or record.keys() != _SLOT_FIELDS:
        raise TargetConflict("Invalid image target slot")
    if type(record["slot"]) is not int or record["slot"] < 0:
        raise TargetConflict("Invalid material slot index")
    for field in ("material_id", "node_id", "image_id"):
        _uuid(record[field], field)
    return record


def _unique(items, prop: str, wanted: str, label: str):
    matches = [item for item in items if identity(item, prop) == wanted]
    if len(matches) != 1:
        raise TargetConflict(f"{label} is missing or its UUID is ambiguous")
    return matches[0]


def _resolve_target(document: ImageDocument) -> _ResolvedTarget:
    target = document.target
    if target.kind not in {"material_slot", "image_plane"}:
        raise TargetConflict(f"Applying to {target.kind} targets is not supported")
    owner_id = _uuid(target.owner_id, "object")
    slot_record = _slot_record(target.slot_id)
    if (document.source_kind != target.kind or document.source_owner_id != target.owner_id
            or document.source_slot_id != target.slot_id):
        raise TargetConflict("The target differs from this document's source binding")

    obj = _unique(bpy.data.objects, OBJECT_ID_PROP, owner_id, "Target object")
    if obj.type != "MESH" or not editable(obj) or not any(obj.name in scene.objects for scene in bpy.data.scenes):
        raise TargetConflict("Target object is unavailable or cannot be edited")
    canvas_type = get_canvas_type(obj)
    if target.kind == "image_plane" and canvas_type not in {CANVAS_TYPE_IMAGE, CANVAS_TYPE_WHITEBOARD}:
        raise TargetConflict("The target is no longer a static image board")
    if target.kind == "material_slot" and canvas_type != CANVAS_TYPE_NONE:
        raise TargetConflict("The target material is now a canvas; reopen the image")

    index = slot_record["slot"]
    if index >= len(obj.material_slots):
        raise TargetConflict("The target material slot was removed")
    material = obj.material_slots[index].material
    if material is None or not material.use_nodes or material.node_tree is None:
        raise TargetConflict("The target slot has no node material")
    if _unique(bpy.data.materials, _MATERIAL_ID_PROP, slot_record["material_id"], "Target material") is not material:
        raise TargetConflict("The target material slot now points elsewhere")
    node = _unique(material.node_tree.nodes, _NODE_ID_PROP, slot_record["node_id"], "Target image node")
    if node.type != "TEX_IMAGE" or node.image is None:
        raise TargetConflict("The target node is no longer an image texture")
    image = node.image
    if _unique(bpy.data.images, _IMAGE_ID_PROP, slot_record["image_id"], "Target image") is not image:
        raise TargetConflict("The target image has been replaced")
    if image.source not in {"FILE", "GENERATED"}:
        raise TargetConflict("Only static image textures can be replaced")
    return _ResolvedTarget(obj, index, material, node, image)


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Generators round output sizes to their grid (1000x667 -> 1024x688); such a
# result still maps onto the same UVs without visible stretch.
_ASPECT_TOLERANCE = 0.02


def _same_aspect(size: tuple[int, int], other: tuple[int, int]) -> bool:
    ratio = size[0] / max(size[1], 1)
    other_ratio = other[0] / max(other[1], 1)
    return abs(ratio - other_ratio) <= _ASPECT_TOLERANCE * other_ratio


def _fit_board_mesh(obj: bpy.types.Object, size: tuple[int, int]) -> bpy.types.Mesh | None:
    """Give an image board a private mesh reshaped to the edited aspect.

    Boards are quads with X across and the bottom edge on the origin (see
    ``adjust_image_plane``), so X scales about its centre and the upright axis
    about its bottom; the longest side keeps its length. Like the material,
    the mesh is copied so peers sharing it keep their shape.
    """
    count = len(obj.data.vertices)
    if count == 0:
        return None
    coords = np.empty(count * 3, np.float32)
    obj.data.vertices.foreach_get("co", coords)
    coords = coords.reshape(count, 3)
    low, high = coords.min(axis=0), coords.max(axis=0)
    extent = high - low
    flat = int(np.argmin(extent))
    across = 0 if flat != 0 else 1
    upright = 3 - flat - across
    longest = float(max(extent[across], extent[upright]))
    if longest <= 0.0 or min(extent[across], extent[upright]) <= 0.0:
        return None
    width, height = size
    target = (longest * width / max(width, height), longest * height / max(width, height))
    centre = (low[across] + high[across]) * 0.5
    coords[:, across] = centre + (coords[:, across] - centre) * (target[0] / extent[across])
    coords[:, upright] = low[upright] + (coords[:, upright] - low[upright]) * (target[1] / extent[upright])
    mesh = obj.data.copy()
    mesh.vertices.foreach_set("co", coords.ravel())
    mesh.update()
    obj.data = mesh
    return mesh


def _check_source(document: ImageDocument, resolved: _ResolvedTarget) -> None:
    image = resolved.image
    expected = document.source_frame
    if tuple(image.size) != (expected.width, expected.height):
        raise TargetConflict("The target image dimensions changed")
    if image.colorspace_settings.name != document.color_space:
        raise TargetConflict("The target image color space changed")
    if document.orientation != 1:
        raise TargetConflict("Oriented sources require an explicit reorientation before applying")
    edited = (document.state.frame.width, document.state.frame.height)
    if (document.target.kind == "material_slot"
            and not _same_aspect(edited, (expected.width, expected.height))):
        # A texture is laid out by the mesh UVs; only a board can reshape to fit.
        raise TargetConflict("The edited image aspect ratio differs from the target texture")
    if document.state.frame == document.source_frame:
        raise TargetConflict("There is no pixel change to apply")

    if image.source == "FILE" and not image.packed_file and not image.is_dirty:
        current_path = Path(bpy.path.abspath(image.filepath_raw)).resolve(strict=False)
        if current_path != Path(document.source_path).resolve(strict=False) or not current_path.is_file():
            raise TargetConflict("The target image source path changed")
        if _sha256(current_path) != document.source_sha256:
            raise TargetConflict("The target image content changed since editing began")
    else:
        # The opener snapshots packed, generated and dirty Blender images as
        # PNG. Re-export the current pixels through the same path for a strict
        # content check without overwriting the source or marking it saved.
        with TemporaryDirectory(prefix="bas_image_target_") as folder:
            snapshot = save_image_to_temp_folder(image, folder)
            if not snapshot:
                raise TargetConflict("The target image pixels cannot be checked")
            source_snapshot = document.workspace / document.source_frame.asset
            if _sha256(source_snapshot) != document.source_sha256:
                raise TargetConflict("The document source snapshot changed")
            if _sha256(Path(snapshot)) != document.source_sha256:
                before = ImageProcessor._load_rgba_array(str(source_snapshot))
                current = ImageProcessor._load_rgba_array(snapshot)
                if before is None or current is None or not np.array_equal(before, current):
                    raise TargetConflict("The target image content changed since editing began")


def _uses_image(material: bpy.types.Material | None, image: bpy.types.Image) -> bool:
    return bool(material and material.use_nodes and material.node_tree and any(
        node.type == "TEX_IMAGE" and node.image is image for node in material.node_tree.nodes
    ))


def preview_target(document: ImageDocument) -> TargetPreview:
    """Check the saved binding and report the impact before any publication."""
    _main_thread()
    resolved = _resolve_target(document)
    _check_source(document, resolved)
    obj, material, image = resolved.obj, resolved.material, resolved.image
    other_objects = [other for other in bpy.data.objects if other is not obj]
    return TargetPreview(
        target_kind=document.target.kind,
        object_name=obj.name,
        material_name=material.name,
        image_name=image.name,
        slot_index=resolved.slot_index,
        shared_material_objects=tuple(sorted(other.name for other in other_objects if any(
            slot.material is material for slot in other.material_slots
        ))),
        shared_image_objects=tuple(sorted(other.name for other in other_objects if any(
            _uses_image(slot.material, image) for slot in other.material_slots
        ))),
        shared_mesh_objects=tuple(sorted(other.name for other in other_objects if other.data is obj.data)),
        affected_objects=(obj.name,),
    )


def _output_directory(document: ImageDocument, directory: Path | str | None) -> Path:
    if directory:
        output = Path(directory).expanduser().resolve(strict=False)
    elif bpy.data.filepath:
        output = Path(bpy.data.filepath).resolve().parent / "InfHeartOS Images"
    else:
        raise TargetConflict("Save the Blender project or choose a persistent image directory")
    workspace = document.workspace.resolve(strict=False)
    if output == workspace or output.is_relative_to(workspace):
        raise TargetConflict("Applied images must be stored outside the editing draft")
    return output


def apply_document_to_target(
    document: ImageDocument, *, output_directory: Path | str | None = None,
) -> AppliedTarget:
    """Publish one PNG and bind a private material copy to the saved object slot.

    Call through ``bas.apply_image_document`` to get one Blender Undo step.
    The file remains on disk if Blender's datablock change is later undone.
    """
    _main_thread()
    preview_target(document)
    resolved = _resolve_target(document)
    output = _output_directory(document, output_directory)
    destination = output / f"image-{document.id[:12]}-r{document.revision}-{uuid4().hex[:8]}.png"
    slot = resolved.obj.material_slots[resolved.slot_index]
    old_link, old_material = slot.link, slot.material
    old_mesh = resolved.obj.data
    new_image = None
    new_material = None
    new_mesh = None
    bound = False
    try:
        export_png(document, destination, convert_format=ImageProcessor.convert_format)
        new_image = bpy.data.images.load(str(destination), check_existing=False)
        if tuple(new_image.size) != (document.state.frame.width, document.state.frame.height):
            raise TargetConflict("The applied PNG dimensions do not match the document")
        new_image.colorspace_settings.name = document.color_space
        new_image.name = f"{resolved.image.name} (Edited)"
        new_image[_IMAGE_ID_PROP] = str(uuid4())
        if bpy.data.filepath:
            new_image.filepath_raw = bpy.path.relpath(str(destination))

        new_material = resolved.material.copy()
        new_material.name = f"{resolved.material.name} (Edited)"
        new_material[_MATERIAL_ID_PROP] = str(uuid4())
        copied_nodes = [
            node for node in new_material.node_tree.nodes
            if identity(node, _NODE_ID_PROP) == identity(resolved.node, _NODE_ID_PROP)
        ]
        if (len(copied_nodes) != 1 or copied_nodes[0].type != "TEX_IMAGE"
                or copied_nodes[0].image is not resolved.image):
            raise TargetConflict("The copied material lost the target image node")
        copied_nodes[0].image = new_image
        copied_nodes[0][_NODE_ID_PROP] = str(uuid4())

        edited = (document.state.frame.width, document.state.frame.height)
        if document.target.kind == "image_plane" and not _same_aspect(edited, tuple(resolved.image.size)):
            # A crop or AI result can change the board's shape; stretching it
            # onto the old quad would distort the picture.
            new_mesh = _fit_board_mesh(resolved.obj, edited)
            slot = resolved.obj.material_slots[resolved.slot_index]

        # DATA-linked slots live on the mesh and can affect every mesh user.
        # An OBJECT-linked override changes only this explicit target object.
        slot.link = "OBJECT"
        slot.material = new_material
        bound = True
        return AppliedTarget(resolved.obj.name, new_material.name, new_image.name, destination)
    except Exception:
        if new_mesh is not None:
            resolved.obj.data = old_mesh
            bpy.data.meshes.remove(new_mesh, do_unlink=True)
            slot = resolved.obj.material_slots[resolved.slot_index]
        if bound or slot.link != old_link or slot.material is not old_material:
            slot.link = old_link
            slot.material = old_material
        if new_material is not None:
            bpy.data.materials.remove(new_material, do_unlink=True)
        if new_image is not None:
            bpy.data.images.remove(new_image, do_unlink=True)
        destination.unlink(missing_ok=True)
        raise
