"""Atomic editable asset copies between scenes.

Native assets use Blender's own library dependency remapper. Nothing is
evaluated or baked: armatures, constraints, drivers, actions, material nodes,
shape keys and collection instances remain editable and reference the copied
IDs. The temporary library only bridges datablocks; it is never a dependency
of the resulting scene.
"""
from __future__ import annotations

from array import array
from dataclasses import dataclass, replace
from pathlib import Path
import math
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4
import threading

import bpy
from mathutils import Matrix, Vector

from .identity import OBJECT_ID_PROP
from ..core.splat_import import import_splat
from ..gui.asset_drag_payload import AssetDragPayload, iter_asset_payloads
from ..gui.scene_video_state import PAUSED_PROP, POSITION_PROP
from ...utils.asset_transfer import AssetTransferError, _source_object, scene_asset_payload


@dataclass(frozen=True)
class SpaceTransferResult:
    objects: tuple
    created_objects: tuple
    source_objects: tuple = ()
    owned_media: tuple = ()


@dataclass(frozen=True)
class _Asset:
    payload: AssetDragPayload
    roots: tuple = ()
    children: tuple = ()


def _data_snapshot():
    # Include every collection of IDs (shape keys, sounds, volumes and future
    # supported datablocks as well as meshes); rollback must not leak imports.
    result = {}
    for prop in bpy.data.bl_rna.properties:
        if prop.type == "COLLECTION":
            collection = getattr(bpy.data, prop.identifier)
            if hasattr(collection, "remove"):
                result[prop.identifier] = {item.as_pointer() for item in collection}
    return result


def _new_ids(before):
    return tuple(item for name, existing in before.items() for item in getattr(bpy.data, name)
                 if item.as_pointer() not in existing)


def _rollback(before):
    created = _new_ids(before)
    if created:
        bpy.data.batch_remove(created)


def _remove_owned_media(directories):
    import shutil
    for directory in directories:
        shutil.rmtree(directory, ignore_errors=True)


def _restore_selection(layer, selected, active):
    selected = set(selected)
    for obj in tuple(layer.objects):
        # Blender 5.2 can expose removed view-layer bases as None until its
        # dependency graph refreshes after batch_remove.
        if obj is not None:
            obj.select_set(obj in selected, view_layer=layer)
    layer.objects.active = active


def _source_roots(source_scene, payload):
    context = SimpleNamespace(scene=source_scene)
    refs = payload.scene_objects or ((payload.scene_object, payload.asset_id),)
    sources = tuple(_source_object(context, replace(payload, scene_object=name, asset_id=uid)) for name, uid in refs)
    members = set(sources)
    return tuple(obj for obj in sources if not any(parent in members for parent in _parents(obj)))


def _parents(obj):
    while obj.parent is not None:
        obj = obj.parent
        yield obj


def _prepare(source_scene, payload):
    if payload is None:
        raise AssetTransferError("Invalid asset payload")
    if payload.items:
        return tuple(asset for item in iter_asset_payloads(payload) for asset in _prepare(source_scene, item))
    if payload.media_kind not in {"model", "image", "video", "group", "splat"} or payload.source == "reference_virtual":
        raise AssetTransferError("Some assets cannot be placed in the scene")
    if payload.scene_object:
        roots = _source_roots(source_scene, payload)
        if any(obj.type == "CAMERA" for obj in roots):
            raise AssetTransferError("Camera references must be captured before changing spaces")
        for obj in roots:
            current = scene_asset_payload(SimpleNamespace(scene=source_scene), obj)
            if current is None or current.media_kind != payload.media_kind:
                raise AssetTransferError("Source object is no longer a compatible asset")
        return (_Asset(payload, roots),)
    if payload.group_items:
        children = tuple(asset for item in payload.group_items for asset in _prepare(source_scene, item))
        return (_Asset(payload, children=children),)
    path = Path(bpy.path.abspath(payload.path)).expanduser().resolve()
    if not path.is_file():
        raise AssetTransferError("Source file no longer exists")
    if payload.media_kind == "model":
        from ..core.model_import import _resolve_model_import
        _resolve_model_import(str(path))
    return (_Asset(replace(payload, path=str(path))),)


def _assets(assets):
    for asset in assets:
        yield asset
        yield from _assets(asset.children)


def _validate_native_dependencies(objects):
    # Library append keeps indirect linked IDs shared, while a Scene driver
    # pulls in that Scene's complete object graph. Neither produces the
    # independent asset copy promised here. Detect them before writing IDs.
    dependencies = {}
    for dependency, users in bpy.data.user_map().items():
        for user in users:
            dependencies.setdefault(user, set()).add(dependency)
    pending, visited = list(objects), set()
    while pending:
        item = pending.pop()
        if item in visited:
            continue
        visited.add(item)
        if item.library is not None:
            raise AssetTransferError("Linked assets must be made local before copying between spaces")
        if isinstance(item, bpy.types.Scene):
            raise AssetTransferError("Assets with scene dependencies cannot be copied between spaces")
        pending.extend(dependencies.get(item, ()))


def _copy_native(source_roots, target_scene):
    """Use native append for the complete dependency closure and pointer remap."""
    objects = tuple(dict.fromkeys(obj for root in source_roots for obj in (root, *root.children_recursive)))
    if not objects:
        return {}
    _validate_native_dependencies(objects)
    original_images = {image.name: image for image in bpy.data.images}
    with TemporaryDirectory(prefix="infheartos-space-copy-") as directory:
        library_path = str(Path(directory) / "editable.blend")
        bpy.data.libraries.write(library_path, set(objects), path_remap="ABSOLUTE", fake_user=False, compress=False)
        with bpy.data.libraries.load(library_path, link=False) as (available, loaded):
            names = tuple(available.objects)
            image_names = tuple(available.images)
            loaded.objects = list(names)
            loaded.images = list(image_names)
        mapping = dict(zip(names, loaded.objects))
        if any(obj is None for obj in mapping.values()):
            raise AssetTransferError("Source object no longer exists")
        # The blend format deliberately leaves painted external pixels outside
        # the library. Copy those buffers explicitly, then pack the new images.
        for name, image in zip(image_names, loaded.images):
            original = original_images.get(name)
            if image is None or original is None or image is original:
                continue
            if original.source not in {"MOVIE", "SEQUENCE", "VIEWER", "TILED"} and (original.is_dirty or original.source == "GENERATED"):
                width, height = original.size
                if width > 0 and height > 0:
                    if tuple(image.size) != (width, height):
                        image.scale(width, height)
                    pixels = array("f", [0.0]) * (width * height * 4)
                    original.pixels.foreach_get(pixels)
                    image.pixels.foreach_set(pixels)
                    image.pack()
        # Collection-instance contents stay in their copied dependency
        # collection; linking them separately would duplicate their appearance.
        for obj in mapping.values():
            if not obj.users_collection:
                target_scene.collection.objects.link(obj)
        for obj in objects:
            copy = mapping[obj.name]
            if copy.name not in target_scene.objects:
                target_scene.collection.objects.link(copy)
        return {obj: mapping[obj.name] for obj in objects}


def _group(context, roots, label):
    roots = tuple(dict.fromkeys(roots))
    group = bpy.data.objects.new(label or "Resource Group", None)
    context.scene.collection.objects.link(group)
    group["bas_asset_group"] = 1
    for obj in roots:
        matrix = obj.matrix_world.copy()
        # Identity group transform preserves parenting animation as well as the
        # static world matrix; only roots without an existing copied parent move.
        if obj.parent is None:
            obj.parent = group
            obj.matrix_parent_inverse = Matrix.Identity(4)
            obj.matrix_world = matrix
    return group


def _import_group(context, payload, owned_media, *, depth=0, count=None):
    """Import archive members through the editable importer, not static drops."""
    import shutil
    from ...utils import get_temp_folder
    from ...utils.asset_group import asset_group_members, extract_asset_group

    if depth >= 8:
        raise AssetTransferError("Resource groups are nested too deeply")
    count = count if count is not None else [0]
    members = asset_group_members(payload.path)
    extracted = extract_asset_group(payload.path)
    persistent = Path(get_temp_folder(prefix="bas_space_group_media_"))
    owned_media.append(persistent)
    shutil.copytree(extracted, persistent, dirs_exist_ok=True)
    roots = []
    for item in members:
        count[0] += 1
        if count[0] > 256:
            raise AssetTransferError("Resource group contains too many assets")
        path = persistent / Path(item["path"]).relative_to(extracted)
        value = AssetDragPayload(item["media_kind"], path=str(path), label=item.get("label", ""),
                                 source="external_file", video_time=item.get("video_time", -1),
                                 video_frame=item.get("video_frame", -1))
        if value.media_kind == "audio":
            raise AssetTransferError("Audio assets cannot be placed in the scene")
        imported = ((_import_group(context, value, owned_media, depth=depth + 1, count=count),)
                    if value.media_kind == "group" else _import(context, value, owned_media))
        root = imported[0] if len(imported) == 1 else _group(context, imported, value.label)
        context.view_layer.update()
        matrix = item.get("matrix")
        if matrix is not None:
            root.matrix_world = Matrix(matrix) @ root.matrix_world if value.media_kind == "model" else Matrix(matrix)
        if value.media_kind == "video":
            timestamp = value.video_time if value.video_time >= 0 else max(0, value.video_frame) / max(1, root.get("bas_video_fps", 24))
            root[POSITION_PROP] = timestamp
            root[PAUSED_PROP] = True
        roots.append(root)
    for index, item in enumerate(members):
        parent = item.get("parent", -1)
        if 0 <= parent < index:
            matrix = roots[index].matrix_world.copy()
            roots[index].parent = roots[parent]
            roots[index].matrix_parent_inverse = roots[parent].matrix_world.inverted_safe()
            roots[index].matrix_world = matrix
    return _group(context, roots, payload.label)


def _import(context, payload, owned_media):
    if payload.media_kind == "splat":
        return (import_splat(context, payload.path, payload.label),)
    if payload.media_kind == "model":
        from ..core.model_import import _resolve_model_import, _run_scene_importer
        before = {obj.as_pointer() for obj in bpy.data.objects}
        path, kind = _resolve_model_import(payload.path)
        _run_scene_importer(path, kind, context=context)
        added = tuple(obj for obj in bpy.data.objects if obj.as_pointer() not in before)
        if not added:
            raise AssetTransferError("Model contains no objects")
        _validate_native_dependencies(added)
        for obj in added:
            if not obj.users_collection:
                context.scene.collection.objects.link(obj)
        roots = tuple(obj for obj in added if obj.parent not in added and obj.name in context.scene.objects)
        return roots
    if payload.media_kind == "group":
        return (_import_group(context, payload, owned_media),)
    if payload.media_kind == "image":
        from ...utils.image_plane import build_image_plane_from_image
        image = bpy.data.images.load(payload.path, check_existing=False)
        if min(image.size) <= 0:
            raise AssetTransferError("Source media could not be decoded")
        if payload.source == "camera_snapshot":
            # The source viewport capture is temporary. Keep its pixels in the
            # blend before the transfer service releases that temporary file.
            image.pack()
        obj = build_image_plane_from_image(context, image)
    else:
        from ...utils.video_plane import build_video_plane_from_movie
        image = bpy.data.images.load(payload.path, check_existing=False)
        if image.source != "MOVIE" or min(image.size) <= 0:
            raise AssetTransferError("Source media could not be decoded")
        obj = build_video_plane_from_movie(context, image, payload.path)
    if obj is None:
        raise AssetTransferError("Source media could not be decoded")
    return (obj,)


def _position_external(context, batches):
    if not batches:
        return
    points = []
    for batch in batches:
        points.append([obj.matrix_world @ Vector(corner) for root in batch
                       for obj in (root, *root.children_recursive) if obj.type != "EMPTY"
                       for corner in obj.bound_box] or [root.matrix_world.translation.copy() for root in batch])
    spacing = max(1.0, *(max(max(p[axis] for p in bounds) - min(p[axis] for p in bounds)
                             for axis in range(3)) for bounds in points)) * 1.2
    columns = math.ceil(math.sqrt(len(batches)))
    for index, (batch, bounds) in enumerate(zip(batches, points)):
        center = Vector(((min(p.x for p in bounds) + max(p.x for p in bounds)) * .5,
                         (min(p.y for p in bounds) + max(p.y for p in bounds)) * .5,
                         min(p.z for p in bounds)))
        offset = context.scene.cursor.location + Vector(((index % columns) * spacing, (index // columns) * spacing, 0)) - center
        for root in batch:
            root.matrix_world.translation += offset


def execute_space_transfer(context, payload, source_scene, target_scene):
    """Create an entire frozen batch, or remove every newly created datablock.

    Call with a target Scene/ViewLayer override. This primitive never changes
    the active window's scene and raises AssetTransferError on failure. Use
    run_space_transfer from an existing host for one Blender undo transaction.
    """
    if threading.current_thread() is not threading.main_thread():
        raise AssetTransferError("Asset transfer must run on Blender's main thread")
    if source_scene not in tuple(bpy.data.scenes) or target_scene not in tuple(bpy.data.scenes):
        raise AssetTransferError("The destination space no longer exists")
    if source_scene == target_scene:
        raise AssetTransferError("Choose a different destination space")
    if context.scene != target_scene or context.view_layer not in tuple(target_scene.view_layers):
        raise AssetTransferError("The target space context is unavailable")
    if target_scene.library is not None:
        raise AssetTransferError("This linked space cannot be edited")
    prepared = _prepare(source_scene, payload)
    native = tuple(dict.fromkeys(root for asset in _assets(prepared) for root in asset.roots))
    before = _data_snapshot()
    selected = tuple(context.selected_objects)
    active = context.view_layer.objects.active
    owned_media, external = [], []
    try:
        copies = _copy_native(native, target_scene)

        def produce(asset):
            if asset.roots:
                roots = tuple(copies[root] for root in asset.roots)
                if asset.payload.scene_objects and asset.payload.model_structure == "group":
                    roots = (_group(context, roots, asset.payload.label),)
            elif asset.children:
                roots = (_group(context, tuple(root for child in asset.children for root in produce(child)), asset.payload.label),)
            else:
                roots = _import(context, asset.payload, owned_media)
                external.append(roots)
            for root in roots:
                if asset.payload.media_kind == "video":
                    if asset.payload.video_time >= 0:
                        root[POSITION_PROP] = asset.payload.video_time
                    elif asset.payload.video_frame >= 0:
                        root[POSITION_PROP] = asset.payload.video_frame / max(1.0, float(root.get("bas_video_fps", 24.0)))
            return roots

        roots = tuple(dict.fromkeys(root for asset in prepared for root in produce(asset)))
        context.view_layer.update()
        _position_external(context, external)
        added = tuple(obj for obj in bpy.data.objects if obj.as_pointer() not in before["objects"])
        if len(roots) == 1 and (payload.group_items or payload.scene_objects) and roots[0].type == "EMPTY":
            # The grouped asset also owns independent constraint/driver/rig
            # dependencies. Moving the group must move those controls too.
            for obj in added:
                if obj != roots[0] and obj.parent is None and obj.name in target_scene.objects:
                    matrix = obj.matrix_world.copy()
                    obj.parent = roots[0]
                    obj.matrix_parent_inverse = roots[0].matrix_world.inverted_safe()
                    obj.matrix_world = matrix
        for obj in added:
            obj[OBJECT_ID_PROP] = str(uuid4())
            # Portal targets identify a destination Scene, not the source
            # board. A copied board remains an entrance to that same space.
            if "bas_video_path" in obj:
                obj[PAUSED_PROP] = True
        # When a selected parent already contains another selected asset it
        # remains one tree; do not list or select its child as a second root.
        root_set = set(roots)
        roots = tuple(root for root in roots if not any(parent in root_set for parent in _parents(root)))
        for obj in tuple(context.view_layer.objects):
            if obj is not None:
                obj.select_set(False, view_layer=context.view_layer)
        for obj in roots:
            obj.hide_set(False, view_layer=context.view_layer)
        # A locked asset arrives locked: it is shown, not selected.
        unlocked = tuple(obj for obj in roots if not obj.hide_select)
        for obj in unlocked:
            obj.select_set(True, view_layer=context.view_layer)
        context.view_layer.objects.active = unlocked[0] if unlocked else None
        context.view_layer.update()
        return SpaceTransferResult(roots, added, native, tuple(owned_media))
    except Exception:
        _rollback(before)
        _remove_owned_media(owned_media)
        _restore_selection(context.view_layer, selected, active)
        raise


def run_space_transfer(context, payload, target_id, *, source_scene=None, on_success=None):
    """Run one undo operator and return its new roots without navigating."""
    from ...ops.space_transfer import run_space_transfer_operator
    return run_space_transfer_operator(context, payload, target_id, source_scene=source_scene, on_success=on_success)
