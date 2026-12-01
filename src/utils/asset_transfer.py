"""Materialize scene assets without changing their source data or selection."""

from __future__ import annotations

from array import array
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import shutil
from threading import current_thread, main_thread

import bpy
from mathutils import Matrix, Vector

from ..studio.core.asset_origin import ASSET_ORIGIN_PROP, read_asset_origin
from . import get_temp_folder
from .canvas_type import (
    CANVAS_TYPE_IMAGE, CANVAS_TYPE_VIDEO, CANVAS_TYPE_WHITEBOARD,
    get_canvas_type, find_video_path,
)


_GEOMETRY_TYPES = frozenset({"MESH", "CURVE", "SURFACE", "FONT", "META"})
_GENERATED_PATHS: set[str] = set()
_DATA_COLLECTIONS = (
    "scenes", "objects", "collections", "meshes", "pointclouds", "curves", "armatures", "cameras",
    "lights", "materials", "textures", "actions", "node_groups", "images",
)


class AssetTransferError(RuntimeError):
    pass


def _object_image(obj):
    if obj.type == "EMPTY" and getattr(obj, "empty_display_type", "") == "IMAGE":
        return getattr(obj, "data", None)
    from ..ops.copy_material_image_to_clipboard import first_image_from_object_materials

    return first_image_from_object_materials(obj)


def _object_asset_id(obj) -> str:
    return f"scene:{obj.as_pointer():x}"


def _model_geometry(obj):
    return [candidate for candidate in (obj, *obj.children_recursive)
            if candidate.type in _GEOMETRY_TYPES and get_canvas_type(candidate) == "NONE"]


def _contains_instances(obj):
    return any(candidate.type == "EMPTY" and getattr(candidate, "instance_type", "") == "COLLECTION"
               and getattr(candidate, "instance_collection", None)
               for candidate in (obj, *obj.children_recursive))


@contextmanager
def model_preview_objects(context, sources):
    """Include evaluated collection instances without linking their originals."""
    sources = tuple(sources)
    geometry = list(_models_geometry(sources))
    objects, meshes = [], []
    roots = {obj.as_pointer() for source in sources for obj in (source, *source.children_recursive)}
    try:
        if any(_contains_instances(source) for source in sources):
            depsgraph = context.evaluated_depsgraph_get()
            instances = [(instance.object, instance.matrix_world.copy()) for instance in depsgraph.object_instances
                         if instance.is_instance and instance.parent is not None
                         and instance.parent.original.as_pointer() in roots and instance.object.type in _GEOMETRY_TYPES]
            for source, matrix in instances:
                mesh = _evaluated_mesh_with_materials(source, depsgraph)
                meshes.append(mesh)
                obj = bpy.data.objects.new(source.name + " Instance", mesh)
                objects.append(obj)
                context.scene.collection.objects.link(obj)
                obj.matrix_world = matrix
                geometry.append(obj)
        yield tuple(geometry)
    finally:
        for obj in reversed(objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in meshes:
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)


def _video_frame_index(context, obj):
    from ..studio.gui.scene_video_player import ScenePlaneVideoPlayer

    player = ScenePlaneVideoPlayer._instance
    if player is not None:
        index = player.displayed_frame_index(obj.name, bpy.path.abspath(find_video_path(obj) or ""))
        if index is not None:
            return index
    for slot in obj.material_slots:
        material = slot.material
        if material is None or material.node_tree is None:
            continue
        for node in material.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image and node.image.source == "MOVIE":
                user = node.image_user
                index = context.scene.frame_current - user.frame_start + user.frame_offset
                duration = max(1, user.frame_duration)
                return index % duration if user.use_cyclic else max(0, min(index, duration - 1))
    return 0


def _video_frame_time(obj):
    from ..studio.gui.scene_video_player import ScenePlaneVideoPlayer

    player = ScenePlaneVideoPlayer._instance
    timestamp = player.displayed_frame_time(obj.name, bpy.path.abspath(find_video_path(obj) or "")) if player is not None else None
    return float(timestamp) if timestamp is not None else -1.0


def freeze_drag_video_frames(context, payload):
    """Freeze every selected video once, before any drag preview or drop work."""
    from ..studio.gui.asset_drag_payload import bundle_asset_payloads, iter_asset_payloads
    from ..studio.gui.scene_video_player import ScenePlaneVideoPlayer
    from .asset_video_preview import request_video_preview, release_video_preview

    created = []

    def freeze(item):
        if item.items:
            return bundle_asset_payloads(freeze(child) for child in item.items)
        if getattr(item, "group_items", ()):
            return replace(item, group_items=tuple(freeze(child) for child in item.group_items))
        if item.media_kind != "video":
            return item
        frame, timestamp = None, item.video_time
        if item.scene_object:
            obj = _source_object(context, item)
            player = ScenePlaneVideoPlayer._instance
            frame = player.capture_displayed_frame(obj) if player is not None else None
            timestamp = float(frame.pts) if frame is not None else _video_frame_time(obj)
        elif item.preview_path and Path(bpy.path.abspath(item.preview_path)).is_file():
            return item
        path = request_video_preview(bpy.path.abspath(item.path), timestamp=timestamp,
                                     frame_index=item.video_frame, frame=frame)
        created.append(path)
        return replace(item, video_time=timestamp, preview_path=path)

    try:
        return freeze(payload)
    except Exception:
        for path in created:
            release_video_preview(path)
        raise


def scene_asset_payload(context, obj, _component=False, *, input_hints=None):
    """Describe a scene source; safe to call while drawing the asset handle."""
    from ..studio.gui.asset_drag_payload import AssetDragPayload

    if obj is None:
        return None
    try:
        from ..studio.spaces.provenance import capture_if_available
        common = dict(label=obj.name, asset_id=_object_asset_id(obj), scene_object=obj.name,
                      source_locations=capture_if_available(context, (obj,), create=False),
                      origin_json=str(obj.get(ASSET_ORIGIN_PROP, "")))
        if not _component and obj.children and (obj.get("bas_asset_group") == 1 or any(
            get_canvas_type(child) in {CANVAS_TYPE_IMAGE, CANVAS_TYPE_VIDEO, CANVAS_TYPE_WHITEBOARD}
            or (child.type == "EMPTY" and getattr(child, "empty_display_type", "") == "IMAGE" and _object_image(child))
            for child in obj.children_recursive
        )):
            children = tuple(value for child in obj.children
                             if (value := scene_asset_payload(context, child, input_hints=input_hints)) is not None)
            if obj.type in _GEOMETRY_TYPES or (obj.type == "EMPTY" and getattr(obj, "empty_display_type", "") == "IMAGE"):
                own = scene_asset_payload(context, obj, _component=True, input_hints=input_hints)
                if own is not None:
                    if own.media_kind == "model":
                        own = replace(own, source="scene_group_component")
                    children = (own, *children)
            if children:
                return AssetDragPayload(media_kind="group", source="scene_group", group_items=children, **common)
        if obj.type == "CAMERA":
            return AssetDragPayload(media_kind="image", source="camera", **common)
        if obj.type == "EMPTY" and getattr(obj, "empty_display_type", "") == "IMAGE" and _object_image(obj):
            image = _object_image(obj)
            return AssetDragPayload(media_kind="image", path=str(image.filepath_raw or ""), source="scene_image_empty", **common)
        canvas_type = get_canvas_type(obj)
        if canvas_type == CANVAS_TYPE_VIDEO:
            if input_hints is not None:
                from ..studio.scene_actions.input_hints import video_hint_for
                hint = video_hint_for(context, obj, input_hints)
                return AssetDragPayload(media_kind="video", path=hint.path, source="scene", **common,
                                        video_frame=hint.index, video_time=hint.timestamp)
            return AssetDragPayload(
                media_kind="video", path=find_video_path(obj) or "", source="scene", **common,
                video_frame=_video_frame_index(context, obj),
                video_time=_video_frame_time(obj),
            )
        if canvas_type in {CANVAS_TYPE_IMAGE, CANVAS_TYPE_WHITEBOARD}:
            image = _object_image(obj)
            if image is None:
                return None
            return AssetDragPayload(
                media_kind="image", path=str(image.filepath_raw or ""), source="scene", **common,
            )
        if obj.type == "POINTCLOUD" and not obj.children:
            # A point cloud (a Gaussian Splat or a scanned PLY) drags as a splat: the scene copies the object,
            # references take a snapshot, other spaces get the object itself.
            return AssetDragPayload(media_kind="splat", source="scene", **common)
        if obj.type in _GEOMETRY_TYPES or obj.type == "EMPTY" or (obj.type == "ARMATURE" and _model_geometry(obj)):
            instance = _contains_instances(obj)
            source = "scene_empty" if obj.type == "EMPTY" and not _model_geometry(obj) and not instance else "scene"
            return AssetDragPayload(media_kind="model", source=source, **common)
    except (AttributeError, ReferenceError, RuntimeError):
        return None
    return None


def _source_object(context, payload):
    obj = context.scene.objects.get(payload.scene_object)
    expected_id = payload.asset_id if payload.asset_id.startswith("scene:") else ""
    if obj is not None and (not expected_id or _object_asset_id(obj) == expected_id):
        return obj
    if expected_id:
        for candidate in context.scene.objects:
            if _object_asset_id(candidate) == expected_id:
                return candidate
    raise AssetTransferError("Source object no longer exists")


def source_models(context, payload):
    """Resolve every frozen member before returning a deduplicated root set."""
    references = getattr(payload, "scene_objects", ()) or ((payload.scene_object, payload.asset_id),)
    resolved = []
    seen = set()
    for name, identity in references:
        source = _source_object(context, replace(payload, scene_object=name, asset_id=identity))
        current = scene_asset_payload(context, source)
        if current is None or current.media_kind != "model":
            raise AssetTransferError("Source object is no longer a compatible asset")
        pointer = source.as_pointer()
        if pointer not in seen:
            seen.add(pointer)
            resolved.append(source)
    roots = []
    for source in resolved:
        parent = source.parent
        while parent is not None and parent.as_pointer() not in seen:
            parent = parent.parent
        if parent is None:
            roots.append(source)
    return tuple(roots)


def _models_geometry(sources):
    unique = {}
    for source in sources:
        for obj in _model_geometry(source):
            unique.setdefault(obj.as_pointer(), obj)
    return tuple(unique.values())


def _existing_file(path: str) -> str:
    if not path:
        raise AssetTransferError("Source file no longer exists")
    resolved = bpy.path.abspath(path)
    if not Path(resolved).is_file():
        raise AssetTransferError("Source file no longer exists")
    return resolved


@contextmanager
def preserved_selection(context):
    selected = tuple(context.selected_objects)
    active = context.view_layer.objects.active
    try:
        yield
    finally:
        for obj in tuple(context.selected_objects):
            obj.select_set(False)
        for obj in selected:
            try:
                if obj.name in context.view_layer.objects:
                    obj.select_set(True)
            except ReferenceError:
                pass
        try:
            context.view_layer.objects.active = active
        except ReferenceError:
            pass


@contextmanager
def _snapshot_path(suffix: str):
    directory = Path(get_temp_folder(prefix="bas_asset_transfer_"))
    path = directory / ("asset" + suffix)
    try:
        yield str(path)
        if not path.is_file():
            raise AssetTransferError("Asset export did not create a file")
        _GENERATED_PATHS.add(str(path))
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise


def discard_materialized_payload(original, materialized) -> None:
    """Remove only a fresh export owned by a failed scene-drop transaction."""
    if materialized is None:
        return
    originals = {bpy.path.abspath(path) for path in (original.path, getattr(original, "preview_path", "")) if path}
    for path in {materialized.path, getattr(materialized, "preview_path", "")}:
        if path not in originals and path in _GENERATED_PATHS:
            _GENERATED_PATHS.discard(path)
            shutil.rmtree(Path(path).parent, ignore_errors=True)


@contextmanager
def temporary_mesh_snapshot(context: bpy.types.Context, obj: bpy.types.Object, *,
                            materials: tuple[bpy.types.Material | None, ...] | None = None) -> Iterator[Path]:
    """Own a single evaluated mesh export through the caller's copy/upload preparation."""
    path = _snapshot_model(context, obj, geometry=(obj,), materials=materials)
    try:
        yield Path(path)
    finally:
        if path in _GENERATED_PATHS:
            _GENERATED_PATHS.discard(path)
            shutil.rmtree(Path(path).parent, ignore_errors=True)


def _snapshot_image(image) -> str:
    if (
        not image.packed_file
        and not image.is_dirty
        and image.filepath_raw
        and Path(bpy.path.abspath(image.filepath_raw)).is_file()
    ):
        return bpy.path.abspath(image.filepath_raw)
    width, height = map(int, image.size)
    if width <= 0 or height <= 0 or len(image.pixels) != width * height * 4:
        raise AssetTransferError("Image has no readable pixels")
    with _snapshot_path(".png") as path:
        # Image.copy() does not copy an edited pixel buffer. Copy the buffer
        # explicitly so exporting a painted/packed canvas cannot lose edits.
        pixels = array("f", [0.0]) * (width * height * 4)
        image.pixels.foreach_get(pixels)
        snapshot = bpy.data.images.new(
            "BAS Asset Snapshot", width=width, height=height, alpha=True,
            float_buffer=bool(image.is_float),
        )
        try:
            snapshot.colorspace_settings.name = image.colorspace_settings.name
            snapshot.alpha_mode = image.alpha_mode
            snapshot.pixels.foreach_set(pixels)
            snapshot.filepath_raw = path
            snapshot.file_format = "PNG"
            snapshot.save()
        finally:
            bpy.data.images.remove(snapshot)
    return path


def _evaluated_mesh_with_materials(obj, depsgraph):
    evaluated = obj.evaluated_get(depsgraph)
    mesh = bpy.data.meshes.new_from_object(
        evaluated, preserve_all_data_layers=True, depsgraph=depsgraph,
    )
    for index, slot in enumerate(evaluated.material_slots):
        # Evaluated IDs expire when the dependency graph updates. New mesh
        # datablocks must reference the original material, not its evaluated ID.
        material = slot.material.original if slot.material is not None else None
        if index < len(mesh.materials):
            mesh.materials[index] = material
        else:
            mesh.materials.append(material)
    return mesh


def _snapshot_model(context: bpy.types.Context, source: bpy.types.Object, *,
                    geometry: Sequence[bpy.types.Object] | None = None,
                    materials: tuple[bpy.types.Material | None, ...] | None = None) -> str:
    component = geometry is not None
    geometry = _model_geometry(source) if geometry is None else geometry
    if not geometry or (not component and _contains_instances(source)):
        return _snapshot_model_group(context, (source,))
    temporary_objects = []
    temporary_meshes = []
    depsgraph = context.evaluated_depsgraph_get()
    origin_inverse = source.matrix_world.inverted_safe()
    with _snapshot_path(".glb") as path, preserved_selection(context):
        try:
            for obj in geometry:
                mesh = _evaluated_mesh_with_materials(obj, depsgraph)
                temporary_meshes.append(mesh)
                if materials is not None:
                    mesh.materials.clear()
                    for material in materials:
                        mesh.materials.append(material)
                mesh.transform(origin_inverse @ obj.matrix_world)
                snapshot = bpy.data.objects.new("BAS Asset Snapshot", mesh)
                temporary_objects.append(snapshot)
                context.scene.collection.objects.link(snapshot)
                snapshot.matrix_world = Matrix.Identity(4)
                snapshot["bas_asset_snapshot"] = 1
            for obj in tuple(context.selected_objects):
                obj.select_set(False)
            for obj in temporary_objects:
                obj.select_set(True)
            context.view_layer.objects.active = temporary_objects[0]
            result = bpy.ops.export_scene.gltf(
                filepath=path, export_format="GLB", use_selection=True, use_active_scene=True,
                export_materials="EXPORT", export_animations=False,
                export_cameras=False, export_lights=False, export_extras=True,
            )
            if result != {"FINISHED"}:
                raise AssetTransferError("Failed to export model")
        finally:
            for obj in reversed(temporary_objects):
                bpy.data.objects.remove(obj, do_unlink=True)
            for mesh in temporary_meshes:
                if mesh.users == 0:
                    bpy.data.meshes.remove(mesh)
    return path


def _snapshot_model_group(context, sources) -> str:
    sources = tuple(sources)
    with model_preview_objects(context, sources) as geometry:
        return _snapshot_model_nodes(context, sources, geometry)


def _snapshot_model_nodes(context, sources, extra_geometry=()) -> str:
    """Export independent static nodes in one common coordinate system."""
    sources = tuple(sources)
    if not sources:
        raise AssetTransferError("Model source is unavailable")
    origin_inverse = Matrix.Translation(-sources[0].matrix_world.translation)
    depsgraph = context.evaluated_depsgraph_get()
    temporary_objects, temporary_meshes = [], []
    nodes = {}
    for source in sources:
        for obj in (source, *source.children_recursive):
            if obj.type in _GEOMETRY_TYPES or obj.type in {"EMPTY", "ARMATURE"}:
                nodes.setdefault(obj.as_pointer(), obj)
    for obj in extra_geometry:
        nodes.setdefault(obj.as_pointer(), obj)
    with _snapshot_path(".glb") as path, preserved_selection(context):
        try:
            snapshots = {}
            matrices = {}

            def depth(obj):
                parent = obj.parent
                return 1 + depth(parent) if parent is not None and parent.as_pointer() in nodes else 0

            for obj in sorted(nodes.values(), key=depth):
                parent = obj.parent
                parent_id = parent.as_pointer() if parent is not None else None
                parent_matrix = matrices.get(parent_id, Matrix.Identity(4))
                desired = origin_inverse @ obj.matrix_world
                location, rotation, scale = (parent_matrix.inverted_safe() @ desired).decompose()
                local = Matrix.LocRotScale(location, rotation, scale)
                world = parent_matrix @ local
                mesh = None
                if obj.type in _GEOMETRY_TYPES:
                    mesh = _evaluated_mesh_with_materials(obj, depsgraph)
                    temporary_meshes.append(mesh)
                    # glTF nodes store TRS transforms. Bake only the inherited
                    # shear residual into private geometry, retaining hierarchy.
                    mesh.transform(world.inverted_safe() @ desired)
                snapshot = bpy.data.objects.new(obj.name, mesh)
                temporary_objects.append(snapshot)
                context.scene.collection.objects.link(snapshot)
                snapshot.parent = snapshots.get(parent_id)
                snapshot.matrix_basis = local
                snapshot["bas_asset_snapshot"] = 1
                snapshot["bas_asset_group_snapshot"] = 1
                snapshots[obj.as_pointer()] = snapshot
                matrices[obj.as_pointer()] = world
            for obj in tuple(context.selected_objects):
                obj.select_set(False)
            for obj in temporary_objects:
                obj.select_set(True)
            context.view_layer.objects.active = temporary_objects[0]
            result = bpy.ops.export_scene.gltf(
                filepath=path, export_format="GLB", use_selection=True, use_active_scene=True,
                export_materials="EXPORT", export_animations=False,
                export_cameras=False, export_lights=False, export_extras=True,
            )
            if result != {"FINISHED"}:
                raise AssetTransferError("Failed to export model")
        finally:
            for obj in reversed(temporary_objects):
                bpy.data.objects.remove(obj, do_unlink=True)
            for mesh in temporary_meshes:
                if mesh.users == 0:
                    bpy.data.meshes.remove(mesh)
    return path


def _snapshot_camera(context, camera) -> str:
    from .render import (
        capture_render_context, render_scene_viewport_opengl_to_png,
        with_scene_render_output_settings,
    )

    if bpy.app.is_job_running("RENDER"):
        raise AssetTransferError("A render is already running")
    scene = context.scene
    space = context.space_data
    rv3d = getattr(space, "region_3d", None)
    old_camera = scene.camera
    old_local_camera = getattr(space, "camera", None)
    old_perspective = rv3d.view_perspective if rv3d is not None else None
    with _snapshot_path(".png") as path:
        try:
            scene.camera = camera
            if bpy.app.background:
                with with_scene_render_output_settings(scene, path):
                    result = bpy.ops.render.render("EXEC_DEFAULT", write_still=True)
                    if result != {"FINISHED"}:
                        raise AssetTransferError("Failed to capture camera")
            else:
                if rv3d is None or context.area.type != "VIEW_3D":
                    raise AssetTransferError("Camera capture requires a 3D viewport")
                space.camera = camera
                rv3d.view_perspective = "CAMERA"
                render_context = capture_render_context({
                    "scene": scene, "view_layer": context.view_layer,
                    "window": context.window, "area": context.area,
                    "region": context.region, "space_data": space,
                })
                render_scene_viewport_opengl_to_png(render_context, path)
        finally:
            scene.camera = old_camera
            if hasattr(space, "camera"):
                space.camera = old_local_camera
            if rv3d is not None and old_perspective is not None:
                rv3d.view_perspective = old_perspective
    return path


def _snapshot_model_reference(context, obj=None, model_path="", *, objects=None) -> str:
    from .model_reference_render import render_model_reference

    if obj is not None and _contains_instances(obj):
        with model_preview_objects(context, (obj,)) as geometry:
            return _snapshot_model_reference(context, objects=geometry)
    geometry = tuple(objects) if objects is not None else (_model_geometry(obj) if obj is not None else ())
    if not model_path and not geometry:
        raise AssetTransferError("Model contains no visible geometry for an image reference")
    with _snapshot_path(".png") as path:
        render_model_reference(
            context, path, objects=geometry,
            file_path=model_path,
        )
    return path


def materialize_drag_payload(context, payload):
    """Resolve a source into an independent file on Blender's main thread."""
    if current_thread() is not main_thread():
        raise AssetTransferError("Asset export must run on Blender's main thread")
    if payload.media_kind == "group":
        from .asset_group_transfer import materialize_group_payload

        return materialize_group_payload(context, payload)
    if not payload.scene_object:
        return replace(payload, path=_existing_file(payload.path))
    if payload.media_kind == "model" and getattr(payload, "scene_objects", ()):
        return replace(payload, path=_snapshot_model_group(context, source_models(context, payload)))
    obj = _source_object(context, payload)
    if payload.source == "scene_group_component" and payload.media_kind == "model":
        if obj.type not in _GEOMETRY_TYPES or get_canvas_type(obj) != "NONE":
            raise AssetTransferError("Source object is no longer a compatible asset")
        return replace(payload, path=_snapshot_model(context, obj, geometry=(obj,)))
    current = scene_asset_payload(context, obj)
    if payload.media_kind in {"image", "video"} and current is not None and current.media_kind == "group":
        current = scene_asset_payload(context, obj, _component=True)
    if current is None or current.media_kind != payload.media_kind:
        raise AssetTransferError("Source object is no longer a compatible asset")
    if obj.type == "CAMERA":
        path = _snapshot_camera(context, obj)
    elif payload.media_kind == "image":
        path = _snapshot_image(_object_image(obj))
    elif payload.media_kind == "video":
        path = _existing_file(find_video_path(obj) or "")
        if payload.path and bpy.path.abspath(payload.path) != path:
            raise AssetTransferError("Video source changed after the drag started")
    elif payload.media_kind == "model":
        path = _snapshot_model(context, obj)
    elif payload.media_kind == "splat":
        path = _snapshot_point_cloud(obj)
    else:
        raise AssetTransferError("This asset type cannot be exported")
    return replace(payload, path=path)


def _snapshot_point_cloud(obj) -> str:
    """The point cloud as the file it came from when that file is still there, else a native .blend of it.

    glTF cannot carry a point cloud, so a cloud built in Blender (or whose file
    moved) travels as a .blend holding only that object and its materials.
    """
    origin = read_asset_origin(obj)
    if origin is not None and origin.media_kind == "splat" and origin.path:
        source = Path(bpy.path.abspath(origin.path))
        if source.is_file():
            return str(source)
    with _snapshot_path(".blend") as path:
        bpy.data.libraries.write(path, {obj}, path_remap="ABSOLUTE", fake_user=False, compress=True)
    return path


def materialize_video_reference_payload(context, payload):
    """Freeze a video's displayed frame, or the first frame of an external file."""
    from .asset_video_preview import snapshot_video_preview

    if current_thread() is not main_thread():
        raise AssetTransferError("Asset export must run on Blender's main thread")
    resolved = materialize_drag_payload(context, payload)
    index = getattr(payload, "video_frame", -1)
    timestamp = getattr(payload, "video_time", -1.0)
    if timestamp < 0 and index < 0 and payload.scene_object:
        obj = _source_object(context, payload)
        timestamp = _video_frame_time(obj)
        if timestamp < 0:
            index = _video_frame_index(context, obj)
    path = snapshot_video_preview(resolved.path, frame_index=max(0, index), timestamp=timestamp,
                                  preview_path=getattr(payload, "preview_path", ""))
    return replace(payload, media_kind="image", path=path, source="video_snapshot", scene_object="", preview_path="")


def materialize_reference_payload(context, payload):
    """Resolve a dragged source for a reference list.

    Scene and file-backed models become isolated images captured from the
    current viewport direction, retaining their original source identity.
    """
    if current_thread() is not main_thread():
        raise AssetTransferError("Asset export must run on Blender's main thread")
    if payload.media_kind == "group":
        from .asset_group_transfer import materialize_group_reference

        return materialize_group_reference(context, payload)
    if payload.media_kind == "splat" and payload.scene_object:
        obj = _source_object(context, payload)
        current = scene_asset_payload(context, obj)
        if current is None or current.media_kind != "splat":
            raise AssetTransferError("Source object is no longer a compatible asset")
        path = _snapshot_model_reference(context, objects=(obj,))
        return replace(payload, media_kind="image", path=path, source="scene_model_snapshot", scene_object="")
    if payload.media_kind != "model":
        resolved = materialize_drag_payload(context, payload)
        if payload.media_kind == "video" and getattr(payload, "preview_path", ""):
            from .asset_video_preview import snapshot_video_preview

            preview = snapshot_video_preview(resolved.path, preview_path=payload.preview_path)
            resolved = replace(resolved, preview_path=preview)
        return resolved
    if payload.scene_object:
        if getattr(payload, "scene_objects", ()):
            path = _snapshot_model_reference(context, objects=_models_geometry(source_models(context, payload)))
            return replace(payload, media_kind="image", path=path,
                           source="scene_model_snapshot", scene_object="", scene_objects=(), model_structure="")
        obj = _source_object(context, payload)
        current = scene_asset_payload(context, obj)
        if current is None or current.media_kind != "model":
            raise AssetTransferError("Source object is no longer a compatible asset")
        path = _snapshot_model_reference(context, obj=obj)
        return replace(
            payload, media_kind="image", path=path,
            source="scene_model_snapshot", scene_object="", model_structure="",
        )
    model_path = _existing_file(payload.path)
    path = _snapshot_model_reference(context, model_path=model_path)
    return replace(
        payload, media_kind="image", path=path,
        source="model_thumbnail", scene_object="", model_structure="",
    )


def canvas_fit_factors(old_bounds, new_bounds, world_axis_lengths):
    """Fit a new X/Z canvas to the old world-space long edge, without stretch."""
    old_width, old_height = old_bounds
    new_width, new_height = new_bounds
    sx, sz = world_axis_lengths
    if min(old_width, old_height, new_width, new_height, sx, sz) <= 1e-9:
        raise AssetTransferError("Cannot replace a canvas with zero dimensions")
    long_edge = max(old_width * sx, old_height * sz)
    unit = long_edge / max(new_width, new_height)
    return unit / sx, unit / sz


def fit_canvas_mesh(target, replacement):
    def bounds(mesh):
        xs = [vertex.co.x for vertex in mesh.vertices]
        zs = [vertex.co.z for vertex in mesh.vertices]
        return max(xs) - min(xs), max(zs) - min(zs)

    basis = target.matrix_world.to_3x3()
    factors = canvas_fit_factors(
        bounds(target.data), bounds(replacement.data),
        ((basis @ Vector((1, 0, 0))).length, (basis @ Vector((0, 0, 1))).length),
    )
    replacement.data.transform(Matrix.Diagonal((factors[0], 1.0, factors[1], 1.0)))
    replacement.data.update()


class AssetDataTransaction:
    """Track only new datablocks so failed import never removes user data."""

    def __init__(self, context):
        self.context = context
        self.window = getattr(context, "window", None)
        self.scene = getattr(self.window, "scene", None)
        self.before = {
            name: set(getattr(bpy.data, name)) for name in _DATA_COLLECTIONS
            if hasattr(bpy.data, name)
        }
        self.image_fake_users = {image: image.use_fake_user for image in bpy.data.images}
        self.selection = tuple(context.selected_objects)
        self.active = context.view_layer.objects.active

    def cleanup(self, *, rollback=False):
        if rollback and self.window is not None and self.scene is not None and self.window.scene != self.scene:
            self.window.scene = self.scene
        for name, previous in self.before.items():
            collection = getattr(bpy.data, name)
            for item in tuple(collection):
                if item in previous:
                    continue
                if rollback and name in {"scenes", "objects", "collections"}:
                    collection.remove(item, do_unlink=True)
                elif item.users == 0 or (rollback and name == "images" and item.users == int(item.use_fake_user)):
                    collection.remove(item)
        if not rollback:
            return
        for image, fake_user in self.image_fake_users.items():
            image.use_fake_user = fake_user
        for obj in tuple(self.context.selected_objects):
            obj.select_set(False)
        for obj in self.selection:
            try:
                obj.select_set(True)
            except ReferenceError:
                pass
        try:
            self.context.view_layer.objects.active = self.active
        except ReferenceError:
            pass
