"""One undoable scene operation for an asset added or replaced by a drop."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import math
import shutil
import time
from uuid import uuid4

import bpy
from mathutils import Matrix, Quaternion, Vector
from ..utils.asset_arrangement_layout import LayoutBounds, layout_offsets

from ..i18n import OPS_TCTX, _T
from ..logger import logger
from ..studio.gui.asset_drag_payload import (IMAGE_EDIT_DOCUMENT_SOURCE, AssetDragPayload, iter_asset_leaves, iter_asset_payloads,
                                             scene_drop_compatible, scene_drop_replaceable)
from ..studio.inbox.milestones import capture_owner, record_milestone
from ..studio.gui.scene_drop_jobs import SceneDropStep, begin_scene_drop, finish_scene_drop
from ..studio.gui.scene_drop_placement import SceneDropPlacement, capture_scene_drop_placement
from ..utils.asset_transfer import (
    AssetDataTransaction, AssetTransferError, discard_materialized_payload,
    fit_canvas_mesh, materialize_drag_payload, scene_asset_payload,
    _source_object, source_models, _model_geometry, _evaluated_mesh_with_materials,
)
from ..utils.canvas_type import (
    CANVAS_TYPE_NONE, VIDEO_PATH_PROP, VIDEO_DURATION_PROP, VIDEO_WIDTH_PROP, VIDEO_HEIGHT_PROP, VIDEO_FPS_PROP,
    get_canvas_type, set_canvas_type,
)
from ..utils.placement_alignment import BOARD_CLEARANCE, face_frame, half_depth
from ..utils.drop_landing import LAYER_SHARE
from ..studio.assets.model_extents import record_model_extent
from ..utils.image_plane import face_board_to_view, import_image_as_plane
from ..utils.video_plane import import_video_as_plane
from ..utils.move_event import MoveEvent
from ..studio.core.model_import import (
    preprocess_imported_model_objects, _resolve_model_import,
    _run_scene_importer, filter_imported_model_objects, _import_model_objects, points_only_to_cloud,
    requires_provider_normalization,
)
from ..studio.core.splat_import import import_splat
from ..studio.core.retexture_request import is_model_material_result, result_faces_blender_front
from ..studio.clients.history.history import StudioHistory, StudioHistoryItem
from ..studio.core.asset_origin import payload_asset_origin, read_asset_origin, write_asset_origin
from .copy_material_image_to_clipboard import first_image_from_object_materials
from ..utils.ime_event import is_ime_event


_VIDEO_PROPERTIES = (
    VIDEO_PATH_PROP, VIDEO_DURATION_PROP, VIDEO_WIDTH_PROP, VIDEO_HEIGHT_PROP, VIDEO_FPS_PROP,
)


def _redraw_if_alive(area: bpy.types.Area) -> None:
    """Redraw ``area`` only while some screen still owns it.

    A closed window, a maximised area or a workspace switch frees the captured
    area; ``tag_redraw`` on it then dereferences freed memory and crashes
    Blender instead of raising. Struct ``==`` compares pointers only, so this
    search never reads the freed area.
    """
    if any(candidate == area for screen in bpy.data.screens for candidate in screen.areas):
        area.tag_redraw()


class _SceneDropRollbackError(RuntimeError):
    """The import owner could not restore its captured scene boundary."""


class _StepTransaction:
    """Own only data created inside our steps, never between modal ticks."""

    def __init__(self, context: bpy.types.Context) -> None:
        self.transaction = AssetDataTransaction(context)
        self.owned = {name: set() for name in self.transaction.before}
        self.changed_fake_users = {}

    @contextmanager
    def capture(self) -> Iterator[None]:
        before = {name: set(getattr(bpy.data, name)) for name in self.owned}
        fake_users = {image: image.use_fake_user for image in bpy.data.images}
        try:
            yield
        finally:
            for name, previous in before.items():
                self.owned[name].update(set(getattr(bpy.data, name)) - previous)
            for image, previous in fake_users.items():
                try:
                    if image.use_fake_user != previous:
                        self.changed_fake_users.setdefault(image, previous)
                except ReferenceError:
                    pass

    def cleanup(self, *, rollback: bool = False) -> None:
        self.transaction.before = {
            name: set(getattr(bpy.data, name)) - owned
            for name, owned in self.owned.items()
        }
        # Owned images are removed by rollback before fake-user restoration.
        # Iterate surviving, unowned IDs so deleted RNA references cannot be
        # restored either (another timer may have removed them between steps).
        self.transaction.image_fake_users = {
            image: self.changed_fake_users[image]
            for image in self.transaction.before["images"]
            if image in self.changed_fake_users
        }
        self.transaction.cleanup(rollback=rollback)


def _validate_canvas(obj):
    image = first_image_from_object_materials(obj)
    if image is None or min(image.size) <= 0:
        raise AssetTransferError("Source media could not be decoded")


def _set_static_world_matrix(obj, matrix):
    # A detached object can store only location, rotation and scale. Preserve
    # inherited shear (for example, a rotated child of a stretched parent) in
    # its private mesh instead of losing it during matrix decomposition.
    location, rotation, scale = matrix.decompose()
    local_matrix = Matrix.LocRotScale(location, rotation, scale)
    obj.data.transform(local_matrix.inverted_safe() @ matrix)
    obj.data.update()
    obj.matrix_world = local_matrix


def _import_static_model(context, path, *, preserve_file_orientation=False, face_front=False, weld=False):
    model_path, model_kind = _resolve_model_import(path)
    before = set(bpy.data.objects)
    try:
        _run_scene_importer(model_path, model_kind, context=context, weld=weld)
    except Exception as error:
        raise AssetTransferError(f"Failed to import model: {error}") from error
    imported = [obj for obj in bpy.data.objects if obj not in before]
    imported = filter_imported_model_objects(imported, model_kind)
    if not imported:
        raise AssetTransferError("Model contains no objects")
    if any(obj.get("bas_asset_group_snapshot") == 1 for obj in imported):
        for obj in imported:
            for key in ("bas_asset_group_snapshot", "bas_asset_snapshot"):
                if key in obj:
                    del obj[key]
        return _group_model_roots(context, imported, "Model Group")
    normalize_provider_model = (
        not preserve_file_orientation and requires_provider_normalization(model_kind)
    )
    if normalize_provider_model:
        preprocess_imported_model_objects(context, imported)
    meshes = [obj for obj in imported if obj.type == "MESH" and len(obj.data.vertices)]
    if not meshes:
        raise AssetTransferError("Model contains no mesh geometry")
    depsgraph = context.evaluated_depsgraph_get()
    for obj in meshes:
        if obj.get("bas_asset_snapshot") == 1:
            # Local scene snapshots already use Blender orientation. Undo the
            # history-model importer's provider-specific -90 degree correction.
            if normalize_provider_model:
                obj.data.transform(Matrix.Rotation(math.pi / 2, 4, "Z"))
            del obj["bas_asset_snapshot"]
        if obj.modifiers:
            mesh = _evaluated_mesh_with_materials(obj, depsgraph)
            obj.modifiers.clear()
            obj.data = mesh
        matrix = obj.matrix_world.copy()
        obj.parent = None
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        _set_static_world_matrix(obj, matrix)
    for obj in tuple(context.selected_objects):
        obj.select_set(False)
    for obj in meshes:
        obj.select_set(True)
    anchor = meshes[0]
    context.view_layer.objects.active = anchor
    if len(meshes) > 1:
        result = bpy.ops.object.join()
        if result != {"FINISHED"}:
            raise AssetTransferError("Failed to combine imported model")
    face_front = face_front and not normalize_provider_model
    if face_front:
        anchor.matrix_world = Matrix.Rotation(-math.pi / 2, 4, "Z") @ anchor.matrix_world
    if preserve_file_orientation or face_front:
        # Placement rotates the object's local axes. Bake file orientation into
        # its geometry first so dropping it does not discard imported Y/Z turns.
        with context.temp_override(selected_objects=[anchor], active_object=anchor, object=anchor):
            result = bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
        if result != {"FINISHED"}:
            raise AssetTransferError("Failed to preserve imported model orientation")
    for obj in imported:
        try:
            if obj != anchor and obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)
        except ReferenceError:
            pass
    return anchor


def _parent_preserving_world(obj, parent):
    matrix = obj.matrix_world.copy()
    obj.parent = parent
    obj.matrix_parent_inverse = parent.matrix_world.inverted_safe()
    obj.matrix_basis = matrix


def _group_model_roots(context, objects, label):
    members = set(objects)
    roots = [obj for obj in objects if obj.parent not in members]
    if len(roots) == 1:
        return roots[0]
    group = bpy.data.objects.new(label, None)
    context.scene.collection.objects.link(group)
    group.empty_display_type = "PLAIN_AXES"
    for obj in roots:
        _parent_preserving_world(obj, group)
    return group


def _copy_scene_model_hierarchy(context, payload):
    """Copy model nodes without merging geometry or modifying their sources."""
    sources = source_models(context, payload)
    nodes = {}
    for source in sources:
        for obj in (source, *source.children_recursive):
            if obj.type in {"MESH", "CURVE", "SURFACE", "FONT", "META", "EMPTY", "ARMATURE"}:
                nodes.setdefault(obj.as_pointer(), obj)
    depsgraph = context.evaluated_depsgraph_get()
    copies = {}
    for pointer, obj in nodes.items():
        if obj.type in {"EMPTY", "ARMATURE"}:
            copy = bpy.data.objects.new(obj.name, None)
            copy.empty_display_type = getattr(obj, "empty_display_type", "PLAIN_AXES")
            copy.empty_display_size = getattr(obj, "empty_display_size", 1.0)
        else:
            copy = bpy.data.objects.new(obj.name, _evaluated_mesh_with_materials(obj, depsgraph))
        context.scene.collection.objects.link(copy)
        if copy.type == "MESH":
            _set_static_world_matrix(copy, obj.matrix_world.copy())
        else:
            copy.matrix_world = obj.matrix_world.copy()
        copies[pointer] = copy
        write_asset_origin(copy, read_asset_origin(obj), recursive=False)
    # RNA accepts a sheared world matrix for Empty nodes, then decomposes it
    # when evaluating. Parent inverses must use that evaluated static matrix.
    context.view_layer.update()
    for pointer, obj in nodes.items():
        parent = obj.parent
        if parent is not None and parent.as_pointer() in copies:
            _parent_preserving_world(copies[pointer], copies[parent.as_pointer()])
    roots = [copies[source.as_pointer()] for source in sources]
    if getattr(payload, "scene_objects", ()):
        group = bpy.data.objects.new(payload.label or "Model Group", None)
        context.scene.collection.objects.link(group)
        group.matrix_world.translation = sources[0].matrix_world.translation
        for copy in roots:
            _parent_preserving_world(copy, group)
        return group
    return roots[0]


def _asset_world_points(obj: bpy.types.Object) -> list[Vector]:
    geometry = [child for child in (obj, *obj.children_recursive)
                if child.type in {"MESH", "CURVE", "SURFACE", "FONT", "META", "POINTCLOUD"}]
    return ([child.matrix_world @ Vector(corner) for child in geometry for corner in child.bound_box]
            or [obj.matrix_world.translation.copy()])


def _apply_placement_alignment(
    context: bpy.types.Context, roots: tuple[bpy.types.Object, ...], placement: SceneDropPlacement,
) -> None:
    """Move complete hierarchies together without replacing authored rotations.

    The wheel's ``spin`` turns them about Z through the location first, then the
    surface tips them, as ``utils/drop_landing.py`` previews it.
    """
    if placement.spin:
        location = Vector(placement.location)
        turn = (Matrix.Translation(location) @ Matrix.Rotation(placement.spin, 4, "Z")
                @ Matrix.Translation(-location))
        for obj in roots:
            obj.matrix_world = turn @ obj.matrix_world
    if placement.align_to_normal:
        location = Vector(placement.location)
        rotation = Vector((0, 0, 1)).rotation_difference(Vector(placement.normal).normalized())
        transform = Matrix.Translation(location) @ rotation.to_matrix().to_4x4() @ Matrix.Translation(-location)
        for obj in roots:
            obj.matrix_world = transform @ obj.matrix_world
    if placement.push:
        # An upright asset dropped on a board stands in front of it, its back at the board's face.
        context.view_layer.update()
        push = Vector(placement.push)
        points = [point for obj in roots for point in _asset_world_points(obj)]
        offset = push * (half_depth(points, push) + BOARD_CLEARANCE)
        for obj in roots:
            obj.matrix_world.translation += offset
    if placement.ground:
        context.view_layer.update()
        lowest = min(point.z for obj in roots for point in _asset_world_points(obj))
        if lowest < 0:
            for obj in roots:
                obj.matrix_world.translation.z -= lowest


def _place_new_asset(
    context: bpy.types.Context, obj: bpy.types.Object, placement: SceneDropPlacement, *, board: bool,
    face_view: bool = False,
) -> None:
    context.view_layer.update()
    location = Vector(placement.location)
    if face_view and placement.view:
        # An image dragged out of the image editor becomes a board facing the viewer, centred on the drop point.
        rotation = Quaternion(placement.view[:4])
        face_board_to_view(obj, rotation, placement.view[4], location)
        return
    if board:
        # Boards already have their upright orientation baked into the mesh.
        obj.matrix_world.translation = location
    else:
        points = _asset_world_points(obj)
        anchor = Vector(((min(p.x for p in points) + max(p.x for p in points)) * 0.5,
                         (min(p.y for p in points) + max(p.y for p in points)) * 0.5,
                         min(p.z for p in points)))
        obj.matrix_world.translation += location - anchor
    _apply_placement_alignment(context, (obj,), placement)


def _place_layer(context: bpy.types.Context, obj: bpy.types.Object, board: bpy.types.Object,
                 placement: SceneDropPlacement) -> None:
    """Stand a new picture just in front of ``board``, centred on the drop point and facing the viewer."""
    context.view_layer.update()
    location, front = Vector(placement.location), Vector(placement.normal)
    rotation = board.matrix_world.to_quaternion().to_matrix()
    if (rotation @ Vector((0.0, -1.0, 0.0))).dot(front) < 0.0:
        # Boards face -Y; seen from behind, the layer turns so its picture faces the viewer.
        rotation = rotation @ Matrix.Rotation(math.pi, 3, "Z")
    corners = [board.matrix_world @ Vector(corner) for corner in board.bound_box]
    board_height = half_depth(corners, rotation @ Vector((0.0, 0.0, 1.0))) * 2.0
    mesh_height = max((vertex.co.z for vertex in obj.data.vertices), default=0.0)
    if min(board_height, mesh_height) <= 1e-9:
        raise AssetTransferError("Cannot layer a picture on a board with zero dimensions")
    height = board_height * LAYER_SHARE
    clearance = max(BOARD_CLEARANCE, board_height * .01)
    origin = location + front * clearance - rotation @ Vector((0.0, 0.0, height * .5))
    obj.matrix_world = Matrix.LocRotScale(origin, rotation, Vector((1.0, 1.0, 1.0)) * (height / mesh_height))


def _place_on_face(context: bpy.types.Context, obj: bpy.types.Object, placement: SceneDropPlacement) -> None:
    """Stick a new picture to the upright model face under the pointer, centred there like a poster."""
    context.view_layer.update()
    x_axis, y_axis, z_axis = face_frame(Vector(placement.normal))
    rotation = Matrix((x_axis, y_axis, z_axis)).transposed()
    height = max((vertex.co.z for vertex in obj.data.vertices), default=0.0)
    if height <= 1e-9:
        raise AssetTransferError("Cannot stick a picture with zero height")
    origin = Vector(placement.location) - y_axis * BOARD_CLEARANCE - z_axis * (height * .5)
    obj.matrix_world = Matrix.LocRotScale(origin, rotation, Vector((1.0, 1.0, 1.0)))


def _record_imported_extent(context: bpy.types.Context, payload: AssetDragPayload, obj: bpy.types.Object) -> None:
    """Remember how big a newly imported model is, so its next drag previews the real size."""
    if payload.media_kind != "model" or not payload.path:
        return
    context.view_layer.update()
    points = _asset_world_points(obj)
    size = tuple(max(point[axis] for point in points) - min(point[axis] for point in points) for axis in range(3))
    try:
        record_model_extent(payload.path, size)
    except OSError:
        logger.debug("Cannot record the model size", exc_info=True)


def _fit_height(target: bpy.types.Object, mesh: bpy.types.Mesh) -> None:
    """Scale ``mesh`` for ``target`` to the old geometry's world height, standing where it stood."""
    matrix = target.matrix_world
    old = [matrix @ Vector(corner) for corner in target.bound_box]
    new = [matrix @ vertex.co for vertex in mesh.vertices]
    old_height = max(point.z for point in old) - min(point.z for point in old)
    new_height = max((point.z for point in new), default=0.0) - min((point.z for point in new), default=0.0)
    if min(old_height, new_height) <= 1e-9:
        raise AssetTransferError("Cannot replace an object with zero height")

    def base(points):
        return Vector(((min(point.x for point in points) + max(point.x for point in points)) * .5,
                       (min(point.y for point in points) + max(point.y for point in points)) * .5,
                       min(point.z for point in points)))

    scale = old_height / new_height
    # Scaling about the local origin scales the world offsets from the object's origin alike.
    origin = matrix.translation
    scaled_base = origin + (base(new) - origin) * scale
    shift = matrix.to_3x3().inverted_safe() @ (base(old) - scaled_base)
    mesh.transform(Matrix.Translation(shift) @ Matrix.Scale(scale, 4))
    mesh.update()


def _world_bounds(obj: bpy.types.Object) -> tuple[Vector, Vector]:
    points = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    return (Vector(tuple(min(point[axis] for point in points) for axis in range(3))),
            Vector(tuple(max(point[axis] for point in points) for axis in range(3))))


def _swap_object(context: bpy.types.Context, target: bpy.types.Object,
                 replacement: bpy.types.Object) -> Callable[[], None]:
    """Replace a point cloud, or replace something with one, by swapping objects.

    A point cloud's data cannot go into a mesh object or the reverse, so the
    replacement object takes the target's place: its transform and height
    (standing where the old one stood), name, parent and collections. The
    returned function puts the old object back.
    """
    context.view_layer.update()
    old_low, old_high = _world_bounds(target)
    replacement.matrix_world = target.matrix_world.copy()
    context.view_layer.update()
    new_low, new_high = _world_bounds(replacement)
    old_height, new_height = old_high.z - old_low.z, new_high.z - new_low.z
    if min(old_height, new_height) <= 1e-9:
        raise AssetTransferError("Cannot replace an object with zero height")
    scale = old_height / new_height
    # Scale about the old base so the new content stands where the old one stood.
    base_old = Vector(((old_low.x + old_high.x) * .5, (old_low.y + old_high.y) * .5, old_low.z))
    base_new = Vector(((new_low.x + new_high.x) * .5, (new_low.y + new_high.y) * .5, new_low.z))
    fitted = (Matrix.Translation(base_old) @ Matrix.Scale(scale, 4) @ Matrix.Translation(-base_new)
              @ replacement.matrix_world)
    collections = tuple(target.users_collection)
    parent, parent_inverse = target.parent, target.matrix_parent_inverse.copy()
    name = target.name
    for collection in tuple(replacement.users_collection):
        collection.objects.unlink(replacement)
    for collection in collections:
        collection.objects.link(replacement)
    replacement.parent = parent
    replacement.matrix_world = fitted
    for collection in collections:
        collection.objects.unlink(target)
    target.name = name + ".replaced"
    replacement.name = name

    def restore() -> None:
        replacement.name = replacement.name + ".discarded"
        target.name = name
        for collection in collections:
            if target.name not in collection.objects:
                collection.objects.link(target)
            if replacement.name in collection.objects:
                collection.objects.unlink(replacement)
        target.parent, target.matrix_parent_inverse = parent, parent_inverse

    return restore


def _replace_contents(
    target: bpy.types.Object, replacement: bpy.types.Object, media_kind: str,
) -> Callable[[], None]:
    if target.type != "MESH" or replacement.type != "MESH":
        raise AssetTransferError("This object cannot be replaced")
    board_target = get_canvas_type(target) != CANVAS_TYPE_NONE
    if media_kind in {"image", "video"} and board_target:
        fit_canvas_mesh(target, replacement)
    elif media_kind in {"image", "video"} or board_target:
        # A model and a board replace each other at the old object's height.
        _fit_height(target, replacement.data)
    old_data = target.data
    old_materials = [(slot.link, slot.material) for slot in target.material_slots]
    old_video = {key: target[key] for key in _VIDEO_PROPERTIES if key in target}
    old_canvas = get_canvas_type(target)
    old_origin = read_asset_origin(target)

    def restore() -> None:
        target.data = old_data
        for slot, (link, material) in zip(target.material_slots, old_materials):
            slot.link = link
            if link == "OBJECT":
                slot.material = material
        for key in _VIDEO_PROPERTIES:
            if key in old_video:
                target[key] = old_video[key]
            elif key in target:
                del target[key]
        set_canvas_type(target, old_canvas)
        write_asset_origin(target, old_origin, recursive=False)

    try:
        target.data = replacement.data
        for slot in target.material_slots:
            slot.link = "DATA"
        # The object takes the new content's kind and video properties: an
        # image may replace a video board, a model a board and the reverse.
        set_canvas_type(target, get_canvas_type(replacement))
        write_asset_origin(target, read_asset_origin(replacement), recursive=False)
        for key in _VIDEO_PROPERTIES:
            if key in replacement:
                target[key] = replacement[key]
            elif key in target:
                del target[key]
    except Exception:
        restore()
        raise
    return restore


def _history_item(payload: AssetDragPayload) -> StudioHistoryItem | None:
    history = StudioHistory.get_instance()
    item = history.find_by_task_identity(payload.task_identity) if payload.task_identity else None
    if item is None and payload.task_id:
        item = history.find_by_task_id(payload.task_id)
    return item


def _model_material_history_model(payload: AssetDragPayload) -> bool:
    """Whether a history model is a model-material result, whose glTF meshes are welded on import."""
    if payload.source != "history":
        return False
    item = _history_item(payload)
    return item is not None and is_model_material_result(item.spec.action)


def _provider_facing_history_model(payload: AssetDragPayload) -> bool:
    """Whether a history model faces the provider's front (+X) and needs the -90 degree Z turn.

    A texture result made from an uploaded scene snapshot already faces Blender's front.
    """
    if payload.source != "history":
        return False
    item = _history_item(payload)
    if item is None:
        return True
    source_task = item.spec.params.get("source_task")
    return not result_faces_blender_front(item.spec.action, source_task if isinstance(source_task, str) else "")


def _import_editable_model(context: bpy.types.Context, payload: AssetDragPayload) -> bpy.types.Object:
    imported = _import_model_objects(payload.path, context=context,
                                     provider_front=_provider_facing_history_model(payload),
                                     weld=_model_material_history_model(payload))
    # A scanned PLY holds only points: place it as a point cloud rather than an invisible vertex mesh.
    imported = points_only_to_cloud(context, imported)
    # Scene snapshots already carry Blender orientation. The shared importer
    # normalizes interchange meshes for provider models, so restore snapshots.
    # Provider GLBs face +X after Blender's glTF import; the importer turns and
    # applies them (provider_front) so they face the Front view at zero rotation.
    _path, kind = _resolve_model_import(payload.path)
    for obj in imported:
        if (
            obj.type == "MESH"
            and obj.get("bas_asset_snapshot") == 1
            and requires_provider_normalization(kind)
        ):
            obj.data.transform(Matrix.Rotation(math.pi / 2, 4, "Z"))
        for marker in ("bas_asset_group_snapshot", "bas_asset_snapshot"):
            if marker in obj:
                del obj[marker]
    return _group_model_roots(context, imported, payload.label or "Model Group")


def _import_payload_asset(context: bpy.types.Context, payload: AssetDragPayload) -> bpy.types.Object:
    if payload.media_kind == "group":
        from ..utils.asset_group import asset_group_members

        obj = import_group_members(context, asset_group_members(payload.path), label=payload.label)
    elif payload.media_kind == "image":
        obj = import_image_as_plane(context, payload.path, display_name=payload.label)
    elif payload.media_kind == "video":
        obj = import_video_as_plane(context, payload.path, display_name=payload.label)
    elif payload.media_kind == "splat":
        obj = import_splat(context, payload.path, payload.label)
    elif payload.scene_object or payload.source in {"scene", "scene_empty", "scene_group_component"}:
        # Scene exports are already evaluated Blender snapshots. Their group
        # markers bypass provider normalization in this established importer,
        # preserving nested transforms and collection-instance layout.
        obj = _import_static_model(context, payload.path)
    else:
        obj = _import_editable_model(context, payload)
    if obj is None:
        raise AssetTransferError("Failed to import asset")
    if payload.media_kind in {"image", "video"}:
        _validate_canvas(obj)
    write_asset_origin(obj, payload_asset_origin(payload))
    return obj


def import_group_members(context, members, *, label="Resource Group", preview=False, owned_media=None):
    import shutil

    owned = []
    try:
        root = _import_group_members(context, members, label=label, preview=preview, _owned=owned)
        if owned_media is not None:
            owned_media.extend(owned)
        return root
    except Exception:
        for directory in owned:
            shutil.rmtree(directory, ignore_errors=True)
        raise


def _import_group_members(context, members, *, label="Resource Group", preview=False, _depth=0, _count=None, _owned=None):
    """Restore typed members under one root; matrices are common-root relative."""
    from pathlib import Path
    import shutil
    from ..utils import get_temp_folder
    from ..utils.asset_group import asset_group_members

    if _depth >= 8:
        raise AssetTransferError("Resource groups are nested too deeply")
    count = _count if _count is not None else [0]
    root = bpy.data.objects.new(label or "Resource Group", None)
    context.scene.collection.objects.link(root)
    root["bas_asset_group"] = 1
    objects, unspecified = [], []
    media_directory = None
    for index, item in enumerate(members):
        kind = item["media_kind"]
        if kind == "group":
            obj = _import_group_members(context, item.get("members") or asset_group_members(item["path"]), label=item.get("label", ""),
                                        preview=preview, _depth=_depth + 1, _count=count, _owned=_owned)
        else:
            count[0] += 1
            if count[0] > 256:
                raise AssetTransferError("Resource group contains too many assets")
            if kind == "audio":
                if preview:
                    obj = bpy.data.objects.new(item.get("label") or "Audio", None)
                    context.scene.collection.objects.link(obj)
                    objects.append(obj)
                    continue
                raise AssetTransferError("Audio assets cannot be placed in the scene")
            path = item["path"]
            actual_kind = kind
            if preview and kind == "video":
                path = item.get("preview_path")
                if not path:
                    raise AssetTransferError("Resource group video frame is unavailable")
                actual_kind = "image"
            elif kind in {"video", "image"} and not preview:
                # A scene may outlive the process-owned extraction cache.
                if media_directory is None:
                    media_directory = Path(get_temp_folder(prefix="bas_group_scene_media_"))
                    _owned.append(media_directory)
                persistent = media_directory / f"{index}{Path(path).suffix}"
                shutil.copyfile(path, persistent)
                path = str(persistent)
            value = AssetDragPayload(actual_kind, path=path, source=item.get("source", "external_file"),
                                     model_structure=item.get("model_structure", "") if actual_kind == "model" else "")
            obj = _import_payload_asset(context, value)
            if kind == "video" and not preview:
                from ..studio.gui.scene_video_state import POSITION_PROP, PAUSED_PROP

                timestamp = item.get("video_time", -1.0)
                obj[POSITION_PROP] = max(0.0, timestamp) if timestamp >= 0 else max(0, item.get("video_frame", 0)) / max(1, obj.get(VIDEO_FPS_PROP, 24))
                obj[PAUSED_PROP] = True
        obj.name = item.get("label") or obj.name
        matrix = item.get("matrix")
        if matrix is not None:
            imported_matrix = obj.matrix_world.copy()
            desired = Matrix(matrix) @ imported_matrix if kind in {"model", "splat"} else Matrix(matrix)
            if obj.type == "MESH" and not obj.children:
                _set_static_world_matrix(obj, desired)
            else:
                obj.matrix_world = desired
        else:
            unspecified.append(obj)
        objects.append(obj)
    context.view_layer.update()
    columns = math.ceil(math.sqrt(max(1, len(unspecified))))
    for index, obj in enumerate(unspecified):
        points = _asset_world_points(obj)
        center = Vector(((min(p.x for p in points) + max(p.x for p in points)) * 0.5,
                         (min(p.y for p in points) + max(p.y for p in points)) * 0.5,
                         min(p.z for p in points)))
        obj.matrix_world.translation += Vector(((index % columns) * 2.0, (index // columns) * 2.0, 0)) - center
    context.view_layer.update()
    for index, obj in enumerate(objects):
        parent_index = members[index].get("parent", -1)
        _parent_preserving_world(obj, objects[parent_index] if 0 <= parent_index < index else root)
    return root


def _copy_scene_asset(context, payload):
    from ..utils.asset_transfer import _contains_instances

    if payload.media_kind == "model" and _contains_instances(_source_object(context, payload)):
        source = _source_object(context, payload)
        resolved = materialize_drag_payload(context, payload)
        try:
            obj = _import_payload_asset(context, resolved)
            obj.matrix_world.translation += source.matrix_world.translation
            return obj
        finally:
            discard_materialized_payload(payload, resolved)
    if payload.media_kind == "model" and (
        getattr(payload, "scene_objects", ()) or payload.source == "scene_empty"
    ):
        return _copy_scene_model_hierarchy(context, payload)
    source = _source_object(context, payload)
    current = scene_asset_payload(context, source)
    if current is None or current.media_kind != payload.media_kind:
        raise AssetTransferError("Source object is no longer a compatible asset")
    if source.type == "CAMERA":
        return None
    if payload.media_kind == "splat":
        # A point cloud copies as itself: its points and materials, a new object at the same place.
        copy = source.copy()
        copy.data = source.data.copy()
        copy.parent = None
        copy.animation_data_clear()
        context.scene.collection.objects.link(copy)
        copy.matrix_world = source.matrix_world.copy()
        for obj in tuple(context.selected_objects):
            obj.select_set(False)
        copy.select_set(True)
        context.view_layer.objects.active = copy
        write_asset_origin(copy, read_asset_origin(source), recursive=False)
        return copy
    geometry = _model_geometry(source) if payload.media_kind == "model" else (source,)
    if not geometry:
        raise AssetTransferError("Model contains no geometry")
    depsgraph = context.evaluated_depsgraph_get()
    copies = []
    for obj in geometry:
        mesh = _evaluated_mesh_with_materials(obj, depsgraph)
        if payload.media_kind in {"image", "video"}:
            copy = obj.copy()
            copy.data = mesh
            copy.modifiers.clear()
            copy.constraints.clear()
            copy.animation_data_clear()
        else:
            copy = bpy.data.objects.new(obj.name, mesh)
        copy.parent = None
        context.scene.collection.objects.link(copy)
        _set_static_world_matrix(copy, obj.matrix_world.copy())
        copies.append(copy)
    for obj in tuple(context.selected_objects):
        obj.select_set(False)
    for obj in copies:
        obj.select_set(True)
    anchor = copies[0]
    context.view_layer.objects.active = anchor
    if len(copies) > 1 and bpy.ops.object.join() != {"FINISHED"}:
        raise AssetTransferError("Failed to combine imported model")
    anchor.name = source.name
    write_asset_origin(anchor, read_asset_origin(source), recursive=False)
    return anchor


def _scene_root_items(context, items):
    """A model source already contains its geometric descendants."""
    resolved = [(item, _source_object(context, item) if item.scene_object else None)
                for item in items]
    model_sets = [(item, source_models(context, item) if getattr(item, "scene_objects", ()) else (obj,))
                  for item, obj in resolved if obj is not None and item.media_kind in {"model", "group"}]
    models = {model.as_pointer() for _item, sources in model_sets for model in sources}
    grouped = {child.as_pointer() for item, sources in model_sets if getattr(item, "scene_objects", ())
               for source in sources for child in (source, *source.children_recursive)}
    roots = []
    for item, obj in resolved:
        if getattr(item, "scene_objects", ()):
            roots.append(item)
            continue
        if obj is None or obj.type == "CAMERA":
            roots.append(item)
            continue
        if obj.as_pointer() in grouped:
            continue
        parent = obj.parent
        while parent is not None and parent.as_pointer() not in models:
            parent = parent.parent
        if parent is None:
            roots.append(item)
    return tuple(roots)


class BAS_OT_drop_asset(MoveEvent, bpy.types.Operator):
    bl_idname = "bas.drop_asset"
    bl_label = "Drop Asset"
    bl_description = "Place an asset in the scene or replace compatible content"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    payload_json: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    placement_json: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    mouse_position: bpy.props.IntVectorProperty(size=2, options={"HIDDEN", "SKIP_SAVE"})
    target_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    inbox_owner_key: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    inbox_event_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return bool(context.area and context.area.type == "VIEW_3D" and context.mode == "OBJECT")

    def execute(self, context: bpy.types.Context) -> set[str]:
        """Synchronous script/redo path shares the interactive transaction."""
        payload = AssetDragPayload.from_bytes(self.payload_json)
        if payload is None or any(item.media_kind == "material" for item in iter_asset_leaves(payload)):
            self.report({"ERROR"}, _T("Invalid asset payload"))
            return {"CANCELLED"}
        self._capture_inbox_action(iter_asset_payloads(payload))
        try:
            self._capture_placement(context)
        except Exception as error:
            self.report({"ERROR"}, _T(str(error)))
            return {"CANCELLED"}
        return self._run_steps(self._steps(context, payload))

    def _capture_inbox_action(self, items: tuple[AssetDragPayload, ...]) -> None:
        if not self.inbox_event_id:
            self.inbox_event_id = uuid4().hex
            # Moving or duplicating existing scene content is not an import.
            if any(item.path and not item.scene_object and not item.scene_objects
                   and not item.source.startswith("scene") for item in items):
                self.inbox_owner_key = capture_owner()

    def _capture_placement(self, context: bpy.types.Context) -> None:
        self._placement = (SceneDropPlacement.from_json(self.placement_json) if self.placement_json
                           else capture_scene_drop_placement(context, tuple(self.mouse_position)))
        # Redo must replay this location even after the viewport has moved.
        self.placement_json = self._placement.to_json()

    def _run_steps(self, steps: Iterator[SceneDropStep]) -> set[str]:
        try:
            for _step in steps:
                pass
        except Exception as error:
            logger.exception("Scene asset drop failed")
            self.report({"ERROR"}, _T("Asset batch transfer failed") + ": " + _T(str(error)))
            return {"CANCELLED"}
        record_milestone(self.inbox_owner_key, "scene_imported", self.inbox_event_id)
        return {"FINISHED"}

    def _execute_batch(self, context: bpy.types.Context, items: tuple[AssetDragPayload, ...]) -> set[str]:
        self._capture_inbox_action(items)
        self._capture_placement(context)
        return self._run_steps(self._batch_steps(context, items))

    def _steps(self, context: bpy.types.Context, payload: AssetDragPayload) -> Iterator[SceneDropStep]:
        items = iter_asset_payloads(payload)
        if len(items) > 1 or payload.media_kind == "group" or payload.scene_objects or payload.source == "scene_empty":
            return self._batch_steps(context, items)
        return self._single_steps(context, payload)

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        payload = AssetDragPayload.from_bytes(self.payload_json)
        if payload is None or any(item.media_kind == "material" for item in iter_asset_leaves(payload)):
            self.report({"ERROR"}, _T("Invalid asset payload"))
            return {"CANCELLED"}
        self._capture_inbox_action(iter_asset_payloads(payload))
        try:
            self._capture_placement(context)
        except Exception as error:
            logger.exception("Could not capture the scene drop destination")
            self.report({"ERROR"}, _T(str(error)))
            return {"CANCELLED"}
        try:
            self._job = begin_scene_drop(payload, len(iter_asset_payloads(payload)))
        except ValueError as error:
            self.report({"WARNING"}, _T(str(error)))
            return {"CANCELLED"}
        self._window, self._area, self._region = context.window, context.area, context.region
        self._scene, self._view_layer = context.scene, context.view_layer
        self._target = context.scene.objects.get(self.target_name) if self.target_name else None
        self._manager = context.window_manager
        self._iterator = self._steps(context, payload)
        self._next_step_at = time.monotonic()
        self._done = False
        self._navigating = False
        self._timer = None
        self._job.close = lambda: self._finish("cancelled")
        self._replaced = None
        result = self._advance_steps(context)
        if result != {"RUNNING_MODAL"}:
            return result
        try:
            self._timer = self._manager.event_timer_add(0.016, window=self._window)
            self._manager.modal_handler_add(self)
        except Exception as error:
            logger.exception("Could not begin the scene import")
            return self._finish("error", str(error))
        self._area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _advance_steps(self, context: bpy.types.Context) -> set[str]:
        """Use a short main-thread budget between indivisible importer calls."""
        deadline = time.monotonic() + 0.008
        try:
            with context.temp_override(window=self._window, area=self._area, region=self._region):
                while True:
                    if self._job.cancel_requested:
                        return self._finish("cancelled")
                    self._job.step = next(self._iterator)
                    self._job.status = "running"
                    # Blender's synchronous importer cannot be preempted. Yield
                    # immediately after any expensive step instead of sleeping.
                    if time.monotonic() >= deadline:
                        break
        except StopIteration:
            return self._finish("completed")
        except Exception as error:
            logger.exception("Scene asset drop failed")
            return self._finish("rollback_failed" if isinstance(error, _SceneDropRollbackError) else "error", str(error))
        self._area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _valid_context(self, context: bpy.types.Context) -> bool:
        try:
            if self.target_name:
                if self._target is None or self._scene.objects.get(self._target.name) != self._target:
                    return False
                # A rename does not replace the destination. Keep the pointer
                # frozen and use its current name for final content replacement.
                self.target_name = self._target.name
            return (context.window == self._window and self._window.scene == self._scene
                    and self._window.view_layer == self._view_layer
                    and self._area in tuple(self._window.screen.areas)
                    and self._area.type == "VIEW_3D" and self._region in tuple(self._area.regions)
                    and context.mode == "OBJECT")
        except (ReferenceError, RuntimeError):
            return False

    def _finish(self, status: str, message: str = "") -> set[str]:
        if not self._done:
            self._done = True
            try:
                self._iterator.close()
            except Exception as error:
                logger.exception("Could not finish the scene import rollback")
                status, message = "rollback_failed", str(error)
            finally:
                if self._timer is not None:
                    try:
                        self._manager.event_timer_remove(self._timer)
                    except (ReferenceError, RuntimeError):
                        pass
                    self._timer = None
                if status == "completed":
                    self._job.replaced = self._replaced
                finish_scene_drop(self._job, status, message)
                if status == "completed":
                    record_milestone(self.inbox_owner_key, "scene_imported", self.inbox_event_id)
                try:
                    _redraw_if_alive(self._area)
                except (ReferenceError, RuntimeError):
                    pass
        return {"FINISHED"} if status == "completed" else {"CANCELLED"}

    def cancel(self, context: bpy.types.Context) -> None:
        self._finish("cancelled")

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        if self._done:
            return {"CANCELLED"}
        if event.type == "ESC" and event.value == "PRESS":
            self._job.cancel_requested = True
        elif event.type == "LEFTMOUSE" and event.value == "PRESS" and self._job.cancel_rect:
            left, bottom, right, top = self._job.cancel_rect
            if left <= event.mouse_x <= right and bottom <= event.mouse_y <= top:
                self._job.cancel_requested = True
        if self._job.cancel_requested:
            return self._finish("cancelled")
        if not self._valid_context(context):
            return self._finish("error", "The drop destination changed; drag the asset again")
        if event.type == "TIMER":
            # Blender Event does not expose which WindowManager timer fired.
            # Rate-limit our work and let the Studio host use intervening ticks.
            now = time.monotonic()
            if now < self._next_step_at:
                return {"PASS_THROUGH"}
            self._next_step_at = now + 0.016
            return self._advance_steps(context)
        # Placement is frozen, so native view navigation is safe between import
        # chunks. Keep scene edits and undo gated until this transaction ends.
        if event.type == "MIDDLEMOUSE":
            self._navigating = event.value != "RELEASE"
            return {"PASS_THROUGH"}
        if event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELINMOUSE", "WHEELOUTMOUSE",
                          "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE", "MOUSESMARTZOOM", "NDOF_MOTION"}:
            return {"PASS_THROUGH"}
        if self._navigating and event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            return {"PASS_THROUGH"}
        return {"RUNNING_MODAL"}

    def _single_steps(self, context: bpy.types.Context, payload: AssetDragPayload) -> Iterator[SceneDropStep]:
        # An edited image always lands as a new board; it never replaces what lies under the pointer.
        target_name = "" if payload.source == IMAGE_EDIT_DOCUMENT_SOURCE else self.target_name
        target = context.scene.objects.get(target_name) if target_name else None
        if target_name and target is None:
            raise AssetTransferError("Target object no longer exists")
        target_payload = scene_asset_payload(context, target) if target else None
        target_kind = target_payload.media_kind if target_payload else None
        if (
            (target is not None and (target_kind is None or target.type not in {"MESH", "POINTCLOUD"}
                                     or not scene_drop_replaceable(payload.media_kind, target_kind)))
            or not scene_drop_compatible(payload.media_kind, None)
        ):
            raise AssetTransferError("This asset type is not compatible with the target")
        layer = context.scene.objects.get(self._placement.layer) if self._placement.layer and target is None else None
        transaction = _StepTransaction(context)
        materialized = None
        restore_target = None
        swapped = None
        committed = False
        try:
            yield SceneDropStep("Preparing scene assets", 1, 1, payload.label)
            with transaction.capture():
                # A point cloud already in the scene copies as itself; there may be no file to import.
                scene_cloud = payload.media_kind == "splat" and bool(payload.scene_object)
                materialized = payload if scene_cloud else materialize_drag_payload(context, payload)
                if materialized.media_kind == "model":
                    _resolve_model_import(materialized.path)
            yield SceneDropStep("Importing scene assets", 1, 1, payload.label)
            with transaction.capture():
                if scene_cloud:
                    obj = _copy_scene_asset(context, payload)
                elif target is not None and materialized.media_kind == "model":
                    # Replacing a mesh's contents intentionally produces one
                    # static mesh; new models keep all editable imported nodes.
                    obj = _import_static_model(context, materialized.path,
                                               preserve_file_orientation=materialized.source == "external_file",
                                               face_front=_provider_facing_history_model(materialized),
                                               weld=_model_material_history_model(materialized))
                    write_asset_origin(obj, payload_asset_origin(materialized))
                else:
                    obj = _import_payload_asset(context, materialized)
                    _record_imported_extent(context, payload, obj)
            yield SceneDropStep("Placing scene assets", 1, 1, payload.label)
            with transaction.capture():
                if target is not None:
                    if context.scene.objects.get(target.name) != target:
                        raise AssetTransferError("Target object no longer exists")
                    if target.type == "POINTCLOUD" or obj.type == "POINTCLOUD":
                        # Objects of different kinds swap; the old one leaves the scene once committed.
                        self._replaced = (target.name, payload.label or target.name)
                        restore_target = _swap_object(context, target, obj)
                        swapped = target
                    else:
                        restore_target = _replace_contents(target, obj, payload.media_kind)
                        bpy.data.objects.remove(obj, do_unlink=True)
                        obj = target
                        self._replaced = (target.name, payload.label or target.name)
                elif layer is not None and materialized.media_kind in {"image", "video"}:
                    _place_layer(context, obj, layer, self._placement)
                elif self._placement.stick and materialized.media_kind in {"image", "video"}:
                    _place_on_face(context, obj, self._placement)
                else:
                    _place_new_asset(context, obj, self._placement,
                                     board=materialized.media_kind in {"image", "video"},
                                     face_view=payload.source == IMAGE_EDIT_DOCUMENT_SOURCE)
                for selected in tuple(context.selected_objects):
                    selected.select_set(False)
                obj.select_set(True)
                context.view_layer.objects.active = obj
            transaction.cleanup()
            if swapped is not None:
                bpy.data.objects.remove(swapped, do_unlink=True)
            committed = True
        finally:
            if not committed:
                try:
                    if restore_target is not None:
                        restore_target()
                    transaction.cleanup(rollback=True)
                    discard_materialized_payload(payload, materialized)
                except Exception as error:
                    raise _SceneDropRollbackError(str(error)) from error

    def _batch_steps(self, context: bpy.types.Context, items: tuple[AssetDragPayload, ...]) -> Iterator[SceneDropStep]:
        if any(item.source == "reference_virtual" or not scene_drop_compatible(item.media_kind, None) for item in items):
            raise AssetTransferError("Some assets cannot be placed in the scene")
        transaction = _StepTransaction(context)
        resolved = []
        created = []
        owned_media = []
        committed = False
        try:
            items = _scene_root_items(context, items)
            if not items:
                raise AssetTransferError("Some assets cannot be placed in the scene")
            location = Vector(self._placement.location)
            prepared = []
            for index, item in enumerate(items):
                yield SceneDropStep("Preparing scene assets", index + 1, len(items), item.label)
                with transaction.capture():
                    value = None
                    if item.media_kind == "group" or not item.scene_object or _source_object(context, item).type == "CAMERA" or item.source == "scene_image_empty":
                        value = materialize_drag_payload(context, item)
                        resolved.append((item, value))
                        if value.media_kind == "model":
                            _resolve_model_import(value.path)
                    prepared.append((item, value))
            # Capture camera sources before creating anything in the scene.
            for index, (item, value) in enumerate(prepared):
                yield SceneDropStep("Importing scene assets", index + 1, len(items), item.label)
                with transaction.capture():
                    if value is None:
                        obj = _copy_scene_asset(context, item)
                    else:
                        if value.media_kind == "group":
                            from ..utils.asset_group import asset_group_members

                            obj = import_group_members(context, asset_group_members(value.path), label=value.label, owned_media=owned_media)
                            write_asset_origin(obj, payload_asset_origin(value))
                        else:
                            obj = _import_payload_asset(context, value)
                        if item.scene_object:
                            if item.source == "scene_image_empty":
                                from ..utils.asset_group_transfer import scene_asset_matrix

                                _set_static_world_matrix(obj, scene_asset_matrix(context, item))
                            else:
                                obj.matrix_world.translation = _source_object(context, item).matrix_world.translation
                    created.append(obj)
            yield SceneDropStep("Placing scene assets", len(items), len(items))
            with transaction.capture():
                context.view_layer.update()
                if all(item.scene_object for item in items):
                    points = [point for obj in created for point in _asset_world_points(obj)]
                    low = Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
                    high = Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
                    anchor = Vector(((low.x + high.x) * 0.5, (low.y + high.y) * 0.5, low.z))
                    for obj in created:
                        obj.matrix_world.translation += location - anchor
                else:
                    bounds = []
                    for index, obj in enumerate(created):
                        points = _asset_world_points(obj)
                        bounds.append(LayoutBounds(str(index),
                            tuple(min(point[axis] for point in points) for axis in range(3)),
                            tuple(max(point[axis] for point in points) for axis in range(3))))
                    footprints = sorted(max(bound.maximum[axis] - bound.minimum[axis] for axis in (0, 1)) for bound in bounds)
                    gap = max(.1, footprints[len(footprints) // 2] * .2)
                    offsets = layout_offsets(bounds, gap=gap, anchor=tuple(location), depth_align="MIN")
                    for index, obj in enumerate(created):
                        obj.matrix_world.translation += Vector(offsets[str(index)])
                _apply_placement_alignment(context, tuple(created), self._placement)
                for obj in tuple(context.selected_objects):
                    obj.select_set(False)
                for obj in created:
                    obj.select_set(True)
                context.view_layer.objects.active = created[0]
            transaction.cleanup()
            committed = True
        finally:
            if not committed:
                try:
                    transaction.cleanup(rollback=True)
                    for directory in owned_media:
                        shutil.rmtree(directory, ignore_errors=True)
                    for original, value in resolved:
                        discard_materialized_payload(original, value)
                except Exception as error:
                    raise _SceneDropRollbackError(str(error)) from error
