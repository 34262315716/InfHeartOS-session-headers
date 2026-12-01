"""Whitelisted, frozen, undoable local card operations.

Drawing may call ``compatibility_reason``. Capture and execute belong to the
main-thread event handler. Requests contain stable session identities, never
names, live selection references, arbitrary Python or provider instructions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import TYPE_CHECKING

from .camera_view import (CameraViewSnapshot, CameraViewError, LEGACY_VIEW_REQUIRED,
                          capture_camera_view, viewport_reason, apply_camera_view)

if TYPE_CHECKING:
    import bpy


_ARRANGEMENT_MODES = {"arrange_grid": "GRID", "arrange_row": "ROW", "arrange_column": "COLUMN"}
ACTION_IDS = frozenset({"add_camera", "ground_assets", "apply_scale", "align_x", *_ARRANGEMENT_MODES})
TASK_EXECUTION_PROP = "bas_card_task_execution"


class LocalActionError(ValueError):
    pass


@dataclass(frozen=True)
class LocalActionRequest:
    action_id: str
    scene_uid: int
    object_uids: tuple[int, ...] = ()
    active_uid: int = 0
    cursor_location: tuple[float, float, float] = (0.0, 0.0, 0.0)
    execution_key: str = ""
    camera_view: CameraViewSnapshot | None = None
    ground_members: tuple[tuple[int, int], ...] = ()
    ground_frame: int | None = None


@dataclass(frozen=True)
class LocalActionResult:
    action_id: str
    object_uids: tuple[int, ...]
    object_names: tuple[str, ...]

    @property
    def count(self) -> int:
        return len(self.object_uids)


def request_from_dict(values: dict) -> LocalActionRequest:
    """Restore requests explicitly; old camera requests retain a missing view."""
    try:
        fields = dict(values)
        fields["object_uids"] = tuple(fields.get("object_uids", ()))
        fields["cursor_location"] = tuple(fields.get("cursor_location", (0., 0., 0.)))
        fields["ground_members"] = tuple(tuple(member) for member in fields.get("ground_members", ()))
        if fields.get("camera_view") is not None:
            fields["camera_view"] = CameraViewSnapshot.from_dict(fields["camera_view"])
        return LocalActionRequest(**fields)
    except (TypeError, CameraViewError) as error:
        raise LocalActionError(str(error)) from error


def _uid(item):
    return int(getattr(item, "session_uid", 0))


def _main_thread():
    if threading.current_thread() is not threading.main_thread():
        raise LocalActionError("Local action cards must run on Blender's main thread")


def _editable(item):
    # Overrides can carry per-property restrictions. First-release actions only
    # mutate local IDs rather than partially editing an override hierarchy.
    return (item is not None and not getattr(item, "library", None)
            and not getattr(item, "override_library", None)
            and getattr(item, "is_editable", True))


def _animated(item):
    return bool(getattr(item, "animation_data", None))


def _board(obj):
    prop = getattr(obj, "blender_ai_studio_property", None)
    return getattr(prop, "canvas_type", "NONE") != "NONE"


def _contains(objects, obj):
    get = getattr(objects, "get", None)
    if get is not None:
        found = get(getattr(obj, "name", ""))
        return found is not None and _uid(found) == _uid(obj)
    return any(_uid(value) == _uid(obj) for value in objects)


def _reason(context: bpy.types.Context, action_id: str, objects: tuple[bpy.types.Object, ...],
            active: bpy.types.Object | None, *, frozen_view: bool = False) -> str:
    if action_id not in ACTION_IDS:
        return "Unknown local action card"
    if getattr(context, "mode", "") != "OBJECT":
        return "Switch to Object Mode to use this card"
    if not _editable(getattr(context, "scene", None)):
        return "Choose an editable local scene"
    if not _uid(context.scene):
        return "The scene identity is unavailable; reopen the card"
    if action_id == "add_camera":
        return "" if frozen_view else viewport_reason(context)
    if not objects:
        return "Select objects before using this card"
    if action_id == "ground_assets":
        # Native geometry depends on align_object operator initialization;
        # import at this backend boundary to avoid the registration cycle.
        from .local_geometry import ground_compatibility_reason
        for obj in objects:
            if (not _uid(obj) or not _contains(context.scene.objects, obj)
                    or not _contains(context.view_layer.objects, obj)):
                return "The source objects changed; select them again"
        return ground_compatibility_reason(context, objects)
    if action_id in _ARRANGEMENT_MODES:
        if len(objects) < 2:
            return "Select at least two assets to arrange"
        for obj in objects:
            if (not _uid(obj) or not _contains(context.scene.objects, obj)
                    or not _contains(context.view_layer.objects, obj)):
                return "The source objects changed; select them again"
        # Studio loads cards before the native operators. Importing the native
        # package at module load would re-enter operator initialization through
        # align_object.__init__; keep the Blender backend at this boundary.
        from ...align_object.asset_arrangement import arrangement_reason
        return arrangement_reason(context, objects, active)
    if action_id == "align_x" and (len(objects) < 2 or active is None or not _contains(objects, active)):
        return "Select at least two objects and an active alignment target"
    scene_objects = context.scene.objects
    visible_objects = context.view_layer.objects
    for obj in objects:
        if not _uid(obj) or not _contains(scene_objects, obj) or not _contains(visible_objects, obj):
            return "The source objects changed; select them again"
        if not _editable(obj):
            return "This card requires editable local objects"
        if getattr(obj, "parent_type", "OBJECT") != "OBJECT":
            return "Bone and vertex parenting are not supported by this card"
        if getattr(obj, "constraints", ()) or _animated(obj):
            return "Animated or constrained objects are not supported by this card"
        if action_id == "apply_scale":
            if _board(obj) or getattr(obj, "type", "") != "MESH":
                return "Apply scale supports mesh models only, not boards or cameras"
            data = getattr(obj, "data", None)
            if not _editable(data) or getattr(data, "shape_keys", None) or _animated(data):
                return "Apply scale requires editable mesh data without shape keys or animation"
            if getattr(obj, "modifiers", ()):
                return "Apply scale requires a mesh without modifiers to preserve its appearance"
            if any(getattr(obj, "lock_scale", ())):
                return "Unlock object scale before using this card"
            if any(not math.isfinite(float(value)) or abs(value) < 1e-8 for value in obj.scale):
                return "Zero or invalid object scale cannot be applied safely"
            for child in getattr(obj, "children", ()):
                if (not _editable(child) or getattr(child, "parent_type", "OBJECT") != "OBJECT"
                        or getattr(child, "constraints", ()) or _animated(child)):
                    return "Apply scale requires editable children without animation or constraints"
        elif any(getattr(obj, "lock_location", ())):
            return "Unlock object location before using this card"
    return ""


def compatibility_reason(context, action_id, *, targets=None):
    """Return a UI hint without changing selection, data or object identities."""
    try:
        objects = tuple(context.selected_objects if targets is None else targets)
        active = getattr(context.view_layer.objects, "active", None)
        return _reason(context, action_id, objects, active)
    except (ReferenceError, RuntimeError, AttributeError, TypeError):
        return "The source objects changed; select them again"


def capture(context: bpy.types.Context, action_id: str, *, targets: tuple[bpy.types.Object, ...] | None = None,
            camera_view: CameraViewSnapshot | None = None) -> LocalActionRequest:
    """Freeze identities and the actual initiating view; never recapture on use."""
    _main_thread()
    objects = tuple(context.selected_objects if targets is None else targets)
    active = getattr(context.view_layer.objects, "active", None)
    reason = _reason(context, action_id, objects, active, frozen_view=camera_view is not None)
    if reason:
        raise LocalActionError(reason)
    ground_members, ground_frame = (), None
    if action_id == "add_camera":
        objects, active = (), None
        try:
            camera_view = camera_view or capture_camera_view(context)
        except CameraViewError as error:
            raise LocalActionError(str(error)) from error
    elif action_id == "ground_assets":
        # See _reason: this reverse native dependency is a registration cycle.
        from .local_geometry import freeze_ground_hierarchy, GroundActionError
        try:
            ground_members = freeze_ground_hierarchy(context, objects)
        except GroundActionError as error:
            raise LocalActionError(str(error)) from error
        ground_frame = int(context.scene.frame_current)
    return LocalActionRequest(action_id, _uid(context.scene), tuple(_uid(obj) for obj in objects),
                              _uid(active), tuple(float(value) for value in context.scene.cursor.location),
                              camera_view=camera_view, ground_members=ground_members, ground_frame=ground_frame)


def _resolve(context, request):
    _main_thread()
    if not isinstance(request, LocalActionRequest) or request.action_id not in ACTION_IDS:
        raise LocalActionError("Unknown local action card")
    if _uid(context.scene) != request.scene_uid:
        raise LocalActionError("The source scene changed; use the card again")
    by_uid = {_uid(obj): obj for obj in context.scene.objects}
    if len(set(request.object_uids)) != len(request.object_uids):
        raise LocalActionError("The source objects changed; select them again")
    try:
        objects = tuple(by_uid[value] for value in request.object_uids)
    except KeyError as error:
        raise LocalActionError("The source objects changed; select them again") from error
    active = by_uid.get(request.active_uid)
    if request.action_id == "add_camera":
        owned = tuple(obj for obj in context.scene.objects if request.execution_key
                      and obj.type == "CAMERA" and obj.get(TASK_EXECUTION_PROP, "") == request.execution_key)
        if len(owned) > 1:
            raise LocalActionError("Multiple objects claim this card execution")
        if request.camera_view is None and not owned:
            raise LocalActionError(LEGACY_VIEW_REQUIRED)
        if request.camera_view is not None and not isinstance(request.camera_view, CameraViewSnapshot):
            raise LocalActionError("The captured camera view format is invalid")
    elif request.action_id == "ground_assets":
        from .local_geometry import freeze_ground_hierarchy, GroundActionError
        if request.ground_frame != context.scene.frame_current:
            raise LocalActionError("The scene frame changed; use the ground card again")
        try:
            members = freeze_ground_hierarchy(context, objects)
        except GroundActionError as error:
            raise LocalActionError(str(error)) from error
        if members != request.ground_members:
            raise LocalActionError("The asset hierarchy changed; use the ground card again")
    reason = _reason(context, request.action_id, objects, active, frozen_view=request.action_id == "add_camera")
    if reason:
        raise LocalActionError(reason)
    return objects, active


def execute(context, request):
    """Execute one complete captured request through a single UNDO operator."""
    _resolve(context, request)
    from ...ops.card_action import run_local_action_operator
    return run_local_action_operator(context, request)


def request_reason(context, request):
    """Validate frozen identities without replacing targets or changing data."""
    try:
        _resolve(context, request)
        return ""
    except LocalActionError as error:
        return str(error)
    except (ReferenceError, RuntimeError, AttributeError, TypeError):
        return "The source objects changed; select them again"


def _depth(obj):
    count = 0
    while obj.parent is not None:
        obj, count = obj.parent, count + 1
    return count


def _apply_scale(context, objects):
    import bpy
    from mathutils import Matrix

    # Copy and transform all data first. No live target is modified until the
    # complete batch has prepared successfully; even single-user data is kept
    # available for rollback and Blender's undo stack.
    prepared = []
    snapshots = []
    try:
        for obj in objects:
            copied = obj.data.copy()
            prepared.append((obj, obj.data, copied))
            copied.transform(Matrix.Diagonal((*obj.scale, 1.0)))
            copied.update()
        snapshots = [(obj, obj.scale.copy(), tuple((child, child.matrix_parent_inverse.copy())
                      for child in obj.children)) for obj in objects]
        copies = {_uid(obj): copied for obj, old, copied in prepared}
        for obj in sorted(objects, key=_depth):
            old_world = obj.matrix_world.copy()
            obj.data = copies[_uid(obj)]
            obj.scale = (1.0, 1.0, 1.0)
            context.view_layer.update()
            if obj.children:
                if abs(obj.matrix_world.determinant()) < 1e-12:
                    raise LocalActionError("The parent transform cannot be inverted safely")
                compensation = obj.matrix_world.inverted() @ old_world
                for child in obj.children:
                    child.matrix_parent_inverse = compensation @ child.matrix_parent_inverse
                context.view_layer.update()
    except Exception:
        for obj, old, copied in prepared:
            obj.data = old
        for obj, scale, children in snapshots:
            obj.scale = scale
            for child, parent_inverse in children:
                child.matrix_parent_inverse = parent_inverse
        context.view_layer.update()
        for obj, old, copied in prepared:
            if copied.users == 0:
                bpy.data.meshes.remove(copied)
        raise


def _align_x(context, objects, active):
    snapshots = [(obj, obj.matrix_basis.copy(), obj.matrix_world.copy()) for obj in objects]
    target_x = float(active.matrix_world.translation.x)
    try:
        # Parent-first, but each target uses its original world Y/Z. A selected
        # child follows its own target matrix rather than its parent's offset.
        for obj, basis, world in sorted(snapshots, key=lambda value: _depth(value[0])):
            world.translation.x = target_x
            obj.matrix_world = world
            context.view_layer.update()
            if max(abs(obj.matrix_world[r][c] - world[r][c]) for r in range(4) for c in range(4)) > 1e-5:
                raise LocalActionError("The parent transform cannot preserve this alignment safely")
    except Exception:
        for obj, basis, world in snapshots:
            obj.matrix_basis = basis
        context.view_layer.update()
        raise


def _add_camera(context, request):
    import bpy

    selected = tuple(context.selected_objects)
    active = context.view_layer.objects.active
    old_camera = context.scene.camera
    data = obj = None
    try:
        data = bpy.data.cameras.new("Camera")
        obj = bpy.data.objects.new("Camera", data)
        if request.execution_key:
            obj[TASK_EXECUTION_PROP] = request.execution_key
        # The scene root is reliably visible even when the active collection is
        # linked, excluded or locked. Never write into an unrelated collection.
        context.scene.collection.objects.link(obj)
        if request.camera_view is None:
            raise LocalActionError(LEGACY_VIEW_REQUIRED)
        apply_camera_view(obj, request.camera_view)
        context.scene.camera = obj
        context.view_layer.update()
        for other in selected:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return (obj,)
    except Exception:
        context.scene.camera = old_camera
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and data.users == 0:
            bpy.data.cameras.remove(data)
        for other in selected:
            other.select_set(True)
        context.view_layer.objects.active = active
        raise


def apply_request(context: bpy.types.Context, request: LocalActionRequest) -> LocalActionResult:
    """Operator body; callers use execute() to retain Blender undo semantics."""
    objects, active = _resolve(context, request)
    if request.action_id == "add_camera":
        # The marker is part of the same undo step as creation. Recovery after
        # an interrupted result write adopts this exact object, never a new one.
        owned = tuple(obj for obj in context.scene.objects
                      if request.execution_key and obj.type == "CAMERA"
                      and obj.get(TASK_EXECUTION_PROP, "") == request.execution_key)
        if len(owned) > 1:
            raise LocalActionError("Multiple objects claim this card execution")
        objects = owned or _add_camera(context, request)
    elif request.action_id == "apply_scale":
        _apply_scale(context, objects)
    elif request.action_id == "align_x":
        _align_x(context, objects, active)
    elif request.action_id == "ground_assets":
        from .local_geometry import ground_assets, GroundActionError
        try:
            objects = ground_assets(context, objects)
        except GroundActionError as error:
            raise LocalActionError(str(error)) from error
    elif request.action_id in _ARRANGEMENT_MODES:
        # Same startup-cycle boundary as _reason; the existing card operator
        # owns the single undo step. No extra operator or cloud task is started.
        from ...align_object.asset_arrangement import arrange_objects
        objects = arrange_objects(context, objects, active, mode=_ARRANGEMENT_MODES[request.action_id])
    return LocalActionResult(request.action_id, tuple(_uid(obj) for obj in objects), tuple(obj.name for obj in objects))
