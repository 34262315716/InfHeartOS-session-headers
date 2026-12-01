"""Frozen, translation-only asset arrangement shared by UI and local cards.

Measurement happens once on the main thread, never in drawing. Preview is
always rebuilt from the frozen source, so switching modes cannot accumulate
rounding errors. The operator owns undo; this module does not push undo steps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

from ..utils.asset_arrangement_layout import LayoutBounds, automatic_ground_gap, layout_offsets, padded_ground_bounds
from ..utils.canvas_type import is_layer_object


class ArrangementError(ValueError):
    pass


@dataclass
class ArrangementOptions:
    mode: str = "GRID"
    plane: str = "GROUND"
    grouping: str = "ASSETS"
    gap: float = .5
    columns: int = 0
    anchor: str = "SELECTION"
    follow_view: bool = False
    gap_auto: bool = False


@dataclass(frozen=True)
class AssetUnit:
    roots: tuple[bpy.types.Object, ...]
    members: tuple[bpy.types.Object, ...]


@dataclass
class OriginalTransform:
    obj: bpy.types.Object
    location: Vector
    world: Matrix
    parent: bpy.types.Object | None


def _root(obj: bpy.types.Object) -> bpy.types.Object:
    while obj.parent is not None:
        obj = obj.parent
    return obj


def _depth(obj: bpy.types.Object) -> int:
    count = 0
    while obj.parent is not None:
        count += 1
        obj = obj.parent
    return count


def asset_units(objects: tuple[bpy.types.Object, ...], grouping: str,
                scene_objects: tuple[bpy.types.Object, ...] | None = None) -> tuple[AssetUnit, ...]:
    if grouping == "OBJECTS":
        return tuple(AssetUnit((obj,), (obj,)) for obj in objects)
    if grouping != "ASSETS":
        raise ArrangementError("Unknown arrangement grouping")
    rig_users: dict[bpy.types.Object, set[bpy.types.Object]] = {}
    for candidate in (tuple(bpy.context.scene.objects) if scene_objects is None else scene_objects):
        for modifier in candidate.modifiers:
            if modifier.type == "ARMATURE" and modifier.object is not None:
                rig_users.setdefault(modifier.object, set()).add(candidate)
    groups: list[set[bpy.types.Object]] = []
    for obj in objects:
        roots = {_root(obj)}
        pending = list(roots)
        while pending:
            root = pending.pop()
            for member in (root, *root.children_recursive):
                for user in rig_users.get(member, ()):
                    user_root = _root(user)
                    if user_root not in roots:
                        roots.add(user_root)
                        pending.append(user_root)
                for modifier in member.modifiers:
                    if modifier.type == "ARMATURE" and modifier.object is not None:
                        rig = _root(modifier.object)
                        if rig not in roots:
                            roots.add(rig)
                            pending.append(rig)
        for existing in tuple(groups):
            if existing & roots:
                roots |= existing
                groups.remove(existing)
        groups.append(roots)
    result = []
    for roots in groups:
        ordered = tuple(sorted(roots, key=lambda obj: obj.name_full))
        members = tuple(dict.fromkeys(member for root in ordered for member in (root, *root.children_recursive)))
        result.append(AssetUnit(ordered, members))
    return tuple(result)


def arrangement_reason(context: bpy.types.Context, objects: tuple[bpy.types.Object, ...],
                       active: bpy.types.Object | None = None) -> str:
    """Cheap compatibility hint; no depsgraph evaluation or scene-wide scan."""
    if context.mode != "OBJECT":
        return "Switch to Object Mode to arrange assets"
    if len(objects) < 2:
        return "Select at least two assets to arrange"
    if context.scene.library or context.scene.override_library:
        return "Choose an editable local scene"
    for obj in objects:
        if obj.name not in context.view_layer.objects or obj.library or obj.override_library or not obj.is_editable:
            return "Arrangement requires editable objects in the current view layer"
    return ""


def _transform_animation(obj: bpy.types.Object) -> bool:
    animation = obj.animation_data
    if animation is None:
        return False
    paths = ("location", "rotation_", "scale", "delta_", "matrix_")
    if any(curve.data_path.startswith(paths) for curve in animation.drivers):
        return True
    actions = [animation.action] if animation.action is not None else []
    actions.extend(strip.action for track in animation.nla_tracks for strip in track.strips if strip.action is not None)
    for action in actions:
        if not hasattr(action, "layers"):
            if any(curve.data_path.startswith(paths) for curve in action.fcurves):
                return True
            continue
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    if any(curve.data_path.startswith(paths) for curve in bag.fcurves):
                        return True
    return False


def _validate_units(context: bpy.types.Context, units: tuple[AssetUnit, ...], grouping: str) -> None:
    if len(units) < 2:
        raise ArrangementError("Selection is one complete asset; choose Individual objects to split its layout")
    for unit in units:
        members = set(unit.members)
        for root in unit.roots:
            if (root.name not in context.view_layer.objects or root.library or root.override_library
                    or not root.is_editable or root.parent_type != "OBJECT"):
                raise ArrangementError("Arrangement requires editable object roots with object parenting")
            if any(root.lock_location) or _transform_animation(root):
                raise ArrangementError("Unlock root location and remove root transform animation before arranging")
            if root.constraints:
                raise ArrangementError("Constrained asset roots cannot be arranged safely")
            if root.parent and abs((root.parent.matrix_world @ root.matrix_parent_inverse).determinant()) < 1e-10:
                raise ArrangementError("The parent transform is singular; arrangement was cancelled")
        for member in unit.members:
            if member.name not in context.scene.objects:
                raise ArrangementError("The asset hierarchy crosses scenes; arrangement was cancelled")
            for modifier in member.modifiers:
                if modifier.type == "ARMATURE" and modifier.object is not None and modifier.object not in members:
                    raise ArrangementError("Use Complete assets to keep the model and its rig together")
                # Blender RNA exposes object-valued modifier dependencies.
                # Arbitrary geometry-node dependencies cannot be proven safe.
                if modifier.type == "NODES":
                    raise ArrangementError("Geometry Nodes dependencies must be resolved before arranging")
                for prop in modifier.bl_rna.properties:
                    if prop.type == "POINTER" and prop.fixed_type.identifier == "Object":
                        target = getattr(modifier, prop.identifier)
                        if target is not None and target not in members:
                            raise ArrangementError("The asset depends on an external modifier target")
            # Spatial constraints may depend on fixed world positions. Refuse
            # those we cannot prove move together, rather than deform a rig.
            for constraint in member.constraints:
                if constraint.mute or constraint.influence == 0:
                    continue
                if constraint.type not in {"COPY_LOCATION", "COPY_ROTATION", "COPY_SCALE", "COPY_TRANSFORMS", "CHILD_OF", "TRACK_TO", "DAMPED_TRACK", "LOCKED_TRACK"}:
                    raise ArrangementError("This asset has a spatial constraint that cannot be arranged safely")
                if constraint.target not in members:
                    raise ArrangementError("The asset depends on an external constraint target")
                if constraint.owner_space != constraint.target_space or constraint.owner_space == "CUSTOM":
                    raise ArrangementError("Mixed constraint spaces cannot be arranged safely")
            if member.type == "ARMATURE" and member.pose is not None:
                for bone in member.pose.bones:
                    for constraint in bone.constraints:
                        if constraint.mute or constraint.influence == 0:
                            continue
                        if constraint.owner_space == "WORLD":
                            raise ArrangementError("World-space bone constraints cannot be arranged safely")
                        for prop in constraint.bl_rna.properties:
                            if prop.type == "POINTER" and prop.fixed_type.identifier == "Object":
                                target = getattr(constraint, prop.identifier)
                                if target is not None and target not in members:
                                    raise ArrangementError("The rig depends on an external constraint target")
                        if constraint.type == "ARMATURE" and any(target.target not in members for target in constraint.targets):
                            raise ArrangementError("The rig depends on an external constraint target")


def _points(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> tuple[Vector, ...]:
    evaluated = obj.evaluated_get(depsgraph)
    if obj.type in {"MESH", "CURVE", "SURFACE", "FONT", "META", "VOLUME", "POINTCLOUD", "GREASEPENCIL"}:
        corners = tuple(evaluated.bound_box)
        if not all(tuple(corner) == (-1., -1., -1.) for corner in corners):
            return tuple(evaluated.matrix_world @ Vector(corner) for corner in corners)
    if obj.type == "EMPTY" and obj.instance_collection is not None:
        raise ArrangementError("Make collection instances real before arranging")
    return ()


def _ground_minimum(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph,
                    bounds: tuple[Vector, ...]) -> float | None:
    """Measure the evaluated surface, avoiding empty corners of rotated bounds."""
    evaluated = obj.evaluated_get(depsgraph)
    converted = obj.type in {"CURVE", "SURFACE", "FONT", "META"}
    mesh = None
    try:
        if obj.type == "MESH":
            mesh = evaluated.data
        elif converted:
            mesh = evaluated.to_mesh()
        if mesh is not None and len(mesh.vertices):
            coordinates = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", coordinates)
            row = evaluated.matrix_world[2]
            heights = coordinates.reshape(-1, 3) @ np.asarray(row[:3], dtype=np.float64) + row[3]
            if not np.isfinite(heights).all():
                raise ArrangementError("The evaluated asset geometry contains invalid coordinates")
            return float(heights.min())
        # Non-mesh surfaces with meaningful bounds keep their existing extent
        # semantics. Empty/rig origins never compete with actual group surfaces.
        return min(point.z for point in bounds) if bounds else None
    finally:
        if converted:
            evaluated.to_mesh_clear()


@dataclass
class PreviewSession:
    scene: bpy.types.Scene
    view_layer: bpy.types.ViewLayer
    selected: tuple[bpy.types.Object, ...]
    active: bpy.types.Object | None
    options: ArrangementOptions
    originals: tuple[OriginalTransform, ...]
    points: dict[int, tuple[Vector, ...]]
    view_basis: Matrix
    cursor: Vector
    frame: int
    host_area: bpy.types.Area | None = None
    dirty: bool = True
    action: str = ""
    error: str = ""
    rect: tuple[float, float, float, float] | None = None
    keyboard_capture: bool = False
    screen_scale: float = 1.
    unit_count: int = 0
    valid: bool = True
    applied: bool = False
    _units: tuple[AssetUnit, ...] = field(default_factory=tuple)
    _moved: set[int] = field(default_factory=set)
    asset_groups: tuple[AssetUnit, ...] = field(default_factory=tuple)
    members: tuple[tuple[bpy.types.Object, bpy.types.Object | None, tuple[bpy.types.Object, ...]], ...] = field(default_factory=tuple)
    member_worlds: dict[int, Matrix] = field(default_factory=dict)
    bone_poses: dict[int, tuple[tuple[str, Matrix], ...]] = field(default_factory=dict)
    ground_minima: dict[int, float] | None = None

    def layout_basis(self) -> Matrix:
        """Return the frozen layout frame without consulting the live viewport."""
        if self.options.plane == "GROUND":
            return Matrix.Identity(3)
        if self.options.plane != "VIEW":
            raise ArrangementError("Unknown arrangement plane or anchor")
        if self.options.follow_view:
            return self.view_basis.copy()
        # Default image/video boards face -Y: right is +X and up is +Z.
        return Matrix(((1., 0., 0.), (0., 0., -1.), (0., 1., 0.)))

    def _layout_units(self) -> tuple[AssetUnit, ...]:
        if self.options.grouping == "ASSETS":
            return self.asset_groups
        if self.options.grouping == "OBJECTS":
            return tuple(AssetUnit((obj,), (obj,)) for obj in self.selected)
        raise ArrangementError("Unknown arrangement grouping")

    def measured_layout_bounds(self) -> tuple[LayoutBounds, ...]:
        """Project captured bounds only; safe for runtime parameter snapshots."""
        inverse = self.layout_basis().transposed()
        bounds: list[LayoutBounds] = []
        for index, unit in enumerate(self._layout_units()):
            points = [inverse @ point for member in unit.members for point in self.points[member.session_uid]]
            if not points:
                points = [inverse @ next(value.world.translation for value in self.originals if value.obj == root)
                          for root in unit.roots]
            bounds.append(LayoutBounds(str(index), tuple(min(point[a] for point in points) for a in range(3)),
                                       tuple(max(point[a] for point in points) for a in range(3))))
        return tuple(bounds)

    def restore(self) -> None:
        for original in self.originals:
            try:
                if original.obj.session_uid in self._moved:
                    original.obj.location = original.location
            except (ReferenceError, RuntimeError):
                continue
        try:
            self.view_layer.update()
        except ReferenceError:
            pass
        self.applied = False
        self._moved.clear()

    def check_context(self, context: bpy.types.Context, *, hierarchy: bool = True) -> None:
        if (not self.valid or context.scene != self.scene or context.view_layer != self.view_layer
                or self.scene.frame_current != self.frame or context.mode != "OBJECT"):
            raise ArrangementError("The scene or frame changed; arrangement was cancelled")
        if not hierarchy:
            return
        for original in self.originals:
            if original.obj.name not in self.scene.objects or original.obj.parent != original.parent:
                raise ArrangementError("The source hierarchy changed; arrangement was cancelled")
        for member, parent, children in self.members:
            if (member.name not in self.scene.objects or member.parent != parent or tuple(member.children) != children):
                raise ArrangementError("The source hierarchy changed; arrangement was cancelled")

    def apply(self, context: bpy.types.Context) -> None:
        self.check_context(context)
        self.restore()
        self.dirty = False
        self.error = ""
        self._units = self._layout_units()
        self.unit_count = len(self._units)
        _validate_units(context, self._units, self.options.grouping)
        if self.options.plane not in {"GROUND", "VIEW"} or self.options.anchor not in {"SELECTION", "ACTIVE", "CURSOR"}:
            raise ArrangementError("Unknown arrangement plane or anchor")
        basis = self.layout_basis()
        inverse = basis.transposed()
        bounds = self.measured_layout_bounds()
        layout_bounds = bounds
        if self.options.plane == "GROUND" and self.options.gap_auto:
            self.options.gap = automatic_ground_gap(bounds)
            layout_bounds = padded_ground_bounds(bounds)
        board_plane = self.options.plane == "VIEW" and not self.options.follow_view
        chosen = next((index for index, unit in enumerate(self._units) if self.active in unit.members), 0)
        anchor = None
        if self.options.anchor == "CURSOR":
            anchor = tuple(inverse @ self.cursor)
        elif self.options.anchor == "ACTIVE":
            bound = bounds[chosen]
            anchor = tuple((low + high) * .5 for low, high in zip(bound.minimum, bound.maximum))
        offsets = layout_offsets(layout_bounds, mode=self.options.mode, columns=self.options.columns, gap=self.options.gap,
                                 anchor=anchor, depth_align="CENTER" if self.options.plane == "VIEW" else "MIN",
                                 cell_align="TOP_LEFT" if board_plane else "CENTER")
        if layout_bounds is not bounds:
            # Padding reserves a slot rather than changing the visible asset.
            # Keep selection/cursor anchors based on the real geometry union.
            correction: list[float] = []
            for axis in range(2):
                target = anchor[axis] if anchor is not None else (
                    min(bound.minimum[axis] for bound in bounds) * .5
                    + max(bound.maximum[axis] for bound in bounds) * .5)
                placed_center = (
                    min(bound.minimum[axis] + offsets[bound.key][axis] for bound in bounds) * .5
                    + max(bound.maximum[axis] + offsets[bound.key][axis] for bound in bounds) * .5)
                correction.append(target - placed_center)
            offsets = {key: (offset[0] + correction[0], offset[1] + correction[1], offset[2])
                       for key, offset in offsets.items()}
        active_offset = (0., 0., 0.)
        if self.options.anchor == "ACTIVE":
            active_offset = offsets[str(chosen)]
        # Measure real surfaces only when Ground is first requested. Later
        # parameter edits reuse the frozen values, without rescanning vertices.
        if self.options.plane == "GROUND" and self.ground_minima is None:
            graph = context.evaluated_depsgraph_get()
            minima: dict[int, float] = {}
            for member, _parent, _children in self.members:
                minimum = _ground_minimum(member, graph, self.points[member.session_uid])
                if minimum is not None:
                    minima[member.session_uid] = minimum
            self.ground_minima = minima
        for index, unit in enumerate(self._units):
            key = str(index)
            x, y, _z = offsets[key]
            height = 0.
            if self.options.plane == "GROUND":
                minimum = min((self.ground_minima[member.session_uid] for member in unit.members
                               if member.session_uid in self.ground_minima), default=bounds[index].minimum[2])
                height = -minimum
            elif board_plane:
                # XY anchors control position only; the active complete asset
                # determines the shared board plane regardless of cursor depth.
                reference = bounds[chosen]
                current = bounds[index]
                height = (reference.minimum[2] + reference.maximum[2]) * .5 - (current.minimum[2] + current.maximum[2]) * .5
            # Ground always lands at world Z=0. Unlocked view layouts preserve
            # each original depth; locked board layouts share the active depth.
            offsets[key] = (x - active_offset[0], y - active_offset[1], height)
        baseline = {value.obj: value for value in self.originals}
        desired = {root: baseline[root].world.translation + basis @ Vector(offsets[str(index)])
                   for index, unit in enumerate(self._units) for root in unit.roots}
        try:
            for root in sorted(desired, key=_depth):
                current = root.matrix_world.translation.copy()
                delta = desired[root] - current
                parent_matrix = root.parent.matrix_world @ root.matrix_parent_inverse if root.parent else Matrix.Identity(4)
                self._moved.add(root.session_uid)
                root.location += parent_matrix.inverted().to_3x3() @ delta
                self.view_layer.update()
                if (root.matrix_world.translation - desired[root]).length > 1e-4 * max(1., desired[root].length):
                    raise ArrangementError("An asset could not be moved safely; arrangement was cancelled")
            if self.options.grouping == "ASSETS":
                graph = context.evaluated_depsgraph_get()
                for index, unit in enumerate(self._units):
                    delta = basis @ Vector(offsets[str(index)])
                    for member in unit.members:
                        expected = self.member_worlds[member.session_uid].copy()
                        expected.translation += delta
                        evaluated = member.evaluated_get(graph)
                        if any(abs(a - b) > 1e-4 * max(1., abs(a)) for row_a, row_b in zip(expected, evaluated.matrix_world) for a, b in zip(row_a, row_b)):
                            raise ArrangementError("An asset dependency changed its internal transform; arrangement was cancelled")
                        for name, pose in self.bone_poses.get(member.session_uid, ()):
                            actual = evaluated.pose.bones[name].matrix
                            if any(abs(a - b) > 1e-4 * max(1., abs(a)) for row_a, row_b in zip(pose, actual) for a, b in zip(row_a, row_b)):
                                raise ArrangementError("An asset dependency changed its internal transform; arrangement was cancelled")
            self.applied = True
        except Exception:
            self.restore()
            raise


def create_preview(context: bpy.types.Context, objects: tuple[bpy.types.Object, ...],
                   active: bpy.types.Object | None, *, mode: str = "GRID") -> PreviewSession:
    reason = arrangement_reason(context, objects, active)
    if reason:
        raise ArrangementError(reason)
    # Stable spatial/name ordering makes repeated arrangements predictable.
    selected = tuple(sorted(dict.fromkeys(objects), key=lambda obj: obj.name_full))
    units = asset_units(selected, "ASSETS", tuple(context.scene.objects))
    all_objects = tuple(dict.fromkeys((*selected, *(member for unit in units for member in unit.members))))
    for obj in all_objects:
        if not all(math.isfinite(value) for row in obj.matrix_world for value in row):
            raise ArrangementError("Invalid asset transform; arrangement was cancelled")
    depsgraph = context.evaluated_depsgraph_get()
    points = {obj.session_uid: _points(obj, depsgraph) for obj in all_objects}
    originals = tuple(OriginalTransform(obj, obj.location.copy(), obj.matrix_world.copy(), obj.parent)
                      for obj in sorted(set(selected) | {root for unit in units for root in unit.roots}, key=_depth))
    boards = all(is_layer_object(obj) or (obj.type == "EMPTY" and obj.empty_display_type == "IMAGE") for obj in selected)
    view_basis = context.region_data.view_rotation.to_matrix() if context.region_data else Matrix.Identity(3)
    return PreviewSession(context.scene, context.view_layer, selected, active,
                          ArrangementOptions(mode=mode, plane="VIEW" if boards else "GROUND"),
                          originals, points, view_basis, context.scene.cursor.location.copy(), context.scene.frame_current,
                          host_area=context.area, asset_groups=units,
                          members=tuple((obj, obj.parent, tuple(obj.children)) for obj in all_objects),
                          member_worlds={obj.session_uid: obj.evaluated_get(depsgraph).matrix_world.copy() for obj in all_objects},
                          bone_poses={obj.session_uid: tuple((bone.name, bone.matrix.copy()) for bone in obj.evaluated_get(depsgraph).pose.bones)
                                      for obj in all_objects if obj.type == "ARMATURE" and obj.pose is not None})


_preview: PreviewSession | None = None


def active_preview() -> PreviewSession | None:
    return _preview


def set_preview(session: PreviewSession | None) -> None:
    global _preview
    _preview = session


def cancel_preview() -> None:
    global _preview
    if _preview is not None:
        _preview.restore()
        _preview.valid = False
        _preview.action = "CANCEL"
        _preview = None


def arrange_objects(context: bpy.types.Context, objects: tuple[bpy.types.Object, ...],
                    active: bpy.types.Object | None, *, mode: str = "GRID") -> tuple[bpy.types.Object, ...]:
    # Runtime owns post-action settings and imports this mathematical adapter.
    # Defer the reverse edge to avoid an initialization cycle.
    from .arrangement_runtime import execute_arrangement

    return execute_arrangement(context, objects, active, mode=mode)
