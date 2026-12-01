"""World-ground placement of complete static assets using arrangement geometry."""
from __future__ import annotations

import math

import bpy
from mathutils import Matrix, Vector

from ...align_object.asset_arrangement import AssetUnit, ArrangementError, asset_units, _ground_minimum, _points


class GroundActionError(ValueError):
    pass


def ground_compatibility_reason(context: bpy.types.Context, objects: tuple[bpy.types.Object, ...]) -> str:
    """Cheap preflight; full dependency and evaluated geometry checks run on use."""
    if not objects:
        return "Select assets to place on the ground"
    for obj in objects:
        if (obj.library or obj.override_library or not obj.is_editable
                or obj.name not in context.view_layer.objects):
            return "Ground placement requires editable local assets in the current view layer"
        if obj.animation_data or obj.constraints:
            return "Animated or constrained assets cannot be placed on the ground safely"
    return ""


def _validated_units(context: bpy.types.Context, objects: tuple[bpy.types.Object, ...]) -> tuple[AssetUnit, ...]:
    reason = ground_compatibility_reason(context, objects)
    if reason:
        raise GroundActionError(reason)
    units = asset_units(objects, "ASSETS", tuple(context.scene.objects))
    for unit in units:
        members = set(unit.members)
        for member in unit.members:
            if (member.name not in context.scene.objects or member.name not in context.view_layer.objects
                    or member.library or member.override_library or not member.is_editable):
                raise GroundActionError("Ground placement requires a complete editable asset hierarchy")
            if member.parent_type != "OBJECT" or member.animation_data or member.constraints:
                raise GroundActionError("Animated or constrained assets cannot be placed on the ground safely")
            if member.data is not None and member.data.animation_data:
                raise GroundActionError("Animated or constrained assets cannot be placed on the ground safely")
            if member.data is not None and (member.data.library or member.data.override_library):
                raise GroundActionError("Ground placement requires a complete editable asset hierarchy")
            if member.type == "MESH" and member.data.shape_keys and member.data.shape_keys.animation_data:
                raise GroundActionError("Animated or constrained assets cannot be placed on the ground safely")
            if member.type == "ARMATURE" and member.pose and any(bone.constraints for bone in member.pose.bones):
                raise GroundActionError("Animated or constrained assets cannot be placed on the ground safely")
            if member.rigid_body or member.rigid_body_constraint:
                raise GroundActionError("Physics-driven assets cannot be placed on the ground safely")
            if not all(math.isfinite(value) for row in member.matrix_world for value in row):
                raise GroundActionError("The asset transform is invalid")
            for modifier in member.modifiers:
                if modifier.type == "NODES":
                    raise GroundActionError("Resolve Geometry Nodes dependencies before placing assets on the ground")
                for prop in modifier.bl_rna.properties:
                    if prop.type == "POINTER" and prop.fixed_type.identifier == "Object":
                        # RNA properties are dynamically named modifier inputs.
                        target = getattr(modifier, prop.identifier)
                        if target is not None and target not in members:
                            raise GroundActionError("The asset depends on an external modifier target")
        if any(any(root.lock_location) for root in unit.roots):
            raise GroundActionError("Unlock asset root location before placing it on the ground")
    return units


def freeze_ground_hierarchy(context: bpy.types.Context, objects: tuple[bpy.types.Object, ...]) -> tuple[tuple[int, int], ...]:
    units = _validated_units(context, objects)
    return tuple(sorted((int(member.session_uid), int(member.parent.session_uid) if member.parent else 0)
                        for unit in units for member in unit.members))


def ground_assets(context: bpy.types.Context, objects: tuple[bpy.types.Object, ...]) -> tuple[bpy.types.Object, ...]:
    """Translate each entire asset to Z=0; rollback the whole batch on failure."""
    units = _validated_units(context, objects)
    graph = context.evaluated_depsgraph_get()
    offsets: list[float] = []
    for unit in units:
        minima = []
        for member in unit.members:
            try:
                minimum = _ground_minimum(member, graph, _points(member, graph))
            except ArrangementError as error:
                raise GroundActionError(str(error)) from error
            if minimum is not None:
                minima.append(minimum)
        if not minima:
            raise GroundActionError("This asset has no measurable geometry to place on the ground")
        offsets.append(-min(minima))
    originals = [(root, root.matrix_basis.copy(), root.matrix_world.copy()) for unit in units for root in unit.roots]
    worlds = {member.session_uid: member.evaluated_get(graph).matrix_world.copy() for unit in units for member in unit.members}
    try:
        for unit, distance in zip(units, offsets):
            translation = Matrix.Translation(Vector((0., 0., distance)))
            for root in unit.roots:
                root.matrix_world = translation @ root.matrix_world
            context.view_layer.update()
            graph = context.evaluated_depsgraph_get()
            for member in unit.members:
                expected = translation @ worlds[member.session_uid]
                actual = member.evaluated_get(graph).matrix_world
                if any(abs(a-b) > 1e-4*max(1., abs(b)) for row, planned in zip(actual, expected) for a, b in zip(row, planned)):
                    raise GroundActionError("The asset hierarchy could not preserve its shape during ground placement")
        return tuple(root for unit in units for root in unit.roots)
    except Exception:
        for root, basis, _world in originals:
            root.matrix_basis = basis
        context.view_layer.update()
        raise
