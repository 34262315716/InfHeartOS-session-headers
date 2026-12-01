"""Scale selected assets uniformly to the active asset's length, width or overall size."""
from __future__ import annotations

import bpy
from bpy.props import EnumProperty
from mathutils import Matrix, Vector

from ..i18n import _T, OPS_TCTX, PROP_TCTX
from ..logger import logger
from ..utils.asset_match_size import bounds_of, floor_pivot, match_factor, measured_extent
from .asset_arrangement import ArrangementError, AssetUnit, _points, _transform_animation, asset_units


class MatchSizeError(ValueError):
    pass


def _unit_bounds(unit: AssetUnit,
                 depsgraph: bpy.types.Depsgraph) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    points: list[Vector] = []
    for member in unit.members:
        points.extend(_points(member, depsgraph))
    return bounds_of(points)


def _check_root(context: bpy.types.Context, root: bpy.types.Object) -> None:
    if (root.name not in context.view_layer.objects or root.library or root.override_library
            or not root.is_editable):
        raise MatchSizeError("Match size requires editable assets in the current view layer")
    if any(root.lock_scale) or _transform_animation(root):
        raise MatchSizeError("Unlock scale and remove transform animation before matching sizes")


def match_asset_sizes(context: bpy.types.Context, axis: str) -> tuple[int, int]:
    """Scale every selected asset to the active one; returns (matched, skipped)."""
    if context.mode != "OBJECT":
        raise MatchSizeError("Switch to Object Mode to match sizes")
    selected = tuple(context.selected_objects)
    active = context.active_object
    if active is None or active not in selected:
        raise MatchSizeError("Click the asset whose size the others should match")
    units = asset_units(selected, "ASSETS")
    reference = next((unit for unit in units if active in unit.members), None)
    if reference is None or len(units) < 2:
        raise MatchSizeError("Select at least two assets to match sizes")
    targets = tuple(unit for unit in units if unit is not reference)
    for unit in targets:
        for root in unit.roots:
            _check_root(context, root)
    depsgraph = context.evaluated_depsgraph_get()
    reference_bounds = _unit_bounds(reference, depsgraph)
    if reference_bounds is None:
        raise MatchSizeError("The active asset has no measurable size")
    reference_extent = measured_extent(*reference_bounds, axis)
    if match_factor(reference_extent, reference_extent) is None:
        raise MatchSizeError("The active asset has no measurable size")
    plans: list[tuple[AssetUnit, float, tuple[float, float, float]]] = []
    skipped = 0
    for unit in targets:
        bounds = _unit_bounds(unit, depsgraph)
        factor = None if bounds is None else match_factor(reference_extent, measured_extent(*bounds, axis))
        if bounds is None or factor is None:
            skipped += 1
            continue
        plans.append((unit, factor, floor_pivot(*bounds)))
    if not plans:
        raise MatchSizeError("None of the selected assets has a measurable size")
    for unit, factor, pivot in plans:
        if abs(factor - 1.0) < 1e-9:
            continue
        offset = Vector(pivot)
        transform = Matrix.Translation(offset) @ Matrix.Scale(factor, 4) @ Matrix.Translation(-offset)
        for root in unit.roots:
            root.matrix_world = transform @ root.matrix_world
    context.view_layer.update()
    return len(plans), skipped


class BAS_OT_match_asset_size(bpy.types.Operator):
    bl_idname = "bas.match_asset_size"
    bl_label = "Match size"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    axis: EnumProperty(
        name="Match by",
        items=(
            ("LENGTH", "Length", ""),
            ("WIDTH", "Width", ""),
            ("OVERALL", "Overall size", ""),
        ),
        default="OVERALL",
        translation_context=PROP_TCTX,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.mode == "OBJECT" and len(context.selected_objects) >= 2

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            matched, skipped = match_asset_sizes(context, self.axis)
        except (ArrangementError, MatchSizeError) as error:
            self.report({"WARNING"}, _T(str(error)))
            return {"CANCELLED"}
        except (RuntimeError, ReferenceError) as error:
            logger.warning("Match size failed: %s", error)
            self.report({"WARNING"}, _T("Match size failed"))
            return {"CANCELLED"}
        if skipped:
            self.report({"WARNING"}, _T("Skipped {count} assets without a measurable size").format(count=skipped))
        if context.area is not None:
            context.area.tag_redraw()
        return {"FINISHED"} if matched else {"CANCELLED"}
