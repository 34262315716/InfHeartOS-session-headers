"""Post-action settings; only a numeric gesture owns a temporary transaction.

Opening and closing controls never changes Blender data. A record keeps the
original arrangement bounds until selection, scene, undo, or another edit
changes its context. UI writes options; operators alone apply transforms.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections.abc import Callable
from statistics import median
import time

import bpy
from mathutils import Matrix, Vector

from . import arrangement_motion
from .asset_arrangement import ArrangementError, ArrangementOptions, PreviewSession, create_preview
from ..utils.asset_arrangement_layout import automatic_ground_gap
from ..utils.canvas_type import is_layer_object


@dataclass
class ArrangementRecord:
    session: PreviewSession
    options: ArrangementOptions
    category: str
    visible: bool = False
    editing: bool = False
    dirty: bool = False
    queued: bool = False
    error: str = ""
    rect: tuple[float, float, float, float] | None = None
    screen_scale: float = 1.
    unit_count: int = 0
    gap_soft_max: float = 10.
    gap_scales: dict[tuple[str, str, bool, bool], float] = field(default_factory=dict)
    expected: dict[int, Matrix] = field(default_factory=dict)
    checked_at: float = 0.
    operator_pointer: int = 0
    valid: bool = True

    @property
    def host_area(self) -> bpy.types.Area | None:
        return self.session.host_area


_record: ArrangementRecord | None = None
_adjustment: ArrangementRecord | None = None
_remembered: dict[tuple[str, str], ArrangementOptions] = {}
_last_planes: dict[str, str] = {}
_applying = False
_cancel_pending: Callable[[], None] | None = None


def category_for(objects: tuple[bpy.types.Object, ...]) -> str:
    media = [is_layer_object(obj) or (obj.type == "EMPTY" and obj.empty_display_type == "IMAGE") for obj in objects]
    return "MEDIA" if all(media) else "MIXED" if any(media) else "MODELS"


def _factory_options(plane: str) -> ArrangementOptions:
    if plane not in {"GROUND", "VIEW"}:
        raise ArrangementError("Unknown arrangement plane or anchor")
    return ArrangementOptions(plane=plane, gap=0., gap_auto=plane == "GROUND", follow_view=False)


def default_options(objects: tuple[bpy.types.Object, ...], mode: str | None = None,
                    plane: str | None = None) -> ArrangementOptions:
    category = category_for(objects)
    chosen = plane if plane and plane != "AUTO" else _last_planes.get(category, "VIEW" if category == "MEDIA" else "GROUND")
    options = _remembered.get((category, chosen), _factory_options(chosen))
    return replace(options, mode=mode if mode and mode != "AUTO" else options.mode)


def options_for_plane(record: ArrangementRecord, plane: str) -> ArrangementOptions:
    """Read the destination preset; UI queues its application on the host."""
    if plane == record.options.plane:
        return replace(record.options)
    return replace(_remembered.get((record.category, plane), _factory_options(plane)))


def reset_options(record: ArrangementRecord) -> ArrangementOptions:
    return replace(_factory_options(record.options.plane), mode=record.options.mode)


def current_settings() -> ArrangementRecord | None:
    return _record


def is_adjusting() -> bool:
    return _adjustment is not None


def set_adjustment(record: ArrangementRecord | None, cancel: Callable[[], None] | None = None) -> None:
    global _adjustment, _cancel_pending
    _adjustment = record
    _cancel_pending = cancel


def locations(record: ArrangementRecord) -> tuple[tuple[bpy.types.Object, Vector], ...]:
    return tuple((value.obj, value.obj.location.copy()) for value in record.session.originals)


def restore_locations(record: ArrangementRecord, values: tuple[tuple[bpy.types.Object, Vector], ...]) -> None:
    for obj, location in values:
        try:
            obj.location = location
        except (ReferenceError, RuntimeError):
            pass
    try:
        record.session.view_layer.update()
    except ReferenceError:
        pass


def update_expected(record: ArrangementRecord) -> None:
    record.expected = {obj.session_uid: obj.matrix_world.copy() for obj, _parent, _children in record.session.members}
    record.unit_count = record.session.unit_count or len(record.session.asset_groups)


def same_selection(context: bpy.types.Context, record: ArrangementRecord) -> bool:
    session = record.session
    return (context.scene == session.scene and context.view_layer == session.view_layer
            and context.mode == "OBJECT" and context.scene.frame_current == session.frame
            and context.active_object == session.active
            and {obj.session_uid for obj in context.selected_objects} == {obj.session_uid for obj in session.selected})


def record_matches(context: bpy.types.Context, record: ArrangementRecord) -> bool:
    if not record.valid or not same_selection(context, record):
        return False
    record.session.check_context(context)
    return all(obj.session_uid in record.expected and all(abs(a - b) < 1e-5 for row_a, row_b in zip(obj.matrix_world, record.expected[obj.session_uid]) for a, b in zip(row_a, row_b))
               for obj, _parent, _children in record.session.members)


def discard_settings() -> None:
    """Forget the post-action controls; leave the completed scene untouched."""
    global _record
    if _cancel_pending is not None:
        _cancel_pending()
    if _record is not None:
        _record.visible = False
        _record.editing = False
        _record.valid = False
    _record = None


def close_settings() -> None:
    if _record is not None:
        _record.visible = False
        _record.editing = False
        _record.rect = None


def monitor_context(context: bpy.types.Context) -> None:
    record = _record
    if record is None or is_adjusting() or arrangement_motion.running():
        # A landing arrangement differs from its result until the motion ends.
        return
    now = time.monotonic()
    if now - record.checked_at < .15:
        return
    record.checked_at = now
    try:
        if not record_matches(context, record):
            discard_settings()
            return
        operators = context.window_manager.operators
        last = operators[-1] if operators else None
        pointer = last.as_pointer() if last is not None else 0
        if (record.operator_pointer and pointer != record.operator_pointer and last is not None
                and last.bl_idname not in {"BAS_OT_arrange_assets", "BAS_OT_adjust_arrangement", "BAS_OT_card_local_action"}):
            discard_settings()
            return
        record.operator_pointer = pointer
    except (ReferenceError, RuntimeError, ValueError):
        discard_settings()


def update_gap_scale(record: ArrangementRecord) -> None:
    """Cache sensitivity for each plane/grouping using frozen asset bounds."""
    # A drag can turn automatic spacing into a manual value. Keep its starting
    # sensitivity until release, even for extremely narrow, tall assets.
    if record.editing or _adjustment is record:
        return
    session, options = record.session, record.options
    key = (options.plane, options.grouping, options.follow_view, options.gap_auto)
    if key in record.gap_scales:
        record.gap_soft_max = record.gap_scales[key]
        return
    bounds = session.measured_layout_bounds()
    spans = [max(bound.maximum[axis] - bound.minimum[axis] for axis in (0, 1)) for bound in bounds]
    record.gap_soft_max = max(.001, median(spans) * 2.) if spans else 10.
    if options.plane == "GROUND" and (options.gap_auto or not any(spans)):
        record.gap_soft_max = max(record.gap_soft_max, automatic_ground_gap(bounds) * 2.)
    record.gap_scales[key] = record.gap_soft_max


def make_record(context: bpy.types.Context, objects: tuple[bpy.types.Object, ...], active: bpy.types.Object | None,
                *, mode: str | None = None, plane: str | None = None) -> ArrangementRecord:
    options = default_options(objects, mode, plane)
    session = create_preview(context, objects, active, mode=options.mode)
    session.options = replace(options)
    if options.plane == "GROUND" and options.gap_auto:
        options.gap = automatic_ground_gap(session.measured_layout_bounds())
        session.options.gap = options.gap
    record = ArrangementRecord(session, options, category_for(objects))
    update_gap_scale(record)
    update_expected(record)
    return record


def open_settings(context: bpy.types.Context, mode: str | None = None) -> ArrangementRecord:
    global _record
    record = _record
    try:
        usable = record is not None and record_matches(context, record)
    except (ReferenceError, RuntimeError, ValueError):
        usable = False
    if not usable:
        discard_settings()
        objects = tuple(context.selected_objects)
        record = make_record(context, objects, context.active_object, mode=mode or default_options(objects).mode)
        _record = record
    if mode is not None:
        record.options = replace(record.options, mode=mode)
    record.dirty = False
    record.visible = True
    return record


def apply_record(context: bpy.types.Context, record: ArrangementRecord) -> tuple[bpy.types.Object, ...]:
    global _applying
    if not record.valid:
        raise ArrangementError("Selection changed; reopen arrangement settings")
    before = locations(record)
    moved = set(record.session._moved)
    previous = record.session.options
    previous_basis = record.session.view_basis.copy()
    previous_scales = record.gap_scales.copy()
    previous_soft_max = record.gap_soft_max
    previous_units = record.session._units
    previous_unit_count = record.session.unit_count
    _applying = True
    try:
        record.session.options = replace(record.options)
        if (record.options.plane == "VIEW" and record.options.follow_view
                and (previous.plane != "VIEW" or not previous.follow_view)
                and context.region_data is not None):
            record.session.view_basis = context.region_data.view_rotation.to_matrix()
            record.gap_scales.clear()
        record.session.apply(context)
        record.options = replace(record.session.options)
        record.dirty = False
        record.error = ""
        update_gap_scale(record)
        update_expected(record)
        return tuple(root for unit in record.session._units for root in unit.roots)
    except Exception as error:
        restore_locations(record, before)
        record.session._moved = moved
        record.session.options = previous
        record.session.view_basis = previous_basis
        record.session._units = previous_units
        record.session.unit_count = previous_unit_count
        record.options = replace(previous)
        record.gap_scales = previous_scales
        record.gap_soft_max = previous_soft_max
        record.dirty = False
        record.error = str(error)
        update_expected(record)
        raise
    finally:
        _applying = False


def geometry_changed(scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph) -> None:
    record = _record
    if record is None or _applying or is_adjusting() or record.session.scene != scene:
        return
    try:
        data = {obj.data for obj, _parent, _children in record.session.members if obj.data is not None}
        if any(update.is_updated_geometry and update.id.original in data for update in depsgraph.updates):
            discard_settings()
    except ReferenceError:
        discard_settings()


def remember(record: ArrangementRecord) -> None:
    _remembered[(record.category, record.options.plane)] = replace(record.options)
    _last_planes[record.category] = record.options.plane


def execute_arrangement(context: bpy.types.Context, objects: tuple[bpy.types.Object, ...],
                        active: bpy.types.Object | None, *, mode: str | None = None,
                        plane: str | None = None) -> tuple[bpy.types.Object, ...]:
    global _record
    if is_adjusting():
        raise ArrangementError("Finish the current numeric adjustment first")
    prior = _record
    options = default_options(objects, mode, plane)
    reusable = False
    if prior is not None:
        try:
            reusable = (set(prior.session.selected) == set(objects) and prior.session.active == active
                        and record_matches(context, prior))
            if reusable and options.plane == "VIEW" and options.follow_view and context.region_data is not None:
                current_basis = context.region_data.view_rotation.to_matrix()
                reusable = all(abs(a - b) < 1e-6 for row_a, row_b in zip(current_basis, prior.session.view_basis) for a, b in zip(row_a, row_b))
        except (ReferenceError, RuntimeError, ValueError):
            pass
    record = prior if reusable else make_record(context, objects, active, mode=mode, plane=plane)
    record.options = options
    roots = apply_record(context, record)
    if not reusable:
        discard_settings()
    _record = record
    remember(record)
    return roots


def root_locations() -> dict[bpy.types.Object, Vector]:
    """Where the current arrangement's movable roots are now, before another arrangement moves them."""
    record = _record
    if record is None:
        return {}
    try:
        return {value.obj: value.obj.location.copy() for value in record.session.originals}
    except ReferenceError:
        return {}


def motion_moves(before: dict[bpy.types.Object, Vector]) -> tuple[tuple[bpy.types.Object, Vector], ...]:
    """Each root the last arrangement may have moved, with the location it started from."""
    record = _record
    if record is None:
        return ()
    return tuple((value.obj, before.get(value.obj, value.location)) for value in record.session.originals)


def request_update(context: bpy.types.Context, record: ArrangementRecord) -> None:
    record.queued = False
    if record is not _record or not record.visible or not record.dirty or is_adjusting():
        return
    try:
        if not record_matches(context, record):
            discard_settings()
            return
        # The window TIMER may arrive over another editor. The scheduled
        # action belongs to the captured Studio View3D, including its basis.
        with bpy.context.temp_override(window=context.window, area=context.area, region=context.region,
                                       scene=context.scene, view_layer=context.view_layer):
            if record.editing:
                bpy.ops.bas.adjust_arrangement("INVOKE_DEFAULT", True)
            else:
                bpy.ops.bas.adjust_arrangement("EXEC_DEFAULT", True)
    except (RuntimeError, ValueError, ReferenceError) as error:
        record.error = str(error)
        record.dirty = False
