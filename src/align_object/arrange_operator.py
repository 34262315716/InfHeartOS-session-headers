"""Immediate arrangements and one undo boundary per numeric gesture.

Invoked from the Studio, an arrangement plays as a short motion (see
``arrangement_motion``) and finishes, pushing its undo step, once it lands.
"""
import bpy
from bpy.app.handlers import persistent
from bpy.props import EnumProperty

from ..i18n import _T, OPS_TCTX, PROP_TCTX
from ..logger import logger
from .asset_arrangement import cancel_preview
from . import arrangement_motion as motion
from . import arrangement_runtime as runtime
from ..utils.ime_event import is_ime_event

# View navigation presses keep the motion going; any other click or key lands it.
_NAVIGATION_EVENTS = {
    "MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "WHEELINMOUSE", "WHEELOUTMOUSE",
    "TRACKPADPAN", "TRACKPADZOOM", "MOUSEROTATE", "MOUSESMARTZOOM", "NDOF_MOTION",
}


class BAS_OT_arrange_assets(bpy.types.Operator):
    bl_idname = "bas.arrange_assets"
    bl_label = "Arrange selected assets"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    mode: EnumProperty(
        name="Layout",
        items=(
            ("AUTO", "Last layout", ""),
            ("GRID", "Grid", ""),
            ("ROW", "Row", ""),
            ("COLUMN", "Column", ""),
        ),
        default="AUTO",
        translation_context=PROP_TCTX,
    )
    plane: EnumProperty(
        name="Plane",
        items=(
            ("AUTO", "Last arrangement", ""),
            ("GROUND", "Ground", ""),
            ("VIEW", "Board", ""),
        ),
        default="AUTO",
        translation_context=PROP_TCTX,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return (context.mode == "OBJECT" and context.area is not None
                and context.area.type == "VIEW_3D" and len(context.selected_objects) >= 2
                and not runtime.is_adjusting() and not motion.running())

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if not motion.enabled():
            return self.execute(context)
        before = runtime.root_locations()
        result = self.execute(context)
        if result != {"FINISHED"} or not motion.begin(runtime.motion_moves(before)):
            return result
        self._timer = context.window_manager.event_timer_add(1.0 / 60.0, window=context.window)
        self._area = context.area
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        if motion.dropped():
            return self._stop(context, {"CANCELLED"})
        if event.type == "TIMER":
            # Blender's Event does not say which timer fired; the motion runs on time, not ticks.
            return self._stop(context, {"FINISHED"}) if motion.step() else {"PASS_THROUGH"}
        if event.value in {"PRESS", "DOUBLE_CLICK"} and event.type not in _NAVIGATION_EVENTS:
            # A click or key lands the layout first, then acts on the result.
            motion.land()
            return self._stop(context, {"FINISHED"}) | {"PASS_THROUGH"}
        # Pointer moves, releases and Blender's own job, region and report timers pass.
        return {"PASS_THROUGH"}

    def _stop(self, context: bpy.types.Context, result: set[str]) -> set[str]:
        try:
            context.window_manager.event_timer_remove(self._timer)
        except (ReferenceError, RuntimeError):
            pass
        try:
            # Landing writes locations; world matrices follow only after an update, and the
            # arrangement record compares them before the next redraw would refresh them.
            context.view_layer.update()
        except (ReferenceError, RuntimeError):
            pass
        try:
            self._area.tag_redraw()
        except (ReferenceError, RuntimeError):
            pass
        return result

    def cancel(self, context: bpy.types.Context) -> None:
        motion.land()
        self._stop(context, {"CANCELLED"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            runtime.execute_arrangement(context, tuple(context.selected_objects), context.active_object,
                                        mode=self.mode, plane=self.plane)
            context.area.tag_redraw()
            return {"FINISHED"}
        except (ValueError, RuntimeError, ReferenceError) as error:
            self.report({"WARNING"}, _T(str(error)))
            return {"CANCELLED"}


class BAS_OT_adjust_arrangement(bpy.types.Operator):
    bl_idname = "bas.adjust_arrangement"
    bl_label = "Adjust arrangement"
    bl_translation_context = OPS_TCTX
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        record = runtime.current_settings()
        return record is not None and record.valid and not runtime.is_adjusting()

    def execute(self, context: bpy.types.Context) -> set[str]:
        record = runtime.current_settings()
        try:
            if not runtime.record_matches(context, record):
                runtime.discard_settings()
                return {"CANCELLED"}
            runtime.apply_record(context, record)
            runtime.remember(record)
            return {"FINISHED"}
        except (ValueError, RuntimeError, ReferenceError) as error:
            record.error = str(error)
            record.dirty = False
            return {"CANCELLED"}

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        record = runtime.current_settings()
        if not record.editing:
            return self.execute(context)
        if not runtime.record_matches(context, record):
            runtime.discard_settings()
            return {"CANCELLED"}
        self._record = record
        self._before = runtime.locations(record)
        self._before_options = record.session.options
        self._before_moved = set(record.session._moved)
        self._changed = False
        self._timer = context.window_manager.event_timer_add(.03, window=context.window)
        self._closed = False
        self._area = context.area
        runtime.set_adjustment(record, lambda: self._finish(context, cancel=True))
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _finish(self, context: bpy.types.Context, *, cancel: bool = False) -> set[str]:
        record = self._record
        try:
            if cancel:
                runtime.restore_locations(record, self._before)
                record.session._moved = self._before_moved
                record.session.options = self._before_options
                record.options = self._before_options
                runtime.update_expected(record)
            elif self._changed:
                runtime.remember(record)
        except (ReferenceError, RuntimeError):
            record.valid = False
            record.visible = False
            cancel = True
        finally:
            record.editing = False
            record.dirty = False
            runtime.set_adjustment(None)
            if self._timer is not None:
                try:
                    context.window_manager.event_timer_remove(self._timer)
                except (ReferenceError, RuntimeError):
                    pass
                self._timer = None
            self._closed = True
            if record.valid:
                try:
                    runtime.update_gap_scale(record)
                except (ReferenceError, RuntimeError, ValueError):
                    record.valid = False
                    record.visible = False
        return {"FINISHED"} if self._changed and not cancel else {"CANCELLED"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        if self._closed:
            return {"CANCELLED"}
        record = self._record
        try:
            # No viewport-wide interaction mode: only an actively edited
            # number owns this brief modal. The Studio receives complete input.
            if event.type == "ESC" and event.value == "PRESS":
                result = self._finish(context, cancel=True)
                return result | {"PASS_THROUGH"}
            if event.type == "Z" and event.ctrl and event.value == "PRESS":
                if record.dirty:
                    runtime.apply_record(context, record)
                    self._changed = True
                return self._finish(context) | {"PASS_THROUGH"}
            if (runtime.current_settings() is not record or not record.valid
                    or not runtime.same_selection(context, record)):
                return self._finish(context)
            if event.type == "TIMER":
                if record.dirty:
                    runtime.apply_record(context, record)
                    self._changed = True
                if not record.editing:
                    return self._finish(context)
                self._area.tag_redraw()
            return {"PASS_THROUGH"}
        except Exception as error:
            logger.warning("Arrangement adjustment failed: %s", error)
            record.error = str(error)
            return self._finish(context, cancel=True)

    def cancel(self, context: bpy.types.Context) -> None:
        if not self._closed:
            self._finish(context, cancel=True)


@persistent
def invalidate_arrangement(_unused: bpy.types.Scene | None = None) -> None:
    # Undo, redo and loads replace the scene; saving lands the motion first (``land_on_save``).
    motion.drop()
    cancel_preview()
    runtime.discard_settings()


@persistent
def land_on_save(_unused: bpy.types.Scene | None = None) -> None:
    motion.land()


@persistent
def arrangement_geometry_changed(scene: bpy.types.Scene, depsgraph: bpy.types.Depsgraph) -> None:
    runtime.geometry_changed(scene, depsgraph)


def register_handlers() -> None:
    if arrangement_geometry_changed not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(arrangement_geometry_changed)
    if land_on_save not in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.insert(0, land_on_save)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.save_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if invalidate_arrangement not in handlers:
            handlers.append(invalidate_arrangement)


def unregister_handlers() -> None:
    motion.land()
    invalidate_arrangement()
    runtime.set_adjustment(None)
    if arrangement_geometry_changed in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(arrangement_geometry_changed)
    if land_on_save in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(land_on_save)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.save_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        if invalidate_arrangement in handlers:
            handlers.remove(invalidate_arrangement)
