"""Lock and unlock objects from the scene: the right-click menu, the tool header's 🔒 list and the operator.

Locking is Blender's "Disable Selection" on a whole asset (``utils/object_lock.py``):
clicks, box selection and double-clicks pass through, while drops and Ctrl
placement still land on it. A locked object cannot be selected, so unlocking
never starts from the selection: a right-click on it offers "Unlock", and the
header list names every locked object you can see.
"""
from __future__ import annotations

from time import monotonic

import bpy

from ..i18n import OPS_TCTX, _T, PROP_TCTX
from ..utils.object_lock import is_locked, lock_targets, locked_roots, locked_top, set_locked
from ..utils.scene_tools import AUTO_TOOLS, active_tool_id
from .pick import sweep_under_cursor

_MENU_FRESH_SECONDS = 20.0
_LIST_LIMIT = 30
_TYPE_ICONS = {"MESH": "OUTLINER_OB_MESH", "EMPTY": "OUTLINER_OB_EMPTY", "LIGHT": "OUTLINER_OB_LIGHT",
               "CAMERA": "OUTLINER_OB_CAMERA", "CURVE": "OUTLINER_OB_CURVE", "FONT": "OUTLINER_OB_FONT"}
# What the last right-click in the transform tool hit: the context menu opens on the same press.
_PROBE: dict[str, object] = {"time": -1e9, "area": 0, "first": "", "under": ""}


def _text(msgid: str) -> str:
    return bpy.app.translations.pgettext_iface(msgid, OPS_TCTX)


def probed(context: bpy.types.Context) -> tuple[bpy.types.Object | None, bpy.types.Object | None]:
    """The locked object and the pickable one under the right-click that opened this menu, if it is fresh."""
    area = context.area
    if (area is None or _PROBE["area"] != area.as_pointer() or monotonic() - float(_PROBE["time"]) > _MENU_FRESH_SECONDS
            or active_tool_id(context) not in AUTO_TOOLS):
        return None, None
    objects = context.view_layer.objects
    first = objects.get(str(_PROBE["first"])) if _PROBE["first"] else None
    under = objects.get(str(_PROBE["under"])) if _PROBE["under"] else None
    return (locked_top(first) if first is not None and is_locked(first) else None), under


class BAS_OT_lock_pointer_probe(bpy.types.Operator):
    """Remember what lies under a right-click, then let the context menu open as usual"""
    bl_idname = "bas.lock_pointer_probe"
    bl_label = "Lock Probe"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        area = context.area
        return context.mode == "OBJECT" and area is not None and area.type == "VIEW_3D"

    def invoke(self, context, event):
        try:
            first, under = sweep_under_cursor(context, event)
        except (ReferenceError, RuntimeError):
            first = under = None
        _PROBE.update(time=monotonic(), area=context.area.as_pointer(),
                      first=first.name if first is not None else "", under=under.name if under is not None else "")
        return {"PASS_THROUGH"}


class BAS_OT_lock_objects(bpy.types.Operator):
    bl_idname = "bas.lock_objects"
    bl_label = "Lock Objects"
    bl_description = "Locked objects cannot be clicked, selected, moved or deleted; drops and placement still land on them"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    action: bpy.props.EnumProperty(
        name="Action",
        items=(("LOCK", "Lock", "Lock the objects with all their parts"),
               ("UNLOCK", "Unlock", "Unlock the objects with all their parts"),
               ("UNLOCK_ALL", "Unlock All", "Unlock every locked object you can see")),
        options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )
    names: bpy.props.StringProperty(name="Objects", options={"SKIP_SAVE", "HIDDEN"}, translation_context=PROP_TCTX)

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.view_layer is not None

    @classmethod
    def description(cls, context, properties):
        if properties.action == "UNLOCK_ALL":
            return bpy.app.translations.pgettext_tip("Unlock every locked object you can see", OPS_TCTX)
        if properties.action == "UNLOCK":
            return bpy.app.translations.pgettext_tip("Unlock it with all its parts: clicks and drags reach it again",
                                                     OPS_TCTX)
        return bpy.app.translations.pgettext_tip(cls.bl_description, OPS_TCTX)

    def execute(self, context):
        view_layer = context.view_layer
        if self.action == "UNLOCK_ALL":
            targets = locked_roots(view_layer.objects, view_layer)
        elif self.names:
            targets = tuple(obj for obj in (view_layer.objects.get(name) for name in self.names.split("\n"))
                            if obj is not None)
        elif self.action == "LOCK":
            targets = tuple(context.selected_objects)
        else:
            targets = ()
        locking = self.action == "LOCK"
        changed = set_locked(targets, locking, view_layer)
        if not changed:
            return {"CANCELLED"}
        if len(changed) == 1:
            template = _T("Locked “{name}”") if locking else _T("Unlocked “{name}”")
            message = template.format(name=changed[0].name)
        else:
            template = _T("Locked {count} objects") if locking else _T("Unlocked {count} objects")
            message = template.format(count=len(changed))
        self.report({"INFO"}, message)
        _announce(context, message)
        return {"FINISHED"}


def _announce(context: bpy.types.Context, message: str) -> None:
    """A Studio toast with Undo, once the step exists (it is registered after ``execute`` returns)."""
    try:
        from ..studio.panels.app import AIStudio

        app = AIStudio.get_instance(context)
    except (AttributeError, ImportError, ReferenceError, RuntimeError):
        app = None
    if app is None:
        return

    def run() -> None:
        from ..studio.gui.undo_action import last_operator, undo_if_last

        try:
            pointer = last_operator(bpy.context, "BAS_OT_lock_objects")
            app.bubble_logger.push_actions_message(
                message, ((_T("Undo"), lambda: undo_if_last(app, "BAS_OT_lock_objects", pointer)),))
        except (AttributeError, ReferenceError, RuntimeError):
            pass
        return None

    bpy.app.timers.register(run, first_interval=0.0)


def _operator(layout, action: str, text: str, icon: str, names: tuple[str, ...] = ()) -> None:
    op = layout.operator(BAS_OT_lock_objects.bl_idname, text=text, icon=icon, translate=False)
    op.action = action
    op.names = "\n".join(names)


class BAS_PT_locked_objects(bpy.types.Panel):
    """Every locked object you can see, opened from the transform tool's header."""
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_label = "Locked Objects"
    bl_idname = "BAS_PT_locked_objects"
    bl_ui_units_x = 13

    def draw(self, context):
        layout = self.layout
        view_layer = context.view_layer
        rows = locked_roots(view_layer.objects, view_layer)
        layout.label(text=_text("Locked ({count})").format(count=len(rows)), icon="LOCKED", translate=False)
        if rows:
            column = layout.column(align=True)
            for obj in rows[:_LIST_LIMIT]:
                row = column.row(align=True)
                row.label(text=obj.name, icon=_TYPE_ICONS.get(obj.type, "OBJECT_DATA"), translate=False)
                _operator(row, "UNLOCK", _text("Unlock"), "UNLOCKED", (obj.name,))
            if len(rows) > _LIST_LIMIT:
                column.label(text=_text("{count} more").format(count=len(rows) - _LIST_LIMIT), translate=False)
        else:
            layout.label(text=_text("Locked objects cannot be clicked or moved; drops still land on them"),
                         translate=False)
        layout.separator()
        row = layout.row(align=True)
        targets = lock_targets(context.selected_objects, None)
        part = row.row(align=True)
        part.enabled = bool(targets)
        _operator(part, "LOCK", _text("Lock Selected"), "LOCKED", tuple(obj.name for obj in targets))
        part = row.row(align=True)
        part.enabled = bool(rows)
        _operator(part, "UNLOCK_ALL", _text("Unlock All"), "UNLOCKED")


def draw_header_button(layout: bpy.types.UILayout, context: bpy.types.Context) -> None:
    """The transform tool header's 🔒 count; it opens the locked objects list."""
    view_layer = context.view_layer
    count = len(locked_roots(view_layer.objects, view_layer)) if view_layer is not None else 0
    layout.popover(panel=BAS_PT_locked_objects.bl_idname, text=str(count), icon="LOCKED", translate=False)


def draw_context_menu(layout: bpy.types.UILayout, context: bpy.types.Context) -> None:
    """Lock items at the top of the object context menu: unlock what was right-clicked, lock the rest."""
    view_layer = context.view_layer
    if context.mode != "OBJECT" or view_layer is None:
        return
    at, under = probed(context)
    if at is not None:
        _operator(layout, "UNLOCK", _text("Unlock “{name}”").format(name=at.name), "UNLOCKED", (at.name,))
    targets = lock_targets(context.selected_objects, under)
    if len(targets) == 1:
        text = _text("Lock “{name}”").format(name=targets[0].name)
    elif targets:
        text = _text("Lock {count} Objects").format(count=len(targets))
    else:
        text = _text("Lock")
    if targets or at is None:
        # Greyed out with nothing to lock, so the entry stays where people look for it; beside an Unlock it is noise.
        row = layout.row()
        row.enabled = bool(targets)
        _operator(row, "LOCK", text, "LOCKED", tuple(obj.name for obj in targets))
    others = [obj for obj in locked_roots(view_layer.objects, view_layer) if obj != at]
    if others:
        count = len(others) + (1 if at is not None else 0)
        _operator(layout, "UNLOCK_ALL", _text("Unlock All ({count})").format(count=count), "UNLOCKED")


classes = (BAS_OT_lock_pointer_probe, BAS_OT_lock_objects, BAS_PT_locked_objects)
register, unregister = bpy.utils.register_classes_factory(classes)
