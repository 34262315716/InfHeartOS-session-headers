"""Click-to-place a Gaussian Splat with the existing placement controls."""

from typing import TYPE_CHECKING

import bpy
from mathutils import Matrix, Vector

from ..i18n import OPS_TCTX, _T
from ..logger import logger
from ..studio.core.asset_origin import decode_asset_origin, payload_asset_origin, write_asset_origin
from ..studio.core.splat_import import import_splat
from ..utils.asset_transfer import AssetDataTransaction
from ..utils.ground_place import clamp_objects_to_ground
from ..utils.ime_event import is_ime_event
from ..utils.move_event import MoveEvent

if TYPE_CHECKING:
    from ..studio.gui.asset_drag_payload import AssetDragPayload
    from ..studio.panels.app import AIStudio


def begin_splat_placement(app: "AIStudio", payload: "AssetDragPayload") -> bool:
    """Start click placement from a Studio action with a live viewport."""
    if app.is_closed() or app.should_exit():
        return False
    host = app.context
    if host.window is None or host.area is None or host.region is None or host.mode != "OBJECT":
        app.push_warning_message(_T("Switch to Object Mode to place the asset"))
        return False
    if app.asset_drag.payload is not None or app._native_placement_active():
        return False
    origin = payload_asset_origin(payload)
    try:
        with bpy.context.temp_override(window=host.window, area=host.area, region=host.region):
            result = bpy.ops.bas.import_and_drag_splat("EXEC_DEFAULT", True, filepath=payload.path,
                asset_label=payload.label, origin_json=origin.to_json() if origin else "")
    except (RuntimeError, ValueError):
        logger.exception("Could not start Gaussian Splat placement")
        app.push_error_message(_T("Failed to import Gaussian Splat"))
        return False
    return bool({"FINISHED", "RUNNING_MODAL"} & result)


class ImportAndDragSplat(MoveEvent, bpy.types.Operator):
    bl_idname = "bas.import_and_drag_splat"
    bl_label = "Place in scene"
    bl_translation_context = OPS_TCTX
    bl_options = {"UNDO", "INTERNAL"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", options={"HIDDEN", "SKIP_SAVE"})
    asset_label: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    origin_json: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(context.window and context.region and context.area
                    and context.area.type == "VIEW_3D" and context.region.type == "WINDOW" and context.mode == "OBJECT")

    def execute(self, context: bpy.types.Context) -> set[str]:
        transaction = AssetDataTransaction(context)
        self._selected = transaction.selection
        self._active = transaction.active
        self._scene = context.scene
        self._view_layer = context.view_layer
        try:
            obj = import_splat(context, self.filepath, self.asset_label)
            write_asset_origin(obj, decode_asset_origin(self.origin_json), recursive=False)
            context.view_layer.update()
            # PLY leaves the source axes on the object's transform. Keep that
            # basis when aligning the object to the pointer's landing surface.
            self._import_basis = obj.matrix_world.to_3x3()
            corners = tuple(self._import_basis @ Vector(corner) for corner in obj.bound_box)
            low = Vector(tuple(min(corner[axis] for corner in corners) for axis in range(3)))
            high = Vector(tuple(max(corner[axis] for corner in corners) for axis in range(3)))
            self._anchor = Vector(((low.x + high.x) * .5, (low.y + high.y) * .5, low.z))
            self._cloud = obj.data
            self._materials = tuple(mat for mat in self._cloud.materials
                                    if mat is not None and mat not in transaction.before["materials"])
            if not self.start_drag(context, obj):
                transaction.cleanup(rollback=True)
                self.report({"ERROR"}, _T("Failed to import Gaussian Splat"))
                return {"CANCELLED"}
        except Exception as error:
            transaction.cleanup(rollback=True)
            self.finish_drag(context)
            logger.exception("Could not place Gaussian Splat")
            self.report({"ERROR"}, _T(str(error)) if isinstance(error, ValueError) else _T("Failed to import Gaussian Splat"))
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def apply_move(self, context: bpy.types.Context, event: bpy.types.Event) -> None:
        rest = self._resolve_rest(context, event, (self.obj,))
        normal = rest.normal
        up = Vector((0, 0, 1))
        basis = Matrix.Rotation(self._rotate, 3, normal) @ up.rotation_difference(normal).to_matrix()
        location = self._pushed(rest, rest.location, (self.obj,)) + normal * self._z_offset
        self._cursor_hit_center, self._cursor_hit_normal = location, normal
        self.obj.matrix_world = Matrix.Translation(location - basis @ self._anchor) @ (basis @ self._import_basis).to_4x4()
        if self._get_ground_place():
            clamp_objects_to_ground([self.obj])

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if is_ime_event(event):
            return {"PASS_THROUGH"}
        if (context.scene != self._scene or context.view_layer != self._view_layer
                or context.mode != "OBJECT" or event.type in {"ESC", "RIGHTMOUSE", "WINDOW_DEACTIVATE"}):
            self.cancel(context)
            return {"CANCELLED"}
        try:
            if event.type == "LEFTMOUSE" and event.value == "PRESS":
                self.apply_move(context, event)
            result = self.drag_modal(context, event)
        except (ReferenceError, RuntimeError):
            logger.exception("Could not place Gaussian Splat")
            self.cancel(context)
            self.report({"ERROR"}, _T("Asset drop failed"))
            return {"CANCELLED"}
        if result is not None:
            return result
        return {"RUNNING_MODAL"}

    def cancel(self, context: bpy.types.Context) -> None:
        try:
            try:
                bpy.data.objects.remove(self.obj, do_unlink=True)
            except ReferenceError:
                pass
            try:
                if not self._cloud.users:
                    bpy.data.pointclouds.remove(self._cloud)
            except ReferenceError:
                pass
            for material in self._materials:
                try:
                    if not material.users:
                        bpy.data.materials.remove(material)
                except ReferenceError:
                    pass
        finally:
            self.finish_drag(context)
        if context.scene == self._scene and context.view_layer == self._view_layer:
            for obj in self._selected:
                try:
                    obj.select_set(True)
                except (ReferenceError, RuntimeError):
                    pass
            try:
                context.view_layer.objects.active = self._active
            except (ReferenceError, RuntimeError):
                pass
