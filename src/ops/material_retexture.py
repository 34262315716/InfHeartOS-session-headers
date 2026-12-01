"""Undoable material adoption from a finished, account-scoped DCC history record."""
from dataclasses import asdict
import json
from uuid import uuid4

import bpy

from ..i18n import OPS_TCTX, _T
from ..logger import logger
from ..studio.account import Account
from ..studio.clients.history.history import StudioHistory
from ..studio.core.retexture_request import MaterialTarget, glb_digest
from ..studio.refinement.material_workshop import history_target, result_path
from ..studio.refinement.material_transfer import apply_material, restore_material


_APPLICATION_ERRORS: dict[str, Exception | None] = {}


class BAS_OT_apply_retexture_material(bpy.types.Operator):
    bl_idname = "bas.apply_retexture_material"
    bl_label = "Apply candidate material"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    task_id: bpy.props.StringProperty(options={"HIDDEN"})
    digest: bpy.props.StringProperty(options={"HIDDEN"})
    reviewed_target: bpy.props.StringProperty(options={"HIDDEN"})
    restore_original: bpy.props.BoolProperty(options={"HIDDEN"})
    request_token: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            scope = Account.get_instance().session_scope
            item = StudioHistory.get_instance().find_by_task_id(self.task_id, scope) if scope else None
            if item is None or item.status != item.STATUS_SUCCESS:
                raise ValueError("The texture task is unavailable in this history")
            quoted = history_target(item)
            target = MaterialTarget(**json.loads(self.reviewed_target)) if self.reviewed_target else quoted
            if self.restore_original:
                restore_material(context, target, scope.cache_key, item.task_id)
            else:
                path = result_path(item)
                if not self.digest or glb_digest(path) != self.digest:
                    raise ValueError("The candidate changed. Compare it again before applying.")
                apply_material(context, target, path, owner=scope.cache_key, task_id=item.task_id)
        except (ValueError, OSError, RuntimeError, TypeError, ReferenceError) as error:
            logger.warning("Texture material could not be applied: %s", error)
            if self.request_token in _APPLICATION_ERRORS:
                _APPLICATION_ERRORS[self.request_token] = error
            else:
                self.report({"ERROR"}, _T(str(error)))
            return {"CANCELLED"}
        return {"FINISHED"}


def run_material_operator(context: bpy.types.Context, task_id: str, target: MaterialTarget, digest: str, *,
                          restore_original: bool = False) -> None:
    token = uuid4().hex
    _APPLICATION_ERRORS[token] = None
    try:
        with bpy.context.temp_override(window=context.window, area=context.area, region=context.region):
            # Studio interactions can assign persistent target IDs between native undo steps.
            bpy.ops.ed.undo_push(message="Before applying material")
            status = bpy.ops.bas.apply_retexture_material("EXEC_DEFAULT", True, task_id=task_id, digest=digest,
                                                          reviewed_target=json.dumps(asdict(target)),
                                                          restore_original=restore_original, request_token=token)
        error = _APPLICATION_ERRORS[token]
        if error is not None:
            raise error
        if status != {"FINISHED"}:
            raise ValueError("Could not apply the candidate material")
    finally:
        _APPLICATION_ERRORS.pop(token, None)
