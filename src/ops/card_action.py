"""Native undo boundary for the fixed local card operation vocabulary."""
import json
from dataclasses import asdict
from uuid import uuid4

import bpy

from ..i18n import OPS_TCTX, _T
from ..logger import logger
from ..studio.cards.local_actions import LocalActionError, LocalActionRequest, apply_request, request_from_dict


_RESULTS = {}


class BAS_OT_card_local_action(bpy.types.Operator):
    bl_idname = "bas.card_local_action"
    bl_label = "Use Local Action Card"
    bl_description = "Apply a local action to the captured objects"
    bl_translation_context = OPS_TCTX
    bl_options = {"UNDO", "INTERNAL"}

    request_json: bpy.props.StringProperty(options={"HIDDEN"})
    request_token: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        try:
            values = json.loads(self.request_json)
            result = apply_request(context, request_from_dict(values))
            try:
                # Persistent IDs must be in the same native undo snapshot as
                # the created/edited objects. Minting them after FINISHED lets
                # redo restore an object without the result journal's UUID.
                from ..studio.spaces.provenance import capture_source_locations
                identifiers = set(result.object_uids)
                objects = tuple(obj for obj in context.scene.objects if obj.session_uid in identifiers)
                capture_source_locations(context, objects=objects, create=True)
            except Exception:
                # The actual operation already succeeded; keep native undo
                # available and let the result recorder report missing IDs.
                logger.exception("Local card completed without durable result provenance")
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = result
            return {"FINISHED"}
        except Exception as error:
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = error
            logger.exception("Local action card failed")
            self.report({"ERROR"}, _T(str(error)))
            return {"CANCELLED"}


def run_local_action_operator(context, request):
    token = str(uuid4())
    _RESULTS[token] = None
    try:
        try:
            status = bpy.ops.bas.card_local_action("EXEC_DEFAULT", True,
                request_json=json.dumps(asdict(request)), request_token=token)
        except RuntimeError:
            if isinstance(_RESULTS[token], Exception):
                raise _RESULTS[token]
            raise
        result = _RESULTS[token]
        if isinstance(result, Exception):
            raise result
        if status != {"FINISHED"} or result is None:
            raise LocalActionError("The local action could not be completed")
        return result
    finally:
        _RESULTS.pop(token, None)


classes = (BAS_OT_card_local_action,)
