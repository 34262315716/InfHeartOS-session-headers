"""Single undo boundary for editable asset copies into another creative space."""
import json
from uuid import uuid4

import bpy

from ..i18n import OPS_TCTX, _T
from ..logger import logger
from ..studio.gui.asset_drag_payload import AssetDragPayload
from ..studio.spaces.identity import SCENE_ID_PROP, OBJECT_ID_PROP
from ..studio.spaces.transfer import execute_space_transfer
from ..utils.asset_transfer import AssetTransferError


_RESULTS = {}
_CALLBACKS = {}


def _scene(identifier):
    scenes = [scene for scene in bpy.data.scenes if scene.get(SCENE_ID_PROP) == identifier]
    if len(scenes) != 1:
        raise AssetTransferError("The destination space no longer exists")
    return scenes[0]


class BAS_OT_space_transfer(bpy.types.Operator):
    bl_idname = "bas.space_transfer"
    bl_label = "Copy to space"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    payload_json: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    source_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    target_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    source_refs_json: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    request_token: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        from ..studio.spaces.transfer import _data_snapshot, _rollback, _remove_owned_media, _restore_selection
        before = _data_snapshot()
        result = None
        layer = None
        selected, active = (), None
        try:
            source, target = _scene(self.source_id), _scene(self.target_id)
            payload = AssetDragPayload.from_bytes(self.payload_json)
            if payload is None:
                raise AssetTransferError("Invalid asset payload")
            # Blender undo can replace native pointer values. UUIDs captured at
            # the original call preserve redo's source identity after reload.
            refs = json.loads(self.source_refs_json or "{}")
            if refs:
                from dataclasses import replace
                def restored(item):
                    uid = refs.get(item.asset_id)
                    if uid:
                        found = [obj for obj in source.objects if obj.library is None and obj.get(OBJECT_ID_PROP) == uid]
                        if len(found) != 1:
                            raise AssetTransferError("Source object no longer exists")
                        item = replace(item, scene_object=found[0].name, asset_id=f"scene:{found[0].as_pointer():x}")
                    members = []
                    for name, pointer in item.scene_objects:
                        member_uid = refs.get(pointer)
                        found = [obj for obj in source.objects if obj.library is None and obj.get(OBJECT_ID_PROP) == member_uid] if member_uid else []
                        if member_uid and len(found) != 1:
                            raise AssetTransferError("Source object no longer exists")
                        members.append((found[0].name, f"scene:{found[0].as_pointer():x}") if found else (name, pointer))
                    return replace(item, items=tuple(restored(child) for child in item.items),
                                   group_items=tuple(restored(child) for child in item.group_items), scene_objects=tuple(members))
                payload = restored(payload)
            layer = context.view_layer if context.scene == target else target.view_layers[0]
            selected = tuple(obj for obj in layer.objects if obj.select_get(view_layer=layer))
            active = layer.objects.active
            with bpy.context.temp_override(scene=target, view_layer=layer, collection=target.collection,
                                           active_object=layer.objects.active, object=layer.objects.active,
                                           selected_objects=[obj for obj in layer.objects if obj and obj.select_get(view_layer=layer)]):
                result = execute_space_transfer(bpy.context, payload, source, target)
            callback = _CALLBACKS.get(self.request_token)
            if callable(callback):
                callback(result)
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = result
            return {"FINISHED"}
        except Exception as error:
            _rollback(before)
            if result is not None:
                _remove_owned_media(result.owned_media)
            if layer is not None:
                _restore_selection(layer, selected, active)
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = error
            logger.exception("Cross-space asset copy failed")
            self.report({"ERROR"}, _T(str(error)))
            return {"CANCELLED"}


def run_space_transfer_operator(context, payload, target_id, *, source_scene=None, on_success=None):
    source = source_scene or context.scene
    source_id = source.get(SCENE_ID_PROP, "")
    if not source_id:
        raise AssetTransferError("The source space is no longer available")
    _scene(target_id)
    from dataclasses import replace
    from types import SimpleNamespace
    from ..studio.spaces.transfer import _prepare
    from ..utils.asset_transfer import _source_object
    _prepare(source, payload)
    refs = {}
    def capture(item):
        if item.scene_object:
            for name, pointer in item.scene_objects or ((item.scene_object, item.asset_id),):
                obj = _source_object(SimpleNamespace(scene=source), replace(item, scene_object=name, asset_id=pointer))
                uid = obj.get(OBJECT_ID_PROP, "")
                if uid:
                    refs[pointer] = uid
        for child in (*item.items, *item.group_items):
            capture(child)
    capture(payload)
    token = str(uuid4())
    _RESULTS[token] = None
    _CALLBACKS[token] = on_success
    try:
        status = bpy.ops.bas.space_transfer("EXEC_DEFAULT", True, payload_json=payload.to_bytes().decode("utf-8"),
            source_id=source_id, target_id=target_id, source_refs_json=json.dumps(refs), request_token=token)
        result = _RESULTS[token]
        if isinstance(result, Exception):
            raise result
        if status != {"FINISHED"} or result is None:
            raise AssetTransferError("Asset batch transfer failed")
        return result
    finally:
        _RESULTS.pop(token, None)
        _CALLBACKS.pop(token, None)


classes = (BAS_OT_space_transfer,)
