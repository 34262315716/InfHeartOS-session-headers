"""Native undo boundary for structured Agent data edits (node graphs, keyframes, scene settings, collections, mesh operations).

One operator serves several tool families: ``kind`` selects the executor, the
JSON payload is the tool's already-normalized request. A batch that applied at
least one operation finishes (one undo step) even when a later operation
failed, so the user can revert the partial result with a single undo.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from uuid import uuid4

import bpy

from ..i18n import OPS_TCTX, _T
from ..logger import logger
from ..studio.agent.tools.blender_scene.animation_tools import execute_keyframe_edits
from ..studio.agent.tools.blender_scene.data_tools import execute_scene_data_edits
from ..studio.agent.tools.blender_scene.json_types import JsonObject
from ..studio.agent.tools.blender_scene.mesh_tools import execute_mesh_edits
from ..studio.agent.tools.blender_scene.node_tools import execute_node_edits
from ..studio.agent.tools.blender_scene.scene_settings_tools import execute_scene_settings


Executor = Callable[[bpy.types.Context, JsonObject], JsonObject]

_EXECUTORS: dict[str, Executor] = {
    "node_graph": execute_node_edits,
    "keyframes": execute_keyframe_edits,
    "scene_settings": execute_scene_settings,
    "scene_data": execute_scene_data_edits,
    "mesh_ops": execute_mesh_edits,
}
_RESULTS: dict[str, JsonObject | Exception | None] = {}


class BAS_OT_agent_data_changes(bpy.types.Operator):
    bl_idname = "bas.agent_data_changes"
    bl_label = "Apply Agent Data Changes"
    bl_description = "Apply one batch of structured Agent data edits"
    bl_translation_context = OPS_TCTX
    bl_options = {"UNDO", "INTERNAL"}

    kind: bpy.props.StringProperty(options={"HIDDEN"})
    payload_json: bpy.props.StringProperty(options={"HIDDEN"})
    request_token: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        executor = _EXECUTORS.get(self.kind)
        try:
            if executor is None:
                raise ValueError(f"Unknown Agent data edit kind: {self.kind!r}")
            result = executor(context, json.loads(self.payload_json))
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = result
            # 全部失败不留 Undo 步骤; 部分应用保留, 让用户能一键撤销。
            return {"FINISHED"} if result.get("applied") else {"CANCELLED"}
        except Exception as exc:
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = exc
            logger.exception("Agent data transaction failed")
            self.report({"ERROR"}, _T(str(exc)))
            return {"CANCELLED"}


def run_agent_data_action(kind: str, payload: JsonObject) -> JsonObject:
    """Execute a normalized request and return the operator-owned result."""
    token = uuid4().hex
    _RESULTS[token] = None
    try:
        try:
            bpy.ops.bas.agent_data_changes(
                "EXEC_DEFAULT",
                True,
                kind=kind,
                payload_json=json.dumps(payload, ensure_ascii=False),
                request_token=token,
            )
        except RuntimeError:
            result = _RESULTS[token]
            if isinstance(result, Exception):
                raise result
            raise
        result = _RESULTS[token]
        if isinstance(result, Exception):
            raise result
        if result is None:
            raise RuntimeError("The Agent data changes could not be completed")
        return result
    finally:
        _RESULTS.pop(token, None)


classes = (BAS_OT_agent_data_changes,)


__all__ = [
    "BAS_OT_agent_data_changes",
    "classes",
    "run_agent_data_action",
]
