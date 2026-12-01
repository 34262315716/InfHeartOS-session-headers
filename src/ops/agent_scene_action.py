"""Native undo boundary for previewed Agent scene changes.

A batch that applied at least one change finishes (one undo step) even when a
later change failed; the result carries ``error`` so the tool can report the
partial outcome and the user can revert it with a single undo.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from uuid import uuid4

import bpy

from ..i18n import OPS_TCTX, _T
from ..logger import logger
from ..studio.agent.tools.blender_scene.action_tools import execute_scene_changes
from ..studio.agent.tools.data_names import standard_data_names
from ..studio.agent.tools.blender_scene.json_types import JsonObject


_RESULTS: dict[str, JsonObject | Exception | None] = {}


def _remove_ids(ids: Sequence[bpy.types.ID]) -> None:
    bpy.data.batch_remove(ids=tuple(ids))


class BAS_OT_agent_scene_changes(bpy.types.Operator):
    bl_idname = "bas.agent_scene_changes"
    bl_label = "Apply Agent Scene Changes"
    bl_description = "Apply one previewed batch of structured Agent scene changes"
    bl_translation_context = OPS_TCTX
    bl_options = {"UNDO", "INTERNAL"}

    changes_json: bpy.props.StringProperty(options={"HIDDEN"})
    expected_fingerprint: bpy.props.StringProperty(options={"HIDDEN"})
    request_token: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            raw = json.loads(self.changes_json)
            # New materials keep the standard node names that later edits look up.
            with standard_data_names(context.preferences):
                result = execute_scene_changes(
                    context,
                    raw,
                    self.expected_fingerprint,
                    _remove_ids,
                )
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = result
            # 全部失败不留 Undo 步骤; 部分应用保留, 让用户能一键撤销。
            return {"FINISHED"} if result.get("applied") else {"CANCELLED"}
        except Exception as exc:
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = exc
            logger.exception("Agent scene transaction failed")
            self.report({"ERROR"}, _T(str(exc)))
            return {"CANCELLED"}


def run_agent_scene_action(
    changes: list[JsonObject],
    expected_fingerprint: str,
) -> JsonObject:
    """Execute a validated request and return the operator-owned result."""
    token = uuid4().hex
    _RESULTS[token] = None
    try:
        try:
            bpy.ops.bas.agent_scene_changes(
                "EXEC_DEFAULT",
                True,
                changes_json=json.dumps(changes, ensure_ascii=False),
                expected_fingerprint=expected_fingerprint,
                request_token=token,
            )
        except RuntimeError:
            # 没有任何修改应用时 operator 取消; 结果 dict 仍带 error 说明原因。
            result = _RESULTS[token]
            if isinstance(result, Exception):
                raise result
            if result is None:
                raise
        result = _RESULTS[token]
        if isinstance(result, Exception):
            raise result
        if result is None:
            raise RuntimeError("The Agent scene changes could not be completed")
        return result
    finally:
        _RESULTS.pop(token, None)


classes = (BAS_OT_agent_scene_changes,)


__all__ = [
    "BAS_OT_agent_scene_changes",
    "classes",
    "run_agent_scene_action",
]
