"""Undoable entry points for retained static model versions."""
import json
from uuid import uuid4

import bpy

from ..i18n import OPS_TCTX, _T, PROP_TCTX, DEFAULT_TCTX
from ..logger import logger
from ..studio.refinement import versions


_RESULTS = {}


class BAS_OT_model_refinement_stage(bpy.types.Operator):
    bl_idname = "bas.model_refinement_stage"
    bl_label = "Prepare Refinement Version"
    bl_description = "Import and align a generated model while retaining the original"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    target_json: bpy.props.StringProperty(options={"HIDDEN"})
    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    mode: bpy.props.EnumProperty(items=(("original", "Original", ""), ("preview", "Preview", "")), default="original", translation_context=DEFAULT_TCTX)
    request_token: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        try:
            result = versions.stage_result(context, json.loads(self.target_json), self.filepath, mode=self.mode)
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = result
            return {"FINISHED"}
        except Exception as error:
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = error
            logger.exception("Model refinement import failed")
            message = error.format_message(_T) if hasattr(error, "format_message") else _T(str(error))
            self.report({"ERROR"}, message)
            return {"CANCELLED"}


class BAS_OT_model_refinement_version(bpy.types.Operator):
    bl_idname = "bas.model_refinement_version"
    bl_label = "Switch Refinement Version"
    bl_description = "Compare, adopt or restore a model refinement version"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    version_id: bpy.props.StringProperty(options={"HIDDEN"})
    request_token: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    mode: bpy.props.EnumProperty(items=(
        ("original", "Original", "Show the retained original model"),
        ("preview", "Preview", "Preview the aligned generated model"),
        ("apply", "Apply", "Adopt the generated model and retain the original"),
        ("revert", "Revert", "Restore the original model"),
    ), default="preview", translation_context=DEFAULT_TCTX)

    def execute(self, context):
        try:
            result = versions.set_version(context, self.version_id, self.mode)
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = result
            return {"FINISHED"}
        except Exception as error:
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = error
            logger.exception("Model refinement version switch failed")
            message = error.format_message(_T) if hasattr(error, "format_message") else _T(str(error))
            self.report({"ERROR"}, message)
            return {"CANCELLED"}


def run_stage_operator(context, target, filepath, mode="preview"):
    token = str(uuid4())
    _RESULTS[token] = None
    try:
        status = bpy.ops.bas.model_refinement_stage("EXEC_DEFAULT", True,
            target_json=json.dumps(target, ensure_ascii=False), filepath=str(filepath), request_token=token, mode=mode)
        result = _RESULTS[token]
        if isinstance(result, Exception):
            raise result
        if status != {"FINISHED"} or not result:
            raise versions.RefinementError("The generated refinement model could not be prepared")
        return result
    finally:
        _RESULTS.pop(token, None)


def run_version_operator(context, version_id, mode="preview"):
    token = str(uuid4())
    _RESULTS[token] = None
    try:
        status = bpy.ops.bas.model_refinement_version("EXEC_DEFAULT", True,
            version_id=version_id, mode=mode, request_token=token)
        result = _RESULTS[token]
        if isinstance(result, Exception):
            raise result
        if status != {"FINISHED"} or not result:
            raise versions.RefinementError("The refinement version could not be switched")
        return result
    finally:
        _RESULTS.pop(token, None)


classes = (BAS_OT_model_refinement_stage, BAS_OT_model_refinement_version)
