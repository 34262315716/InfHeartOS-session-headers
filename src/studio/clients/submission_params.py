from __future__ import annotations

from collections.abc import Callable
from typing import Any, TYPE_CHECKING

from bpy.app.translations import pgettext_iface as _T

from ..core.asset_list import SequentialAssetList
from ..core.image_asset import ImageAssetList, build_image_ref
from ..core.media_asset import MediaAssetList, build_media_ref
from ..core.common import PromptOption
from ..core.task_spec import TaskSpec, decode_param_value
from ..core.tripo_multiview import TEXT_MODE
from ..assets.bindings import (
    binding_token_matches_source_kind,
    build_atomic_reference_token,
    expand_prompt_asset_bindings,
)
from ..assets.service import AssetLibraryService
from ...utils.camear_info import get_camera_info
from ...utils.light_info import get_light_info
from ...utils.render_frame_range import frame_range_source_output_size

if TYPE_CHECKING:
    from bpy.types import Context

PushError = Callable[[Any], None]


def _asset_list_reference_tokens(value: SequentialAssetList) -> set[str]:
    if isinstance(value, ImageAssetList):
        canonical_references = (build_image_ref(asset.seq) for asset in value)
    elif isinstance(value, MediaAssetList):
        canonical_references = (build_media_ref(asset) for asset in value)
    else:
        return set()
    return {
        build_atomic_reference_token(reference)
        for reference in canonical_references
    }


def prompt_reference_tokens_from_spec(spec: TaskSpec) -> set[str]:
    tokens = {
        str(binding.get("token_text") or "")
        for binding in spec.asset_bindings
        if isinstance(binding, dict)
        and binding_token_matches_source_kind(
            str(binding.get("source_kind") or ""),
            str(binding.get("token_text") or ""),
        )
    }
    for raw_value in spec.params.values():
        value = decode_param_value(raw_value)
        if isinstance(value, SequentialAssetList):
            tokens.update(_asset_list_reference_tokens(value))
    tokens.discard("")
    return tokens


def _apply_prompt_options(prompt: str, context: "Context", push_error: PushError) -> str:
    if PromptOption.LIGHT_INFO.value in prompt:
        light_objs = [o for o in context.scene.objects if o.type == "LIGHT"]
        if not light_objs:
            push_error(_T("No light in the scene"))
            raise RuntimeError(_T("No light in the scene"))
        prompt = prompt.replace(PromptOption.LIGHT_INFO.value, get_light_info(context) + ",")
    if PromptOption.CAMERA_INFO.value in prompt:
        if not context.scene.camera:
            push_error(_T("No camera in the scene"))
            raise RuntimeError(_T("No camera in the scene"))
        prompt = prompt.replace(PromptOption.CAMERA_INFO.value, get_camera_info(context) + ",")
    return prompt


def _stamp_frame_range_output_sizes(
    render_source_info_by_param: dict[str, dict[str, Any]],
    context,
) -> None:
    """Freeze the MP4 size each virtual frame range will render at submission.

    The validator runs where Blender's scene is not available, so the size has
    to be captured on the main thread. A source without a resolvable size is
    left alone and stays a post-render check.
    """
    render = getattr(getattr(context, "scene", None), "render", None)
    if render is None:
        return
    for info in render_source_info_by_param.values():
        for source in info.get("render_sources", ()):
            if not isinstance(source, dict):
                continue
            size = None
            try:
                size = frame_range_source_output_size(
                    source,
                    render.resolution_x,
                    render.resolution_y,
                    render.resolution_percentage,
                )
            except AttributeError:
                continue
            if size is None:
                continue
            source["output_width"], source["output_height"] = size


def _inject_render_source_info(params: dict[str, Any], render_source_info_by_param: dict[str, dict[str, Any]]) -> None:
    if not render_source_info_by_param:
        return
    params["__render_source_info_by_param"] = render_source_info_by_param
    legacy_info = render_source_info_by_param.get("reference_images") or next(iter(render_source_info_by_param.values()))
    params["__render_source_info"] = legacy_info


def build_submission_params_from_spec(
    spec: TaskSpec,
    context,
    push_error: PushError,
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    render_source_info_by_param: dict[str, dict[str, Any]] = {}
    reference_tokens: set[str] = set()
    for param_name, raw_value in spec.params.items():
        value = decode_param_value(raw_value)
        if value is None:
            continue
        if isinstance(value, SequentialAssetList):
            reference_tokens.update(_asset_list_reference_tokens(value))
            render_source_info = value.get_render_source_info()
            if render_source_info.get("render_sources"):
                render_source_info_by_param[param_name] = render_source_info
            params[param_name] = value.paths_for_submission()
        else:
            params[param_name] = value

    _stamp_frame_range_output_sizes(render_source_info_by_param, context)
    _inject_render_source_info(params, render_source_info_by_param)
    if spec.action:
        params.setdefault("__action", spec.action)
    if "prompt" in params and params.get("input_mode") != TEXT_MODE:
        try:
            managed_assets = AssetLibraryService.get_instance().snapshot()
        except Exception:
            # Submission must still work when the optional shared library is unavailable.
            managed_assets = None
        params["prompt"] = expand_prompt_asset_bindings(
            params["prompt"],
            spec.asset_bindings,
            managed_assets,
            reference_tokens=reference_tokens,
        )
        params["prompt"] = _apply_prompt_options(params["prompt"], context, push_error)
    return params
