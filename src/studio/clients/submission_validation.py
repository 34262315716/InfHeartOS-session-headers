from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ...i18n import _T

from .submission_gate import check_submission
from ..core.asset_list import SequentialAssetList
from ..core.asset_params import asset_param_errors, is_asset_list_type
from ..core.video_reference_validation import check_video_reference_requirement
from ..core.image_size_validation import check_image_size_requirement
from ..core.tripo_multiview import TEXT_MODE, check_tripo_reference_requirement
from ..providers.builders.tripo_image_inputs import check_input_shape
from ...logger import logger
from ...utils import check_cache_folder_writable_permission, get_pref


PushError = Callable[[Any], None]
GetValue = Callable[[str], Any]


def validate_asset_params(
    meta: dict[str, dict[str, Any]],
    get_value: GetValue,
    push_error: PushError,
) -> bool:
    for param_name, param_meta in meta.items():
        if not is_asset_list_type(param_meta.get("type")):
            continue
        value = get_value(param_name)
        if not isinstance(value, SequentialAssetList):
            continue
        errors = asset_param_errors(value, param_meta)
        if errors:
            push_error(_T("Asset list constraints are not satisfied"))
            logger.warning("Asset validation failed for %s: %s", param_name, errors)
            return False
    return True


def validate_before_submit(
    account,
    model_config,
    meta: dict[str, dict[str, Any]],
    get_value: GetValue,
    push_error: PushError,
) -> bool:
    """Run submission preflight checks without owning client state."""
    pref = get_pref()

    if not Path(pref.output_cache_dir).exists():
        push_error(_T("Cache folder not found. Please choose another folder."))
        return False
    try:
        check_cache_folder_writable_permission()
    except PermissionError as e:
        push_error(e)
        return False

    if not model_config:
        push_error(_T("Model configuration not loaded"))
        return False

    refusal = check_submission(account, model_config)
    if refusal is not None:
        push_error(refusal)
        return False

    text_input = "input_mode" in meta and get_value("input_mode") == TEXT_MODE
    if not text_input and not validate_asset_params(meta, get_value, push_error):
        return False

    refusal = check_tripo_reference_requirement(model_config, get_value)
    if refusal is not None:
        push_error(refusal)
        return False

    refusal = check_video_reference_requirement(model_config, get_value)
    if refusal is not None:
        push_error(refusal)
        return False

    refusal = check_image_size_requirement(model_config, get_value)
    if refusal is not None:
        push_error(refusal)
        return False

    endpoint = model_config.get_endpoint()
    builder = endpoint.get("request_builder") or model_config.request_builder
    if builder == "TripoV3ImageBuilder":
        for name in ("main_image", "image_path", "reference_images", "mask_path"):
            value = get_value(name)
            if isinstance(value, SequentialAssetList):
                paths = value.paths_for_submission()
            elif isinstance(value, str):
                paths = [value]
            elif isinstance(value, list):
                paths = value
            else:
                continue
            for path in paths:
                if not isinstance(path, str) or not path:
                    continue
                try:
                    check_input_shape(path)
                except ValueError as error:
                    push_error(error)
                    return False
    return True
