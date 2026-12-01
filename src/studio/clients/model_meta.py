from __future__ import annotations

import copy
from typing import Any

from ..config.model_registry import ModelConfig
from ..core.common import GenerationType, WidgetName
from ..core.image_asset import ImageAssetList
from ..core.media_asset import MediaAssetList
from ...logger import logger


def default_value_for_param(param_def: dict[str, Any]):
    param_type = param_def.get("type", "STRING")
    if param_type == "STRING":
        return ""
    if param_type == "ENUM":
        options = param_def.get("options", [])
        return options[0] if options else ""
    if param_type == "NUMBER":
        return 0
    if param_type == "BOOLEAN":
        return False
    if param_type == "IMAGE_LIST":
        return ImageAssetList()
    if param_type == "MEDIA_LIST":
        return MediaAssetList()
    return None


def build_default_params(model_config: ModelConfig | None, extra_params: list[dict[str, Any]]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if not model_config:
        return params
    for pdef in model_config.parameters + extra_params:
        pname = pdef.get("name")
        if not pname:
            continue
        params[pname] = pdef["default"] if "default" in pdef else default_value_for_param(pdef)
    return params


def create_extra_param_groups() -> dict[GenerationType | str, list[dict[str, Any]]]:
    return {
        "default": [
            {
                "name": WidgetName.BATCH_COUNT,
                "display_name": "Batch Count",
                "type": "INT",
                "default": 1,
                "min": 1,
                "max": 16,
                "step": 1,
                "ui_style": {
                    "hide_title": True,
                    "rounding": 100,
                },
            }
        ],
        GenerationType.IMAGE: [],
        GenerationType.VIDEO: [],
        GenerationType.AUDIO: [],
        GenerationType.TEXT: [],
        GenerationType.MODEL: [],
    }


def extra_params_for_generation_type(
    extra_param_groups: dict[GenerationType | str, list[dict[str, Any]]],
    generation_type: GenerationType,
) -> list[dict[str, Any]]:
    return extra_param_groups.get(generation_type, []) + extra_param_groups.get("default", [])


def _copy_optional_param_fields(target: dict[str, Any], source: dict[str, Any]) -> None:
    for field in (
        "default",
        "options",
        "limit",
        "min",
        "max",
        "step",
        "visible_when",
        "processor",
        "group",
        "group_display_name",
    ):
        if field in source:
            target[field] = source[field]
    for field in ("accept", "type_limits", "dynamic_bounds", "dynamic_options", "ui_style"):
        if field in source:
            target[field] = copy.deepcopy(source[field])


def generate_meta(
    model_config: ModelConfig | None,
    current_model_name: str,
    extra_params: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build descriptor metadata from model config plus UI-only params."""
    meta: dict[str, Any] = {}

    params: list[dict[str, Any]] = []
    if not model_config:
        logger.warning("模型配置未加载")
    elif not model_config.parameters:
        logger.warning(f"模型 {current_model_name} 没有参数定义")
    else:
        params = model_config.parameters

    for param in params + extra_params:
        param_name = param.get("name")
        if not param_name:
            continue
        meta[param_name] = {
            "display_name": param.get("display_name", param_name),
            "category": param.get("category", "Input"),
            "type": param.get("type", "STRING"),
        }
        _copy_optional_param_fields(meta[param_name], param)

    return meta
