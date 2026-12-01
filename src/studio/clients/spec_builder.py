"""客户端状态 ↔ TaskSpec 的构建与应用。

- :func:`build_spec_from_client`: 从当前客户端参数(UI 形态)构建 TaskSpec
- :func:`build_spec_from_submission`: 从提交形态参数构建 TaskSpec(旁路任务入口用,
  如线稿提取/API 动作/提示词反求, 其参数由 payload builder 直接构造)
- :func:`apply_spec_to_client`: 将 TaskSpec 参数写回客户端(恢复到 UI)
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

from ..core.asset_list import SequentialAssetList
from ..core.asset_params import (
    collect_missing_asset_paths,
    empty_asset_list_for_type,
    is_asset_list_type,
)
from ..core.task_spec import PRIVATE_PARAM_KEYS, TaskSpec, decode_param_value, encode_param_value
from ..core.tripo_multiview import TEXT_INACTIVE_PARAMS, TEXT_MODE
from ..core.source_locations import parameter_source_locations
from ..assets.models import PromptAssetBinding
from ..assets.bindings import (
    binding_token_matches_source_kind,
    remove_prompt_asset_binding_token,
)

if TYPE_CHECKING:
    from ..config.model_registry import ModelConfig

GetMeta = Callable[[str], dict[str, Any]]
GetValue = Callable[[str], Any]
SetValue = Callable[[str, Any], None]


def build_spec_from_client(
    model_name: str,
    model_id: str,
    model_config: "ModelConfig",
    meta: dict[str, dict[str, Any]],
    get_value: GetValue,
    asset_bindings: list[dict[str, Any]] | None = None,
) -> TaskSpec:
    params: dict[str, Any] = {}
    live_asset_ids: set[str] = set()
    inactive: frozenset[str] | tuple[str, ...] = ()
    prompt_visibility = meta.get("prompt", {}).get("visible_when") or {}
    if prompt_visibility and prompt_visibility.get("input_mode") == TEXT_MODE:
        if get_value("input_mode") == TEXT_MODE:
            inactive = TEXT_INACTIVE_PARAMS
            asset_bindings = None
        else:
            inactive = ("prompt", "negative_prompt")
    for param_name in meta:
        if param_name in inactive:
            continue
        value = get_value(param_name)
        if value is not None:
            params[param_name] = encode_param_value(value)
            if isinstance(value, SequentialAssetList):
                live_asset_ids.update(str(getattr(asset, "id", "")) for asset in value)

    valid_bindings: list[dict[str, Any]] = []
    for raw_binding in asset_bindings or ():
        binding = PromptAssetBinding.from_dict(raw_binding)
        if not binding_token_matches_source_kind(
            binding.source_kind,
            binding.token_text,
        ):
            continue
        bound_ids = {ref.list_asset_id for ref in binding.refs if ref.list_asset_id}
        if bound_ids and not bound_ids.issubset(live_asset_ids):
            prompt = params.get("prompt")
            if isinstance(prompt, str):
                params["prompt"] = remove_prompt_asset_binding_token(
                    prompt,
                    binding,
                )
            continue
        valid_bindings.append(binding.to_dict())

    action = model_config.default_action
    return TaskSpec(
        model_name=model_name,
        model_id=model_id,
        channel=model_config.channel,
        action=action,
        generation_type=model_config.get_action_output_type(action),
        params=params,
        asset_bindings=copy.deepcopy(valid_bindings),
        source_locations=parameter_source_locations(params),
    )


def build_spec_from_submission(
    model_name: str,
    model_id: str,
    model_config: "ModelConfig",
    params: dict[str, Any],
) -> TaskSpec:
    action = params.get("__action", model_config.default_action)
    # 深拷贝隔离: 任务会在子线程 prepare 中原地更新参数(如渲染源解析)
    clean_params = {key: copy.deepcopy(value) for key, value in params.items() if key not in PRIVATE_PARAM_KEYS}
    return TaskSpec(
        model_name=model_name,
        model_id=model_id,
        channel=model_config.channel,
        action=action,
        generation_type=model_config.get_action_output_type(action),
        params=clean_params,
    )


def _as_asset_list(value: Any, param_type: str) -> SequentialAssetList | None:
    if isinstance(value, SequentialAssetList):
        return value
    # 旁路提交的 spec 中资产参数是纯路径列表, 重建为资产列表
    if isinstance(value, list):
        assets = empty_asset_list_for_type(param_type)
        if assets is None:
            return None
        for path in value:
            if isinstance(path, str) and path:
                assets.append(path)
        return assets
    return None


def apply_spec_to_client(
    spec: TaskSpec,
    meta: dict[str, dict[str, Any]],
    get_meta: GetMeta,
    set_value: SetValue,
) -> tuple[list[str], list[str]]:
    """将 spec 参数写回当前客户端。

    Returns:
        (未能恢复的参数名, 缺失的资产文件路径)
    """
    skipped: list[str] = []
    missing_paths: list[str] = []
    for key, raw_value in spec.params.items():
        if key not in meta:
            if not key.startswith("__"):
                skipped.append(key)
            continue
        param_meta = get_meta(key)
        param_type = param_meta.get("type")
        value = decode_param_value(raw_value)
        if is_asset_list_type(param_type):
            assets = _as_asset_list(value, param_type)
            if assets is None:
                skipped.append(key)
                continue
            limit = param_meta.get("limit") or len(assets)
            assets.clamp(limit)
            missing_paths.extend(collect_missing_asset_paths(assets))
            set_value(key, assets)
        else:
            set_value(key, value)
    return skipped, missing_paths
