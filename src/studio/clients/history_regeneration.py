from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING

import bpy
from bpy.app.translations import pgettext_iface as _T

from .base import StudioHistoryItem
from .client_pricing import compute_price
from .spec_builder import apply_spec_to_client
from .submission_gate import check_submission
from .submission_params import build_submission_params_from_spec
from .task_submission import submit_universal_task
from ..assets.bindings import inject_resolved_prompt_asset_notes
from ..assets.service import AssetLibraryService
from ..config.model_registry import ModelRegistry
from ..core.asset_list import SequentialAssetList
from ..core.asset_params import collect_missing_asset_paths
from ..core.common import GenerationType
from ..core.pricing import PricingService
from ..core.retexture_request import RETEXTURE_ACTION
from ..core.tripo_multiview import SINGLE_IMAGE_MODE, TEXT_MODE
from ...logger import logger
from ...utils.render import capture_render_context

if TYPE_CHECKING:
    from .universal_client import UniversalClient
    from ..studio import AIStudio
    from ..config.model_config import ModelConfig


def _map_generation_type_to_panel(gen_type: GenerationType):
    # Lazy import to avoid circular import with panels.app -> universal_client.
    from ..panels.app import AIStudioPanelType

    mapping = {
        GenerationType.IMAGE: AIStudioPanelType.IMAGE_GENERATION,
        GenerationType.VIDEO: AIStudioPanelType.VIDEO_GENERATION,
        GenerationType.MODEL: AIStudioPanelType.MODEL_GENERATION,
        GenerationType.SPLAT: AIStudioPanelType.SPLAT_GENERATION,
        GenerationType.AUDIO: AIStudioPanelType.AUDIO_GENERATION,
        GenerationType.TEXT: AIStudioPanelType.TEXT_GENERATION,
    }
    return mapping.get(gen_type)


def restore_history_params(client: "UniversalClient", item: StudioHistoryItem, app: "AIStudio") -> bool:
    """将历史项参数恢复到 UI, 供用户编辑后再生成。"""
    spec = item.spec
    if spec.action == RETEXTURE_ACTION:
        return app.refinement.open_texture_history(item, new_version=True)
    if not spec.is_valid():
        app.push_error_message(_T("History item has no task spec"))
        return False
    if spec.model_name in {"API", "CTalk"}:
        app.push_error_message(_T("This legacy tool can no longer be resubmitted. Use the current model tool."))
        return False

    panel = _map_generation_type_to_panel(item.generation_type)
    if panel is None:
        app.push_error_message(_T("This history item type does not support restoring parameters"))
        return False

    app.select_active_panel(panel)
    available_models = app.get_available_models(panel.value)
    if spec.model_name not in available_models:
        app.push_error_message(_T("History model is unavailable in current mode"))
        return False

    app.clear_active_category()
    # 渠道决定提交 ID / 价格 / 参数选项, 须在激活客户端前切换; 渠道已下线时保留当前渠道
    if spec.channel and not ModelRegistry.get_instance().select_channel(spec.model_name, spec.channel):
        logger.warning(f"History channel unavailable, keeping current channel: {spec.model_name} / {spec.channel}")
    app.select_active_client(spec.model_name)

    skipped, missing_paths = apply_spec_to_client(spec, client.meta, client.get_meta, client.set_value)
    if "input_mode" in client.meta and not spec.params.get("input_mode"):
        client.set_value("input_mode", SINGLE_IMAGE_MODE)
    client.set_asset_bindings(spec.asset_bindings)
    if skipped:
        logger.warning(f"History params not restored (absent in current model): {skipped}")
    if missing_paths:
        app.push_error_message(_T("Some reference files are missing"))
    return True


def _missing_resolved_paths(item: StudioHistoryItem, model_config: "ModelConfig") -> list[str]:
    """检查 resolved_params 中资产参数引用的文件是否仍然存在。"""
    missing: list[str] = []
    asset_param_names = {
        param_def.get("name")
        for param_def in model_config.parameters
        if param_def.get("type") in ("IMAGE_LIST", "MEDIA_LIST")
    }
    for name in asset_param_names:
        paths = item.resolved_params.get(name)
        if not isinstance(paths, list):
            continue
        for path in paths:
            if isinstance(path, str) and path and not Path(path).exists():
                missing.append(path)
    return missing


def _missing_spec_paths(item: StudioHistoryItem) -> list[str]:
    """检查 spec 中非渲染源资产文件是否仍然存在(渲染源会重新渲染, 跳过)。"""
    missing: list[str] = []
    for value in item.spec.decoded_params().values():
        if isinstance(value, SequentialAssetList):
            missing.extend(collect_missing_asset_paths(value))
    return missing


def regenerate_from_history(
    client: "UniversalClient",
    item: StudioHistoryItem,
    app: "AIStudio",
) -> bool:
    """从历史项直接重新提交任务(不经过 UI)。"""
    spec = item.spec
    if spec.action == RETEXTURE_ACTION:
        return app.refinement.open_texture_history(item, new_version=True)
    if not spec.is_valid():
        app.push_error_message(_T("History item has no task spec"))
        return False

    registry = ModelRegistry.get_instance()
    if not registry.has_model(spec.model_name):
        app.push_error_message(_T("History model is unavailable in current mode"))
        return False
    model_config = registry.get_model(spec.model_name)
    refusal = check_submission(app.state, model_config)
    if refusal is not None:
        app.push_error_message(refusal)
        return False
    # 提交 ID 只取当前目录/配置; 历史里存的是提交当时的目录 ID, 目录重建后可能已失效
    model_id = registry.resolve_submit_id(spec.model_name) or model_config.model_id

    # 优先复用完成时实际提交的参数(渲染源已是真实文件, 同输入再次生成);
    # 引用文件已丢失或任务未完成时, 回退到从 spec 重建(渲染源将重新渲染)。
    params = None
    if item.resolved_params and not _missing_resolved_paths(item, model_config):
        params = copy.deepcopy(item.resolved_params)
        prompt = params.get("prompt")
        if isinstance(prompt, str) and params.get("input_mode") != TEXT_MODE:
            try:
                snapshot = AssetLibraryService.get_instance().snapshot()
            except Exception:
                # Reusing completed history must not depend on the optional
                # shared library being available.
                snapshot = None
            params["prompt"] = inject_resolved_prompt_asset_notes(
                prompt,
                spec.asset_bindings,
                snapshot,
            )
    else:
        missing_paths = _missing_spec_paths(item)
        if missing_paths:
            logger.warning(f"Regenerate aborted, missing reference files: {missing_paths}")
            app.push_error_message(_T("Some reference files are missing"))
            return False

    try:
        if params is None:
            params = build_submission_params_from_spec(spec, bpy.context, client.push_error)
        estimated_cost = compute_price(
            PricingService.get_instance(),
            spec.model_name,
            model_config,
            params,
            1,
            "None",
        )
        submit_universal_task(
            model_id,
            spec.model_name,
            model_config,
            app.state.task_auth(model_config),
            params,
            capture_render_context(),
            client.task_manager,
            client.history,
            client._register_task_callbacks,
            client._on_completed,
            spec=spec,
            estimated_cost=estimated_cost,
        )
        app.push_success_message(_T("History task resubmitted"))
        return True
    except Exception as e:
        logger.exception("重新生成任务失败")
        client.push_error(e)
        return False
