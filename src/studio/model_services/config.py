"""Shared model selection without creating conversations or Agent workers."""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import threading
from urllib.parse import urlsplit

from ..agent.config import AgentConfig, MODEL_SERVICE_PURPOSES, MODEL_SERVICE_SESSION, ModelOption
from .migration import ModelServiceMigrationError, initialize_model_services

_SHARED_CONFIG: AgentConfig | None = None
_SHARED_LOCK = threading.Lock()


def get_shared_config() -> AgentConfig:
    """Return the process registry. This never constructs AgentService."""
    global _SHARED_CONFIG
    with _SHARED_LOCK:
        if _SHARED_CONFIG is None:
            config = AgentConfig()
            try:
                initialize_model_services(config)
            except (OSError, ValueError) as exc:
                config.migration_error = str(exc)
                config.migration_error_purposes = exc.purposes if isinstance(exc, ModelServiceMigrationError) else ()
            _SHARED_CONFIG = config
        return _SHARED_CONFIG


def resolve_for_purpose(
    config: AgentConfig,
    purpose: str,
    *,
    session_model_key: str = "",
    explicit_model_key: str = "",
    has_images: bool = False,
) -> ModelOption:
    """Resolve one declared route; failures never select a different account.

    An explicit chooser wins. Suggestions and Genesis otherwise follow an
    explicit session selection. Compatibility @session overrides preserve old
    recognition and scene-analysis behavior until the user chooses a route.
    """
    if purpose not in MODEL_SERVICE_PURPOSES:
        raise ValueError(f"Unknown model service purpose: {purpose}")
    if config.load_error:
        raise ValueError("模型与服务配置无法读取；请先修复 agent_config.json。")
    if config.migration_error and (not config.migration_error_purposes or purpose in config.migration_error_purposes):
        raise ValueError("模型服务迁移尚未完成；原设置已保留，请在设置 → 模型与服务中修复配置后重试。")
    if config.model_service_error:
        raise ValueError(config.model_service_error)
    settings = config.model_service_settings()
    if purpose == "prompt_reverse" and settings["reverse_legacy_pending"]:
        raise ValueError("旧提示词反推使用官方固定积分服务；请在模型与服务中确认改用共享视觉模型后再提交。")
    requires_vision = has_images or purpose in {"recognition", "ocr", "prompt_reverse", "background_removal"}
    uses_vision_default = purpose in {"recognition", "ocr", "prompt_reverse", "background_removal"} or (purpose == "scene_analysis" and has_images)
    default_key = settings["vision_model"] if uses_vision_default else settings["text_model"]
    selected = str(explicit_model_key).strip()
    if not selected and purpose in {"genesis", "suggestions"}:
        selected = str(session_model_key).strip()
    if not selected:
        selected = settings["overrides"].get(purpose, "")
    if selected == MODEL_SERVICE_SESSION:
        selected = str(session_model_key).strip() or settings["text_model"]
    selected = selected or default_key
    if not selected:
        kind = "视觉" if requires_vision else "文字"
        raise ValueError(f"尚未选择{kind}模型；请在设置 → 模型与服务中选择。")
    model = config.resolve_model(selected)
    if model is None:
        raise ValueError(f"模型“{selected}”不可用或已移除；请在设置 → 模型与服务中重新选择，不会自动切换服务。")
    if requires_vision and not model.supports_vision:
        raise ValueError(f"模型“{model.label}”不支持图片输入；请在设置 → 模型与服务中选择视觉模型。")
    if purpose == "background_removal" and not model.supports_image_output:
        raise ValueError(f"模型“{model.label}”未启用图片输出；请在模型与服务中选择支持图像输出的模型。")
    parsed = urlsplit(model.base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None:
        raise ValueError(f"服务“{model.provider}”的地址无效；请在模型与服务中修正。")
    if not model.api_key.strip():
        instruction = "请先登录官方账号" if model.provider == "official" else "请在模型与服务中填写 API Key"
        raise ValueError(f"服务“{model.provider}”缺少凭证；{instruction}。")
    if model.api_mode not in {"chat_completions", "responses"}:
        raise ValueError(f"服务“{model.provider}”的协议不受支持；请在模型与服务中修正。")
    if purpose == "background_removal" and model.api_mode != "responses":
        raise ValueError("图片输出仅支持 Responses 协议；请在模型与服务中选择对应模型。")
    return model


def config_revision(config: AgentConfig) -> str:
    """Opaque binding of current routes, capabilities and credentials.

    Call when creating/checking a request, not once per rendered control.
    The returned value is safe to retain in local request metadata; credentials
    themselves are never returned or written by this helper.
    """
    payload = {
        "settings": config.model_service_settings(),
        "models": [asdict(replace(model, attachment_uploader=None)) for model in config.list_models()],
        "errors": [bool(config.load_error), bool(config.migration_error), bool(config.model_service_error)],
        "migration_error_purposes": config.migration_error_purposes,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
