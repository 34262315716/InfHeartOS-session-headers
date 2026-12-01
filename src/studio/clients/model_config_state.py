from __future__ import annotations

from ..config.model_registry import ModelConfig, ModelRegistry
from ..core.common import GenerationType
from ...logger import logger


def resolve_model_config(
    model_registry: ModelRegistry,
    current_model_name: str,
) -> tuple[str, ModelConfig | None]:
    # A client is created before the service catalog is synchronized, so an
    # empty name is an expected "not selected yet" state rather than an error.
    if current_model_name:
        try:
            return current_model_name, model_registry.get_model(current_model_name)
        except ValueError as e:
            # Keep reporting an explicitly persisted/selected model that no
            # longer exists; it needs the same fallback, but is actionable.
            logger.error(f"无法加载模型配置: {e}")

    # The universal client is shared by the image/video/3D panels.  During
    # startup it needs a concrete descriptor for its parameter store, and the
    # service-default image model is the established safe bootstrap choice.
    # ``list_models`` returns service defaults first.
    image_models = model_registry.list_models(category=GenerationType.IMAGE)
    if image_models:
        fallback = image_models[0]
        return fallback.model_name, fallback
    return current_model_name, None


def resolve_model_id(
    model_registry: ModelRegistry,
    model_name: str,
    manual_model_id: str,
    model_config: ModelConfig | None,
) -> str:
    submit_model_id = model_registry.resolve_submit_id(model_name)
    if submit_model_id:
        return submit_model_id
    if manual_model_id:
        return manual_model_id
    return model_config.model_id if model_config else ""
