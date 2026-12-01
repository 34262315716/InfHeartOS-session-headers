"""Shared preferred-model and preset helpers for the asset workshop.

The workshop deliberately exposes one preferred model per asset type.  The
actual catalog is still authoritative: a configured model is selected only
when it is present in the live catalog, otherwise the service default is used.
"""
from __future__ import annotations

from typing import Any, Iterable


TYPE_TO_GENERATION = {
    "image": "IMAGE_GENERATION",
    "video": "VIDEO_GENERATION",
    "model": "MODEL_GENERATION",
    "IMAGE_GENERATION": "IMAGE_GENERATION",
    "VIDEO_GENERATION": "VIDEO_GENERATION",
    "MODEL_GENERATION": "MODEL_GENERATION",
    "image_to_scene": "IMAGE_GENERATION",
    "refine_model": "MODEL_GENERATION",
}

WORKSHOP_PRESETS = {
    "refine_model": (
        ("detail", "提升细节", "提升几何细节、材质质量和拓扑完整度。"),
        ("preserve", "保持原结构", "保持原模型结构、姿态和比例，增强表面质量。"),
        ("game_ready", "游戏资产优化", "优化拓扑、材质和面数，使模型适合实时游戏使用。"),
        ("material", "材质增强", "增强材质层次、纹理清晰度和真实光照响应。"),
    ),
    "image_to_scene": (
        ("scene", "还原完整场景", "根据参考图还原可编辑的完整场景。"),
        ("key_objects", "提取关键物体", "识别并提取参考图中的关键物体。"),
        ("architecture", "建筑空间还原", "还原建筑结构、空间布局和主要材质。"),
        ("interior", "室内场景还原", "还原室内空间、家具和光照氛围。"),
        ("nature", "自然环境还原", "还原地形、植被、天空和环境光照。"),
    ),
}


def generation_type_for(task: str) -> str:
    """Return the generation catalog type for a workshop task."""
    return TYPE_TO_GENERATION.get(str(task), str(task))


def preferred_model_key(config: Any, task: str) -> str:
    """Read the type-level preferred model from AgentConfig-like objects."""
    if config is None:
        return ""
    kind = generation_type_for(task)
    if isinstance(config, dict):
        routing = config.get("generation_routing", config)
        defaults = routing.get("default_models", {}) if isinstance(routing, dict) else {}
        value = defaults.get(kind.lower().replace("_generation", ""), "") if isinstance(defaults, dict) else ""
        return str(value or "").strip()
    try:
        return str(config.generation_default_model(kind) or "").strip()
    except (AttributeError, TypeError, ValueError):
        return ""


def choose_preferred_model(models: Iterable[dict], preferred: str = "") -> dict | None:
    """Choose configured preferred model, then service default, then first."""
    values = tuple(model for model in models if isinstance(model, dict))
    if not values:
        return None
    key = str(preferred or "").strip()
    if key:
        selected = next(
            (model for model in values
             if key in {str(model.get("model_key") or ""), str(model.get("model_name") or "")}),
            None,
        )
        if selected is not None:
            return selected
    return next((model for model in values if model.get("is_service_default")), values[0])


def preset_prompt(task: str, preset: str) -> str:
    """Return the short default instruction associated with a preset id."""
    for identifier, _label, prompt in WORKSHOP_PRESETS.get(task, ()):
        if identifier == preset:
            return prompt
    return ""
