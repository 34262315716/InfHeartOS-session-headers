from enum import Enum

from ..core.common import GenerationType


class AIStudioPanelType(str, Enum):
    NONE = "none"
    IMAGE_GENERATION = GenerationType.IMAGE.value
    VIDEO_GENERATION = GenerationType.VIDEO.value
    MODEL_GENERATION = GenerationType.MODEL.value
    SPLAT_GENERATION = GenerationType.SPLAT.value
    AUDIO_GENERATION = GenerationType.AUDIO.value
    TEXT_GENERATION = GenerationType.TEXT.value
    AI_AGENT = "ai_agent"
    THEME_GENERATION = "theme_generation"
    ENVIRONMENT_GENERATION = "environment_generation"
    MATERIAL_GENERATION = "material_generation"
    SETTINGS = "settings"
    HISTORY = "history"
