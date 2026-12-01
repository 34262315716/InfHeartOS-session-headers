from .base import ModelValidator, ProviderValidationContext
from .registry import ModelValidatorRegistry
from .sd2_media_validator import SD2MediaValidator
from .seedance25_media_validator import Seedance25MediaValidator
from .minimax_video_validator import MiniMaxVideoValidator
from .midjourney_video_validator import MidjourneyVideoValidator
from .image_validator import ImageValidator

ModelValidatorRegistry.register("SD2MediaValidator", SD2MediaValidator)
ModelValidatorRegistry.register("Seedance25MediaValidator", Seedance25MediaValidator)
ModelValidatorRegistry.register("MiniMaxVideoValidator", MiniMaxVideoValidator)
ModelValidatorRegistry.register("MidjourneyVideoValidator", MidjourneyVideoValidator)
ModelValidatorRegistry.register("ImageValidator", ImageValidator)

__all__ = [
    "ModelValidator",
    "ProviderValidationContext",
    "ModelValidatorRegistry",
    "SD2MediaValidator",
    "Seedance25MediaValidator",
    "MiniMaxVideoValidator",
    "MidjourneyVideoValidator",
    "ImageValidator",
]
