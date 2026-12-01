from .api_builder import APIBuilder
from .base import ProviderRequest, RequestBuilder, RequestData
from .prompt_reverse_builder import PromptReverseBuilder
from .registry import BuilderRegistry
from .sd2_builder import SD2Builder
from .midjourney_video_builder import MidjourneyVideoBuilder
from .tripo_v3_image_builder import TripoV3ImageBuilder
from .tripo_v3_model_builder import TripoV3ModelBuilder
from .tripo_texture_builder import TripoTextureBuilder
from .tripo_v3_multiview_image_builder import TripoV3MultiviewImageBuilder, TripoV3SplatBuilder
from .v2_image_builder import V2ImageBuilder

# 自动注册所有构建器
BuilderRegistry.register("APIBuilder", APIBuilder)
# Tripo 3D 唯一的提交路径: 经 DCC 中转的 apiv3
BuilderRegistry.register("TripoV3ModelBuilder", TripoV3ModelBuilder)
BuilderRegistry.register("TripoTextureBuilder", TripoTextureBuilder)
# 图像模型的官渠道: 经 DCC 中转的 apiv3 文生图 / 图生图
BuilderRegistry.register("TripoV3ImageBuilder", TripoV3ImageBuilder)
BuilderRegistry.register("TripoV3MultiviewImageBuilder", TripoV3MultiviewImageBuilder)
BuilderRegistry.register("TripoV3SplatBuilder", TripoV3SplatBuilder)
BuilderRegistry.register("PromptReverseBuilder", PromptReverseBuilder)

# V2 图像生成构建器（account 模式：从统一参数直接构建 ServiceV2ImageGenBo）
BuilderRegistry.register("V2ImageBuilder", V2ImageBuilder)
# SD2 视频生成构建器（account 模式：从统一参数直接构建 ServiceV2VideoGenBo）
BuilderRegistry.register("SD2Builder", SD2Builder)
BuilderRegistry.register("MidjourneyVideoBuilder", MidjourneyVideoBuilder)

__all__ = [
    "RequestBuilder",
    "ProviderRequest",
    "RequestData",
    "BuilderRegistry",
    "APIBuilder",
    "TripoV3ModelBuilder",
    "TripoV3ImageBuilder",
    "TripoV3MultiviewImageBuilder",
    "TripoV3SplatBuilder",
    "PromptReverseBuilder",
    "V2ImageBuilder",
    "SD2Builder",
    "MidjourneyVideoBuilder",
]
