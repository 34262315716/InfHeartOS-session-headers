from enum import Enum


class WidgetName:
    """集中管理硬编码的 widget 参数名，避免改名时在多个文件静默断裂。

    仅用于"按 widget 名引用/定义"的场景(widget_name 比较、extra_param 定义、
    DescriptorFactory 按名覆盖)。定价 key(PricingKey)、后端 API 参数名属于不同
    命名空间，不在此处统一。
    """

    PROMPT = "prompt"
    RESOLUTION = "resolution"
    ASPECT_RATIO = "aspect_ratio"
    BATCH_COUNT = "batch_count"
    OUTPUT_FORMAT = "output_format"
    POST_PROCESS = "post_process"


class PromptOption(Enum):
    CAMERA_INFO = "@[camera_info]"
    LIGHT_INFO = "@[light_info]"
    PROMPT_REVERSE = "@[prompt_reverse]"
    TODO = ""


class GenerationType(str, Enum):
    """生成类型枚举，值与 ModelConfig.category 保持一致"""

    IMAGE = "IMAGE_GENERATION"
    VIDEO = "VIDEO_GENERATION"
    AUDIO = "AUDIO_GENERATION"
    TEXT = "TEXT_GENERATION"
    MODEL = "MODEL_GENERATION"
    SPLAT = "SPLAT_GENERATION"
    UNKNOWN = "UNKNOWN"
