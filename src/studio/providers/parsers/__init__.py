from .base import ResponseParser
from .registry import ParserRegistry
from .api_parser import APIParser
from .tripo_v3_task_parser import TripoV3TaskParser
from .v2_image_parser import V2ImageParser
from .sd2_parser import SD2Parser

# 自动注册所有解析器
ParserRegistry.register("APIParser", APIParser)
# Tripo 3D 经 DCC 中转提交后的 apiv3 响应
ParserRegistry.register("TripoV3TaskParser", TripoV3TaskParser)
# V2 图像生成解析器（account 模式异步提交）
ParserRegistry.register("V2ImageParser", V2ImageParser)
# SD2 视频生成解析器（account 模式异步提交）
ParserRegistry.register("SD2Parser", SD2Parser)

__all__ = [
    "ResponseParser",
    "ParserRegistry",
    "APIParser",
    "TripoV3TaskParser",
    "V2ImageParser",
    "SD2Parser",
]
