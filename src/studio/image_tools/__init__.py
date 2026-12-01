from .base import ToolState
from .apply_to_world_environment_tool import ApplyToWorldEnvironmentTool
from .edit_image_tool import EditImageTool
from .edit_text_panel import EditTextPanel
from .extract_lineart_tool import ExtractLineartTool
from .mask_layer_edit_tool import MaskLayerEditTool
from .prompt_reverse_tool import PromptReverseTool
from .registry import ImageToolRegistry
from .remove_background_tool import RemoveBackgroundTool
from .remove_background_by_chroma_key import RemoveBackgroundByChromaKeyTool
__all__ = [
    "ImageToolRegistry",
    "ToolState",
    "ApplyToWorldEnvironmentTool",
    "PromptReverseTool",
    "RemoveBackgroundTool",
    "RemoveBackgroundByChromaKeyTool",
    "ExtractLineartTool",
    "EditImageTool",
    "EditTextPanel",
    "MaskLayerEditTool",
]


def register_default_tools():
    """按菜单顺序注册所有默认工具"""
    ImageToolRegistry.register(PromptReverseTool())
    ImageToolRegistry.register(MaskLayerEditTool())
    ImageToolRegistry.register(EditImageTool())
    ImageToolRegistry.register(ApplyToWorldEnvironmentTool())
    ImageToolRegistry.register(RemoveBackgroundTool())
    ImageToolRegistry.register(RemoveBackgroundByChromaKeyTool())
    ImageToolRegistry.register(ExtractLineartTool())
    # ImageToolRegistry.register(EditTextPanel())


register_default_tools()
