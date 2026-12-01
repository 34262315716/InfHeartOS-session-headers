"""内置模型模板(跨模型共用的默认配置)"""

from copy import deepcopy
from typing import Any



class ModelTemplate:
    """内置模型模板基类。

    模板用于承载跨模型共用的默认配置，不会作为真实模型注册到 UI 列表中。
    """

    model_id: str = ""
    model_name: str = ""
    provider: str = "template"
    category: str = ""
    config: dict[str, Any] = {}

    @classmethod
    def to_model_data(cls) -> dict[str, Any]:
        data = deepcopy(cls.config)
        data.setdefault("modelId", cls.model_id or cls.__name__)
        data.setdefault("modelName", cls.model_name or cls.__name__)
        data.setdefault("provider", cls.provider)
        data.setdefault("category", cls.category)
        return data


class ImageV2Template(ModelTemplate):
    model_id = "image-v2-template"
    model_name = "ImageV2Template"
    provider = "template"
    category = "IMAGE_GENERATION"
    config = {
        "endpoint": {
            "help_url": "https://shimo.im/docs/47kgMZ7nj4Sm963V",
            "base_url": "{account_api_base_url}",
            "entry": "v2/service/image",
            "method": "POST",
            "headers": {
                "X-Model-ID": "{modelId}",
                "X-Image-Size": "{size}",
                "Content-Type": "application/json",
            },
            "request_builder": "V2ImageBuilder",
            "response_parser": "V2ImageParser",
        },
        "input_processors": [
            {
                "processor": "RenderProcessor",
                "group": "main_image",
                "input_mapping": {
                    "render_sources": "reference_images",
                },
                "output_mapping": {
                    "rendered_images": "reference_images",
                },
            },
        ],
        "validators": [
            "ImageValidator",
        ],
        "parameters": [
            {
                "name": "prompt",
                "display_name": "Prompt",
                "category": "Input",
                "type": "STRING",
                "default": "",
                "ui_style": {
                    "hide_title": False,
                    "multiline": True,
                    "resizable": True,
                },
            },
            {
                "name": "reference_images",
                "display_name": "Reference Images",
                "category": "Input",
                "type": "IMAGE_LIST",
                "limit": 12,
                "ui_style": {
                    "hide_title": False,
                },
            },
            {
                "name": "aspect_ratio",
                "display_name": "Size Config",
                "category": "Input",
                "type": "ENUM",
                "options": [
                    "Auto",
                    "1:1",
                    "9:16",
                    "16:9",
                    "3:4",
                    "4:3",
                    "3:2",
                    "2:3",
                    "5:4",
                    "4:5",
                    "21:9",
                ],
                "ui_style": {
                    "hide_title": True,
                    "rounding": 100,
                },
            },
            {
                "name": "resolution",
                "display_name": "Resolution",
                "category": "Input",
                "type": "ENUM",
                "options": ["1K", "2K", "4K"],
                "ui_style": {
                    "hide_title": True,
                    "rounding": 100,
                },
            },
        ],
        "request_builder": "V2ImageBuilder",
        "response_parser": "V2ImageParser",
        "actions": {
            "generate": {
                "display_name": "Generate Image",
                "description": "Generate image from text prompt or reference",
            },
            "edit": {
                "display_name": "Edit Image",
                "description": "Edit existing image with prompt/mask",
            },
        },
        "default_action": "generate",
    }


MODEL_TEMPLATE_CLASSES: tuple[type[ModelTemplate], ...] = (ImageV2Template,)
