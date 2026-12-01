from __future__ import annotations

from typing import Any
from uuid import uuid4

from ..core.image_asset import ImageSource
from ...utils.render import RenderType


def build_line_art_params(
    prompt: str,
    reference_images: list[str] | None,
    resolution: str,
    frame: int,
) -> dict[str, Any]:
    has_external = bool(reference_images)
    params: dict[str, Any] = {
        "prompt": prompt,
        "reference_images": reference_images or [""],
        "aspect_ratio": "Auto",
        "resolution": resolution,
        "__disable_system_prompt": True,
    }
    if not has_external:
        params["__render_source_info"] = {
            "render_sources": [
                {
                    "path": "",
                    "index": 0,
                    "seq": 1,
                    "name": "Camera",
                    "id": str(uuid4()),
                    "source_type": ImageSource.CAMERA,
                    "render_type": RenderType.FAST_RENDER,
                    "frame": frame,
                }
            ],
        }
    return params


def build_edit_text_params(
    prompt: str,
    reference_images: list[str],
    aspect_ratio: str,
    resolution: str,
) -> dict[str, Any]:
    return {
        "prompt": prompt,
        "reference_images": reference_images,
        "aspect_ratio": aspect_ratio,
        "resolution": resolution,
        "__disable_system_prompt": True,
    }


def build_generate_model_params(image_path: str) -> dict[str, Any]:
    return {
        "reference_images": [image_path],
        "face_limit": 5000,
        "texture_type": "Default",
        "texture_quality": "detailed",
        "auto_size": "Enable",
    }


def build_generate_model_payload(image_path: str) -> tuple[str, dict[str, Any]]:
    task_id = str(uuid4())
    return task_id, build_generate_model_params(image_path)


def build_api_task_payload(image_path: str, action: str) -> tuple[str, dict[str, Any]]:
    task_id = str(uuid4())
    params = {
        "reference_images": [image_path],
        "__action": action,
    }
    return task_id, params


def build_prompt_reverse_payload(image_path: str) -> tuple[str, dict[str, Any]]:
    task_id = str(uuid4())
    params = {
        "reference_images": [image_path],
        "__action": "prompt_reverse",
    }
    return task_id, params
