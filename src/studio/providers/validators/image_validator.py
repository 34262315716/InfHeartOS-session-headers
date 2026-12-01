from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import ModelValidator, ProviderValidationContext
from ...core.exception import TranslatableParameterValidationException
from ...core.image_size_validation import (
    SINGLE_IMAGE_INPUTS,
    check_image_output_options,
    check_image_reference_count,
    check_image_reference_requirement,
    check_image_size_requirement,
)
from ...core.midjourney_prompt import STYLE_REFERENCE_IMAGES, format_midjourney_prompt, style_reference_path


class ImageValidator(ModelValidator):
    """Validate generic image model params before request building.

    Shared by all image generation models; add new checks here as needed.
    """

    def validate_before_submit(self, context: ProviderValidationContext) -> None:
        refusal = check_image_reference_requirement(context.model_config, lambda name: bool(context.params.get(name)))
        if refusal is not None:
            raise refusal
        refusal = check_image_output_options(context.model_config, context.params.get)
        if refusal is not None:
            raise refusal
        style_path = style_reference_path(context.model_config, context.params.get(STYLE_REFERENCE_IMAGES))
        format_midjourney_prompt(
            context.model_config, context.params.get("prompt") or context.params.get("user_prompt", ""),
            context.params.get, has_reference_images=bool(self._collect_image_paths(context.params)),
            has_style_reference_image=style_path is not None,
        )

    def validate(self, context: ProviderValidationContext) -> None:
        refusal = check_image_size_requirement(context.model_config, context.params.get)
        if refusal is not None:
            raise refusal
        self.validate_before_submit(context)
        self._validate_prompt(context)
        self._validate_asset_files(context.params)
        self._validate_reference_count(context)

    def _validate_prompt(self, context: ProviderValidationContext) -> None:
        prompt = context.params.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise TranslatableParameterValidationException("Prompt cannot be empty.")
        definition = context.model_config.get_parameter("prompt") or {}
        limit = definition.get("max_length")
        if isinstance(limit, int) and len(prompt.strip()) > limit:
            raise TranslatableParameterValidationException(
                "Prompt must be at most {limit} characters.", limit=limit,
            )

    def _validate_asset_files(self, params: dict) -> None:
        for raw_path in self._collect_image_paths(params):
            if not Path(raw_path).is_file():
                raise TranslatableParameterValidationException("Asset file not found: {path}", path=raw_path)

    def _validate_reference_count(self, context: ProviderValidationContext) -> None:
        param_def = context.model_config.get_parameter("reference_images") or {}
        refusal = check_image_reference_count(
            param_def.get("limit"), len(self._reference_image_paths(context.params)),
        )
        if refusal is not None:
            raise refusal

    def _collect_image_paths(self, params: dict) -> list[str]:
        paths: list[str] = []
        for param_name in SINGLE_IMAGE_INPUTS:
            value = params.get(param_name)
            if isinstance(value, str) and value:
                paths.append(value)
        paths.extend(self._reference_image_paths(params))
        return paths

    def _reference_image_paths(self, params: dict) -> list[str]:
        value: Any = params.get("reference_images")
        if isinstance(value, str):
            return [value] if value else []
        if not isinstance(value, list):
            return []
        return [path for path in value if isinstance(path, str) and path]
