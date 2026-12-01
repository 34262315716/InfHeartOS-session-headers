"""Image parameter checks shared by submission and providers."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..config.model_config import ParameterScalar, resolve_dynamic_options
from .exception import TranslatableParameterValidationException

if TYPE_CHECKING:
    from ..config.model_config import ModelConfig


SINGLE_IMAGE_INPUTS = ("main_image", "image_path", "mask_path")


def check_image_reference_requirement(
    model_config: ModelConfig,
    has_input: Callable[[str], bool],
) -> TranslatableParameterValidationException | None:
    if model_config.image_text_only and (
        has_input("reference_images") or any(has_input(name) for name in SINGLE_IMAGE_INPUTS)
    ):
        return TranslatableParameterValidationException("This model supports text-to-image only.")
    reference_definition = model_config.get_parameter("reference_images") or {}
    if reference_definition.get("supports_mask") is False and has_input("mask_path"):
        return TranslatableParameterValidationException("This model does not support a separate mask image.")
    return None


def check_image_reference_count(
    limit: ParameterScalar, count: int,
) -> TranslatableParameterValidationException | None:
    if type(limit) is int and 0 <= limit < count:
        return TranslatableParameterValidationException(
            "Too many reference images: {count}, must be at most {limit}.", count=count, limit=limit,
        )
    return None


def resolve_image_aspect_ratio(definition: dict, value: ParameterScalar) -> str:
    """Use the model default for legacy Auto on channels with explicit ratios."""
    ratio = str(value or "auto")
    default = definition.get("default")
    if ratio.lower() == "auto" and default and not any(
        option.lower() == "auto" for option in definition.get("options") or []
    ):
        return str(default)
    return ratio


def check_image_output_options(
    model_config: ModelConfig,
    get_value: Callable[[str], ParameterScalar],
) -> TranslatableParameterValidationException | None:
    background = get_value("background")
    output_format = get_value("output_format")
    if background == "transparent" and output_format is None:
        output_format = "png"
    for name, value in (("background", background), ("output_format", output_format)):
        if value is None:
            continue
        definition = model_config.get_parameter(name) or {}
        if value not in resolve_dynamic_options(definition, get_value):
            return TranslatableParameterValidationException(
                "{parameter} '{value}' is not supported by model '{model_name}'",
                parameter=name, value=value, model_name=model_config.model_name,
            )
    return None


def check_image_size_requirement(
    model_config: ModelConfig,
    get_value: Callable[[str], ParameterScalar],
) -> TranslatableParameterValidationException | None:
    """Validate models declaring constrained image sizes before rendering or upload.

    Catalog options remain authoritative. The local dependency rule narrows their
    Cartesian product, as required by NanoBanana2.1 Ext's 1K-only extreme ratios.
    Defaults follow the model's ratio and the V2 builder's resolution fallback.
    """
    if model_config.category != "IMAGE_GENERATION":
        return None
    ratio_definition = model_config.get_parameter("aspect_ratio") or {}
    if not (ratio_definition.get("dynamic_options") or ratio_definition.get("validate_options")):
        return None
    resolution = str(get_value("resolution") or "1K")
    aspect_ratio = resolve_image_aspect_ratio(ratio_definition, get_value("aspect_ratio") or get_value("size"))

    def size_value(name: str) -> ParameterScalar:
        if name == "resolution":
            return resolution
        if name == "aspect_ratio":
            return aspect_ratio
        return get_value(name)

    for name, value in (("resolution", resolution), ("aspect_ratio", aspect_ratio)):
        definition = model_config.get_parameter(name) or {}
        options = definition.get("options") or []
        if name == "aspect_ratio" and value.lower() == "auto":
            value = next((option for option in options if option.lower() == "auto"), value)
        if options and value not in options:
            return TranslatableParameterValidationException(
                "{parameter} '{value}' is not supported by model '{model_name}'",
                parameter=name, value=value, model_name=model_config.model_name,
            )
        if definition.get("dynamic_options") and value not in resolve_dynamic_options(definition, size_value):
            if model_config.get_parameter("resolution") is None:
                return TranslatableParameterValidationException(
                    "Aspect ratio {aspect_ratio} is unavailable with the selected options.", aspect_ratio=aspect_ratio,
                )
            return TranslatableParameterValidationException(
                "{model_name} does not support aspect ratio {aspect_ratio} at {resolution}. Choose another aspect ratio or resolution.",
                model_name=model_config.model_name, aspect_ratio=aspect_ratio, resolution=resolution,
            )
    return None
