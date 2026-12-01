"""Tripo generation inputs shared by UI, service and provider preflight."""

from __future__ import annotations

from collections.abc import Callable, Sized
from typing import TYPE_CHECKING

from .exception import TranslatableParameterValidationException
from .splat import parse_splat_seed

if TYPE_CHECKING:
    from .asset_list import SequentialAssetList
    from ..config.model_config import ModelConfig

TRIPO_MULTIVIEW_IMAGE_MODEL = "TRIPO-Multiview"
MULTIVIEW_MODE = "Multiview"
SINGLE_IMAGE_MODE = "Single"
TEXT_MODE = "Text"
TEXT_MODEL_ROUTE = "generation/text-to-model"
PROMPT_LIMIT = 1024
NEGATIVE_PROMPT_LIMIT = 255
VIEW_PARAMETERS: tuple[tuple[str, str], ...] = (
    ("front", "reference_images"),
    ("left", "left_view"),
    ("back", "back_view"),
    ("right", "right_view"),
)
TEXT_INACTIVE_PARAMS = frozenset(
    (parameter for _, parameter in VIEW_PARAMETERS)
) | {"orientation", "texture_alignment"}
TripoInputValue = "str | int | list[str] | SequentialAssetList | None"
ReferenceGetter = Callable[[str], TripoInputValue]


def reference_count(value: "str | list[str] | SequentialAssetList | None") -> int:
    if isinstance(value, str):
        return int(bool(value))
    if isinstance(value, Sized):
        return len(value)
    return 0


def local_reference_paths(value: str | list[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list) and all(isinstance(path, str) for path in value):
        return value
    raise TranslatableParameterValidationException("Reference images must be local image paths.")


def check_tripo_text_prompts(
    prompt: TripoInputValue,
    negative_prompt: TripoInputValue,
) -> TranslatableParameterValidationException | None:
    if not isinstance(prompt, str) or not prompt.strip():
        return TranslatableParameterValidationException("Text to 3D requires a prompt.")
    if len(prompt.strip()) > PROMPT_LIMIT:
        return TranslatableParameterValidationException(
            "Prompt must be at most {limit} characters.", limit=PROMPT_LIMIT
        )
    if negative_prompt is not None:
        if not isinstance(negative_prompt, str):
            return TranslatableParameterValidationException("Negative prompt must be a string.")
        if len(negative_prompt.strip()) > NEGATIVE_PROMPT_LIMIT:
            return TranslatableParameterValidationException(
                "Negative prompt must be at most {limit} characters.", limit=NEGATIVE_PROMPT_LIMIT
            )
    return None


def check_tripo_reference_requirement(
    model_config: ModelConfig,
    get_value: ReferenceGetter,
) -> TranslatableParameterValidationException | None:
    source = model_config.get_parameter("reference_images") or {}
    generates_multiview = bool(source.get("multiview_source"))
    if model_config.category == "SPLAT_GENERATION":
        if reference_count(get_value("reference_images")) != 1:
            return TranslatableParameterValidationException("Tripo requires exactly one reference image.")
        try:
            parse_splat_seed(get_value("model_seed"))
        except TranslatableParameterValidationException as error:
            return error
        return None
    mode_definition = model_config.get_parameter("input_mode")
    mode = get_value("input_mode") or SINGLE_IMAGE_MODE
    if mode == TEXT_MODE:
        if mode_definition is None or TEXT_MODE not in (mode_definition.get("options") or ()):
            return TranslatableParameterValidationException(
                "Text input is not supported by model '{model_name}'", model_name=model_config.model_name
            )
        return check_tripo_text_prompts(get_value("prompt"), get_value("negative_prompt"))
    if not generates_multiview and mode_definition is None:
        return None
    if mode not in (SINGLE_IMAGE_MODE, MULTIVIEW_MODE):
        return TranslatableParameterValidationException("Unsupported Tripo input mode.")
    front_count = reference_count(get_value("reference_images"))
    if generates_multiview or mode == SINGLE_IMAGE_MODE:
        if front_count != 1:
            return TranslatableParameterValidationException("Tripo requires exactly one reference image.")
        return None
    counts = [reference_count(get_value(parameter)) for _view, parameter in VIEW_PARAMETERS]
    if front_count != 1 or any(count > 1 for count in counts):
        return TranslatableParameterValidationException("Multiview requires one front image and at most one image per view.")
    if sum(counts) < 2:
        return TranslatableParameterValidationException("Multiview requires at least two views, including the front view.")
    return None
