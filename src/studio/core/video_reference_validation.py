"""Cheap channel capability checks shared by drafts and final submissions."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from .asset_list import MediaType, SequentialAssetList
from .exception import TranslatableParameterValidationException

if TYPE_CHECKING:
    from ..config.model_config import ModelConfig


ReferenceValue = str | int | float | bool | dict | list | tuple | SequentialAssetList | None


def check_video_reference_requirement(
    model_config: ModelConfig,
    get_value: Callable[[str], ReferenceValue],
) -> TranslatableParameterValidationException | None:
    """Use the selected channel's explicit text_only capability.

    Official H3 supports text-to-video. A channel can disable it by declaring
    text_only=False on multi_source_media in paramsConfigJson. Missing metadata
    must not invent a restriction. A model that declares
    ``both_frames_max_duration`` on start_end_frames bounds requests using both
    frames. No network, decoding, or rendering occurs here.
    """
    if model_config.category != "VIDEO_GENERATION":
        return None
    frames = model_config.get_parameter("start_end_frames") or {}
    refusal = _check_both_frames_duration(model_config, get_value, frames)
    if refusal is not None:
        return refusal
    if frames.get("required") is True:
        return _check_required_frames(model_config, get_value, frames)
    definition = model_config.get_parameter("multi_source_media") or {}
    text_only = definition.get("text_only")
    if text_only is not False:
        return None
    name = (
        "start_end_frames"
        if get_value("reference_strategy") == "StartEndFrame"
        else "multi_source_media"
    )
    references = get_value(name) or get_value("reference_images")
    if _has_reference(references):
        return None
    return TranslatableParameterValidationException(
        "{model_name} on channel {channel} requires at least one reference asset; text-only video generation is unavailable on this channel.",
        model_name=model_config.model_name,
        channel=model_config.channel,
    )


def _check_required_frames(
    model_config: ModelConfig,
    get_value: Callable[[str], ReferenceValue],
    definition: dict,
) -> TranslatableParameterValidationException | None:
    """Validate image-only video inputs at UI, service and builder boundaries."""
    prompt = get_value("prompt") or get_value("user_prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return TranslatableParameterValidationException("Prompt cannot be empty.")
    for name in ("reference_strategy", "resolution", "aspect_ratio", "motion", "duration"):
        parameter = model_config.get_parameter(name) or {}
        value = get_value(name)
        if value is None:
            value = parameter.get("default")
        options = parameter.get("options")
        invalid = bool(options) and value not in options
        if name == "duration":
            invalid = type(value) is not int or not parameter["min"] <= value <= parameter["max"]
        if invalid:
            return TranslatableParameterValidationException(
                "{parameter} '{value}' is not supported by model '{model_name}'",
                parameter=name, value=value, model_name=model_config.model_name,
            )
    if any(get_value(name) for name in ("multi_source_media", "main_image", "image_path")):
        return TranslatableParameterValidationException("Start/end frame mode only supports image references.")
    parameter_name = "start_end_frames"
    references = get_value(parameter_name)
    if references is None:
        parameter_name = "reference_images"
        references = get_value(parameter_name)
    if not isinstance(references, (list, tuple, SequentialAssetList)) or not references:
        return TranslatableParameterValidationException("A start frame is required for this video model.")
    limit = definition["limit"]
    if len(references) > limit:
        return TranslatableParameterValidationException(
            "{parameter} supports at most {limit} images", parameter="start_end_frames", limit=limit,
        )
    if isinstance(references, SequentialAssetList):
        valid = all(asset.to_dict().get("media_type", "image") == MediaType.IMAGE and
                    (asset.source_type.is_render_source or bool(asset.path.strip())) for asset in references)
    else:
        pending_slots = _pending_image_slots(get_value, parameter_name)
        valid = all(isinstance(path, str) and (bool(path.strip()) or index in pending_slots)
                    for index, path in enumerate(references))
    if not valid:
        return TranslatableParameterValidationException("Start/end frame mode only supports image references.")
    return None


def _check_both_frames_duration(
    model_config: ModelConfig,
    get_value: Callable[[str], ReferenceValue],
    definition: dict,
) -> TranslatableParameterValidationException | None:
    """Refuse a start-and-end-frame request longer than the model allows for two frames.

    Only a request that fills both frame slots is bounded; a single start frame keeps
    the ordinary duration range. A slot still waiting for its camera render counts,
    because the render fills it before upload.
    """
    limit = definition.get("both_frames_max_duration")
    if type(limit) is not int or _value_or_default(model_config, get_value, "reference_strategy") != "StartEndFrame":
        return None
    frames = get_value("start_end_frames")
    if not isinstance(frames, (list, tuple, SequentialAssetList)) or len(frames) < 2:
        return None
    duration = _value_or_default(model_config, get_value, "duration")
    if type(duration) is not int or duration <= limit:
        return None
    return TranslatableParameterValidationException(
        "With both start and end frames, {model_name} supports at most {limit}s. Shorten the duration or remove the end frame.",
        model_name=model_config.model_name,
        limit=limit,
    )


def _value_or_default(
    model_config: ModelConfig,
    get_value: Callable[[str], ReferenceValue],
    name: str,
) -> ReferenceValue:
    value = get_value(name)
    return value if value is not None else (model_config.get_parameter(name) or {}).get("default")


def _pending_image_slots(get_value: Callable[[str], ReferenceValue], parameter_name: str) -> set[int]:
    """Submission freezes render sources as empty paths until RenderProcessor runs."""
    by_param = get_value("__render_source_info_by_param")
    info = by_param.get(parameter_name) if isinstance(by_param, dict) else get_value("__render_source_info")
    sources = info.get("render_sources") if isinstance(info, dict) else None
    if not isinstance(sources, list):
        return set()
    return {
        source["seq"] - 1
        for source in sources
        if isinstance(source, dict)
        and type(source.get("seq")) is int and source["seq"] > 0
        and source.get("source_type") in ("camera", "frame")
        and source.get("media_type", "image") == MediaType.IMAGE
    }


def _has_reference(value: ReferenceValue) -> bool:
    if isinstance(value, SequentialAssetList):
        return any(asset.source_type.is_render_source or bool(asset.path.strip()) for asset in value)
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple)):
        return any(isinstance(path, str) and bool(path.strip()) for path in value)
    return False
