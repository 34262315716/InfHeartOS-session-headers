"""Validate Midjourney controls and encode them in the DCC prompt field."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal, ROUND_HALF_UP
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from ..config.model_config import aspect_ratio_within_limit, resolve_dynamic_option_rule
from .exception import TranslatableParameterValidationException
from .image_size_validation import resolve_image_aspect_ratio

if TYPE_CHECKING:
    from ..config.model_config import ModelConfig, ParameterScalar


_MIDJOURNEY_V82_CATALOG_KEYS = frozenset({"Midjourney v8.2", "Midjourney v8.2 Fast", "Midjourney v8.2 Turbo"})
STYLE_REFERENCE_IMAGES = "style_reference_images"
_SWITCH_OPTIONS = ("hd", "raw", "tile")
_NUMBER_FLAGS = {
    "stylize": ("--s", "--stylize"),
    "chaos": ("--c", "--chaos"),
    "weird": ("--w", "--weird"),
    "iw": ("--iw",),
    "sw": ("--sw",),
}
MIDJOURNEY_PROMPT_OPTIONS = (*_SWITCH_OPTIONS, *_NUMBER_FLAGS, "seed", "negative_prompt", "sref")


def is_midjourney_v82(model_config: ModelConfig) -> bool:
    return model_config.catalog_key in _MIDJOURNEY_V82_CATALOG_KEYS


def style_reference_path(model_config: ModelConfig, paths: list[str] | tuple[str, ...] | None) -> str | None:
    if paths is None:
        return None
    if not isinstance(paths, (list, tuple)):
        raise TranslatableParameterValidationException("Style reference images must be a list of paths.")
    if not paths:
        return None
    definition = model_config.get_parameter(STYLE_REFERENCE_IMAGES)
    if definition is None or not is_midjourney_v82(model_config):
        raise TranslatableParameterValidationException("This model does not support a style reference image.")
    if len(paths) > min(definition["limit"], 1):
        raise TranslatableParameterValidationException("Select at most one style reference image.")
    if not isinstance(paths[0], str):
        raise TranslatableParameterValidationException("Style reference images must be a list of paths.")
    # An empty path occupies the slot while a Blender render source is pending.
    return paths[0]


def _prompt_flags(prompt: str) -> dict[str, str]:
    flags: dict[str, str] = {}
    tokens = prompt.split()
    for index, token in enumerate(tokens):
        if not token.startswith("--") or len(token) == 2:
            continue
        flag, equals, argument = token.partition("=")
        if not equals and index + 1 < len(tokens):
            argument = tokens[index + 1]
        flags[flag.lower()] = argument
    return flags


def _append_option(options: list[str], typed_flags: dict[str, str], flags: tuple[str, ...], value: str) -> None:
    for flag in flags:
        if flag in typed_flags:
            raise TranslatableParameterValidationException(
                "Remove {flag} from the prompt to use its parameter control.", flag=flag,
            )
    options.append(f"{flags[0]} {value}")


def _parse_seed(value: ParameterScalar, minimum: int, maximum: int) -> int | None:
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        if value.isascii() and value.isdecimal():
            digits = value.lstrip("0") or "0"
            if len(digits) <= len(str(maximum)):
                value = int(digits)
    if value is None or (type(value) is int and minimum <= value <= maximum):
        return value
    raise TranslatableParameterValidationException(
        "Seed must be a whole number from {minimum} to {maximum}.", minimum=minimum, maximum=maximum,
    )


def _text_option(value: ParameterScalar, flag: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TranslatableParameterValidationException("The {flag} parameter must be text.", flag=flag)
    return value.strip()


def _style_reference(value: ParameterScalar) -> str:
    text = _text_option(value, "--sref")
    if not text:
        return ""
    try:
        url = urlsplit(text)
        valid = url.scheme in ("http", "https") and bool(url.hostname) and url.username is None
    except ValueError:
        valid = False
    if not valid or any(char.isspace() for char in text):
        raise TranslatableParameterValidationException("The style reference image URL is invalid.")
    return text


def _validate_hd_ratio(
    model_config: ModelConfig,
    get_value: Callable[[str], ParameterScalar],
    typed_flags: dict[str, str],
) -> None:
    if "--sd" in typed_flags:
        raise TranslatableParameterValidationException("Remove --sd from the prompt to use HD.")
    definition = model_config.get_parameter("aspect_ratio") or {}
    rule = resolve_dynamic_option_rule(definition, lambda name: True if name == "hd" else get_value(name))
    limit = rule.get("max_aspect_ratio")
    if limit is None:
        return
    ratio = resolve_image_aspect_ratio(definition, get_value("aspect_ratio") or get_value("size"))
    # DCC gives an explicit aspectRatio priority over a ratio typed in the prompt.
    ratios = (ratio,)
    if ratio.lower() == "auto":
        ratios = tuple(typed_flags[flag] for flag in ("--ar", "--aspect") if flag in typed_flags)
    for effective_ratio in ratios:
        if not aspect_ratio_within_limit(effective_ratio, limit):
            raise TranslatableParameterValidationException(
                "HD supports aspect ratios up to {limit}:1 in either orientation.", limit=limit,
            )


def _number_argument(value: ParameterScalar, definition: dict, flag: str) -> str:
    minimum, maximum = definition["min"], definition["max"]
    fractional = definition.get("type") == "FLOAT"
    valid_type = type(value) is int or (fractional and type(value) is float)
    if not valid_type or not minimum <= value <= maximum:
        raise TranslatableParameterValidationException(
            "The {flag} parameter must be a number from {minimum} to {maximum}." if fractional else
            "The {flag} parameter must be a whole number from {minimum} to {maximum}.",
            flag=flag, minimum=minimum, maximum=maximum,
        )
    if value == definition["default"]:
        return ""
    if fractional:
        rounded = Decimal(str(value or 0)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return format(rounded.normalize(), "f")
    return str(value)


def format_midjourney_prompt(
    model_config: ModelConfig,
    prompt: str,
    get_value: Callable[[str], ParameterScalar],
    *,
    has_reference_images: bool,
    has_style_reference_image: bool = False,
    uploaded_style_url: str = "",
) -> str:
    if not is_midjourney_v82(model_config):
        return prompt
    if not isinstance(prompt, str) or not prompt.strip():
        raise TranslatableParameterValidationException("Prompt cannot be empty.")

    typed_flags = _prompt_flags(prompt)
    options: list[str] = []
    for name in _SWITCH_OPTIONS:
        value = get_value(name)
        flag = f"--{name}"
        if value is not None and type(value) is not bool:
            raise TranslatableParameterValidationException("The {flag} parameter must be on or off.", flag=flag)
        if value and flag not in typed_flags:
            options.append(flag)
    if get_value("hd") or "--hd" in typed_flags:
        _validate_hd_ratio(model_config, get_value, typed_flags)

    if has_style_reference_image and "--sref" in typed_flags:
        raise TranslatableParameterValidationException("Remove --sref from the prompt to use the selected style reference image.")
    # Legacy parameter cards can still carry an sref string. A selected asset uses its own upload URL.
    style_reference = _style_reference(uploaded_style_url if has_style_reference_image else get_value("sref"))
    if style_reference:
        _append_option(options, typed_flags, ("--sref",), style_reference)

    for name, flags in _NUMBER_FLAGS.items():
        value = get_value(name)
        if value is None:
            continue
        definition = model_config.get_parameter(name)
        if definition is None:
            raise TranslatableParameterValidationException("The {flag} parameter is unavailable.", flag=flags[0])
        argument = _number_argument(value, definition, flags[0])
        if name == "iw" and not has_reference_images:
            continue
        if name == "sw" and not (has_style_reference_image or style_reference or typed_flags.get("--sref")):
            continue
        if argument:
            _append_option(options, typed_flags, flags, argument)

    seed_value = get_value("seed")
    if seed_value is not None:
        definition = model_config.get_parameter("seed")
        if definition is None:
            raise TranslatableParameterValidationException("The {flag} parameter is unavailable.", flag="--seed")
        seed = _parse_seed(seed_value, definition["min"], definition["max"])
        if seed is not None:
            _append_option(options, typed_flags, ("--seed",), str(seed))

    negative = _text_option(get_value("negative_prompt"), "--no")
    if negative:
        if _prompt_flags(negative):
            raise TranslatableParameterValidationException("Enter only the words to exclude in the negative prompt.")
        _append_option(options, typed_flags, ("--no",), negative)

    return " ".join((prompt.rstrip(), *options)) if options else prompt
