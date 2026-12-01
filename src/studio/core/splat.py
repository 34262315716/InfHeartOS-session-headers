"""Local type and input rules for Gaussian Splat generation."""

from pathlib import Path
from urllib.parse import urlsplit

from .exception import TranslatableParameterValidationException

SPLAT_EXTENSION = ".splat"
SPLAT_MIME = "application/x-gaussian-splat"
TRIPO_SPLAT_MODEL = "TRIPO-Splat"
TRIPO_SPLAT_MODEL_NAME = "TRIPO Splat"
TRIPO_SPLAT_TASK = "image_to_splat"


def is_splat_path(value: str, *, expected: bool = False) -> bool:
    try:
        path = urlsplit(value).path if value.startswith(("https://", "http://")) else value
    except ValueError:
        return False
    suffix = Path(path).suffix.lower()
    return suffix == SPLAT_EXTENSION or (expected and bool(path.rstrip("/")) and not suffix)


def parse_splat_seed(value: int | str | None) -> int | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if type(value) is int:
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass
    raise TranslatableParameterValidationException("The Gaussian Splat seed must be an integer.")


def splat_cover(outputs: list[tuple[str, str]], params: dict, resolved_params: dict) -> tuple[str, bool]:
    """Return the still cover and whether it depicts the input."""
    preview = next((path for mime, path in outputs if mime.startswith("image/") and path), "")
    if preview:
        return preview, False
    for source in (resolved_params, params):
        references = source.get("reference_images")
        if isinstance(references, dict):
            references = [item.get("path", "") for item in references.get("items") or () if isinstance(item, dict)]
        if isinstance(references, str):
            references = (references,)
        if isinstance(references, (tuple, list)):
            path = next((value for value in references if isinstance(value, str) and value), "")
            if path:
                return path, True
    return "", False
