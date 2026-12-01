from __future__ import annotations

import hashlib
import shutil
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .exception import TranslatableExceptionMixin


MAX_LOCAL_IMAGE_BYTES = 10 * 1024 * 1024

_EXTENSION_MIME_TYPES = {
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


class LocalAssetValidationError(TranslatableExceptionMixin, ValueError):
    pass


@dataclass(frozen=True)
class LocalImageAsset:
    path: Path
    mime_type: str
    size_bytes: int
    sha256: str


@contextmanager
def staged_approved_image_paths(
    image_paths: list[str],
    approved_sha256: Mapping[str, str] | None,
) -> Iterator[list[str]]:
    """Keep uploads on private copies matching the approved bytes until done."""
    if not approved_sha256:
        yield image_paths
        return
    with TemporaryDirectory(prefix="iho-approved-images-") as directory:
        staged_paths: list[str] = []
        for index, raw_path in enumerate(image_paths):
            source = Path(raw_path).expanduser().resolve()
            target = Path(directory) / f"{index}{source.suffix}"
            shutil.copyfile(source, target)
            image = validate_local_image_path(target.as_posix())
            if image.sha256 != approved_sha256.get(source.as_posix()):
                raise LocalAssetValidationError(
                    "A local reference image changed after generation was approved"
                )
            staged_paths.append(image.path.as_posix())
        yield staged_paths


def _detect_image_mime(header: bytes) -> str:
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return "image/webp"
    return ""


def validate_local_image_path(
    raw_path: str,
    *,
    max_size_bytes: int | None = MAX_LOCAL_IMAGE_BYTES,
) -> LocalImageAsset:
    """Resolve and validate an uploadable local PNG, JPEG, or WebP image."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise LocalAssetValidationError("A local image path is required")
    if "://" in raw_path:
        raise LocalAssetValidationError("Image URLs are not accepted as local paths")
    if max_size_bytes is not None and max_size_bytes <= 0:
        raise ValueError("max_size_bytes must be positive")

    try:
        path = Path(raw_path).expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise LocalAssetValidationError(
            "Invalid local image path: {path}",
            path=raw_path,
        ) from exc

    if not path.is_file():
        raise LocalAssetValidationError(
            "Local image file does not exist: {path}",
            path=path,
        )

    expected_mime = _EXTENSION_MIME_TYPES.get(path.suffix.lower())
    if not expected_mime:
        supported = ", ".join(sorted(_EXTENSION_MIME_TYPES))
        raise LocalAssetValidationError(
            "Unsupported local image extension '{extension}'; expected one of: "
            "{supported}",
            extension=path.suffix or "<none>",
            supported=supported,
        )

    try:
        size_bytes = path.stat().st_size
        if size_bytes <= 0:
            raise LocalAssetValidationError(
                "Local image file is empty: {path}",
                path=path,
            )
        if max_size_bytes is not None and size_bytes > max_size_bytes:
            max_mb = max_size_bytes / (1024 * 1024)
            raise LocalAssetValidationError(
                "Local image exceeds the {max_mb:g} MB upload limit: {path}",
                max_mb=max_mb,
                path=path,
            )
        with path.open("rb") as image_file:
            header = image_file.read(16)
            detected_mime = _detect_image_mime(header)
            digest = hashlib.sha256()
            digest.update(header)
            while chunk := image_file.read(1024 * 1024):
                digest.update(chunk)
    except LocalAssetValidationError:
        raise
    except OSError as exc:
        raise LocalAssetValidationError(
            "Unable to read local image: {path}",
            path=path,
        ) from exc

    if not detected_mime:
        raise LocalAssetValidationError(
            "Local file content is not a supported image: {path}",
            path=path,
        )
    if detected_mime != expected_mime:
        raise LocalAssetValidationError(
            "Local image extension does not match its content: {path}",
            path=path,
        )

    return LocalImageAsset(
        path=path,
        mime_type=detected_mime,
        size_bytes=size_bytes,
        sha256=digest.hexdigest(),
    )
