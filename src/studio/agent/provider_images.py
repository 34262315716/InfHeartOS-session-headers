"""Persist provider-native Responses image outputs without storing Base64 in sessions."""

from __future__ import annotations

import base64
import binascii
import hashlib
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


MAX_PROVIDER_IMAGE_BYTES = 32 * 1024 * 1024
MAX_PROVIDER_IMAGES_PER_RESPONSE = 3


@dataclass(frozen=True)
class SavedProviderImage:
    source_id: str
    path: str
    sha256: str


def _image_suffix(data: bytes) -> str:
    if (
        data.startswith(b"\x89PNG\r\n\x1a\n")
        and len(data) >= 20
        and data[-12:-8] == b"\x00\x00\x00\x00"
        and data[-8:-4] == b"IEND"
    ):
        return ".png"
    if data.startswith(b"\xff\xd8\xff") and data.endswith(b"\xff\xd9"):
        return ".jpg"
    if (
        len(data) >= 12
        and data.startswith(b"RIFF")
        and data[8:12] == b"WEBP"
        and int.from_bytes(data[4:8], "little") + 8 <= len(data)
    ):
        return ".webp"
    if data.startswith((b"GIF87a", b"GIF89a")) and data.endswith(b";"):
        return ".gif"
    return ""


def _decode_image(source_id: str, encoded: str) -> tuple[bytes | None, str]:
    encoded_limit = ((MAX_PROVIDER_IMAGE_BYTES + 2) // 3) * 4
    if len(encoded) > encoded_limit:
        return None, (
            f"Provider image '{source_id}' exceeds the "
            f"{MAX_PROVIDER_IMAGE_BYTES}-byte safety limit"
        )
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        return None, f"Provider image '{source_id}' contains invalid Base64 data"
    if not data:
        return None, f"Provider image '{source_id}' is empty"
    if len(data) > MAX_PROVIDER_IMAGE_BYTES:
        return None, (
            f"Provider image '{source_id}' exceeds the "
            f"{MAX_PROVIDER_IMAGE_BYTES}-byte safety limit"
        )
    if not _image_suffix(data):
        return None, f"Provider image '{source_id}' has an unsupported file format"
    return data, ""


def _write_image(output_dir: Path, source_id: str, data: bytes) -> SavedProviderImage:
    digest = hashlib.sha256(data).hexdigest()
    suffix = _image_suffix(data)
    destination = output_dir / f"provider_image_{digest[:24]}{suffix}"
    if not destination.is_file():
        temporary = output_dir / f".{destination.name}.{uuid.uuid4().hex}.tmp"
        try:
            temporary.write_bytes(data)
            temporary.replace(destination)
        except OSError:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    return SavedProviderImage(
        source_id=source_id,
        path=str(destination),
        sha256=digest,
    )


def save_provider_images(
    output_dir: Path,
    encoded_images: Iterable[tuple[str, str]],
) -> tuple[list[SavedProviderImage], list[str]]:
    """Decode, validate, deduplicate, and atomically persist provider images."""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return [], [f"Cannot create provider image directory: {exc}"]

    saved: list[SavedProviderImage] = []
    warnings: list[str] = []
    digests: set[str] = set()
    for source_id, encoded in encoded_images:
        if len(saved) >= MAX_PROVIDER_IMAGES_PER_RESPONSE:
            break
        data, warning = _decode_image(source_id, encoded)
        if data is None:
            warnings.append(warning)
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest in digests:
            continue
        try:
            image = _write_image(output_dir, source_id, data)
        except OSError as exc:
            warnings.append(f"Cannot save provider image '{source_id}': {exc}")
            continue
        saved.append(image)
        digests.add(digest)
    return saved, warnings


__all__ = [
    "MAX_PROVIDER_IMAGE_BYTES",
    "SavedProviderImage",
    "save_provider_images",
]
