"""Central media format capabilities.

The add-on has several file entry points (scene boards, asset library,
generation references and Genesis attachments).  Keeping the extension lists
here prevents those entry points from silently drifting apart.  The registry
only describes capabilities; conversion engines remain optional and are not
loaded by this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .asset_list import MediaType


@dataclass(frozen=True)
class MediaFormat:
    extension: str
    media_type: MediaType
    scene_import: bool = False
    asset_library: bool = False
    generation_reference: bool = False
    preview: bool = True
    requires_conversion: bool = False


def _formats(
    media_type: MediaType,
    extensions: Iterable[str],
    **capabilities: bool,
) -> tuple[MediaFormat, ...]:
    return tuple(
        MediaFormat(extension=e, media_type=media_type, **capabilities)
        for e in extensions
    )


# Native image inputs can be sent directly to the image provider.  The other
# image formats are retained as assets and can be normalized to PNG by a
# future/optional conversion service.
_IMAGE_NATIVE = (".png", ".jpg", ".jpeg", ".webp")
_IMAGE_EXTENSIONS = _IMAGE_NATIVE + (
    ".bmp", ".gif", ".tif", ".tiff", ".tga", ".exr", ".hdr",
)
_VIDEO_EXTENSIONS = (
    ".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".wmv",
    ".flv", ".mpeg", ".mpg",
)
_VIDEO_NATIVE = (".mp4",)
_AUDIO_EXTENSIONS = (
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus",
    ".aiff", ".aif",
)
# The video pre-upload accepts MP3 / WAV audio only; the other formats stay
# library assets and are not offered as generation references.
_AUDIO_NATIVE = (".mp3", ".wav")
_MODEL_EXTENSIONS = (
    ".blend", ".glb", ".gltf", ".fbx", ".obj", ".stl", ".ply",
    ".usd", ".usda", ".usdc", ".usdz", ".abc", ".dae", ".3ds",
)
_MODEL_NATIVE = (".blend", ".glb", ".gltf", ".fbx")
_GROUP_EXTENSIONS = (".basgroup",)


_ALL_FORMATS = (
    *_formats(
        MediaType.IMAGE,
        _IMAGE_NATIVE,
        scene_import=True,
        asset_library=True,
        generation_reference=True,
        preview=True,
    ),
    *_formats(
        MediaType.IMAGE,
        (e for e in _IMAGE_EXTENSIONS if e not in _IMAGE_NATIVE),
        scene_import=True,
        asset_library=True,
        generation_reference=True,
        preview=True,
        requires_conversion=True,
    ),
    *_formats(
        MediaType.VIDEO,
        _VIDEO_NATIVE,
        scene_import=True,
        asset_library=True,
        generation_reference=True,
        preview=True,
        requires_conversion=False,
    ),
    *_formats(
        MediaType.VIDEO,
        (e for e in _VIDEO_EXTENSIONS if e not in _VIDEO_NATIVE),
        scene_import=True,
        asset_library=True,
        generation_reference=False,
        preview=True,
        requires_conversion=True,
    ),
    *_formats(
        MediaType.AUDIO,
        _AUDIO_NATIVE,
        asset_library=True,
        generation_reference=True,
        preview=False,
        requires_conversion=False,
    ),
    *_formats(
        MediaType.AUDIO,
        (e for e in _AUDIO_EXTENSIONS if e not in _AUDIO_NATIVE),
        asset_library=True,
        generation_reference=False,
        preview=False,
        requires_conversion=False,
    ),
    *_formats(
        MediaType.MODEL,
        _MODEL_NATIVE,
        scene_import=True,
        asset_library=True,
        generation_reference=True,
        preview=True,
    ),
    *_formats(
        MediaType.MODEL,
        (e for e in _MODEL_EXTENSIONS if e not in _MODEL_NATIVE),
        scene_import=True,
        asset_library=True,
        generation_reference=False,
        preview=True,
        requires_conversion=True,
    ),
    *_formats(
        MediaType.SPLAT,
        (".splat",),
        asset_library=True,
        preview=False,
    ),
    *_formats(
        MediaType.GROUP,
        _GROUP_EXTENSIONS,
        asset_library=True,
        generation_reference=True,
        preview=True,
    ),
)


class MediaFormatRegistry:
    """Read-only lookup of supported extensions and their capabilities."""

    def __init__(self, formats: Iterable[MediaFormat] = _ALL_FORMATS):
        self._formats = {item.extension.lower(): item for item in formats}

    @staticmethod
    def extension(path_or_extension: str | Path) -> str:
        value = str(path_or_extension).lower()
        # A bare extension is accepted in addition to file paths.
        if value.startswith(".") and "/" not in value and "\\" not in value:
            return value
        return Path(value).suffix.lower()

    def get(self, path_or_extension: str | Path) -> MediaFormat | None:
        return self._formats.get(self.extension(path_or_extension))

    def media_type_for(self, path_or_extension: str | Path) -> MediaType | None:
        spec = self.get(path_or_extension)
        return spec.media_type if spec else None

    def is_supported(self, path_or_extension: str | Path, capability: str | None = None) -> bool:
        spec = self.get(path_or_extension)
        return bool(spec) and (capability is None or bool(getattr(spec, capability, False)))

    def extensions(
        self,
        media_type: MediaType | str | None = None,
        *,
        capability: str | None = None,
        include_conversion: bool = True,
    ) -> frozenset[str]:
        wanted = MediaType(media_type) if media_type is not None else None
        return frozenset(
            spec.extension
            for spec in self._formats.values()
            if (wanted is None or spec.media_type == wanted)
            and (capability is None or bool(getattr(spec, capability, False)))
            and (include_conversion or not spec.requires_conversion)
        )


MEDIA_FORMATS = MediaFormatRegistry()

# Compatibility aliases for existing modules.  They intentionally remain
# module-level constants so older callers and tests can continue importing
# IMAGE_SUFFIXES, VIDEO_SUFFIXES, etc.
IMAGE_SUFFIXES = MEDIA_FORMATS.extensions(MediaType.IMAGE)
VIDEO_SUFFIXES = MEDIA_FORMATS.extensions(MediaType.VIDEO)
AUDIO_SUFFIXES = MEDIA_FORMATS.extensions(MediaType.AUDIO)
MODEL_SUFFIXES = MEDIA_FORMATS.extensions(MediaType.MODEL)
GROUP_SUFFIXES = MEDIA_FORMATS.extensions(MediaType.GROUP)
SUPPORTED_SUFFIXES = frozenset(
    {*IMAGE_SUFFIXES, *VIDEO_SUFFIXES, *AUDIO_SUFFIXES, *MODEL_SUFFIXES, *GROUP_SUFFIXES}
)

__all__ = [
    "MediaFormat", "MediaFormatRegistry", "MEDIA_FORMATS",
    "IMAGE_SUFFIXES", "VIDEO_SUFFIXES", "AUDIO_SUFFIXES", "MODEL_SUFFIXES",
    "GROUP_SUFFIXES", "SUPPORTED_SUFFIXES",
]
