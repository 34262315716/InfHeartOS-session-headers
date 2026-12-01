"""Where a seamless texture's maps live, read from its history record (no image libraries).

A seamless texture is an image generation whose colour map sits in its own
folder beside the derived PBR maps and a material-ball preview. The record only
carries a flag; the map paths follow from the colour map's folder, so moving the
history storage root (which rewrites outputs) keeps them valid.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

# spec.params key marking an image record as a seamless texture.
SEAMLESS_PARAM = "seamless_texture"
# spec.params key marking an image record made to become a seamless texture, from submission on and never cleared:
# it shows as a material while it generates, while its maps are made and when it failed.
SEAMLESS_TASK_PARAM = "seamless_texture_task"
# spec.params key holding the user's short description, used to name the material.
LABEL_PARAM = "seamless_label"
_LABEL_LIMIT = 48
# Map files written beside the colour map, by role.
MAP_FILES = {"base_color": "base_color.png", "normal": "normal.png", "height": "height.png",
             "roughness": "roughness.png", "occlusion": "occlusion.png", "preview": "preview.png"}


def is_seamless_texture(params: dict | None) -> bool:
    return bool(params) and params.get(SEAMLESS_PARAM) is True


def is_seamless_texture_task(params: dict | None) -> bool:
    return bool(params) and params.get(SEAMLESS_TASK_PARAM) is True


def texture_label(prompt: str) -> str:
    """A material name from the user's description: its first line, shortened."""
    line = next((part.strip() for part in prompt.splitlines() if part.strip()), "")
    return line if len(line) <= _LABEL_LIMIT else line[:_LABEL_LIMIT - 1].rstrip() + "…"


def stored_label(params: dict | None) -> str:
    value = params.get(LABEL_PARAM) if params else None
    return value if isinstance(value, str) else ""


def texture_maps(base_color: str) -> dict[str, str]:
    """Every map's path, by role, for the colour map at ``base_color``."""
    folder = Path(base_color).parent
    return {role: str(folder / name) for role, name in MAP_FILES.items()}


def seamless_base_color(outputs: Iterable[tuple[str, str] | list[str]], params: dict | None) -> str:
    """The colour map of a seamless texture record, or an empty string for any other record."""
    if not is_seamless_texture(params):
        return ""
    for output in outputs:
        if len(output) >= 2 and str(output[0]).startswith("image/") and output[1]:
            return str(output[1])
    return ""


def seamless_preview(outputs: Iterable[tuple[str, str] | list[str]], params: dict | None) -> str:
    """The material-ball preview of a seamless texture record, or an empty string."""
    base = seamless_base_color(outputs, params)
    return texture_maps(base)["preview"] if base else ""


def is_seamless_texture_file(path: str) -> bool:
    """Whether ``path`` is a seamless texture's colour map with every derived map beside it."""
    if not path or Path(path).name != MAP_FILES["base_color"]:
        return False
    return all(Path(map_path).is_file() for map_path in texture_maps(path).values())


def file_preview(path: str) -> str:
    """The material-ball preview beside a seamless texture's colour map file, or ""."""
    return texture_maps(path)["preview"] if is_seamless_texture_file(path) else ""
