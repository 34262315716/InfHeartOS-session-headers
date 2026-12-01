"""Small file-level helpers for publishing image-edit results."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from shutil import copyfile


def replace_image_file(
    source_path: str,
    output_path: str,
    *,
    convert_format: Callable[[str, str], bool],
) -> None:
    """Overwrite ``source_path`` with an edit result while preserving format."""
    source = Path(source_path)
    output = Path(output_path)
    if source.resolve() == output.resolve():
        return
    if source.suffix.lower() == ".png":
        copyfile(output, source)
        return
    if not convert_format(output.as_posix(), source.as_posix()):
        raise OSError("Cannot write the edited image to its source format")
