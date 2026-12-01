"""Explicit file exports from an owned image-document revision."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
import os

from .document import ImageDocument


def export_png(
    document: ImageDocument,
    destination: Path,
    *,
    convert_format: Callable[[str, str], bool],
) -> Path:
    """Write a new PNG atomically without touching the source or Blender."""
    output = Path(destination)
    if output.suffix.lower() != ".png":
        raise ValueError("Export destination must be a PNG file")
    source = document.current_path
    source_path = Path(document.source_path)
    if output.resolve(strict=False) in (source.resolve(), source_path.resolve(strict=False)):
        raise ValueError("Export cannot overwrite the editing source")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=".iho-", suffix=".png", dir=output.parent, delete=False) as stage:
        temporary = Path(stage.name)
    try:
        if source.suffix.lower() == ".png":
            copyfile(source, temporary)
        elif (not convert_format(source.as_posix(), temporary.as_posix())
              or not temporary.is_file() or not temporary.stat().st_size):
            raise OSError("Current image could not be encoded as PNG")
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output
