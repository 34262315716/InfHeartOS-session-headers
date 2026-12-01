"""Commit helpers shared by the ImGui and legacy chroma-key paths."""
from __future__ import annotations

from pathlib import Path

from ..color_grade._session_utils import (
    build_output_path_in_cache,
    refresh_and_replace_images_by_source,
)
from ..ops.canvas_to_reference import _resolve_ai_studio_app
from ..studio.clients.history import StudioHistory


def output_path_for(source_path: str | Path) -> Path:
    """Return a cache-owned PNG path without touching the source image."""
    return build_output_path_in_cache(Path(source_path), stem_suffix="_chroma_key")


def commit_chroma_key_result(
    source_path: str | Path,
    output_path: str | Path,
    *,
    replace_image: bool,
    task_id: str = "",
    reference_index: int = -1,
) -> None:
    """Publish an applied matte to the existing history/reference owners."""
    source = Path(source_path)
    output = Path(output_path)
    if replace_image:
        refresh_and_replace_images_by_source(source.as_posix(), output.as_posix())
    if task_id:
        history = StudioHistory.get_instance()
        for item in history.items:
            if item.task_id != task_id:
                continue
            for output_entry in item.outputs:
                if output_entry[0].startswith("image/"):
                    output_entry[1] = output.as_posix()
                    history.save_history()
                    break
            break
    if reference_index < 0:
        return
    app = _resolve_ai_studio_app()
    if app is None:
        return
    try:
        app.client_wrapper.get_image_list()[reference_index].path = output.as_posix()
    except (IndexError, AttributeError, ReferenceError, RuntimeError, TypeError):
        return
